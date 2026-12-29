using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// Stage 2 Gate-2 & Stage 3 Production Engine (v3.5.0):
// Zero-PCIe-Vertex-Readback OpenCL GPU Pipeline:
//   Kernel 1 (cloth_batch_solve_wg, Graph-Colored or Strict) -> VRAM bEvalSimPos ->
//   Kernel 2a (gpu_op3_skin_disp) -> Kernel 2b (gpu_radar_grid_wg, fp32) ->
//   Compact stats + histograms + FrameRadarOut readback (< 1.2 MB / 64 cands).
// Automatically falls back to 16-core CPU ClothQaBatchEval for super-dense domains
// (> MaxGpuParticles or > 48 KB on-chip __local memory). [Antigravity]
public static class ClothQaGpuPipeline {

    public sealed class GpuBatchEvalOptions {
        public string PartsBndPath = "";
        public string AnimDir = "";
        public string ClipsSpec = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string TargetClothName = "";
        public string BatchInputPath = ""; // JSON file path, or "-" for persistent JSONL stdin/stdout server
        public string OutJsonPath = "";
        public bool EnableClothCloth = true;
        public bool EnableRootExempt = true;
        public int RadarStride = 2;
        public int LocalWorkSize = 128;
        public int ChunkCands = 32;
        public int MaxGpuParticles = ClothQaGpuBatch.DefaultMaxGpuParticles;
        public bool UseStrictOrder = false; // false = Graph-Colored (default screening), true = Strict-Order
        public int MaxThreads = 0;
    }

    public sealed class GpuRecallBenchOptions {
        public string PartsBndPath = "";
        public string AnimDir = "";
        public string ClipsSpec = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string TargetClothName = "";
        public string OutJsonPath = "";
        public int CandidateCount = 96;
        public int RadarStride = 2;
        public int LocalWorkSize = 128;
        public int ChunkCands = 32;
        public int MaxGpuParticles = ClothQaGpuBatch.DefaultMaxGpuParticles;
        public bool EnableClothCloth = true;
        public bool EnableRootExempt = true;
        public int MaxThreads = 0;
    }

    static readonly HashSet<string> ForbiddenOverrideNote = new(StringComparer.OrdinalIgnoreCase) {
        "air_drag", "colliders_enable", "lr_enable", "local_range_enable"
    };

    static void ValidateRedlines(ClothQaRunner.ClothOverrides ov, string candId) {
        if (ov == null) return;
        if (ov.AirDrag.HasValue && MathF.Abs(ov.AirDrag.Value) > 1e-6f)
            throw new InvalidOperationException($"[REDLINE] Candidate '{candId}' attempted forbidden AirDrag={ov.AirDrag.Value}");
        if (ov.CollidersEnable.HasValue && !ov.CollidersEnable.Value)
            throw new InvalidOperationException($"[REDLINE] Candidate '{candId}' attempted forbidden CollidersEnable=false");
        if (ov.LocalRangeEnable.HasValue && !ov.LocalRangeEnable.Value)
            throw new InvalidOperationException($"[REDLINE] Candidate '{candId}' attempted forbidden LocalRangeEnable=false");
    }

    static bool IsIdleClipName(string name) {
        if (string.IsNullOrEmpty(name)) return false;
        string s = name.ToLowerInvariant();
        return s.StartsWith("a000_000000") || s.Contains("idle");
    }

    static bool IsTurnClipName(string name) {
        if (string.IsNullOrEmpty(name)) return false;
        string s = name.ToLowerInvariant();
        return s.StartsWith("a000_026260") || s.Contains("turn") || s.Contains("spin") || s.Contains("180");
    }

    static double R4(double v) => Math.Round(double.IsFinite(v) ? v : 0.0, 4);

    static double QuantileSlice(float[] arr, int offset, int count, double q) {
        if (count <= 0) return 0.0;
        var tmp = new float[count];
        Array.Copy(arr, offset, tmp, 0, count);
        Array.Sort(tmp);
        double idx = Math.Clamp(q, 0.0, 1.0) * (count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(count - 1, lo + 1);
        double t = idx - lo;
        return tmp[lo] * (1.0 - t) + tmp[hi] * t;
    }

    sealed class ClipInfo {
        public string Name = "";
        public int StartFrame;
        public int NumFrames;
        public bool IsIdle;
        public bool IsTurn;
        public int EvalStartIdx;
        public int EvalCount;
    }

    sealed class GpuEvalSession : IDisposable {
        public bool IsCpuFallback;
        public string FallbackReason = "";
        public ClothQaBatchEval.BatchSession CpuFallbackSession;

        public string TargetClothName = "";
        public List<string> BgClothNames = new();
        public List<ClipInfo> Clips = new();
        public int TotalFrames;
        public int RadarStride;
        public int LocalWorkSize;
        public int ChunkCands;
        public int MaxGpuParticles;
        public bool UseColorParallel;
        public int MaxThreads;
        public long InitMs;
        public int PelvisIdx;
        public object TargetAuthoredMeta;
        public string DeviceName = "";

        public ClothQaRunner.ClothSimRuntime ProbeRt;
        public ClothQaGpuBatch.OpenClDeviceContext Dev;
        public ClothQaGpuBatch.GpuHostPack PhysPack;
        public ClothQaGpuRadar.GpuRadarHostPack RadarPack;
        public ClothQaGpuRadar.RadarKernelPair RadarKp;

        // Reusable VRAM scratch for Kernel 1 -> Kernel 2a zero-PCIe pass-through
        IntPtr _bEvalSimPos = IntPtr.Zero;
        int _evalSimCapCands = 0;

        public void EnsureEvalSimCapacity(int nC) {
            if (nC <= _evalSimCapCands && _bEvalSimPos != IntPtr.Zero) return;
            if (_bEvalSimPos != IntPtr.Zero) {
                ClothQaGpuBatch.Cl.clReleaseMemObject(_bEvalSimPos);
                _bEvalSimPos = IntPtr.Zero;
            }
            int cap = Math.Max(nC, 64);
            long bytes = (long)cap * Math.Max(1, RadarPack.NEvalFrames) * PhysPack.NumP * 16L;
            _bEvalSimPos = ClothQaGpuBatch.Cl.CreateEmptyBuffer(Dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)bytes);
            _evalSimCapCands = cap;
        }

        public IntPtr EvalSimBuffer => _bEvalSimPos;

        public void Dispose() {
            if (_bEvalSimPos != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(_bEvalSimPos); _bEvalSimPos = IntPtr.Zero; }
            RadarKp?.Dispose();
            RadarPack?.Dispose();
            PhysPack?.Dispose();
            Dev?.Dispose();
        }
    }

    static GpuEvalSession CreateGpuSession(GpuBatchEvalOptions opt) {
        var sw = Stopwatch.StartNew();
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
        int lws = opt.LocalWorkSize >= 128 ? 128 : 64;
        int stride = Math.Clamp(opt.RadarStride, 1, 4);
        int maxGpuP = opt.MaxGpuParticles > 0 ? opt.MaxGpuParticles : ClothQaGpuBatch.DefaultMaxGpuParticles;
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = maxThreads };

        ClothQaRunner.InitOodle(opt.OodlePath);
        HavokProfile.ResourceFolder = opt.ResFolder;
        var nr = HavokProfile.FromGame("NR");

        var bnd = BND4.Read(File.ReadAllBytes(opt.PartsBndPath));
        var flv = FLVER2.Read(bnd.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
        var clothDoc = HavokFile.Read(bnd.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
        var clothRoot = (hkRootLevelContainer)clothDoc.Root;
        var dstSkel = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
        var cc = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
        var dstSkelMap = Enumerable.Range(0, dstSkel.m_bones.Count).ToDictionary(i => dstSkel.m_bones[i].m_name, i => i, StringComparer.OrdinalIgnoreCase);
        int pelvisIdx = dstSkelMap.TryGetValue("Pelvis", out int piVal) ? piVal : -1;
        var dstRefW = ClothQaRunner.ComputeRefWorldPoses(dstSkel);

        var allCloths = new List<(hclClothData cd, int meshIdx)>();
        var clothMeshSet = new HashSet<int>();
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            if (cd.m_bufferDefinitions.Count < 3) continue;
            string b2Name = cd.m_bufferDefinitions[2].m_name;
            int mi = -1;
            for (int m = 0; m < flv.Meshes.Count; m++) {
                if (flv.Meshes[m].Vertices.Count == cd.m_bufferDefinitions[2].m_numVertices &&
                    flv.Nodes[flv.Meshes[m].NodeIndex].Name.Equals(b2Name, StringComparison.OrdinalIgnoreCase)) { mi = m; break; }
            }
            if (mi >= 0) { allCloths.Add((cd, mi)); clothMeshSet.Add(mi); }
        }
        if (allCloths.Count == 0) throw new Exception($"No MeshSim cloth domains found in {opt.PartsBndPath}");

        int targetIdx = string.IsNullOrWhiteSpace(opt.TargetClothName)
            ? (allCloths.Count == 1 ? 0 : throw new Exception($"--cloth <name> is required: [{string.Join(", ", allCloths.Select(x => x.cd.m_name))}]"))
            : allCloths.FindIndex(x => x.cd.m_name.Equals(opt.TargetClothName.Trim(), StringComparison.OrdinalIgnoreCase));
        if (targetIdx < 0) throw new Exception($"Target cloth '{opt.TargetClothName}' not found.");

        var (targetCd, targetMeshIdx) = allCloths[targetIdx];
        var targetFlvMesh = flv.Meshes[targetMeshIdx];
        var targetProbeRt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetFlvMesh);
        targetProbeRt.SetRefSkeleton(dstRefW);
        targetProbeRt.FrictionMinPenM = ClothQaGpuBatch.ParityFrictionMinPenM;

        GpuEvalSession BuildCpuFallback(string reason) {
            Console.Error.WriteLine($"[GPU-GUARDRAIL FALLBACK] {targetCd.m_name}: {reason} -> switching to 16-core CPU ClothQaBatchEval.");
            var cpuSess = ClothQaBatchEval.CreateSession(new ClothQaBatchEval.BatchEvalOptions {
                PartsBndPath = opt.PartsBndPath,
                AnimDir = opt.AnimDir,
                ClipsSpec = opt.ClipsSpec,
                SkeletonArchivePath = opt.SkeletonArchivePath,
                ResFolder = opt.ResFolder,
                OodlePath = opt.OodlePath,
                TargetClothName = opt.TargetClothName,
                EnableClothCloth = opt.EnableClothCloth,
                EnableRootExempt = opt.EnableRootExempt,
                RadarStride = stride,
                MaxThreads = maxThreads,
            });
            sw.Stop();
            return new GpuEvalSession {
                IsCpuFallback = true,
                FallbackReason = reason,
                CpuFallbackSession = cpuSess,
                TargetClothName = cpuSess.TargetClothName,
                BgClothNames = cpuSess.BgClothNames,
                TotalFrames = cpuSess.TotalFrames,
                RadarStride = stride,
                LocalWorkSize = lws,
                ChunkCands = opt.ChunkCands,
                MaxGpuParticles = maxGpuP,
                UseColorParallel = !opt.UseStrictOrder,
                MaxThreads = maxThreads,
                InitMs = sw.ElapsedMilliseconds,
                PelvisIdx = cpuSess.PelvisIdx,
                TargetAuthoredMeta = cpuSess.TargetAuthoredMeta,
                DeviceName = "CPU-Fallback",
                Clips = cpuSess.Clips.Select(c => new ClipInfo {
                    Name = c.Name, StartFrame = c.StartFrame, NumFrames = c.NumFrames, IsIdle = c.IsIdle, IsTurn = c.IsTurnOrSpin
                }).ToList(),
            };
        }

        // Fast early guardrail check before building GPU grids
        if (targetProbeRt.NumP > maxGpuP) {
            return BuildCpuFallback($"Super-dense cloth ({targetProbeRt.NumP} particles > GPU limit {maxGpuP})");
        }

        ClothQaGpuBatch.OpenClDeviceContext dev;
        try {
            dev = new ClothQaGpuBatch.OpenClDeviceContext(ClothQaGpuBatch.KernelSource, "cloth_batch_solve_wg");
        } catch (Exception ex) {
            return BuildCpuFallback($"OpenCL unavailable ({ex.Message})");
        }

        // Decode clips
        string skelPath = !string.IsNullOrEmpty(opt.SkeletonArchivePath)
            ? (Path.IsPathRooted(opt.SkeletonArchivePath) ? opt.SkeletonArchivePath : Path.Combine(opt.AnimDir, opt.SkeletonArchivePath))
            : Path.Combine(opt.AnimDir, "c0000.anibnd.dcx");
        var b0 = BND4.Read(File.ReadAllBytes(skelPath));
        var comp0f = b0.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
        var comp0 = comp0f != null ? HavokFile.ReadCompendium(comp0f.Bytes.ToArray(), nr) : null;
        var srcSkel = ((hkRootLevelContainer)HavokFile.Read(b0.Files.First(f => f.Name.Contains("skeleton", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, comp0).Root)
            .m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];

        var arcCache = new Dictionary<string, (BND4 bnd, HavokCompendium comp)>(StringComparer.OrdinalIgnoreCase);
        char sep = opt.ClipsSpec.Contains(';') ? ';' : ',';
        var rawTokens = opt.ClipsSpec.Split(sep, StringSplitOptions.RemoveEmptyEntries);
        var rawAnims = new List<(string cid, hkaAnimationContainer ac, int loops, int maxFrames)>(rawTokens.Length);
        foreach (var rawTok in rawTokens) {
            var (cid, hkxBytes, comp, loops, maxFrames) = ClothQaRunner.ResolveClipToken(rawTok, opt.AnimDir, nr, comp0, arcCache);
            var hdoc = HavokFile.Read(hkxBytes, nr, comp);
            var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First();
            rawAnims.Add((cid, ac, loops, maxFrames));
        }
        var decodedArr = new ClothQaRunner.DecodedClip[rawAnims.Count];
        Parallel.For(0, rawAnims.Count, pOpts, idx => {
            var it = rawAnims[idx];
            decodedArr[idx] = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(it.cid, it.ac, srcSkel, dstSkel, it.loops, innerParallelThreads: 1, maxFrames: it.maxFrames);
        });
        var clips = decodedArr.ToList();
        int totalFrames = clips.Sum(c => c.NumFrames);

        // Build per-frame invRoot, pelvis, targetRefMinY, refBoxMin/Max, and frameToEvalIdx map
        var flatSkelW = new Matrix4x4[totalFrames][];
        var flatInvRoot = new Matrix4x4[totalFrames];
        var pelvisPos = new Vector3[totalFrames];
        var targetRefMinY = new float[totalFrames];
        var refBoxMin = new Vector3[totalFrames];
        var refBoxMax = new Vector3[totalFrames];
        var frameToEvalIdx = new int[totalFrames];
        Array.Fill(frameToEvalIdx, -1);

        var clipInfos = new List<ClipInfo>(clips.Count);
        int curGf = 0, curEf = 0;
        foreach (var dc in clips) {
            int efStart = curEf;
            for (int f = 0; f < dc.NumFrames; f++) {
                flatSkelW[curGf] = dc.WorldPoses[f];
                flatInvRoot[curGf] = Matrix4x4.CreateTranslation(-dc.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dc.RootYaws[f]);
                pelvisPos[curGf] = (pelvisIdx >= 0 && pelvisIdx < flatSkelW[curGf].Length)
                    ? Vector3.Transform(flatSkelW[curGf][pelvisIdx].Translation, flatInvRoot[curGf])
                    : new Vector3(0f, 0.90f, 0f);
                if ((f % stride) == 0) frameToEvalIdx[curGf] = curEf++;
                curGf++;
            }
            clipInfos.Add(new ClipInfo {
                Name = dc.Name,
                StartFrame = curGf - dc.NumFrames,
                NumFrames = dc.NumFrames,
                IsIdle = IsIdleClipName(dc.Name),
                IsTurn = IsTurnClipName(dc.Name),
                EvalStartIdx = efStart,
                EvalCount = curEf - efStart,
            });
        }
        int nEvalFrames = curEf;

        for (int fr = 0; fr < totalFrames; fr++) {
            targetProbeRt.EvalOp0Public(flatSkelW[fr]);
            var invR = flatInvRoot[fr];
            Vector3 bMin = new(float.PositiveInfinity), bMax = new(float.NegativeInfinity);
            float refMinY = float.PositiveInfinity;
            for (int i = 0; i < targetProbeRt.NumP; i++) {
                var q = Vector3.Transform(targetProbeRt.RefP[i], invR);
                if (q.Y < refMinY) refMinY = q.Y;
                bMin = Vector3.Min(bMin, q); bMax = Vector3.Max(bMax, q);
            }
            targetRefMinY[fr] = float.IsFinite(refMinY) ? refMinY : 0f;
            var padV = new Vector3(0.75f, 0.75f, 0.75f);
            refBoxMin[fr] = bMin - padV; refBoxMax[fr] = bMax + padV;
        }

        // Skin static body + simulate background cloths ONCE
        int nNodes = flv.Nodes.Count;
        var flvInvBind = new Matrix4x4[nNodes];
        var flvNodeToHkx = new int[nNodes];
        for (int i = 0; i < nNodes; i++) {
            flvNodeToHkx[i] = dstSkelMap.TryGetValue(flv.Nodes[i].Name, out int bi) ? bi : -1;
            if (flvNodeToHkx[i] >= 0) Matrix4x4.Invert(dstRefW[flvNodeToHkx[i]], out flvInvBind[i]);
            else flvInvBind[i] = Matrix4x4.Identity;
        }
        var skinMeshes = new List<int>();
        for (int m = 0; m < flv.Meshes.Count; m++) {
            if (flv.Meshes[m].Vertices.Count > 0 && flv.Meshes[m].FaceSets[0].Indices.Count > 0 && !clothMeshSet.Contains(m))
                skinMeshes.Add(m);
        }
        var flatSkinMats = new Matrix4x4[totalFrames][];
        Parallel.For(0, totalFrames, pOpts, fr => {
            var skelW = flatSkelW[fr]; var invR = flatInvRoot[fr];
            var sm = new Matrix4x4[nNodes];
            for (int ni = 0; ni < nNodes; ni++) {
                int bi = flvNodeToHkx[ni];
                sm[ni] = bi >= 0 ? (flvInvBind[ni] * skelW[bi] * invR) : invR;
            }
            flatSkinMats[fr] = sm;
        });

        var staticSlots = new List<int>();
        var bgClothSlots = new List<int>();
        var bgClothNames = new List<string>();
        var bgMeshSlots = new ClothQaGpuRadar.BgMeshData[skinMeshes.Count + (opt.EnableClothCloth ? Math.Max(0, allCloths.Count - 1) : 0)];
        var bgTasks = new List<Action>();

        for (int sIdx = 0; sIdx < skinMeshes.Count; sIdx++) {
            int slot = sIdx; int mi = skinMeshes[sIdx];
            staticSlots.Add(slot);
            bgTasks.Add(() => {
                var m = flv.Meshes[mi];
                int nv = m.Vertices.Count;
                var vertsBuf = new float[totalFrames * nv * 3];
                var n0a = new int[nv]; var n1a = new int[nv]; var n2a = new int[nv]; var n3a = new int[nv];
                var w0a = new float[nv]; var w1a = new float[nv]; var w2a = new float[nv]; var w3a = new float[nv];
                var posA = new Vector3[nv];
                for (int i = 0; i < nv; i++) {
                    var v = m.Vertices[i]; posA[i] = v.Position;
                    int n0 = v.BoneIndices[0], n1 = v.BoneIndices[1], n2 = v.BoneIndices[2], n3 = v.BoneIndices[3];
                    float w0 = (n0 >= 0 && n0 < nNodes && flvNodeToHkx[n0] >= 0 && v.BoneWeights[0] > 1e-5f) ? v.BoneWeights[0] : 0f;
                    float w1 = (n1 >= 0 && n1 < nNodes && flvNodeToHkx[n1] >= 0 && v.BoneWeights[1] > 1e-5f) ? v.BoneWeights[1] : 0f;
                    float w2 = (n2 >= 0 && n2 < nNodes && flvNodeToHkx[n2] >= 0 && v.BoneWeights[2] > 1e-5f) ? v.BoneWeights[2] : 0f;
                    float w3 = (n3 >= 0 && n3 < nNodes && flvNodeToHkx[n3] >= 0 && v.BoneWeights[3] > 1e-5f) ? v.BoneWeights[3] : 0f;
                    float wSum = w0 + w1 + w2 + w3;
                    if (wSum > 1e-4f) { float invW = 1f / wSum; w0 *= invW; w1 *= invW; w2 *= invW; w3 *= invW; }
                    else { w0 = w1 = w2 = w3 = 0f; }
                    n0a[i] = w0 > 0f ? n0 : -1; n1a[i] = w1 > 0f ? n1 : -1;
                    n2a[i] = w2 > 0f ? n2 : -1; n3a[i] = w3 > 0f ? n3 : -1;
                    w0a[i] = w0; w1a[i] = w1; w2a[i] = w2; w3a[i] = w3;
                }
                for (int fr = 0; fr < totalFrames; fr++) {
                    var sm = flatSkinMats[fr]; var invR = flatInvRoot[fr];
                    int fOff = fr * nv * 3;
                    for (int i = 0; i < nv; i++) {
                        Vector3 q;
                        if (n0a[i] >= 0 || n1a[i] >= 0 || n2a[i] >= 0 || n3a[i] >= 0) {
                            q = Vector3.Zero;
                            if (n0a[i] >= 0) q += Vector3.Transform(posA[i], sm[n0a[i]]) * w0a[i];
                            if (n1a[i] >= 0) q += Vector3.Transform(posA[i], sm[n1a[i]]) * w1a[i];
                            if (n2a[i] >= 0) q += Vector3.Transform(posA[i], sm[n2a[i]]) * w2a[i];
                            if (n3a[i] >= 0) q += Vector3.Transform(posA[i], sm[n3a[i]]) * w3a[i];
                        } else q = Vector3.Transform(posA[i], invR);
                        vertsBuf[fOff + i * 3] = q.X; vertsBuf[fOff + i * 3 + 1] = q.Y; vertsBuf[fOff + i * 3 + 2] = q.Z;
                    }
                }
                var tList = m.FaceSets[0].Triangulate(false, false);
                var tArr = new int[tList.Count];
                for (int i = 0; i < tArr.Length; i++) tArr[i] = tList[i];
                bgMeshSlots[slot] = new ClothQaGpuRadar.BgMeshData { MeshIndex = mi, IsCloth = false, NumVerts = nv, NumTris = tArr.Length / 3, VertsFlat = vertsBuf, Tris = tArr };
            });
        }

        if (opt.EnableClothCloth) {
            int nextSlot = skinMeshes.Count;
            for (int cIdx = 0; cIdx < allCloths.Count; cIdx++) {
                if (cIdx == targetIdx) continue;
                int slot = nextSlot++;
                bgClothSlots.Add(slot);
                var (cd, mi) = allCloths[cIdx];
                bgClothNames.Add(cd.m_name);
                bgTasks.Add(() => {
                    var m = flv.Meshes[mi];
                    var rt = new ClothQaRunner.ClothSimRuntime(cd, mi, m);
                    rt.FallbackTmBoneIdx = pelvisIdx;
                    int nv = rt.NumDispV;
                    var vertsBuf = new float[totalFrames * nv * 3];
                    int outF = 0;
                    foreach (var dc in clips) {
                        rt.ResetToPose(dc.WorldPoses[0]);
                        for (int s = 0; s < 30; s++) rt.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);
                        for (int f = 0; f < dc.NumFrames; f++) {
                            rt.Step(dc.WorldPoses[f], 1f / 60f, updateDisplay: true);
                            var invR = flatInvRoot[outF];
                            int dOff = outF * nv * 3;
                            for (int i = 0; i < nv; i++) {
                                var q = Vector3.Transform(rt.DispOut[i], invR);
                                vertsBuf[dOff + i * 3] = q.X; vertsBuf[dOff + i * 3 + 1] = q.Y; vertsBuf[dOff + i * 3 + 2] = q.Z;
                            }
                            outF++;
                        }
                    }
                    var tList = m.FaceSets[0].Triangulate(false, false);
                    var tArr = new int[tList.Count];
                    for (int i = 0; i < tArr.Length; i++) tArr[i] = tList[i];
                    var ex = opt.EnableRootExempt ? rt.ComputeRootExemptTris(tArr) : null;
                    bgMeshSlots[slot] = new ClothQaGpuRadar.BgMeshData { MeshIndex = mi, IsCloth = true, Name = cd.m_name, NumVerts = nv, NumTris = tArr.Length / 3, VertsFlat = vertsBuf, Tris = tArr, RootExempt = ex };
                });
            }
        }
        Parallel.ForEach(bgTasks, pOpts, act => act());
        var allBgMeshes = bgMeshSlots.ToList();

        // Compute per-frame BodyMinY from static body meshes
        var bodyMinY = new float[totalFrames];
        Parallel.For(0, totalFrames, pOpts, fr => {
            float bMinY = float.PositiveInfinity;
            for (int k = 0; k < staticSlots.Count; k++) {
                var bm = allBgMeshes[staticSlots[k]];
                int fOff = fr * bm.NumVerts * 3;
                for (int i = 0; i < bm.NumVerts; i++) {
                    float y = bm.VertsFlat[fOff + i * 3 + 1];
                    if (y < bMinY) bMinY = y;
                }
            }
            bodyMinY[fr] = float.IsFinite(bMinY) ? bMinY : 0f;
        });

        // Build Physics GPU pack & check exact on-chip __local memory eligibility
        var physPack = ClothQaGpuBatch.BuildGpuPack(targetProbeRt, dstRefW, clips, pelvisIdx, bodyMinY, targetRefMinY, frameToEvalIdx, nEvalFrames);
        if (!ClothQaGpuBatch.CheckGpuEligibility(dev, physPack, lws, maxGpuP, out _, out string fbReason)) {
            physPack.Dispose();
            dev.Dispose();
            return BuildCpuFallback(fbReason);
        }
        physPack.UploadAll(dev);

        // Build Radar GPU pack (fp32 narrow-phase confirmed by Gate 1)
        var targetTriList = targetFlvMesh.FaceSets[0].Triangulate(false, false);
        var targetTris = new int[targetTriList.Count];
        for (int i = 0; i < targetTris.Length; i++) targetTris[i] = targetTriList[i];
        var targetExempt = opt.EnableRootExempt ? targetProbeRt.ComputeRootExemptTris(targetTris) : null;
        var radarPack = ClothQaGpuRadar.BuildRadarPack(targetProbeRt, targetFlvMesh, targetTris, targetExempt,
            allBgMeshes, staticSlots, bgClothSlots, clips, flatInvRoot, pelvisPos, refBoxMin, refBoxMax, stride, pOpts);
        radarPack.UploadAll(dev);
        var radarKp = new ClothQaGpuRadar.RadarKernelPair(dev, ""); // fp32 narrow-phase

        var authoredMeta = new {
            name = targetProbeRt.Name,
            numParticles = targetProbeRt.NumP,
            numDispVerts = targetProbeRt.NumDispV,
            numTris = targetTris.Length / 3,
            authoredTmEnabled = targetProbeRt.Sim.m_transferMotionEnabled,
            authoredTmTransEnabled = targetProbeRt.Sim.m_transferMotionData.m_transferTranslationMotion,
            authoredTmMinSpeed = targetProbeRt.Sim.m_transferMotionData.m_minTranslationSpeed,
            authoredTmMaxSpeed = targetProbeRt.Sim.m_transferMotionData.m_maxTranslationSpeed,
            authoredTmMinBlend = targetProbeRt.Sim.m_transferMotionData.m_minTranslationBlend,
            authoredTmMaxBlend = targetProbeRt.Sim.m_transferMotionData.m_maxTranslationBlend,
            authoredTmRotEnabled = targetProbeRt.Sim.m_transferMotionData.m_transferRotationMotion,
            authoredTmRotMinSpeed = targetProbeRt.Sim.m_transferMotionData.m_minRotationSpeed,
            authoredTmRotMaxSpeed = targetProbeRt.Sim.m_transferMotionData.m_maxRotationSpeed,
            authoredTmRotMinBlend = targetProbeRt.Sim.m_transferMotionData.m_minRotationBlend,
            authoredTmRotMaxBlend = targetProbeRt.Sim.m_transferMotionData.m_maxRotationBlend,
            authoredDamping = targetProbeRt.Sim.m_simulationInfo.m_globalDampingPerSecond,
            authoredGravityY = targetProbeRt.Sim.m_simulationInfo.m_gravity.Y,
            authoredSubSteps = targetProbeRt.AuthoredSubSteps,
            authoredLinkStiffMean = Math.Round(targetProbeRt.AuthoredLinkStiffMean, 4),
            authoredBendStiffMean = Math.Round(targetProbeRt.AuthoredBendStiffMean, 4),
            authoredStretchStiffMean = Math.Round(targetProbeRt.AuthoredStretchStiffMean, 4),
            authoredLrStiff = Math.Round(targetProbeRt.AuthoredLrStiff, 4),
            colliders = Enumerable.Range(0, targetProbeRt.Sim.m_perInstanceCollidables.Count).Select(ci => {
                var col = targetProbeRt.Sim.m_perInstanceCollidables[ci];
                int bi = (int)targetProbeRt.Sim.m_collidableTransformMap.m_transformIndices[ci];
                var refWm = targetProbeRt.Sim.m_collidableTransformMap.m_offsets[ci] * dstRefW[bi];
                var wA = Vector3.Transform(targetProbeRt.ColEffLocalA[ci], refWm);
                var wB = Vector3.Transform(targetProbeRt.ColEffLocalB[ci], refWm);
                var mid = (wA + wB) * 0.5f;
                int ct = targetProbeRt.ColTypes[ci];
                return new {
                    index = ci,
                    name = col.m_name ?? $"col_{ci}",
                    bone = (bi >= 0 && bi < dstSkel.m_bones.Count) ? dstSkel.m_bones[bi].m_name : "",
                    type = ct == 2 ? "tapered" : (ct == 1 ? "capsule" : (ct == 0 ? "sphere" : "unknown")),
                    enabled = targetProbeRt.CollidableEnabled[ci],
                    radiusA = Math.Round(targetProbeRt.ColRadA[ci], 4),
                    radiusB = Math.Round(targetProbeRt.ColRadB[ci], 4),
                    refCenter = new[] { Math.Round(mid.X, 4), Math.Round(mid.Y, 4), Math.Round(mid.Z, 4) },
                };
            }).ToList(),
        };

        sw.Stop();
        return new GpuEvalSession {
            IsCpuFallback = false,
            TargetClothName = targetCd.m_name,
            BgClothNames = bgClothNames,
            Clips = clipInfos,
            TotalFrames = totalFrames,
            RadarStride = stride,
            LocalWorkSize = lws,
            ChunkCands = opt.ChunkCands,
            MaxGpuParticles = maxGpuP,
            UseColorParallel = !opt.UseStrictOrder,
            MaxThreads = maxThreads,
            InitMs = sw.ElapsedMilliseconds,
            PelvisIdx = pelvisIdx,
            TargetAuthoredMeta = authoredMeta,
            DeviceName = dev.DeviceName,
            ProbeRt = targetProbeRt,
            Dev = dev,
            PhysPack = physPack,
            RadarPack = radarPack,
            RadarKp = radarKp,
        };
    }

    static (object[] results, double physKernMs, double skinKernMs, double radarKernMs, double wallMs, double hostCpuPct) EvaluateBatchOnGpu(
        GpuEvalSession sess, List<ClothQaBatchEval.CandidateSpec> cands)
    {
        int nC = cands.Count;
        if (nC == 0) return (Array.Empty<object>(), 0, 0, 0, 0, 0);

        for (int i = 0; i < nC; i++) ValidateRedlines(cands[i].Overrides, cands[i].Id ?? $"cand_{i}");

        if (sess.IsCpuFallback) {
            var swFb = Stopwatch.StartNew();
            var fbRes = ClothQaBatchEval.EvaluateBatchParallel(sess.CpuFallbackSession, cands);
            swFb.Stop();
            return (fbRes, 0, 0, 0, swFb.Elapsed.TotalMilliseconds, 0);
        }

        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var swWall = Stopwatch.StartNew();

        sess.EnsureEvalSimCapacity(nC);
        var benchCands = new List<ClothQaGpuBatch.BenchCandidate>(nC);
        for (int i = 0; i < nC; i++) benchCands.Add(new ClothQaGpuBatch.BenchCandidate { Id = cands[i].Id ?? $"cand_{i}", Overrides = cands[i].Overrides });

        // Kernel 1: GPU Cloth Physics -> writes sampled simPos directly into VRAM (sess.EvalSimBuffer)
        var phys = ClothQaGpuBatch.DispatchGpuBatch(
            sess.Dev, sess.PhysPack, sess.ProbeRt, sess.PelvisIdx, benchCands,
            sess.LocalWorkSize, dumpMode: false, useColorParallel: sess.UseColorParallel,
            maxGpuParticles: sess.MaxGpuParticles, bEvalSimPosOut: sess.EvalSimBuffer);

        // Kernel 2a + 2b: Zero-PCIe-Copy OP[3] Skinning + fp32 Uniform-Grid Dual-Track Radar
        var rad = ClothQaGpuRadar.DispatchRadarFromDeviceSimPos(
            sess.Dev, sess.RadarKp, sess.RadarPack, sess.EvalSimBuffer, nC, sess.LocalWorkSize, sess.ChunkCands);

        swWall.Stop();
        double wallMs = swWall.Elapsed.TotalMilliseconds;
        double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
        double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;

        // Assemble ClothQaBatchEval-identical result objects
        int nClips = sess.Clips.Count;
        int nEf = sess.RadarPack.NEvalFrames;
        int nDyn = sess.PhysPack.NDyn;
        int tf = Math.Max(1, sess.TotalFrames);
        var stepW = sess.RadarPack.EvalStepWeights;
        var results = new object[nC];
        var mergedHist = new uint[192];
        double perCandMs = wallMs / Math.Max(1, nC);

        for (int ci = 0; ci < nC; ci++) {
            var st = phys.Stats[ci];
            bool exploded = st.NanOrExplodeFrames > 0;
            bool ok = !exploded;

            // Merge per-clip histograms for P95 quantiles
            Array.Clear(mergedHist, 0, 192);
            for (int cIdx = 0; cIdx < nClips; cIdx++) {
                int hBase = (ci * nClips + cIdx) * 192;
                for (int b = 0; b < 192; b++) mergedHist[b] += phys.ClipHists[hBase + b];
            }
            double jitP95Mm = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 0, 64, 0.0, 1.0, 0.95, st.JitterMaxMm);
            double visStrP95 = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 64, 64, 0.80, 0.04, 0.95, 4.00);
            double hemP95Mm = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 128, 64, 0.0, 25.0, 0.95, st.HemLiftMaxMm);
            double restBulgeP95Mm = nDyn > 0 ? QuantileSlice(phys.RestBulgeDyn, ci * nDyn, nDyn, 0.95) : 0.0;

            // Aggregate per-clip & overall radar stats (exact stride-weighted streak logic matching ClothQaBatchEval)
            int gBodyHitF = 0, gBodyMaxStk = 0, gBodyStkGe4 = 0;
            double gBodyAreaSum = 0, gBodyAreaPeak = 0, gBodyCoarseSum = 0, gBodyCoarsePeak = 0;
            int gClothHitF = 0, gClothMaxStk = 0, gClothStkGe4 = 0;
            double gClothAreaSum = 0, gClothAreaPeak = 0, gClothCoarseSum = 0, gClothCoarsePeak = 0;

            var perClipList = new List<object>(nClips);
            int radCandBase = ci * nEf;

            for (int cIdx = 0; cIdx < nClips; cIdx++) {
                var cm = sess.Clips[cIdx];
                var cs = phys.ClipStats[ci * nClips + cIdx];
                int cBHits = 0, cBCur = 0, cBMax = 0, cBGe4 = 0;
                double cBArea = 0, cBPeak = 0, cBCoarse = 0, cBCoarsePeak = 0;
                int cCHits = 0, cCCur = 0, cCMax = 0, cCGe4 = 0;
                double cCArea = 0, cCPeak = 0, cCCoarse = 0, cCCoarsePeak = 0;

                if (!exploded) {
                    int efEnd = cm.EvalStartIdx + cm.EvalCount;
                    for (int ef = cm.EvalStartIdx; ef < efEnd; ef++) {
                        var ro = rad.OutByCandFrame[radCandBase + ef];
                        int w = stepW[ef];
                        if (ro.BodyHits > 0) {
                            cBHits += w; gBodyHitF += w;
                            cBCur += w;
                            if (cBCur > cBMax) cBMax = cBCur;
                            if (cBCur > gBodyMaxStk) gBodyMaxStk = cBCur;
                            cBArea += ro.BodyAreaCm2 * w; gBodyAreaSum += ro.BodyAreaCm2 * w;
                            if (ro.BodyAreaCm2 > cBPeak) cBPeak = ro.BodyAreaCm2;
                            if (ro.BodyAreaCm2 > gBodyAreaPeak) gBodyAreaPeak = ro.BodyAreaCm2;
                            cBCoarse += ro.BodyCoarseCm2 * w; gBodyCoarseSum += ro.BodyCoarseCm2 * w;
                            if (ro.BodyCoarseCm2 > cBCoarsePeak) cBCoarsePeak = ro.BodyCoarseCm2;
                            if (ro.BodyCoarseCm2 > gBodyCoarsePeak) gBodyCoarsePeak = ro.BodyCoarseCm2;
                        } else {
                            if (cBCur >= 4) { cBGe4 += cBCur; gBodyStkGe4 += cBCur; }
                            cBCur = 0;
                        }
                        if (ro.ClothHits > 0) {
                            cCHits += w; gClothHitF += w;
                            cCCur += w;
                            if (cCCur > cCMax) cCMax = cCCur;
                            if (cCCur > gClothMaxStk) gClothMaxStk = cCCur;
                            cCArea += ro.ClothAreaCm2 * w; gClothAreaSum += ro.ClothAreaCm2 * w;
                            if (ro.ClothAreaCm2 > cCPeak) cCPeak = ro.ClothAreaCm2;
                            if (ro.ClothAreaCm2 > gClothAreaPeak) gClothAreaPeak = ro.ClothAreaCm2;
                            cCCoarse += ro.ClothCoarseCm2 * w; gClothCoarseSum += ro.ClothCoarseCm2 * w;
                            if (ro.ClothCoarseCm2 > cCCoarsePeak) cCCoarsePeak = ro.ClothCoarseCm2;
                            if (ro.ClothCoarseCm2 > gClothCoarsePeak) gClothCoarsePeak = ro.ClothCoarseCm2;
                        } else {
                            if (cCCur >= 4) { cCGe4 += cCCur; gClothStkGe4 += cCCur; }
                            cCCur = 0;
                        }
                    }
                    if (cBCur >= 4) { cBGe4 += cBCur; gBodyStkGe4 += cBCur; }
                    if (cCCur >= 4) { cCGe4 += cCCur; gClothStkGe4 += cCCur; }
                }

                perClipList.Add(new {
                    name = cm.Name,
                    frames = cm.NumFrames,
                    is_idle = cm.IsIdle,
                    is_turn = cm.IsTurn,
                    nan_or_explode_frames = cs.NanOrExplodeFrames,
                    body_hit_frames = Math.Min(cm.NumFrames, cBHits),
                    body_area_sum_cm2 = R4(cBArea),
                    body_area_peak_cm2 = R4(cBPeak),
                    body_coarse_vis_sum = R4(cBCoarse),
                    body_coarse_vis_peak = R4(cBCoarsePeak),
                    body_max_streak_frames = Math.Min(cm.NumFrames, cBMax),
                    body_streak_ge4_frames = Math.Min(cm.NumFrames, cBGe4),
                    cloth_hit_frames = Math.Min(cm.NumFrames, cCHits),
                    cloth_area_sum_cm2 = R4(cCArea),
                    cloth_area_peak_cm2 = R4(cCPeak),
                    cloth_coarse_vis_sum = R4(cCCoarse),
                    cloth_coarse_vis_peak = R4(cCCoarsePeak),
                    cloth_max_streak_frames = Math.Min(cm.NumFrames, cCMax),
                    cloth_streak_ge4_frames = Math.Min(cm.NumFrames, cCGe4),
                    end_settle_err_mm = R4(cs.EndRmsMm),
                    end_cross_midline_ratio = R4(cs.TailSideTotal > 0 ? (double)cs.TailCrossCnt / cs.TailSideTotal : 0.0),
                });
            }

            bool hasIdle = st.HasIdleClip != 0;
            results[ci] = new {
                id = cands[ci].Id ?? $"cand_{ci}",
                ok = ok,
                exploded = exploded,
                eval_ms = Math.Round(perCandMs, 2),
                overrides = cands[ci].Overrides,
                overall = new {
                    total_frames = sess.TotalFrames,
                    radar_stride = sess.RadarStride,
                    nan_or_explode_frames = st.NanOrExplodeFrames,
                    max_particle_dist_from_pelvis_m = R4(st.MaxPelvisDistM),

                    body_hit_frames = Math.Min(tf, gBodyHitF),
                    body_hit_frame_ratio = R4(Math.Min(1.0, (double)gBodyHitF / tf)),
                    body_area_sum_cm2 = R4(gBodyAreaSum),
                    body_area_peak_cm2 = R4(gBodyAreaPeak),
                    body_coarse_vis_sum = R4(gBodyCoarseSum),
                    body_coarse_vis_peak = R4(gBodyCoarsePeak),
                    body_max_streak_frames = Math.Min(tf, gBodyMaxStk),
                    body_streak_ge4_frames = Math.Min(tf, gBodyStkGe4),

                    cloth_hit_frames = Math.Min(tf, gClothHitF),
                    cloth_hit_frame_ratio = R4(Math.Min(1.0, (double)gClothHitF / tf)),
                    cloth_area_sum_cm2 = R4(gClothAreaSum),
                    cloth_area_peak_cm2 = R4(gClothAreaPeak),
                    cloth_coarse_vis_sum = R4(gClothCoarseSum),
                    cloth_coarse_vis_peak = R4(gClothCoarsePeak),
                    cloth_max_streak_frames = Math.Min(tf, gClothMaxStk),
                    cloth_streak_ge4_frames = Math.Min(tf, gClothStkGe4),

                    lag_swing_mean_mm = R4(st.MotionLagMeanMm),
                    offset_from_ref_mean_mm = R4(st.MotionOffsetRefMeanMm),
                    rel_vel_mean_mps = R4(st.MotionRelVelMeanMps),
                    jitter_spike_p95_mm = R4(jitP95Mm),
                    jitter_spike_max_mm = R4(st.JitterMaxMm),

                    has_idle_clip = hasIdle,
                    idle_jitter_mean_mm = hasIdle ? (double?)R4(st.IdleJitterMeanMm) : null,
                    idle_jitter_max_mm = hasIdle ? (double?)R4(st.IdleJitterMaxMm) : null,
                    rest_bulge_mean_mm = R4(st.RestBulgeMeanMm),
                    rest_bulge_p95_mm = R4(restBulgeP95Mm),
                    rest_bulge_max_mm = R4(st.RestBulgeMaxMm),

                    visual_stretch_p95_ratio = R4(visStrP95),
                    fold_crease_ratio = R4(st.FoldCreaseRatio),
                    lr_lock_ratio = R4(st.LrTotalCount > 0 ? (double)st.LrLockCount / st.LrTotalCount : 0.0),

                    ground_pen_max_mm = R4(st.GroundPenMaxMm),
                    ground_pen_frames = st.GroundPenFrames,
                    ground_pen_excess_max_mm = R4(st.GroundExcessMaxMm),
                    ground_pen_excess_frames = st.GroundExcessFrames,
                    hem_lift_p95_mm = R4(hemP95Mm),
                    hem_lift_max_mm = R4(st.HemLiftMaxMm),
                    turn_recovery_err_mm = R4(st.TurnRecoveryErrMm),
                    turn_cross_midline_ratio = R4(st.TurnCrossMidlineRatio),
                },
                per_clip = perClipList,
            };
        }

        return (results, phys.KernelMs, rad.SkinKernelMs, rad.RadarKernelMs, wallMs, hostCpuPct);
    }

    // === Production JSONL Server / Batch File Mode (--gpu-batch-eval <file|->) ===
    public static int RunGpuBatchEval(GpuBatchEvalOptions opt) {
        bool serverMode = opt.BatchInputPath == "-";
        TextWriter origOut = Console.Out;
        if (serverMode) Console.SetOut(Console.Error);

        using var sess = CreateGpuSession(opt);
        var jsonCompact = new JsonSerializerOptions { WriteIndented = false };
        var jsonPretty = new JsonSerializerOptions { WriteIndented = true };

        if (serverMode) {
            var ready = new {
                status = "READY",
                schema_version = 1,
                backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
                device = sess.DeviceName,
                gpu_fallback = sess.IsCpuFallback,
                fallback_reason = sess.FallbackReason,
                cloth = sess.TargetClothName,
                bg_cloths = sess.BgClothNames,
                total_frames = sess.TotalFrames,
                radar_stride = sess.RadarStride,
                clips = sess.Clips.Select(c => new { name = c.Name, frames = c.NumFrames, is_idle = c.IsIdle, is_turn = c.IsTurn }).ToList(),
                threads = sess.MaxThreads,
                init_ms = sess.InitMs,
                authored = sess.TargetAuthoredMeta,
            };
            origOut.WriteLine(JsonSerializer.Serialize(ready, jsonCompact));
            origOut.Flush();

            string line;
            while ((line = Console.In.ReadLine()) != null) {
                line = line.Trim();
                if (line.Length == 0) continue;
                try {
                    using var reqDoc = JsonDocument.Parse(line);
                    var root = reqDoc.RootElement;
                    if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("cmd", out var cmdP)) {
                        string cmd = (cmdP.GetString() ?? "").Trim().ToLowerInvariant();
                        if (cmd is "quit" or "exit" or "stop") {
                            origOut.WriteLine("{\"status\":\"BYE\"}");
                            origOut.Flush();
                            break;
                        }
                    }
                    var cands = ClothQaBatchEval.ParseCandidatesJson(line);
                    var (res, pMs, sMs, rMs, wMs, cpuPct) = EvaluateBatchOnGpu(sess, cands);
                    var resp = new {
                        status = "OK",
                        backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
                        batch_ms = (long)Math.Round(wMs),
                        phys_kern_ms = Math.Round(pMs, 2),
                        skin_kern_ms = Math.Round(sMs, 2),
                        radar_kern_ms = Math.Round(rMs, 2),
                        host_cpu_pct = Math.Round(cpuPct, 2),
                        results = res,
                    };
                    origOut.WriteLine(JsonSerializer.Serialize(resp, jsonCompact));
                    origOut.Flush();
                } catch (Exception ex) {
                    var errResp = new { status = "ERROR", error = ex.Message };
                    origOut.WriteLine(JsonSerializer.Serialize(errResp, jsonCompact));
                    origOut.Flush();
                }
            }
            return 0;
        }

        // Single JSON batch file mode
        var fileCands = ClothQaBatchEval.ParseCandidatesJson(File.ReadAllText(opt.BatchInputPath));
        var (fRes, fpMs, fsMs, frMs, fwMs, fCpu) = EvaluateBatchOnGpu(sess, fileCands);
        var outObj = new {
            schema_version = 1,
            backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
            device = sess.DeviceName,
            cloth = sess.TargetClothName,
            total_frames = sess.TotalFrames,
            radar_stride = sess.RadarStride,
            init_ms = sess.InitMs,
            batch_ms = Math.Round(fwMs, 2),
            phys_kern_ms = Math.Round(fpMs, 2),
            skin_kern_ms = Math.Round(fsMs, 2),
            radar_kern_ms = Math.Round(frMs, 2),
            host_cpu_pct = Math.Round(fCpu, 2),
            results = fRes,
        };
        string outJson = JsonSerializer.Serialize(outObj, jsonPretty);
        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(opt.OutJsonPath, outJson);
            Console.WriteLine($"GPU_BATCH_EVAL_JSON: {opt.OutJsonPath} ({fileCands.Count} cands, wall={fwMs:F1}ms)");
        } else {
            Console.WriteLine(outJson);
        }
        return 0;
    }

    // === Gate 2: Full Pipeline (GPU Graph-Colored + GPU fp32 Radar) vs CPU 16T Exact Recall Benchmark ===
    static List<ClothQaBatchEval.CandidateSpec> BuildRealisticOptimizerPool(int count, int nCol) {
        var list = new List<ClothQaBatchEval.CandidateSpec>(count);
        var rng = new Random(20261229);
        list.Add(new ClothQaBatchEval.CandidateSpec { Id = "authored", Overrides = null });
        list.Add(new ClothQaBatchEval.CandidateSpec { Id = "tm_off_base", Overrides = new ClothQaRunner.ClothOverrides { TmEnable = false, TmRotEnable = false } });
        list.Add(new ClothQaBatchEval.CandidateSpec { Id = "iron_stiff", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.997f, GravityScale = 0.65f, StretchScale = 2.0f, BendScale = 2.4f, LocalRangeScale = 0.65f, TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f, TmMinBlend = 0.70f, TmMaxBlend = 0.85f, TmRotEnable = true, TmRotMinSpeed = 240f, TmRotMaxSpeed = 720f, TmRotMinBlend = 0f, TmRotMaxBlend = 0.65f } });
        list.Add(new ClothQaBatchEval.CandidateSpec { Id = "wild_soft", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.942f, GravityScale = 1.40f, StretchScale = 0.52f, BendScale = 0.36f, LocalRangeScale = 1.62f, TmEnable = false, TmRotEnable = false } });

        double loD = Math.Log10(0.003), hiD = Math.Log10(0.060);
        for (int i = list.Count; i < count; i++) {
            float damp = (float)Math.Round(1.0 - Math.Pow(10.0, loD + rng.NextDouble() * (hiD - loD)), 5);
            float strS = (float)Math.Round(0.50 + rng.NextDouble() * 1.70, 4);
            float bndS = (float)Math.Round(0.35 + rng.NextDouble() * 2.15, 4);
            float lrS = (float)Math.Round(0.65 + rng.NextDouble() * 1.00, 4);
            float gravS = (float)Math.Round(0.65 + rng.NextDouble() * 0.80, 4);
            float tmMax = (float)Math.Round(rng.NextDouble() * 0.85, 4);
            float tmRatio = (float)Math.Round(0.08 + rng.NextDouble() * 0.92, 4);
            float tmRot = (float)Math.Round(rng.NextDouble() * 0.70, 4);
            bool tOn = tmMax >= 0.02f;
            bool rOn = tmRot >= 0.02f;
            List<ClothQaRunner.ColliderPatch> patches = null;
            if (nCol > 0 && (i % 3 == 0)) {
                patches = new List<ClothQaRunner.ColliderPatch>();
                float dr = (float)Math.Round(-0.010 + rng.NextDouble() * 0.026, 4);
                float dz = (float)Math.Round(-0.014 + rng.NextDouble() * 0.028, 4);
                int maxP = Math.Min(nCol, 4);
                for (int c = 0; c < maxP; c++) {
                    patches.Add(new ClothQaRunner.ColliderPatch { Index = c, RadiusDeltaM = dr, OffsetZ = dz });
                }
            }
            list.Add(new ClothQaBatchEval.CandidateSpec {
                Id = $"cand_{i:D3}",
                Overrides = new ClothQaRunner.ClothOverrides {
                    Damping = damp,
                    StretchScale = strS,
                    BendScale = bndS,
                    LocalRangeScale = lrS,
                    GravityScale = gravS,
                    TmEnable = tOn || rOn,
                    TmMinSpeed = 1.5f,
                    TmMaxSpeed = 5.5f,
                    TmMinBlend = tOn ? (float)Math.Round(tmMax * tmRatio, 4) : 0f,
                    TmMaxBlend = tOn ? tmMax : 0f,
                    TmRotEnable = rOn,
                    TmRotMinSpeed = 240f,
                    TmRotMaxSpeed = 720f,
                    TmRotMinBlend = 0f,
                    TmRotMaxBlend = rOn ? tmRot : 0f,
                    ColliderPatches = patches,
                },
            });
        }
        return list;
    }

    public static int RunRecallBench(GpuRecallBenchOptions opt) {
        int nC = Math.Clamp(opt.CandidateCount, 16, 256);
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);

        using var gpuSess = CreateGpuSession(new GpuBatchEvalOptions {
            PartsBndPath = opt.PartsBndPath,
            AnimDir = opt.AnimDir,
            ClipsSpec = opt.ClipsSpec,
            SkeletonArchivePath = opt.SkeletonArchivePath,
            ResFolder = opt.ResFolder,
            OodlePath = opt.OodlePath,
            TargetClothName = opt.TargetClothName,
            EnableClothCloth = opt.EnableClothCloth,
            EnableRootExempt = opt.EnableRootExempt,
            RadarStride = opt.RadarStride,
            LocalWorkSize = opt.LocalWorkSize,
            ChunkCands = opt.ChunkCands,
            MaxGpuParticles = opt.MaxGpuParticles,
            UseStrictOrder = false,
            MaxThreads = maxThreads,
        });

        int nCol = gpuSess.ProbeRt != null ? gpuSess.ProbeRt.Sim.m_perInstanceCollidables.Count : 0;
        var cands = BuildRealisticOptimizerPool(nC, nCol);

        // Warmup 1 small call to exclude first-launch JIT/driver jitter
        _ = EvaluateBatchOnGpu(gpuSess, cands.Take(4).ToList());

        // Timed GPU Full Pipeline (Graph-Colored Physics + Zero-PCIe VRAM Pass-Through + fp32 Radar)
        var (gpuRes, physMs, skinMs, radMs, gpuWallMs, gpuCpuPct) = EvaluateBatchOnGpu(gpuSess, cands);

        // Timed CPU 16T Exact Reference (ClothQaBatchEval)
        var cpuSess = ClothQaBatchEval.CreateSession(new ClothQaBatchEval.BatchEvalOptions {
            PartsBndPath = opt.PartsBndPath,
            AnimDir = opt.AnimDir,
            ClipsSpec = opt.ClipsSpec,
            SkeletonArchivePath = opt.SkeletonArchivePath,
            ResFolder = opt.ResFolder,
            OodlePath = opt.OodlePath,
            TargetClothName = opt.TargetClothName,
            EnableClothCloth = opt.EnableClothCloth,
            EnableRootExempt = opt.EnableRootExempt,
            RadarStride = opt.RadarStride,
            MaxThreads = maxThreads,
        });
        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var swCpu = Stopwatch.StartNew();
        var cpuRes = ClothQaBatchEval.EvaluateBatchParallel(cpuSess, cands);
        swCpu.Stop();
        double cpuWallMs = swCpu.Elapsed.TotalMilliseconds;
        double cpuHostPct = cpuWallMs > 0.1 ? ((proc.TotalProcessorTime - cpu0).TotalMilliseconds / (cpuWallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;

        double speedup = gpuWallMs > 0.1 ? cpuWallMs / gpuWallMs : 0.0;
        Console.WriteLine($"\n=== Gate 2 Full Pipeline Timing ({gpuSess.TargetClothName}, {nC} cands x {gpuSess.TotalFrames}f, stride={opt.RadarStride}) ===");
        Console.WriteLine($"  GPU Init={gpuSess.InitMs}ms (CPU Init={cpuSess.InitMs}ms) | Device={gpuSess.DeviceName} | Fallback={gpuSess.IsCpuFallback}");
        Console.WriteLine($"  OpenCL GPU Full Pipeline : wall={gpuWallMs:F1}ms (phys={physMs:F1}ms + skin={skinMs:F1}ms + radar={radMs:F1}ms) | HostCPU={gpuCpuPct:F1}% | {nC / (gpuWallMs / 1000.0):F1} cand/s");
        Console.WriteLine($"  CPU {maxThreads}T Exact Eval     : wall={cpuWallMs:F1}ms | HostCPU={cpuHostPct:F1}% | {nC / (cpuWallMs / 1000.0):F1} cand/s");
        Console.WriteLine($"  End-to-End Speedup     : {speedup:F2}x (Host CPU {cpuHostPct:F1}% -> {gpuCpuPct:F1}%)");

        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var dump = new {
                cloth = gpuSess.TargetClothName,
                device = gpuSess.DeviceName,
                gpu_fallback = gpuSess.IsCpuFallback,
                candidate_count = nC,
                total_frames = gpuSess.TotalFrames,
                radar_stride = opt.RadarStride,
                gpu_init_ms = gpuSess.InitMs,
                cpu_init_ms = cpuSess.InitMs,
                gpu_wall_ms = Math.Round(gpuWallMs, 2),
                gpu_phys_kern_ms = Math.Round(physMs, 2),
                gpu_skin_kern_ms = Math.Round(skinMs, 2),
                gpu_radar_kern_ms = Math.Round(radMs, 2),
                gpu_host_cpu_pct = Math.Round(gpuCpuPct, 2),
                cpu_wall_ms = Math.Round(cpuWallMs, 2),
                cpu_host_cpu_pct = Math.Round(cpuHostPct, 2),
                speedup = Math.Round(speedup, 2),
                gpu_results = gpuRes,
                cpu_results = cpuRes,
            };
            File.WriteAllText(opt.OutJsonPath, JsonSerializer.Serialize(dump, new JsonSerializerOptions { WriteIndented = false }));
            Console.WriteLine($"GPU_RECALL_BENCH_JSON: {opt.OutJsonPath}");
        }
        return 0;
    }
}
// [Antigravity]
