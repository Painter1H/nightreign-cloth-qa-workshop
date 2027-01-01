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
        public string FullClipsSpec = "";       // Optional full-exam clips spec for single-process dual-exam fusion [Antigravity]
        public int FullRadarStride = 1;         // Default 60Hz stride=1 for full exam
        public string ExportBaseDir = "";       // Optional base_cache dir for GPU finals export (compatible with Blender 14-cam worker)
        public bool VisEnable = false;          // M3: enable in-VRAM OpenCL 14-cam visibility rasterizer [Antigravity]
        public string VisPreset = "RELEASE_FULL";
        public int VisFrameStride = 2;          // Default 30Hz (stride=2) matching Blender worker; supports 1..4
        public int Stage1VisCams = 0;           // M3: optional 4/6/14-cam lightweight visibility in Stage 1 short exam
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

    static List<string> ParseClipTokens(string spec) {
        var list = new List<string>();
        if (string.IsNullOrWhiteSpace(spec)) return list;
        char sep = spec.Contains(';') ? ';' : ',';
        foreach (var raw in spec.Split(sep, StringSplitOptions.RemoveEmptyEntries)) {
            string t = raw.Trim();
            if (t.Length > 0) list.Add(t);
        }
        return list;
    }

    static double QuantileList(List<float> list, double q) {
        if (list == null || list.Count == 0) return 1.0;
        list.Sort();
        double idx = Math.Clamp(q, 0.0, 1.0) * (list.Count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(list.Count - 1, lo + 1);
        double t = idx - lo;
        return list[lo] * (1.0 - t) + list[hi] * t;
    }

    sealed class ClipInfo {
        public string Name = "";
        public int UnionClipIdx;
        public int UnionStartFrame;
        public int StartFrame; // Logical frame start within this view
        public int NumFrames;
        public bool IsIdle;
        public bool IsTurn;
        public int EvalStartIdx;
        public int EvalCount;
        public int SlotInTaskMap;
    }

    sealed class ExamModeView : IDisposable {
        public string ModeName = "short";
        public List<ClipInfo> Clips = new();
        public int TotalFrames;
        public int RadarStride;
        public int NEvalFrames;
        public bool DefaultStrictOrder;
        public int[] EvalStepWeights = Array.Empty<int>();
        public int[] EvalLocalFrameInClip = Array.Empty<int>();
        public int[] EvalToUnionFrame = Array.Empty<int>();
        public int[] EvalDispMetricFlags = Array.Empty<int>();
        public ClothQaGpuBatch.GpuDispatchView PhysView;
        public IntPtr BufEvalToUnion;
        public IntPtr BufDispMetricFlags;

        public void Dispose() {
            if (PhysView != null) {
                if (PhysView.BufTaskClipMap != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(PhysView.BufTaskClipMap); PhysView.BufTaskClipMap = IntPtr.Zero; }
                if (PhysView.BufFrameToEvalIdx != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(PhysView.BufFrameToEvalIdx); PhysView.BufFrameToEvalIdx = IntPtr.Zero; }
            }
            if (BufEvalToUnion != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(BufEvalToUnion); BufEvalToUnion = IntPtr.Zero; }
            if (BufDispMetricFlags != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(BufDispMetricFlags); BufDispMetricFlags = IntPtr.Zero; }
        }
    }

    sealed class BgMeshExportMeta {
        public int MeshIndex;
        public string Material = "";
        public string Node = "";
        public bool IsCloth;
        public string ClothName = "";
        public ClothQaGpuRadar.BgMeshData Data;
    }

    sealed class GpuEvalSession : IDisposable {
        public bool IsCpuFallback;
        public string FallbackReason = "";
        public ClothQaBatchEval.BatchSession CpuFallbackSession;
        public ClothQaBatchEval.BatchSession CpuFallbackFullSession;
        public ClothQaBatchEval.BatchEvalOptions CpuFallbackFullOpts;

        public string PartsBndPath = "";
        public string TargetClothName = "";
        public string TargetMaterial = "";
        public string TargetNode = "";
        public int TargetFlverMeshIdx;
        public int TargetNumDispV;
        public int[] TargetTris;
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
        public ulong LocalMemBytes;
        public int PelvisIdx;
        public object TargetAuthoredMeta;
        public string DeviceName = "";

        // Single-process dual-exam views [Antigravity]
        public ExamModeView ShortView;
        public ExamModeView FullView;

        // Cached union host arrays for optional on-demand base_cache export & M3 visibility pre-bake
        public Vector3[] UnionPelvisPos;
        public Vector3[] TargetRefTightMin;
        public Vector3[] TargetRefTightMax;
        public List<BgMeshExportMeta> BgExportMeshes = new();
        public string ExportedBaseDir = "";
        public string DefaultVisPreset = "RELEASE_FULL";
        public int DefaultVisFrameStride = 2;
        public int DefaultStage1VisCams = 0;

        public ClothQaRunner.ClothSimRuntime ProbeRt;
        public ClothQaGpuBatch.OpenClDeviceContext Dev;
        public ClothQaGpuBatch.GpuHostPack PhysPack;
        public ClothQaGpuRadar.GpuRadarHostPack RadarPack;
        public ClothQaGpuRadar.RadarKernelPair RadarKp;
        public ClothQaGpuVisScan.VisKernelSet VisKernels;
        public ClothQaGpuVisScan.VisHostPack VisPack;

        // Reusable VRAM scratch for Kernel 1 -> Kernel 2a zero-PCIe pass-through
        IntPtr _bEvalSimPos = IntPtr.Zero;
        long _evalSimCapBytes = 0;

        public void EnsureEvalSimCapacity(int nC, int nEf) {
            long needBytes = (long)Math.Max(1, nC) * Math.Max(1, nEf) * PhysPack.NumP * 16L;
            if (needBytes <= _evalSimCapBytes && _bEvalSimPos != IntPtr.Zero) return;
            if (_bEvalSimPos != IntPtr.Zero) {
                ClothQaGpuBatch.Cl.clReleaseMemObject(_bEvalSimPos);
                _bEvalSimPos = IntPtr.Zero;
            }
            int capC = Math.Max(nC, 32);
            int capEf = Math.Max(nEf, RadarPack.NEvalFrames);
            long allocBytes = Math.Max(needBytes, (long)capC * capEf * PhysPack.NumP * 16L);
            _bEvalSimPos = ClothQaGpuBatch.Cl.CreateEmptyBuffer(Dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)allocBytes);
            _evalSimCapBytes = allocBytes;
        }

        public IntPtr EvalSimBuffer => _bEvalSimPos;

        public void Dispose() {
            if (_bEvalSimPos != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(_bEvalSimPos); _bEvalSimPos = IntPtr.Zero; }
            ShortView?.Dispose();
            FullView?.Dispose();
            VisPack?.Dispose();
            VisKernels?.Dispose();
            RadarKp?.Dispose();
            RadarPack?.Dispose();
            PhysPack?.Dispose();
            Dev?.Dispose();
        }
    }

    static ExamModeView BuildExamModeView(
        ClothQaGpuBatch.OpenClDeviceContext dev, string modeName,
        List<int> unionClipIndices, List<ClothQaRunner.DecodedClip> unionClips, int[] unionClipStartFrames,
        int unionTotalFrames, int stride, bool defaultStrictOrder)
    {
        stride = Math.Clamp(stride, 1, 4);
        var viewClips = new List<ClipInfo>(unionClipIndices.Count);
        var stepWList = new List<int>();
        var localFrList = new List<int>();
        var e2uList = new List<int>();
        var dFlagsList = new List<int>();
        var f2e = new int[unionTotalFrames + 1];
        Array.Fill(f2e, -1);

        int viewFrameCur = 0, evalCur = 0;
        foreach (int uci in unionClipIndices) {
            var dc = unionClips[uci];
            int uStart = unionClipStartFrames[uci];
            bool isIdle = IsIdleClipName(dc.Name);
            bool isTurn = IsTurnClipName(dc.Name);
            int efStart = evalCur;
            for (int f = 0; f < dc.NumFrames; f++) {
                if ((f % stride) == 0) {
                    int sw = Math.Min(stride, dc.NumFrames - f);
                    int ufr = uStart + f;
                    f2e[ufr] = evalCur++;
                    stepWList.Add(sw);
                    localFrList.Add(f);
                    e2uList.Add(ufr);
                    int flg = (sw << 16) | (!isIdle ? 2 : 0) | ((!isIdle && (f & 1) == 0) ? 1 : 0);
                    dFlagsList.Add(flg);
                }
            }
            viewClips.Add(new ClipInfo {
                Name = dc.Name,
                UnionClipIdx = uci,
                UnionStartFrame = uStart,
                StartFrame = viewFrameCur,
                NumFrames = dc.NumFrames,
                IsIdle = isIdle,
                IsTurn = isTurn,
                EvalStartIdx = efStart,
                EvalCount = evalCur - efStart,
            });
            viewFrameCur += dc.NumFrames;
        }

        // Longest-clip-first task schedule (matching PhysPack.TaskClipMap), appending -1 bind-pose rest task
        var order = Enumerable.Range(0, viewClips.Count).OrderByDescending(i => viewClips[i].NumFrames).ToList();
        var taskMap = new int[viewClips.Count + 1];
        for (int slot = 0; slot < order.Count; slot++) {
            int vcIdx = order[slot];
            viewClips[vcIdx].SlotInTaskMap = slot;
            taskMap[slot] = viewClips[vcIdx].UnionClipIdx;
        }
        taskMap[viewClips.Count] = -1;

        var e2uArr = e2uList.Count > 0 ? e2uList.ToArray() : new int[1];
        var dFlagsArr = dFlagsList.Count > 0 ? dFlagsList.ToArray() : new int[1];
        ulong ro = ClothQaGpuBatch.Cl.MEM_READ_ONLY;
        return new ExamModeView {
            ModeName = modeName,
            Clips = viewClips,
            TotalFrames = viewFrameCur,
            RadarStride = stride,
            NEvalFrames = evalCur,
            DefaultStrictOrder = defaultStrictOrder,
            EvalStepWeights = stepWList.ToArray(),
            EvalLocalFrameInClip = localFrList.ToArray(),
            EvalToUnionFrame = e2uArr,
            EvalDispMetricFlags = dFlagsArr,
            PhysView = new ClothQaGpuBatch.GpuDispatchView {
                NActiveClips = viewClips.Count,
                NEvalFrames = evalCur,
                BufTaskClipMap = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, taskMap),
                BufFrameToEvalIdx = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, f2e),
            },
            BufEvalToUnion = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, e2uArr),
            BufDispMetricFlags = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, dFlagsArr),
        };
    }

    static void ExportGpuBaseCache(GpuEvalSession sess, ExamModeView view, string baseDir) {
        if (string.IsNullOrWhiteSpace(baseDir) || view == null || sess.UnionPelvisPos == null) return;
        Directory.CreateDirectory(baseDir);

        // Build contiguous frame list for this view (handles full-view subset of union seamlessly)
        var viewFrames = new int[view.TotalFrames];
        int wf = 0;
        foreach (var cm in view.Clips) {
            for (int f = 0; f < cm.NumFrames; f++) viewFrames[wf++] = cm.UnionStartFrame + f;
        }

        var pelFlat = new float[view.TotalFrames * 3];
        for (int f = 0; f < view.TotalFrames; f++) {
            var p = sess.UnionPelvisPos[viewFrames[f]];
            pelFlat[f * 3 + 0] = p.X;
            pelFlat[f * 3 + 1] = p.Y;
            pelFlat[f * 3 + 2] = p.Z;
        }
        using (var fs = new FileStream(Path.Combine(baseDir, "pelvis_pos.f32"), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16))
            fs.Write(MemoryMarshal.AsBytes(pelFlat.AsSpan()));

        var meshesMeta = new List<object>(sess.BgExportMeshes.Count + 1);
        foreach (var bm in sess.BgExportMeshes) {
            string vf = $"mesh_{bm.MeshIndex}_verts.f32";
            string tf = $"mesh_{bm.MeshIndex}_tris.i32";
            int nv3 = bm.Data.NumVerts * 3;
            var slicedV = new float[view.TotalFrames * nv3];
            for (int f = 0; f < view.TotalFrames; f++) {
                Array.Copy(bm.Data.VertsFlat, viewFrames[f] * nv3, slicedV, f * nv3, nv3);
            }
            using (var fs = new FileStream(Path.Combine(baseDir, vf), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16))
                fs.Write(MemoryMarshal.AsBytes(slicedV.AsSpan()));
            using (var fs = new FileStream(Path.Combine(baseDir, tf), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16))
                fs.Write(MemoryMarshal.AsBytes(bm.Data.Tris.AsSpan()));
            meshesMeta.Add(new {
                meshIndex = bm.MeshIndex,
                material = bm.Material,
                node = bm.Node,
                isCloth = bm.IsCloth,
                clothName = bm.ClothName,
                numVerts = bm.Data.NumVerts,
                numTris = bm.Data.NumTris,
                vertsFile = vf,
                trisFile = tf,
            });
        }

        string tgtTf = $"mesh_{sess.TargetFlverMeshIdx}_tris.i32";
        string tgtVf = $"mesh_{sess.TargetFlverMeshIdx}_verts.f32";
        using (var fs = new FileStream(Path.Combine(baseDir, tgtTf), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16))
            fs.Write(MemoryMarshal.AsBytes(sess.TargetTris.AsSpan()));
        meshesMeta.Add(new {
            meshIndex = sess.TargetFlverMeshIdx,
            material = sess.TargetMaterial,
            node = sess.TargetNode,
            isCloth = true,
            clothName = sess.TargetClothName,
            numVerts = sess.TargetNumDispV,
            numTris = sess.TargetTris.Length / 3,
            vertsFile = tgtVf,
            trisFile = tgtTf,
        });

        var meta = new {
            solverVersion = "havok2018_exact_v3_gpu_dual_base",
            sourceParts = sess.PartsBndPath,
            fps = 60,
            totalFrames = view.TotalFrames,
            pelvisFile = "pelvis_pos.f32",
            clips = view.Clips.Select(c => new { name = c.Name, startFrame = c.StartFrame, endFrame = c.StartFrame + c.NumFrames - 1, frames = c.NumFrames }).ToList(),
            meshes = meshesMeta,
        };
        File.WriteAllText(Path.Combine(baseDir, "qa_meta.json"), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
        sess.ExportedBaseDir = baseDir;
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
        var secondaryClothMeshes = new List<int>();
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            var (mi, allDisps) = ClothQaRunner.MatchClothDisplayMeshes(cd, flv);
            if (mi < 0) continue;
            allCloths.Add((cd, mi));
            foreach (int dmi in allDisps) {
                clothMeshSet.Add(dmi);
                if (dmi != mi) secondaryClothMeshes.Add(dmi);
            }
        }
        if (secondaryClothMeshes.Count > 0)
            Console.Error.WriteLine($"[GPU-Pipeline] Excluded {secondaryClothMeshes.Count} secondary cloth display mesh(es) from static body: [{string.Join(",", secondaryClothMeshes)}]");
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
            bool hasFullSpec = !string.IsNullOrWhiteSpace(opt.FullClipsSpec);
            int fullStride = Math.Clamp(opt.FullRadarStride, 1, 4);
            var cpuSess = ClothQaBatchEval.CreateSession(new ClothQaBatchEval.BatchEvalOptions {
                PartsBndPath = opt.PartsBndPath,
                AnimDir = opt.AnimDir,
                ClipsSpec = opt.ClipsSpec,
                ExportBaseDir = hasFullSpec ? "" : opt.ExportBaseDir,
                SkeletonArchivePath = opt.SkeletonArchivePath,
                ResFolder = opt.ResFolder,
                OodlePath = opt.OodlePath,
                TargetClothName = opt.TargetClothName,
                EnableClothCloth = opt.EnableClothCloth,
                EnableRootExempt = opt.EnableRootExempt,
                RadarStride = stride,
                MaxThreads = maxThreads,
            });
            ClothQaBatchEval.BatchEvalOptions fullFbOpt = hasFullSpec ? new ClothQaBatchEval.BatchEvalOptions {
                PartsBndPath = opt.PartsBndPath,
                AnimDir = opt.AnimDir,
                ClipsSpec = opt.FullClipsSpec,
                ExportBaseDir = opt.ExportBaseDir,
                SkeletonArchivePath = opt.SkeletonArchivePath,
                ResFolder = opt.ResFolder,
                OodlePath = opt.OodlePath,
                TargetClothName = opt.TargetClothName,
                EnableClothCloth = opt.EnableClothCloth,
                EnableRootExempt = opt.EnableRootExempt,
                RadarStride = fullStride,
                MaxThreads = maxThreads,
            } : null;
            sw.Stop();
            return new GpuEvalSession {
                IsCpuFallback = true,
                FallbackReason = reason,
                CpuFallbackSession = cpuSess,
                CpuFallbackFullOpts = fullFbOpt,
                PartsBndPath = opt.PartsBndPath,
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
        var shortTokens = ParseClipTokens(opt.ClipsSpec);
        var fullTokens = ParseClipTokens(opt.FullClipsSpec);
        var unionTokens = new List<string>();
        var tokenToUnionIdx = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var shortUnionIndices = new List<int>(shortTokens.Count);
        foreach (var tok in shortTokens) {
            if (!tokenToUnionIdx.TryGetValue(tok, out int ui)) {
                ui = unionTokens.Count;
                tokenToUnionIdx[tok] = ui;
                unionTokens.Add(tok);
            }
            shortUnionIndices.Add(ui);
        }
        var fullUnionIndices = new List<int>(fullTokens.Count);
        foreach (var tok in fullTokens) {
            if (!tokenToUnionIdx.TryGetValue(tok, out int ui)) {
                ui = unionTokens.Count;
                tokenToUnionIdx[tok] = ui;
                unionTokens.Add(tok);
            }
            fullUnionIndices.Add(ui);
        }

        var rawAnims = new List<(string cid, hkaAnimationContainer ac, int loops, int maxFrames)>(unionTokens.Count);
        foreach (var rawTok in unionTokens) {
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
        ClothQaRunner.AttachWarmupBlendPoses(clips, dstSkel, dstRefW); // [Antigravity]
        int totalFrames = clips.Sum(c => c.NumFrames);

        // Build per-frame invRoot, pelvis, targetRefMinY, refBoxMin/Max across the deduplicated UNION
        var flatSkelW = new Matrix4x4[totalFrames][];
        var flatInvRoot = new Matrix4x4[totalFrames];
        var pelvisPos = new Vector3[totalFrames];
        var targetRefMinY = new float[totalFrames];
        var targetRefTightMin = new Vector3[totalFrames];
        var targetRefTightMax = new Vector3[totalFrames];
        var refBoxMin = new Vector3[totalFrames];
        var refBoxMax = new Vector3[totalFrames];
        var unionFrameIdentity = new int[totalFrames];
        var unionClipStartFrames = new int[clips.Count];

        int curGf = 0;
        for (int uci = 0; uci < clips.Count; uci++) {
            var dc = clips[uci];
            unionClipStartFrames[uci] = curGf;
            for (int f = 0; f < dc.NumFrames; f++) {
                flatSkelW[curGf] = dc.WorldPoses[f];
                flatInvRoot[curGf] = Matrix4x4.CreateTranslation(-dc.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dc.RootYaws[f]);
                pelvisPos[curGf] = (pelvisIdx >= 0 && pelvisIdx < flatSkelW[curGf].Length)
                    ? Vector3.Transform(flatSkelW[curGf][pelvisIdx].Translation, flatInvRoot[curGf])
                    : new Vector3(0f, 0.90f, 0f);
                unionFrameIdentity[curGf] = curGf;
                curGf++;
            }
        }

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
            targetRefTightMin[fr] = bMin;
            targetRefTightMax[fr] = bMax;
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
                        ClothQaRunner.RunClipWarmup(rt, dc); // [Antigravity]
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

        // Build universal limb-exposure probes (shared with CPU ClothQaBatchEval) [Antigravity]
        var limbProbes = ClothQaBatchEval.BuildCoveredBodyProbes(
            targetProbeRt, dstRefW, pelvisIdx, flv, skinMeshes,
            sIdx => { var bm = allBgMeshes[staticSlots[sIdx]]; return (bm.NumVerts, bm.VertsFlat); },
            flatSkelW, flatInvRoot, pelvisPos, totalFrames
        );

        // Build Physics GPU pack & check exact on-chip __local memory eligibility (union frames, stride=1 grids) [Antigravity]
        var physPack = ClothQaGpuBatch.BuildGpuPack(targetProbeRt, dstRefW, clips, pelvisIdx, bodyMinY, targetRefMinY, unionFrameIdentity, totalFrames, limbProbes);
        if (!ClothQaGpuBatch.CheckGpuEligibility(dev, physPack, lws, maxGpuP, out ulong dynLocalBytes, out string fbReason)) {
            physPack.Dispose();
            dev.Dispose();
            return BuildCpuFallback(fbReason);
        }
        ClothQaGpuRadar.GpuRadarHostPack radarPack = null;
        ClothQaGpuRadar.RadarKernelPair radarKp = null;
        ExamModeView shortView = null;
        ExamModeView fullView = null;
        int[] targetTris;
        try {
            physPack.UploadAll(dev);

            // Build Radar GPU pack ONCE across the union at stride=1 (60Hz) with precomputed OP[5] vertices
            var targetTriList = targetFlvMesh.FaceSets[0].Triangulate(false, false);
            targetTris = new int[targetTriList.Count];
            for (int i = 0; i < targetTris.Length; i++) targetTris[i] = targetTriList[i];
            var targetExempt = opt.EnableRootExempt ? targetProbeRt.ComputeRootExemptTris(targetTris) : null;
            radarPack = ClothQaGpuRadar.BuildRadarPack(targetProbeRt, targetFlvMesh, targetTris, targetExempt,
                allBgMeshes, staticSlots, bgClothSlots, clips, flatInvRoot, pelvisPos, refBoxMin, refBoxMax,
                radarStride: 1, pOpts, flatSkelW: flatSkelW);
            radarPack.UploadAll(dev);
            radarKp = new ClothQaGpuRadar.RadarKernelPair(dev, ""); // fp32 narrow-phase

            // Build lightweight GPU views for "short" and optional "full" exam (0-ms hot-switch)
            shortView = BuildExamModeView(dev, "short", shortUnionIndices, clips, unionClipStartFrames, totalFrames, stride, opt.UseStrictOrder);
            fullView = fullUnionIndices.Count > 0
                ? BuildExamModeView(dev, "full", fullUnionIndices, clips, unionClipStartFrames, totalFrames, Math.Clamp(opt.FullRadarStride, 1, 4), defaultStrictOrder: true)
                : null;
        } catch {
            fullView?.Dispose();
            shortView?.Dispose();
            radarKp?.Dispose();
            radarPack?.Dispose();
            physPack.Dispose();
            dev.Dispose();
            throw;
        }

        var bgExportMeta = new List<BgMeshExportMeta>(allBgMeshes.Count);
        foreach (var bm in allBgMeshes) {
            var fm = flv.Meshes[bm.MeshIndex];
            bgExportMeta.Add(new BgMeshExportMeta {
                MeshIndex = bm.MeshIndex,
                Material = flv.Materials[fm.MaterialIndex].Name,
                Node = flv.Nodes[fm.NodeIndex].Name,
                IsCloth = bm.IsCloth,
                ClothName = bm.Name ?? "",
                Data = bm,
            });
        }

        var structAudit = ClothQaStructureAudit.AuditDomain(targetProbeRt, targetFlvMesh, dstRefW, dstSkel, pelvisIdx, clips); // v3.8 dynamic check 5 & 6 [Antigravity]
        var loTextureAudit = ClothQaStructureAudit.AuditLoTextureSuffix(opt.PartsBndPath); // v3.8.1 LO _l suffix audit [Antigravity]
        var staticMeasure = ClothQaBatchEval.ComputeStaticMeasure(targetProbeRt, dstRefW, pelvisIdx, flv, skinMeshes, decodedArr, dstSkelMap);
        var geomBasis = targetProbeRt.GetGeomBasis(pelvisIdx);
        var authoredMeta = new {
            name = targetProbeRt.Name,
            numParticles = targetProbeRt.NumP,
            numDispVerts = targetProbeRt.NumDispV,
            numTris = targetTris.Length / 3,
            clothHeightSpanMm = structAudit.ClothHeightSpanMm,
            structureAudit = structAudit,
            loTextureAudit = loTextureAudit,
            staticMeasure = staticMeasure,
            capabilities = new {
                shapeMode = geomBasis.ShapeMode,
                azimuthCoverage = Math.Round(geomBasis.AzimuthCoverage, 4),
                isOffCenter = geomBasis.IsOffCenter,
                numCmpLinks = geomBasis.NumCmpLinks,
                numStdLinks = geomBasis.NumStdLinks,
                numStrLinks = geomBasis.NumStrLinks,
                numBendLinks = geomBasis.NumBendLinks,
                bendNonZeroRestCurvCount = geomBasis.BendNonZeroRestCurvCount,
                bendVertCount = geomBasis.BendVertCount,
                bendHorizCount = geomBasis.BendHorizCount,
                lrSetCount = geomBasis.LrSetCount,
                lrApplyNormalCount = geomBasis.LrApplyNormalCount,
                lrFiniteMaxDCount = geomBasis.LrFiniteMaxDCount,
                lrFiniteMinNCount = geomBasis.LrFiniteMinNCount,
                lrFiniteMaxNCount = geomBasis.LrFiniteMaxNCount,
                authoredParticleRadiusMinMm = Math.Round(geomBasis.AuthoredParticleRadiusMinMm, 3),
                authoredParticleRadiusMaxMm = Math.Round(geomBasis.AuthoredParticleRadiusMaxMm, 3),
                authoredMaxParticleRadiusMm = Math.Round(geomBasis.AuthoredMaxParticleRadiusMm, 3),
                hasNonZeroParticleRadius = geomBasis.HasNonZeroParticleRadius,
                hasNonZeroFriction = geomBasis.HasNonZeroFriction,
                limbExposureEnabled = limbProbes.Enabled,
                limbExposureProbes = limbProbes.NumProbes,
                limbExposureSectorCoverage = Math.Round(limbProbes.SectorCoverage, 4),
            },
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
            authoredFrictionMean = Math.Round(targetProbeRt.AuthoredFrictionMean, 4),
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
                    refPosA = new[] { Math.Round(wA.X, 4), Math.Round(wA.Y, 4), Math.Round(wA.Z, 4) },
                    refPosB = new[] { Math.Round(wB.X, 4), Math.Round(wB.Y, 4), Math.Round(wB.Z, 4) },
                };
            }).ToList(),
        };

        // M3: Optionally pre-bake static background + full bg-cloth depth ONCE into VRAM!
        // Guarded with try/catch so VRAM-constrained GPUs degrade gracefully without leaking session buffers or crashing. [Antigravity]
        ClothQaGpuVisScan.VisKernelSet visKernels = null;
        ClothQaGpuVisScan.VisHostPack visPack = null;
        bool wantVisInit = opt.VisEnable || opt.Stage1VisCams > 0;
        if (wantVisInit) {
            try {
                visKernels = new ClothQaGpuVisScan.VisKernelSet(dev);
                visPack = ClothQaGpuVisScan.BuildAndBakeBaseDepth(
                    dev, visKernels, allBgMeshes, targetTris, pelvisPos,
                    targetRefTightMin, targetRefTightMax, totalFrames,
                    shortView.EvalToUnionFrame,
                    fullView?.EvalToUnionFrame,
                    opt.VisFrameStride,
                    includeShortFrames: opt.Stage1VisCams > 0,
                    pOpts: pOpts);
            } catch (Exception ex) {
                Console.Error.WriteLine($"[GPU-VIS WARN] In-VRAM OpenCL visibility pre-bake unavailable ({ex.Message}); continuing GPU physics/radar with vis_opencl=false.");
                visPack?.Dispose(); visPack = null;
                visKernels?.Dispose(); visKernels = null;
            }
        }

        var sess = new GpuEvalSession {
            IsCpuFallback = false,
            PartsBndPath = opt.PartsBndPath,
            TargetClothName = targetCd.m_name,
            TargetMaterial = flv.Materials[targetFlvMesh.MaterialIndex].Name,
            TargetNode = flv.Nodes[targetFlvMesh.NodeIndex].Name,
            TargetFlverMeshIdx = targetMeshIdx,
            TargetNumDispV = targetProbeRt.NumDispV,
            TargetTris = targetTris,
            BgClothNames = bgClothNames,
            Clips = shortView.Clips,
            TotalFrames = shortView.TotalFrames,
            RadarStride = shortView.RadarStride,
            LocalWorkSize = lws,
            ChunkCands = opt.ChunkCands,
            MaxGpuParticles = maxGpuP,
            UseColorParallel = !opt.UseStrictOrder,
            MaxThreads = maxThreads,
            LocalMemBytes = dynLocalBytes + dev.KernelStaticLocalMemBytes,
            PelvisIdx = pelvisIdx,
            TargetAuthoredMeta = authoredMeta,
            DeviceName = dev.DeviceName,
            ShortView = shortView,
            FullView = fullView,
            UnionPelvisPos = pelvisPos,
            TargetRefTightMin = targetRefTightMin,
            TargetRefTightMax = targetRefTightMax,
            BgExportMeshes = bgExportMeta,
            DefaultVisPreset = string.IsNullOrWhiteSpace(opt.VisPreset) ? "RELEASE_FULL" : opt.VisPreset,
            DefaultVisFrameStride = Math.Clamp(opt.VisFrameStride, 1, 4),
            DefaultStage1VisCams = opt.Stage1VisCams,
            ProbeRt = targetProbeRt,
            Dev = dev,
            PhysPack = physPack,
            RadarPack = radarPack,
            RadarKp = radarKp,
            VisKernels = visKernels,
            VisPack = visPack,
        };
        if (!string.IsNullOrWhiteSpace(opt.ExportBaseDir)) {
            ExportGpuBaseCache(sess, fullView ?? shortView, opt.ExportBaseDir);
        }
        sw.Stop();
        sess.InitMs = sw.ElapsedMilliseconds;
        return sess;
    }

    static void EnsureVisPackReady(GpuEvalSession sess, int reqVisFrameStride, bool needShortFrames) {
        if (sess.IsCpuFallback) return;
        int reqStride = Math.Clamp(reqVisFrameStride, 1, 4);
        if (sess.VisPack != null) {
            bool shortOk = !needShortFrames || sess.VisPack.IncludesShortFrames;
            // Rebuild if caller needs a finer stride than originally requested (unless already auto-tightened by VRAM guardrail)
            bool strideAutoTightened = sess.VisPack.EffectiveFullVisStride > sess.VisPack.RequestedFullVisStride;
            bool strideOk = (reqStride >= sess.VisPack.EffectiveFullVisStride) || strideAutoTightened;
            if (shortOk && strideOk) return;
            needShortFrames = needShortFrames || sess.VisPack.IncludesShortFrames;
            reqStride = Math.Min(reqStride, sess.VisPack.RequestedFullVisStride);
            sess.VisPack.Dispose();
            sess.VisPack = null;
        }
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, sess.MaxThreads) };
        var allBg = sess.BgExportMeshes.Select(x => x.Data).ToList();
        try {
            sess.VisKernels ??= new ClothQaGpuVisScan.VisKernelSet(sess.Dev);
            sess.VisPack = ClothQaGpuVisScan.BuildAndBakeBaseDepth(
                sess.Dev, sess.VisKernels, allBg, sess.TargetTris, sess.UnionPelvisPos,
                sess.TargetRefTightMin, sess.TargetRefTightMax, sess.UnionPelvisPos.Length,
                sess.ShortView.EvalToUnionFrame,
                sess.FullView?.EvalToUnionFrame,
                reqStride,
                includeShortFrames: needShortFrames,
                pOpts: pOpts);
        } catch (Exception ex) {
            Console.Error.WriteLine($"[GPU-VIS WARN] On-demand OpenCL visibility pre-bake failed ({ex.Message}); skipping OpenCL visibility for this batch.");
            sess.VisPack?.Dispose();
            sess.VisPack = null;
        }
    }

    static (object[] results, double physKernMs, double skinKernMs, double radarKernMs, double selfKernMs, double visKernMs, double wallMs, double hostCpuPct, string usedMode) EvaluateBatchOnGpu(
        GpuEvalSession sess, List<ClothQaBatchEval.CandidateSpec> cands,
        string mode = "short", bool? strictOrderOverride = null, bool? emitHitsOverride = null,
        int? visCamsOverride = null, string visPresetOverride = null, int? visFrameStrideOverride = null, bool visReturnFrameScores = false)
    {
        int nC = cands.Count;
        string effMode = (!string.IsNullOrWhiteSpace(mode) && mode.Trim().Equals("full", StringComparison.OrdinalIgnoreCase)) ? "full" : "short";
        if (nC == 0) return (Array.Empty<object>(), 0, 0, 0, 0, 0, 0, 0, effMode);

        for (int i = 0; i < nC; i++) ValidateRedlines(cands[i].Overrides, cands[i].Id ?? $"cand_{i}");

        if (sess.IsCpuFallback) {
            var swFb = Stopwatch.StartNew();
            ClothQaBatchEval.BatchSession targetCpu = sess.CpuFallbackSession;
            if (effMode == "full" && sess.CpuFallbackFullOpts != null) {
                if (sess.CpuFallbackFullSession == null) {
                    sess.CpuFallbackFullSession = ClothQaBatchEval.CreateSession(sess.CpuFallbackFullOpts);
                }
                targetCpu = sess.CpuFallbackFullSession;
            }
            var fbRes = ClothQaBatchEval.EvaluateBatchParallel(targetCpu, cands);
            swFb.Stop();
            return (fbRes, 0, 0, 0, 0, 0, swFb.Elapsed.TotalMilliseconds, 0, effMode);
        }

        ExamModeView view = (effMode == "full" && sess.FullView != null) ? sess.FullView : sess.ShortView;
        bool effStrict = strictOrderOverride ?? view.DefaultStrictOrder;
        bool useColorParallel = !effStrict;

        // S1 fix: only dual-exam Stage-1 short view forces effVisStride=1 (its RadarStride is already >=2);
        // standalone single-view sessions (FullView == null) MUST honor visFrameStrideOverride / EffectiveFullVisStride! [Antigravity]
        bool isDualShortView = (effMode == "short" && sess.FullView != null);
        int effVisCams = visCamsOverride ?? (isDualShortView ? sess.DefaultStage1VisCams : 0);
        string effVisPreset = string.IsNullOrWhiteSpace(visPresetOverride) ? sess.DefaultVisPreset : visPresetOverride.Trim();
        int effVisStrideReq = visFrameStrideOverride ?? (isDualShortView ? 1 : sess.DefaultVisFrameStride);
        if (effVisCams > 0) {
            EnsureVisPackReady(sess, effVisStrideReq, needShortFrames: isDualShortView);
        }
        bool runVis = effVisCams > 0 && sess.VisPack != null && sess.VisKernels != null;
        int effVisStride = runVis
            ? (isDualShortView ? 1 : Math.Max(Math.Clamp(effVisStrideReq, 1, 4), sess.VisPack.EffectiveFullVisStride))
            : 1;

        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var swWall = Stopwatch.StartNew();

        sess.EnsureEvalSimCapacity(nC, view.NEvalFrames);
        var benchCands = new List<ClothQaGpuBatch.BenchCandidate>(nC);
        for (int i = 0; i < nC; i++) benchCands.Add(new ClothQaGpuBatch.BenchCandidate { Id = cands[i].Id ?? $"cand_{i}", Overrides = cands[i].Overrides });

        // Kernel 1: GPU Cloth Physics -> writes view's sampled simPos directly into VRAM (sess.EvalSimBuffer)
        var phys = ClothQaGpuBatch.DispatchGpuBatch(
            sess.Dev, sess.PhysPack, sess.ProbeRt, sess.PelvisIdx, benchCands,
            sess.LocalWorkSize, dumpMode: false, useColorParallel: useColorParallel,
            maxGpuParticles: sess.MaxGpuParticles, bEvalSimPosOut: sess.EvalSimBuffer,
            view: view.PhysView);

        // Filter per-candidate export dirs (skip exploded candidates just like CPU ClothQaBatchEval)
        string[] exportDirs = null;
        bool anyExport = false;
        for (int ci = 0; ci < nC; ci++) {
            if (!string.IsNullOrWhiteSpace(cands[ci].ExportDir) && phys.Stats[ci].NanOrExplodeFrames == 0) {
                exportDirs ??= new string[nC];
                exportDirs[ci] = cands[ci].ExportDir;
                anyExport = true;
            }
        }
        bool effEmitHits = (emitHitsOverride ?? false) || anyExport || runVis;

        // M3: Zero-copy chunk visibility collector attached right inside Kernel 2b's cChunk loop! [Antigravity]
        using ClothQaGpuVisScan.VisChunkCollector visCol = runVis
            ? new ClothQaGpuVisScan.VisChunkCollector(sess.Dev, sess.VisPack, nC, view.EvalToUnionFrame, effVisStride, effVisCams)
            : null;

        // Kernel 2a + 2b + 2c (+ Kernel 3 in-chunk): Zero-PCIe-Copy Full-Mesh Skinning + Radar + Self + OpenCL Visibility [Antigravity]
        var rad = ClothQaGpuRadar.DispatchRadarFromDeviceSimPos(
            sess.Dev, sess.RadarKp, sess.RadarPack, sess.EvalSimBuffer, nC, sess.LocalWorkSize, sess.ChunkCands,
            new ClothQaGpuRadar.RadarDispatchOptions {
                NEvalFramesOverride = view.NEvalFrames,
                BufEvalToUnion = view.BufEvalToUnion,
                BufDispMetricFlags = view.BufDispMetricFlags,
                EnableSelfIntersection = true,
                EnableDispMetrics = true,
                EmitHitIndices = effEmitHits,
                EnableBodyBlame = sess.PhysPack.NCol > 0,
                NCol = sess.PhysPack.NCol,
                ColCap = sess.PhysPack.ColCap,
                CandColGeom = phys.CandColGeom,
                BufColEnabled = sess.PhysPack.BufColEnabled,
                BufUnionColGoalPos = sess.PhysPack.BufFrameColGoalPos,
                BufUnionColGoalRot = sess.PhysPack.BufFrameColGoalRot,
                ExportDirsByCand = exportDirs,
                ExportTotalFrames = view.TotalFrames,
                PostRadarChunkHook = visCol != null
                    ? (cStart, curC, nEfChunk, maxHits, bDisp, bHitRecs, bHitCnts) =>
                        visCol.DispatchChunk(sess.Dev, sess.VisKernels, sess.VisPack, sess.RadarPack, view.BufEvalToUnion,
                            cStart, curC, nEfChunk, maxHits, bDisp, bHitRecs, bHitCnts)
                    : null,
            });

        swWall.Stop();
        double wallMs = swWall.Elapsed.TotalMilliseconds;
        double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
        double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;
        double visKernMs = visCol?.KernelMs ?? 0.0;
        double perCandVisMs = visCol != null ? (visCol.KernelMs + visCol.ReadMs) / Math.Max(1, nC) : 0.0;

        ClothQaGpuVisScan.VisClipDesc[] visClipDescs = null;
        if (visCol != null) {
            visClipDescs = new ClothQaGpuVisScan.VisClipDesc[view.Clips.Count];
            for (int cIdx = 0; cIdx < view.Clips.Count; cIdx++) {
                var cm = view.Clips[cIdx];
                visClipDescs[cIdx] = new ClothQaGpuVisScan.VisClipDesc(cm.Name, cm.StartFrame, cm.NumFrames, cm.IsIdle, cm.EvalStartIdx, cm.EvalCount);
            }
        }
        int visReportStride = Math.Max(1, view.RadarStride * effVisStride);

        // Assemble ClothQaBatchEval-identical result objects
        int nClips = view.Clips.Count;
        int nEf = view.NEvalFrames;
        int nDyn = sess.PhysPack.NDyn;
        int nCol = sess.PhysPack.NCol;
        int colCap = sess.PhysPack.ColCap;
        int tf = Math.Max(1, view.TotalFrames);
        var stepW = view.EvalStepWeights;
        var localFr = view.EvalLocalFrameInClip;
        var dispFlags = view.EvalDispMetricFlags;
        var results = new object[nC];
        int histBins = ClothQaGpuBatch.HistBins;
        var mergedHist = new uint[histBins];
        var dispZoneSamples = new List<float>(Math.Max(64, nEf));
        double perCandMs = wallMs / Math.Max(1, nC);

        for (int ci = 0; ci < nC; ci++) {
            var st = phys.Stats[ci];
            bool exploded = st.NanOrExplodeFrames > 0;
            bool ok = !exploded;

            // Merge per-clip histograms for P95/P99/P05 quantiles (480 uints) [Antigravity]
            Array.Clear(mergedHist, 0, histBins);
            for (int slot = 0; slot < nClips; slot++) {
                int hBase = (ci * nClips + slot) * histBins;
                for (int b = 0; b < histBins; b++) mergedHist[b] += phys.ClipHists[hBase + b];
            }
            double jitP95Mm = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 0, 64, 0.0, 1.0, 0.95, st.JitterMaxMm);
            double visStrP95 = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 64, 64, 0.80, 0.04, 0.95, 4.00);
            double hemP95Mm = ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 128, 64, 0.0, 25.0, 0.95, st.HemLiftMaxMm);
            double simZoneP05 = st.SimZoneEvalFrames > 0
                ? Math.Max(st.SimZoneMinRatio, ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 192, 32, 0.0, 0.04, 0.05, 1.28))
                : 1.0;
            double dynAreaP95 = st.SimZoneEvalFrames > 0
                ? ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 224, 64, 0.80, 0.04, 0.95, Math.Max(3.36, st.DynAreaMaxRatio))
                : 1.0;
            double dynZoneMaxP95 = st.SimZoneEvalFrames > 0
                ? ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 288, 64, 0.80, 0.04, 0.95, Math.Max(3.36, st.DynZoneMaxRatio))
                : 1.0;
            double ringStrP99 = st.RingEdgeTotal > 0
                ? ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 352, 64, 0.80, 0.10, 0.99, Math.Max(7.20, st.RingStretchMax))
                : 1.0;
            double limbExpP95Mm = st.LimbExpTotal > 0
                ? ClothQaGpuBatch.EvalHistogramQuantile(mergedHist, 416, 200, 0.0, 1.0, 0.95, Math.Max(200.0, st.LimbExpMaxMm))
                : 0.0;
            double restBulgeP95Mm = nDyn > 0 ? QuantileSlice(phys.RestBulgeDyn, ci * nDyn, nDyn, 0.95) : 0.0;

            // Aggregate per-clip & overall radar stats (Track A, Track B, Track C self-intersection, DispOut crease/stretch/zone) [Antigravity]
            int gBodyHitF = 0, gBodyMaxStk = 0, gBodyStkGe4 = 0;
            double gBodyAreaSum = 0, gBodyAreaPeak = 0, gBodyCoarseSum = 0, gBodyCoarsePeak = 0;
            int gClothHitF = 0, gClothMaxStk = 0, gClothStkGe4 = 0;
            double gClothAreaSum = 0, gClothAreaPeak = 0, gClothCoarseSum = 0, gClothCoarsePeak = 0;
            int gSelfHitF = 0, gSelfMaxTris = 0;
            double gSelfAreaSum = 0, gSelfAreaPeak = 0;
            long gDispCreaseCnt = 0, gDispDihedralTotal = 0, gDispExtStretchCnt = 0, gDispEdgeTotal = 0;
            int gDispCreasePeak = 0;
            double gDispStretchMax = 1.0, gDispZoneMin = 1.0;
            dispZoneSamples.Clear();

            var perClipList = new List<object>(nClips);
            int radCandBase = ci * nEf;

            for (int cIdx = 0; cIdx < nClips; cIdx++) {
                var cm = view.Clips[cIdx];
                var cs = phys.ClipStats[ci * nClips + cm.SlotInTaskMap];
                int cBHits = 0, cBCur = 0, cBMax = 0, cBGe4 = 0, cBPeakFrame = -1;
                double cBArea = 0, cBPeak = 0, cBCoarse = 0, cBCoarsePeak = 0;
                int cCHits = 0, cCCur = 0, cCMax = 0, cCGe4 = 0;
                double cCArea = 0, cCPeak = 0, cCCoarse = 0, cCCoarsePeak = 0;
                int cSHits = 0, cSMaxTris = 0, cSPeakFrame = -1;
                double cSArea = 0, cSPeak = 0;
                int cDispCreasePeak = 0;
                double cDispZoneMin = 1.0;

                if (!exploded) {
                    int efEnd = cm.EvalStartIdx + cm.EvalCount;
                    for (int ef = cm.EvalStartIdx; ef < efEnd; ef++) {
                        var ro = rad.OutByCandFrame[radCandBase + ef];
                        int w = stepW[ef];
                        int lf = localFr[ef];
                        if (ro.BodyHits > 0) {
                            cBHits += w; gBodyHitF += w;
                            cBCur += w;
                            if (cBCur > cBMax) cBMax = cBCur;
                            if (cBCur > gBodyMaxStk) gBodyMaxStk = cBCur;
                            cBArea += ro.BodyAreaCm2 * w; gBodyAreaSum += ro.BodyAreaCm2 * w;
                            if (ro.BodyAreaCm2 > cBPeak) cBPeak = ro.BodyAreaCm2;
                            if (ro.BodyAreaCm2 > gBodyAreaPeak) gBodyAreaPeak = ro.BodyAreaCm2;
                            cBCoarse += ro.BodyCoarseCm2 * w; gBodyCoarseSum += ro.BodyCoarseCm2 * w;
                            if (ro.BodyCoarseCm2 > cBCoarsePeak) { cBCoarsePeak = ro.BodyCoarseCm2; cBPeakFrame = lf; }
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
                        if (ro.SelfHits > 0) {
                            cSHits += w; gSelfHitF += w;
                            cSArea += ro.SelfAreaCm2 * w; gSelfAreaSum += ro.SelfAreaCm2 * w;
                            if (ro.SelfHits > cSMaxTris) cSMaxTris = ro.SelfHits;
                            if (ro.SelfHits > gSelfMaxTris) gSelfMaxTris = ro.SelfHits;
                            if (ro.SelfAreaCm2 > cSPeak) { cSPeak = ro.SelfAreaCm2; cSPeakFrame = lf; }
                            if (ro.SelfAreaCm2 > gSelfAreaPeak) gSelfAreaPeak = ro.SelfAreaCm2;
                        }
                        if ((dispFlags[ef] & 1) != 0) {
                            gDispCreaseCnt += ro.DispCreaseEdges;
                            gDispDihedralTotal += ro.DispDihedralTotal;
                            if (ro.DispCreaseEdges > cDispCreasePeak) cDispCreasePeak = ro.DispCreaseEdges;
                            if (ro.DispCreaseEdges > gDispCreasePeak) gDispCreasePeak = ro.DispCreaseEdges;
                            gDispExtStretchCnt += ro.DispExtStretchCnt;
                            gDispEdgeTotal += ro.DispEdgeTotal;
                            if (ro.DispStretchMax > gDispStretchMax) gDispStretchMax = ro.DispStretchMax;
                            if (sess.RadarPack.NDispZoneTris > 0 && ro.DispZoneMinRatio >= 0f && float.IsFinite(ro.DispZoneMinRatio)) {
                                if (ro.DispZoneMinRatio < cDispZoneMin) cDispZoneMin = ro.DispZoneMinRatio;
                                if (ro.DispZoneMinRatio < gDispZoneMin) gDispZoneMin = ro.DispZoneMinRatio;
                                dispZoneSamples.Add(ro.DispZoneMinRatio);
                            }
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
                    self_hit_frames = Math.Min(cm.NumFrames, cSHits),
                    self_hit_ratio = R4(Math.Min(1.0, (double)cSHits / Math.Max(1, cm.NumFrames))),
                    self_hit_area_cm2 = R4(cSArea / Math.Max(1, cm.NumFrames)),
                    self_hit_area_peak_cm2 = R4(cSPeak),
                    self_hit_max_tris = cSMaxTris,
                    self_peak_frame = cSPeakFrame,
                    hem_invert_max_mm = R4(cs.HemInvMaxMm),
                    sim_crease_peak_edges = cs.SimCreasePeakEdges,
                    sim_min_zone_area_min = R4(cs.SimZoneEvalFrames > 0 ? cs.SimZoneMinRatio : 1.0),
                    disp_crease_peak_edges = cDispCreasePeak,
                    disp_min_zone_area_min = R4(cDispZoneMin),
                    // v3.7 / v3.8 per-clip metrics & peak frames [Antigravity]
                    pop_frames = cs.PopFrames,
                    pop_max_mm = R4(cs.PopMaxMm),
                    pop_peak_frame = cs.PopPeakFrame,
                    ring_stretch_max = R4(cs.RingEdgeTotal > 0 ? cs.RingStretchMax : 1.0),
                    ring_peak_frame = cs.RingPeakFrame,
                    dyn_area_max_ratio = R4(cs.SimZoneEvalFrames > 0 ? cs.DynAreaMaxRatio : 1.0),
                    dyn_area_peak_frame = cs.DynAreaPeakFrame,
                    dyn_zone_max_ratio = R4(cs.SimZoneEvalFrames > 0 ? cs.DynZoneMaxRatio : 1.0),
                    limb_exposure_ratio = R4(cs.LimbExpTotal > 0 ? (double)cs.LimbExpCnt / cs.LimbExpTotal : 0.0),
                    limb_exposure_max_mm = R4(cs.LimbExpMaxMm),
                    limb_peak_frame = cs.LimbPeakFrame,
                    body_peak_frame = cBPeakFrame,
                    end_settle_err_mm = R4(cs.EndRmsMm),
                    end_cross_midline_ratio = R4(cs.TailSideTotal > 0 ? (double)cs.TailCrossCnt / cs.TailSideTotal : 0.0),
                });
            }

            bool hasIdle = st.HasIdleClip != 0;
            var colBlameList = Enumerable.Range(0, nCol).Select(c => new {
                index = c,
                name = sess.ProbeRt.Sim.m_perInstanceCollidables[c].m_name ?? $"col_{c}",
                contact_hits = (phys.ColContactHits != null && ci * colCap + c < phys.ColContactHits.Length) ? phys.ColContactHits[ci * colCap + c] : 0L,
                body_clip_blame_cm2 = R4((rad.ColBodyBlameCm2 != null && ci * colCap + c < rad.ColBodyBlameCm2.Length) ? rad.ColBodyBlameCm2[ci * colCap + c] : 0.0),
                limb_blame_mm = R4((phys.ColLimbBlameMm != null && ci * colCap + c < phys.ColLimbBlameMm.Length) ? phys.ColLimbBlameMm[ci * colCap + c] : 0.0),
            }).ToList();

            object gpuVisObj = null;
            if (visCol != null) {
                if (exploded) {
                    gpuVisObj = new { ok = false, backend = "opencl_vis", error = "exploded" };
                } else {
                    gpuVisObj = ClothQaGpuVisScan.BuildCandidateVisibilityResult(
                        sess.TargetClothName, effVisPreset, sess.DeviceName,
                        view.TotalFrames, visReportStride, visClipDescs, localFr,
                        visCol.EvalToVisSlot, visCol.ActiveCamIndices,
                        visCol.OutByCandFrameCam, ci, nEf, perCandVisMs, visReturnFrameScores);
                }
            }

            results[ci] = new {
                id = cands[ci].Id ?? $"cand_{ci}",
                ok = ok,
                exploded = exploded,
                eval_ms = Math.Round(perCandMs, 2),
                overrides = cands[ci].Overrides,
                gpu_visibility = gpuVisObj,
                overall = new {
                    total_frames = view.TotalFrames,
                    radar_stride = view.RadarStride,
                    exam_mode = view.ModeName,
                    strict_order = effStrict,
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

                    self_hit_frames = Math.Min(tf, gSelfHitF),
                    self_hit_ratio = R4(Math.Min(1.0, (double)gSelfHitF / tf)),
                    self_hit_area_cm2 = R4(gSelfAreaSum / tf),
                    self_hit_area_sum_cm2 = R4(gSelfAreaSum),
                    self_hit_area_peak_cm2 = R4(gSelfAreaPeak),
                    self_hit_max_tris = gSelfMaxTris,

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
                    rest_indent_mean_mm = R4(st.RestIndentMeanMm),
                    rest_indent_max_mm = R4(st.RestIndentMaxMm),
                    cloth_height_span_mm = R4(sess.PhysPack.ClothHeightSpanMm),

                    visual_stretch_p95_ratio = R4(visStrP95),
                    fold_crease_ratio = R4(st.FoldCreaseRatio),
                    sim_extreme_stretch_ratio = R4(st.SimExtStretchRatio),
                    hem_invert_ratio = R4(st.HemInvRatio),
                    hem_invert_max_mm = R4(st.HemInvMaxMm),
                    sim_crease_ratio = R4(st.SimCreaseRatio),
                    sim_crease_peak_edges = st.SimCreasePeakEdges,
                    sim_min_zone_area_p05 = R4(simZoneP05),
                    sim_min_zone_area_min = R4(st.SimZoneMinRatio),
                    sim_local_bunch_frame_ratio = R4(st.SimLocalBunchFrameRatio),
                    disp_crease_ratio = R4(gDispDihedralTotal > 0 ? (double)gDispCreaseCnt / gDispDihedralTotal : 0.0),
                    disp_crease_peak_edges = gDispCreasePeak,
                    disp_extreme_stretch_ratio = R4(gDispEdgeTotal > 0 ? (double)gDispExtStretchCnt / gDispEdgeTotal : 0.0),
                    disp_stretch_max_ratio = R4(gDispStretchMax),
                    disp_min_zone_area_p05 = R4(dispZoneSamples.Count > 0 ? QuantileList(dispZoneSamples, 0.05) : 1.0),
                    disp_min_zone_area_min = R4(gDispZoneMin),
                    lr_lock_ratio = R4(st.LrTotalCount > 0 ? (double)st.LrLockCount / st.LrTotalCount : 0.0),

                    ground_pen_max_mm = R4(st.GroundPenMaxMm),
                    ground_pen_frames = st.GroundPenFrames,
                    ground_pen_excess_max_mm = R4(st.GroundExcessMaxMm),
                    ground_pen_excess_frames = st.GroundExcessFrames,
                    hem_lift_p95_mm = R4(hemP95Mm),
                    hem_lift_max_mm = R4(st.HemLiftMaxMm),
                    turn_recovery_err_mm = R4(st.TurnRecoveryErrMm),
                    turn_cross_midline_ratio = R4(st.TurnCrossMidlineRatio),

                    // v3.7 / v3.8 universal judges & collider blame [Antigravity]
                    pop_frames = st.PopFrames,
                    pop_frame_ratio = R4(st.PopFrameRatio),
                    pop_max_mm = R4(st.PopMaxMm),
                    ring_stretch_p99 = R4(ringStrP99),
                    ring_stretch_max = R4(st.RingEdgeTotal > 0 ? st.RingStretchMax : 1.0),
                    ring_tear_ratio = R4(st.RingTearRatio),
                    dyn_area_p95_ratio = R4(dynAreaP95),
                    dyn_area_max_ratio = R4(st.SimZoneEvalFrames > 0 ? st.DynAreaMaxRatio : 1.0),
                    dyn_zone_max_p95_ratio = R4(dynZoneMaxP95),
                    dyn_zone_max_ratio = R4(st.SimZoneEvalFrames > 0 ? st.DynZoneMaxRatio : 1.0),
                    limb_exposure_enabled = sess.PhysPack.NLimbProbes >= 8,
                    limb_exposure_probes = sess.PhysPack.NLimbProbes,
                    limb_exposure_ratio = R4(st.LimbExpRatio),
                    limb_exposure_p95_mm = R4(limbExpP95Mm),
                    limb_exposure_max_mm = R4(st.LimbExpMaxMm),
                    collider_blame = colBlameList,
                },
                per_clip = perClipList,
            };
        }

        return (results, phys.KernelMs, rad.SkinKernelMs, rad.RadarKernelMs, rad.SelfKernelMs, visKernMs, wallMs, hostCpuPct, view.ModeName);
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
            bool hasDual = sess.FullView != null || sess.CpuFallbackFullOpts != null;
            var ready = new {
                status = "READY",
                schema_version = 2,
                backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
                device = sess.DeviceName,
                gpu_fallback = sess.IsCpuFallback,
                fallback_reason = sess.FallbackReason,
                dual_exam = hasDual,
                cloth = sess.TargetClothName,
                bg_cloths = sess.BgClothNames,
                total_frames = sess.TotalFrames,
                radar_stride = sess.RadarStride,
                full_total_frames = sess.FullView?.TotalFrames ?? 0,
                full_radar_stride = sess.FullView?.RadarStride ?? Math.Clamp(opt.FullRadarStride, 1, 4),
                full_lazy_init = sess.IsCpuFallback && sess.CpuFallbackFullOpts != null,
                local_mem_bytes = sess.LocalMemBytes,
                local_mem_kb = Math.Round(sess.LocalMemBytes / 1024.0, 2),
                vis_opencl = sess.VisPack != null,
                vis_cached_frames = sess.VisPack?.NVisSlots ?? 0,
                vis_base_depth_mb = Math.Round(sess.VisPack?.BaseDepthMB ?? 0.0, 1),
                vis_bake_ms = sess.VisPack?.BakeMs ?? 0L,
                vis_local_mem_bytes = sess.VisKernels?.ScanStaticLocalBytes ?? 0UL,
                vis_effective_full_stride = sess.VisPack?.EffectiveFullVisStride ?? Math.Clamp(opt.VisFrameStride, 1, 4),
                clips = sess.Clips.Select(c => new { name = c.Name, frames = c.NumFrames, is_idle = c.IsIdle, is_turn = c.IsTurn }).ToList(),
                full_clips = sess.FullView?.Clips.Select(c => new { name = c.Name, frames = c.NumFrames, is_idle = c.IsIdle, is_turn = c.IsTurn }).ToList(),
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
                    string reqMode = "short";
                    bool? reqStrict = null;
                    bool? reqEmitHits = null;
                    int? reqVisCams = null;
                    string reqVisPreset = null;
                    int? reqVisStride = null;
                    bool reqVisFrameScores = false;
                    if (root.ValueKind == JsonValueKind.Object) {
                        if (root.TryGetProperty("cmd", out var cmdP)) {
                            string cmd = (cmdP.GetString() ?? "").Trim().ToLowerInvariant();
                            if (cmd is "quit" or "exit" or "stop") {
                                origOut.WriteLine("{\"status\":\"BYE\"}");
                                origOut.Flush();
                                break;
                            }
                        }
                        if (root.TryGetProperty("mode", out var modeP) && modeP.ValueKind == JsonValueKind.String) {
                            reqMode = (modeP.GetString() ?? "short").Trim().ToLowerInvariant();
                        }
                        if (root.TryGetProperty("strict_order", out var stP) && (stP.ValueKind == JsonValueKind.True || stP.ValueKind == JsonValueKind.False)) {
                            reqStrict = stP.GetBoolean();
                        }
                        if (root.TryGetProperty("emit_hits", out var ehP) && (ehP.ValueKind == JsonValueKind.True || ehP.ValueKind == JsonValueKind.False)) {
                            reqEmitHits = ehP.GetBoolean();
                        }
                        if (root.TryGetProperty("vis_cams", out var vcP) && vcP.ValueKind == JsonValueKind.Number && vcP.TryGetInt32(out int vcVal)) {
                            reqVisCams = vcVal;
                        }
                        if (root.TryGetProperty("vis_preset", out var vpP) && vpP.ValueKind == JsonValueKind.String) {
                            reqVisPreset = (vpP.GetString() ?? "").Trim();
                        }
                        if (root.TryGetProperty("vis_frame_stride", out var vsP) && vsP.ValueKind == JsonValueKind.Number && vsP.TryGetInt32(out int vsVal)) {
                            reqVisStride = vsVal;
                        }
                        if (root.TryGetProperty("vis_return_frame_scores", out var vfsP) && (vfsP.ValueKind == JsonValueKind.True || vfsP.ValueKind == JsonValueKind.False)) {
                            reqVisFrameScores = vfsP.GetBoolean();
                        }
                        if (root.TryGetProperty("export_base_dir", out var ebdP) && ebdP.ValueKind == JsonValueKind.String) {
                            string ebd = (ebdP.GetString() ?? "").Trim();
                            if (!string.IsNullOrEmpty(ebd) && !sess.IsCpuFallback && !string.Equals(ebd, sess.ExportedBaseDir, StringComparison.OrdinalIgnoreCase)) {
                                ExportGpuBaseCache(sess, (reqMode == "full" && sess.FullView != null) ? sess.FullView : (sess.FullView ?? sess.ShortView), ebd);
                            }
                        }
                    }
                    var cands = ClothQaBatchEval.ParseCandidatesJson(line);
                    var (res, pMs, sMs, rMs, sfMs, vMs, wMs, cpuPct, usedMode) = EvaluateBatchOnGpu(
                        sess, cands, reqMode, reqStrict, reqEmitHits, reqVisCams, reqVisPreset, reqVisStride, reqVisFrameScores);
                    var resp = new {
                        status = "OK",
                        backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
                        mode = usedMode,
                        batch_ms = (long)Math.Round(wMs),
                        phys_kern_ms = Math.Round(pMs, 2),
                        skin_kern_ms = Math.Round(sMs, 2),
                        radar_kern_ms = Math.Round(rMs, 2),
                        self_kern_ms = Math.Round(sfMs, 2),
                        vis_kern_ms = Math.Round(vMs, 2),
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
        int fileVisCams = opt.VisEnable ? (opt.Stage1VisCams > 0 ? opt.Stage1VisCams : 14) : opt.Stage1VisCams;
        var (fRes, fpMs, fsMs, frMs, fsfMs, fvMs, fwMs, fCpu, fMode) = EvaluateBatchOnGpu(
            sess, fileCands, visCamsOverride: fileVisCams, visPresetOverride: opt.VisPreset, visFrameStrideOverride: opt.VisFrameStride);
        var outObj = new {
            schema_version = 2,
            backend = sess.IsCpuFallback ? "cpu_fallback" : "gpu_opencl",
            mode = fMode,
            device = sess.DeviceName,
            cloth = sess.TargetClothName,
            total_frames = sess.TotalFrames,
            radar_stride = sess.RadarStride,
            local_mem_bytes = sess.LocalMemBytes,
            local_mem_kb = Math.Round(sess.LocalMemBytes / 1024.0, 2),
            vis_opencl = sess.VisPack != null,
            vis_bake_ms = sess.VisPack?.BakeMs ?? 0L,
            vis_base_depth_mb = Math.Round(sess.VisPack?.BaseDepthMB ?? 0.0, 1),
            init_ms = sess.InitMs,
            batch_ms = Math.Round(fwMs, 2),
            phys_kern_ms = Math.Round(fpMs, 2),
            skin_kern_ms = Math.Round(fsMs, 2),
            radar_kern_ms = Math.Round(frMs, 2),
            self_kern_ms = Math.Round(fsfMs, 2),
            vis_kern_ms = Math.Round(fvMs, 2),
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
        var (gpuRes, physMs, skinMs, radMs, selfMs, _, gpuWallMs, gpuCpuPct, _) = EvaluateBatchOnGpu(gpuSess, cands);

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
