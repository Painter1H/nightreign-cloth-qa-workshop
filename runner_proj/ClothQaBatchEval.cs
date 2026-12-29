using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// High-throughput in-memory batch evaluator for Stage 3 (v3.3.0) cloth optimization & calibration.
// Unpacks partsbnd + decodes clips + skins static body + simulates background cloth domains +
// prebuilds spatially-pruned per-frame body & background-cloth BVHs ONCE, then evaluates N candidate
// parameter sets lock-free across all CPU cores with zero disk I/O per candidate. [Gemini-Web]
public static class ClothQaBatchEval {
    public sealed class BatchEvalOptions {
        public string PartsBndPath = "";
        public string AnimDir = "";
        public string ClipsSpec = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string TargetClothName = "";
        public string BatchInputPath = ""; // JSON file path, or "-" for persistent JSONL stdin/stdout server mode
        public string OutJsonPath = "";
        public string ExportBaseDir = ""; // Optional: export static body + bg cloths + pelvis cache once for headless GPU finals
        public bool EnableClothCloth = true;
        public bool EnableRootExempt = true;
        public int RadarStride = 1; // 1 = exact 60Hz radar; 2 = 30Hz fast screening radar (physics ALWAYS stays exact 60Hz)
        public int MaxThreads = 0;
    }

    public sealed class CandidateSpec {
        public string Id { get; set; } = "";
        public ClothQaRunner.ClothOverrides Overrides { get; set; }
        public string ExportDir { get; set; } = ""; // Optional: export target disp verts + focus qa_hits_v2.bin from memory
    }

    internal struct SimEdge {
        public int A, B;
        public float InvRestLen;
    }

    internal sealed class StaticMeshFrameData {
        public int MeshIndex;
        public string Material = "";
        public string Node = "";
        public bool IsCloth;
        public string ClothName = "";
        public int NumVerts;
        public int NumTris;
        public float[] VertsFlat;     // [totalFrames * NumVerts * 3]
        public int[] Tris;            // [NumTris * 3]
        public bool[] RootExemptTris; // null for static body, non-null for background cloth domains
    }

    internal sealed class ClipMeta {
        public string Name;
        public int StartFrame;
        public int NumFrames;
        public bool IsIdle;
        public bool IsTurnOrSpin;
        public ClothQaRunner.DecodedClip Decoded;
    }

    internal sealed class BatchSession {
        public string PartsBndPath;
        public string TargetClothName;
        public string TargetMaterial = "";
        public string TargetNode = "";
        public int TargetFlverMeshIdx;
        public hclClothData TargetClothData;
        public FLVER2.Mesh TargetDispMesh;
        public int TargetNumP;
        public int TargetNumDispV;
        public int TargetNumTris;
        public int[] TargetTris;
        public bool[] TargetRootExempt;
        public int PelvisIdx;
        public int RadarStride;
        public bool EnableClothCloth;
        public bool EnableRootExempt;
        public List<ClothQaRunner.PostSimMeshData> BgPostSimMeshes = new();
        public List<ClothQaRunner.PostSimClipRange> PostSimClips = new();

        // Precomputed dynamic particle sets & visual sim-mesh edges for target cloth
        public int[] DynParticles;
        public int[] HemParticles;       // Lowest 25% dynamic particles at rest Y (hem lift monitor)
        public sbyte[] ParticleSideSign; // -1 = left (X < pelvisX - 0.05), +1 = right (X > pelvisX + 0.05), 0 = center
        public SimEdge[] VisualEdges;    // Unique edges of sim triangles involving >=1 dynamic particle
        public Matrix4x4[] RefSkelW;     // Bind-pose skeleton world transforms (for world-aligned collider patches & rest bulge check)
        public Vector3[] AuthoredRestPos; // Settled bind-pose particle positions for authored cloth (anti-balloon bulge baseline)
        public Vector3[] AuthoredRestNorm; // Bind-pose outward reference normals for rest bulge projection

        public List<ClipMeta> Clips = new();
        public int TotalFrames;
        public Matrix4x4[] FlatInvRoot;
        public Vector3[] PelvisPos;      // Root-removed model space (-Z front, +Z back, +Y up)
        public float[] BodyMinY;         // Per-frame lowest static body vertex Y (ground reference)
        public float[] TargetRefMinY;    // Per-frame lowest target RefP Y (crouch-aware droop reference)

        public List<StaticMeshFrameData> AllBgMeshes = new();
        public ClothQaRadar.FlatBvh[] BodyBvhs;
        public ClothQaRadar.FlatBvh[] BgClothBvhs;
        public bool HasBgCloths;
        public List<string> BgClothNames = new();

        public long InitMs;
        public int MaxThreads;
        public object TargetAuthoredMeta;
    }

    sealed class EvalScratch {
        public ClothQaRunner.ClothSimRuntime Runtime;
        public ClothQaRadar.FlatBvh TargetBvh = new();
        public int[] StackA = new int[256];
        public int[] StackB = new int[256];
        public bool[] HitFlagA;
        public float[] DispFrameVerts;
        public Vector3[] U0;
        public Vector3[] UPrev;
        public Vector3[] UPrev2;
        public Vector3[] UCur;
        public List<float> LagSamples = new(4096);
        public List<float> JitterSamples = new(4096);
        public List<float> VisEdgeSamples = new(4096);
        public List<float> LinkStretchSamples = new(4096);
        public List<float> LinkCompSamples = new(4096);
        public List<float> HemLiftSamples = new(1024);
        public List<float> GlobalMotionLag = new(16384);
        public List<float> GlobalMotionJitter = new(16384);
        public List<float> GlobalVisEdge = new(16384);
        public List<float> GlobalLinkStretch = new(8192);
        public List<float> GlobalLinkComp = new(8192);
        public List<float> GlobalHemLift = new(4096);

        public EvalScratch(BatchSession sess) {
            Runtime = new ClothQaRunner.ClothSimRuntime(sess.TargetClothData, sess.TargetFlverMeshIdx, sess.TargetDispMesh);
            Runtime.SetRefSkeleton(sess.RefSkelW);
            HitFlagA = new bool[sess.TargetNumTris];
            DispFrameVerts = new float[sess.TargetNumDispV * 3];
            U0 = new Vector3[sess.TargetNumP];
            UPrev = new Vector3[sess.TargetNumP];
            UPrev2 = new Vector3[sess.TargetNumP];
            UCur = new Vector3[sess.TargetNumP];
        }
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

    internal static BatchSession CreateSession(BatchEvalOptions opt) {
        var sw = Stopwatch.StartNew();
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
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

        int nNodes = flv.Nodes.Count;
        var flvInvBind = new Matrix4x4[nNodes];
        var flvNodeToHkx = new int[nNodes];
        var dstRefW = ClothQaRunner.ComputeRefWorldPoses(dstSkel);
        for (int i = 0; i < nNodes; i++) {
            flvNodeToHkx[i] = dstSkelMap.TryGetValue(flv.Nodes[i].Name, out int bi) ? bi : -1;
            if (flvNodeToHkx[i] >= 0) Matrix4x4.Invert(dstRefW[flvNodeToHkx[i]], out flvInvBind[i]);
            else flvInvBind[i] = Matrix4x4.Identity;
        }

        // Match all MeshSim cloth domains
        var allCloths = new List<(hclClothData cd, int meshIdx)>();
        var clothMeshSet = new HashSet<int>();
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            if (cd.m_bufferDefinitions.Count < 3) continue;
            string b2Name = cd.m_bufferDefinitions[2].m_name;
            int mi = -1;
            for (int m = 0; m < flv.Meshes.Count; m++) {
                if (flv.Meshes[m].Vertices.Count == cd.m_bufferDefinitions[2].m_numVertices &&
                    flv.Nodes[flv.Meshes[m].NodeIndex].Name.Equals(b2Name, StringComparison.OrdinalIgnoreCase)) {
                    mi = m; break;
                }
            }
            if (mi < 0) continue;
            allCloths.Add((cd, mi));
            clothMeshSet.Add(mi);
        }
        if (allCloths.Count == 0)
            throw new Exception($"No MeshSim cloth domains found in {opt.PartsBndPath}");

        int targetIdx = -1;
        if (!string.IsNullOrWhiteSpace(opt.TargetClothName)) {
            targetIdx = allCloths.FindIndex(x => x.cd.m_name.Equals(opt.TargetClothName.Trim(), StringComparison.OrdinalIgnoreCase));
            if (targetIdx < 0)
                throw new Exception($"Target cloth '{opt.TargetClothName}' not found. Available: [{string.Join(", ", allCloths.Select(x => x.cd.m_name))}]");
        } else if (allCloths.Count == 1) {
            targetIdx = 0;
        } else {
            throw new Exception($"--cloth <name> is required when model has multiple cloth domains: [{string.Join(", ", allCloths.Select(x => x.cd.m_name))}]");
        }

        var (targetCd, targetMeshIdx) = allCloths[targetIdx];
        var targetFlvMesh = flv.Meshes[targetMeshIdx];
        var targetProbeRt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetFlvMesh);
        targetProbeRt.SetRefSkeleton(dstRefW);
        var targetTriList = targetFlvMesh.FaceSets[0].Triangulate(false, false);
        var targetTris = new int[targetTriList.Count];
        for (int i = 0; i < targetTris.Length; i++) targetTris[i] = targetTriList[i];
        var targetRootExempt = opt.EnableRootExempt ? targetProbeRt.ComputeRootExemptTris(targetTris) : null;

        // Static body meshes
        var skinMeshes = new List<int>();
        for (int m = 0; m < flv.Meshes.Count; m++) {
            if (flv.Meshes[m].Vertices.Count > 0 && flv.Meshes[m].FaceSets[0].Indices.Count > 0 && !clothMeshSet.Contains(m))
                skinMeshes.Add(m);
        }

        // Load skeleton & decode clips
        string skelPath = !string.IsNullOrEmpty(opt.SkeletonArchivePath)
            ? (Path.IsPathRooted(opt.SkeletonArchivePath) ? opt.SkeletonArchivePath : Path.Combine(opt.AnimDir, opt.SkeletonArchivePath))
            : Path.Combine(opt.AnimDir, "c0000.anibnd.dcx");
        if (!File.Exists(skelPath))
            throw new FileNotFoundException($"Skeleton archive not found: {skelPath}");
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
        if (rawAnims.Count > 1 && maxThreads > 1) {
            Parallel.For(0, rawAnims.Count, pOpts, idx => {
                var it = rawAnims[idx];
                decodedArr[idx] = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(it.cid, it.ac, srcSkel, dstSkel, it.loops, innerParallelThreads: 1, maxFrames: it.maxFrames);
            });
        } else if (rawAnims.Count == 1) {
            var it = rawAnims[0];
            decodedArr[0] = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(it.cid, it.ac, srcSkel, dstSkel, it.loops, innerParallelThreads: maxThreads, maxFrames: it.maxFrames);
        }

        var session = new BatchSession {
            PartsBndPath = opt.PartsBndPath,
            TargetClothName = targetCd.m_name,
            TargetMaterial = flv.Materials[targetFlvMesh.MaterialIndex].Name,
            TargetNode = flv.Nodes[targetFlvMesh.NodeIndex].Name,
            TargetFlverMeshIdx = targetMeshIdx,
            TargetClothData = targetCd,
            TargetDispMesh = targetFlvMesh,
            TargetNumP = targetProbeRt.NumP,
            TargetNumDispV = targetProbeRt.NumDispV,
            TargetNumTris = targetTris.Length / 3,
            TargetTris = targetTris,
            TargetRootExempt = targetRootExempt,
            PelvisIdx = pelvisIdx,
            RadarStride = Math.Clamp(opt.RadarStride, 1, 4),
            EnableClothCloth = opt.EnableClothCloth,
            EnableRootExempt = opt.EnableRootExempt,
            MaxThreads = maxThreads,
            TargetAuthoredMeta = new {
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
            }
        };
        session.RefSkelW = dstRefW;

        int totalFrames = 0;
        foreach (var dc in decodedArr) {
            session.Clips.Add(new ClipMeta {
                Name = dc.Name,
                StartFrame = totalFrames,
                NumFrames = dc.NumFrames,
                IsIdle = IsIdleClipName(dc.Name),
                IsTurnOrSpin = IsTurnClipName(dc.Name),
                Decoded = dc,
            });
            totalFrames += dc.NumFrames;
        }
        session.TotalFrames = totalFrames;

        var flatSkelW = new Matrix4x4[totalFrames][];
        session.FlatInvRoot = new Matrix4x4[totalFrames];
        session.PelvisPos = new Vector3[totalFrames];
        session.BodyMinY = new float[totalFrames];
        session.TargetRefMinY = new float[totalFrames];
        var refBoxMin = new Vector3[totalFrames];
        var refBoxMax = new Vector3[totalFrames];

        {
            int curF = 0;
            foreach (var cm in session.Clips) {
                var dc = cm.Decoded;
                for (int f = 0; f < dc.NumFrames; f++) {
                    flatSkelW[curF] = dc.WorldPoses[f];
                    session.FlatInvRoot[curF] = Matrix4x4.CreateTranslation(-dc.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dc.RootYaws[f]);
                    session.PelvisPos[curF] = (pelvisIdx >= 0 && pelvisIdx < flatSkelW[curF].Length)
                        ? Vector3.Transform(flatSkelW[curF][pelvisIdx].Translation, session.FlatInvRoot[curF])
                        : new Vector3(0f, 0.90f, 0f);
                    curF++;
                }
            }
        }

        // Precompute target dynamic particle groups & visual rest edges (using bind pose m_simClothPoses[0])
        targetProbeRt.EvalOp0Public(dstRefW);
        float restPelvisX = (pelvisIdx >= 0 && pelvisIdx < dstRefW.Length) ? dstRefW[pelvisIdx].Translation.X : 0f;
        var dynList = new List<int>(targetProbeRt.NumP);
        session.ParticleSideSign = new sbyte[targetProbeRt.NumP];
        for (int i = 0; i < targetProbeRt.NumP; i++) {
            if (targetProbeRt.Sim.m_particleDatas[i].m_invMass > 0f) {
                dynList.Add(i);
                float dx = targetProbeRt.RefP[i].X - restPelvisX;
                if (dx > 0.05f) session.ParticleSideSign[i] = 1;
                else if (dx < -0.05f) session.ParticleSideSign[i] = -1;
            }
        }
        session.DynParticles = dynList.ToArray();
        var dynSortedByY = dynList.OrderBy(i => targetProbeRt.RefP[i].Y).ToArray();
        int hemCount = Math.Max(1, (int)Math.Ceiling(dynSortedByY.Length * 0.25));
        session.HemParticles = dynSortedByY.Take(hemCount).ToArray();

        // Precompute authored 30-step settled bind-pose contour (anti-balloon bulge baseline for collider optimization)
        {
            targetProbeRt.ResetAndApplyOverrides(null, pelvisIdx);
            targetProbeRt.ResetToPose(dstRefW);
            for (int sf = 0; sf < 30; sf++) targetProbeRt.Step(dstRefW, 1f / 60f, updateDisplay: false);
            session.AuthoredRestPos = new Vector3[targetProbeRt.NumP];
            session.AuthoredRestNorm = new Vector3[targetProbeRt.NumP];
            for (int i = 0; i < targetProbeRt.NumP; i++) {
                session.AuthoredRestPos[i] = targetProbeRt.Pos[i];
                var n = targetProbeRt.RefN[i];
                session.AuthoredRestNorm[i] = n.LengthSquared() > 1e-8f ? Vector3.Normalize(n) : Vector3.UnitZ;
            }
        }

        // Unique visual edges from sim cloth triangles (for recipe-agnostic visual stretch & fold-crease measurement)
        {
            var restPos = targetProbeRt.Sim.m_simClothPoses[0].m_positions;
            var simT = targetProbeRt.Sim.m_triangleIndices;
            var seen = new HashSet<long>();
            var edges = new List<SimEdge>(simT.Count);
            void AddEdge(int a, int b) {
                if (a == b) return;
                if (targetProbeRt.Sim.m_particleDatas[a].m_invMass == 0f && targetProbeRt.Sim.m_particleDatas[b].m_invMass == 0f) return;
                int lo = a < b ? a : b, hi = a < b ? b : a;
                long key = ((long)lo << 32) | (uint)hi;
                if (!seen.Add(key)) return;
                var pa = new Vector3(restPos[lo].X, restPos[lo].Y, restPos[lo].Z);
                var pb = new Vector3(restPos[hi].X, restPos[hi].Y, restPos[hi].Z);
                float len = Vector3.Distance(pa, pb);
                if (len > 1e-4f) edges.Add(new SimEdge { A = lo, B = hi, InvRestLen = 1f / len });
            }
            for (int t = 0; t + 2 < simT.Count; t += 3) {
                AddEdge(simT[t], simT[t + 1]);
                AddEdge(simT[t + 1], simT[t + 2]);
                AddEdge(simT[t + 2], simT[t]);
            }
            session.VisualEdges = edges.ToArray();
        }

        // Precompute per-frame TargetRefMinY & spatial pruning AABB (expanded by 0.75m)
        for (int fr = 0; fr < totalFrames; fr++) {
            targetProbeRt.EvalOp0Public(flatSkelW[fr]);
            var invR = session.FlatInvRoot[fr];
            Vector3 bMin = new(float.PositiveInfinity);
            Vector3 bMax = new(float.NegativeInfinity);
            float refMinY = float.PositiveInfinity;
            for (int i = 0; i < targetProbeRt.NumP; i++) {
                var q = Vector3.Transform(targetProbeRt.RefP[i], invR);
                if (q.Y < refMinY) refMinY = q.Y;
                bMin = Vector3.Min(bMin, q);
                bMax = Vector3.Max(bMax, q);
            }
            session.TargetRefMinY[fr] = float.IsFinite(refMinY) ? refMinY : 0f;
            var padV = new Vector3(0.75f, 0.75f, 0.75f);
            refBoxMin[fr] = bMin - padV;
            refBoxMax[fr] = bMax + padV;
        }

        // Precompute fused skinning matrices for static body meshes
        var flatSkinMats = new Matrix4x4[totalFrames][];
        Parallel.For(0, totalFrames, pOpts, fr => {
            var skelW = flatSkelW[fr];
            var invR = session.FlatInvRoot[fr];
            var sm = new Matrix4x4[nNodes];
            for (int ni = 0; ni < nNodes; ni++) {
                int bi = flvNodeToHkx[ni];
                sm[ni] = bi >= 0 ? (flvInvBind[ni] * skelW[bi] * invR) : invR;
            }
            flatSkinMats[fr] = sm;
        });

        // Background tasks: skin static body meshes + simulate all non-target cloth domains
        var staticSlots = new List<int>();
        var bgClothSlots = new List<int>();
        var bgMeshSlots = new StaticMeshFrameData[skinMeshes.Count + (opt.EnableClothCloth ? Math.Max(0, allCloths.Count - 1) : 0)];
        var bgTasks = new List<Action>();

        for (int sIdx = 0; sIdx < skinMeshes.Count; sIdx++) {
            int slot = sIdx;
            int mi = skinMeshes[sIdx];
            staticSlots.Add(slot);
            bgTasks.Add(() => {
                var m = flv.Meshes[mi];
                int nv = m.Vertices.Count;
                var vertsBuf = new float[totalFrames * nv * 3];
                var n0a = new int[nv]; var n1a = new int[nv]; var n2a = new int[nv]; var n3a = new int[nv];
                var w0a = new float[nv]; var w1a = new float[nv]; var w2a = new float[nv]; var w3a = new float[nv];
                var posA = new Vector3[nv];
                for (int i = 0; i < nv; i++) {
                    var v = m.Vertices[i];
                    posA[i] = v.Position;
                    int n0 = v.BoneIndices[0], n1 = v.BoneIndices[1], n2 = v.BoneIndices[2], n3 = v.BoneIndices[3];
                    float w0 = (n0 >= 0 && n0 < nNodes && flvNodeToHkx[n0] >= 0 && v.BoneWeights[0] > 1e-5f) ? v.BoneWeights[0] : 0f;
                    float w1 = (n1 >= 0 && n1 < nNodes && flvNodeToHkx[n1] >= 0 && v.BoneWeights[1] > 1e-5f) ? v.BoneWeights[1] : 0f;
                    float w2 = (n2 >= 0 && n2 < nNodes && flvNodeToHkx[n2] >= 0 && v.BoneWeights[2] > 1e-5f) ? v.BoneWeights[2] : 0f;
                    float w3 = (n3 >= 0 && n3 < nNodes && flvNodeToHkx[n3] >= 0 && v.BoneWeights[3] > 1e-5f) ? v.BoneWeights[3] : 0f;
                    float wSum = w0 + w1 + w2 + w3;
                    if (wSum > 1e-4f) {
                        float invW = 1f / wSum;
                        w0 *= invW; w1 *= invW; w2 *= invW; w3 *= invW;
                    } else { w0 = w1 = w2 = w3 = 0f; }
                    n0a[i] = w0 > 0f ? n0 : -1; n1a[i] = w1 > 0f ? n1 : -1;
                    n2a[i] = w2 > 0f ? n2 : -1; n3a[i] = w3 > 0f ? n3 : -1;
                    w0a[i] = w0; w1a[i] = w1; w2a[i] = w2; w3a[i] = w3;
                }
                for (int fr = 0; fr < totalFrames; fr++) {
                    var sm = flatSkinMats[fr];
                    var invR = session.FlatInvRoot[fr];
                    int fOff = fr * nv * 3;
                    for (int i = 0; i < nv; i++) {
                        Vector3 q;
                        if (n0a[i] >= 0 || n1a[i] >= 0 || n2a[i] >= 0 || n3a[i] >= 0) {
                            q = Vector3.Zero;
                            if (n0a[i] >= 0) q += Vector3.Transform(posA[i], sm[n0a[i]]) * w0a[i];
                            if (n1a[i] >= 0) q += Vector3.Transform(posA[i], sm[n1a[i]]) * w1a[i];
                            if (n2a[i] >= 0) q += Vector3.Transform(posA[i], sm[n2a[i]]) * w2a[i];
                            if (n3a[i] >= 0) q += Vector3.Transform(posA[i], sm[n3a[i]]) * w3a[i];
                        } else {
                            q = Vector3.Transform(posA[i], invR);
                        }
                        vertsBuf[fOff + i * 3] = q.X;
                        vertsBuf[fOff + i * 3 + 1] = q.Y;
                        vertsBuf[fOff + i * 3 + 2] = q.Z;
                    }
                }
                var tList = m.FaceSets[0].Triangulate(false, false);
                var tArr = new int[tList.Count];
                for (int i = 0; i < tArr.Length; i++) tArr[i] = tList[i];
                bgMeshSlots[slot] = new StaticMeshFrameData {
                    MeshIndex = mi,
                    Material = flv.Materials[m.MaterialIndex].Name,
                    Node = flv.Nodes[m.NodeIndex].Name,
                    IsCloth = false,
                    ClothName = "",
                    NumVerts = nv,
                    NumTris = tArr.Length / 3,
                    VertsFlat = vertsBuf,
                    Tris = tArr,
                    RootExemptTris = null,
                };
            });
        }

        if (opt.EnableClothCloth) {
            int nextSlot = skinMeshes.Count;
            for (int cIdx = 0; cIdx < allCloths.Count; cIdx++) {
                if (cIdx == targetIdx) continue;
                int slot = nextSlot++;
                bgClothSlots.Add(slot);
                var (cd, mi) = allCloths[cIdx];
                session.BgClothNames.Add(cd.m_name);
                bgTasks.Add(() => {
                    var m = flv.Meshes[mi];
                    var rt = new ClothQaRunner.ClothSimRuntime(cd, mi, m);
                    rt.FallbackTmBoneIdx = pelvisIdx;
                    int nv = rt.NumDispV;
                    var vertsBuf = new float[totalFrames * nv * 3];
                    int outF = 0;
                    foreach (var cm in session.Clips) {
                        var dc = cm.Decoded;
                        rt.ResetToPose(dc.WorldPoses[0]);
                        for (int s = 0; s < 30; s++) rt.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);
                        for (int f = 0; f < dc.NumFrames; f++) {
                            rt.Step(dc.WorldPoses[f], 1f / 60f, updateDisplay: true);
                            var invR = session.FlatInvRoot[outF];
                            int dOff = outF * nv * 3;
                            for (int i = 0; i < nv; i++) {
                                var q = Vector3.Transform(rt.DispOut[i], invR);
                                vertsBuf[dOff + i * 3] = q.X;
                                vertsBuf[dOff + i * 3 + 1] = q.Y;
                                vertsBuf[dOff + i * 3 + 2] = q.Z;
                            }
                            outF++;
                        }
                    }
                    var tList = m.FaceSets[0].Triangulate(false, false);
                    var tArr = new int[tList.Count];
                    for (int i = 0; i < tArr.Length; i++) tArr[i] = tList[i];
                    var exempt = opt.EnableRootExempt ? rt.ComputeRootExemptTris(tArr) : null;
                    bgMeshSlots[slot] = new StaticMeshFrameData {
                        MeshIndex = mi,
                        Material = flv.Materials[m.MaterialIndex].Name,
                        Node = flv.Nodes[m.NodeIndex].Name,
                        IsCloth = true,
                        ClothName = cd.m_name,
                        NumVerts = nv,
                        NumTris = tArr.Length / 3,
                        VertsFlat = vertsBuf,
                        Tris = tArr,
                        RootExemptTris = exempt,
                    };
                });
            }
        }

        Parallel.ForEach(bgTasks, pOpts, act => act());
        session.AllBgMeshes.AddRange(bgMeshSlots);
        session.HasBgCloths = bgClothSlots.Count > 0;

        foreach (var bm in session.AllBgMeshes) {
            session.BgPostSimMeshes.Add(new ClothQaRunner.PostSimMeshData {
                MeshIndex = bm.MeshIndex,
                Material = bm.Material,
                Node = bm.Node,
                IsCloth = bm.IsCloth,
                ClothName = bm.ClothName,
                NumVerts = bm.NumVerts,
                NumTris = bm.NumTris,
                VertsFlat = bm.VertsFlat,
                Tris = bm.Tris,
                RootExemptTris = bm.RootExemptTris,
            });
        }
        foreach (var cm in session.Clips) {
            session.PostSimClips.Add(new ClothQaRunner.PostSimClipRange {
                Name = cm.Name,
                StartFrame = cm.StartFrame,
                EndFrame = cm.StartFrame + cm.NumFrames - 1,
                Frames = cm.NumFrames,
            });
        }

        if (!string.IsNullOrWhiteSpace(opt.ExportBaseDir)) {
            ExportBaseCache(session, opt.ExportBaseDir);
        }

        // Precompute BodyMinY + spatially-pruned per-frame BVHs ONCE across all cores
        session.BodyBvhs = new ClothQaRadar.FlatBvh[totalFrames];
        session.BgClothBvhs = session.HasBgCloths ? new ClothQaRadar.FlatBvh[totalFrames] : null;
        int totalBodyTrisMax = staticSlots.Sum(s => session.AllBgMeshes[s].NumTris);
        int totalBgClothTrisMax = bgClothSlots.Sum(s => session.AllBgMeshes[s].NumTris);

        Parallel.For(0, totalFrames, pOpts, fr => {
            float bMinY = float.PositiveInfinity;
            for (int k = 0; k < staticSlots.Count; k++) {
                var bm = session.AllBgMeshes[staticSlots[k]];
                int fOff = fr * bm.NumVerts * 3;
                for (int i = 0; i < bm.NumVerts; i++) {
                    float y = bm.VertsFlat[fOff + i * 3 + 1];
                    if (y < bMinY) bMinY = y;
                }
            }
            session.BodyMinY[fr] = float.IsFinite(bMinY) ? bMinY : 0f;

            var rMin = refBoxMin[fr];
            var rMax = refBoxMax[fr];
            var bbvh = new ClothQaRadar.FlatBvh();
            PopulateMergedBvhPruned(bbvh, session.AllBgMeshes, staticSlots, fr, totalBodyTrisMax, rMin, rMax);
            session.BodyBvhs[fr] = bbvh;
            if (session.HasBgCloths) {
                var cbvh = new ClothQaRadar.FlatBvh();
                PopulateMergedBvhPruned(cbvh, session.AllBgMeshes, bgClothSlots, fr, totalBgClothTrisMax, rMin, rMax);
                session.BgClothBvhs[fr] = cbvh;
            }
        });

        sw.Stop();
        session.InitMs = sw.ElapsedMilliseconds;
        return session;
    }

    static void PopulateMergedBvhPruned(
        ClothQaRadar.FlatBvh bvh, List<StaticMeshFrameData> allMeshes, List<int> slots, int frame, int maxTris,
        Vector3 clipMin, Vector3 clipMax)
    {
        if (maxTris <= 0) { bvh.Build(0); return; }
        bvh.EnsureTriCapacity(maxTris);
        const float pad = 1e-5f;
        int dst = 0;
        for (int k = 0; k < slots.Count; k++) {
            int slot = slots[k];
            var mesh = allMeshes[slot];
            int nTris = mesh.NumTris;
            var verts = mesh.VertsFlat;
            var tris = mesh.Tris;
            var exempt = mesh.RootExemptTris;
            int fOff = frame * mesh.NumVerts * 3;
            for (int t = 0; t < nTris; t++) {
                if (exempt != null && exempt[t]) continue;
                int i0 = fOff + tris[t * 3] * 3;
                int i1 = fOff + tris[t * 3 + 1] * 3;
                int i2 = fOff + tris[t * 3 + 2] * 3;
                float x0 = verts[i0], y0 = verts[i0 + 1], z0 = verts[i0 + 2];
                float x1 = verts[i1], y1 = verts[i1 + 1], z1 = verts[i1 + 2];
                float x2 = verts[i2], y2 = verts[i2 + 1], z2 = verts[i2 + 2];
                float minX = (x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2)) - pad;
                float maxX = (x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2)) + pad;
                if (maxX < clipMin.X || minX > clipMax.X) continue;
                float minY = (y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2)) - pad;
                float maxY = (y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2)) + pad;
                if (maxY < clipMin.Y || minY > clipMax.Y) continue;
                float minZ = (z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2)) - pad;
                float maxZ = (z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2)) + pad;
                if (maxZ < clipMin.Z || minZ > clipMax.Z) continue;

                bvh.Tris[dst++] = new ClothQaRadar.TriRef {
                    MinX = minX, MinY = minY, MinZ = minZ,
                    MaxX = maxX, MaxY = maxY, MaxZ = maxZ,
                    CenX = (x0 + x1 + x2) * (1f / 3f),
                    CenY = (y0 + y1 + y2) * (1f / 3f),
                    CenZ = (z0 + z1 + z2) * (1f / 3f),
                    MeshSlot = slot,
                    LocalTri = t,
                };
            }
        }
        bvh.Build(dst);
    }

    static void PopulateTargetFrameBvh(
        ClothQaRadar.FlatBvh bvh, float[] dispVerts, int[] tris, bool[] exempt, int nTris)
    {
        bvh.EnsureTriCapacity(nTris);
        const float pad = 1e-5f;
        int dst = 0;
        for (int t = 0; t < nTris; t++) {
            if (exempt != null && exempt[t]) continue;
            int i0 = tris[t * 3] * 3;
            int i1 = tris[t * 3 + 1] * 3;
            int i2 = tris[t * 3 + 2] * 3;
            float x0 = dispVerts[i0], y0 = dispVerts[i0 + 1], z0 = dispVerts[i0 + 2];
            float x1 = dispVerts[i1], y1 = dispVerts[i1 + 1], z1 = dispVerts[i1 + 2];
            float x2 = dispVerts[i2], y2 = dispVerts[i2 + 1], z2 = dispVerts[i2 + 2];
            float minX = (x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2)) - pad;
            float minY = (y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2)) - pad;
            float minZ = (z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2)) - pad;
            float maxX = (x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2)) + pad;
            float maxY = (y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2)) + pad;
            float maxZ = (z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2)) + pad;
            bvh.Tris[dst++] = new ClothQaRadar.TriRef {
                MinX = minX, MinY = minY, MinZ = minZ,
                MaxX = maxX, MaxY = maxY, MaxZ = maxZ,
                CenX = (x0 + x1 + x2) * (1f / 3f),
                CenY = (y0 + y1 + y2) * (1f / 3f),
                CenZ = (z0 + z1 + z2) * (1f / 3f),
                MeshSlot = 0,
                LocalTri = t,
            };
        }
        bvh.Build(dst);
    }

    // Coarse direction + height visibility weight in root-removed model space (-Z front, +Z back, +Y up).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static double CoarseVisWeight(double cx, double cy, double cz, Vector3 pelvis) {
        double dx = cx - pelvis.X;
        double dy = cy - pelvis.Y;
        double dz = cz - pelvis.Z;
        double rXZ = Math.Sqrt(dx * dx + dz * dz);
        if (dy < -0.12 && rXZ < 0.12) return 0.20;
        double dirW = 1.0;
        if (rXZ > 1e-4) {
            double cosFrontBack = Math.Abs(dz) / rXZ;
            dirW = 0.75 + 0.25 * cosFrontBack;
        }
        if (dy >= -0.05 && dz < 0.05) dirW *= 1.15;
        return dirW;
    }

    static (int hitTris, double areaCm2, double coarseVisCm2) IntersectTargetVsPrebuilt(
        ClothQaRadar.FlatBvh bvhA, float[] vertsA, int[] trisA,
        ClothQaRadar.FlatBvh bvhB, List<StaticMeshFrameData> bgMeshes, int frame,
        Vector3 pelvis, EvalScratch sc)
    {
        if (bvhA.NodeCount == 0 || bvhB.NodeCount == 0) return (0, 0.0, 0.0);
        ref readonly var rA = ref bvhA.Nodes[0];
        ref readonly var rB = ref bvhB.Nodes[0];
        if (!ClothQaRadar.BoxesOverlap(rA.MinX, rA.MinY, rA.MinZ, rA.MaxX, rA.MaxY, rA.MaxZ,
                                       rB.MinX, rB.MinY, rB.MinZ, rB.MaxX, rB.MaxY, rB.MaxZ)) {
            return (0, 0.0, 0.0);
        }

        Array.Clear(sc.HitFlagA, 0, sc.HitFlagA.Length);
        int sp = 0;
        sc.StackA[sp] = 0;
        sc.StackB[sp] = 0;
        sp++;

        int hitCount = 0;
        double areaM2 = 0.0;
        double coarseM2 = 0.0;

        var nodesA = bvhA.Nodes;
        var nodesB = bvhB.Nodes;
        var tRefsA = bvhA.Tris;
        var tRefsB = bvhB.Tris;

        while (sp > 0) {
            sp--;
            int idxA = sc.StackA[sp];
            int idxB = sc.StackB[sp];
            ref readonly var nA = ref nodesA[idxA];
            ref readonly var nB = ref nodesB[idxB];

            if (!ClothQaRadar.BoxesOverlap(nA.MinX, nA.MinY, nA.MinZ, nA.MaxX, nA.MaxY, nA.MaxZ,
                                           nB.MinX, nB.MinY, nB.MinZ, nB.MaxX, nB.MaxY, nB.MaxZ)) {
                continue;
            }

            if (nA.Count > 0 && nB.Count > 0) {
                int endA = nA.Left + nA.Count;
                int endB = nB.Left + nB.Count;
                for (int ia = nA.Left; ia < endA; ia++) {
                    ref readonly var ta = ref tRefsA[ia];
                    int locA = ta.LocalTri;
                    if (sc.HitFlagA[locA]) continue;

                    int tOffA = locA * 3;
                    int a0 = trisA[tOffA] * 3;
                    int a1 = trisA[tOffA + 1] * 3;
                    int a2 = trisA[tOffA + 2] * 3;
                    double a0x = vertsA[a0], a0y = vertsA[a0 + 1], a0z = vertsA[a0 + 2];
                    double a1x = vertsA[a1], a1y = vertsA[a1 + 1], a1z = vertsA[a1 + 2];
                    double a2x = vertsA[a2], a2y = vertsA[a2 + 1], a2z = vertsA[a2 + 2];

                    for (int ib = nB.Left; ib < endB; ib++) {
                        ref readonly var tb = ref tRefsB[ib];
                        if (!ClothQaRadar.BoxesOverlap(ta.MinX, ta.MinY, ta.MinZ, ta.MaxX, ta.MaxY, ta.MaxZ,
                                                       tb.MinX, tb.MinY, tb.MinZ, tb.MaxX, tb.MaxY, tb.MaxZ)) {
                            continue;
                        }
                        var mB = bgMeshes[tb.MeshSlot];
                        int offB = frame * mB.NumVerts * 3;
                        int tOffB = tb.LocalTri * 3;
                        int b0 = offB + mB.Tris[tOffB] * 3;
                        int b1 = offB + mB.Tris[tOffB + 1] * 3;
                        int b2 = offB + mB.Tris[tOffB + 2] * 3;

                        if (ClothQaRadar.TriTriStrict(
                            a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
                            mB.VertsFlat[b0], mB.VertsFlat[b0 + 1], mB.VertsFlat[b0 + 2],
                            mB.VertsFlat[b1], mB.VertsFlat[b1 + 1], mB.VertsFlat[b1 + 2],
                            mB.VertsFlat[b2], mB.VertsFlat[b2 + 1], mB.VertsFlat[b2 + 2]))
                        {
                            sc.HitFlagA[locA] = true;
                            hitCount++;
                            double ux = a1x - a0x, uy = a1y - a0y, uz = a1z - a0z;
                            double vx = a2x - a0x, vy = a2y - a0y, vz = a2z - a0z;
                            double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                            double triArea = 0.5 * Math.Sqrt(nx * nx + ny * ny + nz * nz);
                            double cx = (a0x + a1x + a2x) * (1.0 / 3.0);
                            double cy = (a0y + a1y + a2y) * (1.0 / 3.0);
                            double cz = (a0z + a1z + a2z) * (1.0 / 3.0);
                            areaM2 += triArea;
                            coarseM2 += triArea * CoarseVisWeight(cx, cy, cz, pelvis);
                            break;
                        }
                    }
                }
            } else {
                if (sp + 4 >= sc.StackA.Length) {
                    Array.Resize(ref sc.StackA, sc.StackA.Length * 2);
                    Array.Resize(ref sc.StackB, sc.StackB.Length * 2);
                }
                bool splitA;
                if (nA.Count > 0) splitA = false;
                else if (nB.Count > 0) splitA = true;
                else {
                    float volA = (nA.MaxX - nA.MinX) + (nA.MaxY - nA.MinY) + (nA.MaxZ - nA.MinZ);
                    float volB = (nB.MaxX - nB.MinX) + (nB.MaxY - nB.MinY) + (nB.MaxZ - nB.MinZ);
                    splitA = volA >= volB;
                }
                if (splitA) {
                    sc.StackA[sp] = nA.Left;     sc.StackB[sp] = idxB; sp++;
                    sc.StackA[sp] = nA.Left + 1; sc.StackB[sp] = idxB; sp++;
                } else {
                    sc.StackA[sp] = idxA; sc.StackB[sp] = nB.Left;     sp++;
                    sc.StackA[sp] = idxA; sc.StackB[sp] = nB.Left + 1; sp++;
                }
            }
        }
        return (hitCount, areaM2 * 1e4, coarseM2 * 1e4);
    }

    static double Quantile(List<float> list, double q) {
        if (list == null || list.Count == 0) return 0.0;
        list.Sort();
        double idx = Math.Clamp(q, 0.0, 1.0) * (list.Count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(list.Count - 1, lo + 1);
        double t = idx - lo;
        return list[lo] * (1.0 - t) + list[hi] * t;
    }

    static void WriteFloatArray(string path, float[] data) {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    static void WriteIntArray(string path, int[] data) {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    static void ExportBaseCache(BatchSession sess, string baseDir) {
        Directory.CreateDirectory(baseDir);
        var pelFlat = new float[sess.TotalFrames * 3];
        for (int f = 0; f < sess.TotalFrames; f++) {
            pelFlat[f * 3 + 0] = sess.PelvisPos[f].X;
            pelFlat[f * 3 + 1] = sess.PelvisPos[f].Y;
            pelFlat[f * 3 + 2] = sess.PelvisPos[f].Z;
        }
        WriteFloatArray(Path.Combine(baseDir, "pelvis_pos.f32"), pelFlat);

        var meshesMeta = new List<object>(sess.AllBgMeshes.Count + 1);
        foreach (var bm in sess.AllBgMeshes) {
            string vf = $"mesh_{bm.MeshIndex}_verts.f32";
            string tf = $"mesh_{bm.MeshIndex}_tris.i32";
            WriteFloatArray(Path.Combine(baseDir, vf), bm.VertsFlat);
            WriteIntArray(Path.Combine(baseDir, tf), bm.Tris);
            meshesMeta.Add(new {
                meshIndex = bm.MeshIndex,
                material = bm.Material,
                node = bm.Node,
                isCloth = bm.IsCloth,
                clothName = bm.ClothName,
                numVerts = bm.NumVerts,
                numTris = bm.NumTris,
                vertsFile = vf,
                trisFile = tf,
            });
        }
        // Write target mesh tris (verts will be supplied per candidate directory)
        string tgtTf = $"mesh_{sess.TargetFlverMeshIdx}_tris.i32";
        string tgtVf = $"mesh_{sess.TargetFlverMeshIdx}_verts.f32";
        WriteIntArray(Path.Combine(baseDir, tgtTf), sess.TargetTris);
        meshesMeta.Add(new {
            meshIndex = sess.TargetFlverMeshIdx,
            material = sess.TargetMaterial,
            node = sess.TargetNode,
            isCloth = true,
            clothName = sess.TargetClothName,
            numVerts = sess.TargetNumDispV,
            numTris = sess.TargetNumTris,
            vertsFile = tgtVf,
            trisFile = tgtTf,
        });

        var meta = new {
            solverVersion = "havok2018_exact_v2_batch_base",
            sourceParts = sess.PartsBndPath,
            fps = 60,
            totalFrames = sess.TotalFrames,
            pelvisFile = "pelvis_pos.f32",
            clips = sess.PostSimClips.Select(c => new { name = c.Name, startFrame = c.StartFrame, endFrame = c.EndFrame, frames = c.Frames }).ToList(),
            meshes = meshesMeta,
        };
        File.WriteAllText(Path.Combine(baseDir, "qa_meta.json"), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
    }

    static double R4(double v) => Math.Round(double.IsFinite(v) ? v : 0.0, 4);

    static object EvaluateCandidate(BatchSession sess, CandidateSpec cand, EvalScratch sc) {
        var sw = Stopwatch.StartNew();
        var rt = sc.Runtime;
        rt.ResetAndApplyOverrides(cand.Overrides, sess.PelvisIdx);

        // Quick 30-step bind-pose settle to measure outward silhouette bulge vs authored (anti-balloon guard for collider opt)
        double restBulgeMeanMm = 0.0, restBulgeP95Mm = 0.0, restBulgeMaxMm = 0.0;
        if (sess.AuthoredRestPos != null && sess.DynParticles.Length > 0) {
            rt.ResetToPose(sess.RefSkelW);
            for (int sf = 0; sf < 30; sf++) rt.Step(sess.RefSkelW, 1f / 60f, updateDisplay: false);
            sc.LagSamples.Clear();
            double bSum = 0.0;
            for (int k = 0; k < sess.DynParticles.Length; k++) {
                int pi = sess.DynParticles[k];
                var diff = rt.Pos[pi] - sess.AuthoredRestPos[pi];
                float outwardMm = MathF.Max(0f, Vector3.Dot(diff, sess.AuthoredRestNorm[pi])) * 1000f;
                bSum += outwardMm;
                if (outwardMm > restBulgeMaxMm) restBulgeMaxMm = outwardMm;
                sc.LagSamples.Add(outwardMm);
            }
            restBulgeMeanMm = bSum / sess.DynParticles.Length;
            restBulgeP95Mm = Quantile(sc.LagSamples, 0.95);
            sc.LagSamples.Clear();
        }

        int numP = sess.TargetNumP;
        int numDispV = sess.TargetNumDispV;
        int nDyn = sess.DynParticles.Length;
        int nHem = sess.HemParticles.Length;
        bool doExport = !string.IsNullOrWhiteSpace(cand.ExportDir);
        float[] exportDispAll = doExport ? new float[sess.TotalFrames * numDispV * 3] : null;
        int nEdges = sess.VisualEdges.Length;
        int stride = sess.RadarStride;

        sc.GlobalMotionLag.Clear();
        sc.GlobalMotionJitter.Clear();
        sc.GlobalVisEdge.Clear();
        sc.GlobalLinkStretch.Clear();
        sc.GlobalLinkComp.Clear();
        sc.GlobalHemLift.Clear();

        int gNanOrExplode = 0;
        bool abortedExploded = false;
        double gMaxPelvisDistM = 0.0;

        int gBodyHitFrames = 0, gBodyMaxStreak = 0, gBodyStreakGe4 = 0;
        double gBodyAreaSum = 0.0, gBodyAreaPeak = 0.0, gBodyCoarseSum = 0.0, gBodyCoarsePeak = 0.0;

        int gClothHitFrames = 0, gClothMaxStreak = 0, gClothStreakGe4 = 0;
        double gClothAreaSum = 0.0, gClothAreaPeak = 0.0, gClothCoarseSum = 0.0, gClothCoarsePeak = 0.0;

        double gMotionLagSum = 0.0; long gMotionLagCnt = 0;
        double gMotionOffsetRefSum = 0.0; long gMotionOffsetRefCnt = 0;
        double gMotionRelVelSum = 0.0; long gMotionRelVelCnt = 0;
        double gJitterMaxMm = 0.0;
        double gIdleJitterSum = 0.0; long gIdleJitterCnt = 0;
        double gIdleMaxJitterMm = 0.0;
        bool hasIdleClip = false;

        double gVisStretchMax = 1.0, gVisCompMin = 1.0;
        long gVisFoldCnt = 0, gVisEdgeTotalCnt = 0;
        double gLinkStretchMax = 0.0, gLinkCompMax = 0.0;
        long gLrLockCnt = 0, gLrTotalCnt = 0;

        double gGroundPenMaxMm = 0.0; int gGroundPenFrames = 0;
        double gGroundExcessMaxMm = 0.0; int gGroundExcessFrames = 0;
        double gHemLiftMaxMm = 0.0;

        double gTurnSettleErrSum = 0.0; int gTurnSettleClipCnt = 0;
        double gTurnCrossMidMax = 0.0;
        double gAllEndSettleErrSum = 0.0; int gAllEndSettleClipCnt = 0;
        double gAllEndCrossMidMax = 0.0;

        var perClipList = new List<object>(sess.Clips.Count);

        int globalF = 0;
        foreach (var cm in sess.Clips) {
            var dc = cm.Decoded;
            rt.ResetToPose(dc.WorldPoses[0]);
            for (int s = 0; s < 30; s++) rt.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);

            var invRoot0 = sess.FlatInvRoot[globalF];
            for (int i = 0; i < numP; i++) {
                var p0 = Vector3.Transform(rt.Pos[i], invRoot0);
                var r0 = Vector3.Transform(rt.RefP[i], invRoot0);
                sc.U0[i] = p0 - r0;
                sc.UPrev[i] = sc.U0[i];
                sc.UPrev2[i] = sc.U0[i];
            }

            sc.LagSamples.Clear();
            sc.JitterSamples.Clear();
            sc.VisEdgeSamples.Clear();
            sc.LinkStretchSamples.Clear();
            sc.LinkCompSamples.Clear();
            sc.HemLiftSamples.Clear();

            int cNan = 0;
            int cBodyHitFrames = 0, cBodyCurStreak = 0, cBodyMaxStreak = 0, cBodyStreakGe4 = 0;
            double cBodyAreaSum = 0.0, cBodyAreaPeak = 0.0, cBodyCoarseSum = 0.0, cBodyCoarsePeak = 0.0;
            int cClothHitFrames = 0, cClothCurStreak = 0, cClothMaxStreak = 0, cClothStreakGe4 = 0;
            double cClothAreaSum = 0.0, cClothAreaPeak = 0.0, cClothCoarseSum = 0.0, cClothCoarsePeak = 0.0;

            double cLagSum = 0.0; long cLagCnt = 0;
            double cRelStepSum = 0.0; long cRelStepCnt = 0;
            double cRelStepMaxMm = 0.0;
            double cJitterMaxMm = 0.0;
            double cVisStretchMax = 1.0, cVisCompMin = 1.0;
            long cVisFoldCnt = 0, cVisEdgeTotalCnt = 0;
            double cLinkStretchMax = 0.0, cLinkCompMax = 0.0;
            long cLrLockCnt = 0, cLrTotalCnt = 0;
            double cGroundPenMaxMm = 0.0; int cGroundPenFrames = 0;
            double cGroundExcessMaxMm = 0.0; int cGroundExcessFrames = 0;
            double cHemLiftMaxMm = 0.0;

            int tailStart = Math.Max(0, dc.NumFrames - Math.Min(12, dc.NumFrames));
            double tailSettleSqSum = 0.0; long tailSettleCnt = 0;
            long tailCrossCnt = 0, tailSideTotal = 0;

            if (cm.IsIdle) hasIdleClip = true;

            for (int f = 0; f < dc.NumFrames; f++) {
                var skelW = dc.WorldPoses[f];
                bool runRadarThisFrame = (stride <= 1) || ((f % stride) == 0);
                rt.Step(skelW, 1f / 60f, updateDisplay: runRadarThisFrame || doExport);
                var invR = sess.FlatInvRoot[globalF];
                var pelvis = sess.PelvisPos[globalF];

                // 1. Stability & dynamic particle kinematics (ALWAYS exact 60Hz!)
                bool frameExploded = false;
                float frameSimMinY = float.PositiveInfinity;
                for (int k = 0; k < nDyn; k++) {
                    int pi = sess.DynParticles[k];
                    var pInv = Vector3.Transform(rt.Pos[pi], invR);
                    if (!float.IsFinite(pInv.X) || !float.IsFinite(pInv.Y) || !float.IsFinite(pInv.Z)) {
                        frameExploded = true;
                        break;
                    }
                    float distPelvis = Vector3.Distance(pInv, pelvis);
                    if (distPelvis > gMaxPelvisDistM) gMaxPelvisDistM = distPelvis;
                    if (distPelvis > 3.5f) {
                        frameExploded = true;
                        break;
                    }
                    if (pInv.Y < frameSimMinY) frameSimMinY = pInv.Y;

                    var rInv = Vector3.Transform(rt.RefP[pi], invR);
                    var u = pInv - rInv;
                    sc.UCur[pi] = u;

                    float lagMm = Vector3.Distance(u, sc.U0[pi]) * 1000f;
                    float refOffMm = u.Length() * 1000f;
                    cLagSum += lagMm; cLagCnt++;
                    if (!cm.IsIdle) {
                        gMotionLagSum += lagMm; gMotionLagCnt++;
                        gMotionOffsetRefSum += refOffMm; gMotionOffsetRefCnt++;
                        if ((f & 1) == 0) sc.GlobalMotionLag.Add(lagMm);
                    }
                    if ((f & 1) == 0) sc.LagSamples.Add(lagMm);

                    if (f >= 1) {
                        float stepMm = Vector3.Distance(u, sc.UPrev[pi]) * 1000f;
                        cRelStepSum += stepMm; cRelStepCnt++;
                        if (stepMm > cRelStepMaxMm) cRelStepMaxMm = stepMm;
                        if (cm.IsIdle) {
                            gIdleJitterSum += stepMm; gIdleJitterCnt++;
                            if (stepMm > gIdleMaxJitterMm) gIdleMaxJitterMm = stepMm;
                        } else {
                            gMotionRelVelSum += stepMm * 0.06;
                            gMotionRelVelCnt++;
                        }
                    }
                    if (f >= 2) {
                        var accel = u - 2f * sc.UPrev[pi] + sc.UPrev2[pi];
                        float jitMm = accel.Length() * 1000f;
                        if (jitMm > cJitterMaxMm) cJitterMaxMm = jitMm;
                        if (jitMm > gJitterMaxMm) gJitterMaxMm = jitMm;
                        if ((f & 1) == 0) {
                            sc.JitterSamples.Add(jitMm);
                            if (!cm.IsIdle) sc.GlobalMotionJitter.Add(jitMm);
                        }
                    }

                    // Solver link excess stretch & compression (0.0 = rest, +0.25 = 25% stretched/compressed)
                    float sr = rt.LastStretchRatio[pi];
                    float cr = rt.LastCompRatio[pi];
                    if (sr > cLinkStretchMax) cLinkStretchMax = sr;
                    if (sr > gLinkStretchMax) gLinkStretchMax = sr;
                    if (cr > cLinkCompMax) cLinkCompMax = cr;
                    if (cr > gLinkCompMax) gLinkCompMax = cr;
                    if ((f & 3) == 0) {
                        sc.LinkStretchSamples.Add(sr);
                        sc.GlobalLinkStretch.Add(sr);
                        sc.LinkCompSamples.Add(cr);
                        sc.GlobalLinkComp.Add(cr);
                    }

                    cLrTotalCnt++; gLrTotalCnt++;
                    if ((rt.LastFlags[pi] & 7) != 0) { cLrLockCnt++; gLrLockCnt++; }

                    if (f >= tailStart) {
                        tailSettleSqSum += (double)lagMm * lagMm;
                        tailSettleCnt++;
                        sbyte sgn = sess.ParticleSideSign[pi];
                        if (sgn != 0) {
                            tailSideTotal++;
                            float dxP = pInv.X - pelvis.X;
                            if ((sgn > 0 && dxP < -0.02f) || (sgn < 0 && dxP > 0.02f)) tailCrossCnt++;
                        }
                    }
                }

                if (frameExploded) {
                    cNan++;
                    gNanOrExplode++;
                    if (gNanOrExplode >= 5) {
                        abortedExploded = true;
                        break;
                    }
                    globalF++;
                    continue;
                }

                for (int k = 0; k < nDyn; k++) {
                    int pi = sess.DynParticles[k];
                    sc.UPrev2[pi] = sc.UPrev[pi];
                    sc.UPrev[pi] = sc.UCur[pi];
                }

                // Recipe-agnostic visual edge length ratio (L / L_bind: 1.0 = unstretched, >1.25 = rubber-band, <0.65 = folded crease)
                if ((f & 1) == 0) {
                    for (int e = 0; e < nEdges; e++) {
                        ref readonly var eg = ref sess.VisualEdges[e];
                        float ratio = Vector3.Distance(rt.Pos[eg.A], rt.Pos[eg.B]) * eg.InvRestLen;
                        cVisEdgeTotalCnt++; gVisEdgeTotalCnt++;
                        if (ratio > cVisStretchMax) cVisStretchMax = ratio;
                        if (ratio > gVisStretchMax) gVisStretchMax = ratio;
                        if (ratio < cVisCompMin) cVisCompMin = ratio;
                        if (ratio < gVisCompMin) gVisCompMin = ratio;
                        if (ratio < 0.65f) { cVisFoldCnt++; gVisFoldCnt++; }
                        if ((f & 3) == 0) {
                            sc.VisEdgeSamples.Add(ratio);
                            sc.GlobalVisEdge.Add(ratio);
                        }
                    }
                }

                // Hem lift monitor
                if (!cm.IsIdle) {
                    float frameHemMax = 0f;
                    for (int k = 0; k < nHem; k++) {
                        int pi = sess.HemParticles[k];
                        float liftMm = (sc.UCur[pi].Y - sc.U0[pi].Y) * 1000f;
                        if (liftMm > frameHemMax) frameHemMax = liftMm;
                    }
                    if (frameHemMax > cHemLiftMaxMm) cHemLiftMaxMm = frameHemMax;
                    if (frameHemMax > gHemLiftMaxMm) gHemLiftMaxMm = frameHemMax;
                    sc.HemLiftSamples.Add(frameHemMax);
                    sc.GlobalHemLift.Add(frameHemMax);
                }

                // Ground penetration (both absolute below floor & crouch-aware excess beyond RefP)
                float groundY = MathF.Min(0.0f, sess.BodyMinY[globalF]);
                float refFloorY = MathF.Min(groundY, sess.TargetRefMinY[globalF]);
                if (frameSimMinY < groundY - 0.002f) {
                    double penMm = (groundY - frameSimMinY) * 1000.0;
                    cGroundPenFrames++; gGroundPenFrames++;
                    if (penMm > cGroundPenMaxMm) cGroundPenMaxMm = penMm;
                    if (penMm > gGroundPenMaxMm) gGroundPenMaxMm = penMm;
                }
                if (frameSimMinY < refFloorY - 0.002f) {
                    double exMm = (refFloorY - frameSimMinY) * 1000.0;
                    cGroundExcessFrames++; gGroundExcessFrames++;
                    if (exMm > cGroundExcessMaxMm) cGroundExcessMaxMm = exMm;
                    if (exMm > gGroundExcessMaxMm) gGroundExcessMaxMm = exMm;
                }

                // 2. Exact dual-track clipping radar against spatially-pruned prebuilt BVHs
                if (runRadarThisFrame || doExport) {
                    int expOff = doExport ? (globalF * numDispV * 3) : 0;
                    for (int i = 0; i < numDispV; i++) {
                        var q = Vector3.Transform(rt.DispOut[i], invR);
                        sc.DispFrameVerts[i * 3 + 0] = q.X;
                        sc.DispFrameVerts[i * 3 + 1] = q.Y;
                        sc.DispFrameVerts[i * 3 + 2] = q.Z;
                        if (doExport) {
                            exportDispAll[expOff + i * 3 + 0] = q.X;
                            exportDispAll[expOff + i * 3 + 1] = q.Y;
                            exportDispAll[expOff + i * 3 + 2] = q.Z;
                        }
                    }
                }
                if (runRadarThisFrame) {
                    PopulateTargetFrameBvh(sc.TargetBvh, sc.DispFrameVerts, sess.TargetTris, sess.TargetRootExempt, sess.TargetNumTris);

                    int stepW = Math.Min(stride, dc.NumFrames - f);
                    var (bHits, bArea, bCoarse) = IntersectTargetVsPrebuilt(
                        sc.TargetBvh, sc.DispFrameVerts, sess.TargetTris,
                        sess.BodyBvhs[globalF], sess.AllBgMeshes, globalF, pelvis, sc);
                    if (bHits > 0) {
                        cBodyHitFrames += stepW; gBodyHitFrames += stepW;
                        cBodyCurStreak += stepW;
                        if (cBodyCurStreak > cBodyMaxStreak) cBodyMaxStreak = cBodyCurStreak;
                        if (cBodyCurStreak > gBodyMaxStreak) gBodyMaxStreak = cBodyCurStreak;
                        cBodyAreaSum += bArea * stepW; gBodyAreaSum += bArea * stepW;
                        if (bArea > cBodyAreaPeak) cBodyAreaPeak = bArea;
                        if (bArea > gBodyAreaPeak) gBodyAreaPeak = bArea;
                        cBodyCoarseSum += bCoarse * stepW; gBodyCoarseSum += bCoarse * stepW;
                        if (bCoarse > cBodyCoarsePeak) cBodyCoarsePeak = bCoarse;
                        if (bCoarse > gBodyCoarsePeak) gBodyCoarsePeak = bCoarse;
                    } else {
                        if (cBodyCurStreak >= 4) { cBodyStreakGe4 += cBodyCurStreak; gBodyStreakGe4 += cBodyCurStreak; }
                        cBodyCurStreak = 0;
                    }

                    if (sess.HasBgCloths) {
                        var (cHits, cArea, cCoarse) = IntersectTargetVsPrebuilt(
                            sc.TargetBvh, sc.DispFrameVerts, sess.TargetTris,
                            sess.BgClothBvhs[globalF], sess.AllBgMeshes, globalF, pelvis, sc);
                        if (cHits > 0) {
                            cClothHitFrames += stepW; gClothHitFrames += stepW;
                            cClothCurStreak += stepW;
                            if (cClothCurStreak > cClothMaxStreak) cClothMaxStreak = cClothCurStreak;
                            if (cClothCurStreak > gClothMaxStreak) gClothMaxStreak = cClothCurStreak;
                            cClothAreaSum += cArea * stepW; gClothAreaSum += cArea * stepW;
                            if (cArea > cClothAreaPeak) cClothAreaPeak = cArea;
                            if (cArea > gClothAreaPeak) gClothAreaPeak = cArea;
                            cClothCoarseSum += cCoarse * stepW; gClothCoarseSum += cCoarse * stepW;
                            if (cCoarse > cClothCoarsePeak) cClothCoarsePeak = cCoarse;
                            if (cCoarse > gClothCoarsePeak) gClothCoarsePeak = cCoarse;
                        } else {
                            if (cClothCurStreak >= 4) { cClothStreakGe4 += cClothCurStreak; gClothStreakGe4 += cClothCurStreak; }
                            cClothCurStreak = 0;
                        }
                    }
                }

                globalF++;
            }

            if (cBodyCurStreak >= 4) { cBodyStreakGe4 += cBodyCurStreak; gBodyStreakGe4 += cBodyCurStreak; }
            if (cClothCurStreak >= 4) { cClothStreakGe4 += cClothCurStreak; gClothStreakGe4 += cClothCurStreak; }

            double endSettleRmsMm = tailSettleCnt > 0 ? Math.Sqrt(tailSettleSqSum / tailSettleCnt) : 0.0;
            double endCrossRatio = tailSideTotal > 0 ? (double)tailCrossCnt / tailSideTotal : 0.0;
            gAllEndSettleErrSum += endSettleRmsMm; gAllEndSettleClipCnt++;
            if (endCrossRatio > gAllEndCrossMidMax) gAllEndCrossMidMax = endCrossRatio;
            if (cm.IsTurnOrSpin) {
                gTurnSettleErrSum += endSettleRmsMm; gTurnSettleClipCnt++;
                if (endCrossRatio > gTurnCrossMidMax) gTurnCrossMidMax = endCrossRatio;
            }

            perClipList.Add(new {
                name = cm.Name,
                frames = dc.NumFrames,
                is_idle = cm.IsIdle,
                is_turn = cm.IsTurnOrSpin,
                nan_or_explode_frames = cNan,
                body_hit_frames = Math.Min(dc.NumFrames, cBodyHitFrames),
                body_area_sum_cm2 = R4(cBodyAreaSum),
                body_area_peak_cm2 = R4(cBodyAreaPeak),
                body_coarse_vis_sum = R4(cBodyCoarseSum),
                body_coarse_vis_peak = R4(cBodyCoarsePeak),
                body_max_streak_frames = Math.Min(dc.NumFrames, cBodyMaxStreak),
                body_streak_ge4_frames = Math.Min(dc.NumFrames, cBodyStreakGe4),
                cloth_hit_frames = Math.Min(dc.NumFrames, cClothHitFrames),
                cloth_area_sum_cm2 = R4(cClothAreaSum),
                cloth_area_peak_cm2 = R4(cClothAreaPeak),
                cloth_coarse_vis_sum = R4(cClothCoarseSum),
                cloth_coarse_vis_peak = R4(cClothCoarsePeak),
                cloth_max_streak_frames = Math.Min(dc.NumFrames, cClothMaxStreak),
                cloth_streak_ge4_frames = Math.Min(dc.NumFrames, cClothStreakGe4),
                lag_swing_mean_mm = R4(cLagCnt > 0 ? cLagSum / cLagCnt : 0.0),
                lag_swing_p90_mm = R4(Quantile(sc.LagSamples, 0.90)),
                rel_step_mean_mm = R4(cRelStepCnt > 0 ? cRelStepSum / cRelStepCnt : 0.0),
                rel_step_max_mm = R4(cRelStepMaxMm),
                jitter_spike_p95_mm = R4(Quantile(sc.JitterSamples, 0.95)),
                jitter_spike_max_mm = R4(cJitterMaxMm),
                visual_stretch_p95_ratio = R4(Quantile(sc.VisEdgeSamples, 0.95)),
                visual_stretch_max_ratio = R4(cVisStretchMax),
                visual_comp_p05_ratio = R4(Quantile(sc.VisEdgeSamples, 0.05)),
                visual_comp_min_ratio = R4(cVisCompMin),
                fold_crease_ratio = R4(cVisEdgeTotalCnt > 0 ? (double)cVisFoldCnt / cVisEdgeTotalCnt : 0.0),
                link_stretch_excess_p95 = R4(Quantile(sc.LinkStretchSamples, 0.95)),
                link_comp_p95 = R4(Quantile(sc.LinkCompSamples, 0.95)),
                lr_lock_ratio = R4(cLrTotalCnt > 0 ? (double)cLrLockCnt / cLrTotalCnt : 0.0),
                ground_pen_max_mm = R4(cGroundPenMaxMm),
                ground_pen_frames = cGroundPenFrames,
                ground_pen_excess_max_mm = R4(cGroundExcessMaxMm),
                ground_pen_excess_frames = cGroundExcessFrames,
                hem_lift_p95_mm = R4(Quantile(sc.HemLiftSamples, 0.95)),
                hem_lift_max_mm = R4(cHemLiftMaxMm),
                end_settle_err_mm = R4(endSettleRmsMm),
                end_cross_midline_ratio = R4(endCrossRatio),
            });

            if (abortedExploded) break;
        }

        if (doExport && !abortedExploded && gNanOrExplode == 0) {
            Directory.CreateDirectory(cand.ExportDir);
            WriteFloatArray(Path.Combine(cand.ExportDir, $"mesh_{sess.TargetFlverMeshIdx}_verts.f32"), exportDispAll);
            var radarMeshes = new List<ClothQaRunner.PostSimMeshData>(sess.BgPostSimMeshes.Count + 1);
            radarMeshes.AddRange(sess.BgPostSimMeshes);
            radarMeshes.Add(new ClothQaRunner.PostSimMeshData {
                MeshIndex = sess.TargetFlverMeshIdx,
                Material = sess.TargetMaterial,
                Node = sess.TargetNode,
                IsCloth = true,
                ClothName = sess.TargetClothName,
                NumVerts = numDispV,
                NumTris = sess.TargetNumTris,
                VertsFlat = exportDispAll,
                Tris = sess.TargetTris,
                RootExemptTris = sess.TargetRootExempt,
            });
            ClothQaRadar.RunFromMemory(
                new ClothQaRunner.PostSimContext {
                    OutDir = cand.ExportDir,
                    TotalFrames = sess.TotalFrames,
                    MaxThreads = 1,
                    SkipStatic = false,
                    Clips = sess.PostSimClips,
                    Meshes = radarMeshes,
                },
                new ClothQaRadar.RadarOptions {
                    EnableClothCloth = sess.EnableClothCloth,
                    EnableRootExempt = sess.EnableRootExempt,
                    FocusClothName = sess.TargetClothName,
                    MaxThreads = 1,
                    WriteReportJson = false,
                }
            );
        }

        sw.Stop();
        int tf = Math.Max(1, sess.TotalFrames);
        double turnSettleFinal = gTurnSettleClipCnt > 0
            ? (gTurnSettleErrSum / gTurnSettleClipCnt)
            : (gAllEndSettleClipCnt > 0 ? gAllEndSettleErrSum / gAllEndSettleClipCnt : 0.0);
        double turnCrossFinal = gTurnSettleClipCnt > 0 ? gTurnCrossMidMax : gAllEndCrossMidMax;

        return new {
            id = cand.Id ?? "",
            ok = !abortedExploded && gNanOrExplode == 0,
            exploded = abortedExploded || gNanOrExplode > 0,
            eval_ms = sw.ElapsedMilliseconds,
            overrides = cand.Overrides,
            overall = new {
                total_frames = sess.TotalFrames,
                radar_stride = stride,
                nan_or_explode_frames = gNanOrExplode,
                max_particle_dist_from_pelvis_m = R4(gMaxPelvisDistM),

                body_hit_frames = Math.Min(tf, gBodyHitFrames),
                body_hit_frame_ratio = R4(Math.Min(1.0, (double)gBodyHitFrames / tf)),
                body_area_sum_cm2 = R4(gBodyAreaSum),
                body_area_peak_cm2 = R4(gBodyAreaPeak),
                body_coarse_vis_sum = R4(gBodyCoarseSum),
                body_coarse_vis_peak = R4(gBodyCoarsePeak),
                body_max_streak_frames = Math.Min(tf, gBodyMaxStreak),
                body_streak_ge4_frames = Math.Min(tf, gBodyStreakGe4),

                cloth_hit_frames = Math.Min(tf, gClothHitFrames),
                cloth_hit_frame_ratio = R4(Math.Min(1.0, (double)gClothHitFrames / tf)),
                cloth_area_sum_cm2 = R4(gClothAreaSum),
                cloth_area_peak_cm2 = R4(gClothAreaPeak),
                cloth_coarse_vis_sum = R4(gClothCoarseSum),
                cloth_coarse_vis_peak = R4(gClothCoarsePeak),
                cloth_max_streak_frames = Math.Min(tf, gClothMaxStreak),
                cloth_streak_ge4_frames = Math.Min(tf, gClothStreakGe4),

                lag_swing_mean_mm = R4(gMotionLagCnt > 0 ? gMotionLagSum / gMotionLagCnt : 0.0),
                lag_swing_p90_mm = R4(Quantile(sc.GlobalMotionLag, 0.90)),
                offset_from_ref_mean_mm = R4(gMotionOffsetRefCnt > 0 ? gMotionOffsetRefSum / gMotionOffsetRefCnt : 0.0),
                rel_vel_mean_mps = R4(gMotionRelVelCnt > 0 ? gMotionRelVelSum / gMotionRelVelCnt : 0.0),
                jitter_spike_p95_mm = R4(Quantile(sc.GlobalMotionJitter, 0.95)),
                jitter_spike_max_mm = R4(gJitterMaxMm),

                has_idle_clip = hasIdleClip,
                idle_jitter_mean_mm = hasIdleClip && gIdleJitterCnt > 0 ? (double?)R4(gIdleJitterSum / gIdleJitterCnt) : null,
                idle_jitter_max_mm = hasIdleClip ? (double?)R4(gIdleMaxJitterMm) : null,
                rest_bulge_mean_mm = R4(restBulgeMeanMm),
                rest_bulge_p95_mm = R4(restBulgeP95Mm),
                rest_bulge_max_mm = R4(restBulgeMaxMm),

                visual_stretch_p95_ratio = R4(Quantile(sc.GlobalVisEdge, 0.95)),
                visual_stretch_max_ratio = R4(gVisStretchMax),
                visual_comp_p05_ratio = R4(Quantile(sc.GlobalVisEdge, 0.05)),
                visual_comp_min_ratio = R4(gVisCompMin),
                fold_crease_ratio = R4(gVisEdgeTotalCnt > 0 ? (double)gVisFoldCnt / gVisEdgeTotalCnt : 0.0),
                link_stretch_excess_p95 = R4(Quantile(sc.GlobalLinkStretch, 0.95)),
                link_stretch_excess_max = R4(gLinkStretchMax),
                link_comp_p95 = R4(Quantile(sc.GlobalLinkComp, 0.95)),
                link_comp_max = R4(gLinkCompMax),
                lr_lock_ratio = R4(gLrTotalCnt > 0 ? (double)gLrLockCnt / gLrTotalCnt : 0.0),

                ground_pen_max_mm = R4(gGroundPenMaxMm),
                ground_pen_frames = gGroundPenFrames,
                ground_pen_excess_max_mm = R4(gGroundExcessMaxMm),
                ground_pen_excess_frames = gGroundExcessFrames,
                hem_lift_p95_mm = R4(Quantile(sc.GlobalHemLift, 0.95)),
                hem_lift_max_mm = R4(gHemLiftMaxMm),
                turn_recovery_err_mm = R4(turnSettleFinal),
                turn_cross_midline_ratio = R4(turnCrossFinal),
                end_settle_err_all_mm = R4(gAllEndSettleClipCnt > 0 ? gAllEndSettleErrSum / gAllEndSettleClipCnt : 0.0),
                end_cross_midline_all_ratio = R4(gAllEndCrossMidMax),
            },
            per_clip = perClipList,
        };
    }

    internal static List<CandidateSpec> ParseCandidatesJson(string jsonText) {
        using var doc = JsonDocument.Parse(jsonText);
        var root = doc.RootElement;
        JsonElement arr;
        if (root.ValueKind == JsonValueKind.Array) arr = root;
        else if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("candidates", out var cProp) && cProp.ValueKind == JsonValueKind.Array) arr = cProp;
        else throw new ArgumentException("Batch input JSON must be an array or an object with a 'candidates' array.");

        var list = new List<CandidateSpec>(arr.GetArrayLength());
        int idx = 0;
        foreach (var el in arr.EnumerateArray()) {
            string id = el.TryGetProperty("id", out var idP) && idP.ValueKind == JsonValueKind.String
                ? (idP.GetString() ?? $"cand_{idx}")
                : $"cand_{idx}";
            ClothQaRunner.ClothOverrides ov = null;
            if (el.TryGetProperty("overrides", out var ovP) && ovP.ValueKind == JsonValueKind.Object) {
                ov = ParseOverridesElement(ovP);
            }
            string expDir = el.TryGetProperty("export_dir", out var edP) && edP.ValueKind == JsonValueKind.String
                ? (edP.GetString() ?? "")
                : "";
            list.Add(new CandidateSpec { Id = id, Overrides = ov, ExportDir = expDir });
            idx++;
        }
        return list;
    }

    static ClothQaRunner.ClothOverrides ParseOverridesElement(JsonElement obj) {
        var ov = new ClothQaRunner.ClothOverrides();
        foreach (var prop in obj.EnumerateObject()) {
            if (prop.Value.ValueKind == JsonValueKind.Null) continue;
            string k = prop.Name.Replace("_", "").ToLowerInvariant();
            switch (k) {
                case "tmenable": ov.TmEnable = GetBoolFlex(prop.Value); break;
                case "tmblend": ov.TmBlend = prop.Value.GetSingle(); break;
                case "tmminspeed": ov.TmMinSpeed = prop.Value.GetSingle(); break;
                case "tmmaxspeed": ov.TmMaxSpeed = prop.Value.GetSingle(); break;
                case "tmminblend": ov.TmMinBlend = prop.Value.GetSingle(); break;
                case "tmmaxblend": ov.TmMaxBlend = prop.Value.GetSingle(); break;
                case "tmrotenable": ov.TmRotEnable = GetBoolFlex(prop.Value); break;
                case "tmrotminspeed": ov.TmRotMinSpeed = prop.Value.GetSingle(); break;
                case "tmrotmaxspeed": ov.TmRotMaxSpeed = prop.Value.GetSingle(); break;
                case "tmrotminblend": ov.TmRotMinBlend = prop.Value.GetSingle(); break;
                case "tmrotmaxblend": ov.TmRotMaxBlend = prop.Value.GetSingle(); break;
                case "gravityscale": ov.GravityScale = prop.Value.GetSingle(); break;
                case "airdrag": ov.AirDrag = prop.Value.GetSingle(); break;
                case "damping": ov.Damping = prop.Value.GetSingle(); break;
                case "collidersenable": ov.CollidersEnable = GetBoolFlex(prop.Value); break;
                case "localrangeenable":
                case "lrenable": ov.LocalRangeEnable = GetBoolFlex(prop.Value); break;
                case "substeps": ov.SubSteps = prop.Value.GetInt32(); break;
                case "stretchscale": ov.StretchScale = prop.Value.GetSingle(); break;
                case "bendscale": ov.BendScale = prop.Value.GetSingle(); break;
                case "localrangescale":
                case "lrscale": ov.LocalRangeScale = prop.Value.GetSingle(); break;
                case "colliderpatches": ov.ColliderPatches = ClothQaRunner.ParseColliderPatchesJson(prop.Value); break;
            }
        }
        return ov.HasAny() ? ov : null;
    }

    static bool GetBoolFlex(JsonElement el) {
        if (el.ValueKind == JsonValueKind.True) return true;
        if (el.ValueKind == JsonValueKind.False) return false;
        if (el.ValueKind == JsonValueKind.Number) return el.GetInt32() != 0;
        if (el.ValueKind == JsonValueKind.String) {
            string s = (el.GetString() ?? "").Trim().ToLowerInvariant();
            return s is "1" or "true" or "on" or "yes";
        }
        return false;
    }

    internal static object[] EvaluateBatchParallel(BatchSession sess, List<CandidateSpec> cands) {
        var results = new object[cands.Count];
        if (cands.Count == 0) return results;
        if (cands.Count == 1 || sess.MaxThreads <= 1) {
            var sc = new EvalScratch(sess);
            for (int i = 0; i < cands.Count; i++) results[i] = EvaluateCandidate(sess, cands[i], sc);
            return results;
        }
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = sess.MaxThreads };
        Parallel.For(
            0, cands.Count, pOpts,
            () => new EvalScratch(sess),
            (idx, state, sc) => {
                results[idx] = EvaluateCandidate(sess, cands[idx], sc);
                return sc;
            },
            _ => { }
        );
        return results;
    }

    public static int Run(BatchEvalOptions opt) {
        var swTotal = Stopwatch.StartNew();
        bool serverMode = opt.BatchInputPath == "-";

        TextWriter origOut = Console.Out;
        if (serverMode) Console.SetOut(Console.Error);

        var sess = CreateSession(opt);
        var jsonOptsCompact = new JsonSerializerOptions { WriteIndented = false };
        var jsonOptsPretty = new JsonSerializerOptions { WriteIndented = true };

        if (serverMode) {
            var readyPayload = new {
                status = "READY",
                schema_version = 1,
                cloth = sess.TargetClothName,
                bg_cloths = sess.BgClothNames,
                total_frames = sess.TotalFrames,
                radar_stride = sess.RadarStride,
                clips = sess.Clips.Select(c => new { name = c.Name, frames = c.NumFrames, is_idle = c.IsIdle, is_turn = c.IsTurnOrSpin }).ToList(),
                threads = sess.MaxThreads,
                init_ms = sess.InitMs,
                authored = sess.TargetAuthoredMeta,
            };
            origOut.WriteLine(JsonSerializer.Serialize(readyPayload, jsonOptsCompact));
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
                    var cands = ParseCandidatesJson(line);
                    var swBatch = Stopwatch.StartNew();
                    var res = EvaluateBatchParallel(sess, cands);
                    swBatch.Stop();
                    var resp = new {
                        status = "OK",
                        count = res.Length,
                        batch_ms = swBatch.ElapsedMilliseconds,
                        results = res,
                    };
                    origOut.WriteLine(JsonSerializer.Serialize(resp, jsonOptsCompact));
                    origOut.Flush();
                } catch (Exception ex) {
                    var err = new { status = "ERROR", error = ex.Message };
                    origOut.WriteLine(JsonSerializer.Serialize(err, jsonOptsCompact));
                    origOut.Flush();
                }
            }
            return 0;
        }

        if (!File.Exists(opt.BatchInputPath))
            throw new FileNotFoundException($"Batch candidates JSON not found: {opt.BatchInputPath}");
        var candidates = ParseCandidatesJson(File.ReadAllText(opt.BatchInputPath));
        var swEval = Stopwatch.StartNew();
        var results = EvaluateBatchParallel(sess, candidates);
        swEval.Stop();
        swTotal.Stop();

        var report = new {
            schema_version = 1,
            parts = sess.PartsBndPath,
            cloth = sess.TargetClothName,
            bg_cloths = sess.BgClothNames,
            clips_spec = opt.ClipsSpec,
            total_frames = sess.TotalFrames,
            radar_stride = sess.RadarStride,
            threads = sess.MaxThreads,
            init_ms = sess.InitMs,
            eval_ms = swEval.ElapsedMilliseconds,
            total_ms = swTotal.ElapsedMilliseconds,
            candidate_count = results.Length,
            authored = sess.TargetAuthoredMeta,
            clips = sess.Clips.Select(c => new { name = c.Name, frames = c.NumFrames, is_idle = c.IsIdle, is_turn = c.IsTurnOrSpin }).ToList(),
            results = results,
        };

        string outText = JsonSerializer.Serialize(report, jsonOptsPretty);
        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(opt.OutJsonPath, outText);
            Console.WriteLine($"BATCH_EVAL_DONE: cloth={sess.TargetClothName} candidates={results.Length} totalFrames={sess.TotalFrames} stride={sess.RadarStride} threads={sess.MaxThreads} initMs={sess.InitMs} evalMs={swEval.ElapsedMilliseconds} totalMs={swTotal.ElapsedMilliseconds} -> {opt.OutJsonPath}");
        } else {
            Console.WriteLine(outText);
        }
        return 0;
    }
}
// [Gemini-Web]
// [Antigravity]
