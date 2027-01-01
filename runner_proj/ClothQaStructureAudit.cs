using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// <1s Static & Dynamic Pre-Flight Structure Audit & Shared v3.6/v3.7 Geometry Topology Extractors.
// Detects:
//   1. Erroneous OP[5] rigid pins below/outside fixed sim seam (e.g., accidental back pins causing 178 deg tears)
//   2. Sparse sim-mesh edges (>60mm warn, >85mm critical) causing chord-cutting arm/leg clipping
//   3. Oversized render-mesh edges (>80mm warn, >110mm critical)
//   4. Bind-pose OP[3] display-to-sim fit offset & cloth vertical span (for length-adaptive hem_lift)
//   5. ColliderJointGaps & ColliderRadiusCliffs: surface gap (>25mm WARN, >45mm CRITICAL) & adjacent radius cliff (>18mm WARN, >30mm CRITICAL)
//   6. HemCoverageBudget: closed-loop hem circumference vs exam max foot stride (L_req ≈ 2.55 * S_max)
//   7. LoTextureSuffixAudit (v3.8.1): sibling *_l.partsbnd.dcx TPF _l suffix & FLVER consistency audit (anti multiplayer black-chrome bug)
// Also provides shared vertical-edge, spatial-zone, and dihedral-edge extractors for CPU & GPU engines. [Antigravity]
public static class ClothQaStructureAudit {

    [StructLayout(LayoutKind.Sequential)]
    public struct VertEdge {
        public int Lower;
        public int Upper;
        public float RestDy;
        public float Pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct SimDihedralEdge {
        public int A;
        public int B;
        public int C;
        public int D;
        public float RestAngleDeg;
        public float FlipSign; // +1 or -1 so dot(n1, n2) * FlipSign aligns with bind pose flat = +1
        public float Pad0;
        public float Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct SimZoneTri {
        public int A;
        public int B;
        public int C;
        public int Zone; // 0..3
    }

    public struct DispEdge {
        public int A;
        public int B;
        public float InvRestLen;
    }

    public sealed class ZoneTopology {
        public SimZoneTri[] Tris = Array.Empty<SimZoneTri>();
        public float[] ZoneRestArea = new float[4]; // 0 if inactive / <10% total area
        public int ActiveZoneCount;
        public string Mode = "none";
    }

    public sealed class DomainAuditResult {
        public string ClothName { get; set; } = "";
        public int FlverMeshIndex { get; set; }
        public string Status { get; set; } = "PASS"; // PASS | WARN | CRITICAL
        public double ClothHeightSpanMm { get; set; }
        public int NumParticles { get; set; }
        public int NumFixedParticles { get; set; }
        public int NumDispVerts { get; set; }
        public int TotalOp5Verts { get; set; }
        public double Op5Ratio { get; set; }

        // 1. Suspect OP[5] pins
        public int SuspectPinCount { get; set; }
        public double SuspectPinMaxDistMm { get; set; }
        public int[] SuspectPinVertIndices { get; set; } = Array.Empty<int>();

        // 2. Sparse sim-mesh edges
        public double SimMaxEdgeMm { get; set; }
        public double SimP95EdgeMm { get; set; }
        public int SimWarnEdgesGt60Count { get; set; }
        public int SimRedEdgesGt85Count { get; set; }
        public int[] SimWarnEdgePairs { get; set; } = Array.Empty<int>(); // flat [a0,b0,...] sim indices

        // 3. Oversized render-mesh edges (excluding all-OP[5] rigid faces)
        public double DispMaxEdgeMm { get; set; }
        public double DispP95EdgeMm { get; set; }
        public int DispWarnEdgesGt80Count { get; set; }
        public int DispRedEdgesGt110Count { get; set; }
        public int[] DispWarnEdgePairs { get; set; } = Array.Empty<int>(); // flat [v0,v1,...] disp indices

        // 4. Bind-pose OP[3] display-to-sim fit offset
        public double FitMeanMm { get; set; }
        public double FitP95Mm { get; set; }
        public double FitMaxMm { get; set; }

        // 5. ColliderJointGaps (v3.7.0): surface gap between adjacent joint-chain colliders
        public double MaxColliderGapMm { get; set; }
        public int ColliderGapWarnCount { get; set; }
        public int ColliderGapCritCount { get; set; }
        public List<ColliderJointGapItem> ColliderJointGaps { get; set; } = new();

        // 5b. ColliderRadiusCliffs (v3.8.1): adjacent limb-chain collider radius jump (>18mm WARN, >30mm CRITICAL) [Antigravity]
        public double MaxColliderRadiusCliffMm { get; set; }
        public int ColliderCliffWarnCount { get; set; }
        public int ColliderCliffCritCount { get; set; }
        public List<ColliderRadiusCliffItem> ColliderRadiusCliffs { get; set; } = new();

        // 6. HemCoverageBudget (v3.7.0): closed-loop hem perimeter vs exam max foot stride
        public HemCoverageBudgetInfo HemCoverageBudget { get; set; } = new();

        // 7. LegFiniteMaxN (v3.8.2): leg-covering skirt tight finite maxN redline guard (anti leg-capsule deadlock) [Gemini-Web]
        public bool HasLegColliders { get; set; }
        public int LegTightMaxNCount { get; set; }
        public double LegTightMaxNRatio { get; set; }
        public double LegMinFiniteMaxNMm { get; set; } = -1.0; // -1 means no finite maxN
        public string LegMaxNSeverity { get; set; } = "PASS"; // PASS | WARN | CRITICAL
        public int SecondaryDisplayMeshCount { get; set; }

        public List<string> IssuesCn { get; set; } = new();
        public string SummaryCn { get; set; } = "";
    }

    public sealed class ColliderJointGapItem {
        public int ParentColIndex { get; set; }
        public int ChildColIndex { get; set; }
        public string ParentBone { get; set; } = "";
        public string ChildBone { get; set; } = "";
        public string ParentColName { get; set; } = "";
        public string ChildColName { get; set; } = "";
        public string ParentEnd { get; set; } = "dist"; // "prox" | "dist" (v3.8 targeted len_prox/len_dist) [Antigravity]
        public string ChildEnd { get; set; } = "prox";  // "prox" | "dist" [Antigravity]
        public double BindSurfaceGapMm { get; set; }
        public double MaxSurfaceGapMm { get; set; }
        public double BindEndSepMm { get; set; }
        public double MaxEndSepMm { get; set; }
        public double MaxGapMm { get; set; }
        public string GapKind { get; set; } = "surface"; // "surface" | "joint_seam"
        public string WorstClip { get; set; } = "";
        public int WorstFrame { get; set; } = -1;
        public int WorstClipFrame { get; set; } = -1;
        public string Severity { get; set; } = "PASS"; // PASS | WARN | CRITICAL
    }

    public sealed class ColliderRadiusCliffItem {
        public int ParentColIndex { get; set; }
        public int ChildColIndex { get; set; }
        public string ParentBone { get; set; } = "";
        public string ChildBone { get; set; } = "";
        public string ParentColName { get; set; } = "";
        public string ChildColName { get; set; } = "";
        public string ParentEnd { get; set; } = "dist";
        public string ChildEnd { get; set; } = "prox";
        public double ParentEndRadMm { get; set; }
        public double ChildEndRadMm { get; set; }
        public double RadiusDeltaMm { get; set; }
        public string Severity { get; set; } = "PASS"; // PASS | WARN | CRITICAL
    }

    public sealed class LoTextureAuditResult {
        public string Status { get; set; } = "PASS"; // PASS | WARN | CRITICAL | MISSING_LO
        public bool Checked { get; set; }
        public string HiPartsPath { get; set; } = "";
        public string LoPartsPath { get; set; } = "";
        public int HiTpfTextureCount { get; set; }
        public int LoTpfTextureCount { get; set; }
        public int LoTpfWithLSuffixCount { get; set; }
        public List<string> MissingLSuffixTextures { get; set; } = new();
        public List<string> FlverUnexpectedLSuffix { get; set; } = new();
        public List<string> UnmatchedFlverTextures { get; set; } = new();
        public List<string> MissingFromLoVsHi { get; set; } = new();
        public List<string> IssuesCn { get; set; } = new();
        public string SummaryCn { get; set; } = "";
    }

    public sealed class FlverBoundingBoxAuditResult {
        public string Status { get; set; } = "PASS"; // PASS | WARN | CRITICAL
        public int CheckedMeshCount { get; set; }
        public int SpillMeshCount { get; set; }
        public double MaxMeshSpillMm { get; set; }
        public double HeaderSpillMm { get; set; }
        public List<string> SpillMeshDetails { get; set; } = new();
        public List<string> IssuesCn { get; set; } = new();
        public string SummaryCn { get; set; } = "";
    }

    public sealed class HemCoverageBudgetInfo {
        public bool IsClosedHem { get; set; }
        public double AzimuthCoverage { get; set; }
        public double HemCircumferenceCm { get; set; }
        public bool HasMotionExam { get; set; }
        public string StrideRefBonePair { get; set; } = "";
        public double ExamMaxStrideCm { get; set; }
        public string WorstStrideClip { get; set; } = "";
        public int WorstStrideFrame { get; set; } = -1;
        public double RecommendedMinHemCm { get; set; }
        public double CoverageRatio { get; set; }
        public string Severity { get; set; } = "PASS"; // PASS | WARN | CRITICAL
    }

    static double Quantile(List<float> vals, double q) {
        if (vals == null || vals.Count == 0) return 0.0;
        vals.Sort();
        double idx = Math.Clamp(q, 0.0, 1.0) * (vals.Count - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(vals.Count - 1, lo + 1);
        double t = idx - lo;
        return vals[lo] * (1.0 - t) + vals[hi] * t;
    }

    static float PointToTriangleDist(Vector3 p, Vector3 a, Vector3 b, Vector3 c) {
        Vector3 ab = b - a, ac = c - a, ap = p - a;
        float d1 = Vector3.Dot(ab, ap), d2 = Vector3.Dot(ac, ap);
        if (d1 <= 0f && d2 <= 0f) return Vector3.Distance(p, a);
        Vector3 bp = p - b;
        float d3 = Vector3.Dot(ab, bp), d4 = Vector3.Dot(ac, bp);
        if (d3 >= 0f && d4 <= d3) return Vector3.Distance(p, b);
        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0f && d1 >= 0f && d3 <= 0f) {
            float v = d1 / (d1 - d3);
            return Vector3.Distance(p, a + v * ab);
        }
        Vector3 cp = p - c;
        float d5 = Vector3.Dot(ab, cp), d6 = Vector3.Dot(ac, cp);
        if (d6 >= 0f && d5 <= d6) return Vector3.Distance(p, c);
        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0f && d2 >= 0f && d6 <= 0f) {
            float w = d2 / (d2 - d6);
            return Vector3.Distance(p, a + w * ac);
        }
        float va = d3 * d6 - d5 * d4;
        if (va <= 0f && (d4 - d3) >= 0f && (d5 - d6) >= 0f) {
            float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return Vector3.Distance(p, b + w * (c - b));
        }
        float denom = 1f / MathF.Max(1e-12f, va + vb + vc);
        float vv = vb * denom, ww = vc * denom;
        return Vector3.Distance(p, a + ab * vv + ac * ww);
    }

    public static float ComputeClothHeightSpanMm(ClothQaRunner.ClothSimRuntime rt, Matrix4x4[] refSkelW) {
        rt.EvalOp0Public(refSkelW);
        float maxY = float.NegativeInfinity, minDynY = float.PositiveInfinity, minAllY = float.PositiveInfinity;
        for (int i = 0; i < rt.NumP; i++) {
            float y = rt.RefP[i].Y;
            if (y > maxY) maxY = y;
            if (y < minAllY) minAllY = y;
            if (rt.Sim.m_particleDatas[i].m_invMass > 0f && y < minDynY) minDynY = y;
        }
        if (!float.IsFinite(maxY)) return 300f;
        float loY = float.IsFinite(minDynY) ? minDynY : minAllY;
        return MathF.Max(50f, (maxY - loY) * 1000f);
    }

    // Extract lower-half vertical edges for hem inversion detection (lower particle rising above upper particle)
    public static VertEdge[] BuildVerticalEdges(ClothQaRunner.ClothSimRuntime rt, Matrix4x4[] refSkelW) {
        rt.EvalOp0Public(refSkelW);
        int numP = rt.NumP;
        float maxY = float.NegativeInfinity, minDynY = float.PositiveInfinity;
        for (int i = 0; i < numP; i++) {
            float y = rt.RefP[i].Y;
            if (y > maxY) maxY = y;
            if (rt.Sim.m_particleDatas[i].m_invMass > 0f && y < minDynY) minDynY = y;
        }
        float spanY = MathF.Max(0.05f, maxY - (float.IsFinite(minDynY) ? minDynY : 0f));
        float lowerCutY = (float.IsFinite(minDynY) ? minDynY : 0f) + 0.65f * spanY;

        var simT = rt.Sim.m_triangleIndices;
        var seen = new HashSet<long>();
        var list = new List<VertEdge>(simT.Count / 2);

        void Consider(int a, int b) {
            if (a == b || a < 0 || b < 0 || a >= numP || b >= numP) return;
            if (rt.Sim.m_particleDatas[a].m_invMass == 0f && rt.Sim.m_particleDatas[b].m_invMass == 0f) return;
            int lo = a < b ? a : b, hi = a < b ? b : a;
            long key = ((long)lo << 32) | (uint)hi;
            if (!seen.Add(key)) return;
            var pa = rt.RefP[a];
            var pb = rt.RefP[b];
            int lower = pa.Y <= pb.Y ? a : b;
            int upper = pa.Y <= pb.Y ? b : a;
            float dy = rt.RefP[upper].Y - rt.RefP[lower].Y;
            float dist = Vector3.Distance(pa, pb);
            if (dy >= 0.015f && dist > 1e-4f && dy >= 0.48f * dist && rt.RefP[lower].Y <= lowerCutY) {
                list.Add(new VertEdge { Lower = lower, Upper = upper, RestDy = dy, Pad = 0f });
            }
        }
        for (int t = 0; t + 2 < simT.Count; t += 3) {
            Consider(simT[t], simT[t + 1]);
            Consider(simT[t + 1], simT[t + 2]);
            Consider(simT[t + 2], simT[t]);
        }
        return list.ToArray();
    }

    // Build manifold internal shared dihedral edges from any triangle list (sim or render mesh)
    public static SimDihedralEdge[] BuildDihedralEdgesFromMesh(
        Vector3[] restPos, int[] tris, Func<int, bool> isDynamicVert)
    {
        int nTris = tris.Length / 3;
        var edgeMap = new Dictionary<long, (int a, int b, int c, int triIdx)>(nTris * 2);
        var list = new List<SimDihedralEdge>(nTris);

        void ProcessEdge(int a, int b, int opp, int triIdx) {
            int lo = a < b ? a : b, hi = a < b ? b : a;
            long key = ((long)lo << 32) | (uint)hi;
            if (!edgeMap.TryGetValue(key, out var first)) {
                edgeMap[key] = (a, b, opp, triIdx);
                return;
            }
            // Only keep edges involving at least one dynamic vertex
            if (!isDynamicVert(first.a) && !isDynamicVert(first.b) && !isDynamicVert(first.c) && !isDynamicVert(opp))
                return;
            if (first.c == opp) return;
            // Use canonical directed shared edge (first.a -> first.b) for tri1=(first.a, first.b, first.c)
            // and reversed (first.b -> first.a) for tri2=(first.b, first.a, opp) so consistent manifold faces yield dot=+1
            Vector3 pA = restPos[first.a], pB = restPos[first.b], pC = restPos[first.c], pD = restPos[opp];
            Vector3 n1 = Vector3.Cross(pB - pA, pC - pA);
            Vector3 n2 = Vector3.Cross(pA - pB, pD - pB);
            float l1 = n1.Length(), l2 = n2.Length();
            if (l1 < 1e-7f || l2 < 1e-7f) return;
            n1 /= l1; n2 /= l2;
            float dot = Math.Clamp(Vector3.Dot(n1, n2), -1f, 1f);
            float flip = dot < 0f ? -1f : 1f;
            float alignedDot = Math.Clamp(dot * flip, -1f, 1f);
            float restDeg = MathF.Acos(alignedDot) * (180f / MathF.PI);
            // Skip already-folded double-sided seams at rest (> 120 deg)
            if (restDeg > 120f) return;
            list.Add(new SimDihedralEdge {
                A = first.a, B = first.b, C = first.c, D = opp,
                RestAngleDeg = restDeg, FlipSign = flip, Pad0 = 0f, Pad1 = 0f,
            });
        }

        for (int t = 0; t < nTris; t++) {
            int i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
            if (i0 == i1 || i1 == i2 || i2 == i0) continue;
            ProcessEdge(i0, i1, i2, t);
            ProcessEdge(i1, i2, i0, t);
            ProcessEdge(i2, i0, i1, t);
        }
        return list.ToArray();
    }

    public static SimDihedralEdge[] BuildSimDihedralEdges(ClothQaRunner.ClothSimRuntime rt) {
        var rp = rt.Sim.m_simClothPoses[0].m_positions;
        var pos = new Vector3[rt.NumP];
        for (int i = 0; i < rt.NumP; i++) pos[i] = new Vector3(rp[i].X, rp[i].Y, rp[i].Z);
        var simT = rt.Sim.m_triangleIndices;
        var tris = new int[simT.Count];
        for (int i = 0; i < simT.Count; i++) tris[i] = simT[i];
        return BuildDihedralEdgesFromMesh(pos, tris, v => v >= 0 && v < rt.NumP && rt.Sim.m_particleDatas[v].m_invMass > 0f);
    }

    // Divide dynamic triangles into up to 4 balanced spatial zones around the cloth's own centroid (detects one-sided bunching like #3)
    public static ZoneTopology BuildZoneTopology(Vector3[] restPos, int[] tris, Func<int, bool> isDynamicVert) {
        int nTris = tris.Length / 3;
        var dynTris = new List<(int a, int b, int c, Vector3 cen, float area)>(nTris);
        float minX = float.PositiveInfinity, maxX = float.NegativeInfinity;
        float minY = float.PositiveInfinity, maxY = float.NegativeInfinity;
        float minZ = float.PositiveInfinity, maxZ = float.NegativeInfinity;
        double sumArea = 0.0;
        Vector3 wCen = Vector3.Zero;

        for (int t = 0; t < nTris; t++) {
            int a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
            if (!isDynamicVert(a) && !isDynamicVert(b) && !isDynamicVert(c)) continue;
            Vector3 pa = restPos[a], pb = restPos[b], pc = restPos[c];
            float area = 0.5f * Vector3.Cross(pb - pa, pc - pa).Length();
            if (area < 1e-8f) continue;
            Vector3 cen = (pa + pb + pc) * (1f / 3f);
            dynTris.Add((a, b, c, cen, area));
            sumArea += area;
            wCen += cen * area;
            if (cen.X < minX) minX = cen.X; if (cen.X > maxX) maxX = cen.X;
            if (cen.Y < minY) minY = cen.Y; if (cen.Y > maxY) maxY = cen.Y;
            if (cen.Z < minZ) minZ = cen.Z; if (cen.Z > maxZ) maxZ = cen.Z;
        }
        var zt = new ZoneTopology();
        if (dynTris.Count < 4 || sumArea < 1e-6) return zt;
        wCen /= (float)sumArea;
        float spanX = maxX - minX, spanY = maxY - minY, spanZ = maxZ - minZ;

        // Pick natural spatial partitioning:
        //  - Wide & deep (e.g. 360 skirt, shawl): 4 quadrants around (wCen.X, wCen.Z) OR 3 X-bands if Z-shallow
        //  - Narrow vertical strip (sleeve, belt, ponytail): 2 Y-halves (upper/lower)
        string mode;
        Func<Vector3, int> assignZone;
        if (spanX >= 0.18f && spanZ >= 0.18f) {
            mode = "xz_4quad";
            assignZone = p => (p.X >= wCen.X ? 1 : 0) + (p.Z >= wCen.Z ? 2 : 0);
        } else if (spanX >= 0.18f) {
            mode = "x_3band";
            float cutLo = wCen.X - 0.16f * spanX;
            float cutHi = wCen.X + 0.16f * spanX;
            assignZone = p => p.X < cutLo ? 0 : (p.X > cutHi ? 2 : 1);
        } else if (spanY >= 0.12f) {
            mode = "y_2half";
            assignZone = p => p.Y >= wCen.Y ? 0 : 1;
        } else {
            mode = "single";
            assignZone = _ => 0;
        }

        var rawAreas = new float[4];
        var outTris = new SimZoneTri[dynTris.Count];
        for (int i = 0; i < dynTris.Count; i++) {
            var dt = dynTris[i];
            int z = assignZone(dt.cen);
            outTris[i] = new SimZoneTri { A = dt.a, B = dt.b, C = dt.c, Zone = z };
            rawAreas[z] += dt.area;
        }

        // Disable tiny sliver zones (<10% of total area) so they never produce noisy false alarms
        float minActiveArea = (float)(sumArea * 0.10);
        int activeCnt = 0;
        for (int z = 0; z < 4; z++) {
            if (rawAreas[z] >= minActiveArea) {
                zt.ZoneRestArea[z] = rawAreas[z];
                activeCnt++;
            } else {
                zt.ZoneRestArea[z] = 0f;
            }
        }
        zt.Tris = outTris;
        zt.ActiveZoneCount = activeCnt;
        zt.Mode = mode;
        return zt;
    }

    public static ZoneTopology BuildSimZoneTopology(ClothQaRunner.ClothSimRuntime rt) {
        var rp = rt.Sim.m_simClothPoses[0].m_positions;
        var pos = new Vector3[rt.NumP];
        for (int i = 0; i < rt.NumP; i++) pos[i] = new Vector3(rp[i].X, rp[i].Y, rp[i].Z);
        var simT = rt.Sim.m_triangleIndices;
        var tris = new int[simT.Count];
        for (int i = 0; i < simT.Count; i++) tris[i] = simT[i];
        return BuildZoneTopology(pos, tris, v => v >= 0 && v < rt.NumP && rt.Sim.m_particleDatas[v].m_invMass > 0f);
    }

    public static DispEdge[] BuildDispVisualEdges(FLVER2.Mesh dispMesh, int[] dispTris, bool[] isOp5) {
        int nv = dispMesh.Vertices.Count;
        var seen = new HashSet<long>();
        var list = new List<DispEdge>(dispTris.Length);
        void Add(int a, int b) {
            if (a == b || a < 0 || b < 0 || a >= nv || b >= nv) return;
            if (isOp5 != null && isOp5[a] && isOp5[b]) return;
            int lo = a < b ? a : b, hi = a < b ? b : a;
            long key = ((long)lo << 32) | (uint)hi;
            if (!seen.Add(key)) return;
            float len = Vector3.Distance(dispMesh.Vertices[lo].Position, dispMesh.Vertices[hi].Position);
            if (len > 1e-4f) list.Add(new DispEdge { A = lo, B = hi, InvRestLen = 1f / len });
        }
        for (int t = 0; t + 2 < dispTris.Length; t += 3) {
            Add(dispTris[t], dispTris[t + 1]);
            Add(dispTris[t + 1], dispTris[t + 2]);
            Add(dispTris[t + 2], dispTris[t]);
        }
        return list.ToArray();
    }

    // --- v3.7.0 Check 5 & Check 6 Geometry Helpers [Antigravity] ---
    static void ClosestSegmentPoints(Vector3 p1, Vector3 q1, Vector3 p2, Vector3 q2, out float s, out float t) {
        Vector3 d1 = q1 - p1;
        Vector3 d2 = q2 - p2;
        Vector3 r = p1 - p2;
        float a = Vector3.Dot(d1, d1);
        float e = Vector3.Dot(d2, d2);
        float f = Vector3.Dot(d2, r);
        const float eps = 1e-8f;
        if (a <= eps && e <= eps) { s = 0f; t = 0f; return; }
        if (a <= eps) {
            s = 0f;
            t = Math.Clamp(f / e, 0f, 1f);
            return;
        }
        float c = Vector3.Dot(d1, r);
        if (e <= eps) {
            t = 0f;
            s = Math.Clamp(-c / a, 0f, 1f);
            return;
        }
        float b = Vector3.Dot(d1, d2);
        float denom = a * e - b * b;
        s = denom != 0f ? Math.Clamp((b * f - c * e) / denom, 0f, 1f) : 0f;
        t = (b * s + f) / e;
        if (t < 0f) {
            t = 0f;
            s = Math.Clamp(-c / a, 0f, 1f);
        } else if (t > 1f) {
            t = 1f;
            s = Math.Clamp((b - c) / a, 0f, 1f);
        }
    }

    static float PointToSegmentParam(Vector3 p, Vector3 a, Vector3 b) {
        Vector3 ab = b - a;
        float l2 = ab.LengthSquared();
        return l2 > 1e-8f ? Math.Clamp(Vector3.Dot(p - a, ab) / l2, 0f, 1f) : 0f;
    }

    // Tight surface gap lower bound between two tapered capsules / capsules / spheres (>= 0)
    static float ComputeCapsuleSurfaceGapM(
        Vector3 a1, Vector3 b1, float rA1, float rB1,
        Vector3 a2, Vector3 b2, float rA2, float rB2)
    {
        float Eval(float s, float t) {
            Vector3 p1 = Vector3.Lerp(a1, b1, s);
            Vector3 p2 = Vector3.Lerp(a2, b2, t);
            float r1 = rA1 + (rB1 - rA1) * s;
            float r2 = rA2 + (rB2 - rA2) * t;
            return Vector3.Distance(p1, p2) - (r1 + r2);
        }
        ClosestSegmentPoints(a1, b1, a2, b2, out float s0, out float t0);
        float best = Eval(s0, t0);
        if (best <= 0f) return 0f;
        // Also sample endpoints & endpoint projections to handle tapered radius bias cleanly
        float g;
        g = Eval(0f, 0f); if (g < best) best = g;
        g = Eval(0f, 1f); if (g < best) best = g;
        g = Eval(1f, 0f); if (g < best) best = g;
        g = Eval(1f, 1f); if (g < best) best = g;
        g = Eval(0f, PointToSegmentParam(a1, a2, b2)); if (g < best) best = g;
        g = Eval(1f, PointToSegmentParam(b1, a2, b2)); if (g < best) best = g;
        g = Eval(PointToSegmentParam(a2, a1, b1), 0f); if (g < best) best = g;
        g = Eval(PointToSegmentParam(b2, a1, b1), 1f); if (g < best) best = g;
        return best > 0f ? best : 0f;
    }

    static int InferBoneSide(string boneName) {
        if (string.IsNullOrEmpty(boneName)) return 0;
        if (boneName.StartsWith("L_", StringComparison.OrdinalIgnoreCase) ||
            boneName.Contains("_L_", StringComparison.OrdinalIgnoreCase) ||
            boneName.EndsWith("_L", StringComparison.OrdinalIgnoreCase) ||
            boneName.Contains("Left", StringComparison.OrdinalIgnoreCase))
            return -1;
        if (boneName.StartsWith("R_", StringComparison.OrdinalIgnoreCase) ||
            boneName.Contains("_R_", StringComparison.OrdinalIgnoreCase) ||
            boneName.EndsWith("_R", StringComparison.OrdinalIgnoreCase) ||
            boneName.Contains("Right", StringComparison.OrdinalIgnoreCase))
            return 1;
        return 0;
    }

    static void AuditColliderJointGaps(
        ClothQaRunner.ClothSimRuntime rt,
        hkaSkeleton dstSkel,
        Matrix4x4[] dstRefW,
        IReadOnlyList<ClothQaRunner.DecodedClip> decodedClips,
        DomainAuditResult res)
    {
        if (dstSkel == null || rt.Sim.m_perInstanceCollidables == null || rt.Sim.m_collidableTransformMap == null)
            return;
        int nCol = rt.Sim.m_perInstanceCollidables.Count;
        if (nCol < 2) return;

        int nBones = dstSkel.m_bones.Count;
        var colBone = new int[nCol];
        var colBoneName = new string[nCol];
        var colBoneSide = new int[nCol];
        var boneToCols = new Dictionary<int, List<int>>();
        var refA = new Vector3[nCol];
        var refB = new Vector3[nCol];
        var colOff = rt.Sim.m_collidableTransformMap.m_offsets;

        for (int ci = 0; ci < nCol; ci++) {
            colBone[ci] = -1;
            if (!rt.CollidableEnabled[ci]) continue;
            if (MathF.Max(rt.ColRadA[ci], rt.ColRadB[ci]) <= 0.001f) continue;
            int bi = (int)rt.Sim.m_collidableTransformMap.m_transformIndices[ci];
            if (bi < 0 || bi >= nBones) continue;
            colBone[ci] = bi;
            colBoneName[ci] = dstSkel.m_bones[bi].m_name ?? $"Bone_{bi}";
            colBoneSide[ci] = InferBoneSide(colBoneName[ci]);
            if (!boneToCols.TryGetValue(bi, out var list)) {
                list = new List<int>(2);
                boneToCols[bi] = list;
            }
            list.Add(ci);
            var wm = colOff[ci] * dstRefW[bi];
            refA[ci] = Vector3.Transform(rt.ColEffLocalA[ci], wm);
            refB[ci] = Vector3.Transform(rt.ColEffLocalB[ci], wm);
        }

        // Pair each enabled collider with its closest enabled collider on the nearest ancestor bone:
        // - Same-side limb chains (L_*/R_*, e.g. Thigh->Knee->Calf->Foot->Toe, UpperArm->Forearm): allow depth 1..2
        // - Torso-to-limb or torso-to-torso (side==0): strict direct parent (depth==1) to avoid false Spine2<->UpperArm cross-clavicle gaps
        var pairs = new List<(int pCol, int cCol, bool sameLimb, int pEndIdx, int cEndIdx, double bindSurfMm, double bindEndMm)>();
        var seenPairs = new HashSet<long>();
        for (int ci = 0; ci < nCol; ci++) {
            int bi = colBone[ci];
            if (bi < 0) continue;
            int cur = bi;
            List<int> ancCols = null;
            int foundDepth = 0;
            for (int depth = 1; depth <= 2; depth++) {
                int p = (cur >= 0 && cur < dstSkel.m_parentIndices.Count) ? dstSkel.m_parentIndices[cur] : -1;
                if (p < 0 || p >= nBones) break;
                if (boneToCols.TryGetValue(p, out var candCols) && candCols.Count > 0) {
                    ancCols = candCols;
                    foundDepth = depth;
                    break;
                }
                cur = p;
            }
            if (ancCols == null) continue;

            int bestParent = -1;
            float bestBindEnd = float.PositiveInfinity;
            float bestBindSurf = float.PositiveInfinity;
            int bestPEnd = 1, bestCEnd = 0;
            bool bestSameLimb = false;
            foreach (int pi in ancCols) {
                if (pi == ci) continue;
                if (colBoneSide[pi] != 0 && colBoneSide[ci] != 0 && colBoneSide[pi] != colBoneSide[ci])
                    continue;
                bool sameLimb = colBoneSide[pi] != 0 && colBoneSide[pi] == colBoneSide[ci];
                // Do not bridge non-direct torso->limb (e.g. Spine2 skipping Clavicle to UpperArm)
                if (!sameLimb && foundDepth > 1) continue;

                float surfG = ComputeCapsuleSurfaceGapM(
                    refA[pi], refB[pi], rt.ColRadA[pi], rt.ColRadB[pi],
                    refA[ci], refB[ci], rt.ColRadA[ci], rt.ColRadB[ci]);
                // Find the closest endpoint pair (pEnd in {0=A,1=B}, cEnd in {0=A,1=B}) at bind pose -> the anatomical joint seam
                Vector3[] pEnds = { refA[pi], refB[pi] };
                Vector3[] cEnds = { refA[ci], refB[ci] };
                float endMin = float.PositiveInfinity;
                int peBest = 1, ceBest = 0;
                for (int pe = 0; pe < 2; pe++) {
                    for (int ce = 0; ce < 2; ce++) {
                        float d = Vector3.Distance(pEnds[pe], cEnds[ce]);
                        if (d < endMin) { endMin = d; peBest = pe; ceBest = ce; }
                    }
                }
                if (surfG < bestBindSurf - 1e-4f || (MathF.Abs(surfG - bestBindSurf) <= 1e-4f && endMin < bestBindEnd)) {
                    bestBindSurf = surfG;
                    bestBindEnd = endMin;
                    bestParent = pi;
                    bestPEnd = peBest;
                    bestCEnd = ceBest;
                    bestSameLimb = sameLimb;
                }
            }
            // Ignore intentionally non-contiguous jumps (>160mm surface gap at bind pose)
            if (bestParent >= 0 && bestBindSurf <= 0.160f) {
                long key = ((long)Math.Min(bestParent, ci) << 32) | (uint)Math.Max(bestParent, ci);
                if (seenPairs.Add(key))
                    pairs.Add((bestParent, ci, bestSameLimb, bestPEnd, bestCEnd, bestBindSurf * 1000.0, bestBindEnd * 1000.0));
            }
        }

        if (pairs.Count == 0) return;

        bool hasClips = decodedClips != null && decodedClips.Count > 0;
        static bool IsDistalTerminalBone(string boneName) {
            if (string.IsNullOrEmpty(boneName)) return false;
            return boneName.Contains("Toe", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("Finger", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("Thumb", StringComparison.OrdinalIgnoreCase)
                || boneName.Contains("Pinky", StringComparison.OrdinalIgnoreCase);
        }

        bool IsDirectParentOrChild(int b1, int b2) {
            if (b1 < 0 || b1 >= nBones || b2 < 0 || b2 >= nBones) return false;
            int p1 = (b1 < dstSkel.m_parentIndices.Count) ? dstSkel.m_parentIndices[b1] : -1;
            int p2 = (b2 < dstSkel.m_parentIndices.Count) ? dstSkel.m_parentIndices[b2] : -1;
            return p1 == b2 || p2 == b1;
        }

        var items = new List<ColliderJointGapItem>(pairs.Count);
        var cliffItems = new List<ColliderRadiusCliffItem>(pairs.Count);
        var seenCliffPairs = new HashSet<long>();
        void AddRadiusCliffPair(int col1, int col2) {
            if (col1 == col2 || col1 < 0 || col2 < 0) return;
            if (colBoneSide[col1] == 0 || colBoneSide[col1] != colBoneSide[col2]) return;
            long ck = ((long)Math.Min(col1, col2) << 32) | (uint)Math.Max(col1, col2);
            if (!seenCliffPairs.Add(ck)) return;
            Vector3[] e1 = { refA[col1], refB[col1] };
            Vector3[] e2 = { refA[col2], refB[col2] };
            float minD = float.PositiveInfinity;
            int idx1 = 1, idx2 = 0;
            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 2; b++) {
                    float d = Vector3.Distance(e1[a], e2[b]);
                    if (d < minD) { minD = d; idx1 = a; idx2 = b; }
                }
            }
            bool c1AIsProx = refA[col1].Y >= refB[col1].Y;
            bool c2AIsProx = refA[col2].Y >= refB[col2].Y;
            string end1 = ((idx1 == 0) == c1AIsProx) ? "prox" : "dist";
            string end2 = ((idx2 == 0) == c2AIsProx) ? "prox" : "dist";
            double r1Mm = (idx1 == 0 ? rt.ColRadA[col1] : rt.ColRadB[col1]) * 1000.0;
            double r2Mm = (idx2 == 0 ? rt.ColRadA[col2] : rt.ColRadB[col2]) * 1000.0;
            double deltaMm = Math.Abs(r1Mm - r2Mm);
            bool isTerminalPair = IsDistalTerminalBone(colBoneName[col1]) || IsDistalTerminalBone(colBoneName[col2]);
            string cliffSev;
            if (isTerminalPair) {
                // Terminal sphere joints (e.g. Foot <-> Toe0) use relaxed threshold and cap at WARN
                cliffSev = deltaMm > 28.0 ? "WARN" : "PASS";
            } else {
                cliffSev = deltaMm > 30.0 ? "CRITICAL" : (deltaMm > 18.0 ? "WARN" : "PASS");
            }
            cliffItems.Add(new ColliderRadiusCliffItem {
                ParentColIndex = col1,
                ChildColIndex = col2,
                ParentBone = colBoneName[col1],
                ChildBone = colBoneName[col2],
                ParentColName = rt.Sim.m_perInstanceCollidables[col1].m_name ?? "",
                ChildColName = rt.Sim.m_perInstanceCollidables[col2].m_name ?? "",
                ParentEnd = end1,
                ChildEnd = end2,
                ParentEndRadMm = Math.Round(r1Mm, 1),
                ChildEndRadMm = Math.Round(r2Mm, 1),
                RadiusDeltaMm = Math.Round(deltaMm, 1),
                Severity = cliffSev,
            });
        }
        foreach (var (pCol, cCol, sameLimb, pEndIdx, cEndIdx, bindSurfMm, bindEndMm) in pairs) {
            double maxSurfMm = bindSurfMm;
            double maxEndMm = bindEndMm;
            double maxOpenMm = 0.0;
            string worstSurfClip = "BindPose", worstEndClip = "BindPose";
            int worstSurfGFrame = -1, worstSurfCFrame = -1;
            int worstEndGFrame = -1, worstEndCFrame = -1;

            // Check if a 3rd enabled collider (e.g. a dedicated Knee/Elbow joint sphere) already bridges the bind seam midpoint
            Vector3 bindPJoint = pEndIdx == 0 ? refA[pCol] : refB[pCol];
            Vector3 bindCJoint = cEndIdx == 0 ? refA[cCol] : refB[cCol];
            Vector3 bindMid = (bindPJoint + bindCJoint) * 0.5f;
            bool hasBridgeCollider = false;
            for (int k = 0; k < nCol; k++) {
                if (k == pCol || k == cCol || colBone[k] < 0) continue;
                float dBridge = ComputeCapsuleSurfaceGapM(bindMid, bindMid, 0f, 0f, refA[k], refB[k], rt.ColRadA[k], rt.ColRadB[k]);
                if (dBridge <= 0.005f) {
                    hasBridgeCollider = true;
                    break;
                }
            }

            // Strict bridge collider selection for Check-5b radius cliff (v3.8.1 P0-3 fix) [Antigravity]:
            //  - Never insert a 3rd bridge when either endpoint collider is already a sphere
            //  - Candidate k must be a compact joint bridge (sphere / short capsule <= 80mm, shorter than main limb capsules),
            //    cannot be bp's parent or bc's direct parent/child (allowing side-branch joint spheres like L_Knee under L_Thigh)
            //  - Candidate center must sit near bindMid (and project within t in [-0.15, 1.15] when seam segment >= 20mm)
            //  - Among multiple valid candidates, pick the one whose center is closest to bindMid
            int bridgeColIdx = -1;
            float pLen = Vector3.Distance(refA[pCol], refB[pCol]);
            float cLen = Vector3.Distance(refA[cCol], refB[cCol]);
            bool pIsSphere = pLen < 1e-3f;
            bool cIsSphere = cLen < 1e-3f;
            if (sameLimb && !pIsSphere && !cIsSphere) {
                Vector3 seg = bindCJoint - bindPJoint;
                float segLenSq = seg.LengthSquared();
                float maxBridgeLen = MathF.Min(0.08f, MathF.Min(pLen, cLen) * 0.6f);
                float bestCenterDistSq = float.PositiveInfinity;
                int bp = colBone[pCol], bc = colBone[cCol];
                int bpParent = (bp >= 0 && bp < dstSkel.m_parentIndices.Count) ? dstSkel.m_parentIndices[bp] : -1;
                for (int k = 0; k < nCol; k++) {
                    int bk = colBone[k];
                    if (k == pCol || k == cCol || bk < 0) continue;
                    if (colBoneSide[k] != colBoneSide[pCol]) continue;
                    if (bk == bp || bk == bc || bk == bpParent || IsDirectParentOrChild(bk, bc)) continue;
                    float kLen = Vector3.Distance(refA[k], refB[k]);
                    if (kLen > maxBridgeLen) continue;
                    float dBridge = ComputeCapsuleSurfaceGapM(bindMid, bindMid, 0f, 0f, refA[k], refB[k], rt.ColRadA[k], rt.ColRadB[k]);
                    if (dBridge > 0.005f) continue;
                    Vector3 kMid = (refA[k] + refB[k]) * 0.5f;
                    float cDistSq = Vector3.DistanceSquared(kMid, bindMid);
                    float maxCenterDist = MathF.Max(0.06f, MathF.Max(rt.ColRadA[k], rt.ColRadB[k]) * 1.15f);
                    if (segLenSq >= 0.02f * 0.02f) {
                        float t = Vector3.Dot(kMid - bindPJoint, seg) / segLenSq;
                        if (t < -0.15f || t > 1.15f) continue;
                    } else if (cDistSq > maxCenterDist * maxCenterDist) {
                        continue;
                    }
                    if (cDistSq < bestCenterDistSq) {
                        bestCenterDistSq = cDistSq;
                        bridgeColIdx = k;
                    }
                }
            }

            if (hasClips) {
                int pb = colBone[pCol], cb = colBone[cCol];
                var offP = colOff[pCol]; var offC = colOff[cCol];
                var locPA = rt.ColEffLocalA[pCol]; var locPB = rt.ColEffLocalB[pCol];
                float rPA = rt.ColRadA[pCol], rPB = rt.ColRadB[pCol];
                var locCA = rt.ColEffLocalA[cCol]; var locCB = rt.ColEffLocalB[cCol];
                float rCA = rt.ColRadA[cCol], rCB = rt.ColRadB[cCol];
                var locPJoint = pEndIdx == 0 ? locPA : locPB;
                var locCJoint = cEndIdx == 0 ? locCA : locCB;

                int gFrameBase = 0;
                for (int k = 0; k < decodedClips.Count; k++) {
                    var dc = decodedClips[k];
                    for (int f = 0; f < dc.NumFrames; f++) {
                        var wp = dc.WorldPoses[f];
                        var wmP = offP * wp[pb];
                        var wmC = offC * wp[cb];
                        var a1 = Vector3.Transform(locPA, wmP);
                        var b1 = Vector3.Transform(locPB, wmP);
                        var a2 = Vector3.Transform(locCA, wmC);
                        var b2 = Vector3.Transform(locCB, wmC);
                        double sMm = ComputeCapsuleSurfaceGapM(a1, b1, rPA, rPB, a2, b2, rCA, rCB) * 1000.0;
                        if (sMm > maxSurfMm) {
                            maxSurfMm = sMm;
                            worstSurfClip = dc.Name;
                            worstSurfGFrame = gFrameBase + f;
                            worstSurfCFrame = f;
                        }
                        if (sameLimb && !hasBridgeCollider) {
                            var pJ = Vector3.Transform(locPJoint, wmP);
                            var cJ = Vector3.Transform(locCJoint, wmC);
                            double eMm = Vector3.Distance(pJ, cJ) * 1000.0;
                            double openMm = Math.Max(0.0, eMm - bindEndMm);
                            if (openMm > maxOpenMm) {
                                maxOpenMm = openMm;
                                maxEndMm = eMm;
                                worstEndClip = dc.Name;
                                worstEndGFrame = gFrameBase + f;
                                worstEndCFrame = f;
                            }
                        }
                    }
                    gFrameBase += dc.NumFrames;
                }
            }

            // Two physically clean gap modes:
            //  1. True vacuum surface gap (maxSurfMm > 25/45mm, static or dynamic)
            //  2. Dynamic unbridged limb-joint seam tear (adjacent endcaps pull apart by >25/45mm beyond bind pose during extreme bend)
            bool useSeam = sameLimb && !hasBridgeCollider && (maxOpenMm > maxSurfMm) && (maxOpenMm > 25.0);
            double effGapMm = useSeam ? maxOpenMm : maxSurfMm;
            string worstClip = useSeam ? worstEndClip : worstSurfClip;
            int worstGFrame = useSeam ? worstEndGFrame : worstSurfGFrame;
            int worstCFrame = useSeam ? worstEndCFrame : worstSurfCFrame;
            string sev = effGapMm > 45.0 ? "CRITICAL" : (effGapMm > 25.0 ? "WARN" : "PASS");

            bool pAIsProx = refA[pCol].Y >= refB[pCol].Y;
            bool cAIsProx = refA[cCol].Y >= refB[cCol].Y;
            string pEndName = ((pEndIdx == 0) == pAIsProx) ? "prox" : "dist";
            string cEndName = ((cEndIdx == 0) == cAIsProx) ? "prox" : "dist";

            items.Add(new ColliderJointGapItem {
                ParentColIndex = pCol,
                ChildColIndex = cCol,
                ParentBone = colBoneName[pCol],
                ChildBone = colBoneName[cCol],
                ParentColName = rt.Sim.m_perInstanceCollidables[pCol].m_name ?? "",
                ChildColName = rt.Sim.m_perInstanceCollidables[cCol].m_name ?? "",
                ParentEnd = pEndName,
                ChildEnd = cEndName,
                BindSurfaceGapMm = Math.Round(bindSurfMm, 1),
                MaxSurfaceGapMm = Math.Round(maxSurfMm, 1),
                BindEndSepMm = Math.Round(bindEndMm, 1),
                MaxEndSepMm = Math.Round(maxEndMm, 1),
                MaxGapMm = Math.Round(effGapMm, 1),
                GapKind = useSeam ? "joint_seam" : "surface",
                WorstClip = worstClip,
                WorstFrame = worstGFrame,
                WorstClipFrame = worstCFrame,
                Severity = sev,
            });

            // Check-5b (v3.8.1): Adjacent same-limb collider effective radius cliff (>18mm WARN, >30mm CRITICAL) [Antigravity]
            if (sameLimb) {
                if (bridgeColIdx >= 0 && colBoneSide[bridgeColIdx] == colBoneSide[pCol]) {
                    AddRadiusCliffPair(pCol, bridgeColIdx);
                    AddRadiusCliffPair(bridgeColIdx, cCol);
                } else {
                    AddRadiusCliffPair(pCol, cCol);
                }
            }
        }

        items.Sort((a, b) => b.MaxGapMm.CompareTo(a.MaxGapMm));
        res.MaxColliderGapMm = items.Count > 0 ? items[0].MaxGapMm : 0.0;
        res.ColliderGapCritCount = items.Count(x => x.Severity == "CRITICAL");
        res.ColliderGapWarnCount = items.Count(x => x.Severity == "WARN");
        res.ColliderJointGaps = items.Where(x => x.MaxGapMm > 10.0 || x.Severity != "PASS").Take(12).ToList();

        cliffItems.Sort((a, b) => b.RadiusDeltaMm.CompareTo(a.RadiusDeltaMm));
        res.MaxColliderRadiusCliffMm = cliffItems.Count > 0 ? cliffItems[0].RadiusDeltaMm : 0.0;
        res.ColliderCliffCritCount = cliffItems.Count(x => x.Severity == "CRITICAL");
        res.ColliderCliffWarnCount = cliffItems.Count(x => x.Severity == "WARN");
        res.ColliderRadiusCliffs = cliffItems.Where(x => x.RadiusDeltaMm > 14.0 || x.Severity != "PASS").Take(12).ToList();
    }

    static void AuditHemCoverageBudget(
        ClothQaRunner.ClothSimRuntime rt,
        hkaSkeleton dstSkel,
        int pelvisIdx,
        IReadOnlyList<ClothQaRunner.DecodedClip> decodedClips,
        DomainAuditResult res)
    {
        var basis = rt.GetGeomBasis(pelvisIdx);
        var restPos = rt.Sim.m_simClothPoses[0].m_positions;
        int numP = rt.NumP;
        float minY = basis.MinDynY, maxY = basis.MaxDynY;
        float spanY = MathF.Max(0.01f, maxY - minY);
        var refCenter = basis.RefCenter;

        float hemBandTop = minY + MathF.Max(0.05f, spanY * 0.10f);
        const int nBins = 48;
        var binHas = new bool[nBins];
        var binPt = new Vector3[nBins];
        var binR2 = new float[nBins];
        for (int i = 0; i < numP; i++) {
            if (rt.Sim.m_particleDatas[i].m_invMass <= 0f) continue;
            var p = new Vector3(restPos[i].X, restPos[i].Y, restPos[i].Z);
            if (p.Y > hemBandTop) continue;
            float ang = MathF.Atan2(p.Z - refCenter.Z, p.X - refCenter.X);
            int b = (int)MathF.Floor((ang + MathF.PI) / (2f * MathF.PI) * nBins);
            if (b < 0) b = 0; if (b >= nBins) b = nBins - 1;
            float dx = p.X - refCenter.X, dz = p.Z - refCenter.Z;
            float r2 = dx * dx + dz * dz;
            if (!binHas[b] || r2 > binR2[b]) {
                binHas[b] = true; binPt[b] = p; binR2[b] = r2;
            }
        }
        var ringPts = new List<Vector3>(nBins);
        for (int b = 0; b < nBins; b++) if (binHas[b]) ringPts.Add(binPt[b]);
        bool isClosedHem = basis.AzimuthCoverage >= 0.72f && ringPts.Count >= 8;
        double hemPerimM = 0.0;
        if (ringPts.Count >= 2) {
            for (int k = 0; k + 1 < ringPts.Count; k++) {
                var d = ringPts[k + 1] - ringPts[k];
                hemPerimM += Math.Sqrt(d.X * d.X + d.Z * d.Z);
            }
            if (isClosedHem) {
                var d = ringPts[0] - ringPts[^1];
                hemPerimM += Math.Sqrt(d.X * d.X + d.Z * d.Z);
            }
        }

        var info = new HemCoverageBudgetInfo {
            IsClosedHem = isClosedHem,
            AzimuthCoverage = Math.Round(basis.AzimuthCoverage, 3),
            HemCircumferenceCm = Math.Round(hemPerimM * 100.0, 1),
            HasMotionExam = false,
            Severity = "PASS",
        };

        // Only evaluate stride budget for closed-loop skirts/dresses that descend below hip/mid-thigh (minY < 0.55m, span >= 25cm)
        if (dstSkel != null && decodedClips != null && decodedClips.Count > 0) {
            var skelMap = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < dstSkel.m_bones.Count; i++) {
                string bn = dstSkel.m_bones[i].m_name ?? "";
                if (!string.IsNullOrEmpty(bn) && !skelMap.ContainsKey(bn)) skelMap[bn] = i;
            }

            // Pick anatomically matched limb pair for the garment's actual hem height:
            //   - Ankle/floor-length skirt (minY < 0.25m) -> Foot / Ankle stride
            //   - Knee/mid-length skirt (0.25m <= minY < 0.55m) -> Calf / Knee stride
            int li = -1, ri = -1;
            string pairLabel = "";
            if (minY < 0.25f) {
                if (skelMap.TryGetValue("L_Foot", out int lf) && skelMap.TryGetValue("R_Foot", out int rf)) {
                    li = lf; ri = rf; pairLabel = "L/R_Foot";
                } else if (skelMap.TryGetValue("L_Calf", out int lc) && skelMap.TryGetValue("R_Calf", out int rc)) {
                    li = lc; ri = rc; pairLabel = "L/R_Calf";
                }
            } else {
                if (skelMap.TryGetValue("L_Calf", out int lc) && skelMap.TryGetValue("R_Calf", out int rc)) {
                    li = lc; ri = rc; pairLabel = "L/R_Calf";
                } else if (skelMap.TryGetValue("L_Thigh", out int lt) && skelMap.TryGetValue("R_Thigh", out int rtIdx)) {
                    li = lt; ri = rtIdx; pairLabel = "L/R_Thigh";
                }
            }

            if (li >= 0 && ri >= 0) {
                // Measure realistic grounded/running stride (ignore airborne inverted flips where pelvis is inverted or both feet high off ground)
                double maxGroundedStrideM = 0.0;
                string worstClip = "";
                int worstGlobalFrame = -1;
                double maxAnyStrideM = 0.0;
                string worstAnyClip = "";
                int worstAnyFrame = -1;
                int gBase = 0;
                for (int k = 0; k < decodedClips.Count; k++) {
                    var dc = decodedClips[k];
                    for (int f = 0; f < dc.NumFrames; f++) {
                        var wp = dc.WorldPoses[f];
                        var pl = wp[li].Translation;
                        var pr = wp[ri].Translation;
                        double d = Math.Sqrt((pl.X - pr.X) * (pl.X - pr.X) + (pl.Z - pr.Z) * (pl.Z - pr.Z));
                        if (d > maxAnyStrideM) {
                            maxAnyStrideM = d; worstAnyClip = dc.Name; worstAnyFrame = gBase + f;
                        }
                        // Grounded/upright check: pelvis Y is upright (>0.45m) and at least one leg is near ground/normal height
                        bool upright = true;
                        if (pelvisIdx >= 0 && pelvisIdx < wp.Length) {
                            var pelPos = wp[pelvisIdx].Translation;
                            // Reject airborne somersault/inverted frames where feet rise near/above pelvis
                            if (MathF.Max(pl.Y, pr.Y) > pelPos.Y - 0.15f) upright = false;
                        }
                        if (upright && d > maxGroundedStrideM) {
                            maxGroundedStrideM = d; worstClip = dc.Name; worstGlobalFrame = gBase + f;
                        }
                    }
                    gBase += dc.NumFrames;
                }
                double effStrideM = maxGroundedStrideM > 0.15 ? maxGroundedStrideM : maxAnyStrideM;
                if (maxGroundedStrideM <= 0.15) { worstClip = worstAnyClip; worstGlobalFrame = worstAnyFrame; }

                info.HasMotionExam = true;
                info.StrideRefBonePair = pairLabel;
                info.ExamMaxStrideCm = Math.Round(effStrideM * 100.0, 1);
                info.WorstStrideClip = worstClip;
                info.WorstStrideFrame = worstGlobalFrame;
                double reqM = effStrideM > 0.15 ? (2.55 * effStrideM) : 0.0;
                info.RecommendedMinHemCm = Math.Round(reqM * 100.0, 1);
                double ratio = reqM > 0.05 ? (hemPerimM / reqM) : 1.0;
                info.CoverageRatio = Math.Round(ratio, 3);

                // Trigger warning only on true closed-loop skirts/dresses (height span >= 25cm, hem below mid-thigh)
                if (isClosedHem && spanY >= 0.25f && minY < 0.55f && reqM > 0.30) {
                    if (ratio < 0.72) info.Severity = "CRITICAL";
                    else if (ratio < 0.85) info.Severity = "WARN";
                }
            }
        }
        res.HemCoverageBudget = info;
    }

    internal static DomainAuditResult AuditDomain(
        ClothQaRunner.ClothSimRuntime rt, FLVER2.Mesh dispMesh, Matrix4x4[] refSkelW,
        hkaSkeleton dstSkel = null, int pelvisIdx = -1, IReadOnlyList<ClothQaRunner.DecodedClip> decodedClips = null)
    {
        var res = new DomainAuditResult {
            ClothName = rt.Name,
            FlverMeshIndex = rt.FlverMeshIdx,
            NumParticles = rt.NumP,
            NumFixedParticles = rt.FixedParticles.Length,
            NumDispVerts = dispMesh.Vertices.Count,
            ClothHeightSpanMm = Math.Round(ComputeClothHeightSpanMm(rt, refSkelW), 1),
        };

        int nv = dispMesh.Vertices.Count;
        var dispPos = new Vector3[nv];
        for (int i = 0; i < nv; i++) dispPos[i] = dispMesh.Vertices[i].Position;
        var dispTriList = dispMesh.FaceSets[0].Triangulate(false, false);
        var dispTris = new int[dispTriList.Count];
        for (int i = 0; i < dispTris.Length; i++) dispTris[i] = dispTriList[i];

        // --- 1. OP[5] Suspect Rigid Pin Detection ---
        var isOp5 = new bool[nv];
        var op5Idx = rt.GetOp5VertIndices();
        foreach (int vi in op5Idx) {
            if (vi >= 0 && vi < nv) isOp5[vi] = true;
        }
        int totalOp5 = 0;
        for (int i = 0; i < nv; i++) if (isOp5[i]) totalOp5++;
        res.TotalOp5Verts = totalOp5;
        res.Op5Ratio = nv > 0 ? Math.Round((double)totalOp5 / nv, 4) : 0.0;

        // Collect all fixed & dynamic sim particle positions (bind pose)
        rt.EvalOp0Public(refSkelW);
        var fixedSimPos = new List<Vector3>(Math.Max(16, rt.FixedParticles.Length));
        var dynSimPos = new List<Vector3>(rt.NumP);
        var isFixedSim = new bool[rt.NumP];
        foreach (int pi in rt.FixedParticles) if (pi >= 0 && pi < rt.NumP) isFixedSim[pi] = true;
        for (int i = 0; i < rt.NumP; i++) {
            if (rt.Sim.m_particleDatas[i].m_invMass == 0f) isFixedSim[i] = true;
            float lrMax = rt.StaticLrLimits[i * 3 + 2];
            if (!float.IsNaN(lrMax) && lrMax <= 1e-4f) isFixedSim[i] = true;
            if (isFixedSim[i]) fixedSimPos.Add(rt.RefP[i]);
            else dynSimPos.Add(rt.RefP[i]);
        }

        // Build render-mesh adjacency for OP[5] boundary & connected components
        var adj = new List<int>[nv];
        for (int i = 0; i < nv; i++) adj[i] = new List<int>(6);
        for (int t = 0; t + 2 < dispTris.Length; t += 3) {
            int a = dispTris[t], b = dispTris[t + 1], c = dispTris[t + 2];
            adj[a].Add(b); adj[a].Add(c);
            adj[b].Add(a); adj[b].Add(c);
            adj[c].Add(a); adj[c].Add(b);
        }

        var dFixedMm = new float[nv];
        var dDynMm = new float[nv];
        Array.Fill(dDynMm, 9999f);
        if (fixedSimPos.Count > 0) {
            for (int i = 0; i < nv; i++) {
                if (!isOp5[i]) continue;
                float bestFixSq = float.PositiveInfinity;
                Vector3 p = dispPos[i];
                for (int k = 0; k < fixedSimPos.Count; k++) {
                    float dSq = Vector3.DistanceSquared(p, fixedSimPos[k]);
                    if (dSq < bestFixSq) bestFixSq = dSq;
                }
                dFixedMm[i] = MathF.Sqrt(bestFixSq) * 1000f;
                if (dynSimPos.Count > 0) {
                    float bestDynSq = float.PositiveInfinity;
                    for (int k = 0; k < dynSimPos.Count; k++) {
                        float dSq = Vector3.DistanceSquared(p, dynSimPos[k]);
                        if (dSq < bestDynSq) bestDynSq = dSq;
                    }
                    dDynMm[i] = MathF.Sqrt(bestDynSq) * 1000f;
                }
            }
        }

        // Connected components among OP[5] vertices
        var compId = new int[nv];
        Array.Fill(compId, -1);
        var compSizes = new List<int>();
        var qBfs = new Queue<int>();
        int maxCompSize = 0;
        for (int i = 0; i < nv; i++) {
            if (!isOp5[i] || compId[i] >= 0) continue;
            int cid = compSizes.Count;
            int sz = 0;
            compId[i] = cid;
            qBfs.Enqueue(i);
            while (qBfs.Count > 0) {
                int u = qBfs.Dequeue();
                sz++;
                foreach (int w in adj[u]) {
                    if (isOp5[w] && compId[w] < 0) {
                        compId[w] = cid;
                        qBfs.Enqueue(w);
                    }
                }
            }
            compSizes.Add(sz);
            if (sz > maxCompSize) maxCompSize = sz;
        }

        // A true erroneous OP[5] pin sits INSIDE the dynamic swinging cloth zone:
        // far from fixed sim seam (>55mm) AND genuinely close to dynamic sim particles (<50mm & closer to dyn than fixed),
        // which cleanly ignores legitimate rigid upper garments/scalps (e.g. ponytail head or rigid upper chest). [Antigravity]
        bool IsErroneousPinVert(int vi, bool detached) {
            if (dDynMm[vi] < 50.0f && dFixedMm[vi] > 55.0f && dDynMm[vi] < dFixedMm[vi] * 0.78f) return true;
            if (detached && dDynMm[vi] < 45.0f && dFixedMm[vi] > 30.0f && dDynMm[vi] < dFixedMm[vi] * 0.85f) return true;
            return false;
        }

        var suspectFlag = new bool[nv];
        var seedQ = new Queue<int>();
        for (int i = 0; i < nv; i++) {
            if (!isOp5[i]) continue;
            bool touchesFree = false;
            foreach (int w in adj[i]) { if (!isOp5[w]) { touchesFree = true; break; } }
            if (!touchesFree) continue;
            int csz = compId[i] >= 0 ? compSizes[compId[i]] : 0;
            bool detachedIsland = maxCompSize >= 20 && csz <= 40 && csz < maxCompSize * 0.15f;
            if (IsErroneousPinVert(i, detachedIsland)) {
                suspectFlag[i] = true;
                seedQ.Enqueue(i);
            }
        }
        while (seedQ.Count > 0) {
            int u = seedQ.Dequeue();
            int cszU = compId[u] >= 0 ? compSizes[compId[u]] : 0;
            bool detachedU = maxCompSize >= 20 && cszU <= 40 && cszU < maxCompSize * 0.15f;
            foreach (int w in adj[u]) {
                if (!isOp5[w] || suspectFlag[w]) continue;
                if (IsErroneousPinVert(w, detachedU && compId[w] == compId[u])) {
                    suspectFlag[w] = true;
                    seedQ.Enqueue(w);
                }
            }
        }

        var suspectList = new List<(int vi, float dMm)>();
        float maxSusDist = 0f;
        for (int i = 0; i < nv; i++) {
            if (suspectFlag[i]) {
                suspectList.Add((i, dFixedMm[i]));
                if (dFixedMm[i] > maxSusDist) maxSusDist = dFixedMm[i];
            }
        }
        suspectList.Sort((a, b) => b.dMm.CompareTo(a.dMm));
        res.SuspectPinCount = suspectList.Count;
        res.SuspectPinMaxDistMm = Math.Round(maxSusDist, 1);
        res.SuspectPinVertIndices = suspectList.Take(256).Select(x => x.vi).ToArray();

        // --- 2. Sparse Sim-Mesh Grid Edges (exclude triangle diagonals; scale-aware thresholds) ---
        float spanMm = (float)res.ClothHeightSpanMm;
        float simWarnThresh = MathF.Max(60.0f, spanMm * 0.105f);
        float simRedThresh = MathF.Max(85.0f, spanMm * 0.155f);
        var simRest = rt.Sim.m_simClothPoses[0].m_positions;
        var simPos = new Vector3[rt.NumP];
        for (int i = 0; i < rt.NumP; i++) simPos[i] = new Vector3(simRest[i].X, simRest[i].Y, simRest[i].Z);
        var simT = rt.Sim.m_triangleIndices;
        var simSeen = new HashSet<long>();
        var simLens = new List<float>(simT.Count);
        var simWarnList = new List<(int a, int b, float lenMm)>();
        int simGt60 = 0, simGt85 = 0;
        float simMaxMm = 0f;

        void CheckSimEdge(int a, int b, float lenMm) {
            if (a == b || a >= rt.NumP || b >= rt.NumP) return;
            if (rt.Sim.m_particleDatas[a].m_invMass == 0f && rt.Sim.m_particleDatas[b].m_invMass == 0f) return;
            int lo = a < b ? a : b, hi = a < b ? b : a;
            if (!simSeen.Add(((long)lo << 32) | (uint)hi)) return;
            simLens.Add(lenMm);
            if (lenMm > simMaxMm) simMaxMm = lenMm;
            if (lenMm > simWarnThresh) {
                simGt60++;
                simWarnList.Add((lo, hi, lenMm));
                if (lenMm > simRedThresh) simGt85++;
            }
        }
        for (int t = 0; t + 2 < simT.Count; t += 3) {
            int i0 = simT[t], i1 = simT[t + 1], i2 = simT[t + 2];
            if (i0 >= rt.NumP || i1 >= rt.NumP || i2 >= rt.NumP) continue;
            float l01 = Vector3.Distance(simPos[i0], simPos[i1]) * 1000f;
            float l12 = Vector3.Distance(simPos[i1], simPos[i2]) * 1000f;
            float l20 = Vector3.Distance(simPos[i2], simPos[i0]) * 1000f;
            // Skip longest diagonal edge of right/quad-split triangles (>1.18x second-longest edge)
            if (!(l01 > l12 * 1.18f && l01 > l20 * 1.18f)) CheckSimEdge(i0, i1, l01);
            if (!(l12 > l01 * 1.18f && l12 > l20 * 1.18f)) CheckSimEdge(i1, i2, l12);
            if (!(l20 > l01 * 1.18f && l20 > l12 * 1.18f)) CheckSimEdge(i2, i0, l20);
        }
        simWarnList.Sort((x, y) => y.lenMm.CompareTo(x.lenMm));
        res.SimMaxEdgeMm = Math.Round(simMaxMm, 1);
        res.SimP95EdgeMm = Math.Round(Quantile(simLens, 0.95), 1);
        res.SimWarnEdgesGt60Count = simGt60;
        res.SimRedEdgesGt85Count = simGt85;
        var simPairs = new int[Math.Min(512, simWarnList.Count) * 2];
        for (int i = 0; i < simPairs.Length / 2; i++) {
            simPairs[i * 2] = simWarnList[i].a;
            simPairs[i * 2 + 1] = simWarnList[i].b;
        }
        res.SimWarnEdgePairs = simPairs;

        // --- 3. Oversized Render-Mesh Edges (scale-aware chord-cutting thresholds) ---
        float dispWarnThresh = MathF.Max(80.0f, spanMm * 0.14f);
        float dispRedThresh = MathF.Max(110.0f, spanMm * 0.20f);
        var dispSeen = new HashSet<long>();
        var dispLens = new List<float>(dispTris.Length);
        var dispWarnList = new List<(int a, int b, float lenMm)>();
        int dispGt80 = 0, dispGt110 = 0;
        float dispMaxMm = 0f;

        void CheckDispEdge(int a, int b) {
            if (a == b || a < 0 || b < 0 || a >= nv || b >= nv) return;
            if (isOp5[a] && isOp5[b]) return;
            int lo = a < b ? a : b, hi = a < b ? b : a;
            if (!dispSeen.Add(((long)lo << 32) | (uint)hi)) return;
            float lenMm = Vector3.Distance(dispPos[lo], dispPos[hi]) * 1000f;
            dispLens.Add(lenMm);
            if (lenMm > dispMaxMm) dispMaxMm = lenMm;
            if (lenMm > dispWarnThresh) {
                dispGt80++;
                dispWarnList.Add((lo, hi, lenMm));
                if (lenMm > dispRedThresh) dispGt110++;
            }
        }
        for (int t = 0; t + 2 < dispTris.Length; t += 3) {
            CheckDispEdge(dispTris[t], dispTris[t + 1]);
            CheckDispEdge(dispTris[t + 1], dispTris[t + 2]);
            CheckDispEdge(dispTris[t + 2], dispTris[t]);
        }
        dispWarnList.Sort((x, y) => y.lenMm.CompareTo(x.lenMm));
        res.DispMaxEdgeMm = Math.Round(dispMaxMm, 1);
        res.DispP95EdgeMm = Math.Round(Quantile(dispLens, 0.95), 1);
        res.DispWarnEdgesGt80Count = dispGt80;
        res.DispRedEdgesGt110Count = dispGt110;
        var dispPairs = new int[Math.Min(512, dispWarnList.Count) * 2];
        for (int i = 0; i < dispPairs.Length / 2; i++) {
            dispPairs[i * 2] = dispWarnList[i].a;
            dispPairs[i * 2 + 1] = dispWarnList[i].b;
        }
        res.DispWarnEdgePairs = dispPairs;

        // --- 4. Bind-Pose OP[3] Display-to-Sim Fit Offset ---
        int nSimT = simT.Count / 3;
        var fitDists = new List<float>(rt.Op3Verts.Count);
        double fitSum = 0.0;
        float fitMax = 0f;
        foreach (var mv in rt.Op3Verts) {
            if (mv.Idx < 0 || mv.Idx >= nv || mv.T0 < 0 || mv.T0 >= nSimT) continue;
            int a = simT[mv.T0 * 3], b = simT[mv.T0 * 3 + 1], c = simT[mv.T0 * 3 + 2];
            if (a >= rt.NumP || b >= rt.NumP || c >= rt.NumP) continue;
            float dMm = PointToTriangleDist(dispPos[mv.Idx], simPos[a], simPos[b], simPos[c]) * 1000f;
            fitDists.Add(dMm);
            fitSum += dMm;
            if (dMm > fitMax) fitMax = dMm;
        }
        res.FitMeanMm = fitDists.Count > 0 ? Math.Round(fitSum / fitDists.Count, 1) : 0.0;
        res.FitP95Mm = Math.Round(Quantile(fitDists, 0.95), 1);
        res.FitMaxMm = Math.Round(fitMax, 1);

        // --- 5. v3.7.0 Collider Joint-Chain Gaps & Closed Hem Coverage Budget ---
        AuditColliderJointGaps(rt, dstSkel, refSkelW, decodedClips, res);
        AuditHemCoverageBudget(rt, dstSkel, pelvisIdx, decodedClips, res);
        AuditLegFiniteMaxN(rt, dstSkel, res);

        // --- 6. Status & Plain-Chinese Summary ---
        if (res.SuspectPinCount > 0)
            res.IssuesCn.Add($"疑似误钉 OP[5] 暗桩 {res.SuspectPinCount} 点（距固定带最远 {res.SuspectPinMaxDistMm:F0}mm）");
        if (res.SimWarnEdgesGt60Count > 0)
            res.IssuesCn.Add($"模拟网稀疏列距(>{simWarnThresh:F0}mm) {res.SimWarnEdgesGt60Count} 条（严重 {res.SimRedEdgesGt85Count} 条，最长 {res.SimMaxEdgeMm:F0}mm）");
        if (res.DispWarnEdgesGt80Count > 0)
            res.IssuesCn.Add($"渲染网切弦长边(>{dispWarnThresh:F0}mm) {res.DispWarnEdgesGt80Count} 条（严重 {res.DispRedEdgesGt110Count} 条，最长 {res.DispMaxEdgeMm:F0}mm）");
        if (res.FitP95Mm > 55.0)
            res.IssuesCn.Add($"模拟网贴合偏离偏大（P95={res.FitP95Mm:F0}mm, 最大 {res.FitMaxMm:F0}mm）");
        if (res.ColliderGapCritCount > 0 || res.ColliderGapWarnCount > 0) {
            var topG = res.ColliderJointGaps[0];
            string where = topG.WorstFrame >= 0 ? $" @ {topG.WorstClip} f{topG.WorstFrame}" : " (静态姿态)";
            string kindCn = topG.GapKind == "joint_seam" ? "接缝裂口" : "表面净缝";
            res.IssuesCn.Add($"关节链碰撞体断层：{topG.ParentBone}↔{topG.ChildBone} {kindCn} {topG.MaxGapMm:F0}mm{where}（共严重 {res.ColliderGapCritCount} / 预警 {res.ColliderGapWarnCount} 处，建议延伸胶囊骨轴或开 v3.7 联合精雕）");
        }
        if (res.ColliderCliffCritCount > 0 || res.ColliderCliffWarnCount > 0) {
            var topC = res.ColliderRadiusCliffs[0];
            res.IssuesCn.Add($"关节碰撞体半径断崖：{topC.ParentBone}({topC.ParentEndRadMm:F0}mm)↔{topC.ChildBone}({topC.ChildEndRadMm:F0}mm) 突变 {topC.RadiusDeltaMm:F0}mm（共严重 {res.ColliderCliffCritCount} / 预警 {res.ColliderCliffWarnCount} 处，易在接缝处卡出死折痕，建议平滑过渡相邻胶囊半径）");
        }
        var hb = res.HemCoverageBudget;
        if (hb != null && hb.Severity != "PASS") {
            res.IssuesCn.Add($"闭环底摆周长不足：静立 {hb.HemCircumferenceCm:F0}cm vs {hb.StrideRefBonePair}最大步幅 {hb.ExamMaxStrideCm:F0}cm（建议 ≥{hb.RecommendedMinHemCm:F0}cm，覆盖率 {hb.CoverageRatio * 100.0:F0}%），纯调参存在几何极限");
        }
        if (res.LegMaxNSeverity != "PASS") {
            res.IssuesCn.Add($"遮腿布料有限 maxN 红线风险：{res.LegTightMaxNCount} 粒动态质点（{res.LegTightMaxNRatio * 100.0:F0}%）设置过紧外推上限（<35mm，最小 {res.LegMinFiniteMaxNMm:F1}mm），极易与腿部碰撞体正面死锁，建议改为 maxN=+∞");
        }

        if (res.SuspectPinCount >= 3 || res.SimRedEdgesGt85Count >= 4 || res.DispRedEdgesGt110Count >= 4 ||
            res.ColliderGapCritCount > 0 || (res.ColliderCliffCritCount >= 2 && res.MaxColliderRadiusCliffMm >= 35.0) ||
            (hb != null && hb.Severity == "CRITICAL") || res.LegMaxNSeverity == "CRITICAL")
            res.Status = "CRITICAL";
        else if (res.SuspectPinCount >= 1 || res.SimWarnEdgesGt60Count >= 4 || res.DispWarnEdgesGt80Count >= 4 ||
            res.FitP95Mm > 55.0 || res.ColliderGapWarnCount > 0 || res.ColliderCliffCritCount > 0 ||
            res.ColliderCliffWarnCount > 0 || (hb != null && hb.Severity == "WARN") || res.LegMaxNSeverity == "WARN")
            res.Status = "WARN";
        else
            res.Status = "PASS";

        res.SummaryCn = res.IssuesCn.Count > 0
            ? string.Join("；", res.IssuesCn)
            : $"结构健康（垂长 {res.ClothHeightSpanMm:F0}mm · 0 暗桩 · 模拟最长边 {res.SimMaxEdgeMm:F0}mm · 关节净缝 {res.MaxColliderGapMm:F0}mm · 半径最大差 {res.MaxColliderRadiusCliffMm:F0}mm）";
        return res;
    }

    static void AuditLegFiniteMaxN(ClothQaRunner.ClothSimRuntime rt, hkaSkeleton dstSkel, DomainAuditResult res) {
        if (rt?.Sim == null) return;
        var sim = rt.Sim;
        bool hasLeg = false;
        if (sim.m_perInstanceCollidables != null && sim.m_collidableTransformMap?.m_transformIndices != null) {
            int nCol = Math.Min(sim.m_perInstanceCollidables.Count, sim.m_collidableTransformMap.m_transformIndices.Count);
            for (int k = 0; k < nCol; k++) {
                var col = sim.m_perInstanceCollidables[k];
                if (col == null || !col.m_enabled) continue;
                int bi = (int)sim.m_collidableTransformMap.m_transformIndices[k];
                string bn = (dstSkel?.m_bones != null && bi >= 0 && bi < dstSkel.m_bones.Count) ? (dstSkel.m_bones[bi].m_name ?? "") : "";
                string cn = col.m_name ?? "";
                if (bn.Contains("Thigh", StringComparison.OrdinalIgnoreCase) || bn.Contains("Calf", StringComparison.OrdinalIgnoreCase) ||
                    cn.Contains("Thigh", StringComparison.OrdinalIgnoreCase) || cn.Contains("Calf", StringComparison.OrdinalIgnoreCase)) {
                    hasLeg = true;
                    break;
                }
            }
        }
        res.HasLegColliders = hasLeg;
        var fixedSet = new HashSet<int>(rt.FixedParticles ?? Array.Empty<int>());
        int dynCnt = 0;
        var tightSet = new HashSet<int>();
        var veryTightSet = new HashSet<int>();
        float minMaxN = float.MaxValue;
        for (int pi = 0; pi < rt.NumP; pi++) {
            if (!fixedSet.Contains(pi) && sim.m_particleDatas[pi].m_invMass > 0f) dynCnt++;
        }
        if (hasLeg && dynCnt > 0 && sim.m_staticConstraintSets != null) {
            foreach (var lr in sim.m_staticConstraintSets.OfType<hclLocalRangeConstraintSet>()) {
                if (!lr.m_applyNormalComponent || lr.m_localConstraints == null) continue;
                foreach (var lc in lr.m_localConstraints) {
                    int pi = lc.m_particleIndex;
                    if (pi < 0 || pi >= rt.NumP || fixedSet.Contains(pi) || sim.m_particleDatas[pi].m_invMass <= 0f) continue;
                    if (float.IsFinite(lc.m_maxNormalDistance) && lc.m_maxNormalDistance < 1e4f) {
                        if (lc.m_maxNormalDistance < minMaxN) minMaxN = lc.m_maxNormalDistance;
                        if (lc.m_maxNormalDistance < 0.035f) tightSet.Add(pi);
                        if (lc.m_maxNormalDistance <= 0.015f) veryTightSet.Add(pi);
                    }
                }
            }
        }
        res.LegTightMaxNCount = tightSet.Count;
        res.LegTightMaxNRatio = dynCnt > 0 ? Math.Round((double)tightSet.Count / dynCnt, 4) : 0.0;
        res.LegMinFiniteMaxNMm = (float.IsFinite(minMaxN) && minMaxN < 1e4f) ? Math.Round(minMaxN * 1000.0, 1) : -1.0;
        double veryTightRatio = dynCnt > 0 ? (double)veryTightSet.Count / dynCnt : 0.0;
        if (hasLeg && (res.LegTightMaxNRatio >= 0.45 || (res.LegTightMaxNRatio >= 0.25 && veryTightRatio >= 0.15)))
            res.LegMaxNSeverity = "CRITICAL";
        else if (hasLeg && res.LegTightMaxNRatio >= 0.20)
            res.LegMaxNSeverity = "WARN";
        else
            res.LegMaxNSeverity = "PASS";
    }

    static bool IsFiniteVec3(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);

    public static FlverBoundingBoxAuditResult AuditFlverBoundingBoxes(FLVER2 flv) {
        var res = new FlverBoundingBoxAuditResult();
        if (flv == null || flv.Meshes == null) return res;
        Vector3 gMin = new Vector3(float.MaxValue), gMax = new Vector3(float.MinValue);
        bool anyVis = false;
        bool anyFiniteVert = false;
        bool anyNonFinite = false;
        double maxMeshSpill = 0.0;
        for (int mi = 0; mi < flv.Meshes.Count; mi++) {
            var fm = flv.Meshes[mi];
            if (fm.Vertices == null || fm.Vertices.Count == 0 || fm.FaceSets == null || fm.FaceSets.Count == 0 || fm.FaceSets[0].Indices == null || fm.FaceSets[0].Indices.Count == 0)
                continue;
            anyVis = true;
            res.CheckedMeshCount++;
            Vector3 vMin = new Vector3(float.MaxValue), vMax = new Vector3(float.MinValue);
            bool meshNonFiniteVert = false;
            bool meshHasFiniteVert = false;
            foreach (var v in fm.Vertices) {
                if (!IsFiniteVec3(v.Position)) {
                    meshNonFiniteVert = true;
                    anyNonFinite = true;
                    continue;
                }
                meshHasFiniteVert = true;
                anyFiniteVert = true;
                vMin = Vector3.Min(vMin, v.Position);
                vMax = Vector3.Max(vMax, v.Position);
                gMin = Vector3.Min(gMin, v.Position);
                gMax = Vector3.Max(gMax, v.Position);
            }
            string nodeName = (fm.NodeIndex >= 0 && fm.NodeIndex < flv.Nodes.Count) ? flv.Nodes[fm.NodeIndex].Name : $"M{mi}";
            if (meshNonFiniteVert) {
                res.SpillMeshCount++;
                res.SpillMeshDetails.Add($"Mesh[{mi}]({nodeName}): 顶点坐标含 NaN/Inf");
                continue;
            }
            if (fm.BoundingBox == null || !meshHasFiniteVert) continue;
            var bMin = fm.BoundingBox.Min;
            var bMax = fm.BoundingBox.Max;
            if (!IsFiniteVec3(bMin) || !IsFiniteVec3(bMax)) {
                anyNonFinite = true;
                res.SpillMeshCount++;
                res.SpillMeshDetails.Add($"Mesh[{mi}]({nodeName}): BoundingBox含 NaN/Inf");
                continue;
            }
            bool inverted = bMin.X > bMax.X + 1e-4f || bMin.Y > bMax.Y + 1e-4f || bMin.Z > bMax.Z + 1e-4f;
            float spill = MathF.Max(0f, MathF.Max(
                MathF.Max(bMin.X - vMin.X, MathF.Max(bMin.Y - vMin.Y, bMin.Z - vMin.Z)),
                MathF.Max(vMax.X - bMax.X, MathF.Max(vMax.Y - bMax.Y, vMax.Z - bMax.Z))));
            double spillMm = float.IsFinite(spill) ? Math.Round(spill * 1000.0, 2) : 0.0;
            if (!float.IsFinite(spill)) anyNonFinite = true;
            if (spillMm > maxMeshSpill) maxMeshSpill = spillMm;
            if (inverted || !float.IsFinite(spill) || spillMm > 2.0) {
                res.SpillMeshCount++;
                res.SpillMeshDetails.Add(inverted ? $"Mesh[{mi}]({nodeName}): BoundingBox反转" : (!float.IsFinite(spill) ? $"Mesh[{mi}]({nodeName}): BoundingBox越界非有限值" : $"Mesh[{mi}]({nodeName}): 顶点越界 {spillMm:F1}mm"));
            }
        }
        res.MaxMeshSpillMm = maxMeshSpill;
        if (anyVis && flv.Header != null) {
            var hMin = flv.Header.BoundingBoxMin;
            var hMax = flv.Header.BoundingBoxMax;
            if (!IsFiniteVec3(hMin) || !IsFiniteVec3(hMax)) {
                anyNonFinite = true;
                res.HeaderSpillMm = 0.0;
                res.IssuesCn.Add("FLVER 全局 Header.BoundingBox 含 NaN/Inf");
            } else if (anyFiniteVert) {
                bool hInv = hMin.X > hMax.X + 1e-4f || hMin.Y > hMax.Y + 1e-4f || hMin.Z > hMax.Z + 1e-4f;
                float hSpill = MathF.Max(0f, MathF.Max(
                    MathF.Max(hMin.X - gMin.X, MathF.Max(hMin.Y - gMin.Y, hMin.Z - gMin.Z)),
                    MathF.Max(gMax.X - hMax.X, MathF.Max(gMax.Y - hMax.Y, gMax.Z - hMax.Z))));
                if (!float.IsFinite(hSpill)) {
                    anyNonFinite = true;
                    res.HeaderSpillMm = 0.0;
                    res.IssuesCn.Add("FLVER 全局 Header.BoundingBox 越界计算非有限值");
                } else {
                    res.HeaderSpillMm = Math.Round(hSpill * 1000.0, 2);
                    if (hInv || res.HeaderSpillMm > 2.0) {
                        res.IssuesCn.Add(hInv ? "FLVER 全局 Header.BoundingBox 反转" : $"FLVER 全局 Header.BoundingBox 未包全可见顶点（越界 {res.HeaderSpillMm:F1}mm），手动修型后请重算包围盒");
                    }
                }
            }
        }
        if (res.SpillMeshCount > 0) {
            string sample = string.Join(", ", res.SpillMeshDetails.Take(4));
            res.IssuesCn.Add($"{res.SpillMeshCount}/{res.CheckedMeshCount} 个可见网格 BoundingBox 越界或异常（最大 {res.MaxMeshSpillMm:F1}mm：{sample}），易引发视锥裁切闪消");
        }
        if (anyNonFinite || res.MaxMeshSpillMm > 10.0 || res.HeaderSpillMm > 10.0 || res.SpillMeshDetails.Any(s => s.Contains("反转")) || res.IssuesCn.Any(s => s.Contains("反转")))
            res.Status = "CRITICAL";
        else if (res.IssuesCn.Count > 0)
            res.Status = "WARN";
        else
            res.Status = "PASS";
        res.SummaryCn = res.IssuesCn.Count > 0
            ? string.Join("；", res.IssuesCn)
            : $"FLVER 包围盒健康（{res.CheckedMeshCount} 个可见网格全包覆，最大越界 {Math.Max(res.MaxMeshSpillMm, res.HeaderSpillMm):F1}mm）";
        return res;
    }

    static string NormalizeTextureBaseName(string raw) {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        string s = raw.Trim().Replace('/', '\\');
        int slash = s.LastIndexOf('\\');
        if (slash >= 0) s = s[(slash + 1)..];
        int dot = s.LastIndexOf('.');
        if (dot > 0) s = s[..dot];
        return s.Trim();
    }

    static bool IsTpfEntry(string name) =>
        !string.IsNullOrEmpty(name) &&
        (name.EndsWith(".tpf", StringComparison.OrdinalIgnoreCase) ||
         name.EndsWith(".tpf.dcx", StringComparison.OrdinalIgnoreCase));

    static bool IsFlverEntry(string name) =>
        !string.IsNullOrEmpty(name) &&
        (name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase) ||
         name.EndsWith(".flver.dcx", StringComparison.OrdinalIgnoreCase));

    public static LoTextureAuditResult AuditLoTextureSuffix(string partsBndPath, string oodlePath = "") {
        var res = new LoTextureAuditResult();
        if (string.IsNullOrWhiteSpace(partsBndPath)) {
            res.Status = "MISSING_LO";
            res.SummaryCn = "未提供皮肤包路径，跳过 LO 贴图后缀审计";
            return res;
        }
        if (!string.IsNullOrWhiteSpace(oodlePath))
            ClothQaRunner.InitOodle(oodlePath);

        string full = Path.GetFullPath(partsBndPath);
        string dir = Path.GetDirectoryName(full) ?? ".";
        string fn = Path.GetFileName(full);
        string hiPath = "";
        string loPath = "";
        if (fn.EndsWith("_l.partsbnd.dcx", StringComparison.OrdinalIgnoreCase)) {
            loPath = full;
            string hiCand = Path.Combine(dir, fn[..^"_l.partsbnd.dcx".Length] + ".partsbnd.dcx");
            if (File.Exists(hiCand)) hiPath = hiCand;
        } else if (fn.EndsWith(".partsbnd.dcx", StringComparison.OrdinalIgnoreCase)) {
            hiPath = full;
            loPath = Path.Combine(dir, fn[..^".partsbnd.dcx".Length] + "_l.partsbnd.dcx");
        } else if (fn.EndsWith("_l.partsbnd", StringComparison.OrdinalIgnoreCase)) {
            loPath = full;
            string hiCand = Path.Combine(dir, fn[..^"_l.partsbnd".Length] + ".partsbnd");
            if (File.Exists(hiCand)) hiPath = hiCand;
        } else if (fn.EndsWith(".partsbnd", StringComparison.OrdinalIgnoreCase)) {
            hiPath = full;
            loPath = Path.Combine(dir, fn[..^".partsbnd".Length] + "_l.partsbnd");
        } else {
            hiPath = full;
            loPath = full + "_l";
        }
        res.HiPartsPath = hiPath;
        res.LoPartsPath = loPath;

        if (!File.Exists(loPath)) {
            res.Status = "MISSING_LO";
            res.Checked = false;
            res.IssuesCn.Add($"同目录未找到低模包 {Path.GetFileName(loPath)}，联机队友可能无法匹配低模或贴图异常");
            res.SummaryCn = res.IssuesCn[0];
            return res;
        }

        res.Checked = true;
        var hiTpfNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrEmpty(hiPath) && File.Exists(hiPath)) {
            try {
                var hiBnd = BND4.Read(File.ReadAllBytes(hiPath));
                foreach (var f in hiBnd.Files) {
                    if (!IsTpfEntry(f.Name)) continue;
                    var tpf = TPF.Read(f.Bytes);
                    foreach (var tex in tpf.Textures) {
                        string bn = NormalizeTextureBaseName(tex.Name);
                        if (!string.IsNullOrEmpty(bn)) hiTpfNames.Add(bn);
                    }
                }
            } catch {
                // Best-effort HI TPF read; LO self-check still runs strictly
            }
        }
        res.HiTpfTextureCount = hiTpfNames.Count;

        var loTpfAllNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var loTpfBaseNoL = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var missingLSuffixSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try {
            var loBnd = BND4.Read(File.ReadAllBytes(loPath));
            foreach (var f in loBnd.Files) {
                if (!IsTpfEntry(f.Name)) continue;
                var tpf = TPF.Read(f.Bytes);
                foreach (var tex in tpf.Textures) {
                    string bn = NormalizeTextureBaseName(tex.Name);
                    if (string.IsNullOrEmpty(bn) || !loTpfAllNames.Add(bn)) continue;
                    if (bn.EndsWith("_l", StringComparison.OrdinalIgnoreCase) && bn.Length > 2) {
                        res.LoTpfWithLSuffixCount++;
                        loTpfBaseNoL.Add(bn[..^2]);
                    } else {
                        missingLSuffixSet.Add(bn);
                    }
                }
            }
            res.LoTpfTextureCount = loTpfAllNames.Count;
            res.MissingLSuffixTextures.AddRange(missingLSuffixSet);

            foreach (string hiTex in hiTpfNames) {
                if (!loTpfBaseNoL.Contains(hiTex))
                    res.MissingFromLoVsHi.Add(hiTex);
            }
            res.MissingFromLoVsHi.Sort(StringComparer.OrdinalIgnoreCase);

            // Inspect *_L.flver texture references (must NOT carry _l, and every local packaged texture must have <base>_l in *_L.tpf)
            var flvFile = loBnd.Files.FirstOrDefault(f => IsFlverEntry(f.Name));
            if (flvFile != null) {
                var loFlv = FLVER2.Read(flvFile.Bytes.ToArray());
                var seenFlv = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (var mat in loFlv.Materials) {
                    foreach (var tex in mat.Textures) {
                        string bn = NormalizeTextureBaseName(tex.Path);
                        if (string.IsNullOrEmpty(bn) || !seenFlv.Add(bn)) continue;
                        bool isLocalTex = hiTpfNames.Contains(bn) || loTpfAllNames.Contains(bn) || loTpfBaseNoL.Contains(bn) ||
                            (bn.EndsWith("_l", StringComparison.OrdinalIgnoreCase) && bn.Length > 2 &&
                             (hiTpfNames.Contains(bn[..^2]) || loTpfBaseNoL.Contains(bn[..^2]) || loTpfAllNames.Contains(bn[..^2])));
                        if (!isLocalTex) continue;

                        if (bn.EndsWith("_l", StringComparison.OrdinalIgnoreCase) && !loTpfAllNames.Contains(bn + "_l")) {
                            res.FlverUnexpectedLSuffix.Add(bn);
                        } else if (!loTpfAllNames.Contains(bn + "_l")) {
                            res.UnmatchedFlverTextures.Add(bn);
                        }
                    }
                }
            }
        } catch (Exception ex) {
            res.Checked = false;
            res.Status = "WARN";
            res.IssuesCn.Add($"LO 包读取或解析异常（已兜底不阻断主流程）：{ex.GetType().Name}: {ex.Message}");
            res.SummaryCn = res.IssuesCn[0];
            return res;
        }
        res.MissingLSuffixTextures.Sort(StringComparer.OrdinalIgnoreCase);
        res.FlverUnexpectedLSuffix.Sort(StringComparer.OrdinalIgnoreCase);
        res.UnmatchedFlverTextures.Sort(StringComparer.OrdinalIgnoreCase);

        if (res.MissingLSuffixTextures.Count > 0) {
            string sample = string.Join(", ", res.MissingLSuffixTextures.Take(4));
            res.IssuesCn.Add($"LO 档 TPF 有 {res.MissingLSuffixTextures.Count}/{res.LoTpfTextureCount} 张贴图漏加 _l 后缀（如 {sample}），联机队友必变黑铬镜面人！");
        }
        if (res.FlverUnexpectedLSuffix.Count > 0) {
            string sample = string.Join(", ", res.FlverUnexpectedLSuffix.Take(4));
            res.IssuesCn.Add($"LO 档 FLVER 有 {res.FlverUnexpectedLSuffix.Count} 处贴图路径误带 _l 后缀（如 {sample}），引擎二次追加 _l 会查不到图！");
        }
        if (res.UnmatchedFlverTextures.Count > 0) {
            string sample = string.Join(", ", res.UnmatchedFlverTextures.Take(4));
            res.IssuesCn.Add($"LO 档 FLVER 引用的 {res.UnmatchedFlverTextures.Count} 张本地贴图在 *_L.tpf 找不到对应 *_l（如 {sample}）");
        }
        if (res.MissingFromLoVsHi.Count > 0 && res.MissingLSuffixTextures.Count == 0 && res.UnmatchedFlverTextures.Count == 0) {
            string sample = string.Join(", ", res.MissingFromLoVsHi.Take(4));
            res.IssuesCn.Add($"LO 档 TPF 相比高模少了 {res.MissingFromLoVsHi.Count} 张 _l 贴图（如 {sample}）");
        }
        if (res.LoTpfTextureCount == 0) {
            res.IssuesCn.Add("LO 档未找到任何内置 .tpf 贴图");
        }

        if (res.MissingLSuffixTextures.Count > 0 || res.FlverUnexpectedLSuffix.Count > 0 || res.UnmatchedFlverTextures.Count > 0)
            res.Status = "CRITICAL";
        else if (res.MissingFromLoVsHi.Count > 0 || res.LoTpfTextureCount == 0)
            res.Status = "WARN";
        else
            res.Status = "PASS";

        res.SummaryCn = res.IssuesCn.Count > 0
            ? string.Join("；", res.IssuesCn)
            : $"LO 贴图规范通过（{res.LoTpfWithLSuffixCount}/{res.LoTpfTextureCount} 张全带 _l 后缀，FLVER 100% 匹配）";
        return res;
    }

    static string ResolveExamClipsSpec(string examPathsSpec, string fallbackClipsSpec) {
        if (string.IsNullOrWhiteSpace(examPathsSpec)) return fallbackClipsSpec ?? "";
        var merged = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var raw in examPathsSpec.Split(',', StringSplitOptions.RemoveEmptyEntries)) {
            string p = raw.Trim();
            // Strip optional weight suffix ":0.7" if user passed multi-exam weight syntax
            int lastColon = p.LastIndexOf(':');
            if (lastColon > 2 && double.TryParse(p[(lastColon + 1)..], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out _))
                p = p[..lastColon];
            if (!File.Exists(p)) {
                string cand1 = Path.Combine(AppContext.BaseDirectory, "..", "exam_suites", p.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? p : p + ".json");
                if (File.Exists(cand1)) p = Path.GetFullPath(cand1);
            }
            if (!File.Exists(p))
                throw new FileNotFoundException($"Exam suite JSON not found for --audit-structure --exam: {p}");
            using var doc = JsonDocument.Parse(File.ReadAllText(p));
            var root = doc.RootElement;
            JsonElement clipsEl = default;
            if (root.TryGetProperty("full_exam", out var fe) && fe.TryGetProperty("clips", out var fc))
                clipsEl = fc;
            else if (root.TryGetProperty("short_exam", out var se) && se.TryGetProperty("clips", out var sc))
                clipsEl = sc;
            if (clipsEl.ValueKind == JsonValueKind.Array) {
                foreach (var item in clipsEl.EnumerateArray()) {
                    string tok = item.GetString() ?? "";
                    if (!string.IsNullOrWhiteSpace(tok) && seen.Add(tok))
                        merged.Add(tok);
                }
            }
        }
        return merged.Count > 0 ? string.Join(",", merged) : (fallbackClipsSpec ?? "");
    }

    public static int RunCliAudit(
        string partsBndPath, string resFolder, string oodlePath, HashSet<string> clothFilter, string outJsonPath,
        string animDir = "", string clipsSpec = "", string examSpec = "", string skelPath = "", int maxThreads = 0)
    {
        var sw = Stopwatch.StartNew();
        ClothQaRunner.InitOodle(oodlePath);
        HavokProfile.ResourceFolder = resFolder;
        var nr = HavokProfile.FromGame("NR");

        var bnd = BND4.Read(File.ReadAllBytes(partsBndPath));
        var flv = FLVER2.Read(bnd.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
        var clothDoc = HavokFile.Read(bnd.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
        var clothRoot = (hkRootLevelContainer)clothDoc.Root;
        var dstSkel = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
        var cc = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
        var dstRefW = ClothQaRunner.ComputeRefWorldPoses(dstSkel);
        int pelvisIdx = -1;
        for (int i = 0; i < dstSkel.m_bones.Count; i++) {
            if (string.Equals(dstSkel.m_bones[i].m_name, "Pelvis", StringComparison.OrdinalIgnoreCase)) { pelvisIdx = i; break; }
        }

        // Optional lightweight clip decoding for dynamic joint-gap & hem-vs-stride audit (no cloth sim!) [Antigravity]
        List<ClothQaRunner.DecodedClip> decodedClips = null;
        string effClips = ResolveExamClipsSpec(examSpec, clipsSpec);
        if (!string.IsNullOrWhiteSpace(effClips) && !string.IsNullOrWhiteSpace(animDir) && Directory.Exists(animDir)) {
            string effSkel = !string.IsNullOrEmpty(skelPath)
                ? (Path.IsPathRooted(skelPath) ? skelPath : Path.Combine(animDir, skelPath))
                : Path.Combine(animDir, "c0000.anibnd.dcx");
            if (File.Exists(effSkel)) {
                var b0 = BND4.Read(File.ReadAllBytes(effSkel));
                var comp0f = b0.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
                var comp0 = comp0f != null ? HavokFile.ReadCompendium(comp0f.Bytes.ToArray(), nr) : null;
                var srcSkel = ((hkRootLevelContainer)HavokFile.Read(
                    b0.Files.First(f => f.Name.Contains("skeleton", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, comp0).Root)
                    .m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];

                var arcCache = new Dictionary<string, (BND4 bnd, HavokCompendium comp)>(StringComparer.OrdinalIgnoreCase);
                char sep = effClips.Contains(';') ? ';' : ',';
                var rawTokens = effClips.Split(sep, StringSplitOptions.RemoveEmptyEntries);
                var rawAnimContainers = new List<(string cid, hkaAnimationContainer ac, int loops, int maxFrames)>(rawTokens.Length);
                foreach (var rawTok in rawTokens) {
                    var (cid, hkxBytes, comp, loops, maxFrames) = ClothQaRunner.ResolveClipToken(rawTok, animDir, nr, comp0, arcCache);
                    var hdoc = HavokFile.Read(hkxBytes, nr, comp);
                    var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First();
                    rawAnimContainers.Add((cid, ac, loops, maxFrames));
                }
                int threads = maxThreads > 0 ? maxThreads : Environment.ProcessorCount;
                var decodedArr = new ClothQaRunner.DecodedClip[rawAnimContainers.Count];
                if (rawAnimContainers.Count > 1 && threads > 1) {
                    System.Threading.Tasks.Parallel.For(0, rawAnimContainers.Count,
                        new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = threads }, idx => {
                            var item = rawAnimContainers[idx];
                            decodedArr[idx] = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(
                                item.cid, item.ac, srcSkel, dstSkel, item.loops, innerParallelThreads: 1, maxFrames: item.maxFrames);
                        });
                } else if (rawAnimContainers.Count == 1) {
                    var item = rawAnimContainers[0];
                    decodedArr[0] = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(
                        item.cid, item.ac, srcSkel, dstSkel, item.loops, innerParallelThreads: threads, maxFrames: item.maxFrames);
                }
                decodedClips = decodedArr.ToList();
            }
        }

        var domains = new List<DomainAuditResult>();
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            if (clothFilter != null && clothFilter.Count > 0 && !clothFilter.Contains(cd.m_name)) continue;
            var (mi, allDisps) = ClothQaRunner.MatchClothDisplayMeshes(cd, flv);
            if (mi < 0) continue;
            var rt = new ClothQaRunner.ClothSimRuntime(cd, mi, flv.Meshes[mi]);
            rt.SetRefSkeleton(dstRefW);
            var domRes = AuditDomain(rt, flv.Meshes[mi], dstRefW, dstSkel, pelvisIdx, decodedClips);
            domRes.SecondaryDisplayMeshCount = Math.Max(0, allDisps.Count - 1);
            domains.Add(domRes);
        }

        var loTextureAudit = AuditLoTextureSuffix(partsBndPath);
        var boundingBoxAudit = AuditFlverBoundingBoxes(flv);

        sw.Stop();
        var payload = new {
            schema_version = 2,
            parts = partsBndPath,
            has_motion_exam = decodedClips != null && decodedClips.Count > 0,
            exam_clips_count = decodedClips?.Count ?? 0,
            exam_total_frames = decodedClips?.Sum(c => c.NumFrames) ?? 0,
            elapsed_ms = sw.ElapsedMilliseconds,
            critical_count = domains.Count(d => d.Status == "CRITICAL"),
            warn_count = domains.Count(d => d.Status == "WARN"),
            pass_count = domains.Count(d => d.Status == "PASS"),
            lo_texture_audit = loTextureAudit,
            bounding_box_audit = boundingBoxAudit,
            domains,
        };
        string json = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });
        if (!string.IsNullOrWhiteSpace(outJsonPath)) {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outJsonPath)) ?? ".");
            File.WriteAllText(outJsonPath, json);
        } else {
            Console.WriteLine(json);
        }
        return 0;
    }
}
// [Antigravity]
