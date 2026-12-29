using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

// 16-core Universal Dual-Track Cloth Clipping Radar (v3.1.0)
// Track A (track=0): Cloth vs All Static Body Meshes (dual-sided: records cloth tri A + poking body tri B)
// Track B (track=1): Cloth vs Cloth (dual-sided: records clothA tri + clothB tri)
// Broad-phase: Flat-array AABB BVH (float32 + 1e-5f safety pad); Narrow-phase: exact float64 6-edge Moller-Trumbore.
public static class ClothQaRadar {
    public class RadarOptions {
        public bool EnableClothCloth = true;
        public bool EnableRootExempt = true;
        public string StaticCacheDir = ""; // Optional fallback dir for static/other meshes during --skip-static hot-refresh
        public int MaxThreads = 0;         // 0 = auto
        public bool WriteLegacyHitVisJson = false; // Optional debug flag
        public string FocusClothName = ""; // Optional: only evaluate pairs involving this cloth domain
        public bool WriteReportJson = true; // Optional: skip qa_report.json during high-throughput batch export
    }

    internal struct TriRef {
        public float MinX, MinY, MinZ, MaxX, MaxY, MaxZ;
        public float CenX, CenY, CenZ;
        public int MeshSlot;   // index into meshes list
        public int LocalTri;   // triangle index inside that mesh
    }

    internal struct BvhNode {
        public float MinX, MinY, MinZ, MaxX, MaxY, MaxZ;
        public int Left;   // if Count > 0: start index in tri array; else: left child node index (right = Left + 1)
        public int Count;  // > 0 => leaf, 0 => internal
    }

    internal sealed class FlatBvh {
        public TriRef[] Tris = Array.Empty<TriRef>();
        public int TriCount;
        public BvhNode[] Nodes = Array.Empty<BvhNode>();
        public int NodeCount;

        public void EnsureTriCapacity(int n) {
            if (Tris.Length < n) Tris = new TriRef[Math.Max(n, Tris.Length * 2 + 64)];
            int maxNodes = Math.Max(4, n * 2 + 4);
            if (Nodes.Length < maxNodes) Nodes = new BvhNode[maxNodes];
        }

        public void Build(int count) {
            TriCount = count;
            NodeCount = 0;
            if (count <= 0) return;
            NodeCount = 1;
            BuildRecursive(0, 0, count);
        }

        void BuildRecursive(int nodeIdx, int start, int count) {
            float minX = float.PositiveInfinity, minY = float.PositiveInfinity, minZ = float.PositiveInfinity;
            float maxX = float.NegativeInfinity, maxY = float.NegativeInfinity, maxZ = float.NegativeInfinity;
            float cMinX = float.PositiveInfinity, cMinY = float.PositiveInfinity, cMinZ = float.PositiveInfinity;
            float cMaxX = float.NegativeInfinity, cMaxY = float.NegativeInfinity, cMaxZ = float.NegativeInfinity;

            int end = start + count;
            for (int i = start; i < end; i++) {
                ref readonly var t = ref Tris[i];
                if (t.MinX < minX) minX = t.MinX;
                if (t.MinY < minY) minY = t.MinY;
                if (t.MinZ < minZ) minZ = t.MinZ;
                if (t.MaxX > maxX) maxX = t.MaxX;
                if (t.MaxY > maxY) maxY = t.MaxY;
                if (t.MaxZ > maxZ) maxZ = t.MaxZ;
                if (t.CenX < cMinX) cMinX = t.CenX;
                if (t.CenY < cMinY) cMinY = t.CenY;
                if (t.CenZ < cMinZ) cMinZ = t.CenZ;
                if (t.CenX > cMaxX) cMaxX = t.CenX;
                if (t.CenY > cMaxY) cMaxY = t.CenY;
                if (t.CenZ > cMaxZ) cMaxZ = t.CenZ;
            }

            ref var node = ref Nodes[nodeIdx];
            node.MinX = minX; node.MinY = minY; node.MinZ = minZ;
            node.MaxX = maxX; node.MaxY = maxY; node.MaxZ = maxZ;

            if (count <= 4) {
                node.Left = start;
                node.Count = count;
                return;
            }

            float extX = cMaxX - cMinX;
            float extY = cMaxY - cMinY;
            float extZ = cMaxZ - cMinZ;
            int axis = 0;
            float ext = extX;
            if (extY > ext) { axis = 1; ext = extY; }
            if (extZ > ext) { axis = 2; ext = extZ; }

            if (ext < 1e-7f) {
                node.Left = start;
                node.Count = count;
                return;
            }

            float pivot = axis == 0 ? 0.5f * (cMinX + cMaxX)
                        : axis == 1 ? 0.5f * (cMinY + cMaxY)
                                    : 0.5f * (cMinZ + cMaxZ);

            int mid = start;
            int hi = end - 1;
            while (mid <= hi) {
                float c = axis == 0 ? Tris[mid].CenX : (axis == 1 ? Tris[mid].CenY : Tris[mid].CenZ);
                if (c < pivot) {
                    mid++;
                } else {
                    var tmp = Tris[mid];
                    Tris[mid] = Tris[hi];
                    Tris[hi] = tmp;
                    hi--;
                }
            }

            int leftCount = mid - start;
            if (leftCount == 0 || leftCount == count) {
                mid = start + (count >> 1);
                leftCount = mid - start;
            }

            int leftChild = NodeCount;
            NodeCount += 2;
            Nodes[nodeIdx].Left = leftChild;
            Nodes[nodeIdx].Count = 0;

            BuildRecursive(leftChild, start, leftCount);
            BuildRecursive(leftChild + 1, mid, count - leftCount);
        }
    }

    sealed class PairDef {
        public string Name;
        public byte Track; // 0 = cloth_vs_body, 1 = cloth_vs_cloth
        public int ClothSlotA;
        public int ClothSlotB; // -1 for track 0
        public int ClothMeshIdxA;
        public int ClothMeshIdxB; // -1 for track 0
        public string ClothNameA;
        public string ClothNameB;
        public int[] TargetMeshIdsB;
        public FrameHit[] HitsByFrame;
    }

    sealed class FrameHit {
        public int CrossingPairs;
        public int[] TrisA;    // local tri indices on ClothMeshIdxA
        public int[] PairsB;   // interleaved [meshIdx, localTriIdx, ...]
        public float AreaM2;
        public float CenX, CenY, CenZ;
    }

    sealed class ThreadScratch {
        public FlatBvh BodyBvh = new();
        public FlatBvh[] ClothBvhs;
        public int[] StackA = new int[256];
        public int[] StackB = new int[256];
        public HashSet<int> SetA = new();
        public HashSet<long> SetB = new();
        public ThreadScratch(int nCloths) {
            ClothBvhs = new FlatBvh[nCloths];
            for (int i = 0; i < nCloths; i++) ClothBvhs[i] = new FlatBvh();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool BoxesOverlap(
        float aMinX, float aMinY, float aMinZ, float aMaxX, float aMaxY, float aMaxZ,
        float bMinX, float bMinY, float bMinZ, float bMaxX, float bMaxY, float bMaxZ)
    {
        return aMinX <= bMaxX && aMaxX >= bMinX
            && aMinY <= bMaxY && aMaxY >= bMinY
            && aMinZ <= bMaxZ && aMaxZ >= bMinZ;
    }

    // Exact double-precision Moller-Trumbore strict interior crossing test (matches run_contact_radar.py epsilon 1e-13 / 1e-7)
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool SegTriStrict(
        double px, double py, double pz,
        double qx, double qy, double qz,
        double v0x, double v0y, double v0z,
        double v1x, double v1y, double v1z,
        double v2x, double v2y, double v2z)
    {
        double e1x = v1x - v0x, e1y = v1y - v0y, e1z = v1z - v0z;
        double e2x = v2x - v0x, e2y = v2y - v0y, e2z = v2z - v0z;
        double dx = qx - px, dy = qy - py, dz = qz - pz;

        double pvx = dy * e2z - dz * e2y;
        double pvy = dz * e2x - dx * e2z;
        double pvz = dx * e2y - dy * e2x;

        double det = e1x * pvx + e1y * pvy + e1z * pvz;
        if (Math.Abs(det) < 1e-13) return false;

        double invDet = 1.0 / det;
        double sx = px - v0x, sy = py - v0y, sz = pz - v0z;
        double u = (sx * pvx + sy * pvy + sz * pvz) * invDet;
        if (u <= 1e-7 || u >= 1.0 - 1e-7) return false;

        double qvx = sy * e1z - sz * e1y;
        double qvy = sz * e1x - sx * e1z;
        double qvz = sx * e1y - sy * e1x;
        double v = (dx * qvx + dy * qvy + dz * qvz) * invDet;
        if (v <= 1e-7 || u + v >= 1.0 - 1e-7) return false;

        double t = (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
        return t > 1e-7 && t < 1.0 - 1e-7;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool TriTriStrict(
        double a0x, double a0y, double a0z,
        double a1x, double a1y, double a1z,
        double a2x, double a2y, double a2z,
        double b0x, double b0y, double b0z,
        double b1x, double b1y, double b1z,
        double b2x, double b2y, double b2z)
    {
        return SegTriStrict(a0x, a0y, a0z, a1x, a1y, a1z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
            || SegTriStrict(a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
            || SegTriStrict(a2x, a2y, a2z, a0x, a0y, a0z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
            || SegTriStrict(b0x, b0y, b0z, b1x, b1y, b1z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)
            || SegTriStrict(b1x, b1y, b1z, b2x, b2y, b2z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)
            || SegTriStrict(b2x, b2y, b2z, b0x, b0y, b0z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z);
    }

    static void PopulateClothBvh(
        FlatBvh bvh, ClothQaRunner.PostSimMeshData mesh, int meshSlot, int frame, bool useRootExempt)
    {
        int nTris = mesh.NumTris;
        bvh.EnsureTriCapacity(nTris);
        var verts = mesh.VertsFlat;
        var tris = mesh.Tris;
        var exempt = useRootExempt ? mesh.RootExemptTris : null;
        int fOff = frame * mesh.NumVerts * 3;
        const float pad = 1e-5f;

        int dst = 0;
        for (int t = 0; t < nTris; t++) {
            if (exempt != null && exempt[t]) continue;
            int i0 = fOff + tris[t * 3] * 3;
            int i1 = fOff + tris[t * 3 + 1] * 3;
            int i2 = fOff + tris[t * 3 + 2] * 3;
            float x0 = verts[i0], y0 = verts[i0 + 1], z0 = verts[i0 + 2];
            float x1 = verts[i1], y1 = verts[i1 + 1], z1 = verts[i1 + 2];
            float x2 = verts[i2], y2 = verts[i2 + 1], z2 = verts[i2 + 2];

            float minX = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
            float minY = y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2);
            float minZ = z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2);
            float maxX = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
            float maxY = y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2);
            float maxZ = z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2);

            bvh.Tris[dst++] = new TriRef {
                MinX = minX - pad, MinY = minY - pad, MinZ = minZ - pad,
                MaxX = maxX + pad, MaxY = maxY + pad, MaxZ = maxZ + pad,
                CenX = (x0 + x1 + x2) * (1f / 3f),
                CenY = (y0 + y1 + y2) * (1f / 3f),
                CenZ = (z0 + z1 + z2) * (1f / 3f),
                MeshSlot = meshSlot,
                LocalTri = t,
            };
        }
        bvh.Build(dst);
    }

    static void PopulateStaticBodyBvh(
        FlatBvh bvh, List<ClothQaRunner.PostSimMeshData> allMeshes, List<int> staticSlots, int frame,
        float uMinX, float uMinY, float uMinZ, float uMaxX, float uMaxY, float uMaxZ)
    {
        int totalStaticTris = 0;
        for (int k = 0; k < staticSlots.Count; k++) totalStaticTris += allMeshes[staticSlots[k]].NumTris;
        bvh.EnsureTriCapacity(totalStaticTris);
        const float pad = 1e-5f;

        int dst = 0;
        for (int k = 0; k < staticSlots.Count; k++) {
            int slot = staticSlots[k];
            var mesh = allMeshes[slot];
            int nTris = mesh.NumTris;
            var verts = mesh.VertsFlat;
            var tris = mesh.Tris;
            int fOff = frame * mesh.NumVerts * 3;
            for (int t = 0; t < nTris; t++) {
                int i0 = fOff + tris[t * 3] * 3;
                int i1 = fOff + tris[t * 3 + 1] * 3;
                int i2 = fOff + tris[t * 3 + 2] * 3;
                float x0 = verts[i0], y0 = verts[i0 + 1], z0 = verts[i0 + 2];
                float x1 = verts[i1], y1 = verts[i1 + 1], z1 = verts[i1 + 2];
                float x2 = verts[i2], y2 = verts[i2 + 1], z2 = verts[i2 + 2];

                float minX = (x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2)) - pad;
                float maxX = (x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2)) + pad;
                if (minX > uMaxX || maxX < uMinX) continue;
                float minY = (y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2)) - pad;
                float maxY = (y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2)) + pad;
                if (minY > uMaxY || maxY < uMinY) continue;
                float minZ = (z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2)) - pad;
                float maxZ = (z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2)) + pad;
                if (minZ > uMaxZ || maxZ < uMinZ) continue;

                bvh.Tris[dst++] = new TriRef {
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

    static FrameHit IntersectBvhs(
        FlatBvh bvhA, FlatBvh bvhB, List<ClothQaRunner.PostSimMeshData> allMeshes, int frame,
        ThreadScratch sc)
    {
        if (bvhA.NodeCount == 0 || bvhB.NodeCount == 0) return null;
        ref readonly var rA = ref bvhA.Nodes[0];
        ref readonly var rB = ref bvhB.Nodes[0];
        if (!BoxesOverlap(rA.MinX, rA.MinY, rA.MinZ, rA.MaxX, rA.MaxY, rA.MaxZ,
                          rB.MinX, rB.MinY, rB.MinZ, rB.MaxX, rB.MaxY, rB.MaxZ)) {
            return null;
        }

        sc.SetA.Clear();
        sc.SetB.Clear();
        int sp = 0;
        sc.StackA[sp] = 0;
        sc.StackB[sp] = 0;
        sp++;

        int crossingPairs = 0;
        var nodesA = bvhA.Nodes;
        var nodesB = bvhB.Nodes;
        var trisA = bvhA.Tris;
        var trisB = bvhB.Tris;

        while (sp > 0) {
            sp--;
            int idxA = sc.StackA[sp];
            int idxB = sc.StackB[sp];
            ref readonly var nA = ref nodesA[idxA];
            ref readonly var nB = ref nodesB[idxB];

            if (!BoxesOverlap(nA.MinX, nA.MinY, nA.MinZ, nA.MaxX, nA.MaxY, nA.MaxZ,
                              nB.MinX, nB.MinY, nB.MinZ, nB.MaxX, nB.MaxY, nB.MaxZ)) {
                continue;
            }

            if (nA.Count > 0 && nB.Count > 0) {
                int endA = nA.Left + nA.Count;
                int endB = nB.Left + nB.Count;
                for (int ia = nA.Left; ia < endA; ia++) {
                    ref readonly var ta = ref trisA[ia];
                    var mA = allMeshes[ta.MeshSlot];
                    int offA = frame * mA.NumVerts * 3;
                    int tOffA = ta.LocalTri * 3;
                    int a0 = offA + mA.Tris[tOffA] * 3;
                    int a1 = offA + mA.Tris[tOffA + 1] * 3;
                    int a2 = offA + mA.Tris[tOffA + 2] * 3;
                    double a0x = mA.VertsFlat[a0], a0y = mA.VertsFlat[a0 + 1], a0z = mA.VertsFlat[a0 + 2];
                    double a1x = mA.VertsFlat[a1], a1y = mA.VertsFlat[a1 + 1], a1z = mA.VertsFlat[a1 + 2];
                    double a2x = mA.VertsFlat[a2], a2y = mA.VertsFlat[a2 + 1], a2z = mA.VertsFlat[a2 + 2];

                    for (int ib = nB.Left; ib < endB; ib++) {
                        ref readonly var tb = ref trisB[ib];
                        if (!BoxesOverlap(ta.MinX, ta.MinY, ta.MinZ, ta.MaxX, ta.MaxY, ta.MaxZ,
                                          tb.MinX, tb.MinY, tb.MinZ, tb.MaxX, tb.MaxY, tb.MaxZ)) {
                            continue;
                        }
                        var mB = allMeshes[tb.MeshSlot];
                        int offB = frame * mB.NumVerts * 3;
                        int tOffB = tb.LocalTri * 3;
                        int b0 = offB + mB.Tris[tOffB] * 3;
                        int b1 = offB + mB.Tris[tOffB + 1] * 3;
                        int b2 = offB + mB.Tris[tOffB + 2] * 3;

                        if (TriTriStrict(
                            a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
                            mB.VertsFlat[b0], mB.VertsFlat[b0 + 1], mB.VertsFlat[b0 + 2],
                            mB.VertsFlat[b1], mB.VertsFlat[b1 + 1], mB.VertsFlat[b1 + 2],
                            mB.VertsFlat[b2], mB.VertsFlat[b2 + 1], mB.VertsFlat[b2 + 2]))
                        {
                            crossingPairs++;
                            sc.SetA.Add(ta.LocalTri);
                            long keyB = ((long)mB.MeshIndex << 32) | (uint)tb.LocalTri;
                            sc.SetB.Add(keyB);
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

        if (crossingPairs == 0) return null;

        var hitA = new int[sc.SetA.Count];
        sc.SetA.CopyTo(hitA);
        Array.Sort(hitA);

        // Compute hit area and centroid from side A triangles (matching run_contact_radar.py)
        var meshA0 = allMeshes[trisA[0].MeshSlot];
        int fOffA = frame * meshA0.NumVerts * 3;
        double sumArea = 0.0, cx = 0.0, cy = 0.0, cz = 0.0;
        for (int k = 0; k < hitA.Length; k++) {
            int tOff = hitA[k] * 3;
            int i0 = fOffA + meshA0.Tris[tOff] * 3;
            int i1 = fOffA + meshA0.Tris[tOff + 1] * 3;
            int i2 = fOffA + meshA0.Tris[tOff + 2] * 3;
            double x0 = meshA0.VertsFlat[i0], y0 = meshA0.VertsFlat[i0 + 1], z0 = meshA0.VertsFlat[i0 + 2];
            double x1 = meshA0.VertsFlat[i1], y1 = meshA0.VertsFlat[i1 + 1], z1 = meshA0.VertsFlat[i1 + 2];
            double x2 = meshA0.VertsFlat[i2], y2 = meshA0.VertsFlat[i2 + 1], z2 = meshA0.VertsFlat[i2 + 2];
            double ux = x1 - x0, uy = y1 - y0, uz = z1 - z0;
            double vx = x2 - x0, vy = y2 - y0, vz = z2 - z0;
            double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            sumArea += 0.5 * Math.Sqrt(nx * nx + ny * ny + nz * nz);
            cx += (x0 + x1 + x2) * (1.0 / 3.0);
            cy += (y0 + y1 + y2) * (1.0 / 3.0);
            cz += (z0 + z1 + z2) * (1.0 / 3.0);
        }
        double invN = 1.0 / Math.Max(1, hitA.Length);

        var keysB = new long[sc.SetB.Count];
        sc.SetB.CopyTo(keysB);
        Array.Sort(keysB);
        var pairsB = new int[keysB.Length * 2];
        for (int k = 0; k < keysB.Length; k++) {
            pairsB[k * 2] = (int)(keysB[k] >> 32);
            pairsB[k * 2 + 1] = (int)(keysB[k] & 0xFFFFFFFFL);
        }

        return new FrameHit {
            CrossingPairs = crossingPairs,
            TrisA = hitA,
            PairsB = pairsB,
            AreaM2 = (float)sumArea,
            CenX = (float)(cx * invN),
            CenY = (float)(cy * invN),
            CenZ = (float)(cz * invN),
        };
    }

    static float[] ReadFloatArray(string path) {
        byte[] bytes = File.ReadAllBytes(path);
        var arr = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, arr, 0, arr.Length * 4);
        return arr;
    }

    static int[] ReadIntArray(string path) {
        byte[] bytes = File.ReadAllBytes(path);
        var arr = new int[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, arr, 0, arr.Length * 4);
        return arr;
    }

    // Reconstruct display-mesh root-exempt triangle mask from exported telemetry files (dispmap + simTris + lrlimits + fixedParticles)
    static bool[] ReconstructRootExemptFromDir(string dir, JsonElement clothEl, int numDispV, int[] dispTris) {
        int nTris = dispTris.Length / 3;
        var exempt = new bool[nTris];
        if (!clothEl.TryGetProperty("dispMapFile", out var dmProp)) return exempt;
        string dmFile = dmProp.GetString() ?? "";
        if (string.IsNullOrEmpty(dmFile)) return exempt;
        string dmPath = Path.Combine(dir, dmFile);
        if (!File.Exists(dmPath)) return exempt;

        int numP = clothEl.GetProperty("numParticles").GetInt32();
        var fixedSim = new bool[numP];
        if (clothEl.TryGetProperty("fixedParticles", out var fpEl)) {
            foreach (var v in fpEl.EnumerateArray()) {
                int pi = v.GetInt32();
                if (pi >= 0 && pi < numP) fixedSim[pi] = true;
            }
        }
        if (clothEl.TryGetProperty("lrLimitsFile", out var lrProp)) {
            string lrFile = lrProp.GetString() ?? "";
            string lrPath = !string.IsNullOrEmpty(lrFile) ? Path.Combine(dir, lrFile) : "";
            if (File.Exists(lrPath)) {
                var lr = ReadFloatArray(lrPath);
                for (int i = 0; i < numP && i * 3 + 2 < lr.Length; i++) {
                    float m = lr[i * 3 + 2];
                    if (!float.IsNaN(m) && m <= 1e-4f) fixedSim[i] = true;
                }
            }
        }

        string simTriFile = clothEl.TryGetProperty("simTrisFile", out var stProp) ? (stProp.GetString() ?? "") : "";
        string simTriPath = !string.IsNullOrEmpty(simTriFile) ? Path.Combine(dir, simTriFile) : "";
        int[] simTris = File.Exists(simTriPath) ? ReadIntArray(simTriPath) : Array.Empty<int>();
        int nSimT = simTris.Length / 3;
        var simTriHasFixed = new bool[nSimT];
        for (int t = 0; t < nSimT; t++) {
            int a = simTris[t * 3], b = simTris[t * 3 + 1], c = simTris[t * 3 + 2];
            if ((a >= 0 && a < numP && fixedSim[a]) ||
                (b >= 0 && b < numP && fixedSim[b]) ||
                (c >= 0 && c < numP && fixedSim[c])) {
                simTriHasFixed[t] = true;
            }
        }

        var isPinned = new bool[numDispV];
        var isNearFixed = new bool[numDispV];
        using (var br = new BinaryReader(File.OpenRead(dmPath))) {
            int nOp3 = br.ReadInt32();
            for (int i = 0; i < nOp3; i++) {
                int idx = br.ReadInt32();
                int t0 = br.ReadInt32(), t1 = br.ReadInt32(), t2 = br.ReadInt32();
                float w0 = br.ReadSingle(), w1 = br.ReadSingle(), w2 = br.ReadSingle();
                if (idx >= 0 && idx < numDispV) {
                    bool near = (w0 > 0.25f && t0 >= 0 && t0 < nSimT && simTriHasFixed[t0])
                             || (w1 > 0.25f && t1 >= 0 && t1 < nSimT && simTriHasFixed[t1])
                             || (w2 > 0.25f && t2 >= 0 && t2 < nSimT && simTriHasFixed[t2]);
                    if (near) isNearFixed[idx] = true;
                }
            }
            int nOp5 = br.ReadInt32();
            for (int i = 0; i < nOp5; i++) {
                int idx = br.ReadInt32();
                if (idx >= 0 && idx < numDispV) isPinned[idx] = true;
            }
        }

        for (int t = 0; t < nTris; t++) {
            int v0 = dispTris[t * 3], v1 = dispTris[t * 3 + 1], v2 = dispTris[t * 3 + 2];
            if ((v0 >= 0 && v0 < numDispV && isPinned[v0]) ||
                (v1 >= 0 && v1 < numDispV && isPinned[v1]) ||
                (v2 >= 0 && v2 < numDispV && isPinned[v2])) {
                exempt[t] = true;
                continue;
            }
            int nf = 0;
            if (v0 >= 0 && v0 < numDispV && isNearFixed[v0]) nf++;
            if (v1 >= 0 && v1 < numDispV && isNearFixed[v1]) nf++;
            if (v2 >= 0 && v2 < numDispV && isNearFixed[v2]) nf++;
            if (nf >= 2) exempt[t] = true;
        }
        return exempt;
    }

    static List<ClothQaRunner.PostSimMeshData> LoadMeshesFromMetaDir(
        string dir, string metaFileName, out int totalFrames, out List<ClothQaRunner.PostSimClipRange> clips)
    {
        string metaPath = Path.Combine(dir, metaFileName);
        using var doc = JsonDocument.Parse(File.ReadAllText(metaPath));
        var root = doc.RootElement;
        totalFrames = root.GetProperty("totalFrames").GetInt32();
        clips = new List<ClothQaRunner.PostSimClipRange>();
        if (root.TryGetProperty("clips", out var clipsEl)) {
            foreach (var c in clipsEl.EnumerateArray()) {
                clips.Add(new ClothQaRunner.PostSimClipRange {
                    Name = c.GetProperty("name").GetString() ?? "clip",
                    StartFrame = c.GetProperty("startFrame").GetInt32(),
                    EndFrame = c.GetProperty("endFrame").GetInt32(),
                    Frames = c.GetProperty("frames").GetInt32(),
                });
            }
        }
        var clothMetaByName = new Dictionary<string, JsonElement>(StringComparer.OrdinalIgnoreCase);
        if (root.TryGetProperty("cloths", out var clothsEl)) {
            foreach (var cl in clothsEl.EnumerateArray()) {
                string cn = cl.GetProperty("name").GetString() ?? "";
                if (!string.IsNullOrEmpty(cn)) clothMetaByName[cn] = cl;
            }
        }

        var meshes = new List<ClothQaRunner.PostSimMeshData>();
        foreach (var m in root.GetProperty("meshes").EnumerateArray()) {
            int mi = m.GetProperty("meshIndex").GetInt32();
            bool isCloth = m.GetProperty("isCloth").GetBoolean();
            string cname = m.TryGetProperty("clothName", out var cnEl) ? (cnEl.GetString() ?? "") : "";
            int nv = m.GetProperty("numVerts").GetInt32();
            int nt = m.GetProperty("numTris").GetInt32();
            var verts = ReadFloatArray(Path.Combine(dir, m.GetProperty("vertsFile").GetString()));
            var tris = ReadIntArray(Path.Combine(dir, m.GetProperty("trisFile").GetString()));
            bool[] exempt = null;
            if (isCloth && clothMetaByName.TryGetValue(cname, out var clEl)) {
                exempt = ReconstructRootExemptFromDir(dir, clEl, nv, tris);
            }
            meshes.Add(new ClothQaRunner.PostSimMeshData {
                MeshIndex = mi,
                Material = m.GetProperty("material").GetString() ?? "",
                Node = m.GetProperty("node").GetString() ?? "",
                IsCloth = isCloth,
                ClothName = cname,
                NumVerts = nv,
                NumTris = nt,
                VertsFlat = verts,
                Tris = tris,
                RootExemptTris = exempt,
            });
        }
        return meshes;
    }

    public static void RunFromDir(string qaDir, RadarOptions ropt) {
        ropt ??= new RadarOptions();
        string fullDir = Path.GetFullPath(qaDir);
        string metaName = File.Exists(Path.Combine(fullDir, "qa_meta.json")) ? "qa_meta.json" : "qa_partial.json";
        if (!File.Exists(Path.Combine(fullDir, metaName)))
            throw new FileNotFoundException($"No qa_meta.json or qa_partial.json in {fullDir}");

        var meshes = LoadMeshesFromMetaDir(fullDir, metaName, out int totalFrames, out var clips);
        bool hasStatic = meshes.Any(m => !m.IsCloth);
        var ctx = new ClothQaRunner.PostSimContext {
            OutDir = fullDir,
            TotalFrames = totalFrames,
            MaxThreads = ropt.MaxThreads > 0 ? ropt.MaxThreads : Math.Max(1, Environment.ProcessorCount),
            SkipStatic = !hasStatic,
            Clips = clips,
            Meshes = meshes,
        };
        RunFromMemory(ctx, ropt);
    }

    public static void RunFromMemory(ClothQaRunner.PostSimContext ctx, RadarOptions ropt) {
        ropt ??= new RadarOptions();
        var sw = Stopwatch.StartNew();
        int maxThreads = ropt.MaxThreads > 0 ? ropt.MaxThreads : (ctx.MaxThreads > 0 ? ctx.MaxThreads : Math.Max(1, Environment.ProcessorCount));
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = maxThreads };

        // Merge with static cache dir when running --skip-static hot-refresh
        var meshesByIdx = new SortedDictionary<int, ClothQaRunner.PostSimMeshData>();
        if (!string.IsNullOrEmpty(ropt.StaticCacheDir) && Directory.Exists(ropt.StaticCacheDir)) {
            string scMeta = Path.Combine(ropt.StaticCacheDir, "qa_meta.json");
            if (File.Exists(scMeta)) {
                var baseMeshes = LoadMeshesFromMetaDir(ropt.StaticCacheDir, "qa_meta.json", out int baseFrames, out _);
                if (baseFrames == ctx.TotalFrames) {
                    foreach (var bm in baseMeshes) meshesByIdx[bm.MeshIndex] = bm;
                }
            }
        }
        foreach (var m in ctx.Meshes) meshesByIdx[m.MeshIndex] = m;

        var allMeshes = meshesByIdx.Values.ToList();
        var clothSlots = new List<int>();
        var staticSlots = new List<int>();
        for (int i = 0; i < allMeshes.Count; i++) {
            if (allMeshes[i].IsCloth) clothSlots.Add(i);
            else staticSlots.Add(i);
        }

        int nF = ctx.TotalFrames;
        var staticMeshIds = staticSlots.Select(s => allMeshes[s].MeshIndex).ToArray();
        var pairDefs = new List<PairDef>();

        bool hasFocus = !string.IsNullOrWhiteSpace(ropt.FocusClothName);
        // Track A: each cloth vs all static body meshes
        if (staticSlots.Count > 0) {
            for (int ci = 0; ci < clothSlots.Count; ci++) {
                int slotA = clothSlots[ci];
                var mA = allMeshes[slotA];
                if (hasFocus && !mA.ClothName.Equals(ropt.FocusClothName, StringComparison.OrdinalIgnoreCase)) continue;
                pairDefs.Add(new PairDef {
                    Name = $"{mA.ClothName}_vs_Body",
                    Track = 0,
                    ClothSlotA = ci,
                    ClothSlotB = -1,
                    ClothMeshIdxA = mA.MeshIndex,
                    ClothMeshIdxB = -1,
                    ClothNameA = mA.ClothName,
                    ClothNameB = "",
                    TargetMeshIdsB = staticMeshIds,
                    HitsByFrame = new FrameHit[nF],
                });
            }
        }

        // Track B: cloth vs cloth (all unordered pairs)
        if (ropt.EnableClothCloth && clothSlots.Count >= 2) {
            for (int i = 0; i < clothSlots.Count; i++) {
                for (int j = i + 1; j < clothSlots.Count; j++) {
                    var mA = allMeshes[clothSlots[i]];
                    var mB = allMeshes[clothSlots[j]];
                    if (hasFocus &&
                        !mA.ClothName.Equals(ropt.FocusClothName, StringComparison.OrdinalIgnoreCase) &&
                        !mB.ClothName.Equals(ropt.FocusClothName, StringComparison.OrdinalIgnoreCase)) continue;
                    pairDefs.Add(new PairDef {
                        Name = $"{mA.ClothName}_vs_{mB.ClothName}",
                        Track = 1,
                        ClothSlotA = i,
                        ClothSlotB = j,
                        ClothMeshIdxA = mA.MeshIndex,
                        ClothMeshIdxB = mB.MeshIndex,
                        ClothNameA = mA.ClothName,
                        ClothNameB = mB.ClothName,
                        TargetMeshIdsB = new[] { mB.MeshIndex },
                        HitsByFrame = new FrameHit[nF],
                    });
                }
            }
        }

        // 16-core lock-free parallel per-frame BVH build + dual-track exact crossing test
        int nCloths = clothSlots.Count;
        if (nF > 0 && nCloths > 0 && pairDefs.Count > 0) {
            Parallel.For(
                0, nF, pOpts,
                () => new ThreadScratch(nCloths),
                (fr, _, sc) => {
                    float uMinX = float.PositiveInfinity, uMinY = float.PositiveInfinity, uMinZ = float.PositiveInfinity;
                    float uMaxX = float.NegativeInfinity, uMaxY = float.NegativeInfinity, uMaxZ = float.NegativeInfinity;

                    for (int ci = 0; ci < nCloths; ci++) {
                        int slot = clothSlots[ci];
                        PopulateClothBvh(sc.ClothBvhs[ci], allMeshes[slot], slot, fr, ropt.EnableRootExempt);
                        if (sc.ClothBvhs[ci].NodeCount > 0) {
                            ref readonly var r = ref sc.ClothBvhs[ci].Nodes[0];
                            if (r.MinX < uMinX) uMinX = r.MinX;
                            if (r.MinY < uMinY) uMinY = r.MinY;
                            if (r.MinZ < uMinZ) uMinZ = r.MinZ;
                            if (r.MaxX > uMaxX) uMaxX = r.MaxX;
                            if (r.MaxY > uMaxY) uMaxY = r.MaxY;
                            if (r.MaxZ > uMaxZ) uMaxZ = r.MaxZ;
                        }
                    }

                    if (staticSlots.Count > 0 && uMinX <= uMaxX) {
                        PopulateStaticBodyBvh(sc.BodyBvh, allMeshes, staticSlots, fr, uMinX, uMinY, uMinZ, uMaxX, uMaxY, uMaxZ);
                    } else {
                        sc.BodyBvh.NodeCount = 0;
                    }

                    for (int pi = 0; pi < pairDefs.Count; pi++) {
                        var pd = pairDefs[pi];
                        FlatBvh bvhA = sc.ClothBvhs[pd.ClothSlotA];
                        FlatBvh bvhB = pd.Track == 0 ? sc.BodyBvh : sc.ClothBvhs[pd.ClothSlotB];
                        pd.HitsByFrame[fr] = IntersectBvhs(bvhA, bvhB, allMeshes, fr, sc);
                    }
                    return sc;
                },
                _ => { }
            );
        }

        // Write compact binary qa_hits_v2.bin
        string binPath = Path.Combine(ctx.OutDir, "qa_hits_v2.bin");
        uint hdrFlags = (ropt.EnableRootExempt ? 1u : 0u) | (ropt.EnableClothCloth ? 2u : 0u);
        using (var fs = new FileStream(binPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16))
        using (var bw = new BinaryWriter(fs, Encoding.UTF8)) {
            bw.Write((byte)'Q'); bw.Write((byte)'A'); bw.Write((byte)'H'); bw.Write((byte)'2');
            bw.Write(2u);
            bw.Write((uint)nF);
            bw.Write((uint)pairDefs.Count);
            bw.Write(hdrFlags);

            foreach (var pd in pairDefs) {
                bw.Write(pd.Track);
                bw.Write(pd.ClothMeshIdxA);
                bw.Write(pd.ClothMeshIdxB);

                void WriteStr(string s) {
                    var bytes = Encoding.UTF8.GetBytes(s ?? "");
                    bw.Write((uint)bytes.Length);
                    if (bytes.Length > 0) bw.Write(bytes);
                }
                WriteStr(pd.Name);
                WriteStr(pd.ClothNameA);
                WriteStr(pd.ClothNameB);

                int nHitFrames = 0;
                for (int fr = 0; fr < nF; fr++) if (pd.HitsByFrame[fr] != null) nHitFrames++;
                bw.Write((uint)nHitFrames);

                for (int fr = 0; fr < nF; fr++) {
                    var fh = pd.HitsByFrame[fr];
                    if (fh == null) continue;
                    bw.Write(fr);
                    bw.Write((uint)fh.CrossingPairs);
                    bw.Write((uint)fh.TrisA.Length);
                    if (fh.TrisA.Length > 0) bw.Write(MemoryMarshal.AsBytes(fh.TrisA.AsSpan()));
                    bw.Write((uint)(fh.PairsB.Length / 2));
                    if (fh.PairsB.Length > 0) bw.Write(MemoryMarshal.AsBytes(fh.PairsB.AsSpan()));
                }
            }
        }

        // Build readable qa_report.json (radarVersion = 2)
        var bodyFrameHasHit = new bool[nF];
        var clothFrameHasHit = new bool[nF];
        int bodyMaxFaces = 0, clothMaxFaces = 0;
        var pairsReport = new List<object>(pairDefs.Count);

        string ClipOf(int fr) {
            foreach (var c in ctx.Clips) {
                if (fr >= c.StartFrame && fr <= c.EndFrame) return c.Name;
            }
            return "unknown";
        }

        foreach (var pd in pairDefs) {
            int totalPenFrames = 0;
            int maxFacesSingle = 0;
            var hitRows = new List<(int frame, string clip, int facesA, int facesB, int pairs, double areaCm2, double[] cen)>();
            for (int fr = 0; fr < nF; fr++) {
                var fh = pd.HitsByFrame[fr];
                if (fh == null) continue;
                totalPenFrames++;
                int fa = fh.TrisA.Length;
                int fb = fh.PairsB.Length / 2;
                if (fa > maxFacesSingle) maxFacesSingle = fa;
                if (pd.Track == 0) {
                    bodyFrameHasHit[fr] = true;
                    if (fa > bodyMaxFaces) bodyMaxFaces = fa;
                } else {
                    clothFrameHasHit[fr] = true;
                    if (fa > clothMaxFaces) clothMaxFaces = fa;
                }
                hitRows.Add((
                    fr, ClipOf(fr), fa, fb, fh.CrossingPairs,
                    Math.Round(fh.AreaM2 * 10000.0, 2),
                    new[] { Math.Round(fh.CenX, 3), Math.Round(fh.CenY, 3), Math.Round(fh.CenZ, 3) }
                ));
            }

            var perClip = new List<object>(ctx.Clips.Count);
            foreach (var c in ctx.Clips) {
                int penF = 0, wPairs = 0, wFacesA = 0, wFacesB = 0, wFrame = c.StartFrame;
                double wArea = 0.0;
                double[] wCen = null;
                for (int fr = c.StartFrame; fr <= c.EndFrame && fr < nF; fr++) {
                    var fh = pd.HitsByFrame[fr];
                    if (fh == null) continue;
                    penF++;
                    double aCm2 = Math.Round(fh.AreaM2 * 10000.0, 2);
                    if (fh.CrossingPairs > wPairs || (fh.CrossingPairs == wPairs && aCm2 > wArea)) {
                        wPairs = fh.CrossingPairs;
                        wFacesA = fh.TrisA.Length;
                        wFacesB = fh.PairsB.Length / 2;
                        wArea = aCm2;
                        wFrame = fr;
                        wCen = new[] { Math.Round(fh.CenX, 3), Math.Round(fh.CenY, 3), Math.Round(fh.CenZ, 3) };
                    }
                }
                perClip.Add(new {
                    clip = c.Name,
                    penFrames = penF,
                    totalFrames = c.Frames,
                    maxPairs = wPairs,
                    maxFacesA = wFacesA,
                    maxFacesB = wFacesB,
                    maxAreaCm2 = wArea,
                    worstFrame = wFrame,
                    worstCentroid = wCen,
                });
            }

            var top5 = hitRows
                .OrderByDescending(r => r.pairs)
                .ThenByDescending(r => r.areaCm2)
                .Take(5)
                .Select(r => new {
                    frame = r.frame,
                    clip = r.clip,
                    hitFacesA = r.facesA,
                    hitFacesB = r.facesB,
                    crossingPairs = r.pairs,
                    areaCm2 = r.areaCm2,
                    centroid = r.cen,
                })
                .ToList();

            var meshA = allMeshes[clothSlots[pd.ClothSlotA]];
            int exemptCntA = 0;
            if (ropt.EnableRootExempt && meshA.RootExemptTris != null) {
                for (int k = 0; k < meshA.RootExemptTris.Length; k++) if (meshA.RootExemptTris[k]) exemptCntA++;
            }

            var clothNamesArr = pd.Track == 0 ? new[] { pd.ClothNameA } : new[] { pd.ClothNameA, pd.ClothNameB };
            pairsReport.Add(new {
                name = pd.Name,
                track = pd.Track == 0 ? "cloth_vs_body" : "cloth_vs_cloth",
                clothNames = clothNamesArr,
                a = new[] { pd.ClothMeshIdxA },
                b = pd.TargetMeshIdsB,
                exemptTrisA = exemptCntA,
                totalPenFrames,
                maxFacesA = maxFacesSingle,
                perClip,
                top5Worst = top5,
            });
        }

        sw.Stop();
        int bodyPenFrames = bodyFrameHasHit.Count(x => x);
        int clothPenFrames = clothFrameHasHit.Count(x => x);
        int anyPenFrames = 0;
        for (int fr = 0; fr < nF; fr++) if (bodyFrameHasHit[fr] || clothFrameHasHit[fr]) anyPenFrames++;

        var reportObj = new {
            radarVersion = 2,
            totalFrames = nF,
            rootExemptEnabled = ropt.EnableRootExempt,
            clothClothEnabled = ropt.EnableClothCloth,
            hitsBinFile = "qa_hits_v2.bin",
            elapsedMs = sw.ElapsedMilliseconds,
            summary = new {
                bodyPenFrames,
                bodyMaxFaces,
                clothPenFrames,
                clothMaxFaces,
                anyPenFrames,
            },
            clips = ctx.Clips.Select(c => new { name = c.Name, startFrame = c.StartFrame, endFrame = c.EndFrame, frames = c.Frames }).ToList(),
            pairs = pairsReport,
        };

        if (!ropt.WriteReportJson) return;

        string reportPath = Path.Combine(ctx.OutDir, "qa_report.json");
        File.WriteAllText(reportPath, JsonSerializer.Serialize(reportObj, new JsonSerializerOptions {
            WriteIndented = true,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        }));

        if (ropt.WriteLegacyHitVisJson) {
            var legacyVis = new Dictionary<string, object>();
            foreach (var pd in pairDefs) {
                var framesMap = new Dictionary<string, int[]>();
                for (int fr = 0; fr < nF; fr++) {
                    if (pd.HitsByFrame[fr] != null) framesMap[fr.ToString()] = pd.HitsByFrame[fr].TrisA;
                }
                legacyVis[pd.Name] = new { a = new[] { pd.ClothMeshIdxA }, frames = framesMap };
            }
            File.WriteAllText(Path.Combine(ctx.OutDir, "qa_hit_vis.json"), JsonSerializer.Serialize(legacyVis));
        }

        Console.WriteLine($"CLOTH_QA_RADAR_DONE: v2 pairs={pairDefs.Count} frames={nF} bodyPen={bodyPenFrames}/{nF} clothPen={clothPenFrames}/{nF} rootExempt={ropt.EnableRootExempt} clothCloth={ropt.EnableClothCloth} threads={maxThreads} elapsedMs={sw.ElapsedMilliseconds} -> {binPath}");
    }
}
// [Gemini-Web]
// [Antigravity]
