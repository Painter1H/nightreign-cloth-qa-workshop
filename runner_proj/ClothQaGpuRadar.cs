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
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// Stage 2 (v3.5.0): Native OpenCL GPU Dual-Track Uniform-Grid Cloth Clipping Radar.
// Architecture (Chunked 2-Kernel Pipeline, zero PCIe vertex readback):
//   - Kernel 2a (gpu_op3_skin_disp): 1 WG = 1 (evalFrame, cand), loads simPos into on-chip __local SRAM,
//     skins ONLY active non-exempt OP[3] display vertices (skips OP[5] & RootExemptTris), outputs root-removed dispVerts.
//   - Kernel 2b (gpu_radar_grid_wg): 1 WG = 1 (evalFrame, cand) with evalFrame outer -> all 84 SMs share the SAME
//     ~0.5 MB per-frame bgVerts + CSR Uniform Grid stays resident in GPU L2 cache!
//   - Supports compile-time macro USE_FP64_NARROW for apples-to-apples fp32 vs fp64 vs CPU-16T BVH benchmarking.
// [Gemini-Web]
public static class ClothQaGpuRadar {

    #region Blittable GPU Structs (Exact 16-Byte Aligned)

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuInt4 {
        public int X, Y, Z, W;
        public GpuInt4(int x, int y, int z, int w = 0) { X = x; Y = y; Z = z; W = w; }
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuOp3Vert {
        public float L0x, L0y, L0z, W0;
        public float L1x, L1y, L1z, W1;
        public float L2x, L2y, L2z, W2;
        public int T0, T1, T2, Pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuGridHeader {
        public float MinX, MinY, MinZ, InvCellX;
        public float MaxX, MaxY, MaxZ, InvCellY;
        public float InvCellZ;
        public int Nx, Ny, Nz;
        public int CellBaseOffset, TriCount, Pad0, Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuFrameRadarOut {
        public int BodyHits, ClothHits, SelfHits, DispCreaseEdges;
        public int DispDihedralTotal, DispExtStretchCnt, DispEdgeTotal, HitOverflow;
        public float BodyAreaCm2, BodyCoarseCm2, ClothAreaCm2, ClothCoarseCm2;
        public float SelfAreaCm2, DispStretchMax, DispZoneMinRatio, PadF0;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuHitRecord {
        public int TriIdx;
        public uint Meta; // (side << 28) | (track << 24) | pairId
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuDispEdge {
        public int A, B;
        public float InvRestLen, Pad;
    }

    #endregion

    #region OpenCL C Kernel Source (OP[3] Skinning + Dual-Track CSR Uniform Grid Radar, fp32 / fp64 macro)

    internal const string RadarKernelSource = @"
#pragma OPENCL FP_CONTRACT OFF
#ifdef USE_FP64_NARROW
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

typedef struct __attribute__((aligned(16))) {
    float r00, r01, r02, tx;
    float r10, r11, r12, ty;
    float r20, r21, r22, tz;
} Mat34;

typedef struct __attribute__((aligned(16))) {
    float l0x, l0y, l0z, w0;
    float l1x, l1y, l1z, w1;
    float l2x, l2y, l2z, w2;
    int t0, t1, t2, pad;
} Op3Vert;

typedef struct __attribute__((aligned(16))) {
    float minX, minY, minZ, invCellX;
    float maxX, maxY, maxZ, invCellY;
    float invCellZ;
    int nx, ny, nz;
    int cellBaseOffset, triCount, pad0, pad1;
} GridHeader;

typedef struct __attribute__((aligned(16))) {
    int bodyHits, clothHits, selfHits, dispCreaseEdges;
    int dispDihedralTotal, dispExtStretchCnt, dispEdgeTotal, hitOverflow;
    float bodyAreaCm2, bodyCoarseCm2, clothAreaCm2, clothCoarseCm2;
    float selfAreaCm2, dispStretchMax, dispZoneMinRatio, padF0;
} FrameRadarOut;

typedef struct {
    int triIdx;
    uint meta;
} HitRecord;

typedef struct __attribute__((aligned(16))) {
    int a, b, c, d;
    float restAngleDeg, flipSign, pad0, pad1;
} DispDihedralEdge;

typedef struct __attribute__((aligned(16))) {
    int a, b;
    float invRestLen, pad;
} DispEdgeItem;

typedef struct __attribute__((aligned(16))) {
    int a, b, c, zone;
} DispZoneTri;

typedef struct __attribute__((aligned(16))) {
    float ax, ay, az, radA;
    float bx, by, bz, radB;
} CandColGeom;

inline void quat_to_mat3_r(float4 q, float* m) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, wz = q.z * q.w, xz = q.z * q.x;
    float wy = q.y * q.w, yz = q.y * q.z, wx = q.x * q.w;
    m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy + wz);        m[2] = 2.0f * (xz - wy);
    m[3] = 2.0f * (xy - wz);        m[4] = 1.0f - 2.0f * (zz + xx); m[5] = 2.0f * (yz + wx);
    m[6] = 2.0f * (xz + wy);        m[7] = 2.0f * (yz - wx);        m[8] = 1.0f - 2.0f * (yy + xx);
}

inline float3 rot_m3_xform_r(float3 v, const float* m, float3 t) {
    return (float3)(
        ((v.x*m[0] + v.y*m[3]) + v.z*m[6]) + t.x,
        ((v.x*m[1] + v.y*m[4]) + v.z*m[7]) + t.y,
        ((v.x*m[2] + v.y*m[5]) + v.z*m[8]) + t.z
    );
}

inline float3 m34_xform_pt(float3 v, Mat34 M) {
    return (float3)(
        ((v.x*M.r00 + v.y*M.r10) + v.z*M.r20) + M.tx,
        ((v.x*M.r01 + v.y*M.r11) + v.z*M.r21) + M.ty,
        ((v.x*M.r02 + v.y*M.r12) + v.z*M.r22) + M.tz
    );
}

inline float3 ld3_loc(__local const float* p, int i, int cap) {
    return (float3)(p[i], p[cap + i], p[2 * cap + i]);
}

inline void st3_loc(__local float* p, int i, int cap, float3 v) {
    p[i] = v.x; p[cap + i] = v.y; p[2 * cap + i] = v.z;
}

inline float3 xform_by_sim_tri(__local const float* lSimPos, int numP, int4 st, float3 loc, int ignoreNormScale) {
    float3 p0 = ld3_loc(lSimPos, st.x, numP);
    float3 p1 = ld3_loc(lSimPos, st.y, numP);
    float3 p2 = ld3_loc(lSimPos, st.z, numP);
    float3 cen = (p0 + p1 + p2) * (1.0f / 3.0f);
    float3 r0 = p0 - cen;
    float3 r1 = p1 - cen;
    float3 r2 = cross(r0, r1);
    float r2LenSq = (r2.x*r2.x + r2.y*r2.y) + r2.z*r2.z;
    if (r2LenSq < 1e-10f) {
        r2 = (ignoreNormScale != 0) ? (float3)(0.0f, 0.0f, 1.0f) : (float3)(0.0f, 0.0f, 1e-4f);
    } else if (ignoreNormScale != 0) {
        r2 /= sqrt(r2LenSq);
    }
    return ((loc.x * r0 + loc.y * r1) + loc.z * r2) + cen;
}

// Kernel 2a: Skin ALL display vertices (OP[3] from lSimPos + OP[5] from precomputed per-frame buffer)
// into root-removed model space with original FLVER vertex indexing (supports radar, disp_crease, M2 export & M3 depth!).
// Workgroup layout: wgId = ef * chunkCands + localCid (evalFrame outer for L2 locality in Kernel 2b!)
__kernel void gpu_op3_skin_disp(
    int chunkCands, int nEvalFrames, int numP, int nDispV, int nOp5V, int ignoreNormScale, int candOffset,
    __global const int4* simTris,
    __global const Op3Vert* op3Verts,
    __global const int* evalToUnionFrame,  // [nEvalFrames] -> union frame index ufr
    __global const Mat34* unionInvRoot,    // [nUnionFrames]
    __global const float4* op5FrameVerts,  // [nUnionFrames * max(1, nOp5V)] root-removed model space
    __global const float4* simPosIn,       // [(candOffset + chunkCands) * nEvalFrames * numP]
    __global float4* dispVertsOut,         // [nEvalFrames * chunkCands * nDispV]
    __local float* lSimPos                 // [3 * numP]
) {
    int wgId = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    int totalCF = chunkCands * nEvalFrames;
    if (wgId >= totalCF) return;

    int ef = wgId / chunkCands;
    int localCid = wgId - ef * chunkCands;
    int ufr = evalToUnionFrame[ef];

    long simBase = ((long)(candOffset + localCid) * (long)nEvalFrames + (long)ef) * (long)numP;
    for (int i = lid; i < numP; i += wgSize) {
        st3_loc(lSimPos, i, numP, simPosIn[simBase + i].xyz);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    Mat34 invR = unionInvRoot[ufr];
    long dispBase = (long)wgId * (long)nDispV;
    long op5Base = (long)ufr * (long)(nOp5V > 0 ? nOp5V : 1);

    for (int v = lid; v < nDispV; v += wgSize) {
        Op3Vert mv = op3Verts[v];
        float3 q;
        if (mv.t0 >= 0) {
            float3 r = xform_by_sim_tri(lSimPos, numP, simTris[mv.t0], (float3)(mv.l0x, mv.l0y, mv.l0z), ignoreNormScale) * mv.w0;
            if (mv.w1 > 0.0f) {
                r += xform_by_sim_tri(lSimPos, numP, simTris[mv.t1], (float3)(mv.l1x, mv.l1y, mv.l1z), ignoreNormScale) * mv.w1;
            }
            if (mv.w2 > 0.0f) {
                r += xform_by_sim_tri(lSimPos, numP, simTris[mv.t2], (float3)(mv.l2x, mv.l2y, mv.l2z), ignoreNormScale) * mv.w2;
            }
            q = m34_xform_pt(r, invR);
        } else if (mv.t0 <= -2 && nOp5V > 0) {
            int op5Slot = (-mv.t0) - 2;
            q = op5FrameVerts[op5Base + op5Slot].xyz;
        } else {
            q = m34_xform_pt((float3)(mv.l0x, mv.l0y, mv.l0z), invR);
        }
        dispVertsOut[dispBase + v] = (float4)(q.x, q.y, q.z, 0.0f);
    }
}

#ifdef USE_FP64_NARROW
inline int seg_tri_strict(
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
    if (fabs(det) < 1e-13) return 0;

    double invDet = 1.0 / det;
    double sx = px - v0x, sy = py - v0y, sz = pz - v0z;
    double u = (sx * pvx + sy * pvy + sz * pvz) * invDet;
    if (u <= 1e-7 || u >= 1.0 - 1e-7) return 0;

    double qvx = sy * e1z - sz * e1y;
    double qvy = sz * e1x - sx * e1z;
    double qvz = sx * e1y - sy * e1x;
    double v = (dx * qvx + dy * qvy + dz * qvz) * invDet;
    if (v <= 1e-7 || u + v >= 1.0 - 1e-7) return 0;

    double t = (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
    return (t > 1e-7 && t < 1.0 - 1e-7) ? 1 : 0;
}

inline int tri_tri_strict(float3 a0, float3 a1, float3 a2, float3 b0, float3 b1, float3 b2) {
    double a0x = (double)a0.x, a0y = (double)a0.y, a0z = (double)a0.z;
    double a1x = (double)a1.x, a1y = (double)a1.y, a1z = (double)a1.z;
    double a2x = (double)a2.x, a2y = (double)a2.y, a2z = (double)a2.z;
    double b0x = (double)b0.x, b0y = (double)b0.y, b0z = (double)b0.z;
    double b1x = (double)b1.x, b1y = (double)b1.y, b1z = (double)b1.z;
    double b2x = (double)b2.x, b2y = (double)b2.y, b2z = (double)b2.z;
    return seg_tri_strict(a0x, a0y, a0z, a1x, a1y, a1z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
        || seg_tri_strict(a1x, a1y, a1z, a2x, a2y, a2z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
        || seg_tri_strict(a2x, a2y, a2z, a0x, a0y, a0z, b0x, b0y, b0z, b1x, b1y, b1z, b2x, b2y, b2z)
        || seg_tri_strict(b0x, b0y, b0z, b1x, b1y, b1z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)
        || seg_tri_strict(b1x, b1y, b1z, b2x, b2y, b2z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z)
        || seg_tri_strict(b2x, b2y, b2z, b0x, b0y, b0z, a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z);
}
#else
inline int seg_tri_strict_f(float3 p, float3 q, float3 v0, float3 v1, float3 v2) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 d = q - p;
    float3 pv = cross(d, e2);
    float det = dot(e1, pv);
    if (fabs(det) < 1e-10f) return 0;

    float invDet = 1.0f / det;
    float3 s = p - v0;
    float u = dot(s, pv) * invDet;
    if (u <= 1e-5f || u >= 1.0f - 1e-5f) return 0;

    float3 qv = cross(s, e1);
    float v = dot(d, qv) * invDet;
    if (v <= 1e-5f || u + v >= 1.0f - 1e-5f) return 0;

    float t = dot(e2, qv) * invDet;
    return (t > 1e-5f && t < 1.0f - 1e-5f) ? 1 : 0;
}

inline int tri_tri_strict(float3 a0, float3 a1, float3 a2, float3 b0, float3 b1, float3 b2) {
    return seg_tri_strict_f(a0, a1, b0, b1, b2)
        || seg_tri_strict_f(a1, a2, b0, b1, b2)
        || seg_tri_strict_f(a2, a0, b0, b1, b2)
        || seg_tri_strict_f(b0, b1, a0, a1, a2)
        || seg_tri_strict_f(b1, b2, a0, a1, a2)
        || seg_tri_strict_f(b2, b0, a0, a1, a2);
}
#endif

inline float coarse_vis_weight(float3 cen, float3 pelvis) {
    float dx = cen.x - pelvis.x;
    float dy = cen.y - pelvis.y;
    float dz = cen.z - pelvis.z;
    float rXZ = sqrt(dx * dx + dz * dz);
    if (dy < -0.12f && rXZ < 0.12f) return 0.20f;
    float dirW = 1.0f;
    if (rXZ > 1e-4f) {
        float cosFB = fabs(dz) / rXZ;
        dirW = 0.75f + 0.25f * cosFB;
    }
    if (dy >= -0.05f && dz < 0.05f) dirW *= 1.15f;
    return dirW;
}

inline int test_tri_against_grid(
    float3 a0, float3 a1, float3 a2,
    float aMinX, float aMinY, float aMinZ, float aMaxX, float aMaxY, float aMaxZ,
    GridHeader hdr,
    __global const int* cellOffsets,
    __global const int* cellTriIdx,
    __global const int4* bgTris,
    __global const float4* bgVerts,
    long bgVertFrameBase)
{
    if (hdr.triCount <= 0) return 0;
    const float qPad = 2e-5f;
    float qMinX = aMinX - qPad, qMinY = aMinY - qPad, qMinZ = aMinZ - qPad;
    float qMaxX = aMaxX + qPad, qMaxY = aMaxY + qPad, qMaxZ = aMaxZ + qPad;
    if (!(qMaxX >= hdr.minX && qMinX <= hdr.maxX && qMaxY >= hdr.minY && qMinY <= hdr.maxY && qMaxZ >= hdr.minZ && qMinZ <= hdr.maxZ)) {
        return 0;
    }
    int ix0 = clamp((int)floor((qMinX - hdr.minX) * hdr.invCellX), 0, hdr.nx - 1);
    int ix1 = clamp((int)floor((qMaxX - hdr.minX) * hdr.invCellX), 0, hdr.nx - 1);
    int iy0 = clamp((int)floor((qMinY - hdr.minY) * hdr.invCellY), 0, hdr.ny - 1);
    int iy1 = clamp((int)floor((qMaxY - hdr.minY) * hdr.invCellY), 0, hdr.ny - 1);
    int iz0 = clamp((int)floor((qMinZ - hdr.minZ) * hdr.invCellZ), 0, hdr.nz - 1);
    int iz1 = clamp((int)floor((qMaxZ - hdr.minZ) * hdr.invCellZ), 0, hdr.nz - 1);

    const float pad = 1e-5f;
    float pMinX = aMinX - pad, pMinY = aMinY - pad, pMinZ = aMinZ - pad;
    float pMaxX = aMaxX + pad, pMaxY = aMaxY + pad, pMaxZ = aMaxZ + pad;

    int strideZ = hdr.nx * hdr.ny;
    int cBase = hdr.cellBaseOffset;

    for (int iz = iz0; iz <= iz1; iz++) {
        int zOff = iz * strideZ;
        for (int iy = iy0; iy <= iy1; iy++) {
            int yzOff = zOff + iy * hdr.nx;
            for (int ix = ix0; ix <= ix1; ix++) {
                int cell = cBase + yzOff + ix;
                int s = cellOffsets[cell];
                int e = cellOffsets[cell + 1];
                for (int k = s; k < e; k++) {
                    int ti = cellTriIdx[k];
                    int4 bi = bgTris[ti];
                    float3 b0 = bgVerts[bgVertFrameBase + bi.x].xyz;
                    float3 b1 = bgVerts[bgVertFrameBase + bi.y].xyz;
                    float3 b2 = bgVerts[bgVertFrameBase + bi.z].xyz;
                    float bMinX = fmin(b0.x, fmin(b1.x, b2.x)) - pad;
                    float bMaxX = fmax(b0.x, fmax(b1.x, b2.x)) + pad;
                    if (pMinX > bMaxX || pMaxX < bMinX) continue;
                    float bMinY = fmin(b0.y, fmin(b1.y, b2.y)) - pad;
                    float bMaxY = fmax(b0.y, fmax(b1.y, b2.y)) + pad;
                    if (pMinY > bMaxY || pMaxY < bMinY) continue;
                    float bMinZ = fmin(b0.z, fmin(b1.z, b2.z)) - pad;
                    float bMaxZ = fmax(b0.z, fmax(b1.z, b2.z)) + pad;
                    if (pMinZ > bMaxZ || pMaxZ < bMinZ) continue;

                    if (tri_tri_strict(a0, a1, a2, b0, b1, b2) != 0) {
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

inline int v3_finite(float3 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

inline uint test_tri_against_grid_collect(
    float3 a0, float3 a1, float3 a2,
    float aMinX, float aMinY, float aMinZ, float aMaxX, float aMaxY, float aMaxZ,
    GridHeader hdr,
    __global const int* cellOffsets,
    __global const int* cellTriIdx,
    __global const int4* bgTris,
    __global const float4* bgVerts,
    long bgVertFrameBase,
    uint sideCode, uint trackCode, int isBgCloth,
    int maxHitsPerFrame, long hitBase,
    __global HitRecord* outHitRecords,
    __local uint* lHitCnt)
{
    if (hdr.triCount <= 0) return 0u;
    const float qPad = 2e-5f;
    float qMinX = aMinX - qPad, qMinY = aMinY - qPad, qMinZ = aMinZ - qPad;
    float qMaxX = aMaxX + qPad, qMaxY = aMaxY + qPad, qMaxZ = aMaxZ + qPad;
    if (!(qMaxX >= hdr.minX && qMinX <= hdr.maxX && qMaxY >= hdr.minY && qMinY <= hdr.maxY && qMaxZ >= hdr.minZ && qMinZ <= hdr.maxZ)) {
        return 0u;
    }
    int ix0 = clamp((int)floor((qMinX - hdr.minX) * hdr.invCellX), 0, hdr.nx - 1);
    int ix1 = clamp((int)floor((qMaxX - hdr.minX) * hdr.invCellX), 0, hdr.nx - 1);
    int iy0 = clamp((int)floor((qMinY - hdr.minY) * hdr.invCellY), 0, hdr.ny - 1);
    int iy1 = clamp((int)floor((qMaxY - hdr.minY) * hdr.invCellY), 0, hdr.ny - 1);
    int iz0 = clamp((int)floor((qMinZ - hdr.minZ) * hdr.invCellZ), 0, hdr.nz - 1);
    int iz1 = clamp((int)floor((qMaxZ - hdr.minZ) * hdr.invCellZ), 0, hdr.nz - 1);

    const float pad = 1e-5f;
    float pMinX = aMinX - pad, pMinY = aMinY - pad, pMinZ = aMinZ - pad;
    float pMaxX = aMaxX + pad, pMaxY = aMaxY + pad, pMaxZ = aMaxZ + pad;

    int strideZ = hdr.nx * hdr.ny;
    int cBase = hdr.cellBaseOffset;
    uint pairMask = 0u;
    int last0 = -1, last1 = -1, last2 = -1, last3 = -1;

    for (int iz = iz0; iz <= iz1; iz++) {
        int zOff = iz * strideZ;
        for (int iy = iy0; iy <= iy1; iy++) {
            int yzOff = zOff + iy * hdr.nx;
            for (int ix = ix0; ix <= ix1; ix++) {
                int cell = cBase + yzOff + ix;
                int s = cellOffsets[cell];
                int e = cellOffsets[cell + 1];
                for (int k = s; k < e; k++) {
                    int ti = cellTriIdx[k];
                    if (ti == last0 || ti == last1 || ti == last2 || ti == last3) continue;
                    int4 bi = bgTris[ti];
                    float3 b0 = bgVerts[bgVertFrameBase + bi.x].xyz;
                    float3 b1 = bgVerts[bgVertFrameBase + bi.y].xyz;
                    float3 b2 = bgVerts[bgVertFrameBase + bi.z].xyz;
                    float bMinX = fmin(b0.x, fmin(b1.x, b2.x)) - pad;
                    float bMaxX = fmax(b0.x, fmax(b1.x, b2.x)) + pad;
                    if (pMinX > bMaxX || pMaxX < bMinX) continue;
                    float bMinY = fmin(b0.y, fmin(b1.y, b2.y)) - pad;
                    float bMaxY = fmax(b0.y, fmax(b1.y, b2.y)) + pad;
                    if (pMinY > bMaxY || pMaxY < bMinY) continue;
                    float bMinZ = fmin(b0.z, fmin(b1.z, b2.z)) - pad;
                    float bMaxZ = fmax(b0.z, fmax(b1.z, b2.z)) + pad;
                    if (pMinZ > bMaxZ || pMaxZ < bMinZ) continue;

                    if (tri_tri_strict(a0, a1, a2, b0, b1, b2) != 0) {
                        last3 = last2; last2 = last1; last1 = last0; last0 = ti;
                        uint pid = isBgCloth != 0 ? (uint)(bi.w & 31) : 0u;
                        pairMask |= (1u << pid);
                        uint pos = atomic_inc(&lHitCnt[0]);
                        if ((int)pos < maxHitsPerFrame) {
                            HitRecord rec;
                            rec.triIdx = ti;
                            rec.meta = (sideCode << 28) | (trackCode << 24) | pid;
                            outHitRecords[hitBase + (long)pos] = rec;
                        }
                    }
                }
            }
        }
    }
    return pairMask;
}

// Kernel 2b: Dual-Track Uniform Grid Radar + Optional DispOut Crease/Stretch/Zone + Body Blame + Compact Hit Buffer.
// 1 WG (128 threads) = 1 (evalFrame, localCid), with evalFrame outer for 64 MB L2 cache sharing!
__kernel void gpu_radar_grid_wg(
    /* 0..6   */ int chunkCands, int nEvalFrames, int nDispV, int nActiveT, int nBodyVerts, int nBgClothVerts, int hasBgCloth,
    /* 7..13  */ int candOffset, int enableDispMetrics, int emitHitIndices, int maxHitsPerFrame, int enableBodyBlame, int nCol, int colCap,
    /* 14..18 */ int nDispDihedral, int nDispEdges, int nDispZoneTris, __global const int* evalToUnionFrame, __global const int* evalDispMetricFlags,
    /* 19..21 */ __global const int4* activeTris, __global const float4* dispVertsIn, __global const float4* unionPelvis,
    /* 22..26 */ __global const GridHeader* bodyHdrs, __global const int* bodyCellOffsets, __global const int* bodyCellTriIdx, __global const int4* bodyTris, __global const float4* bodyVerts,
    /* 27..31 */ __global const GridHeader* clothHdrs, __global const int* clothCellOffsets, __global const int* clothCellTriIdx, __global const int4* clothTris, __global const float4* clothVerts,
    /* 32..35 */ __global const DispDihedralEdge* dispDihedralEdges, __global const DispEdgeItem* dispVisualEdges, __global const DispZoneTri* dispZoneTris, __global const float* dispZoneRestArea,
    /* 36..41 */ __global const CandColGeom* candColGeom, __global const int* colEnabled, __global const float4* unionColGoalPos, __global const float4* unionColGoalRot, __global const Mat34* unionInvRoot, __global uint* outCandColBodyBlame,
    /* 42..45 */ __global HitRecord* outHitRecords, __global uint* outHitCounts, __global FrameRadarOut* outRadar, __local float* lmem
) {
    int wgId = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    int totalCF = chunkCands * nEvalFrames;
    if (wgId >= totalCF) return;

    int ef = wgId / chunkCands;
    int localCid = wgId - ef * chunkCands;
    int globalCid = candOffset + localCid;
    int ufr = evalToUnionFrame[ef];
    int mFlags = evalDispMetricFlags[ef];
    int runDispM = (enableDispMetrics != 0 && (mFlags & 1) != 0) ? 1 : 0;
    int isNonIdle = (mFlags & 2) != 0 ? 1 : 0;
    int stepW = (mFlags >> 16);
    if (stepW <= 0) stepW = 1;

    // Partition tiny __local buffer (~1.5 KB)
    __local float* lRed = lmem;
    __local float* lColA = lRed + wgSize;
    __local float* lColB = lColA + 3 * colCap;
    __local float* lColRadA = lColB + 3 * colCap;
    __local float* lColRadB = lColRadA + colCap;
    __local uint* lHitCnt = (__local uint*)(lColRadB + colCap);

    if (lid == 0) { lHitCnt[0] = 0u; }

    int doBlame = (enableBodyBlame != 0 && isNonIdle != 0 && nCol > 0) ? 1 : 0;
    if (doBlame != 0) {
        Mat34 invR = unionInvRoot[ufr];
        long cBase = (long)ufr * (long)colCap;
        long gBase = (long)globalCid * (long)colCap;
        for (int ci = lid; ci < nCol; ci += wgSize) {
            CandColGeom cg = candColGeom[gBase + ci];
            float3 gPos = unionColGoalPos[cBase + ci].xyz;
            float4 gRot = unionColGoalRot[cBase + ci];
            float rm[9];
            quat_to_mat3_r(gRot, rm);
            float3 wA = rot_m3_xform_r((float3)(cg.ax, cg.ay, cg.az), rm, gPos);
            float3 wB = rot_m3_xform_r((float3)(cg.bx, cg.by, cg.bz), rm, gPos);
            float3 mA = m34_xform_pt(wA, invR);
            float3 mB = m34_xform_pt(wB, invR);
            st3_loc(lColA, ci, colCap, mA);
            st3_loc(lColB, ci, colCap, mB);
            lColRadA[ci] = cg.radA;
            lColRadB[ci] = cg.radB;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    long dispBase = (long)wgId * (long)nDispV;
    float3 pelvis = unionPelvis[ufr].xyz;

    GridHeader bHdr = bodyHdrs[ufr];
    long bodyVBase = (long)ufr * (long)nBodyVerts;
    GridHeader cHdr;
    long clothVBase = 0;
    if (hasBgCloth != 0) {
        cHdr = clothHdrs[ufr];
        clothVBase = (long)ufr * (long)nBgClothVerts;
    }

    long hitBase = (long)wgId * (long)maxHitsPerFrame;
    int tBHits = 0, tCHits = 0;
    float tBArea = 0.0f, tBCoarse = 0.0f;
    float tCArea = 0.0f, tCCoarse = 0.0f;

    for (int t = lid; t < nActiveT; t += wgSize) {
        int4 ai = activeTris[t];
        float3 a0 = dispVertsIn[dispBase + ai.x].xyz;
        float3 a1 = dispVertsIn[dispBase + ai.y].xyz;
        float3 a2 = dispVertsIn[dispBase + ai.z].xyz;

        float aMinX = fmin(a0.x, fmin(a1.x, a2.x));
        float aMaxX = fmax(a0.x, fmax(a1.x, a2.x));
        float aMinY = fmin(a0.y, fmin(a1.y, a2.y));
        float aMaxY = fmax(a0.y, fmax(a1.y, a2.y));
        float aMinZ = fmin(a0.z, fmin(a1.z, a2.z));
        float aMaxZ = fmax(a0.z, fmax(a1.z, a2.z));

        int hitB = 0;
        int hitC = 0;
        if (emitHitIndices != 0) {
            uint bMask = test_tri_against_grid_collect(
                a0, a1, a2, aMinX, aMinY, aMinZ, aMaxX, aMaxY, aMaxZ,
                bHdr, bodyCellOffsets, bodyCellTriIdx, bodyTris, bodyVerts, bodyVBase,
                1u, 0u, 0, maxHitsPerFrame, hitBase, outHitRecords, lHitCnt);
            if (bMask != 0u) {
                hitB = 1;
                uint pos = atomic_inc(&lHitCnt[0]);
                if ((int)pos < maxHitsPerFrame) {
                    HitRecord rec;
                    rec.triIdx = ai.w;
                    rec.meta = (0u << 28) | (0u << 24) | 0u;
                    outHitRecords[hitBase + (long)pos] = rec;
                }
            }
            if (hasBgCloth != 0 && cHdr.triCount > 0) {
                uint cMask = test_tri_against_grid_collect(
                    a0, a1, a2, aMinX, aMinY, aMinZ, aMaxX, aMaxY, aMaxZ,
                    cHdr, clothCellOffsets, clothCellTriIdx, clothTris, clothVerts, clothVBase,
                    2u, 1u, 1, maxHitsPerFrame, hitBase, outHitRecords, lHitCnt);
                if (cMask != 0u) {
                    hitC = 1;
                    for (uint pid = 1u; pid < 32u; pid++) {
                        if ((cMask & (1u << pid)) != 0u) {
                            uint pos = atomic_inc(&lHitCnt[0]);
                            if ((int)pos < maxHitsPerFrame) {
                                HitRecord rec;
                                rec.triIdx = ai.w;
                                rec.meta = (0u << 28) | (1u << 24) | pid;
                                outHitRecords[hitBase + (long)pos] = rec;
                            }
                        }
                    }
                }
            }
        } else {
            hitB = test_tri_against_grid(
                a0, a1, a2, aMinX, aMinY, aMinZ, aMaxX, aMaxY, aMaxZ,
                bHdr, bodyCellOffsets, bodyCellTriIdx, bodyTris, bodyVerts, bodyVBase);
            if (hasBgCloth != 0 && cHdr.triCount > 0) {
                hitC = test_tri_against_grid(
                    a0, a1, a2, aMinX, aMinY, aMinZ, aMaxX, aMaxY, aMaxZ,
                    cHdr, clothCellOffsets, clothCellTriIdx, clothTris, clothVerts, clothVBase);
            }
        }

        if (hitB != 0 || hitC != 0) {
            float3 u = a1 - a0;
            float3 v = a2 - a0;
            float3 cr = cross(u, v);
            float areaCm2 = 0.5f * sqrt((cr.x*cr.x + cr.y*cr.y) + cr.z*cr.z) * 1e4f;
            float3 cen = (a0 + a1 + a2) * (1.0f / 3.0f);
            float cw = coarse_vis_weight(cen, pelvis);
            if (hitB != 0) {
                tBHits++;
                tBArea += areaCm2;
                tBCoarse += areaCm2 * cw;
                if (doBlame != 0) {
                    int nearCi = -1;
                    float bestSd = 1e9f;
                    for (int ci = 0; ci < nCol; ci++) {
                        if (colEnabled[ci] == 0) continue;
                        float3 ca = ld3_loc(lColA, ci, colCap);
                        float3 cb = ld3_loc(lColB, ci, colCap);
                        float3 ab = cb - ca;
                        float l2 = dot(ab, ab);
                        float tt = l2 > 1e-8f ? clamp(dot(cen - ca, ab) / l2, 0.0f, 1.0f) : 0.0f;
                        float3 clPt = ca + ab * tt;
                        float r = lColRadA[ci] + (lColRadB[ci] - lColRadA[ci]) * tt;
                        float sd = length(cen - clPt) - r;
                        if (sd < bestSd) { bestSd = sd; nearCi = ci; }
                    }
                    if (nearCi >= 0 && isfinite(areaCm2) && areaCm2 > 0.0f) {
                        float scaled = fmin(areaCm2 * (float)stepW * 100.0f, 1.0e7f);
                        uint addQ = (uint)(scaled + 0.5f);
                        if (addQ > 0u) atomic_add(&outCandColBodyBlame[(long)globalCid * (long)colCap + (long)nearCi], addQ);
                    }
                }
            }
            if (hitC != 0) {
                tCHits++;
                tCArea += areaCm2;
                tCCoarse += areaCm2 * cw;
            }
        }
    }

    // Optional render-mesh DispOut hard crease, extreme stretch & zone area retention (exact CPU parity!)
    int tDispCr = 0, tDispDehTot = 0, tDispExtStr = 0, tDispEdgeTot = 0;
    float tDispStrMax = 1.0f;
    float dispZoneMin = 10.0f;

    if (runDispM != 0) {
        for (int di = lid; di < nDispDihedral; di += wgSize) {
            DispDihedralEdge de = dispDihedralEdges[di];
            float3 pA = dispVertsIn[dispBase + de.a].xyz;
            float3 pB = dispVertsIn[dispBase + de.b].xyz;
            float3 pC = dispVertsIn[dispBase + de.c].xyz;
            float3 pD = dispVertsIn[dispBase + de.d].xyz;
            float3 n1 = cross(pB - pA, pC - pA);
            float3 n2 = cross(pA - pB, pD - pB);
            float l1 = length(n1), l2 = length(n2);
            if (l1 < 1e-7f || l2 < 1e-7f) continue;
            float dotv = clamp((dot(n1, n2) / (l1 * l2)) * de.flipSign, -1.0f, 1.0f);
            float deg = acos(dotv) * 57.2957795f;
            float delta = fabs(deg - de.restAngleDeg);
            tDispDehTot++;
            if ((deg > 115.0f && delta > 55.0f) || (deg > 140.0f && delta > 30.0f)) {
                tDispCr++;
            }
        }
        for (int ei = lid; ei < nDispEdges; ei += wgSize) {
            DispEdgeItem de = dispVisualEdges[ei];
            float3 pA = dispVertsIn[dispBase + de.a].xyz;
            float3 pB = dispVertsIn[dispBase + de.b].xyz;
            float ratio = length(pA - pB) * de.invRestLen;
            tDispEdgeTot++;
            if (ratio > tDispStrMax) tDispStrMax = ratio;
            if (ratio > 1.80f) tDispExtStr++;
        }
        if (nDispZoneTris > 0) {
            float za0 = 0.0f, za1 = 0.0f, za2 = 0.0f, za3 = 0.0f;
            for (int ti = lid; ti < nDispZoneTris; ti += wgSize) {
                DispZoneTri zt = dispZoneTris[ti];
                float3 pA = dispVertsIn[dispBase + zt.a].xyz;
                float3 pB = dispVertsIn[dispBase + zt.b].xyz;
                float3 pC = dispVertsIn[dispBase + zt.c].xyz;
                float ar = 0.5f * length(cross(pB - pA, pC - pA));
                if (zt.zone == 0) za0 += ar;
                else if (zt.zone == 1) za1 += ar;
                else if (zt.zone == 2) za2 += ar;
                else za3 += ar;
            }
            float zLoc[4] = { za0, za1, za2, za3 };
            for (int z = 0; z < 4; z++) {
                float ra = dispZoneRestArea[z];
                if (ra <= 1e-6f) continue;
                lRed[lid] = zLoc[z];
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
                float zr = lRed[0] / ra;
                if (zr < dispZoneMin) dispZoneMin = zr;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    // Workgroup reductions
    float rBH, rBA, rBC, rCH, rCA, rCC;
    lRed[lid] = (float)tBHits; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rBH = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tBArea; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rBA = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tBCoarse; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rBC = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tCHits; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rCH = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tCArea; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rCA = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tCCoarse; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rCC = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    float rDCr = 0.0f, rDDeh = 0.0f, rDExt = 0.0f, rDEdg = 0.0f, rDStrMax = 1.0f;
    if (runDispM != 0) {
        lRed[lid] = (float)tDispCr; barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
        rDCr = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

        lRed[lid] = (float)tDispDehTot; barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
        rDDeh = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

        lRed[lid] = (float)tDispExtStr; barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
        rDExt = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

        lRed[lid] = (float)tDispEdgeTot; barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
        rDEdg = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

        lRed[lid] = tDispStrMax; barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
        rDStrMax = lRed[0];
    }

    if (lid == 0) {
        uint cnt = lHitCnt[0];
        int hitOvf = (emitHitIndices != 0 && cnt > (uint)maxHitsPerFrame) ? 1 : 0;
        FrameRadarOut o;
        o.bodyHits = (int)(rBH + 0.5f);
        o.clothHits = (int)(rCH + 0.5f);
        o.selfHits = 0;
        o.dispCreaseEdges = (int)(rDCr + 0.5f);
        o.dispDihedralTotal = (int)(rDDeh + 0.5f);
        o.dispExtStretchCnt = (int)(rDExt + 0.5f);
        o.dispEdgeTotal = (int)(rDEdg + 0.5f);
        o.hitOverflow = hitOvf;
        o.bodyAreaCm2 = rBA;
        o.bodyCoarseCm2 = rBC;
        o.clothAreaCm2 = rCA;
        o.clothCoarseCm2 = rCC;
        o.selfAreaCm2 = 0.0f;
        o.dispStretchMax = rDStrMax;
        o.dispZoneMinRatio = (runDispM != 0 && dispZoneMin < 9.0f) ? dispZoneMin : -1.0f;
        o.padF0 = 0.0f;
        outRadar[wgId] = o;
        if (emitHitIndices != 0) {
            outHitCounts[wgId] = (int)cnt < maxHitsPerFrame ? cnt : (uint)maxHitsPerFrame;
        }
    }
}

// Kernel 2c: Track C Same-Domain Cloth Self-Intersection (v3.8).
// Uses single-array 16x16x16 (4096-cell) in-place CSR grid in __local (~18 KB total!) + chunked VRAM scratch.
// Skips any pair sharing a bind-pose welded vertex (0.5mm tolerance, zero UV-seam false positives). [Antigravity]
__kernel void gpu_self_radar_wg(
    int subStart, int subCount, int nDispV, int nActiveT, int maxEntriesPerSlot,
    __global const int4* activeTris,
    __global const int4* activeTriWelds,
    __global const float4* dispVertsIn,
    __global int* selfScratchTriIdx,
    __global FrameRadarOut* outRadar,
    __local int* lmem
) {
    int slot = (int)get_group_id(0);
    if (slot >= subCount) return;
    int wgId = subStart + slot;
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    if (nActiveT < 2) return;

    // Partition __local (~18.0 KB total, works for lws=64 or 128!)
    __local int* lCellOff = lmem;                  // [4097] = 16,388 B
    __local int* lBigTris = lCellOff + 4097;       // [256]  = 1,024 B
    __local float* lRed = (__local float*)(lBigTris + 256); // [wgSize] = 512 B
    __local int* lMeta = (__local int*)(lRed + wgSize);     // [16] = 64 B ([0]=bigCnt, [1]=overflow, [2..7]=bounds bits)

    long dispBase = (long)wgId * (long)nDispV;

    // 1. Compute tight AABB of all active triangles
    float mnX = 1e9f, mnY = 1e9f, mnZ = 1e9f;
    float mxX = -1e9f, mxY = -1e9f, mxZ = -1e9f;
    for (int t = lid; t < nActiveT; t += wgSize) {
        int4 ai = activeTris[t];
        float3 p0 = dispVertsIn[dispBase + ai.x].xyz;
        float3 p1 = dispVertsIn[dispBase + ai.y].xyz;
        float3 p2 = dispVertsIn[dispBase + ai.z].xyz;
        if (!v3_finite(p0) || !v3_finite(p1) || !v3_finite(p2)) continue;
        mnX = fmin(mnX, fmin(p0.x, fmin(p1.x, p2.x)));
        mxX = fmax(mxX, fmax(p0.x, fmax(p1.x, p2.x)));
        mnY = fmin(mnY, fmin(p0.y, fmin(p1.y, p2.y)));
        mxY = fmax(mxY, fmax(p0.y, fmax(p1.y, p2.y)));
        mnZ = fmin(mnZ, fmin(p0.z, fmin(p1.z, p2.z)));
        mxZ = fmax(mxZ, fmax(p0.z, fmax(p1.z, p2.z)));
    }

    float gMinX, gMinY, gMinZ, gMaxX, gMaxY, gMaxZ;
    lRed[lid] = mnX; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmin(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMinX = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = mnY; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmin(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMinY = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = mnZ; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmin(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMinZ = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = mxX; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMaxX = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = mxY; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMaxY = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = mxZ; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    gMaxZ = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    if (gMinX > gMaxX) return;
    const float gPad = 2e-5f;
    gMinX -= gPad; gMinY -= gPad; gMinZ -= gPad;
    gMaxX += gPad; gMaxY += gPad; gMaxZ += gPad;
    float invCX = 16.0f / fmax(1e-3f, gMaxX - gMinX);
    float invCY = 16.0f / fmax(1e-3f, gMaxY - gMinY);
    float invCZ = 16.0f / fmax(1e-3f, gMaxZ - gMinZ);

    // 2. Zero 4096 cell counts
    for (int c = lid; c < 4097; c += wgSize) lCellOff[c] = 0;
    if (lid == 0) { lMeta[0] = 0; lMeta[1] = 0; }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Count cell occupancy per active triangle (overflow huge triangles into lBigTris)
    const float pad = 1e-5f;
    for (int t = lid; t < nActiveT; t += wgSize) {
        int4 ai = activeTris[t];
        float3 p0 = dispVertsIn[dispBase + ai.x].xyz;
        float3 p1 = dispVertsIn[dispBase + ai.y].xyz;
        float3 p2 = dispVertsIn[dispBase + ai.z].xyz;
        if (!v3_finite(p0) || !v3_finite(p1) || !v3_finite(p2)) continue;
        int ix0 = clamp((int)floor((fmin(p0.x, fmin(p1.x, p2.x)) - pad - gMinX) * invCX), 0, 15);
        int ix1 = clamp((int)floor((fmax(p0.x, fmax(p1.x, p2.x)) + pad - gMinX) * invCX), 0, 15);
        int iy0 = clamp((int)floor((fmin(p0.y, fmin(p1.y, p2.y)) - pad - gMinY) * invCY), 0, 15);
        int iy1 = clamp((int)floor((fmax(p0.y, fmax(p1.y, p2.y)) + pad - gMinY) * invCY), 0, 15);
        int iz0 = clamp((int)floor((fmin(p0.z, fmin(p1.z, p2.z)) - pad - gMinZ) * invCZ), 0, 15);
        int iz1 = clamp((int)floor((fmax(p0.z, fmax(p1.z, p2.z)) + pad - gMinZ) * invCZ), 0, 15);
        int span = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1);
        if (span <= 27) {
            for (int iz = iz0; iz <= iz1; iz++) {
                int zOff = iz << 8;
                for (int iy = iy0; iy <= iy1; iy++) {
                    int yzOff = zOff + (iy << 4);
                    for (int ix = ix0; ix <= ix1; ix++) {
                        atomic_inc(&lCellOff[yzOff + ix]);
                    }
                }
            }
        } else {
            int bp = atomic_inc(&lMeta[0]);
            if (bp < 256) lBigTris[bp] = t;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Parallel block prefix sum on lCellOff[0..4095] -> inclusive ends, save totalE at lCellOff[4096]
    int elemsPerT = 4096 / wgSize;
    int bStart = lid * elemsPerT;
    int bSum = 0;
    for (int i = 0; i < elemsPerT; i++) {
        bSum += lCellOff[bStart + i];
        lCellOff[bStart + i] = bSum;
    }
    ((__local int*)lRed)[lid] = bSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int acc = 0;
        for (int i = 0; i < wgSize; i++) {
            int v = ((__local int*)lRed)[i];
            ((__local int*)lRed)[i] = acc;
            acc += v;
        }
        lCellOff[4096] = acc;
        if (acc > maxEntriesPerSlot) lMeta[1] = 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int blockOff = ((__local int*)lRed)[lid];
    for (int i = 0; i < elemsPerT; i++) lCellOff[bStart + i] += blockOff;
    barrier(CLK_LOCAL_MEM_FENCE);

    int overflow = lMeta[1];
    int bigCnt = min(lMeta[0], 256);
    long scratchBase = (long)slot * (long)maxEntriesPerSlot;

    // 5. In-place atomic_dec scatter -> lCellOff[c]..lCellOff[c+1] becomes exact CSR slice!
    if (overflow == 0) {
        for (int t = lid; t < nActiveT; t += wgSize) {
            int4 ai = activeTris[t];
            float3 p0 = dispVertsIn[dispBase + ai.x].xyz;
            float3 p1 = dispVertsIn[dispBase + ai.y].xyz;
            float3 p2 = dispVertsIn[dispBase + ai.z].xyz;
            if (!v3_finite(p0) || !v3_finite(p1) || !v3_finite(p2)) continue;
            int ix0 = clamp((int)floor((fmin(p0.x, fmin(p1.x, p2.x)) - pad - gMinX) * invCX), 0, 15);
            int ix1 = clamp((int)floor((fmax(p0.x, fmax(p1.x, p2.x)) + pad - gMinX) * invCX), 0, 15);
            int iy0 = clamp((int)floor((fmin(p0.y, fmin(p1.y, p2.y)) - pad - gMinY) * invCY), 0, 15);
            int iy1 = clamp((int)floor((fmax(p0.y, fmax(p1.y, p2.y)) + pad - gMinY) * invCY), 0, 15);
            int iz0 = clamp((int)floor((fmin(p0.z, fmin(p1.z, p2.z)) - pad - gMinZ) * invCZ), 0, 15);
            int iz1 = clamp((int)floor((fmax(p0.z, fmax(p1.z, p2.z)) + pad - gMinZ) * invCZ), 0, 15);
            int span = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1);
            if (span <= 27) {
                for (int iz = iz0; iz <= iz1; iz++) {
                    int zOff = iz << 8;
                    for (int iy = iy0; iy <= iy1; iy++) {
                        int yzOff = zOff + (iy << 4);
                        for (int ix = ix0; ix <= ix1; ix++) {
                            int pos = atomic_dec(&lCellOff[yzOff + ix]) - 1;
                            selfScratchTriIdx[scratchBase + (long)pos] = t;
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }

    // 6. Query every active triangle against non-adjacent triangles in overlapping cells + lBigTris
    int tSHits = 0;
    float tSArea = 0.0f;
    for (int tA = lid; tA < nActiveT; tA += wgSize) {
        int4 ai = activeTris[tA];
        float3 a0 = dispVertsIn[dispBase + ai.x].xyz;
        float3 a1 = dispVertsIn[dispBase + ai.y].xyz;
        float3 a2 = dispVertsIn[dispBase + ai.z].xyz;
        if (!v3_finite(a0) || !v3_finite(a1) || !v3_finite(a2)) continue;

        float aMinX = fmin(a0.x, fmin(a1.x, a2.x)) - pad;
        float aMaxX = fmax(a0.x, fmax(a1.x, a2.x)) + pad;
        float aMinY = fmin(a0.y, fmin(a1.y, a2.y)) - pad;
        float aMaxY = fmax(a0.y, fmax(a1.y, a2.y)) + pad;
        float aMinZ = fmin(a0.z, fmin(a1.z, a2.z)) - pad;
        float aMaxZ = fmax(a0.z, fmax(a1.z, a2.z)) + pad;
        int4 wa = activeTriWelds[tA];

        int hit = 0;
        for (int bi = 0; bi < bigCnt; bi++) {
            int tB = lBigTris[bi];
            if (tB == tA) continue;
            int4 wb = activeTriWelds[tB];
            if (wa.x == wb.x || wa.x == wb.y || wa.x == wb.z ||
                wa.y == wb.x || wa.y == wb.y || wa.y == wb.z ||
                wa.z == wb.x || wa.z == wb.y || wa.z == wb.z) continue;
            int4 biT = activeTris[tB];
            float3 b0 = dispVertsIn[dispBase + biT.x].xyz;
            float3 b1 = dispVertsIn[dispBase + biT.y].xyz;
            float3 b2 = dispVertsIn[dispBase + biT.z].xyz;
            if (aMinX > fmax(b0.x, fmax(b1.x, b2.x)) + pad || aMaxX < fmin(b0.x, fmin(b1.x, b2.x)) - pad) continue;
            if (aMinY > fmax(b0.y, fmax(b1.y, b2.y)) + pad || aMaxY < fmin(b0.y, fmin(b1.y, b2.y)) - pad) continue;
            if (aMinZ > fmax(b0.z, fmax(b1.z, b2.z)) + pad || aMaxZ < fmin(b0.z, fmin(b1.z, b2.z)) - pad) continue;
            if (tri_tri_strict(a0, a1, a2, b0, b1, b2) != 0) { hit = 1; break; }
        }

        if (hit == 0 && overflow == 0) {
            int ix0 = clamp((int)floor((aMinX - gMinX) * invCX), 0, 15);
            int ix1 = clamp((int)floor((aMaxX - gMinX) * invCX), 0, 15);
            int iy0 = clamp((int)floor((aMinY - gMinY) * invCY), 0, 15);
            int iy1 = clamp((int)floor((aMaxY - gMinY) * invCY), 0, 15);
            int iz0 = clamp((int)floor((aMinZ - gMinZ) * invCZ), 0, 15);
            int iz1 = clamp((int)floor((aMaxZ - gMinZ) * invCZ), 0, 15);
            for (int iz = iz0; iz <= iz1 && hit == 0; iz++) {
                int zOff = iz << 8;
                for (int iy = iy0; iy <= iy1 && hit == 0; iy++) {
                    int yzOff = zOff + (iy << 4);
                    for (int ix = ix0; ix <= ix1 && hit == 0; ix++) {
                        int cell = yzOff + ix;
                        int s = lCellOff[cell];
                        int e = lCellOff[cell + 1];
                        for (int k = s; k < e; k++) {
                            int tB = selfScratchTriIdx[scratchBase + (long)k];
                            if (tB == tA) continue;
                            int4 wb = activeTriWelds[tB];
                            if (wa.x == wb.x || wa.x == wb.y || wa.x == wb.z ||
                                wa.y == wb.x || wa.y == wb.y || wa.y == wb.z ||
                                wa.z == wb.x || wa.z == wb.y || wa.z == wb.z) continue;
                            int4 biT = activeTris[tB];
                            float3 b0 = dispVertsIn[dispBase + biT.x].xyz;
                            float3 b1 = dispVertsIn[dispBase + biT.y].xyz;
                            float3 b2 = dispVertsIn[dispBase + biT.z].xyz;
                            if (aMinX > fmax(b0.x, fmax(b1.x, b2.x)) + pad || aMaxX < fmin(b0.x, fmin(b1.x, b2.x)) - pad) continue;
                            if (aMinY > fmax(b0.y, fmax(b1.y, b2.y)) + pad || aMaxY < fmin(b0.y, fmin(b1.y, b2.y)) - pad) continue;
                            if (aMinZ > fmax(b0.z, fmax(b1.z, b2.z)) + pad || aMaxZ < fmin(b0.z, fmin(b1.z, b2.z)) - pad) continue;
                            if (tri_tri_strict(a0, a1, a2, b0, b1, b2) != 0) { hit = 1; break; }
                        }
                    }
                }
            }
        }

        if (hit != 0) {
            tSHits++;
            float3 cr = cross(a1 - a0, a2 - a0);
            tSArea += 0.5f * sqrt((cr.x*cr.x + cr.y*cr.y) + cr.z*cr.z) * 1e4f;
        }
    }

    lRed[lid] = (float)tSHits; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    float rSH = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tSArea; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    float rSA = lRed[0];

    if (lid == 0) {
        outRadar[wgId].selfHits = (int)(rSH + 0.5f);
        outRadar[wgId].selfAreaCm2 = rSA;
        int selfOvfBits = (overflow != 0 ? 2 : 0) | (lMeta[0] > 256 ? 4 : 0);
        if (selfOvfBits != 0) {
            outRadar[wgId].hitOverflow |= selfOvfBits;
        }
    }
}
";

    #endregion

    #region Host-Side Compact Geometry, Dual-Track CSR Grid Builder & GPU Dispatch

    public sealed class GpuRadarBenchOptions {
        public string PartsBndPath = "";
        public string AnimDir = "";
        public string ClipsSpec = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string TargetClothName = "";
        public string OutJsonPath = "";
        public int ParityCount = 16;
        public int RadarStride = 2;
        public int LocalWorkSize = 128;
        public int ChunkCands = 32;
        public int[] BenchBatchSizes = new[] { 16, 32, 64, 256 };
        public bool EnableClothCloth = true;
        public bool EnableRootExempt = true;
        public int MaxThreads = 0;
    }

    internal sealed class BgMeshData {
        public int MeshIndex;
        public bool IsCloth;
        public string Name = "";
        public int NumVerts;
        public int NumTris;
        public float[] VertsFlat; // [totalFrames * NumVerts * 3]
        public int[] Tris;        // [NumTris * 3]
        public bool[] RootExempt;
    }

    internal sealed class TrackGridPack : IDisposable {
        public int NumVertsPerFrame;
        public int TotalTrisUnique;
        public long TotalCellEntries;
        public int AvgPrunedTrisPerFrame;
        public double AvgCellsPerTri;
        public GpuGridHeader[] Headers;
        public int[] CellOffsets;
        public int[] CellTriIdx;
        public GpuInt4[] UniqueTris;
        public int[] UniqueTriOrigMesh;   // [TotalTrisUnique] original FLVER mesh index (for qa_hits_v2.bin export) [Antigravity]
        public int[] UniqueTriOrigLocal;  // [TotalTrisUnique] original local tri index [Antigravity]
        public int[] UniqueTriPairId;     // [TotalTrisUnique] 0 for Body, 1..N for BgCloth [Antigravity]
        public ClothQaGpuBatch.GpuFloat4[] EvalVerts; // [nEvalFrames * NumVertsPerFrame]

        public IntPtr BufHeaders, BufCellOffsets, BufCellTriIdx, BufUniqueTris, BufEvalVerts;
        public double UploadMB;

        public void Upload(ClothQaGpuBatch.OpenClDeviceContext dev) {
            ulong ro = ClothQaGpuBatch.Cl.MEM_READ_ONLY;
            BufHeaders = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, Headers);
            BufCellOffsets = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, CellOffsets);
            BufCellTriIdx = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, CellTriIdx);
            BufUniqueTris = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, UniqueTris);
            BufEvalVerts = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, EvalVerts);
            long bytes =
                (long)Headers.Length * 64 +
                (long)(CellOffsets.Length + CellTriIdx.Length) * 4 +
                (long)UniqueTris.Length * 16 +
                (long)EvalVerts.Length * 16;
            UploadMB = bytes / (1024.0 * 1024.0);
        }

        static void Rel(ref IntPtr p) { if (p != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(p); p = IntPtr.Zero; } }
        public void Dispose() {
            Rel(ref BufHeaders); Rel(ref BufCellOffsets); Rel(ref BufCellTriIdx);
            Rel(ref BufUniqueTris); Rel(ref BufEvalVerts);
        }
    }

    internal sealed class GpuRadarHostPack : IDisposable {
        public int NumP, NDispV, NActiveV, NActiveT, NOp5V, NEvalFrames, IgnoreNormScale;
        public int TargetMeshIdx;
        public string TargetClothName = "";
        public int[] BgClothMeshIndices = Array.Empty<int>();
        public string[] BgClothNames = Array.Empty<string>();
        public int[] ActiveVertOrigIdx; // identity [0..NDispV-1] for backward compat with RunRadarBench
        public int[] EvalGlobalFrames;  // [NEvalFrames] -> global frame idx
        public int[] EvalStepWeights;   // [NEvalFrames] -> stride weight
        public int[] EvalClipIdx;       // [NEvalFrames] -> clip idx
        public int[] DefaultEvalToUnion; // [NEvalFrames] -> [0..NEvalFrames-1]
        public int[] DefaultDispMetricFlags; // [NEvalFrames]

        public GpuInt4[] SimTris;
        public GpuOp3Vert[] Op3Verts;
        public ClothQaGpuBatch.GpuFloat4[] Op5FrameVerts; // [NEvalFrames * max(1, NOp5V)]
        public GpuInt4[] ActiveTris;      // (a, b, c, origTriIdx)
        public GpuInt4[] ActiveTriWelds;  // (weldA, weldB, weldC, 0) for Track C self-intersection [Antigravity]
        public ClothQaGpuBatch.GpuMat34[] EvalInvRoot;
        public ClothQaGpuBatch.GpuFloat4[] EvalPelvis;

        public ClothQaStructureAudit.SimDihedralEdge[] DispDihedralEdges;
        public GpuDispEdge[] DispVisualEdges;
        public ClothQaStructureAudit.SimZoneTri[] DispZoneTris;
        public float[] DispZoneRestArea;
        public int NDispDihedral, NDispEdges, NDispZoneTris;

        public TrackGridPack BodyTrack;
        public TrackGridPack ClothTrack;
        public bool HasBgCloth;

        public IntPtr BufSimTris, BufOp3Verts, BufOp5FrameVerts, BufActiveTris, BufActiveTriWelds, BufEvalInvRoot, BufEvalPelvis;
        public IntPtr BufDefaultEvalToUnion, BufDefaultDispMetricFlags;
        public IntPtr BufDispDihedralEdges, BufDispVisualEdges, BufDispZoneTris, BufDispZoneRestArea;
        public long BuildGridMs, UploadMs;
        public double TotalUploadMB;

        public void UploadAll(ClothQaGpuBatch.OpenClDeviceContext dev) {
            var sw = Stopwatch.StartNew();
            ulong ro = ClothQaGpuBatch.Cl.MEM_READ_ONLY;
            BufSimTris = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, SimTris);
            BufOp3Verts = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, Op3Verts);
            BufOp5FrameVerts = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, Op5FrameVerts);
            BufActiveTris = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, ActiveTris);
            BufActiveTriWelds = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, ActiveTriWelds);
            BufEvalInvRoot = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, EvalInvRoot);
            BufEvalPelvis = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, EvalPelvis);
            BufDefaultEvalToUnion = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DefaultEvalToUnion);
            BufDefaultDispMetricFlags = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DefaultDispMetricFlags);
            BufDispDihedralEdges = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DispDihedralEdges);
            BufDispVisualEdges = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DispVisualEdges);
            BufDispZoneTris = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DispZoneTris);
            BufDispZoneRestArea = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, DispZoneRestArea);
            BodyTrack.Upload(dev);
            ClothTrack.Upload(dev);
            sw.Stop();
            UploadMs = sw.ElapsedMilliseconds;
            long ownBytes =
                (long)(SimTris.Length + ActiveTris.Length + ActiveTriWelds.Length) * 16 +
                (long)Op3Verts.Length * 64 +
                (long)Op5FrameVerts.Length * 16 +
                (long)EvalInvRoot.Length * 48 +
                (long)EvalPelvis.Length * 16 +
                (long)DispDihedralEdges.Length * 32 +
                (long)(DispVisualEdges.Length + DispZoneTris.Length) * 16;
            TotalUploadMB = ownBytes / (1024.0 * 1024.0) + BodyTrack.UploadMB + ClothTrack.UploadMB;
        }

        static void Rel(ref IntPtr p) { if (p != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(p); p = IntPtr.Zero; } }
        public void Dispose() {
            Rel(ref BufSimTris); Rel(ref BufOp3Verts); Rel(ref BufOp5FrameVerts);
            Rel(ref BufActiveTris); Rel(ref BufActiveTriWelds);
            Rel(ref BufEvalInvRoot); Rel(ref BufEvalPelvis);
            Rel(ref BufDefaultEvalToUnion); Rel(ref BufDefaultDispMetricFlags);
            Rel(ref BufDispDihedralEdges); Rel(ref BufDispVisualEdges); Rel(ref BufDispZoneTris); Rel(ref BufDispZoneRestArea);
            BodyTrack?.Dispose();
            ClothTrack?.Dispose();
        }
    }

    internal sealed class RadarKernelPair : IDisposable {
        public IntPtr Program, KernelSkin, KernelRadar, KernelSelf;
        public long BuildMs;
        public string BuildOpts = "";

        public RadarKernelPair(ClothQaGpuBatch.OpenClDeviceContext dev, string extraOpts) {
            var sw = Stopwatch.StartNew();
            Program = dev.BuildExtraProgram(RadarKernelSource, extraOpts, out BuildOpts);
            KernelSkin = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_op3_skin_disp", out int e1);
            ClothQaGpuBatch.Cl.Check(e1, "clCreateKernel(gpu_op3_skin_disp)");
            KernelRadar = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_radar_grid_wg", out int e2);
            ClothQaGpuBatch.Cl.Check(e2, "clCreateKernel(gpu_radar_grid_wg)");
            KernelSelf = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_self_radar_wg", out int e3);
            ClothQaGpuBatch.Cl.Check(e3, "clCreateKernel(gpu_self_radar_wg)");
            sw.Stop();
            BuildMs = sw.ElapsedMilliseconds;
        }

        public void Dispose() {
            if (KernelSkin != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelSkin); KernelSkin = IntPtr.Zero; }
            if (KernelRadar != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelRadar); KernelRadar = IntPtr.Zero; }
            if (KernelSelf != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelSelf); KernelSelf = IntPtr.Zero; }
            if (Program != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseProgram(Program); Program = IntPtr.Zero; }
        }
    }

    static TrackGridPack BuildTrackUniformGrids(
        List<BgMeshData> allMeshes, List<int> slots, int[] evalGlobalFrames,
        Vector3[] refBoxMin, Vector3[] refBoxMax, ParallelOptions pOpts)
    {
        int nEf = evalGlobalFrames.Length;
        if (slots.Count == 0 || nEf == 0) {
            return new TrackGridPack {
                NumVertsPerFrame = 1,
                TotalTrisUnique = 0,
                Headers = Enumerable.Repeat(new GpuGridHeader { Nx = 1, Ny = 1, Nz = 1 }, Math.Max(1, nEf)).ToArray(),
                CellOffsets = new int[Math.Max(2, nEf + 1)],
                CellTriIdx = new int[1],
                UniqueTris = new GpuInt4[1],
                EvalVerts = new ClothQaGpuBatch.GpuFloat4[Math.Max(1, nEf)],
            };
        }

        // Step 1: Identify which (slot, localTri) EVER overlap refBox on ANY eval frame (global exam pruning!)
        int nSlots = slots.Count;
        var slotTriUsed = new bool[nSlots][];
        for (int s = 0; s < nSlots; s++) slotTriUsed[s] = new bool[allMeshes[slots[s]].NumTris];

        // Also record per-eval-frame surviving (s, localTri) list in parallel!
        var frameSurviving = new List<(int s, int t)>[nEf];
        Parallel.For(0, nEf, pOpts, ef => {
            int gf = evalGlobalFrames[ef];
            var cMin = refBoxMin[gf];
            var cMax = refBoxMax[gf];
            const float pad = 1e-5f;
            var list = new List<(int s, int t)>(4096);
            for (int s = 0; s < nSlots; s++) {
                var m = allMeshes[slots[s]];
                var verts = m.VertsFlat;
                var tris = m.Tris;
                var ex = m.RootExempt;
                int fOff = gf * m.NumVerts * 3;
                for (int t = 0; t < m.NumTris; t++) {
                    if (ex != null && ex[t]) continue;
                    int i0 = fOff + tris[t * 3] * 3;
                    int i1 = fOff + tris[t * 3 + 1] * 3;
                    int i2 = fOff + tris[t * 3 + 2] * 3;
                    float x0 = verts[i0], y0 = verts[i0 + 1], z0 = verts[i0 + 2];
                    float x1 = verts[i1], y1 = verts[i1 + 1], z1 = verts[i1 + 2];
                    float x2 = verts[i2], y2 = verts[i2 + 1], z2 = verts[i2 + 2];
                    float minX = (x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2)) - pad;
                    float maxX = (x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2)) + pad;
                    if (maxX < cMin.X || minX > cMax.X) continue;
                    float minY = (y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2)) - pad;
                    float maxY = (y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2)) + pad;
                    if (maxY < cMin.Y || minY > cMax.Y) continue;
                    float minZ = (z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2)) - pad;
                    float maxZ = (z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2)) + pad;
                    if (maxZ < cMin.Z || minZ > cMax.Z) continue;
                    list.Add((s, t));
                }
            }
            frameSurviving[ef] = list;
        });

        for (int ef = 0; ef < nEf; ef++) {
            var list = frameSurviving[ef];
            for (int k = 0; k < list.Count; k++) slotTriUsed[list[k].s][list[k].t] = true;
        }

        // Step 2: Compact vertices & unique triangles across all surviving triangles
        var slotVertMap = new int[nSlots][];
        var vertSources = new List<(int slotIdx, int origVert)>();
        var slotTriToUnique = new int[nSlots][];
        var uniqueTris = new List<GpuInt4>();
        var uniqueOrigMesh = new List<int>();
        var uniqueOrigLocal = new List<int>();
        var uniquePairId = new List<int>();

        for (int s = 0; s < nSlots; s++) {
            var m = allMeshes[slots[s]];
            int pairId = m.IsCloth ? (1 + s) : 0;
            if (m.IsCloth && pairId > 31) {
                throw new NotSupportedException($"GPU radar supports at most 31 background cloth domains (found pairId={pairId} for '{m.Name}').");
            }
            var vmap = new int[m.NumVerts];
            Array.Fill(vmap, -1);
            var tmap = new int[m.NumTris];
            Array.Fill(tmap, -1);
            var used = slotTriUsed[s];
            for (int t = 0; t < m.NumTris; t++) {
                if (!used[t]) continue;
                int v0 = m.Tris[t * 3], v1 = m.Tris[t * 3 + 1], v2 = m.Tris[t * 3 + 2];
                if (vmap[v0] < 0) { vmap[v0] = vertSources.Count; vertSources.Add((slots[s], v0)); }
                if (vmap[v1] < 0) { vmap[v1] = vertSources.Count; vertSources.Add((slots[s], v1)); }
                if (vmap[v2] < 0) { vmap[v2] = vertSources.Count; vertSources.Add((slots[s], v2)); }
                tmap[t] = uniqueTris.Count;
                uniqueTris.Add(new GpuInt4(vmap[v0], vmap[v1], vmap[v2], pairId));
                uniqueOrigMesh.Add(m.MeshIndex);
                uniqueOrigLocal.Add(t);
                uniquePairId.Add(pairId);
            }
            slotVertMap[s] = vmap;
            slotTriToUnique[s] = tmap;
        }

        int nCompV = Math.Max(1, vertSources.Count);
        var evalVerts = new ClothQaGpuBatch.GpuFloat4[nEf * nCompV];
        var headers = new GpuGridHeader[nEf];
        var frameCellOffsets = new int[nEf][];
        var frameCellTriIdx = new int[nEf][];
        long sumPrunedTris = 0;

        // Step 3: Populate compacted evalVerts & build per-frame CSR uniform grid in parallel
        Parallel.For(0, nEf, pOpts, ef => {
            int gf = evalGlobalFrames[ef];
            int vBase = ef * nCompV;
            for (int cv = 0; cv < vertSources.Count; cv++) {
                var (sl, ov) = vertSources[cv];
                var m = allMeshes[sl];
                int off = (gf * m.NumVerts + ov) * 3;
                evalVerts[vBase + cv] = new ClothQaGpuBatch.GpuFloat4(m.VertsFlat[off], m.VertsFlat[off + 1], m.VertsFlat[off + 2], 0f);
            }

            var surv = frameSurviving[ef];
            int nT = surv.Count;
            if (nT == 0) {
                headers[ef] = new GpuGridHeader { Nx = 1, Ny = 1, Nz = 1, TriCount = 0 };
                frameCellOffsets[ef] = new int[2];
                frameCellTriIdx[ef] = Array.Empty<int>();
                return;
            }

            const float pad = 1e-5f;
            float gMinX = float.PositiveInfinity, gMinY = float.PositiveInfinity, gMinZ = float.PositiveInfinity;
            float gMaxX = float.NegativeInfinity, gMaxY = float.NegativeInfinity, gMaxZ = float.NegativeInfinity;
            var tMinX = new float[nT]; var tMinY = new float[nT]; var tMinZ = new float[nT];
            var tMaxX = new float[nT]; var tMaxY = new float[nT]; var tMaxZ = new float[nT];
            var uIdx = new int[nT];

            for (int k = 0; k < nT; k++) {
                int ui = slotTriToUnique[surv[k].s][surv[k].t];
                uIdx[k] = ui;
                var tri = uniqueTris[ui];
                var p0 = evalVerts[vBase + tri.X];
                var p1 = evalVerts[vBase + tri.Y];
                var p2 = evalVerts[vBase + tri.Z];
                float mnX = MathF.Min(p0.X, MathF.Min(p1.X, p2.X)) - pad;
                float mxX = MathF.Max(p0.X, MathF.Max(p1.X, p2.X)) + pad;
                float mnY = MathF.Min(p0.Y, MathF.Min(p1.Y, p2.Y)) - pad;
                float mxY = MathF.Max(p0.Y, MathF.Max(p1.Y, p2.Y)) + pad;
                float mnZ = MathF.Min(p0.Z, MathF.Min(p1.Z, p2.Z)) - pad;
                float mxZ = MathF.Max(p0.Z, MathF.Max(p1.Z, p2.Z)) + pad;
                tMinX[k] = mnX; tMaxX[k] = mxX;
                tMinY[k] = mnY; tMaxY[k] = mxY;
                tMinZ[k] = mnZ; tMaxZ[k] = mxZ;
                if (mnX < gMinX) gMinX = mnX; if (mxX > gMaxX) gMaxX = mxX;
                if (mnY < gMinY) gMinY = mnY; if (mxY > gMaxY) gMaxY = mxY;
                if (mnZ < gMinZ) gMinZ = mnZ; if (mxZ > gMaxZ) gMaxZ = mxZ;
            }

            // Adaptive uniform cell size (~3.0 cm, capped to max 40x48x40 cells so VRAM stays tiny)
            float extX = MathF.Max(1e-3f, gMaxX - gMinX);
            float extY = MathF.Max(1e-3f, gMaxY - gMinY);
            float extZ = MathF.Max(1e-3f, gMaxZ - gMinZ);
            float targetCell = 0.032f;
            int nx = Math.Clamp((int)MathF.Ceiling(extX / targetCell), 1, 40);
            int ny = Math.Clamp((int)MathF.Ceiling(extY / targetCell), 1, 48);
            int nz = Math.Clamp((int)MathF.Ceiling(extZ / targetCell), 1, 40);
            // Guard total cells <= 24576 per frame
            while ((long)nx * ny * nz > 24576) {
                if (ny >= nx && ny >= nz && ny > 1) ny--;
                else if (nx >= nz && nx > 1) nx--;
                else if (nz > 1) nz--;
                else break;
            }

            float invCX = nx / extX;
            float invCY = ny / extY;
            float invCZ = nz / extZ;
            int nCells = nx * ny * nz;
            int strideZ = nx * ny;
            var counts = new int[nCells];

            var cBounds = new int[nT * 6];
            for (int k = 0; k < nT; k++) {
                int ix0 = Math.Clamp((int)MathF.Floor((tMinX[k] - gMinX) * invCX), 0, nx - 1);
                int ix1 = Math.Clamp((int)MathF.Floor((tMaxX[k] - gMinX) * invCX), 0, nx - 1);
                int iy0 = Math.Clamp((int)MathF.Floor((tMinY[k] - gMinY) * invCY), 0, ny - 1);
                int iy1 = Math.Clamp((int)MathF.Floor((tMaxY[k] - gMinY) * invCY), 0, ny - 1);
                int iz0 = Math.Clamp((int)MathF.Floor((tMinZ[k] - gMinZ) * invCZ), 0, nz - 1);
                int iz1 = Math.Clamp((int)MathF.Floor((tMaxZ[k] - gMinZ) * invCZ), 0, nz - 1);
                int b = k * 6;
                cBounds[b + 0] = ix0; cBounds[b + 1] = ix1;
                cBounds[b + 2] = iy0; cBounds[b + 3] = iy1;
                cBounds[b + 4] = iz0; cBounds[b + 5] = iz1;
                for (int iz = iz0; iz <= iz1; iz++) {
                    int zOff = iz * strideZ;
                    for (int iy = iy0; iy <= iy1; iy++) {
                        int yzOff = zOff + iy * nx;
                        for (int ix = ix0; ix <= ix1; ix++) counts[yzOff + ix]++;
                    }
                }
            }

            var offsets = new int[nCells + 1];
            int totalEntries = 0;
            for (int c = 0; c < nCells; c++) { offsets[c] = totalEntries; totalEntries += counts[c]; }
            offsets[nCells] = totalEntries;

            var triIdx = new int[totalEntries];
            var cursor = new int[nCells];
            Array.Copy(offsets, cursor, nCells);
            for (int k = 0; k < nT; k++) {
                int ui = uIdx[k];
                int b = k * 6;
                int ix0 = cBounds[b + 0], ix1 = cBounds[b + 1];
                int iy0 = cBounds[b + 2], iy1 = cBounds[b + 3];
                int iz0 = cBounds[b + 4], iz1 = cBounds[b + 5];
                for (int iz = iz0; iz <= iz1; iz++) {
                    int zOff = iz * strideZ;
                    for (int iy = iy0; iy <= iy1; iy++) {
                        int yzOff = zOff + iy * nx;
                        for (int ix = ix0; ix <= ix1; ix++) {
                            int cell = yzOff + ix;
                            triIdx[cursor[cell]++] = ui;
                        }
                    }
                }
            }

            headers[ef] = new GpuGridHeader {
                MinX = gMinX, MinY = gMinY, MinZ = gMinZ, InvCellX = invCX,
                MaxX = gMaxX, MaxY = gMaxY, MaxZ = gMaxZ, InvCellY = invCY,
                InvCellZ = invCZ,
                Nx = nx, Ny = ny, Nz = nz,
                TriCount = nT,
            };
            frameCellOffsets[ef] = offsets;
            frameCellTriIdx[ef] = triIdx;
            System.Threading.Interlocked.Add(ref sumPrunedTris, nT);
        });

        // Step 4: Concatenate per-frame CSR arrays into flat GPU buffers
        long totalCellOffsets = 0, totalEntriesAll = 0;
        for (int ef = 0; ef < nEf; ef++) {
            totalCellOffsets += frameCellOffsets[ef].Length;
            totalEntriesAll += frameCellTriIdx[ef].Length;
        }
        var flatOffsets = new int[Math.Max(2, totalCellOffsets)];
        var flatTriIdx = new int[Math.Max(1, totalEntriesAll)];
        int oCur = 0, eCur = 0;
        for (int ef = 0; ef < nEf; ef++) {
            headers[ef].CellBaseOffset = oCur;
            var fo = frameCellOffsets[ef];
            for (int i = 0; i < fo.Length; i++) flatOffsets[oCur++] = fo[i] + eCur;
            var ft = frameCellTriIdx[ef];
            if (ft.Length > 0) {
                Array.Copy(ft, 0, flatTriIdx, eCur, ft.Length);
                eCur += ft.Length;
            }
        }

        return new TrackGridPack {
            NumVertsPerFrame = nCompV,
            TotalTrisUnique = uniqueTris.Count,
            TotalCellEntries = totalEntriesAll,
            AvgPrunedTrisPerFrame = nEf > 0 ? (int)(sumPrunedTris / nEf) : 0,
            AvgCellsPerTri = sumPrunedTris > 0 ? (double)totalEntriesAll / sumPrunedTris : 0.0,
            Headers = headers,
            CellOffsets = flatOffsets,
            CellTriIdx = flatTriIdx,
            UniqueTris = uniqueTris.Count > 0 ? uniqueTris.ToArray() : new GpuInt4[1],
            UniqueTriOrigMesh = uniqueOrigMesh.ToArray(),
            UniqueTriOrigLocal = uniqueOrigLocal.ToArray(),
            UniqueTriPairId = uniquePairId.ToArray(),
            EvalVerts = evalVerts,
        };
    }

    internal static GpuRadarHostPack BuildRadarPack(
        ClothQaRunner.ClothSimRuntime targetRt, FLVER2.Mesh targetFlvMesh, int[] targetTris, bool[] targetExempt,
        List<BgMeshData> allBgMeshes, List<int> staticSlots, List<int> bgClothSlots,
        List<ClothQaRunner.DecodedClip> clips, Matrix4x4[] flatInvRoot, Vector3[] pelvisPos,
        Vector3[] refBoxMin, Vector3[] refBoxMax, int radarStride, ParallelOptions pOpts,
        Matrix4x4[][] flatSkelW = null)
    {
        var sw = Stopwatch.StartNew();

        // 1. Build evaluated frame index list (exact match with ClothQaBatchEval stride logic)
        var evalGfList = new List<int>();
        var evalWeightList = new List<int>();
        var evalClipList = new List<int>();
        var defaultDispFlagsList = new List<int>();
        int curF = 0;
        for (int ci = 0; ci < clips.Count; ci++) {
            int nf = clips[ci].NumFrames;
            string cnLow = (clips[ci].Name ?? "").ToLowerInvariant();
            bool isIdle = cnLow.StartsWith("a000_000000") || cnLow.Contains("idle");
            for (int f = 0; f < nf; f++) {
                if ((f % radarStride) == 0) {
                    int stepW = Math.Min(radarStride, nf - f);
                    evalGfList.Add(curF + f);
                    evalWeightList.Add(stepW);
                    evalClipList.Add(ci);
                    int flg = (stepW << 16) | (!isIdle ? 2 : 0) | ((!isIdle && (f & 1) == 0) ? 1 : 0);
                    defaultDispFlagsList.Add(flg);
                }
            }
            curF += nf;
        }
        int nEf = evalGfList.Count;
        var evalGf = evalGfList.ToArray();

        // 2. Full display vertex layout (original FLVER indexing -> zero remapping for radar, disp_crease, M2 export & M3 depth!) [Antigravity]
        int nDispV = targetRt.NumDispV;
        int nOrigT = targetTris.Length / 3;
        var op3Map = new Dictionary<int, ClothQaRunner.ClothSimRuntime.MdVert>(targetRt.Op3Verts.Count);
        foreach (var mv in targetRt.Op3Verts) op3Map[mv.Idx] = mv;

        var op5OrigIdx = targetRt.GetOp5VertIndices();
        var op5SlotByVert = new Dictionary<int, int>(op5OrigIdx.Length);
        var isOp5 = new bool[nDispV];
        for (int i = 0; i < op5OrigIdx.Length; i++) {
            int vi = op5OrigIdx[i];
            if (vi >= 0 && vi < nDispV && !op5SlotByVert.ContainsKey(vi)) {
                op5SlotByVert[vi] = i;
                isOp5[vi] = true;
            }
        }
        int nOp5V = op5OrigIdx.Length;

        var op3Arr = new GpuOp3Vert[Math.Max(1, nDispV)];
        for (int v = 0; v < nDispV; v++) {
            if (op3Map.TryGetValue(v, out var mv)) {
                op3Arr[v] = new GpuOp3Vert {
                    L0x = mv.LocalT0.X, L0y = mv.LocalT0.Y, L0z = mv.LocalT0.Z, W0 = mv.W0,
                    L1x = mv.LocalT1.X, L1y = mv.LocalT1.Y, L1z = mv.LocalT1.Z, W1 = mv.W1,
                    L2x = mv.LocalT2.X, L2y = mv.LocalT2.Y, L2z = mv.LocalT2.Z, W2 = mv.W2,
                    T0 = mv.T0, T1 = mv.T1, T2 = mv.T2,
                };
            } else if (op5SlotByVert.TryGetValue(v, out int op5Slot) && flatSkelW != null) {
                op3Arr[v] = new GpuOp3Vert {
                    L0x = 0f, L0y = 0f, L0z = 0f, W0 = 1f,
                    T0 = -(op5Slot + 2), T1 = -1, T2 = -1,
                };
            } else {
                var bp = targetFlvMesh.Vertices[v].Position;
                op3Arr[v] = new GpuOp3Vert {
                    L0x = bp.X, L0y = bp.Y, L0z = bp.Z, W0 = 1f,
                    T0 = -1, T1 = -1, T2 = -1,
                };
            }
        }

        // Precompute root-removed OP[5] vertex positions ONCE across all union eval frames
        var op5FrameVerts = new ClothQaGpuBatch.GpuFloat4[Math.Max(1, nEf * Math.Max(1, nOp5V))];
        if (nOp5V > 0 && flatSkelW != null) {
            for (int ef = 0; ef < nEf; ef++) {
                int gf = evalGf[ef];
                targetRt.EvalOp5Public(flatSkelW[gf]);
                var invR = flatInvRoot[gf];
                int fBase = ef * nOp5V;
                for (int i = 0; i < nOp5V; i++) {
                    var q = Vector3.Transform(targetRt.DispOut[op5OrigIdx[i]], invR);
                    op5FrameVerts[fBase + i] = new ClothQaGpuBatch.GpuFloat4(q, 0f);
                }
            }
        }

        // Build non-exempt active triangles (direct FLVER indices, .W = origTriIdx) + bind-pose welded vertex IDs (Track C) [Antigravity]
        var weldIds = ClothQaBatchEval.BuildWeldedVertIds(targetFlvMesh);
        var activeTriList = new List<GpuInt4>(nOrigT);
        var activeWeldList = new List<GpuInt4>(nOrigT);
        for (int t = 0; t < nOrigT; t++) {
            if (targetExempt != null && targetExempt[t]) continue;
            int a = targetTris[t * 3];
            int b = targetTris[t * 3 + 1];
            int c = targetTris[t * 3 + 2];
            activeTriList.Add(new GpuInt4(a, b, c, t));
            activeWeldList.Add(new GpuInt4(weldIds[a], weldIds[b], weldIds[c], 0));
        }

        // Build DispOut crease / stretch / zone topologies (exact parity with CPU ClothQaBatchEval) [Antigravity]
        var dispRestPos = new Vector3[nDispV];
        for (int i = 0; i < nDispV; i++) dispRestPos[i] = targetFlvMesh.Vertices[i].Position;
        var dispDehArr = ClothQaStructureAudit.BuildDihedralEdgesFromMesh(dispRestPos, targetTris, v => v >= 0 && v < nDispV && !isOp5[v]);
        var dispVisArrRaw = ClothQaStructureAudit.BuildDispVisualEdges(targetFlvMesh, targetTris, isOp5);
        var dispVisArr = new GpuDispEdge[Math.Max(1, dispVisArrRaw.Length)];
        for (int i = 0; i < dispVisArrRaw.Length; i++) {
            dispVisArr[i] = new GpuDispEdge { A = dispVisArrRaw[i].A, B = dispVisArrRaw[i].B, InvRestLen = dispVisArrRaw[i].InvRestLen };
        }
        var dispZones = ClothQaStructureAudit.BuildZoneTopology(dispRestPos, targetTris, v => v >= 0 && v < nDispV && !isOp5[v]);

        var simT = targetRt.SimTris;
        int nSimT = simT.Count / 3;
        var simTriArr = new GpuInt4[Math.Max(1, nSimT)];
        for (int t = 0; t < nSimT; t++) simTriArr[t] = new GpuInt4(simT[t * 3], simT[t * 3 + 1], simT[t * 3 + 2], 0);

        var evalInvRoot = new ClothQaGpuBatch.GpuMat34[nEf];
        var evalPelvis = new ClothQaGpuBatch.GpuFloat4[nEf];
        var defaultE2U = new int[Math.Max(1, nEf)];
        for (int ef = 0; ef < nEf; ef++) {
            int gf = evalGf[ef];
            evalInvRoot[ef] = ClothQaGpuBatch.GpuMat34.FromMatrix4x4(flatInvRoot[gf]);
            evalPelvis[ef] = new ClothQaGpuBatch.GpuFloat4(pelvisPos[gf], 0f);
            defaultE2U[ef] = ef;
        }

        // 3. Build Track A (static body) & Track B (background cloth) per-frame CSR Uniform Grids
        var bodyTrack = BuildTrackUniformGrids(allBgMeshes, staticSlots, evalGf, refBoxMin, refBoxMax, pOpts);
        var clothTrack = BuildTrackUniformGrids(allBgMeshes, bgClothSlots, evalGf, refBoxMin, refBoxMax, pOpts);
        sw.Stop();

        var identityVertIdx = new int[nDispV];
        for (int i = 0; i < nDispV; i++) identityVertIdx[i] = i;

        return new GpuRadarHostPack {
            NumP = targetRt.NumP,
            NDispV = nDispV,
            NActiveV = nDispV,
            NActiveT = activeTriList.Count,
            NOp5V = (flatSkelW != null) ? nOp5V : 0,
            NEvalFrames = nEf,
            IgnoreNormScale = targetRt.Op3IgnoreNormalScale ? 1 : 0,
            TargetMeshIdx = targetRt.FlverMeshIdx,
            TargetClothName = targetRt.Name,
            BgClothMeshIndices = bgClothSlots.Select(s => allBgMeshes[s].MeshIndex).ToArray(),
            BgClothNames = bgClothSlots.Select(s => allBgMeshes[s].Name).ToArray(),
            ActiveVertOrigIdx = identityVertIdx,
            EvalGlobalFrames = evalGf,
            EvalStepWeights = evalWeightList.ToArray(),
            EvalClipIdx = evalClipList.ToArray(),
            DefaultEvalToUnion = defaultE2U,
            DefaultDispMetricFlags = defaultDispFlagsList.Count > 0 ? defaultDispFlagsList.ToArray() : new int[1],
            SimTris = simTriArr,
            Op3Verts = op3Arr,
            Op5FrameVerts = op5FrameVerts,
            ActiveTris = activeTriList.Count > 0 ? activeTriList.ToArray() : new GpuInt4[1],
            ActiveTriWelds = activeWeldList.Count > 0 ? activeWeldList.ToArray() : new GpuInt4[1],
            EvalInvRoot = evalInvRoot,
            EvalPelvis = evalPelvis,
            DispDihedralEdges = dispDehArr.Length > 0 ? dispDehArr : new ClothQaStructureAudit.SimDihedralEdge[1],
            DispVisualEdges = dispVisArr,
            DispZoneTris = dispZones.Tris.Length > 0 ? dispZones.Tris : new ClothQaStructureAudit.SimZoneTri[1],
            DispZoneRestArea = dispZones.ZoneRestArea,
            NDispDihedral = dispDehArr.Length,
            NDispEdges = dispVisArrRaw.Length,
            NDispZoneTris = dispZones.ActiveZoneCount > 0 ? dispZones.Tris.Length : 0,
            BodyTrack = bodyTrack,
            ClothTrack = clothTrack,
            HasBgCloth = bgClothSlots.Count > 0 && clothTrack.TotalTrisUnique > 0,
            BuildGridMs = sw.ElapsedMilliseconds,
        };
    }

    internal sealed class RadarDispatchOptions {
        public int NEvalFramesOverride = 0;          // >0 for dual-exam view subset
        public IntPtr BufEvalToUnion = IntPtr.Zero;  // view's [nActiveEval] -> union ef
        public IntPtr BufDispMetricFlags = IntPtr.Zero;
        public bool EnableSelfIntersection = true;
        public bool EnableDispMetrics = true;
        public bool EmitHitIndices = false;
        public int MaxHitsPerFrame = 8192;
        public bool EnableBodyBlame = false;
        public int NCol = 0;
        public int ColCap = 1;
        public ClothQaGpuBatch.GpuCandColGeom[] CandColGeom = null;
        public IntPtr BufColEnabled = IntPtr.Zero;
        public IntPtr BufUnionColGoalPos = IntPtr.Zero;
        public IntPtr BufUnionColGoalRot = IntPtr.Zero;
        public bool DumpDispVerts = false;
        public string[] ExportDirsByCand = null; // Optional: per-candidate dir to stream-write mesh_<idx>_verts.f32 + qa_hits_v2.bin!
        public int ExportTotalFrames = 0;
        // M3 zero-copy in-VRAM callback: invoked inside cChunk loop right after hit-overflow retry while bDisp/bHitRecs/bHitCnts are hot! [Antigravity]
        public Action<int, int, int, int, IntPtr, IntPtr, IntPtr> PostRadarChunkHook = null;
    }

    internal sealed class RadarDispatchResult {
        public GpuFrameRadarOut[] OutByCandFrame; // [nC * nEvalFrames]
        public double[] ColBodyBlameCm2;          // [nC * colCap]
        public ClothQaGpuBatch.GpuFloat4[] DumpActiveDisp; // optional [nC * nEvalFrames * nDispV]
        public int HitOverflowFrames, SelfScratchOverflowFrames, SelfBigTriOverflowFrames;
        public double WriteMs, SkinKernelMs, RadarKernelMs, SelfKernelMs, ReadMs, WallMs, HostCpuPct;
    }

    static void WriteGpuQaHitsV2(
        string exportDir, GpuRadarHostPack pack, int totalFrames,
        GpuHitRecord[] candHits, uint[] candHitCounts, int maxHitsPerFrame)
    {
        // Pair 0 = Body (track=0, mesh_b=-1); Pair 1..nBg = BgCloth[p-1] (track=1)
        int nBg = pack.BgClothNames.Length;
        int nPairs = 1 + nBg;
        var pairFrames = new List<(int fr, int[] trisA, int[] pairsB)>[nPairs];
        for (int p = 0; p < nPairs; p++) pairFrames[p] = new List<(int, int[], int[])>();

        var perPairA = new HashSet<int>[nPairs];
        var perPairB = new HashSet<long>[nPairs];
        for (int p = 0; p < nPairs; p++) { perPairA[p] = new HashSet<int>(); perPairB[p] = new HashSet<long>(); }

        for (int fr = 0; fr < totalFrames; fr++) {
            uint cnt = candHitCounts[fr];
            if (cnt == 0) continue;
            for (int p = 0; p < nPairs; p++) { perPairA[p].Clear(); perPairB[p].Clear(); }
            long hBase = (long)fr * maxHitsPerFrame;
            for (uint k = 0; k < cnt; k++) {
                var rec = candHits[hBase + k];
                uint side = (rec.Meta >> 28) & 0xFu;
                uint track = (rec.Meta >> 24) & 0xFu;
                int pid = (int)(rec.Meta & 0xFFu);
                if (pid < 0 || pid >= nPairs) continue;
                if (side == 0u) {
                    perPairA[pid].Add(rec.TriIdx);
                } else if (side == 1u && track == 0u) {
                    if (rec.TriIdx >= 0 && rec.TriIdx < pack.BodyTrack.UniqueTriOrigMesh.Length) {
                        int mIdx = pack.BodyTrack.UniqueTriOrigMesh[rec.TriIdx];
                        int lTri = pack.BodyTrack.UniqueTriOrigLocal[rec.TriIdx];
                        perPairB[0].Add(((long)mIdx << 32) | (uint)lTri);
                    }
                } else if (side == 2u && track == 1u) {
                    if (rec.TriIdx >= 0 && rec.TriIdx < pack.ClothTrack.UniqueTriOrigMesh.Length) {
                        int mIdx = pack.ClothTrack.UniqueTriOrigMesh[rec.TriIdx];
                        int lTri = pack.ClothTrack.UniqueTriOrigLocal[rec.TriIdx];
                        perPairB[pid].Add(((long)mIdx << 32) | (uint)lTri);
                    }
                }
            }
            for (int p = 0; p < nPairs; p++) {
                if (perPairA[p].Count == 0) continue;
                var aArr = perPairA[p].ToArray(); Array.Sort(aArr);
                var bKeys = perPairB[p].ToArray(); Array.Sort(bKeys);
                var bArr = new int[bKeys.Length * 2];
                for (int i = 0; i < bKeys.Length; i++) {
                    bArr[i * 2] = (int)(bKeys[i] >> 32);
                    bArr[i * 2 + 1] = (int)(bKeys[i] & 0xFFFFFFFFL);
                }
                pairFrames[p].Add((fr, aArr, bArr));
            }
        }

        Directory.CreateDirectory(exportDir);
        string binPath = Path.Combine(exportDir, "qa_hits_v2.bin");
        using var fs = new FileStream(binPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        using var bw = new BinaryWriter(fs, System.Text.Encoding.UTF8);
        bw.Write((byte)'Q'); bw.Write((byte)'A'); bw.Write((byte)'H'); bw.Write((byte)'2');
        bw.Write(2u);
        bw.Write((uint)totalFrames);
        bw.Write((uint)nPairs);
        bw.Write(0u);

        void WriteStr(string s) {
            byte[] b = System.Text.Encoding.UTF8.GetBytes(s ?? "");
            bw.Write((uint)b.Length);
            bw.Write(b);
        }

        for (int p = 0; p < nPairs; p++) {
            byte track = (byte)(p == 0 ? 0 : 1);
            int meshB = p == 0 ? -1 : pack.BgClothMeshIndices[p - 1];
            string cnB = p == 0 ? "" : pack.BgClothNames[p - 1];
            string pname = p == 0 ? $"{pack.TargetClothName}_vs_Body" : $"{pack.TargetClothName}_vs_{cnB}";
            bw.Write(track);
            bw.Write(pack.TargetMeshIdx);
            bw.Write(meshB);
            WriteStr(pname);
            WriteStr(pack.TargetClothName);
            WriteStr(cnB);
            var flist = pairFrames[p];
            bw.Write((uint)flist.Count);
            foreach (var (fr, aArr, bArr) in flist) {
                bw.Write(fr);
                bw.Write((uint)Math.Max(aArr.Length, bArr.Length / 2));
                bw.Write((uint)aArr.Length);
                for (int i = 0; i < aArr.Length; i++) bw.Write(aArr[i]);
                bw.Write((uint)(bArr.Length / 2));
                for (int i = 0; i < bArr.Length; i++) bw.Write(bArr[i]);
            }
        }
    }

    internal static RadarDispatchResult DispatchRadarFromDeviceSimPos(
        ClothQaGpuBatch.OpenClDeviceContext dev, RadarKernelPair kp, GpuRadarHostPack pack,
        IntPtr bDeviceSimPos, int nC, int lws, int chunkCands, RadarDispatchOptions opt = null)
    {
        opt ??= new RadarDispatchOptions();
        int nEf = opt.NEvalFramesOverride > 0 ? opt.NEvalFramesOverride : pack.NEvalFrames;
        IntPtr bufE2U = opt.BufEvalToUnion != IntPtr.Zero ? opt.BufEvalToUnion : pack.BufDefaultEvalToUnion;
        IntPtr bufDFlags = opt.BufDispMetricFlags != IntPtr.Zero ? opt.BufDispMetricFlags : pack.BufDefaultDispMetricFlags;

        int numP = pack.NumP;
        int nDispV = pack.NDispV;
        int nActT = pack.NActiveT;
        bool hasAnyExport = opt.ExportDirsByCand != null && opt.ExportDirsByCand.Any(s => !string.IsNullOrWhiteSpace(s));
        if (hasAnyExport && opt.ExportTotalFrames > 0 && opt.ExportTotalFrames != nEf) {
            throw new InvalidOperationException(
                $"GPU display/hit export requires 60Hz stride=1 (nEvalFrames={nEf} != ExportTotalFrames={opt.ExportTotalFrames}); " +
                "refusing to write misaligned verts.f32 / qa_hits_v2.bin.");
        }
        bool emitHits = opt.EmitHitIndices || hasAnyExport || (opt.PostRadarChunkHook != null);
        int maxHitsPerFrame = emitHits ? Math.Max(256, opt.MaxHitsPerFrame) : 1;
        bool doBlame = opt.EnableBodyBlame && opt.NCol > 0 && opt.CandColGeom != null && opt.BufColEnabled != IntPtr.Zero;
        int colCap = Math.Max(1, opt.ColCap);

        int cChunk = Math.Clamp(chunkCands, 1, Math.Max(1, nC));
        long bytesPerCF = (long)Math.Max(1, nDispV) * 16L + (emitHits ? (long)maxHitsPerFrame * 8L : 0L);
        long maxChunkCF = Math.Max(1, (320L * 1024 * 1024) / Math.Max(16, bytesPerCF));
        if ((long)cChunk * nEf > maxChunkCF) cChunk = Math.Max(1, (int)(maxChunkCF / Math.Max(1, nEf)));

        var outFlat = new GpuFrameRadarOut[nC * nEf];
        ClothQaGpuBatch.GpuFloat4[] dumpDisp = opt.DumpDispVerts ? new ClothQaGpuBatch.GpuFloat4[(long)nC * nEf * nDispV] : null;
        var bodyBlameAgg = new double[nC * colCap];

        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var swWall = Stopwatch.StartNew();
        double skinMs = 0, radarMs = 0, selfMs = 0, readMs = 0;
        int hitOvfFrames = 0, selfScratchOvfFrames = 0, selfBigTriOvfFrames = 0;

        IntPtr bDisp = IntPtr.Zero, bOut = IntPtr.Zero, bHitRecs = IntPtr.Zero, bHitCnts = IntPtr.Zero;
        IntPtr bColGeom = IntPtr.Zero, bBodyBlame = IntPtr.Zero, bSelfScratch = IntPtr.Zero;
        IntPtr bDummy = IntPtr.Zero;
        try {
            bDummy = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, 64);
            bDisp = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)cChunk * nEf * Math.Max(1, nDispV) * 16L));
            bOut = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)cChunk * nEf * Marshal.SizeOf<GpuFrameRadarOut>()));
            if (emitHits) {
                bHitRecs = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)cChunk * nEf * maxHitsPerFrame * Marshal.SizeOf<GpuHitRecord>()));
                bHitCnts = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)cChunk * nEf * 4L));
            }
            if (doBlame) {
                bColGeom = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_ONLY, opt.CandColGeom);
                var zeroBlame = new uint[nC * colCap];
                bBodyBlame = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, zeroBlame);
            }
            int selfSubSlots = 0, maxEntriesPerSlot = 1;
            if (opt.EnableSelfIntersection && nActT >= 2) {
                maxEntriesPerSlot = Math.Max(16384, nActT * 12);
                long maxSelfBytes = 128L * 1024 * 1024;
                selfSubSlots = (int)Math.Clamp(maxSelfBytes / ((long)maxEntriesPerSlot * 4L), 32, 512);
                bSelfScratch = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)selfSubSlots * maxEntriesPerSlot * 4L));
            }

            nuint ptrSz = (nuint)IntPtr.Size;
            ulong skinLmemBytes = (ulong)(3 * numP) * 4UL;
            ulong radarLmemBytes = (ulong)(lws + 8 * colCap + 4) * 4UL;
            ulong selfLmemBytes = (ulong)(4097 + 256 + lws + 16) * 4UL;
            var sw = new Stopwatch();
            var chunkOutBuf = new GpuFrameRadarOut[cChunk * nEf];
            ClothQaGpuBatch.GpuFloat4[] chunkDispBuf = (opt.DumpDispVerts || hasAnyExport) ? new ClothQaGpuBatch.GpuFloat4[(long)cChunk * nEf * nDispV] : null;
            GpuHitRecord[] chunkHitBuf = hasAnyExport ? new GpuHitRecord[(long)cChunk * nEf * maxHitsPerFrame] : null;
            uint[] chunkHitCntBuf = hasAnyExport ? new uint[cChunk * nEf] : null;

            for (int cStart = 0; cStart < nC; cStart += cChunk) {
                int curC = Math.Min(cChunk, nC - cStart);
                int totalCF = curC * nEf;

                // 1. Kernel 2a: Skin ALL display vertices (OP[3] + OP[5])
                IntPtr ks = kp.KernelSkin;
                int v;
                v = curC; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 0, 4, ref v), "ks0");
                v = nEf; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 1, 4, ref v), "ks1");
                v = numP; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 2, 4, ref v), "ks2");
                v = nDispV; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 3, 4, ref v), "ks3");
                v = pack.NOp5V; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 4, 4, ref v), "ks4");
                v = pack.IgnoreNormScale; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 5, 4, ref v), "ks5");
                v = cStart; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 6, 4, ref v), "ks6");
                IntPtr b;
                b = pack.BufSimTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 7, ptrSz, ref b), "ks7");
                b = pack.BufOp3Verts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 8, ptrSz, ref b), "ks8");
                b = bufE2U; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 9, ptrSz, ref b), "ks9");
                b = pack.BufEvalInvRoot; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 10, ptrSz, ref b), "ks10");
                b = pack.BufOp5FrameVerts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 11, ptrSz, ref b), "ks11");
                b = bDeviceSimPos; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 12, ptrSz, ref b), "ks12");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 13, ptrSz, ref bDisp), "ks13");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArgNull(ks, 14, (nuint)skinLmemBytes, IntPtr.Zero), "ks14");

                var gws = new[] { (nuint)((long)totalCF * lws) };
                var lwsArr = new[] { (nuint)lws };
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, ks, 1, IntPtr.Zero, gws, lwsArr, 0, IntPtr.Zero, out IntPtr evSkin), "enqSkinDev");

                // 2. Kernel 2b: Dual-Track CSR Radar + DispMetrics + Body Blame + Compact Hit Buffer
                IntPtr kr = kp.KernelRadar;
                v = curC; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 0, 4, ref v), "kr0");
                v = nEf; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 1, 4, ref v), "kr1");
                v = nDispV; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 2, 4, ref v), "kr2");
                v = nActT; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 3, 4, ref v), "kr3");
                v = pack.BodyTrack.NumVertsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 4, 4, ref v), "kr4");
                v = pack.ClothTrack.NumVertsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 5, 4, ref v), "kr5");
                v = pack.HasBgCloth ? 1 : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 6, 4, ref v), "kr6");
                v = cStart; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 7, 4, ref v), "kr7");
                v = opt.EnableDispMetrics ? 1 : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 8, 4, ref v), "kr8");
                v = emitHits ? 1 : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 9, 4, ref v), "kr9");
                v = maxHitsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 10, 4, ref v), "kr10");
                v = doBlame ? 1 : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 11, 4, ref v), "kr11");
                v = doBlame ? opt.NCol : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 12, 4, ref v), "kr12");
                v = colCap; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 13, 4, ref v), "kr13");
                v = pack.NDispDihedral; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 14, 4, ref v), "kr14");
                v = pack.NDispEdges; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 15, 4, ref v), "kr15");
                v = pack.NDispZoneTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 16, 4, ref v), "kr16");
                b = bufE2U; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 17, ptrSz, ref b), "kr17");
                b = bufDFlags; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 18, ptrSz, ref b), "kr18");
                b = pack.BufActiveTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 19, ptrSz, ref b), "kr19");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 20, ptrSz, ref bDisp), "kr20");
                b = pack.BufEvalPelvis; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 21, ptrSz, ref b), "kr21");
                b = pack.BodyTrack.BufHeaders; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 22, ptrSz, ref b), "kr22");
                b = pack.BodyTrack.BufCellOffsets; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 23, ptrSz, ref b), "kr23");
                b = pack.BodyTrack.BufCellTriIdx; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 24, ptrSz, ref b), "kr24");
                b = pack.BodyTrack.BufUniqueTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 25, ptrSz, ref b), "kr25");
                b = pack.BodyTrack.BufEvalVerts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 26, ptrSz, ref b), "kr26");
                b = pack.ClothTrack.BufHeaders; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 27, ptrSz, ref b), "kr27");
                b = pack.ClothTrack.BufCellOffsets; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 28, ptrSz, ref b), "kr28");
                b = pack.ClothTrack.BufCellTriIdx; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 29, ptrSz, ref b), "kr29");
                b = pack.ClothTrack.BufUniqueTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 30, ptrSz, ref b), "kr30");
                b = pack.ClothTrack.BufEvalVerts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 31, ptrSz, ref b), "kr31");
                b = pack.BufDispDihedralEdges; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 32, ptrSz, ref b), "kr32");
                b = pack.BufDispVisualEdges; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 33, ptrSz, ref b), "kr33");
                b = pack.BufDispZoneTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 34, ptrSz, ref b), "kr34");
                b = pack.BufDispZoneRestArea; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 35, ptrSz, ref b), "kr35");
                b = doBlame ? bColGeom : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 36, ptrSz, ref b), "kr36");
                b = doBlame ? opt.BufColEnabled : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 37, ptrSz, ref b), "kr37");
                b = doBlame ? opt.BufUnionColGoalPos : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 38, ptrSz, ref b), "kr38");
                b = doBlame ? opt.BufUnionColGoalRot : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 39, ptrSz, ref b), "kr39");
                b = pack.BufEvalInvRoot; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 40, ptrSz, ref b), "kr40");
                b = doBlame ? bBodyBlame : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 41, ptrSz, ref b), "kr41");
                b = emitHits ? bHitRecs : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 42, ptrSz, ref b), "kr42");
                b = emitHits ? bHitCnts : bDummy; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 43, ptrSz, ref b), "kr43");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 44, ptrSz, ref bOut), "kr44");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArgNull(kr, 45, (nuint)radarLmemBytes, IntPtr.Zero), "kr45");

                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, kr, 1, IntPtr.Zero, gws, lwsArr, 0, IntPtr.Zero, out IntPtr evRadar), "enqRadarDev");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(2, new[] { evSkin, evRadar }), "waitRadarDev");

                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evSkin, ClothQaGpuBatch.Cl.PROFILING_COMMAND_START, 8, out ulong s0, out _), "ps0d");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evSkin, ClothQaGpuBatch.Cl.PROFILING_COMMAND_END, 8, out ulong s1, out _), "ps1d");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evRadar, ClothQaGpuBatch.Cl.PROFILING_COMMAND_START, 8, out ulong r0, out _), "pr0d");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evRadar, ClothQaGpuBatch.Cl.PROFILING_COMMAND_END, 8, out ulong r1, out _), "pr1d");
                skinMs += (s1 >= s0 ? (s1 - s0) : 0UL) / 1e6;
                radarMs += (r1 >= r0 ? (r1 - r0) : 0UL) / 1e6;
                ClothQaGpuBatch.Cl.clReleaseEvent(evSkin);
                ClothQaGpuBatch.Cl.clReleaseEvent(evRadar);

                // 3. Kernel 2c: Track C Same-Domain Self-Intersection (chunked into <=selfSubSlots WGs to bound scratch VRAM) [Antigravity]
                if (opt.EnableSelfIntersection && nActT >= 2 && bSelfScratch != IntPtr.Zero) {
                    IntPtr kSelf = kp.KernelSelf;
                    for (int subStart = 0; subStart < totalCF; subStart += selfSubSlots) {
                        int subCount = Math.Min(selfSubSlots, totalCF - subStart);
                        v = subStart; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 0, 4, ref v), "kself0");
                        v = subCount; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 1, 4, ref v), "kself1");
                        v = nDispV; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 2, 4, ref v), "kself2");
                        v = nActT; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 3, 4, ref v), "kself3");
                        v = maxEntriesPerSlot; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 4, 4, ref v), "kself4");
                        b = pack.BufActiveTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 5, ptrSz, ref b), "kself5");
                        b = pack.BufActiveTriWelds; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 6, ptrSz, ref b), "kself6");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 7, ptrSz, ref bDisp), "kself7");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 8, ptrSz, ref bSelfScratch), "kself8");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kSelf, 9, ptrSz, ref bOut), "kself9");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArgNull(kSelf, 10, (nuint)selfLmemBytes, IntPtr.Zero), "kself10");

                        var gwsS = new[] { (nuint)((long)subCount * lws) };
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, kSelf, 1, IntPtr.Zero, gwsS, lwsArr, 0, IntPtr.Zero, out IntPtr evSelf), "enqSelf");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(1, new[] { evSelf }), "waitSelf");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evSelf, ClothQaGpuBatch.Cl.PROFILING_COMMAND_START, 8, out ulong sf0, out _), "psf0");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evSelf, ClothQaGpuBatch.Cl.PROFILING_COMMAND_END, 8, out ulong sf1, out _), "psf1");
                        selfMs += (sf1 >= sf0 ? (sf1 - sf0) : 0UL) / 1e6;
                        ClothQaGpuBatch.Cl.clReleaseEvent(evSelf);
                    }
                }

                sw.Restart();
                var hOut = GCHandle.Alloc(chunkOutBuf, GCHandleType.Pinned);
                try {
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(dev.Queue, bOut, 1, 0, (nuint)((long)totalCF * Marshal.SizeOf<GpuFrameRadarOut>()), hOut.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdRadarDev");
                } finally { hOut.Free(); }

                // Detect hit buffer overflow (bit 0) and auto-expand & rerun Kernel 2b once (without duplicating body blame or rerunning Track C)
                int chunkHitOvf = 0;
                for (int i = 0; i < totalCF; i++) {
                    int ovf = chunkOutBuf[i].HitOverflow;
                    if ((ovf & 1) != 0) chunkHitOvf++;
                }
                if (emitHits && chunkHitOvf > 0 && maxHitsPerFrame < 32768) {
                    int newMaxHits = 32768;
                    Console.Error.WriteLine($"[GPU-RADAR] Hit buffer overflow on {chunkHitOvf} frames at cap={maxHitsPerFrame}; auto-expanding to {newMaxHits} and re-running Kernel 2b.");
                    var savedSelf = new (int sh, float sa, int selfOvf)[totalCF];
                    for (int i = 0; i < totalCF; i++) savedSelf[i] = (chunkOutBuf[i].SelfHits, chunkOutBuf[i].SelfAreaCm2, chunkOutBuf[i].HitOverflow & 6);
                    if (bHitRecs != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(bHitRecs); bHitRecs = IntPtr.Zero; }
                    maxHitsPerFrame = newMaxHits;
                    bHitRecs = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)((long)cChunk * nEf * maxHitsPerFrame * Marshal.SizeOf<GpuHitRecord>()));
                    if (hasAnyExport) chunkHitBuf = new GpuHitRecord[(long)cChunk * nEf * maxHitsPerFrame];
                    v = maxHitsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 10, 4, ref v), "kr10_retry");
                    v = 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 11, 4, ref v), "kr11_retry_noblame");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kr, 42, ptrSz, ref bHitRecs), "kr42_retry");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, kr, 1, IntPtr.Zero, gws, lwsArr, 0, IntPtr.Zero, out IntPtr evRetry), "enqRadarRetry");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(1, new[] { evRetry }), "waitRadarRetry");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evRetry, ClothQaGpuBatch.Cl.PROFILING_COMMAND_START, 8, out ulong rr0, out _), "prr0");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evRetry, ClothQaGpuBatch.Cl.PROFILING_COMMAND_END, 8, out ulong rr1, out _), "prr1");
                    radarMs += (rr1 >= rr0 ? (rr1 - rr0) : 0UL) / 1e6;
                    ClothQaGpuBatch.Cl.clReleaseEvent(evRetry);
                    var hOutR = GCHandle.Alloc(chunkOutBuf, GCHandleType.Pinned);
                    try {
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(dev.Queue, bOut, 1, 0, (nuint)((long)totalCF * Marshal.SizeOf<GpuFrameRadarOut>()), hOutR.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdRadarRetry");
                    } finally { hOutR.Free(); }
                    for (int i = 0; i < totalCF; i++) {
                        chunkOutBuf[i].SelfHits = savedSelf[i].sh;
                        chunkOutBuf[i].SelfAreaCm2 = savedSelf[i].sa;
                        chunkOutBuf[i].HitOverflow |= savedSelf[i].selfOvf;
                    }
                }

                for (int i = 0; i < totalCF; i++) {
                    int ovf = chunkOutBuf[i].HitOverflow;
                    if ((ovf & 1) != 0) hitOvfFrames++;
                    if ((ovf & 2) != 0) selfScratchOvfFrames++;
                    if ((ovf & 4) != 0) selfBigTriOvfFrames++;
                }

                for (int ef = 0; ef < nEf; ef++) {
                    int efOff = ef * curC;
                    for (int lc = 0; lc < curC; lc++) outFlat[(cStart + lc) * nEf + ef] = chunkOutBuf[efOff + lc];
                }

                // M3 Zero-Copy Hook: consume hot bDisp + bHitRecs + bHitCnts directly in VRAM before next chunk overwrites them! [Antigravity]
                if (opt.PostRadarChunkHook != null) {
                    opt.PostRadarChunkHook(cStart, curC, nEf, maxHitsPerFrame, bDisp, bHitRecs, bHitCnts);
                }

                bool chunkNeedsExport = false;
                if (hasAnyExport) {
                    for (int lc = 0; lc < curC; lc++) {
                        if (!string.IsNullOrWhiteSpace(opt.ExportDirsByCand[cStart + lc])) { chunkNeedsExport = true; break; }
                    }
                }
                if (opt.DumpDispVerts || chunkNeedsExport) {
                    var hD = GCHandle.Alloc(chunkDispBuf, GCHandleType.Pinned);
                    try {
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(dev.Queue, bDisp, 1, 0, (nuint)((long)totalCF * nDispV * 16L), hD.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdDispDev");
                    } finally { hD.Free(); }
                    if (opt.DumpDispVerts) {
                        for (int ef = 0; ef < nEf; ef++) {
                            for (int lc = 0; lc < curC; lc++) {
                                Array.Copy(chunkDispBuf, ((long)ef * curC + lc) * nDispV, dumpDisp, ((long)(cStart + lc) * nEf + ef) * nDispV, nDispV);
                            }
                        }
                    }
                    if (chunkNeedsExport) {
                        var hHc = GCHandle.Alloc(chunkHitCntBuf, GCHandleType.Pinned);
                        var hHr = GCHandle.Alloc(chunkHitBuf, GCHandleType.Pinned);
                        try {
                            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(dev.Queue, bHitCnts, 1, 0, (nuint)((long)totalCF * 4L), hHc.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdHitCnts");
                            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(dev.Queue, bHitRecs, 1, 0, (nuint)((long)totalCF * maxHitsPerFrame * Marshal.SizeOf<GpuHitRecord>()), hHr.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdHitRecs");
                        } finally { hHc.Free(); hHr.Free(); }

                        int expFrames = opt.ExportTotalFrames > 0 ? opt.ExportTotalFrames : nEf;
                        for (int lc = 0; lc < curC; lc++) {
                            string eDir = opt.ExportDirsByCand[cStart + lc];
                            if (string.IsNullOrWhiteSpace(eDir)) continue;
                            Directory.CreateDirectory(eDir);
                            var flatV = new float[expFrames * nDispV * 3];
                            var cHits = new GpuHitRecord[(long)expFrames * maxHitsPerFrame];
                            var cHitCnt = new uint[expFrames];
                            int copyF = Math.Min(expFrames, nEf);
                            for (int ef = 0; ef < copyF; ef++) {
                                long srcV = ((long)ef * curC + lc) * nDispV;
                                int dstV = ef * nDispV * 3;
                                for (int vi = 0; vi < nDispV; vi++) {
                                    var p = chunkDispBuf[srcV + vi];
                                    flatV[dstV + vi * 3 + 0] = p.X;
                                    flatV[dstV + vi * 3 + 1] = p.Y;
                                    flatV[dstV + vi * 3 + 2] = p.Z;
                                }
                                int wgIdx = ef * curC + lc;
                                uint hc = chunkHitCntBuf[wgIdx];
                                cHitCnt[ef] = hc;
                                if (hc > 0) Array.Copy(chunkHitBuf, (long)wgIdx * maxHitsPerFrame, cHits, (long)ef * maxHitsPerFrame, hc);
                            }
                            using (var fs = new FileStream(Path.Combine(eDir, $"mesh_{pack.TargetMeshIdx}_verts.f32"), FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16)) {
                                fs.Write(MemoryMarshal.AsBytes(flatV.AsSpan()));
                            }
                            WriteGpuQaHitsV2(eDir, pack, expFrames, cHits, cHitCnt, maxHitsPerFrame);
                        }
                    }
                }
                sw.Stop();
                readMs += sw.Elapsed.TotalMilliseconds;
            }

            if (doBlame) {
                var blameU = new uint[nC * colCap];
                ClothQaGpuBatch.Cl.ReadArray(dev.Queue, bBodyBlame, blameU);
                for (int i = 0; i < blameU.Length; i++) bodyBlameAgg[i] = blameU[i] * 0.01;
            }

            if (hitOvfFrames > 0) {
                Console.Error.WriteLine($"[GPU-RADAR WARN] Hit buffer still overflowed on {hitOvfFrames} candidate-frames even at cap={maxHitsPerFrame}; some hit triangles may be truncated.");
            }
            if (selfScratchOvfFrames > 0 || selfBigTriOvfFrames > 0) {
                Console.Error.WriteLine($"[GPU-SELF-RADAR WARN] Track C self-intersection overflow on '{pack.TargetClothName}': scratchOverflowFrames={selfScratchOvfFrames} (cap={maxEntriesPerSlot}), bigTriOverflowFrames={selfBigTriOvfFrames} (>256).");
            }

            swWall.Stop();
            double wallMs = swWall.Elapsed.TotalMilliseconds;
            double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
            double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;
            return new RadarDispatchResult {
                OutByCandFrame = outFlat,
                ColBodyBlameCm2 = bodyBlameAgg,
                DumpActiveDisp = dumpDisp,
                HitOverflowFrames = hitOvfFrames,
                SelfScratchOverflowFrames = selfScratchOvfFrames,
                SelfBigTriOverflowFrames = selfBigTriOvfFrames,
                SkinKernelMs = skinMs,
                RadarKernelMs = radarMs,
                SelfKernelMs = selfMs,
                ReadMs = readMs,
                WallMs = wallMs,
                HostCpuPct = hostCpuPct,
            };
        } finally {
            if (bDisp != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bDisp);
            if (bOut != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bOut);
            if (bHitRecs != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bHitRecs);
            if (bHitCnts != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bHitCnts);
            if (bColGeom != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bColGeom);
            if (bBodyBlame != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bBodyBlame);
            if (bSelfScratch != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bSelfScratch);
            if (bDummy != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bDummy);
        }
    }

    static RadarDispatchResult DispatchRadarChunked(
        ClothQaGpuBatch.OpenClDeviceContext dev, RadarKernelPair kp, GpuRadarHostPack pack,
        ClothQaGpuBatch.GpuFloat4[] allSimPosByCandFrame, // [nC * nEvalFrames * numP]
        int nC, int lws, int chunkCands, bool dumpDispVerts)
    {
        var swW = Stopwatch.StartNew();
        IntPtr bSim = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_ONLY, allSimPosByCandFrame);
        swW.Stop();
        try {
            var res = DispatchRadarFromDeviceSimPos(dev, kp, pack, bSim, nC, lws, chunkCands, new RadarDispatchOptions {
                EnableSelfIntersection = false,
                EnableDispMetrics = false,
                DumpDispVerts = dumpDispVerts,
            });
            res.WriteMs = swW.Elapsed.TotalMilliseconds;
            res.WallMs += res.WriteMs;
            return res;
        } finally {
            if (bSim != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(bSim);
        }
    }

    #endregion

    #region Gate 1: Exact CPU BVH Reference & Dual-Macro (fp32 vs fp64 vs CPU 16T) Benchmark

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static double CoarseVisWeightCpu(double cx, double cy, double cz, Vector3 pelvis) {
        double dx = cx - pelvis.X, dy = cy - pelvis.Y, dz = cz - pelvis.Z;
        double rXZ = Math.Sqrt(dx * dx + dz * dz);
        if (dy < -0.12 && rXZ < 0.12) return 0.20;
        double dirW = 1.0;
        if (rXZ > 1e-4) dirW = 0.75 + 0.25 * (Math.Abs(dz) / rXZ);
        if (dy >= -0.05 && dz < 0.05) dirW *= 1.15;
        return dirW;
    }

    static void BuildCpuPrunedBvh(
        ClothQaRadar.FlatBvh bvh, List<BgMeshData> allMeshes, List<int> slots, int frame,
        Vector3 clipMin, Vector3 clipMax)
    {
        int maxT = slots.Sum(s => allMeshes[s].NumTris);
        if (maxT <= 0) { bvh.Build(0); return; }
        bvh.EnsureTriCapacity(maxT);
        const float pad = 1e-5f;
        int dst = 0;
        for (int k = 0; k < slots.Count; k++) {
            int slot = slots[k];
            var m = allMeshes[slot];
            var verts = m.VertsFlat;
            var tris = m.Tris;
            var ex = m.RootExempt;
            int fOff = frame * m.NumVerts * 3;
            for (int t = 0; t < m.NumTris; t++) {
                if (ex != null && ex[t]) continue;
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

    static (int hits, float areaCm2, float coarseCm2) IntersectCpuBvh(
        ClothQaRadar.FlatBvh bvhA, float[] vertsA, int[] trisA,
        ClothQaRadar.FlatBvh bvhB, List<BgMeshData> bgMeshes, int frame,
        Vector3 pelvis, bool[] hitFlagA, ref int[] stackA, ref int[] stackB)
    {
        if (bvhA.NodeCount == 0 || bvhB.NodeCount == 0) return (0, 0f, 0f);
        ref readonly var rA = ref bvhA.Nodes[0];
        ref readonly var rB = ref bvhB.Nodes[0];
        if (!ClothQaRadar.BoxesOverlap(rA.MinX, rA.MinY, rA.MinZ, rA.MaxX, rA.MaxY, rA.MaxZ,
                                       rB.MinX, rB.MinY, rB.MinZ, rB.MaxX, rB.MaxY, rB.MaxZ))
            return (0, 0f, 0f);

        Array.Clear(hitFlagA, 0, hitFlagA.Length);
        int sp = 0;
        stackA[sp] = 0; stackB[sp] = 0; sp++;
        int hits = 0;
        double areaM2 = 0.0, coarseM2 = 0.0;
        var nodesA = bvhA.Nodes; var nodesB = bvhB.Nodes;
        var tRefsA = bvhA.Tris; var tRefsB = bvhB.Tris;

        while (sp > 0) {
            sp--;
            int idxA = stackA[sp], idxB = stackB[sp];
            ref readonly var nA = ref nodesA[idxA];
            ref readonly var nB = ref nodesB[idxB];
            if (!ClothQaRadar.BoxesOverlap(nA.MinX, nA.MinY, nA.MinZ, nA.MaxX, nA.MaxY, nA.MaxZ,
                                           nB.MinX, nB.MinY, nB.MinZ, nB.MaxX, nB.MaxY, nB.MaxZ)) continue;
            if (nA.Count > 0 && nB.Count > 0) {
                int endA = nA.Left + nA.Count, endB = nB.Left + nB.Count;
                for (int ia = nA.Left; ia < endA; ia++) {
                    ref readonly var ta = ref tRefsA[ia];
                    int locA = ta.LocalTri;
                    if (hitFlagA[locA]) continue;
                    int tOffA = locA * 3;
                    int a0 = trisA[tOffA] * 3, a1 = trisA[tOffA + 1] * 3, a2 = trisA[tOffA + 2] * 3;
                    double a0x = vertsA[a0], a0y = vertsA[a0 + 1], a0z = vertsA[a0 + 2];
                    double a1x = vertsA[a1], a1y = vertsA[a1 + 1], a1z = vertsA[a1 + 2];
                    double a2x = vertsA[a2], a2y = vertsA[a2 + 1], a2z = vertsA[a2 + 2];
                    for (int ib = nB.Left; ib < endB; ib++) {
                        ref readonly var tb = ref tRefsB[ib];
                        if (!ClothQaRadar.BoxesOverlap(ta.MinX, ta.MinY, ta.MinZ, ta.MaxX, ta.MaxY, ta.MaxZ,
                                                       tb.MinX, tb.MinY, tb.MinZ, tb.MaxX, tb.MaxY, tb.MaxZ)) continue;
                        var mB = bgMeshes[tb.MeshSlot];
                        int offB = frame * mB.NumVerts * 3;
                        int tOffB = tb.LocalTri * 3;
                        int b0 = offB + mB.Tris[tOffB] * 3, b1 = offB + mB.Tris[tOffB + 1] * 3, b2 = offB + mB.Tris[tOffB + 2] * 3;
                        if (ClothQaRadar.TriTriStrict(
                            a0x, a0y, a0z, a1x, a1y, a1z, a2x, a2y, a2z,
                            mB.VertsFlat[b0], mB.VertsFlat[b0 + 1], mB.VertsFlat[b0 + 2],
                            mB.VertsFlat[b1], mB.VertsFlat[b1 + 1], mB.VertsFlat[b1 + 2],
                            mB.VertsFlat[b2], mB.VertsFlat[b2 + 1], mB.VertsFlat[b2 + 2]))
                        {
                            hitFlagA[locA] = true;
                            hits++;
                            double ux = a1x - a0x, uy = a1y - a0y, uz = a1z - a0z;
                            double vx = a2x - a0x, vy = a2y - a0y, vz = a2z - a0z;
                            double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                            double triArea = 0.5 * Math.Sqrt(nx * nx + ny * ny + nz * nz);
                            double cx = (a0x + a1x + a2x) * (1.0 / 3.0);
                            double cy = (a0y + a1y + a2y) * (1.0 / 3.0);
                            double cz = (a0z + a1z + a2z) * (1.0 / 3.0);
                            areaM2 += triArea;
                            coarseM2 += triArea * CoarseVisWeightCpu(cx, cy, cz, pelvis);
                            break;
                        }
                    }
                }
            } else {
                if (sp + 4 >= stackA.Length) {
                    Array.Resize(ref stackA, stackA.Length * 2);
                    Array.Resize(ref stackB, stackB.Length * 2);
                }
                bool splitA = nA.Count > 0 ? false : (nB.Count > 0 ? true :
                    ((nA.MaxX - nA.MinX) + (nA.MaxY - nA.MinY) + (nA.MaxZ - nA.MinZ)) >=
                    ((nB.MaxX - nB.MinX) + (nB.MaxY - nB.MinY) + (nB.MaxZ - nB.MinZ)));
                if (splitA) {
                    stackA[sp] = nA.Left; stackB[sp] = idxB; sp++;
                    stackA[sp] = nA.Left + 1; stackB[sp] = idxB; sp++;
                } else {
                    stackA[sp] = idxA; stackB[sp] = nB.Left; sp++;
                    stackA[sp] = idxA; stackB[sp] = nB.Left + 1; sp++;
                }
            }
        }
        return (hits, (float)(areaM2 * 1e4), (float)(coarseM2 * 1e4));
    }

    static (GpuFrameRadarOut[] res, double wallMs, double hostCpuPct) RunCpuRadarBatch(
        float[][] dispVertsByCandFrame, int[] targetTris, bool[] targetExempt, int nOrigT,
        int[] evalGf, ClothQaRadar.FlatBvh[] bodyBvhs, ClothQaRadar.FlatBvh[] clothBvhs,
        List<BgMeshData> bgMeshes, Vector3[] pelvisPos, int nC, int maxThreads)
    {
        int nEf = evalGf.Length;
        var outArr = new GpuFrameRadarOut[nC * nEf];
        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var sw = Stopwatch.StartNew();
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxThreads) };

        Parallel.For(0, nC, pOpts,
            () => (bvh: new ClothQaRadar.FlatBvh(), flags: new bool[nOrigT], sa: new int[256], sb: new int[256]),
            (ci, _, sc) => {
                var sA = sc.sa; var sB = sc.sb;
                for (int ef = 0; ef < nEf; ef++) {
                    int gf = evalGf[ef];
                    var dv = dispVertsByCandFrame[ci * nEf + ef];
                    sc.bvh.EnsureTriCapacity(nOrigT);
                    const float pad = 1e-5f;
                    int dst = 0;
                    for (int t = 0; t < nOrigT; t++) {
                        if (targetExempt != null && targetExempt[t]) continue;
                        int i0 = targetTris[t * 3] * 3, i1 = targetTris[t * 3 + 1] * 3, i2 = targetTris[t * 3 + 2] * 3;
                        float x0 = dv[i0], y0 = dv[i0 + 1], z0 = dv[i0 + 2];
                        float x1 = dv[i1], y1 = dv[i1 + 1], z1 = dv[i1 + 2];
                        float x2 = dv[i2], y2 = dv[i2 + 1], z2 = dv[i2 + 2];
                        sc.bvh.Tris[dst++] = new ClothQaRadar.TriRef {
                            MinX = MathF.Min(x0, MathF.Min(x1, x2)) - pad,
                            MinY = MathF.Min(y0, MathF.Min(y1, y2)) - pad,
                            MinZ = MathF.Min(z0, MathF.Min(z1, z2)) - pad,
                            MaxX = MathF.Max(x0, MathF.Max(x1, x2)) + pad,
                            MaxY = MathF.Max(y0, MathF.Max(y1, y2)) + pad,
                            MaxZ = MathF.Max(z0, MathF.Max(z1, z2)) + pad,
                            CenX = (x0 + x1 + x2) * (1f / 3f),
                            CenY = (y0 + y1 + y2) * (1f / 3f),
                            CenZ = (z0 + z1 + z2) * (1f / 3f),
                            MeshSlot = 0,
                            LocalTri = t,
                        };
                    }
                    sc.bvh.Build(dst);
                    var (bh, ba, bc) = IntersectCpuBvh(sc.bvh, dv, targetTris, bodyBvhs[ef], bgMeshes, gf, pelvisPos[gf], sc.flags, ref sA, ref sB);
                    int ch = 0; float ca = 0f, cc = 0f;
                    if (clothBvhs != null) {
                        (ch, ca, cc) = IntersectCpuBvh(sc.bvh, dv, targetTris, clothBvhs[ef], bgMeshes, gf, pelvisPos[gf], sc.flags, ref sA, ref sB);
                    }
                    outArr[ci * nEf + ef] = new GpuFrameRadarOut {
                        BodyHits = bh, ClothHits = ch,
                        BodyAreaCm2 = ba, BodyCoarseCm2 = bc,
                        ClothAreaCm2 = ca, ClothCoarseCm2 = cc,
                    };
                }
                return (sc.bvh, sc.flags, sA, sB);
            },
            _ => { }
        );
        sw.Stop();
        double wallMs = sw.Elapsed.TotalMilliseconds;
        double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
        double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;
        return (outArr, wallMs, hostCpuPct);
    }

    static object CompareRadarResults(string label, GpuFrameRadarOut[] gpu, GpuFrameRadarOut[] cpu, int nC, int nEf, int[] stepWeights) {
        int bodyFrameDiff = 0, clothFrameDiff = 0;
        int bodyMissedFrames = 0, bodyExtraFrames = 0;
        int clothMissedFrames = 0, clothExtraFrames = 0;
        long bodyTriAbsDiff = 0, clothTriAbsDiff = 0;
        double gBodyCoarseGpu = 0, gBodyCoarseCpu = 0, gClothCoarseGpu = 0, gClothCoarseCpu = 0;
        double maxCandBodyPctDiff = 0, maxCandClothPctDiff = 0;

        for (int ci = 0; ci < nC; ci++) {
            double cBGpu = 0, cBCpu = 0, cCGpu = 0, cCCpu = 0;
            for (int ef = 0; ef < nEf; ef++) {
                int idx = ci * nEf + ef;
                var g = gpu[idx];
                var c = cpu[idx];
                int w = stepWeights[ef];
                if (g.BodyHits != c.BodyHits) bodyFrameDiff++;
                if (g.ClothHits != c.ClothHits) clothFrameDiff++;
                if (c.BodyHits > 0 && g.BodyHits == 0) bodyMissedFrames++;
                if (c.BodyHits == 0 && g.BodyHits > 0) bodyExtraFrames++;
                if (c.ClothHits > 0 && g.ClothHits == 0) clothMissedFrames++;
                if (c.ClothHits == 0 && g.ClothHits > 0) clothExtraFrames++;
                bodyTriAbsDiff += Math.Abs(g.BodyHits - c.BodyHits);
                clothTriAbsDiff += Math.Abs(g.ClothHits - c.ClothHits);
                cBGpu += g.BodyCoarseCm2 * w; cBCpu += c.BodyCoarseCm2 * w;
                cCGpu += g.ClothCoarseCm2 * w; cCCpu += c.ClothCoarseCm2 * w;
            }
            gBodyCoarseGpu += cBGpu; gBodyCoarseCpu += cBCpu;
            gClothCoarseGpu += cCGpu; gClothCoarseCpu += cCCpu;
            double bPct = cBCpu > 1e-3 ? Math.Abs(cBGpu - cBCpu) / cBCpu * 100.0 : (cBGpu > 1e-3 ? 100.0 : 0.0);
            double cPct = cCCpu > 1e-3 ? Math.Abs(cCGpu - cCCpu) / cCCpu * 100.0 : (cCGpu > 1e-3 ? 100.0 : 0.0);
            if (bPct > maxCandBodyPctDiff) maxCandBodyPctDiff = bPct;
            if (cPct > maxCandClothPctDiff) maxCandClothPctDiff = cPct;
        }
        double totalBodyPct = gBodyCoarseCpu > 1e-3 ? Math.Abs(gBodyCoarseGpu - gBodyCoarseCpu) / gBodyCoarseCpu * 100.0 : 0.0;
        double totalClothPct = gClothCoarseCpu > 1e-3 ? Math.Abs(gClothCoarseGpu - gClothCoarseCpu) / gClothCoarseCpu * 100.0 : 0.0;

        Console.WriteLine($"  [{label,-10}] Body : coarseErr={totalBodyPct:F4}% (maxCand={maxCandBodyPctDiff:F4}%) | triDiffSum={bodyTriAbsDiff} | hitFrameDiff={bodyFrameDiff}/{nC * nEf} (miss={bodyMissedFrames}, extra={bodyExtraFrames})");
        Console.WriteLine($"  [{label,-10}] Cloth: coarseErr={totalClothPct:F4}% (maxCand={maxCandClothPctDiff:F4}%) | triDiffSum={clothTriAbsDiff} | hitFrameDiff={clothFrameDiff}/{nC * nEf} (miss={clothMissedFrames}, extra={clothExtraFrames})");

        return new {
            mode = label,
            body_coarse_err_pct = Math.Round(totalBodyPct, 5),
            body_max_cand_err_pct = Math.Round(maxCandBodyPctDiff, 5),
            body_tri_abs_diff = bodyTriAbsDiff,
            body_hit_frame_diff = bodyFrameDiff,
            body_missed_frames = bodyMissedFrames,
            body_extra_frames = bodyExtraFrames,
            cloth_coarse_err_pct = Math.Round(totalClothPct, 5),
            cloth_max_cand_err_pct = Math.Round(maxCandClothPctDiff, 5),
            cloth_tri_abs_diff = clothTriAbsDiff,
            cloth_hit_frame_diff = clothFrameDiff,
            cloth_missed_frames = clothMissedFrames,
            cloth_extra_frames = clothExtraFrames,
        };
    }

    static List<ClothQaRunner.ClothOverrides> BuildDiverseOverrides(int count, int nCol) {
        var list = new List<ClothQaRunner.ClothOverrides>(count);
        var rng = new Random(20261229);
        list.Add(null); // authored
        list.Add(new ClothQaRunner.ClothOverrides { Damping = 0.72f, GravityScale = 1.45f, StretchScale = 0.55f, BendScale = 0.30f, LocalRangeScale = 1.75f });
        list.Add(new ClothQaRunner.ClothOverrides { Damping = 0.996f, GravityScale = 0.65f, StretchScale = 1.65f, BendScale = 2.40f, LocalRangeScale = 0.55f });
        list.Add(new ClothQaRunner.ClothOverrides { TmEnable = false, TmRotEnable = false });
        list.Add(new ClothQaRunner.ClothOverrides { TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f, TmMinBlend = 0.05f, TmMaxBlend = 0.75f, TmRotEnable = true, TmRotMinSpeed = 240f, TmRotMaxSpeed = 720f, TmRotMinBlend = 0f, TmRotMaxBlend = 0.55f });
        while (list.Count < count) {
            list.Add(new ClothQaRunner.ClothOverrides {
                Damping = (float)Math.Round(0.82 + rng.NextDouble() * 0.175, 4),
                GravityScale = (float)Math.Round(0.70 + rng.NextDouble() * 0.70, 3),
                StretchScale = (float)Math.Round(0.60 + rng.NextDouble() * 1.40, 3),
                BendScale = (float)Math.Round(0.40 + rng.NextDouble() * 1.90, 3),
                LocalRangeScale = (float)Math.Round(0.65 + rng.NextDouble() * 0.95, 3),
                TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f,
                TmMinBlend = (float)Math.Round(rng.NextDouble() * 0.18, 3),
                TmMaxBlend = (float)Math.Round(rng.NextDouble() * 0.85, 3),
                TmRotEnable = true, TmRotMinSpeed = 240f, TmRotMaxSpeed = 720f,
                TmRotMinBlend = 0f, TmRotMaxBlend = (float)Math.Round(rng.NextDouble() * 0.65, 3),
            });
        }
        return list.Take(count).ToList();
    }

    public static int RunRadarBench(GpuRadarBenchOptions opt) {
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
        int lws = opt.LocalWorkSize >= 128 ? 128 : 64;
        int stride = Math.Clamp(opt.RadarStride, 1, 4);
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = maxThreads };

        var swInit = Stopwatch.StartNew();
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

        int nNodes = flv.Nodes.Count;
        var flvInvBind = new Matrix4x4[nNodes];
        var flvNodeToHkx = new int[nNodes];
        for (int i = 0; i < nNodes; i++) {
            flvNodeToHkx[i] = dstSkelMap.TryGetValue(flv.Nodes[i].Name, out int bi) ? bi : -1;
            if (flvNodeToHkx[i] >= 0) Matrix4x4.Invert(dstRefW[flvNodeToHkx[i]], out flvInvBind[i]);
            else flvInvBind[i] = Matrix4x4.Identity;
        }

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
        int targetIdx = string.IsNullOrWhiteSpace(opt.TargetClothName)
            ? (allCloths.Count == 1 ? 0 : throw new Exception("--cloth is required."))
            : allCloths.FindIndex(x => x.cd.m_name.Equals(opt.TargetClothName.Trim(), StringComparison.OrdinalIgnoreCase));
        if (targetIdx < 0) throw new Exception($"Target cloth '{opt.TargetClothName}' not found.");
        var (targetCd, targetMeshIdx) = allCloths[targetIdx];
        var targetFlvMesh = flv.Meshes[targetMeshIdx];
        var targetProbeRt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetFlvMesh);
        targetProbeRt.SetRefSkeleton(dstRefW);
        var targetTriList = targetFlvMesh.FaceSets[0].Triangulate(false, false);
        var targetTris = new int[targetTriList.Count];
        for (int i = 0; i < targetTris.Length; i++) targetTris[i] = targetTriList[i];
        var targetExempt = opt.EnableRootExempt ? targetProbeRt.ComputeRootExemptTris(targetTris) : null;

        var skinMeshes = new List<int>();
        for (int m = 0; m < flv.Meshes.Count; m++) {
            if (flv.Meshes[m].Vertices.Count > 0 && flv.Meshes[m].FaceSets[0].Indices.Count > 0 && !clothMeshSet.Contains(m))
                skinMeshes.Add(m);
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

        var flatSkelW = new Matrix4x4[totalFrames][];
        var flatInvRoot = new Matrix4x4[totalFrames];
        var pelvisPos = new Vector3[totalFrames];
        var refBoxMin = new Vector3[totalFrames];
        var refBoxMax = new Vector3[totalFrames];
        {
            int gf = 0;
            foreach (var dc in clips) {
                for (int f = 0; f < dc.NumFrames; f++) {
                    flatSkelW[gf] = dc.WorldPoses[f];
                    flatInvRoot[gf] = Matrix4x4.CreateTranslation(-dc.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dc.RootYaws[f]);
                    pelvisPos[gf] = (pelvisIdx >= 0 && pelvisIdx < flatSkelW[gf].Length)
                        ? Vector3.Transform(flatSkelW[gf][pelvisIdx].Translation, flatInvRoot[gf])
                        : new Vector3(0f, 0.90f, 0f);
                    gf++;
                }
            }
        }
        for (int fr = 0; fr < totalFrames; fr++) {
            targetProbeRt.EvalOp0Public(flatSkelW[fr]);
            var invR = flatInvRoot[fr];
            Vector3 bMin = new(float.PositiveInfinity), bMax = new(float.NegativeInfinity);
            for (int i = 0; i < targetProbeRt.NumP; i++) {
                var q = Vector3.Transform(targetProbeRt.RefP[i], invR);
                bMin = Vector3.Min(bMin, q); bMax = Vector3.Max(bMax, q);
            }
            var padV = new Vector3(0.75f, 0.75f, 0.75f);
            refBoxMin[fr] = bMin - padV; refBoxMax[fr] = bMax + padV;
        }

        // Skin static body & simulate background cloths ONCE
        var flatSkinMats = new Matrix4x4[totalFrames][];
        Parallel.For(0, totalFrames, pOpts, fr => {
            var skelW = flatSkelW[fr];
            var invR = flatInvRoot[fr];
            var sm = new Matrix4x4[nNodes];
            for (int ni = 0; ni < nNodes; ni++) {
                int bi = flvNodeToHkx[ni];
                sm[ni] = bi >= 0 ? (flvInvBind[ni] * skelW[bi] * invR) : invR;
            }
            flatSkinMats[fr] = sm;
        });

        var staticSlots = new List<int>();
        var bgClothSlots = new List<int>();
        var bgMeshSlots = new BgMeshData[skinMeshes.Count + (opt.EnableClothCloth ? Math.Max(0, allCloths.Count - 1) : 0)];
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
                bgMeshSlots[slot] = new BgMeshData { MeshIndex = mi, IsCloth = false, NumVerts = nv, NumTris = tArr.Length / 3, VertsFlat = vertsBuf, Tris = tArr };
            });
        }

        if (opt.EnableClothCloth) {
            int nextSlot = skinMeshes.Count;
            for (int cIdx = 0; cIdx < allCloths.Count; cIdx++) {
                if (cIdx == targetIdx) continue;
                int slot = nextSlot++;
                bgClothSlots.Add(slot);
                var (cd, mi) = allCloths[cIdx];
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
                    bgMeshSlots[slot] = new BgMeshData { MeshIndex = mi, IsCloth = true, Name = cd.m_name, NumVerts = nv, NumTris = tArr.Length / 3, VertsFlat = vertsBuf, Tris = tArr, RootExempt = ex };
                });
            }
        }
        Parallel.ForEach(bgTasks, pOpts, act => act());
        var allBgMeshes = bgMeshSlots.ToList();

        using var dev = new ClothQaGpuBatch.OpenClDeviceContext("", "");
        using var kp32 = new RadarKernelPair(dev, "");
        using var kp64 = new RadarKernelPair(dev, "-DUSE_FP64_NARROW");
        using var pack = BuildRadarPack(targetProbeRt, targetFlvMesh, targetTris, targetExempt,
            allBgMeshes, staticSlots, bgClothSlots, clips, flatInvRoot, pelvisPos, refBoxMin, refBoxMax, stride, pOpts);
        pack.UploadAll(dev);

        // Build CPU reference BVHs for the exact same eval frames
        var swBvh = Stopwatch.StartNew();
        int nEf = pack.NEvalFrames;
        var cpuBodyBvhs = new ClothQaRadar.FlatBvh[nEf];
        var cpuClothBvhs = pack.HasBgCloth ? new ClothQaRadar.FlatBvh[nEf] : null;
        Parallel.For(0, nEf, pOpts, ef => {
            int gf = pack.EvalGlobalFrames[ef];
            cpuBodyBvhs[ef] = new ClothQaRadar.FlatBvh();
            BuildCpuPrunedBvh(cpuBodyBvhs[ef], allBgMeshes, staticSlots, gf, refBoxMin[gf], refBoxMax[gf]);
            if (cpuClothBvhs != null) {
                cpuClothBvhs[ef] = new ClothQaRadar.FlatBvh();
                BuildCpuPrunedBvh(cpuClothBvhs[ef], allBgMeshes, bgClothSlots, gf, refBoxMin[gf], refBoxMax[gf]);
            }
        });
        swBvh.Stop();
        swInit.Stop();

        Console.WriteLine($"[GPU-RADAR-BENCH] Device: {dev.DeviceName} ({dev.ComputeUnits} SMs, LocalMem={dev.LocalMemBytes / 1024}KB)");
        Console.WriteLine($"[GPU-RADAR-BENCH] KernelBuild: fp32={kp32.BuildMs}ms ('{kp32.BuildOpts}') | fp64={kp64.BuildMs}ms ('{kp64.BuildOpts}')");
        Console.WriteLine($"[GPU-RADAR-BENCH] Cloth={targetCd.m_name} NumP={pack.NumP} ActiveDispV={pack.NActiveV}/{targetProbeRt.NumDispV} ActiveTris={pack.NActiveT}/{targetTris.Length / 3} EvalFrames={nEf}/{totalFrames} (stride={stride})");
        Console.WriteLine($"[GPU-RADAR-BENCH] TrackA(Body) : avgPrunedTris={pack.BodyTrack.AvgPrunedTrisPerFrame}/f uniqueTris={pack.BodyTrack.TotalTrisUnique} compVerts={pack.BodyTrack.NumVertsPerFrame} avgCells/tri={pack.BodyTrack.AvgCellsPerTri:F2} vram={pack.BodyTrack.UploadMB:F1}MB");
        Console.WriteLine($"[GPU-RADAR-BENCH] TrackB(Cloth): avgPrunedTris={pack.ClothTrack.AvgPrunedTrisPerFrame}/f uniqueTris={pack.ClothTrack.TotalTrisUnique} compVerts={pack.ClothTrack.NumVertsPerFrame} avgCells/tri={pack.ClothTrack.AvgCellsPerTri:F2} vram={pack.ClothTrack.UploadMB:F1}MB");
        Console.WriteLine($"[GPU-RADAR-BENCH] GridBuild={pack.BuildGridMs}ms (vs CPU BVH {swBvh.ElapsedMilliseconds}ms) | SharedUpload={pack.UploadMs}ms ({pack.TotalUploadMB:F1} MB)");

        // === [1/2] Gate 1: Same-Vertex Exact Parity (16 diverse real candidates) ===
        int nParity = Math.Max(1, opt.ParityCount);
        var parityOvs = BuildDiverseOverrides(nParity, targetProbeRt.Sim.m_perInstanceCollidables.Count);
        var paritySimPos = new ClothQaGpuBatch.GpuFloat4[(long)nParity * nEf * pack.NumP];
        var parityCpuDisp = new float[nParity * nEf][];
        int numDispV = targetProbeRt.NumDispV;

        Parallel.For(0, nParity, pOpts, ci => {
            var rt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetFlvMesh);
            rt.SetRefSkeleton(dstRefW);
            rt.ResetAndApplyOverrides(parityOvs[ci], pelvisIdx);
            int ef = 0, gf = 0;
            foreach (var dc in clips) {
                rt.ResetToPose(dc.WorldPoses[0]);
                for (int s = 0; s < 30; s++) rt.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);
                for (int f = 0; f < dc.NumFrames; f++) {
                    bool isEval = (f % stride) == 0;
                    rt.Step(dc.WorldPoses[f], 1f / 60f, updateDisplay: isEval);
                    if (isEval) {
                        long sBase = ((long)ci * nEf + ef) * pack.NumP;
                        for (int p = 0; p < pack.NumP; p++) paritySimPos[sBase + p] = new ClothQaGpuBatch.GpuFloat4(rt.Pos[p], 0f);
                        var invR = flatInvRoot[gf];
                        var dv = new float[numDispV * 3];
                        for (int v = 0; v < numDispV; v++) {
                            var q = Vector3.Transform(rt.DispOut[v], invR);
                            dv[v * 3] = q.X; dv[v * 3 + 1] = q.Y; dv[v * 3 + 2] = q.Z;
                        }
                        parityCpuDisp[ci * nEf + ef] = dv;
                        ef++;
                    }
                    gf++;
                }
            }
        });

        var cpuRef = RunCpuRadarBatch(parityCpuDisp, targetTris, targetExempt, targetTris.Length / 3,
            pack.EvalGlobalFrames, cpuBodyBvhs, cpuClothBvhs, allBgMeshes, pelvisPos, nParity, maxThreads);
        var gpu32P = DispatchRadarChunked(dev, kp32, pack, paritySimPos, nParity, lws, opt.ChunkCands, dumpDispVerts: true);
        var gpu64P = DispatchRadarChunked(dev, kp64, pack, paritySimPos, nParity, lws, opt.ChunkCands, dumpDispVerts: false);

        // Verify GPU OP[3] skinning accuracy vs CPU DispOut
        double maxSkinErrMm = 0;
        for (int ci = 0; ci < nParity; ci++) {
            for (int ef = 0; ef < nEf; ef++) {
                var cpuV = parityCpuDisp[ci * nEf + ef];
                long gBase = ((long)ci * nEf + ef) * pack.NActiveV;
                for (int av = 0; av < pack.NActiveV; av++) {
                    int ov = pack.ActiveVertOrigIdx[av];
                    var gp = gpu32P.DumpActiveDisp[gBase + av];
                    double dx = gp.X - cpuV[ov * 3], dy = gp.Y - cpuV[ov * 3 + 1], dz = gp.Z - cpuV[ov * 3 + 2];
                    double mm = Math.Sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
                    if (mm > maxSkinErrMm) maxSkinErrMm = mm;
                }
            }
        }
        Console.WriteLine($"\n=== Gate 1: Same-Vertex Parity ({nParity} cands x {nEf} eval frames, OP3 maxSkinErr={maxSkinErrMm:F6}mm) ===");
        var cmp32 = CompareRadarResults("GPU-fp32", gpu32P.OutByCandFrame, cpuRef.res, nParity, nEf, pack.EvalStepWeights);
        var cmp64 = CompareRadarResults("GPU-fp64", gpu64P.OutByCandFrame, cpuRef.res, nParity, nEf, pack.EvalStepWeights);

        // === [2/2] Speed & CPU Liberation Benchmark (Warmup + Batch 16 / 32 / 64 / 256) ===
        Console.WriteLine($"\n=== Gate 1 Speed Benchmark (OpenCL GPU Uniform Grid fp32 vs fp64 vs CPU {maxThreads}T BVH, lws={lws}, chunk={opt.ChunkCands}) ===");
        var benchRows = new List<object>();
        foreach (int bSz in opt.BenchBatchSizes) {
            // Tile the 16 diverse simulated candidates to build bSz realistic candidates without wasting minutes simulating 256 on CPU
            var bSimPos = new ClothQaGpuBatch.GpuFloat4[(long)bSz * nEf * pack.NumP];
            var bCpuDisp = new float[bSz * nEf][];
            for (int ci = 0; ci < bSz; ci++) {
                int srcCi = ci % nParity;
                Array.Copy(paritySimPos, (long)srcCi * nEf * pack.NumP, bSimPos, (long)ci * nEf * pack.NumP, (long)nEf * pack.NumP);
                for (int ef = 0; ef < nEf; ef++) bCpuDisp[ci * nEf + ef] = parityCpuDisp[srcCi * nEf + ef];
            }

            var g32 = DispatchRadarChunked(dev, kp32, pack, bSimPos, bSz, lws, opt.ChunkCands, dumpDispVerts: false);
            var g64 = DispatchRadarChunked(dev, kp64, pack, bSimPos, bSz, lws, opt.ChunkCands, dumpDispVerts: false);
            var cpuB = RunCpuRadarBatch(bCpuDisp, targetTris, targetExempt, targetTris.Length / 3,
                pack.EvalGlobalFrames, cpuBodyBvhs, cpuClothBvhs, allBgMeshes, pelvisPos, bSz, maxThreads);

            double k32 = g32.SkinKernelMs + g32.RadarKernelMs;
            double k64 = g64.SkinKernelMs + g64.RadarKernelMs;
            double sp32Wall = g32.WallMs > 0.1 ? cpuB.wallMs / g32.WallMs : 0;
            double sp32Kern = k32 > 0.1 ? cpuB.wallMs / k32 : 0;
            double sp64Wall = g64.WallMs > 0.1 ? cpuB.wallMs / g64.WallMs : 0;
            double sp64Kern = k64 > 0.1 ? cpuB.wallMs / k64 : 0;

            Console.WriteLine($"\n  Batch={bSz} ({bSz * nEf} cand-frames):");
            Console.WriteLine($"    OpenCL GPU fp32 : kern={k32:F1}ms (skin={g32.SkinKernelMs:F1} + radar={g32.RadarKernelMs:F1}) | wall={g32.WallMs:F1}ms (wr={g32.WriteMs:F1}, rd={g32.ReadMs:F1}) | HostCPU={g32.HostCpuPct:F1}% | Speedup(kern)={sp32Kern:F1}x (wall={sp32Wall:F1}x)");
            Console.WriteLine($"    OpenCL GPU fp64 : kern={k64:F1}ms (skin={g64.SkinKernelMs:F1} + radar={g64.RadarKernelMs:F1}) | wall={g64.WallMs:F1}ms (wr={g64.WriteMs:F1}, rd={g64.ReadMs:F1}) | HostCPU={g64.HostCpuPct:F1}% | Speedup(kern)={sp64Kern:F1}x (wall={sp64Wall:F1}x)");
            Console.WriteLine($"    CPU {maxThreads}T BVH   : wall={cpuB.wallMs:F1}ms | HostCPU={cpuB.hostCpuPct:F1}%");

            benchRows.Add(new {
                batch_size = bSz,
                cand_frames = bSz * nEf,
                gpu_fp32 = new { skin_ms = Math.Round(g32.SkinKernelMs, 2), radar_ms = Math.Round(g32.RadarKernelMs, 2), total_kern_ms = Math.Round(k32, 2), wall_ms = Math.Round(g32.WallMs, 2), write_ms = Math.Round(g32.WriteMs, 2), read_ms = Math.Round(g32.ReadMs, 2), host_cpu_pct = Math.Round(g32.HostCpuPct, 2), speedup_kern = Math.Round(sp32Kern, 2), speedup_wall = Math.Round(sp32Wall, 2) },
                gpu_fp64 = new { skin_ms = Math.Round(g64.SkinKernelMs, 2), radar_ms = Math.Round(g64.RadarKernelMs, 2), total_kern_ms = Math.Round(k64, 2), wall_ms = Math.Round(g64.WallMs, 2), write_ms = Math.Round(g64.WriteMs, 2), read_ms = Math.Round(g64.ReadMs, 2), host_cpu_pct = Math.Round(g64.HostCpuPct, 2), speedup_kern = Math.Round(sp64Kern, 2), speedup_wall = Math.Round(sp64Wall, 2) },
                cpu_bvh = new { threads = maxThreads, wall_ms = Math.Round(cpuB.wallMs, 2), host_cpu_pct = Math.Round(cpuB.hostCpuPct, 2) },
            });
        }

        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var rep = new {
                device = dev.DeviceName,
                cloth = targetCd.m_name,
                num_particles = pack.NumP,
                active_disp_verts = pack.NActiveV,
                active_disp_tris = pack.NActiveT,
                eval_frames = nEf,
                total_frames = totalFrames,
                radar_stride = stride,
                op3_max_skin_err_mm = Math.Round(maxSkinErrMm, 6),
                grid_build_ms = pack.BuildGridMs,
                cpu_bvh_build_ms = swBvh.ElapsedMilliseconds,
                upload_ms = pack.UploadMs,
                upload_mb = Math.Round(pack.TotalUploadMB, 2),
                parity_fp32 = cmp32,
                parity_fp64 = cmp64,
                benchmarks = benchRows,
            };
            File.WriteAllText(opt.OutJsonPath, JsonSerializer.Serialize(rep, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"\nGPU_RADAR_BENCH_JSON: {opt.OutJsonPath}");
        }
        return 0;
    }

    #endregion
}
// [Gemini-Web]
// [Antigravity]
