using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

// Stage 3 / M3 (v3.8.0): Zero-Copy In-VRAM OpenCL 1.2 14-Camera Minimal Rasterizer.
// Mirrors gpu_visibility_scan.py & cloth_opt_gpu_worker.py 1:1 without disk .f32 export or headless Blender:
//   1. Pre-bakes static body + full background cloth depth ONCE per cached frame into tile-major uint32 base_depth.
//   2. Consumes Kernel 2a bDisp + Kernel 2b bHitRecs/bHitCnts directly inside the radar cChunk loop (0 PCIe copy).
//   3. Uses 32x32 tile-skipping (hitTileMask16) + 4 KB __local uint32 depth + 256 B on-chip maskA/maskB bitmaps
//      (total ~4.3 KB __local << 48 KB), pure OpenCL 1.2 32-bit atomics, camera-facing bias 0.5mm (B) / 0.7mm (A).
// [Antigravity]
public static class ClothQaGpuVisScan {

    public const int TileSize = 128;
    public const int SubTileSize = 32;
    public const int SubTilesPerAxis = 4; // 4x4 = 16 tiles of 32x32
    public const int PixelsPerCam = TileSize * TileSize; // 16384
    public const int NumCams14 = 14;
    public const float NearPlane = 0.05f;
    public const float FarPlane = 30.0f;
    public const float TrackBWeight = 0.35f;
    public const long MaxAutoBaseDepthBytes = 2200L * 1024L * 1024L; // ~2.15 GB safety guardrail

    internal readonly struct CamDef {
        public readonly string Id;
        public readonly string CnLabel;
        public readonly string RingLabel;
        public readonly double YawDeg;
        public readonly double PitchDeg;
        public readonly double DistM;
        public readonly double FovDeg;
        public readonly float WRelease;
        public readonly float WCombat;

        public CamDef(string id, string cn, string ring, double yaw, double pitch, double dist, double fov, float wRel, float wCom) {
            Id = id; CnLabel = cn; RingLabel = ring;
            YawDeg = yaw; PitchDeg = pitch; DistM = dist; FovDeg = fov;
            WRelease = wRel; WCombat = wCom;
        }
    }

    // Exact 1:1 copy of CAMERAS_14 from gpu_visibility_scan.py
    internal static readonly CamDef[] Cameras14 = new[] {
        // Inner Close-Up Ring (4 cameras, 1.7m)
        new CamDef("front_cu",     "正面特写", "特写",  180.0,   6.0, 1.70, 48.0, 1.00f, 0.50f),
        new CamDef("front_l35_cu", "左前特写", "特写",  145.0,   6.0, 1.70, 48.0, 1.00f, 0.50f),
        new CamDef("front_r35_cu", "右前特写", "特写", -145.0,   6.0, 1.70, 48.0, 1.00f, 0.50f),
        new CamDef("back_cu",      "背面特写", "特写",    0.0,   8.0, 1.70, 48.0, 1.00f, 1.00f),
        // Outer 360 Combat Ring (8 cameras, 3.0m)
        new CamDef("back_mid",     "正后实战", "实战",    0.0,  12.0, 3.00, 48.0, 0.95f, 1.00f),
        new CamDef("back_l45",     "左后实战", "实战",   45.0,  12.0, 3.00, 48.0, 0.95f, 0.95f),
        new CamDef("back_r45",     "右后实战", "实战",  -45.0,  12.0, 3.00, 48.0, 0.95f, 0.95f),
        new CamDef("front_mid",    "正前实战", "实战",  180.0,  10.0, 3.00, 48.0, 0.95f, 0.45f),
        new CamDef("front_l45",    "左前实战", "实战",  135.0,  12.0, 3.00, 48.0, 0.95f, 0.55f),
        new CamDef("front_r45",    "右前实战", "实战", -135.0,  12.0, 3.00, 48.0, 0.95f, 0.55f),
        new CamDef("side_l",       "左侧视角", "实战",   90.0,  12.0, 3.00, 48.0, 0.75f, 0.70f),
        new CamDef("side_r",       "右侧视角", "实战",  -90.0,  12.0, 3.00, 48.0, 0.75f, 0.70f),
        // High / Low Supplement (2 cameras, 2.8m)
        new CamDef("high_back",    "后上俯视", "补角",    0.0,  30.0, 2.80, 48.0, 0.40f, 0.50f),
        new CamDef("low_front",    "前下微仰", "补角",  180.0, -15.0, 2.80, 48.0, 0.40f, 0.25f),
    };

    public static int[] ResolveCameraSubset(int camCount) {
        return camCount switch {
            <= 0 => Array.Empty<int>(),
            4 => new[] { 0, 3, 4, 7 },                   // front_cu, back_cu, back_mid, front_mid
            6 => new[] { 0, 1, 2, 3, 4, 7 },             // all 4 close-ups (incl. L/R 35 deg) + back_mid, front_mid
            _ => new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 },
        };
    }

    public static float[] GetPresetWeights(string preset) {
        bool combat = string.Equals(preset, "COMBAT_BACK", StringComparison.OrdinalIgnoreCase);
        var w = new float[NumCams14];
        for (int i = 0; i < NumCams14; i++) w[i] = combat ? Cameras14[i].WCombat : Cameras14[i].WRelease;
        return w;
    }

    #region Blittable GPU Structs (Exact 16-Byte Aligned)

    // 80 bytes (5 x 16B): VP_flver (row-major for column-vector multiply) + camera eye in FLVER space
    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuCamMat {
        public float M00, M01, M02, M03;
        public float M10, M11, M12, M13;
        public float M20, M21, M22, M23;
        public float M30, M31, M32, M33;
        public float EyeX, EyeY, EyeZ, Pad;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuVisPxOut {
        public uint PxA;
        public uint PxBOnly;
    }

    #endregion

    #region OpenCL 1.2 Minimal Rasterization Kernel Source

    internal const string VisKernelSource = @"
#pragma OPENCL FP_CONTRACT OFF

typedef struct __attribute__((aligned(16))) {
    float m00, m01, m02, m03;
    float m10, m11, m12, m13;
    float m20, m21, m22, m23;
    float m30, m31, m32, m33;
    float eyeX, eyeY, eyeZ, pad;
} CamMat;

typedef struct {
    int triIdx;
    uint meta;
} HitRecord;

typedef struct {
    uint pxA;
    uint pxBOnly;
} VisPxOut;

inline int v3_ok(float3 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

inline float4 xform_vp(CamMat cm, float3 p) {
    return (float4)(
        ((cm.m00 * p.x + cm.m01 * p.y) + cm.m02 * p.z) + cm.m03,
        ((cm.m10 * p.x + cm.m11 * p.y) + cm.m12 * p.z) + cm.m13,
        ((cm.m20 * p.x + cm.m21 * p.y) + cm.m22 * p.z) + cm.m23,
        ((cm.m30 * p.x + cm.m31 * p.y) + cm.m32 * p.z) + cm.m33
    );
}

inline float3 apply_cam_bias(float3 p, float3 eye, float bias) {
    float3 toCam = eye - p;
    float lenSq = (toCam.x * toCam.x + toCam.y * toCam.y) + toCam.z * toCam.z;
    if (lenSq > 1e-10f) {
        p += toCam * (bias * rsqrt(lenSq));
    }
    return p;
}

// Clip a clip-space triangle against OpenGL near plane (c.z + c.w >= 0 <=> c.w >= near).
// Returns 0, 1, or 2 output triangles stored in outC[0..5].
inline int clip_tri_near(float4 c0, float4 c1, float4 c2, float4* outC) {
    float d0 = c0.z + c0.w;
    float d1 = c1.z + c1.w;
    float d2 = c2.z + c2.w;
    int i0 = (d0 >= 0.0f) ? 1 : 0;
    int i1 = (d1 >= 0.0f) ? 1 : 0;
    int i2 = (d2 >= 0.0f) ? 1 : 0;
    int cnt = i0 + i1 + i2;
    if (cnt == 3) {
        outC[0] = c0; outC[1] = c1; outC[2] = c2;
        return 1;
    }
    if (cnt == 0) return 0;

    float4 inV[3] = { c0, c1, c2 };
    float inD[3] = { d0, d1, d2 };
    float4 poly[4];
    int nPoly = 0;
    for (int e = 0; e < 3; e++) {
        int en = (e == 2) ? 0 : (e + 1);
        float4 a = inV[e], b = inV[en];
        float da = inD[e], db = inD[en];
        int aIn = (da >= 0.0f);
        int bIn = (db >= 0.0f);
        if (aIn) poly[nPoly++] = a;
        if (aIn != bIn) {
            float denom = da - db;
            float t = (fabs(denom) > 1e-12f) ? clamp(da / denom, 0.0f, 1.0f) : 0.0f;
            poly[nPoly++] = a + (b - a) * t;
        }
    }
    if (nPoly < 3) return 0;
    outC[0] = poly[0]; outC[1] = poly[1]; outC[2] = poly[2];
    if (nPoly == 4) {
        outC[3] = poly[0]; outC[4] = poly[2]; outC[5] = poly[3];
        return 2;
    }
    return 1;
}

inline int project_tri_screen(float4 c0, float4 c1, float4 c2, float3* s0o, float3* s1o, float3* s2o, float* area2Out) {
    if (c0.w <= 1e-6f || c1.w <= 1e-6f || c2.w <= 1e-6f) return 0;
    float iw0 = 1.0f / c0.w, iw1 = 1.0f / c1.w, iw2 = 1.0f / c2.w;
    float3 s0 = (float3)((c0.x * iw0 * 0.5f + 0.5f) * 128.0f, (c0.y * iw0 * 0.5f + 0.5f) * 128.0f, c0.z * iw0 * 0.5f + 0.5f);
    float3 s1 = (float3)((c1.x * iw1 * 0.5f + 0.5f) * 128.0f, (c1.y * iw1 * 0.5f + 0.5f) * 128.0f, c1.z * iw1 * 0.5f + 0.5f);
    float3 s2 = (float3)((c2.x * iw2 * 0.5f + 0.5f) * 128.0f, (c2.y * iw2 * 0.5f + 0.5f) * 128.0f, c2.z * iw2 * 0.5f + 0.5f);
    if (!v3_ok(s0) || !v3_ok(s1) || !v3_ok(s2)) return 0;
    float area2 = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
    if (fabs(area2) < 1e-7f) return 0;
    if (area2 < 0.0f) {
        float3 tmp = s1; s1 = s2; s2 = tmp;
        area2 = -area2;
    }
    *s0o = s0; *s1o = s1; *s2o = s2;
    *area2Out = area2;
    return 1;
}

// Kernel A: Fast uint32 buffer fill (clears base_depth to 0x3F800000u = 1.0f)
__kernel void gpu_vis_clear_u32(long count, uint fillVal, __global uint* dst) {
    long idx = (long)get_global_id(0);
    if (idx < count) dst[idx] = fillVal;
}

// Kernel B: One-time static body + full background cloth depth pre-bake into tile-major base_depth.
// 1 WG (128 threads) = 1 (chunkSlot, cam). Writes directly to L2-resident 64KB depth slice via 32-bit atomic_min.
__kernel void gpu_vis_bake_base_depth(
    int chunkSlots, int slotOffset, int nBgVerts, int nBgTris,
    __global const CamMat* camMats,         // [nVisSlots * 14]
    __global const int4* bgFullTris,        // [nBgTris]
    __global const float4* bgVertsChunk,    // [chunkSlots * nBgVerts]
    __global uint* baseDepthOut             // [nVisSlots * 14 * 16384] tile-major (16 x 32x32)
) {
    int wgId = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    if (wgId >= chunkSlots * 14) return;

    int localSlot = wgId / 14;
    int camIdx = wgId - localSlot * 14;
    int visSlot = slotOffset + localSlot;

    CamMat cm = camMats[(long)visSlot * 14L + (long)camIdx];
    long vBase = (long)localSlot * (long)nBgVerts;
    long dBase = ((long)visSlot * 14L + (long)camIdx) * 16384L;

    for (int t = lid; t < nBgTris; t += wgSize) {
        int4 ti = bgFullTris[t];
        float3 p0 = bgVertsChunk[vBase + ti.x].xyz;
        float3 p1 = bgVertsChunk[vBase + ti.y].xyz;
        float3 p2 = bgVertsChunk[vBase + ti.z].xyz;
        if (!v3_ok(p0) || !v3_ok(p1) || !v3_ok(p2)) continue;

        float4 c0 = xform_vp(cm, p0);
        float4 c1 = xform_vp(cm, p1);
        float4 c2 = xform_vp(cm, p2);
        float4 clipped[6];
        int nOut = clip_tri_near(c0, c1, c2, clipped);
        for (int ct = 0; ct < nOut; ct++) {
            float3 s0, s1, s2;
            float area2;
            if (!project_tri_screen(clipped[ct * 3], clipped[ct * 3 + 1], clipped[ct * 3 + 2], &s0, &s1, &s2, &area2)) continue;

            float mnX = fmin(s0.x, fmin(s1.x, s2.x));
            float mxX = fmax(s0.x, fmax(s1.x, s2.x));
            float mnY = fmin(s0.y, fmin(s1.y, s2.y));
            float mxY = fmax(s0.y, fmax(s1.y, s2.y));
            int x0 = max(0, (int)ceil(mnX - 0.5f));
            int x1 = min(127, (int)floor(mxX - 0.5f));
            int y0 = max(0, (int)ceil(mnY - 0.5f));
            int y1 = min(127, (int)floor(mxY - 0.5f));
            if (x0 > x1 || y0 > y1) continue;

            float invA = 1.0f / area2;
            float e0dx = -(s2.y - s1.y), e0dy = (s2.x - s1.x);
            float e1dx = -(s0.y - s2.y), e1dy = (s0.x - s2.x);
            float e2dx = -(s1.y - s0.y), e2dy = (s1.x - s0.x);

            float pxStart = (float)x0 + 0.5f;
            float pyStart = (float)y0 + 0.5f;
            float e0Row = (s2.x - s1.x) * (pyStart - s1.y) - (s2.y - s1.y) * (pxStart - s1.x);
            float e1Row = (s0.x - s2.x) * (pyStart - s2.y) - (s0.y - s2.y) * (pxStart - s2.x);
            float e2Row = (s1.x - s0.x) * (pyStart - s0.y) - (s1.y - s0.y) * (pxStart - s0.x);

            for (int py = y0; py <= y1; py++) {
                float e0 = e0Row, e1 = e1Row, e2 = e2Row;
                int tyTile = (py >> 5) << 2;
                int tyLoc = (py & 31) << 5;
                for (int px = x0; px <= x1; px++) {
                    if (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                        float z = (e0 * s0.z + e1 * s1.z + e2 * s2.z) * invA;
                        if (z >= 0.0f && z <= 1.0f) {
                            uint zu = as_uint(z + 0.0f);
                            int tileIdx = tyTile + (px >> 5);
                            long dstIdx = dBase + ((long)tileIdx << 10) + (long)(tyLoc + (px & 31));
                            if (zu < baseDepthOut[dstIdx]) {
                                atomic_min(&baseDepthOut[dstIdx], zu);
                            }
                        }
                    }
                    e0 += e0dx; e1 += e1dx; e2 += e2dx;
                }
                e0Row += e0dy; e1Row += e1dy; e2Row += e2dy;
            }
        }
    }
}

// Helper: fetch hit triangle vertices in FLVER space
inline int fetch_hit_tri(
    HitRecord rec,
    long dispBase, long bodyVBase, long clothVBase,
    int nTargetFullTris, int nBodyTris, int nClothTris,
    __global const int4* targetFullTris, __global const float4* dispVerts,
    __global const int4* bodyTris, __global const float4* bodyVerts,
    __global const int4* clothTris, __global const float4* clothVerts,
    float3* p0o, float3* p1o, float3* p2o, uint* trackOut)
{
    uint side = (rec.meta >> 28) & 0xFu;
    uint track = (rec.meta >> 24) & 0xFu;
    int ti = rec.triIdx;
    *trackOut = track;
    if (side == 0u) {
        if (ti < 0 || ti >= nTargetFullTris) return 0;
        int4 t = targetFullTris[ti];
        *p0o = dispVerts[dispBase + t.x].xyz;
        *p1o = dispVerts[dispBase + t.y].xyz;
        *p2o = dispVerts[dispBase + t.z].xyz;
        return 1;
    } else if (side == 1u) {
        if (ti < 0 || ti >= nBodyTris) return 0;
        int4 t = bodyTris[ti];
        *p0o = bodyVerts[bodyVBase + t.x].xyz;
        *p1o = bodyVerts[bodyVBase + t.y].xyz;
        *p2o = bodyVerts[bodyVBase + t.z].xyz;
        return 1;
    } else if (side == 2u) {
        if (ti < 0 || ti >= nClothTris) return 0;
        int4 t = clothTris[ti];
        *p0o = clothVerts[clothVBase + t.x].xyz;
        *p1o = clothVerts[clothVBase + t.y].xyz;
        *p2o = clothVerts[clothVBase + t.z].xyz;
        return 1;
    }
    return 0;
}

// Kernel C: Zero-Copy In-VRAM Visibility Scan (Pass 0 hit-tile culling + Pass 1 target cloth depth + Pass 2 2-bitmap dedup).
// 1 WG (128 threads) = 1 (evalFrame, activeCamSlot, localCand) with (ef, camSlot) outer for L2 base_depth sharing!
// Total __local SRAM: 4,356 B (4.25 KB << 48 KB): lDepth[1024] + lMaskA[32] + lMaskB[32] + lTileMask[1].
__kernel void gpu_vis_scan_wg(
    /* 0..6   */ int chunkCands, int nEvalFrames, int nActiveCams, int nDispV, int nTargetFullTris, int nBodyVerts, int nBodyTris,
    /* 7..10  */ int nBgClothVerts, int nBgClothTris, int hasBgCloth, int maxHitsPerFrame,
    /* 11..14 */ __global const int* activeCamIndices, __global const int* evalToUnionFrame, __global const int* evalToVisSlot, __global const CamMat* camMats,
    /* 15..17 */ __global const uint* baseDepth, __global const int4* targetFullTris, __global const float4* dispVertsIn,
    /* 18..21 */ __global const int4* bodyTris, __global const float4* bodyVerts, __global const int4* clothTris, __global const float4* clothVerts,
    /* 22..24 */ __global const HitRecord* hitRecords, __global const uint* hitCounts, __global VisPxOut* visOut
) {
    int wgId = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    int totalWgs = nEvalFrames * nActiveCams * chunkCands;
    if (wgId >= totalWgs) return;

    int localCid = wgId % chunkCands;
    int rem = wgId / chunkCands;
    int camSlot = rem % nActiveCams;
    int ef = rem / nActiveCams;

    int radarWgId = ef * chunkCands + localCid;
    long outIdx = (long)radarWgId * (long)nActiveCams + (long)camSlot;

    int visSlot = evalToVisSlot[ef];
    uint hitCnt = hitCounts[radarWgId];
    if (visSlot < 0 || hitCnt == 0u) {
        if (lid == 0) {
            VisPxOut z; z.pxA = 0u; z.pxBOnly = 0u;
            visOut[outIdx] = z;
        }
        return;
    }

    int camIdx = activeCamIndices[camSlot];
    int ufr = evalToUnionFrame[ef];
    CamMat cm = camMats[(long)visSlot * 14L + (long)camIdx];
    float3 eye = (float3)(cm.eyeX, cm.eyeY, cm.eyeZ);

    long dispBase = (long)radarWgId * (long)nDispV;
    long bodyVBase = (long)ufr * (long)nBodyVerts;
    long clothVBase = (hasBgCloth != 0) ? ((long)ufr * (long)nBgClothVerts) : 0L;
    long hitBase = (long)radarWgId * (long)maxHitsPerFrame;
    long baseDepthCamOff = ((long)visSlot * 14L + (long)camIdx) * 16384L;

    __local uint lDepth[1024];
    __local uint lMaskA[32];
    __local uint lMaskB[32];
    __local uint lTileMask[1];

    if (lid == 0) lTileMask[0] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 0: Project hit triangles to discover which of the 16 32x32 tiles actually contain hits
    uint myTiles = 0u;
    for (int h = lid; h < (int)hitCnt; h += wgSize) {
        HitRecord rec = hitRecords[hitBase + (long)h];
        float3 p0, p1, p2;
        uint trk = 0u;
        if (!fetch_hit_tri(rec, dispBase, bodyVBase, clothVBase, nTargetFullTris, nBodyTris, nBgClothTris,
                           targetFullTris, dispVertsIn, bodyTris, bodyVerts, clothTris, clothVerts, &p0, &p1, &p2, &trk))
            continue;
        if (!v3_ok(p0) || !v3_ok(p1) || !v3_ok(p2)) continue;
        float bias = (trk == 0u) ? 0.0007f : 0.0005f;
        p0 = apply_cam_bias(p0, eye, bias);
        p1 = apply_cam_bias(p1, eye, bias);
        p2 = apply_cam_bias(p2, eye, bias);
        float4 clipped[6];
        int nOut = clip_tri_near(xform_vp(cm, p0), xform_vp(cm, p1), xform_vp(cm, p2), clipped);
        for (int ct = 0; ct < nOut; ct++) {
            float3 s0, s1, s2;
            float area2;
            if (!project_tri_screen(clipped[ct * 3], clipped[ct * 3 + 1], clipped[ct * 3 + 2], &s0, &s1, &s2, &area2)) continue;
            float mnX = fmin(s0.x, fmin(s1.x, s2.x));
            float mxX = fmax(s0.x, fmax(s1.x, s2.x));
            float mnY = fmin(s0.y, fmin(s1.y, s2.y));
            float mxY = fmax(s0.y, fmax(s1.y, s2.y));
            int x0 = max(0, (int)ceil(mnX - 0.5f));
            int x1 = min(127, (int)floor(mxX - 0.5f));
            int y0 = max(0, (int)ceil(mnY - 0.5f));
            int y1 = min(127, (int)floor(mxY - 0.5f));
            if (x0 > x1 || y0 > y1) continue;
            int tx0 = x0 >> 5, tx1 = x1 >> 5;
            int ty0 = y0 >> 5, ty1 = y1 >> 5;
            for (int ty = ty0; ty <= ty1; ty++) {
                for (int tx = tx0; tx <= tx1; tx++) {
                    myTiles |= (1u << ((ty << 2) + tx));
                }
            }
        }
    }
    if (myTiles != 0u) atomic_or(&lTileMask[0], myTiles);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint activeTiles = lTileMask[0];
    if (activeTiles == 0u) {
        if (lid == 0) {
            VisPxOut z; z.pxA = 0u; z.pxBOnly = 0u;
            visOut[outIdx] = z;
        }
        return;
    }

    uint myPxA = 0u;
    uint myPxB = 0u;

    for (int tileIdx = 0; tileIdx < 16; tileIdx++) {
        if ((activeTiles & (1u << tileIdx)) == 0u) continue;

        int txMin = (tileIdx & 3) << 5;
        int tyMin = (tileIdx >> 2) << 5;
        int txMax = txMin + 31;
        int tyMax = tyMin + 31;
        float fTxMin = (float)txMin, fTxMax = (float)(txMax + 1);
        float fTyMin = (float)tyMin, fTyMax = (float)(tyMax + 1);

        // Coalesced load of pre-baked static background + bg-cloth depth for this 32x32 tile
        long tileDepthBase = baseDepthCamOff + ((long)tileIdx << 10);
        for (int i = lid; i < 1024; i += wgSize) {
            lDepth[i] = baseDepth[tileDepthBase + (long)i];
        }
        if (lid < 32) {
            lMaskA[lid] = 0u;
            lMaskB[lid] = 0u;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Pass 1: Overlay target cloth FULL mesh depth (including root-exempt seam tris) into lDepth
        for (int t = lid; t < nTargetFullTris; t += wgSize) {
            int4 ti = targetFullTris[t];
            float3 p0 = dispVertsIn[dispBase + ti.x].xyz;
            float3 p1 = dispVertsIn[dispBase + ti.y].xyz;
            float3 p2 = dispVertsIn[dispBase + ti.z].xyz;
            if (!v3_ok(p0) || !v3_ok(p1) || !v3_ok(p2)) continue;

            float4 clipped[6];
            int nOut = clip_tri_near(xform_vp(cm, p0), xform_vp(cm, p1), xform_vp(cm, p2), clipped);
            for (int ct = 0; ct < nOut; ct++) {
                float3 s0, s1, s2;
                float area2;
                if (!project_tri_screen(clipped[ct * 3], clipped[ct * 3 + 1], clipped[ct * 3 + 2], &s0, &s1, &s2, &area2)) continue;
                float mnX = fmin(s0.x, fmin(s1.x, s2.x));
                float mxX = fmax(s0.x, fmax(s1.x, s2.x));
                if (mxX < fTxMin || mnX > fTxMax) continue;
                float mnY = fmin(s0.y, fmin(s1.y, s2.y));
                float mxY = fmax(s0.y, fmax(s1.y, s2.y));
                if (mxY < fTyMin || mnY > fTyMax) continue;

                int x0 = max(txMin, (int)ceil(mnX - 0.5f));
                int x1 = min(txMax, (int)floor(mxX - 0.5f));
                int y0 = max(tyMin, (int)ceil(mnY - 0.5f));
                int y1 = min(tyMax, (int)floor(mxY - 0.5f));
                if (x0 > x1 || y0 > y1) continue;

                float invA = 1.0f / area2;
                float e0dx = -(s2.y - s1.y), e0dy = (s2.x - s1.x);
                float e1dx = -(s0.y - s2.y), e1dy = (s0.x - s2.x);
                float e2dx = -(s1.y - s0.y), e2dy = (s1.x - s0.x);

                float pxStart = (float)x0 + 0.5f;
                float pyStart = (float)y0 + 0.5f;
                float e0Row = (s2.x - s1.x) * (pyStart - s1.y) - (s2.y - s1.y) * (pxStart - s1.x);
                float e1Row = (s0.x - s2.x) * (pyStart - s2.y) - (s0.y - s2.y) * (pxStart - s2.x);
                float e2Row = (s1.x - s0.x) * (pyStart - s0.y) - (s1.y - s0.y) * (pxStart - s0.x);

                for (int py = y0; py <= y1; py++) {
                    float e0 = e0Row, e1 = e1Row, e2 = e2Row;
                    int rowOff = (py - tyMin) << 5;
                    for (int px = x0; px <= x1; px++) {
                        if (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                            float z = (e0 * s0.z + e1 * s1.z + e2 * s2.z) * invA;
                            if (z >= 0.0f && z <= 1.0f) {
                                uint zu = as_uint(z + 0.0f);
                                int locIdx = rowOff + (px - txMin);
                                if (zu < lDepth[locIdx]) {
                                    atomic_min(&lDepth[locIdx], zu);
                                }
                            }
                        }
                        e0 += e0dx; e1 += e1dx; e2 += e2dx;
                    }
                    e0Row += e0dy; e1Row += e1dy; e2Row += e2dy;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Pass 2: Rasterize dual-sided biased hit triangles (Track B 0.5mm / Track A 0.7mm) into 2-bitmap masks
        for (int h = lid; h < (int)hitCnt; h += wgSize) {
            HitRecord rec = hitRecords[hitBase + (long)h];
            float3 p0, p1, p2;
            uint trk = 0u;
            if (!fetch_hit_tri(rec, dispBase, bodyVBase, clothVBase, nTargetFullTris, nBodyTris, nBgClothTris,
                               targetFullTris, dispVertsIn, bodyTris, bodyVerts, clothTris, clothVerts, &p0, &p1, &p2, &trk))
                continue;
            if (!v3_ok(p0) || !v3_ok(p1) || !v3_ok(p2)) continue;
            float bias = (trk == 0u) ? 0.0007f : 0.0005f;
            p0 = apply_cam_bias(p0, eye, bias);
            p1 = apply_cam_bias(p1, eye, bias);
            p2 = apply_cam_bias(p2, eye, bias);

            float4 clipped[6];
            int nOut = clip_tri_near(xform_vp(cm, p0), xform_vp(cm, p1), xform_vp(cm, p2), clipped);
            for (int ct = 0; ct < nOut; ct++) {
                float3 s0, s1, s2;
                float area2;
                if (!project_tri_screen(clipped[ct * 3], clipped[ct * 3 + 1], clipped[ct * 3 + 2], &s0, &s1, &s2, &area2)) continue;
                float mnX = fmin(s0.x, fmin(s1.x, s2.x));
                float mxX = fmax(s0.x, fmax(s1.x, s2.x));
                if (mxX < fTxMin || mnX > fTxMax) continue;
                float mnY = fmin(s0.y, fmin(s1.y, s2.y));
                float mxY = fmax(s0.y, fmax(s1.y, s2.y));
                if (mxY < fTyMin || mnY > fTyMax) continue;

                int x0 = max(txMin, (int)ceil(mnX - 0.5f));
                int x1 = min(txMax, (int)floor(mxX - 0.5f));
                int y0 = max(tyMin, (int)ceil(mnY - 0.5f));
                int y1 = min(tyMax, (int)floor(mxY - 0.5f));
                if (x0 > x1 || y0 > y1) continue;

                float invA = 1.0f / area2;
                float e0dx = -(s2.y - s1.y), e0dy = (s2.x - s1.x);
                float e1dx = -(s0.y - s2.y), e1dy = (s0.x - s2.x);
                float e2dx = -(s1.y - s0.y), e2dy = (s1.x - s0.x);

                float pxStart = (float)x0 + 0.5f;
                float pyStart = (float)y0 + 0.5f;
                float e0Row = (s2.x - s1.x) * (pyStart - s1.y) - (s2.y - s1.y) * (pxStart - s1.x);
                float e1Row = (s0.x - s2.x) * (pyStart - s2.y) - (s0.y - s2.y) * (pxStart - s2.x);
                float e2Row = (s1.x - s0.x) * (pyStart - s0.y) - (s1.y - s0.y) * (pxStart - s0.x);

                for (int py = y0; py <= y1; py++) {
                    float e0 = e0Row, e1 = e1Row, e2 = e2Row;
                    int rowOff = (py - tyMin) << 5;
                    for (int px = x0; px <= x1; px++) {
                        if (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) {
                            float z = (e0 * s0.z + e1 * s1.z + e2 * s2.z) * invA;
                            if (z >= 0.0f && z <= 1.0f) {
                                uint zu = as_uint(z + 0.0f);
                                int locIdx = rowOff + (px - txMin);
                                if (zu <= lDepth[locIdx]) {
                                    int wordIdx = locIdx >> 5;
                                    uint bit = 1u << (locIdx & 31);
                                    if (trk == 0u) atomic_or(&lMaskA[wordIdx], bit);
                                    else atomic_or(&lMaskB[wordIdx], bit);
                                }
                            }
                        }
                        e0 += e0dx; e1 += e1dx; e2 += e2dx;
                    }
                    e0Row += e0dy; e1Row += e1dy; e2Row += e2dy;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Deduplicated popcount with Track A overwrite priority (exact parity with Blender RGBA draw order!)
        if (lid < 32) {
            uint mA = lMaskA[lid];
            uint mB = lMaskB[lid];
            myPxA += (uint)popcount(mA);
            myPxB += (uint)popcount(mB & ~mA);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Final 32-lane reduction into lMaskA[0] / lMaskB[0]
    if (lid < 32) {
        lMaskA[lid] = myPxA;
        lMaskB[lid] = myPxB;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lid < off) {
            lMaskA[lid] += lMaskA[lid + off];
            lMaskB[lid] += lMaskB[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        VisPxOut res;
        res.pxA = lMaskA[0];
        res.pxBOnly = lMaskB[0];
        visOut[outIdx] = res;
    }
}
";

    #endregion

    #region Host-Side Camera Matrix Builder, Base Depth Pre-Baker & Chunk Dispatch

    internal sealed class VisKernelSet : IDisposable {
        public IntPtr Program, KernelClear, KernelBake, KernelScan;
        public long BuildMs;
        public ulong ScanStaticLocalBytes;

        public VisKernelSet(ClothQaGpuBatch.OpenClDeviceContext dev) {
            var sw = Stopwatch.StartNew();
            try {
                Program = dev.BuildExtraProgram(VisKernelSource, "", out _);
                KernelClear = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_vis_clear_u32", out int e0);
                ClothQaGpuBatch.Cl.Check(e0, "clCreateKernel(gpu_vis_clear_u32)");
                KernelBake = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_vis_bake_base_depth", out int e1);
                ClothQaGpuBatch.Cl.Check(e1, "clCreateKernel(gpu_vis_bake_base_depth)");
                KernelScan = ClothQaGpuBatch.Cl.clCreateKernel(Program, "gpu_vis_scan_wg", out int e2);
                ClothQaGpuBatch.Cl.Check(e2, "clCreateKernel(gpu_vis_scan_wg)");
                if (ClothQaGpuBatch.Cl.clGetKernelWorkGroupInfo(KernelScan, dev.Device, ClothQaGpuBatch.Cl.KERNEL_LOCAL_MEM_SIZE, 8, out ulong lmem, out _) == ClothQaGpuBatch.Cl.SUCCESS)
                    ScanStaticLocalBytes = lmem;
                if (dev.LocalMemBytes > 0 && ScanStaticLocalBytes > dev.LocalMemBytes) {
                    throw new InvalidOperationException($"gpu_vis_scan_wg static __local ({ScanStaticLocalBytes} B) exceeds OpenCL device local memory ({dev.LocalMemBytes} B).");
                }
            } catch {
                Dispose();
                throw;
            }
            sw.Stop();
            BuildMs = sw.ElapsedMilliseconds;
        }

        public void Dispose() {
            if (KernelClear != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelClear); KernelClear = IntPtr.Zero; }
            if (KernelBake != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelBake); KernelBake = IntPtr.Zero; }
            if (KernelScan != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseKernel(KernelScan); KernelScan = IntPtr.Zero; }
            if (Program != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseProgram(Program); Program = IntPtr.Zero; }
        }
    }

    internal sealed class VisHostPack : IDisposable {
        public int UnionTotalFrames;
        public int NVisSlots;
        public int NTargetFullTris;
        public int[] UnionToVisSlot;       // [UnionTotalFrames] -> 0..NVisSlots-1 or -1
        public int[] VisSlotToUnionFrame;  // [NVisSlots] -> ufr
        public int RequestedFullVisStride;
        public int EffectiveFullVisStride;
        public bool IncludesShortFrames;

        public IntPtr BufCamMats;          // [NVisSlots * 14] GpuCamMat (80B)
        public IntPtr BufBaseDepth;        // [NVisSlots * 14 * 16384] uint32
        public IntPtr BufTargetFullTris;   // [NTargetFullTris] GpuInt4
        public IntPtr BufCamSubset4;       // [4] int
        public IntPtr BufCamSubset6;       // [6] int
        public IntPtr BufCamSubset14;      // [14] int

        public double BaseDepthMB;
        public long BakeMs;

        public IntPtr GetCamSubsetBuffer(int camCount, out int[] camIndices) {
            if (camCount == 4) { camIndices = ResolveCameraSubset(4); return BufCamSubset4; }
            if (camCount == 6) { camIndices = ResolveCameraSubset(6); return BufCamSubset6; }
            camIndices = ResolveCameraSubset(14);
            return BufCamSubset14;
        }

        static void Rel(ref IntPtr p) { if (p != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(p); p = IntPtr.Zero; } }
        public void Dispose() {
            Rel(ref BufCamMats);
            Rel(ref BufBaseDepth);
            Rel(ref BufTargetFullTris);
            Rel(ref BufCamSubset4);
            Rel(ref BufCamSubset6);
            Rel(ref BufCamSubset14);
        }
    }

    internal static GpuCamMat BuildCamMatFlver(Vector3 anchorFlver, double dScale, CamDef cam) {
        // Convert anchor from FLVER Y-up (x, y, z) to Blender Z-up (x, z, y)
        double ax = anchorFlver.X, ay = anchorFlver.Z, az = anchorFlver.Y;
        double yaw = cam.YawDeg * (Math.PI / 180.0);
        double pitch = cam.PitchDeg * (Math.PI / 180.0);
        double dist = cam.DistM * dScale;

        double ox = Math.Sin(yaw) * Math.Cos(pitch) * dist;
        double oy = Math.Cos(yaw) * Math.Cos(pitch) * dist;
        double oz = Math.Sin(pitch) * dist;

        double ex = ax + ox, ey = ay + oy, ez = az + oz;

        // fwd = normalize(target - eye)
        double fx = ax - ex, fy = ay - ey, fz = az - ez;
        double fLen2 = fx * fx + fy * fy + fz * fz;
        if (fLen2 < 1e-10) { fx = 0.0; fy = -1.0; fz = 0.0; }
        else { double inv = 1.0 / Math.Sqrt(fLen2); fx *= inv; fy *= inv; fz *= inv; }

        // right = normalize(cross(fwd, (0, 0, 1))) = normalize((fy, -fx, 0))
        double rx = fy, ry = -fx, rz = 0.0;
        double rLen2 = rx * rx + ry * ry;
        if (rLen2 < 1e-8) { rx = 1.0; ry = 0.0; rz = 0.0; }
        else { double inv = 1.0 / Math.Sqrt(rLen2); rx *= inv; ry *= inv; }

        // true_up = normalize(cross(right, fwd))
        double ux = ry * fz - rz * fy;
        double uy = rz * fx - rx * fz;
        double uz = rx * fy - ry * fx;
        double uLen = Math.Sqrt(ux * ux + uy * uy + uz * uz);
        if (uLen > 1e-12) { double inv = 1.0 / uLen; ux *= inv; uy *= inv; uz *= inv; }

        double fProj = 1.0 / Math.Tan(cam.FovDeg * (Math.PI / 180.0) * 0.5);
        double near = NearPlane, far = FarPlane;
        double A = (far + near) / (near - far);
        double B = (2.0 * far * near) / (near - far);

        double dotRE = rx * ex + ry * ey + rz * ez;
        double dotUE = ux * ex + uy * ey + uz * ez;
        double dotFE = fx * ex + fy * ey + fz * ez;

        // VP_bl rows (column-vector multiply M * P_bl):
        //   row0 = (f*rx, f*ry, f*rz, -f*dotRE)
        //   row1 = (f*ux, f*uy, f*uz, -f*dotUE)
        //   row2 = (-A*fx, -A*fy, -A*fz, A*dotFE + B)
        //   row3 = (fx, fy, fz, -dotFE)
        // Right-multiply by SwapYZ (P_bl = (x_f, z_f, y_f)) => swap column 1 and column 2 of every row!
        return new GpuCamMat {
            M00 = (float)(fProj * rx),  M01 = (float)(fProj * rz),  M02 = (float)(fProj * ry),  M03 = (float)(-fProj * dotRE),
            M10 = (float)(fProj * ux),  M11 = (float)(fProj * uz),  M12 = (float)(fProj * uy),  M13 = (float)(-fProj * dotUE),
            M20 = (float)(-A * fx),     M21 = (float)(-A * fz),     M22 = (float)(-A * fy),     M23 = (float)(A * dotFE + B),
            M30 = (float)fx,            M31 = (float)fz,            M32 = (float)fy,            M33 = (float)(-dotFE),
            EyeX = (float)ex,           EyeY = (float)ez,           EyeZ = (float)ey,           Pad = 0f,
        };
    }

    internal static VisHostPack BuildAndBakeBaseDepth(
        ClothQaGpuBatch.OpenClDeviceContext dev,
        VisKernelSet vks,
        List<ClothQaGpuRadar.BgMeshData> allBgMeshes,
        int[] targetFullTris,
        Vector3[] unionPelvis,
        Vector3[] targetRefBBoxMin,
        Vector3[] targetRefBBoxMax,
        int unionTotalFrames,
        int[] shortEvalToUnion,
        int[] fullEvalToUnion,
        int requestedFullVisStride,
        bool includeShortFrames,
        ParallelOptions pOpts)
    {
        var sw = Stopwatch.StartNew();
        int reqFullStride = Math.Clamp(requestedFullVisStride, 1, 4);
        int effFullStride = reqFullStride;

        bool[] MarkNeeded(int fStride) {
            var need = new bool[unionTotalFrames];
            if (includeShortFrames && shortEvalToUnion != null) {
                for (int i = 0; i < shortEvalToUnion.Length; i++) {
                    int u = shortEvalToUnion[i];
                    if (u >= 0 && u < unionTotalFrames) need[u] = true;
                }
            }
            if (fullEvalToUnion != null && fullEvalToUnion.Length > 0) {
                for (int ef = 0; ef < fullEvalToUnion.Length; ef++) {
                    if ((ef % fStride) != 0) continue;
                    int u = fullEvalToUnion[ef];
                    if (u >= 0 && u < unionTotalFrames) need[u] = true;
                }
            } else if (shortEvalToUnion != null) {
                for (int ef = 0; ef < shortEvalToUnion.Length; ef++) {
                    if ((ef % fStride) != 0) continue;
                    int u = shortEvalToUnion[ef];
                    if (u >= 0 && u < unionTotalFrames) need[u] = true;
                }
            }
            return need;
        }

        // Device-aware base_depth VRAM guardrail (respects 8GB/12GB GPU 25% CL_DEVICE_MAX_MEM_ALLOC_SIZE hard limit) [Antigravity]
        long devAllocCap = dev.MaxMemAllocBytes > 0 ? (long)(dev.MaxMemAllocBytes * 0.70) : MaxAutoBaseDepthBytes;
        long devGlobalCap = dev.GlobalMemBytes > 0 ? (long)(dev.GlobalMemBytes * 0.25) : MaxAutoBaseDepthBytes;
        long effectiveMaxBytes = Math.Max(64L * 1024L * 1024L, Math.Min(MaxAutoBaseDepthBytes, Math.Min(devAllocCap, devGlobalCap)));

        var needMask = MarkNeeded(effFullStride);
        int nVisSlots = 0;
        for (int i = 0; i < unionTotalFrames; i++) if (needMask[i]) nVisSlots++;

        long bytesPerSlot = (long)NumCams14 * PixelsPerCam * 4L; // 896 KB
        while ((long)nVisSlots * bytesPerSlot > effectiveMaxBytes && effFullStride < 4) {
            effFullStride++;
            needMask = MarkNeeded(effFullStride);
            nVisSlots = 0;
            for (int i = 0; i < unionTotalFrames; i++) if (needMask[i]) nVisSlots++;
        }
        if (effFullStride > reqFullStride) {
            Console.Error.WriteLine(
                $"[GPU-VIS] base_depth exceeded device-safe limit ({effectiveMaxBytes / (1024 * 1024)} MB; " +
                $"maxAlloc={dev.MaxMemAllocBytes / (1024 * 1024)} MB) at stride={reqFullStride}; " +
                $"auto-tightened vis_frame_stride to {effFullStride} ({nVisSlots} cached frames, {(long)nVisSlots * bytesPerSlot / (1024.0 * 1024.0):F1} MB).");
        }
        if ((long)nVisSlots * bytesPerSlot > effectiveMaxBytes) {
            throw new InvalidOperationException(
                $"base_depth still requires {(long)nVisSlots * bytesPerSlot / (1024.0 * 1024.0):F1} MB even at stride={effFullStride} " +
                $"(device-safe limit={effectiveMaxBytes / (1024 * 1024)} MB, maxAlloc={dev.MaxMemAllocBytes / (1024 * 1024)} MB).");
        }

        var unionToVisSlot = new int[unionTotalFrames];
        Array.Fill(unionToVisSlot, -1);
        var visSlotToUnion = new int[Math.Max(1, nVisSlots)];
        int sCur = 0;
        for (int u = 0; u < unionTotalFrames; u++) {
            if (needMask[u]) {
                unionToVisSlot[u] = sCur;
                visSlotToUnion[sCur] = u;
                sCur++;
            }
        }

        // Pack FULL unpruned background triangles (static body + ALL background cloth, ignoring root exemption)
        int totalBgV = 0, totalBgT = 0;
        foreach (var bm in allBgMeshes) {
            totalBgV += bm.NumVerts;
            totalBgT += bm.NumTris;
        }
        var bgFullTris = new ClothQaGpuRadar.GpuInt4[Math.Max(1, totalBgT)];
        int vOff = 0, tOff = 0;
        foreach (var bm in allBgMeshes) {
            for (int t = 0; t < bm.NumTris; t++) {
                bgFullTris[tOff++] = new ClothQaGpuRadar.GpuInt4(
                    bm.Tris[t * 3 + 0] + vOff,
                    bm.Tris[t * 3 + 1] + vOff,
                    bm.Tris[t * 3 + 2] + vOff,
                    0);
            }
            vOff += bm.NumVerts;
        }

        // Compute per-visSlot adaptive camera scale using reference target bbox + static/bg meshes.
        // Note (by design): fixing camera scale to reference pose keeps candidate comparisons apples-to-apples
        // (preventing wildly billowing candidates from zooming the camera out to shrink pixel area), whereas
        // Blender's per-candidate dynamic bbox can differ slightly on extreme billowing frames. [Antigravity]
        var camMats = new GpuCamMat[Math.Max(1, nVisSlots * NumCams14)];
        if (nVisSlots > 0) {
            Parallel.For(0, nVisSlots, pOpts, slot => {
                int ufr = visSlotToUnion[slot];
                Vector3 mn = new(float.PositiveInfinity), mx = new(float.NegativeInfinity);
                if (targetRefBBoxMin != null && ufr < targetRefBBoxMin.Length) {
                    mn = Vector3.Min(mn, targetRefBBoxMin[ufr]);
                    mx = Vector3.Max(mx, targetRefBBoxMax[ufr]);
                }
                foreach (var bm in allBgMeshes) {
                    int fOff = ufr * bm.NumVerts * 3;
                    var vf = bm.VertsFlat;
                    for (int i = 0; i < bm.NumVerts; i++) {
                        int k = fOff + i * 3;
                        float x = vf[k], y = vf[k + 1], z = vf[k + 2];
                        if (x < mn.X) mn.X = x; if (x > mx.X) mx.X = x;
                        if (y < mn.Y) mn.Y = y; if (y > mx.Y) mx.Y = y;
                        if (z < mn.Z) mn.Z = z; if (z > mx.Z) mx.Z = z;
                    }
                }
                double dScale = 1.0;
                if (float.IsFinite(mn.X) && float.IsFinite(mx.X)) {
                    double dx = mx.X - mn.X, dy = mx.Y - mn.Y, dz = mx.Z - mn.Z;
                    double halfExt = 0.5 * Math.Sqrt(dx * dx + dy * dy + dz * dz);
                    if (halfExt > 1.15) dScale = Math.Min(1.8, halfExt / 1.15);
                }
                Vector3 anchor = (unionPelvis != null && ufr < unionPelvis.Length) ? unionPelvis[ufr] : new Vector3(0f, 0.90f, 0f);
                int cBase = slot * NumCams14;
                for (int c = 0; c < NumCams14; c++) {
                    camMats[cBase + c] = BuildCamMatFlver(anchor, dScale, Cameras14[c]);
                }
            });
        }

        // Pack target cloth FULL triangles (original FLVER indices, including root-exempt seam tris!)
        int nTgtFullT = targetFullTris.Length / 3;
        var tgtFullArr = new ClothQaGpuRadar.GpuInt4[Math.Max(1, nTgtFullT)];
        for (int t = 0; t < nTgtFullT; t++) {
            tgtFullArr[t] = new ClothQaGpuRadar.GpuInt4(
                targetFullTris[t * 3 + 0],
                targetFullTris[t * 3 + 1],
                targetFullTris[t * 3 + 2],
                t);
        }

        ulong ro = ClothQaGpuBatch.Cl.MEM_READ_ONLY;
        long totalDepthUints = Math.Max(1L, (long)nVisSlots * NumCams14 * PixelsPerCam);
        long baseDepthBytes = totalDepthUints * 4L;
        IntPtr bCamMats = IntPtr.Zero, bTgtFull = IntPtr.Zero, bSub4 = IntPtr.Zero, bSub6 = IntPtr.Zero, bSub14 = IntPtr.Zero, bBaseDepth = IntPtr.Zero;
        static void RelBuf(ref IntPtr p) { if (p != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(p); p = IntPtr.Zero; } }
        try {
            bCamMats = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, camMats);
            bTgtFull = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, tgtFullArr);
            bSub4 = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, ResolveCameraSubset(4));
            bSub6 = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, ResolveCameraSubset(6));
            bSub14 = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, ResolveCameraSubset(14));
            bBaseDepth = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_WRITE, (nuint)baseDepthBytes);

            // Step 1: Clear bBaseDepth to 0x3F800000u (1.0f)
            {
                IntPtr kc = vks.KernelClear;
                long cnt = totalDepthUints;
                uint fillV = 0x3F800000u; // IEEE-754 +1.0f
                nuint ptrSz = (nuint)IntPtr.Size;
                ClothQaGpuBatch.Cl.Check(ClSetArgLong(kc, 0, ref cnt), "kclr0");
                ClothQaGpuBatch.Cl.Check(ClSetArgUInt(kc, 1, ref fillV), "kclr1");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kc, 2, ptrSz, ref bBaseDepth), "kclr2");
                long gClr = ((totalDepthUints + 255L) / 256L) * 256L;
                IntPtr evClr = IntPtr.Zero;
                try {
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, kc, 1, IntPtr.Zero, new[] { (nuint)gClr }, new[] { (nuint)256 }, 0, IntPtr.Zero, out evClr), "enqClr");
                    ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(1, new[] { evClr }), "waitClr");
                } finally {
                    if (evClr != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseEvent(evClr);
                }
            }

            // Step 2: Stream-bake FULL background meshes into bBaseDepth in small transient chunks (0 MB permanent bg vertex VRAM!)
            if (nVisSlots > 0 && totalBgT > 0 && totalBgV > 0) {
                int bakeChunk = Math.Clamp((int)((48L * 1024L * 1024L) / Math.Max(16L, (long)totalBgV * 16L)), 4, 64);
                IntPtr bBgTris = IntPtr.Zero, bBgVertsChunk = IntPtr.Zero;
                var hostChunk = new ClothQaGpuBatch.GpuFloat4[(long)bakeChunk * totalBgV];
                try {
                    bBgTris = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ro, bgFullTris);
                    bBgVertsChunk = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ro, (nuint)((long)bakeChunk * totalBgV * 16L));
                    nuint ptrSz = (nuint)IntPtr.Size;
                    IntPtr kb = vks.KernelBake;
                    for (int sOff = 0; sOff < nVisSlots; sOff += bakeChunk) {
                        int curS = Math.Min(bakeChunk, nVisSlots - sOff);
                        Parallel.For(0, curS, pOpts, ls => {
                            int ufr = visSlotToUnion[sOff + ls];
                            long dstBase = (long)ls * totalBgV;
                            int mVOff = 0;
                            foreach (var bm in allBgMeshes) {
                                int srcBase = ufr * bm.NumVerts * 3;
                                var vf = bm.VertsFlat;
                                for (int i = 0; i < bm.NumVerts; i++) {
                                    int k = srcBase + i * 3;
                                    hostChunk[dstBase + mVOff + i] = new ClothQaGpuBatch.GpuFloat4(vf[k], vf[k + 1], vf[k + 2], 0f);
                                }
                                mVOff += bm.NumVerts;
                            }
                        });
                        var hPin = GCHandle.Alloc(hostChunk, GCHandleType.Pinned);
                        try {
                            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueWriteBuffer(
                                dev.Queue, bBgVertsChunk, 1, 0, (nuint)((long)curS * totalBgV * 16L),
                                hPin.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "wrBgVisChunk");
                        } finally { hPin.Free(); }

                        int v;
                        v = curS; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 0, 4, ref v), "kb0");
                        v = sOff; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 1, 4, ref v), "kb1");
                        v = totalBgV; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 2, 4, ref v), "kb2");
                        v = totalBgT; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 3, 4, ref v), "kb3");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 4, ptrSz, ref bCamMats), "kb4");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 5, ptrSz, ref bBgTris), "kb5");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 6, ptrSz, ref bBgVertsChunk), "kb6");
                        ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(kb, 7, ptrSz, ref bBaseDepth), "kb7");

                        var gws = new[] { (nuint)((long)curS * NumCams14 * 128L) };
                        var lws = new[] { (nuint)128 };
                        IntPtr evBake = IntPtr.Zero;
                        try {
                            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, kb, 1, IntPtr.Zero, gws, lws, 0, IntPtr.Zero, out evBake), "enqBake");
                            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(1, new[] { evBake }), "waitBake");
                        } finally {
                            if (evBake != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseEvent(evBake);
                        }
                    }
                } finally {
                    RelBuf(ref bBgVertsChunk);
                    RelBuf(ref bBgTris);
                }
            }
        } catch {
            RelBuf(ref bBaseDepth);
            RelBuf(ref bSub14);
            RelBuf(ref bSub6);
            RelBuf(ref bSub4);
            RelBuf(ref bTgtFull);
            RelBuf(ref bCamMats);
            throw;
        }

        sw.Stop();
        return new VisHostPack {
            UnionTotalFrames = unionTotalFrames,
            NVisSlots = nVisSlots,
            NTargetFullTris = nTgtFullT,
            UnionToVisSlot = unionToVisSlot,
            VisSlotToUnionFrame = visSlotToUnion,
            RequestedFullVisStride = reqFullStride,
            EffectiveFullVisStride = effFullStride,
            IncludesShortFrames = includeShortFrames,
            BufCamMats = bCamMats,
            BufBaseDepth = bBaseDepth,
            BufTargetFullTris = bTgtFull,
            BufCamSubset4 = bSub4,
            BufCamSubset6 = bSub6,
            BufCamSubset14 = bSub14,
            BaseDepthMB = baseDepthBytes / (1024.0 * 1024.0),
            BakeMs = sw.ElapsedMilliseconds,
        };
    }

    [DllImport("OpenCL.dll", EntryPoint = "clSetKernelArg")]
    static extern int ClSetArgLong(IntPtr kernel, uint argIndex, nuint argSize, ref long argValue);
    static int ClSetArgLong(IntPtr kernel, uint argIndex, ref long argValue) => ClSetArgLong(kernel, argIndex, 8, ref argValue);

    [DllImport("OpenCL.dll", EntryPoint = "clSetKernelArg")]
    static extern int ClSetArgUInt(IntPtr kernel, uint argIndex, nuint argSize, ref uint argValue);
    static int ClSetArgUInt(IntPtr kernel, uint argIndex, ref uint argValue) => ClSetArgUInt(kernel, argIndex, 4, ref argValue);

    internal sealed class VisChunkCollector : IDisposable {
        public readonly int NCands;
        public readonly int NEvalFrames;
        public readonly int NActiveCams;
        public readonly int[] ActiveCamIndices;
        public readonly int[] EvalToVisSlot;
        IntPtr _bufEvalToVisSlot;
        public IntPtr BufEvalToVisSlot => _bufEvalToVisSlot;
        public readonly IntPtr BufCamSubset;
        public readonly GpuVisPxOut[] OutByCandFrameCam; // [nC * nEf * nActiveCams]

        IntPtr _bChunkOut = IntPtr.Zero;
        int _chunkOutCap = 0;
        GpuVisPxOut[] _hostChunkBuf;
        public double KernelMs;
        public double ReadMs;

        public VisChunkCollector(
            ClothQaGpuBatch.OpenClDeviceContext dev,
            VisHostPack vpack,
            int nCands,
            int[] viewEvalToUnion,
            int visFrameStride,
            int activeCamCount)
        {
            NCands = nCands;
            NEvalFrames = viewEvalToUnion.Length;
            BufCamSubset = vpack.GetCamSubsetBuffer(activeCamCount, out ActiveCamIndices);
            NActiveCams = ActiveCamIndices.Length;
            int effStride = Math.Max(1, visFrameStride);
            EvalToVisSlot = new int[Math.Max(1, NEvalFrames)];
            for (int ef = 0; ef < NEvalFrames; ef++) {
                if ((ef % effStride) != 0) { EvalToVisSlot[ef] = -1; continue; }
                int ufr = viewEvalToUnion[ef];
                EvalToVisSlot[ef] = (ufr >= 0 && ufr < vpack.UnionToVisSlot.Length) ? vpack.UnionToVisSlot[ufr] : -1;
            }
            _bufEvalToVisSlot = ClothQaGpuBatch.Cl.CreateBufferFromArray(dev.Context, ClothQaGpuBatch.Cl.MEM_READ_ONLY, EvalToVisSlot);
            OutByCandFrameCam = new GpuVisPxOut[(long)Math.Max(1, nCands) * Math.Max(1, NEvalFrames) * Math.Max(1, NActiveCams)];
        }

        public void DispatchChunk(
            ClothQaGpuBatch.OpenClDeviceContext dev,
            VisKernelSet vks,
            VisHostPack vpack,
            ClothQaGpuRadar.GpuRadarHostPack rpack,
            IntPtr bufEvalToUnion,
            int cStart, int curC, int nEf, int maxHitsPerFrame,
            IntPtr bDisp, IntPtr bHitRecs, IntPtr bHitCnts)
        {
            if (NActiveCams <= 0 || curC <= 0 || nEf <= 0) return;
            int totalItems = curC * nEf * NActiveCams;
            if (totalItems > _chunkOutCap || _bChunkOut == IntPtr.Zero) {
                if (_bChunkOut != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseMemObject(_bChunkOut);
                _bChunkOut = ClothQaGpuBatch.Cl.CreateEmptyBuffer(dev.Context, ClothQaGpuBatch.Cl.MEM_WRITE_ONLY, (nuint)((long)totalItems * 8L));
                _hostChunkBuf = new GpuVisPxOut[totalItems];
                _chunkOutCap = totalItems;
            }

            nuint ptrSz = (nuint)IntPtr.Size;
            IntPtr ks = vks.KernelScan;
            int v;
            IntPtr b;
            v = curC; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 0, 4, ref v), "kv0");
            v = nEf; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 1, 4, ref v), "kv1");
            v = NActiveCams; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 2, 4, ref v), "kv2");
            v = rpack.NDispV; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 3, 4, ref v), "kv3");
            v = vpack.NTargetFullTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 4, 4, ref v), "kv4");
            v = rpack.BodyTrack.NumVertsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 5, 4, ref v), "kv5");
            v = rpack.BodyTrack.TotalTrisUnique; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 6, 4, ref v), "kv6");
            v = rpack.ClothTrack.NumVertsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 7, 4, ref v), "kv7");
            v = rpack.ClothTrack.TotalTrisUnique; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 8, 4, ref v), "kv8");
            v = rpack.HasBgCloth ? 1 : 0; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 9, 4, ref v), "kv9");
            v = maxHitsPerFrame; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 10, 4, ref v), "kv10");
            b = BufCamSubset; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 11, ptrSz, ref b), "kv11");
            b = bufEvalToUnion; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 12, ptrSz, ref b), "kv12");
            b = BufEvalToVisSlot; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 13, ptrSz, ref b), "kv13");
            b = vpack.BufCamMats; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 14, ptrSz, ref b), "kv14");
            b = vpack.BufBaseDepth; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 15, ptrSz, ref b), "kv15");
            b = vpack.BufTargetFullTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 16, ptrSz, ref b), "kv16");
            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 17, ptrSz, ref bDisp), "kv17");
            b = rpack.BodyTrack.BufUniqueTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 18, ptrSz, ref b), "kv18");
            b = rpack.BodyTrack.BufEvalVerts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 19, ptrSz, ref b), "kv19");
            b = rpack.ClothTrack.BufUniqueTris; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 20, ptrSz, ref b), "kv20");
            b = rpack.ClothTrack.BufEvalVerts; ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 21, ptrSz, ref b), "kv21");
            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 22, ptrSz, ref bHitRecs), "kv22");
            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 23, ptrSz, ref bHitCnts), "kv23");
            ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clSetKernelArg(ks, 24, ptrSz, ref _bChunkOut), "kv24");

            var gws = new[] { (nuint)((long)totalItems * 128L) };
            var lws = new[] { (nuint)128 };
            IntPtr evVis = IntPtr.Zero;
            try {
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueNDRangeKernel(dev.Queue, ks, 1, IntPtr.Zero, gws, lws, 0, IntPtr.Zero, out evVis), "enqVisScan");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clWaitForEvents(1, new[] { evVis }), "waitVisScan");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evVis, ClothQaGpuBatch.Cl.PROFILING_COMMAND_START, 8, out ulong t0, out _), "pv0");
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clGetEventProfilingInfo(evVis, ClothQaGpuBatch.Cl.PROFILING_COMMAND_END, 8, out ulong t1, out _), "pv1");
                KernelMs += (t1 >= t0 ? (t1 - t0) : 0UL) / 1e6;
            } finally {
                if (evVis != IntPtr.Zero) ClothQaGpuBatch.Cl.clReleaseEvent(evVis);
            }

            var swRd = Stopwatch.StartNew();
            var hPin = GCHandle.Alloc(_hostChunkBuf, GCHandleType.Pinned);
            try {
                ClothQaGpuBatch.Cl.Check(ClothQaGpuBatch.Cl.clEnqueueReadBuffer(
                    dev.Queue, _bChunkOut, 1, 0, (nuint)((long)totalItems * 8L),
                    hPin.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "rdVisOut");
            } finally { hPin.Free(); }
            swRd.Stop();
            ReadMs += swRd.Elapsed.TotalMilliseconds;

            // Unpack from radarWgId=(ef*curC+lc) -> OutByCandFrameCam[(cand*nEf + ef)*nActiveCams + camSlot]
            for (int ef = 0; ef < nEf; ef++) {
                int efOff = ef * curC;
                for (int lc = 0; lc < curC; lc++) {
                    int srcBase = (efOff + lc) * NActiveCams;
                    int dstBase = ((cStart + lc) * nEf + ef) * NActiveCams;
                    for (int s = 0; s < NActiveCams; s++) {
                        OutByCandFrameCam[dstBase + s] = _hostChunkBuf[srcBase + s];
                    }
                }
            }
        }

        public void Dispose() {
            if (_bChunkOut != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(_bChunkOut); _bChunkOut = IntPtr.Zero; }
            if (_bufEvalToVisSlot != IntPtr.Zero) { ClothQaGpuBatch.Cl.clReleaseMemObject(_bufEvalToVisSlot); _bufEvalToVisSlot = IntPtr.Zero; }
        }
    }

    #endregion

    #region 1:1 Statistical Aggregation (Exact Parity with gpu_visibility_scan.py & cloth_opt_gpu_worker.py)

    internal readonly struct VisClipDesc {
        public readonly string Name;
        public readonly int StartFrame;
        public readonly int NumFrames;
        public readonly bool IsIdle;
        public readonly int EvalStartIdx;
        public readonly int EvalCount;

        public VisClipDesc(string name, int startFrame, int numFrames, bool isIdle, int evalStartIdx, int evalCount) {
            Name = name; StartFrame = startFrame; NumFrames = numFrames; IsIdle = isIdle;
            EvalStartIdx = evalStartIdx; EvalCount = evalCount;
        }
    }

    static double ComputeCvar05(List<double> vals) {
        int n = vals.Count;
        if (n == 0) return 0.0;
        int k = Math.Max(1, (int)Math.Ceiling(0.05 * n));
        var sorted = vals.ToArray();
        Array.Sort(sorted);
        double sum = 0.0;
        for (int i = n - k; i < n; i++) sum += sorted[i];
        return sum / k;
    }

    static double ComputePercentile(List<double> vals, double pct) {
        int n = vals.Count;
        if (n == 0) return 0.0;
        var sorted = vals.ToArray();
        Array.Sort(sorted);
        double idx = Math.Clamp(pct, 0.0, 100.0) / 100.0 * (n - 1);
        int lo = (int)Math.Floor(idx);
        int hi = Math.Min(n - 1, lo + 1);
        double t = idx - lo;
        return sorted[lo] * (1.0 - t) + sorted[hi] * t;
    }

    static (double eventScore, double ge4Ratio, int eventCount) ComputeStreakStats(List<double> vals, int effStride, double idleFloor) {
        int n = vals.Count;
        if (n == 0) return (0.0, 0.0, 0);
        int minRun = Math.Max(2, (int)Math.Round(4.0 / Math.Max(1, effStride)));
        double thresh = Math.Max(8.0, idleFloor * 1.6);
        double sustainedSum = 0.0;
        int sustainedCnt = 0;
        int eventCnt = 0;
        int i = 0;
        while (i < n) {
            if (vals[i] < thresh) { i++; continue; }
            int j = i + 1;
            while (j < n && vals[j] >= thresh) j++;
            int runLen = j - i;
            if (runLen >= minRun) {
                for (int k = i; k < j; k++) sustainedSum += vals[k];
                sustainedCnt += runLen;
                eventCnt++;
            }
            i = j;
        }
        return (sustainedSum / n, (double)sustainedCnt / n, eventCnt);
    }

    internal static object BuildCandidateVisibilityResult(
        string targetClothName,
        string preset,
        string deviceName,
        int totalFrames,
        int effFrameStride,
        VisClipDesc[] clips,
        int[] evalLocalFrameInClip,
        int[] evalToVisSlot,
        int[] activeCamIndices,
        GpuVisPxOut[] candVisPx, // slice length = nEf * nActiveCams
        int candOffsetInAll,
        int nEf,
        double perCandElapsedMs,
        bool returnFrameScores)
    {
        int nCams = activeCamIndices.Length;
        var allW = GetPresetWeights(preset);
        double effDensityAll14 = 0.0;
        for (int c = 0; c < NumCams14; c++) {
            double invD = 3.0 / Math.Max(0.2, Cameras14[c].DistM);
            effDensityAll14 += allW[c] * invD * invD;
        }
        double effDensityActive = 0.0;
        var activeW = new double[nCams];
        for (int s = 0; s < nCams; s++) {
            int ci = activeCamIndices[s];
            activeW[s] = allW[ci];
            double invD = 3.0 / Math.Max(0.2, Cameras14[ci].DistM);
            effDensityActive += activeW[s] * invD * invD;
        }
        // Preserve exact 0.15 when all 14 cameras are active; for 4/6-cam Stage 1 subsets, normalize by
        // perspective pixel-area density expectation w_i * (3.0 / dist_i)^2 to prevent 1.7m close-up over-amplification! [Antigravity]
        double sumScale = (nCams == NumCams14) ? 0.15 : (0.15 * (effDensityAll14 / Math.Max(1e-6, effDensityActive)));

        // Map each evalFrame -> logical global frame & clip index
        var efGlobalFrame = new int[nEf];
        var efClipIdx = new int[nEf];
        for (int ci = 0; ci < clips.Length; ci++) {
            var cl = clips[ci];
            int endEf = cl.EvalStartIdx + cl.EvalCount;
            for (int ef = cl.EvalStartIdx; ef < endEf && ef < nEf; ef++) {
                efGlobalFrame[ef] = cl.StartFrame + evalLocalFrameInClip[ef];
                efClipIdx[ef] = ci;
            }
        }

        // Per-evalFrame arrays
        var fScores = new double[nEf];
        var fBodyScores = new double[nEf];
        var fClothRawScores = new double[nEf];
        var fBodyPx = new int[nEf];
        var fClothPx = new int[nEf];
        var fWorstCam = new int[nEf];
        var fBodyWorstCam = new int[nEf];
        var fClothWorstCam = new int[nEf];
        var fBodyPeakPx = new int[nEf];
        var fClothPeakPx = new int[nEf];
        var fBodyVisCams = new int[nEf];
        var fClothVisCams = new int[nEf];
        Array.Fill(fWorstCam, -1);
        Array.Fill(fBodyWorstCam, -1);
        Array.Fill(fClothWorstCam, -1);

        var sampledScores = new List<double>(nEf);
        var sampledBody = new List<double>(nEf);
        var sampledCloth = new List<double>(nEf);
        var sampledBodyPx = new List<int>(nEf);
        var sampledClothPx = new List<int>(nEf);
        var sampledIsIdle = new List<bool>(nEf);

        int framesRendered = 0;
        int visibleFrames = 0, bodyVisibleFrames = 0, clothVisibleFrames = 0;
        double peakVis = 0.0, peakBody = 0.0, peakCloth = 0.0;
        int peakFrame = 0;

        for (int ef = 0; ef < nEf; ef++) {
            if (evalToVisSlot[ef] < 0) continue;
            int baseIdx = (candOffsetInAll * nEf + ef) * nCams;

            double maxTot = 0.0, sumTot = 0.0;
            int bestTotSlot = 0;
            double maxBody = 0.0, sumBody = 0.0;
            int bestBodySlot = 0;
            double maxCloth = 0.0, sumCloth = 0.0;
            int bestClothSlot = 0;
            int bodyVisC = 0, clothVisC = 0;
            bool anyPx = false;

            for (int s = 0; s < nCams; s++) {
                var px = candVisPx[baseIdx + s];
                double w = activeW[s];
                uint pA = px.PxA;
                uint pB = px.PxBOnly;
                if (pA > 0u) { bodyVisC++; anyPx = true; }
                if (pB > 0u) { clothVisC++; anyPx = true; }

                double cb = pA * w;
                double cc = pB * w;
                double ct = (pA + TrackBWeight * pB) * w;

                sumBody += cb;
                if (cb > maxBody) { maxBody = cb; bestBodySlot = s; }
                sumCloth += cc;
                if (cc > maxCloth) { maxCloth = cc; bestClothSlot = s; }
                sumTot += ct;
                if (ct > maxTot) { maxTot = ct; bestTotSlot = s; }
            }

            if (anyPx) framesRendered++;

            double scBody = maxBody > 0.0 ? Math.Round(maxBody + sumScale * sumBody, 1) : 0.0;
            double scCloth = maxCloth > 0.0 ? Math.Round(maxCloth + sumScale * sumCloth, 1) : 0.0;
            double scTot = maxTot > 0.0 ? Math.Round(maxTot + sumScale * sumTot, 1) : 0.0;

            fBodyScores[ef] = scBody;
            fClothRawScores[ef] = scCloth;
            fScores[ef] = scTot;
            fBodyVisCams[ef] = bodyVisC;
            fClothVisCams[ef] = clothVisC;

            if (scBody > 0.0) {
                fBodyWorstCam[ef] = activeCamIndices[bestBodySlot];
                fBodyPeakPx[ef] = (int)candVisPx[baseIdx + bestBodySlot].PxA;
            }
            if (scCloth > 0.0) {
                fClothWorstCam[ef] = activeCamIndices[bestClothSlot];
                fClothPeakPx[ef] = (int)candVisPx[baseIdx + bestClothSlot].PxBOnly;
            }
            if (scTot > 0.0) {
                fWorstCam[ef] = activeCamIndices[bestTotSlot];
                fBodyPx[ef] = (int)candVisPx[baseIdx + bestTotSlot].PxA;
                fClothPx[ef] = (int)candVisPx[baseIdx + bestTotSlot].PxBOnly;
                visibleFrames++;
                if (fBodyPx[ef] > 0) bodyVisibleFrames++;
                if (fClothPx[ef] > 0) clothVisibleFrames++;
                if (scTot > peakVis) { peakVis = scTot; peakFrame = efGlobalFrame[ef]; }
            }
            if (scBody > peakBody) peakBody = scBody;
            if (scCloth > peakCloth) peakCloth = scCloth;

            sampledScores.Add(scTot);
            sampledBody.Add(scBody);
            sampledCloth.Add(scCloth);
            sampledBodyPx.Add(fBodyPx[ef]);
            sampledClothPx.Add(fClothPx[ef]);
            int ci = efClipIdx[ef];
            sampledIsIdle.Add(ci >= 0 && ci < clips.Length && clips[ci].IsIdle);
        }

        int nSamp = sampledScores.Count;
        double meanVis = nSamp > 0 ? sampledScores.Average() : 0.0;
        double meanBody = nSamp > 0 ? sampledBody.Average() : 0.0;
        double meanCloth = nSamp > 0 ? sampledCloth.Average() : 0.0;

        double idleSum = 0.0, idleBodySum = 0.0, idleClothSum = 0.0, motSum = 0.0;
        int idleCnt = 0, motCnt = 0;
        for (int i = 0; i < nSamp; i++) {
            if (sampledIsIdle[i]) {
                idleSum += sampledScores[i];
                idleBodySum += sampledBody[i];
                idleClothSum += sampledCloth[i];
                idleCnt++;
            } else {
                motSum += sampledScores[i];
                motCnt++;
            }
        }
        double idleVisMean = idleCnt > 0 ? Math.Round(idleSum / idleCnt, 3) : 0.0;
        double idleBodyFloor = idleCnt > 0 ? (idleBodySum / idleCnt) : 0.0;
        double idleClothFloor = idleCnt > 0 ? (idleClothSum / idleCnt) : 0.0;
        double motionVisMean = motCnt > 0 ? Math.Round(motSum / motCnt, 3) : Math.Round(meanVis, 3);

        // Per-clip GPU visibility breakdown (exact parity with cloth_opt_gpu_worker.py)
        var perClip = new Dictionary<string, object>(clips.Length);
        for (int ci = 0; ci < clips.Length; ci++) {
            var cl = clips[ci];
            var cTot = new List<double>();
            var cBody = new List<double>();
            var cCloth = new List<double>();
            int endEf = cl.EvalStartIdx + cl.EvalCount;
            for (int ef = cl.EvalStartIdx; ef < endEf && ef < nEf; ef++) {
                if (evalToVisSlot[ef] < 0) continue;
                cTot.Add(fScores[ef]);
                cBody.Add(fBodyScores[ef]);
                cCloth.Add(fClothRawScores[ef]);
            }
            if (cTot.Count == 0) continue;
            var (stAll, _, _) = ComputeStreakStats(cTot, effFrameStride, idleVisMean);
            var (stB, stBr, _) = ComputeStreakStats(cBody, effFrameStride, idleBodyFloor);
            var (stC, _, _) = ComputeStreakStats(cCloth, effFrameStride, idleClothFloor);
            perClip[cl.Name] = new {
                mean_vis_score = Math.Round(cTot.Average(), 3),
                peak_vis_score = Math.Round(cTot.Max(), 2),
                mean_body_score = Math.Round(cBody.Average(), 3),
                peak_body_score = Math.Round(cBody.Max(), 2),
                mean_cloth_raw_score = Math.Round(cCloth.Average(), 3),
                peak_cloth_raw_score = Math.Round(cCloth.Max(), 2),
                frames = cl.NumFrames,
                cvar05_vis_score = Math.Round(ComputeCvar05(cTot), 3),
                cvar05_body_score = Math.Round(ComputeCvar05(cBody), 3),
                cvar05_cloth_raw_score = Math.Round(ComputeCvar05(cCloth), 3),
                streak_event_score = Math.Round(stAll, 3),
                streak_body_event_score = Math.Round(stB, 3),
                streak_cloth_raw_event_score = Math.Round(stC, 3),
                streak_ge4_ratio = Math.Round(stBr, 4),
            };
        }

        var (gStAll, _, gStEvCnt) = ComputeStreakStats(sampledScores, effFrameStride, idleVisMean);
        var (gStB, gStBr, _) = ComputeStreakStats(sampledBody, effFrameStride, idleBodyFloor);
        var (gStC, _, _) = ComputeStreakStats(sampledCloth, effFrameStride, idleClothFloor);

        // Build Top-5 contiguous events (Track A & Track B, never crossing clip boundaries)
        var events = new List<(double rankScore, int track, int peakPx, Dictionary<string, object> dict)>();
        int maxGap = Math.Max(2, 2 * effFrameStride);
        void CollectTrackEvents(int track, string pairName, double[] scoresArr, double trackScale, int[] wCamArr, int[] pxArr, int[] visCntArr) {
            var run = new List<int>();
            void FlushRun() {
                if (run.Count == 0) return;
                int bestIdx = run[0];
                double bestSc = scoresArr[bestIdx] * trackScale;
                for (int r = 1; r < run.Count; r++) {
                    double sc = scoresArr[run[r]] * trackScale;
                    if (sc > bestSc) { bestSc = sc; bestIdx = run[r]; }
                }
                int startFr = efGlobalFrame[run[0]];
                int endFr = efGlobalFrame[run[run.Count - 1]];
                int peakFr = efGlobalFrame[bestIdx];
                int durF = endFr - startFr + 1;
                double rankSc = bestSc * (1.0 + 0.15 * Math.Min(durF, 30) / 30.0);
                int wCam = wCamArr[bestIdx];
                if (wCam < 0 || wCam >= NumCams14) wCam = 0;
                var cd = Cameras14[wCam];
                int cIdx = efClipIdx[bestIdx];
                string cName = (cIdx >= 0 && cIdx < clips.Length) ? clips[cIdx].Name : "";
                int pPx = pxArr[bestIdx];
                events.Add((rankSc, track, pPx, new Dictionary<string, object> {
                    ["rank"] = 0,
                    ["pair_name"] = pairName,
                    ["track"] = track,
                    ["clip_name"] = cName,
                    ["start_frame"] = startFr,
                    ["end_frame"] = endFr,
                    ["duration_frames"] = durF,
                    ["peak_frame"] = peakFr,
                    ["worst_cam_idx"] = wCam,
                    ["worst_cam_id"] = cd.Id,
                    ["worst_cam_label"] = cd.CnLabel,
                    ["worst_cam_ring"] = cd.RingLabel,
                    ["worst_cam_yaw"] = cd.YawDeg,
                    ["worst_cam_pitch"] = cd.PitchDeg,
                    ["worst_cam_dist"] = cd.DistM,
                    ["peak_px"] = pPx,
                    ["visible_cam_count"] = visCntArr[bestIdx],
                    ["peak_score"] = Math.Round(bestSc, 1),
                    ["rank_score"] = Math.Round(rankSc, 1),
                }));
                run.Clear();
            }

            for (int ef = 0; ef < nEf; ef++) {
                if (evalToVisSlot[ef] < 0) continue;
                double sc = scoresArr[ef] * trackScale;
                if (sc < 1.0) continue;
                if (run.Count == 0) {
                    run.Add(ef);
                } else {
                    int prev = run[run.Count - 1];
                    bool sameClip = efClipIdx[ef] == efClipIdx[prev];
                    if (sameClip && (efGlobalFrame[ef] - efGlobalFrame[prev]) <= maxGap) {
                        run.Add(ef);
                    } else {
                        FlushRun();
                        run.Add(ef);
                    }
                }
            }
            FlushRun();
        }

        CollectTrackEvents(0, $"{targetClothName}_vs_Body", fBodyScores, 1.0, fBodyWorstCam, fBodyPeakPx, fBodyVisCams);
        CollectTrackEvents(1, $"{targetClothName}_vs_BgCloth", fClothRawScores, TrackBWeight, fClothWorstCam, fClothPeakPx, fClothVisCams);
        events.Sort((a, b) => {
            int c1 = b.rankScore.CompareTo(a.rankScore);
            if (c1 != 0) return c1;
            int c2 = a.track.CompareTo(b.track);
            if (c2 != 0) return c2;
            return b.peakPx.CompareTo(a.peakPx);
        });
        var top5 = new List<object>(Math.Min(5, events.Count));
        for (int i = 0; i < Math.Min(5, events.Count); i++) {
            var d = events[i].dict;
            d["rank"] = i + 1;
            top5.Add(d);
        }

        var result = new Dictionary<string, object> {
            ["ok"] = true,
            ["backend"] = "opencl_vis",
            ["renderer"] = $"OpenCL ({deviceName})",
            ["active_cams"] = nCams,
            ["preset"] = preset,
            ["frame_stride"] = effFrameStride,
            ["total_frames"] = totalFrames,
            ["sampled_frames"] = nSamp,
            ["frames_rendered"] = framesRendered,
            ["elapsed_ms"] = Math.Round(perCandElapsedMs, 2),
            ["visible_frames"] = visibleFrames * effFrameStride,
            ["body_visible_frames"] = bodyVisibleFrames * effFrameStride,
            ["cloth_visible_frames"] = clothVisibleFrames * effFrameStride,
            ["mean_vis_score"] = Math.Round(meanVis, 3),
            ["mean_body_score"] = Math.Round(meanBody, 3),
            ["mean_cloth_raw_score"] = Math.Round(meanCloth, 3),
            ["idle_vis_score"] = idleVisMean,
            ["motion_mean_vis_score"] = motionVisMean,
            ["p95_vis_score"] = Math.Round(ComputePercentile(sampledScores, 95.0), 2),
            ["cvar05_vis_score"] = Math.Round(ComputeCvar05(sampledScores), 3),
            ["cvar05_body_score"] = Math.Round(ComputeCvar05(sampledBody), 3),
            ["cvar05_cloth_raw_score"] = Math.Round(ComputeCvar05(sampledCloth), 3),
            ["streak_event_score"] = Math.Round(gStAll, 3),
            ["streak_body_event_score"] = Math.Round(gStB, 3),
            ["streak_cloth_raw_event_score"] = Math.Round(gStC, 3),
            ["streak_ge4_ratio"] = Math.Round(gStBr, 4),
            ["streak_event_count"] = gStEvCnt,
            ["peak_vis_score"] = Math.Round(peakVis, 2),
            ["peak_body_score"] = Math.Round(peakBody, 2),
            ["peak_cloth_raw_score"] = Math.Round(peakCloth, 2),
            ["peak_frame"] = peakFrame,
            ["mean_body_px"] = nSamp > 0 ? Math.Round(sampledBodyPx.Average(), 2) : 0.0,
            ["mean_cloth_px"] = nSamp > 0 ? Math.Round(sampledClothPx.Average(), 2) : 0.0,
            ["per_clip"] = perClip,
            ["top5_events"] = top5,
            ["total_events"] = events.Count,
        };

        if (returnFrameScores) {
            var fullScores = new double[totalFrames];
            var fullBodyScores = new double[totalFrames];
            var fullClothScores = new double[totalFrames];
            var fullWorstCam = new int[totalFrames];
            Array.Fill(fullWorstCam, -1);
            for (int ef = 0; ef < nEf; ef++) {
                if (evalToVisSlot[ef] < 0) continue;
                int gf = efGlobalFrame[ef];
                if (gf >= 0 && gf < totalFrames) {
                    fullScores[gf] = fScores[ef];
                    fullBodyScores[gf] = fBodyScores[ef];
                    fullClothScores[gf] = fClothRawScores[ef];
                    fullWorstCam[gf] = fWorstCam[ef];
                }
            }
            result["frame_scores"] = fullScores;
            result["frame_body_scores"] = fullBodyScores;
            result["frame_cloth_raw_scores"] = fullClothScores;
            result["frame_worst_cam"] = fullWorstCam;
        }

        return result;
    }

    #endregion
}
// [Antigravity]
