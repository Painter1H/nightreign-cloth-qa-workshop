using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

public static class ClothQaRunner {
    static bool _oodleInit = false;
    internal static void InitOodle(string oodlePath) {
        if (_oodleInit) return; _oodleInit = true;
        IntPtr h = NativeLibrary.Load(oodlePath);
        NativeLibrary.SetDllImportResolver(typeof(SoulsFormats.Oodle).Assembly, (name, a, p) => name.Contains("oo2core") ? h : IntPtr.Zero);
        typeof(SoulsFormats.Oodle).GetField("Oodle9Exists", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)?.SetValue(null, true);
        typeof(SoulsFormats.Oodle).GetField("_resolverRegistered", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public)?.SetValue(null, 1);
    }

    static Vector3 UnpackObjPos(hkPackedVector3 pv) {
        float sc = MathF.Pow(2f, -15 + ((pv.m_values[3] - 0x3000) >> 7));
        return new Vector3(pv.m_values[0] * sc, pv.m_values[1] * sc, pv.m_values[2] * sc);
    }
    static Vector3 UnpackUnitNormal(hkPackedVector3 pv) {
        var v = new Vector3(pv.m_values[0] / 32767f, pv.m_values[1] / 32767f, pv.m_values[2] / 32767f);
        return v.LengthSquared() > 1e-8f ? Vector3.Normalize(v) : Vector3.UnitZ;
    }

    internal static Matrix4x4[] ComputeRefWorldPoses(hkaSkeleton skel) {
        int n = skel.m_bones.Count; var wm = new Matrix4x4[n];
        for (int i = 0; i < n; i++) {
            var rp = skel.m_referencePose[i];
            var loc = Matrix4x4.CreateScale(rp.m_scale.X, rp.m_scale.Y, rp.m_scale.Z)
                * Matrix4x4.CreateFromQuaternion(new Quaternion(rp.m_rotation.X, rp.m_rotation.Y, rp.m_rotation.Z, rp.m_rotation.W))
                * Matrix4x4.CreateTranslation(rp.m_translation.X, rp.m_translation.Y, rp.m_translation.Z);
            int p = skel.m_parentIndices[i];
            wm[i] = (p >= 0) ? (loc * wm[p]) : loc;
        }
        return wm;
    }

    public sealed class ColliderPatch {
        public int Index { get; set; } = -1;
        public string Name { get; set; } = "";
        public float RadiusDeltaM { get; set; } = 0f;
        public float RadiusSmallDeltaM { get; set; } = 0f;
        public float RadiusBigDeltaM { get; set; } = 0f;
        public float OffsetX { get; set; } = 0f;
        public float OffsetY { get; set; } = 0f;
        public float OffsetZ { get; set; } = 0f;
        public float LenADeltaM { get; set; } = 0f;
        public float LenBDeltaM { get; set; } = 0f;

        public bool IsNonZero() =>
            MathF.Abs(RadiusDeltaM) > 1e-6f || MathF.Abs(RadiusSmallDeltaM) > 1e-6f || MathF.Abs(RadiusBigDeltaM) > 1e-6f ||
            MathF.Abs(OffsetX) > 1e-6f || MathF.Abs(OffsetY) > 1e-6f || MathF.Abs(OffsetZ) > 1e-6f ||
            MathF.Abs(LenADeltaM) > 1e-6f || MathF.Abs(LenBDeltaM) > 1e-6f;
    }

    public static List<ColliderPatch> ParseColliderPatchesJson(JsonElement el) {
        var list = new List<ColliderPatch>();
        if (el.ValueKind != JsonValueKind.Array) return list;
        foreach (var item in el.EnumerateArray()) {
            if (item.ValueKind != JsonValueKind.Object) continue;
            var p = new ColliderPatch();
            foreach (var prop in item.EnumerateObject()) {
                if (prop.Value.ValueKind == JsonValueKind.Null) continue;
                string k = prop.Name.Replace("_", "").ToLowerInvariant();
                switch (k) {
                    case "index": p.Index = prop.Value.GetInt32(); break;
                    case "name": p.Name = prop.Value.GetString() ?? ""; break;
                    case "radiusdeltam": case "dr": p.RadiusDeltaM = prop.Value.GetSingle(); break;
                    case "radiussmalldeltam": case "drs": p.RadiusSmallDeltaM = prop.Value.GetSingle(); break;
                    case "radiusbigdeltam": case "drb": p.RadiusBigDeltaM = prop.Value.GetSingle(); break;
                    case "offsetx": case "dx": p.OffsetX = prop.Value.GetSingle(); break;
                    case "offsety": case "dy": p.OffsetY = prop.Value.GetSingle(); break;
                    case "offsetz": case "dz": p.OffsetZ = prop.Value.GetSingle(); break;
                    case "lenadeltam": case "lena": case "dla": p.LenADeltaM = prop.Value.GetSingle(); break;
                    case "lenbdeltam": case "lenb": case "dlb": p.LenBDeltaM = prop.Value.GetSingle(); break;
                }
            }
            if (p.Index >= 0 || !string.IsNullOrWhiteSpace(p.Name))
                list.Add(p);
        }
        return list;
    }

    public static List<ColliderPatch> ParseColliderPatchesArg(string pathOrJson) {
        if (string.IsNullOrWhiteSpace(pathOrJson)) return null;
        string raw = pathOrJson.Trim();
        if (!raw.StartsWith("[") && !raw.StartsWith("{") && File.Exists(raw))
            raw = File.ReadAllText(raw);
        using var doc = JsonDocument.Parse(raw);
        var root = doc.RootElement;
        if (root.ValueKind == JsonValueKind.Array) return ParseColliderPatchesJson(root);
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("collider_patches", out var cp))
            return ParseColliderPatchesJson(cp);
        return null;
    }

    // Shared exact collider patch math for BOTH simulation (ClothSimRuntime) and _c.hkx writeback (ClothQaHkxWriter) [Antigravity]
    public static (Vector3 newA, Vector3 newB, float newRA, float newRB) ComputePatchedColliderGeometry(
        hclSimClothData sc, int ci, Matrix4x4[] refSkelW,
        int colType, Vector3 origA, Vector3 origB, float origRA, float origRB, ColliderPatch p
    ) {
        Vector3 worldDelta = new Vector3(
            Math.Clamp(p.OffsetX, -0.15f, 0.15f),
            Math.Clamp(p.OffsetY, -0.15f, 0.15f),
            Math.Clamp(p.OffsetZ, -0.15f, 0.15f)
        );
        Vector3 localDelta = worldDelta;
        if (worldDelta.LengthSquared() > 1e-12f && refSkelW != null &&
            ci >= 0 && ci < sc.m_collidableTransformMap.m_transformIndices.Count) {
            int bi = (int)sc.m_collidableTransformMap.m_transformIndices[ci];
            if (bi >= 0 && bi < refSkelW.Length) {
                var refWm = sc.m_collidableTransformMap.m_offsets[ci] * refSkelW[bi];
                if (Matrix4x4.Invert(refWm, out var invRefWm)) {
                    localDelta = Vector3.TransformNormal(worldDelta, invRefWm);
                }
            }
        }

        Vector3 newA = origA + localDelta;
        Vector3 newB = origB + localDelta;
        float dr = Math.Clamp(p.RadiusDeltaM, -0.06f, 0.08f);
        float drS = Math.Clamp(p.RadiusSmallDeltaM, -0.05f, 0.06f);
        float drB = Math.Clamp(p.RadiusBigDeltaM, -0.05f, 0.06f);
        float newRA = MathF.Max(0.006f, origRA + dr + drS);
        float newRB = MathF.Max(0.006f, origRB + dr + drB);

        // v3.7: Bone-axis endpoint extension (capsules & tapered capsules only; spheres ignore lenA/lenB) [Antigravity]
        if (colType == 1 || colType == 2) {
            var origDiff = origB - origA;
            float origLen = origDiff.Length();
            if (origLen > 1e-5f && (MathF.Abs(p.LenADeltaM) > 1e-6f || MathF.Abs(p.LenBDeltaM) > 1e-6f)) {
                var axis = origDiff / origLen;
                float lenA = Math.Clamp(p.LenADeltaM, -0.06f, 0.08f);
                float lenB = Math.Clamp(p.LenBDeltaM, -0.06f, 0.08f);
                newA -= axis * lenA;
                newB += axis * lenB;
                float projLen = Vector3.Dot(newB - newA, axis);
                float minBaseLen = 0.010f;
                if (projLen < minBaseLen) {
                    var mid = (newA + newB) * 0.5f;
                    newA = mid - axis * (minBaseLen * 0.5f);
                    newB = mid + axis * (minBaseLen * 0.5f);
                }
            }
        }

        if (colType == 2) {
            // hclTaperedCapsuleShape invariant #5: m_bigRadius > m_smallRadius and len >= max(0.010m, (rB - rS) / 0.92f)
            if (newRA > newRB) {
                (newA, newB) = (newB, newA);
                (newRA, newRB) = (newRB, newRA);
            }
            if (newRB <= newRA + 0.0005f) {
                newRB = newRA + 0.0005f;
            }
            var diff = newB - newA;
            float len = diff.Length();
            float minTaperLen = MathF.Max(0.010f, (newRB - newRA) / 0.92f);
            if (len < minTaperLen) {
                var origDiff = origB - origA;
                var axis = len > 1e-5f ? (diff / len) : (origDiff.Length() > 1e-5f ? Vector3.Normalize(origDiff) : Vector3.UnitY);
                var mid = (newA + newB) * 0.5f;
                newA = mid - axis * (minTaperLen * 0.5f);
                newB = mid + axis * (minTaperLen * 0.5f);
                len = minTaperLen;
            }
            if (len > 1e-4f && (newRB - newRA) >= 0.96f * len) {
                newRB = newRA + 0.95f * len;
            }
        } else {
            newRB = newRA;
        }
        return (newA, newB, newRA, newRB);
    }

    public static int ApplyColliderPatchesToSimCloth(hclSimClothData sc, Matrix4x4[] refSkelW, IList<ColliderPatch> patches) {
        if (sc == null || patches == null || patches.Count == 0) return 0;
        int nCol = sc.m_perInstanceCollidables.Count;
        int patched = 0;
        foreach (var p in patches) {
            if (p == null || !p.IsNonZero()) continue;
            int ci = p.Index;
            if (ci < 0 || ci >= nCol) {
                if (!string.IsNullOrWhiteSpace(p.Name)) {
                    for (int k = 0; k < nCol; k++) {
                        if (string.Equals(sc.m_perInstanceCollidables[k].m_name, p.Name, StringComparison.OrdinalIgnoreCase)) {
                            ci = k; break;
                        }
                    }
                }
            }
            if (ci < 0 || ci >= nCol) continue;
            var shp = sc.m_perInstanceCollidables[ci].m_shape;
            if (shp is hclTaperedCapsuleShape tcap) {
                var oA = new Vector3(tcap.m_small.X, tcap.m_small.Y, tcap.m_small.Z);
                var oB = new Vector3(tcap.m_big.X, tcap.m_big.Y, tcap.m_big.Z);
                var (ls, le, rS, rB) = ComputePatchedColliderGeometry(sc, ci, refSkelW, 2, oA, oB, tcap.m_smallRadius, tcap.m_bigRadius, p);
                var diff = le - ls;
                float len = diff.Length();
                if (len < 1e-5f) continue;
                var axis = diff / len;
                float sinT = Math.Clamp((rB - rS) / len, 1e-4f, 0.98f);
                float cosT = MathF.Sqrt(MathF.Max(1e-6f, 1f - sinT * sinT));
                float tanT = sinT / cosT;
                float dApex = rS / sinT;
                var apex = ls - axis * dApex;
                tcap.m_small = new Vector4(ls, 0f);
                tcap.m_big = new Vector4(le, 0f);
                tcap.m_coneApex = new Vector4(apex, 0f);
                tcap.m_coneAxis = new Vector4(axis, 0f);
                tcap.m_lVec = new Vector4(len, len, len, len);
                tcap.m_dVec = new Vector4(dApex, dApex, dApex, dApex);
                tcap.m_tanThetaVecNeg = new Vector4(-tanT, -tanT, -tanT, -tanT);
                tcap.m_smallRadius = rS;
                tcap.m_bigRadius = rB;
                tcap.m_l = len;
                tcap.m_d = dApex;
                tcap.m_cosTheta = cosT;
                tcap.m_sinTheta = sinT;
                tcap.m_tanTheta = tanT;
                tcap.m_tanThetaSqr = tanT * tanT;
                patched++;
            } else if (shp is hclCapsuleShape cap) {
                var oA = new Vector3(cap.m_start.X, cap.m_start.Y, cap.m_start.Z);
                var oB = new Vector3(cap.m_end.X, cap.m_end.Y, cap.m_end.Z);
                var (ls, le, r, _) = ComputePatchedColliderGeometry(sc, ci, refSkelW, 1, oA, oB, cap.m_radius, cap.m_radius, p);
                var diff = le - ls;
                float lenSq = diff.LengthSquared();
                if (lenSq < 1e-10f) continue;
                var dir = diff / MathF.Sqrt(lenSq);
                cap.m_start = new Vector4(ls, 0f);
                cap.m_end = new Vector4(le, 0f);
                cap.m_dir = new Vector4(dir, 0f);
                cap.m_radius = r;
                cap.m_capLenSqrdInv = 1f / lenSq;
                patched++;
            } else if (shp is hclSphereShape sph) {
                var oA = new Vector3(sph.m_sphere.m_pos.X, sph.m_sphere.m_pos.Y, sph.m_sphere.m_pos.Z);
                var (lc, _, r, _) = ComputePatchedColliderGeometry(sc, ci, refSkelW, 0, oA, oA, sph.m_sphere.m_pos.W, sph.m_sphere.m_pos.W, p);
                sph.m_sphere.m_pos = new Vector4(lc, r);
                patched++;
            }
        }
        return patched;
    }

    // v3.7: Single-source-of-truth cloth geometry basis & Capability-Aware feature inspection
    // Shared by CPU simulation (ClothSimRuntime), GPU packing (ClothQaGpuBatch), and _c.hkx writeback (ClothQaHkxWriter) [Antigravity]
    public sealed class ClothGeomBasis {
        public float[] Depth;      // [NumP] in [0, 1] (0=root/top, 1=hem/tip)
        public float[] WFront;     // [NumP] wrap: front weight; open_sheet: 0; strip: 0
        public float[] WSide;      // [NumP] wrap: side weight; open_sheet: wings weight; strip: 0
        public float[] WBack;      // [NumP] wrap: back weight; open_sheet: spine weight; strip: 1
        public string ShapeMode = "strip"; // "wrap" | "open_sheet" | "strip"
        public float AzimuthCoverage;      // [0, 1] fraction of 16 XZ sectors covered by dynamic particles
        public Vector3 RefCenter;
        public bool IsOffCenter;
        public float MinDynY, MaxDynY;

        // Capability-Aware summary for optimizer (zero hardcoded part types)
        public int NumCmpLinks, NumStdLinks, NumStrLinks, NumBendLinks;
        public int BendNonZeroRestCurvCount, BendVertCount, BendHorizCount;
        public int LrSetCount, LrApplyNormalCount, LrFiniteMaxDCount, LrFiniteMinNCount, LrFiniteMaxNCount;
        public float AuthoredParticleRadiusMinMm, AuthoredParticleRadiusMaxMm, AuthoredMaxParticleRadiusMm;
        public bool HasNonZeroParticleRadius, HasNonZeroFriction;
    }

    public static float ComputeEdgeVertWeight(Vector3 pa, Vector3 pb) {
        float len = Vector3.Distance(pa, pb);
        if (len <= 1e-6f) return 0.5f;
        float ay = MathF.Abs(pb.Y - pa.Y) / len;
        if (ay >= 0.55f) return 1.0f;
        if (ay <= 0.45f) return 0.0f;
        return (ay - 0.45f) * 10.0f;
    }

    public static ClothGeomBasis ComputeClothGeomBasis(hclSimClothData sc, Matrix4x4[] refSkelW, int pelvisIdx) {
        int numP = sc.m_particleDatas.Count;
        var restPos = sc.m_simClothPoses[0].m_positions;
        var basis = new ClothGeomBasis {
            Depth = new float[numP],
            WFront = new float[numP],
            WSide = new float[numP],
            WBack = new float[numP],
        };

        float maxAllY = float.NegativeInfinity, minDynY = float.PositiveInfinity, maxDynY = float.NegativeInfinity;
        float minX = float.PositiveInfinity, maxX = float.NegativeInfinity;
        Vector3 dynSum = Vector3.Zero;
        int dynCnt = 0;
        var fixedIdxList = new List<int>();
        float minRad = float.PositiveInfinity, maxRad = 0f;
        bool hasNonZeroFric = false;

        for (int i = 0; i < numP; i++) {
            var p = new Vector3(restPos[i].X, restPos[i].Y, restPos[i].Z);
            if (p.Y > maxAllY) maxAllY = p.Y;
            var pd = sc.m_particleDatas[i];
            if (pd.m_invMass > 0f) {
                dynSum += p;
                dynCnt++;
                if (p.Y < minDynY) minDynY = p.Y;
                if (p.Y > maxDynY) maxDynY = p.Y;
                if (p.X < minX) minX = p.X;
                if (p.X > maxX) maxX = p.X;
                if (pd.m_radius < minRad) minRad = pd.m_radius;
                if (pd.m_radius > maxRad) maxRad = pd.m_radius;
                if (pd.m_friction > 1e-5f) hasNonZeroFric = true;
            } else {
                fixedIdxList.Add(i);
            }
        }
        if (dynCnt == 0) { minDynY = 0f; maxDynY = 0f; minX = 0f; maxX = 0f; minRad = 0f; }
        basis.MinDynY = minDynY;
        basis.MaxDynY = maxDynY;
        basis.AuthoredParticleRadiusMinMm = float.IsFinite(minRad) ? minRad * 1000f : 0f;
        basis.AuthoredParticleRadiusMaxMm = maxRad * 1000f;
        basis.AuthoredMaxParticleRadiusMm = sc.m_maxParticleRadius * 1000f;
        basis.HasNonZeroParticleRadius = maxRad > 1e-5f;
        basis.HasNonZeroFriction = hasNonZeroFric;

        // 1. Universal longitudinal Depth[i] in [0, 1] (0=root/top, 1=hem/tip)
        float spanY = maxAllY - minDynY;
        if (spanY >= 0.05f && dynCnt > 0) {
            float invSpanY = 1f / spanY;
            for (int i = 0; i < numP; i++) {
                basis.Depth[i] = Math.Clamp((maxAllY - restPos[i].Y) * invSpanY, 0f, 1f);
            }
        } else if (fixedIdxList.Count > 0 && dynCnt > 0) {
            var dists = new float[numP];
            float maxD = 0f;
            for (int i = 0; i < numP; i++) {
                var p = new Vector3(restPos[i].X, restPos[i].Y, restPos[i].Z);
                float best = float.PositiveInfinity;
                for (int k = 0; k < fixedIdxList.Count; k++) {
                    int fi = fixedIdxList[k];
                    float d = Vector3.Distance(p, new Vector3(restPos[fi].X, restPos[fi].Y, restPos[fi].Z));
                    if (d < best) best = d;
                }
                dists[i] = best;
                if (sc.m_particleDatas[i].m_invMass > 0f && best > maxD) maxD = best;
            }
            for (int i = 0; i < numP; i++) basis.Depth[i] = maxD > 1e-4f ? Math.Clamp(dists[i] / maxD, 0f, 1f) : 0.5f;
        } else {
            Array.Fill(basis.Depth, 0.5f);
        }

        // 2. Shape-adaptive horizontal weights (wrap / open_sheet / strip)
        Vector3 dynMean = dynCnt > 0 ? (dynSum / dynCnt) : Vector3.Zero;
        Vector3 pelPos = (refSkelW != null && pelvisIdx >= 0 && pelvisIdx < refSkelW.Length)
            ? refSkelW[pelvisIdx].Translation
            : new Vector3(0f, dynMean.Y, 0f);
        bool offCenter = dynCnt > 0 && MathF.Abs(dynMean.X - pelPos.X) > 0.18f;
        Vector3 refCenter = offCenter ? dynMean : new Vector3(pelPos.X, dynMean.Y, pelPos.Z);
        basis.RefCenter = refCenter;
        basis.IsOffCenter = offCenter;

        int sectorMask = 0;
        for (int i = 0; i < numP; i++) {
            if (sc.m_particleDatas[i].m_invMass <= 0f) continue;
            float dx = restPos[i].X - refCenter.X;
            float dz = restPos[i].Z - refCenter.Z;
            if (dx * dx + dz * dz < 0.015f * 0.015f) continue;
            float ang = MathF.Atan2(dz, dx); // [-pi, pi]
            int sec = (int)MathF.Floor((ang + MathF.PI) / (2f * MathF.PI) * 16f) & 15;
            sectorMask |= (1 << sec);
        }
        int occSectors = BitOperations.PopCount((uint)sectorMask);
        float azCov = occSectors / 16f;
        float spanX = maxX - minX;
        basis.AzimuthCoverage = azCov;

        if (azCov >= 0.60f) {
            basis.ShapeMode = "wrap";
            for (int i = 0; i < numP; i++) {
                float dx = restPos[i].X - refCenter.X;
                float dz = restPos[i].Z - refCenter.Z;
                float rXZ = MathF.Sqrt(dx * dx + dz * dz);
                if (rXZ > 1e-4f) {
                    float cosFront = -dz / rXZ;
                    float wf = MathF.Max(0f, cosFront);
                    float wb = MathF.Max(0f, -cosFront);
                    float wF = wf * wf;
                    float wB = wb * wb;
                    float wS = MathF.Max(0f, 1f - wF - wB);
                    basis.WFront[i] = wF;
                    basis.WSide[i] = wS;
                    basis.WBack[i] = wB;
                } else {
                    basis.WFront[i] = 0f;
                    basis.WSide[i] = 1f;
                    basis.WBack[i] = 0f;
                }
            }
        } else if (azCov >= 0.20f && spanX >= 0.25f) {
            basis.ShapeMode = "open_sheet";
            float cxSheet = (minX + maxX) * 0.5f;
            float halfW = MathF.Max(0.10f, spanX * 0.5f);
            for (int i = 0; i < numP; i++) {
                float t = (restPos[i].X - cxSheet) / halfW;
                float wSpine = MathF.Exp(-t * t * 2.0f);
                basis.WFront[i] = 0f;
                basis.WBack[i] = wSpine;
                basis.WSide[i] = 1f - wSpine;
            }
        } else {
            basis.ShapeMode = "strip";
            for (int i = 0; i < numP; i++) {
                basis.WFront[i] = 0f;
                basis.WSide[i] = 0f;
                basis.WBack[i] = 1f;
            }
        }

        // 3. Constraint capability summary (for M2 Capability-Aware optimizer)
        foreach (var cs in sc.m_staticConstraintSets) {
            if (cs is hclCompressibleLinkConstraintSet cmpCs) {
                basis.NumCmpLinks += cmpCs.m_links.Count;
            } else if (cs is hclStandardLinkConstraintSet stdCs) {
                basis.NumStdLinks += stdCs.m_links.Count;
            } else if (cs is hclStretchLinkConstraintSet strCs) {
                basis.NumStrLinks += strCs.m_links.Count;
            } else if (cs is hclBendStiffnessConstraintSet bndCs) {
                basis.NumBendLinks += bndCs.m_links.Count;
                foreach (var lk in bndCs.m_links) {
                    if (MathF.Abs(lk.m_restCurvature) > 1e-6f) basis.BendNonZeroRestCurvCount++;
                    var pc = new Vector3(restPos[lk.m_particleC].X, restPos[lk.m_particleC].Y, restPos[lk.m_particleC].Z);
                    var pd = new Vector3(restPos[lk.m_particleD].X, restPos[lk.m_particleD].Y, restPos[lk.m_particleD].Z);
                    float hw = ComputeEdgeVertWeight(pc, pd);
                    if (hw >= 0.55f) basis.BendVertCount++;
                    else if (hw <= 0.45f) basis.BendHorizCount++;
                }
            } else if (cs is hclLocalRangeConstraintSet lrCs) {
                basis.LrSetCount++;
                if (lrCs.m_applyNormalComponent) basis.LrApplyNormalCount++;
                foreach (var lc in lrCs.m_localConstraints) {
                    if (lc.m_maximumDistance > 1e-4f && lc.m_maximumDistance < 1e10f) basis.LrFiniteMaxDCount++;
                    if (lrCs.m_applyNormalComponent) {
                        if (MathF.Abs(lc.m_minNormalDistance) < 1e10f) basis.LrFiniteMinNCount++;
                        if (MathF.Abs(lc.m_maxNormalDistance) < 1e10f) basis.LrFiniteMaxNCount++;
                    }
                }
            }
        }
        return basis;
    }

    public class ClothOverrides {
        public bool? TmEnable { get; set; }
        public float? TmBlend { get; set; }
        public float? TmMinSpeed { get; set; }
        public float? TmMaxSpeed { get; set; }
        public float? TmMinBlend { get; set; }
        public float? TmMaxBlend { get; set; }
        public bool? TmRotEnable { get; set; }
        public float? TmRotMinSpeed { get; set; }
        public float? TmRotMaxSpeed { get; set; }
        public float? TmRotMinBlend { get; set; }
        public float? TmRotMaxBlend { get; set; }
        public float? GravityScale { get; set; }
        public float? AirDrag { get; set; }
        public float? Damping { get; set; }
        public bool? CollidersEnable { get; set; }
        public bool? LocalRangeEnable { get; set; }
        public int? SubSteps { get; set; }
        public float? StretchScale { get; set; }
        public float? BendScale { get; set; }
        public float? LocalRangeScale { get; set; }
        // v3.7 orthogonal fine-tuning knobs (all optional; null = 100% v3.6 fallback) [Antigravity]
        public float? VertStiffScale { get; set; }
        public float? RingStiffScale { get; set; }
        public float? TetherStiffScale { get; set; }
        public float? CompLenScale { get; set; }
        public float? BendVertScale { get; set; }
        public float? BendHorizScale { get; set; }
        public float? RestCurvScale { get; set; }
        public float? LrDepthSlope { get; set; }
        public float? LrMaxdFrontScale { get; set; }
        public float? LrMaxdSideScale { get; set; }
        public float? LrMaxdBackScale { get; set; }
        public float? LrMinNDeltaMm { get; set; }
        public float? LrMaxNDeltaMm { get; set; }
        public float? LrStiffScale { get; set; }
        public float? ParticleRadiusDeltaMm { get; set; }
        public float? FrictionScale { get; set; }
        public List<ColliderPatch> ColliderPatches { get; set; }

        public bool HasAny() =>
            TmEnable.HasValue || TmBlend.HasValue ||
            TmMinSpeed.HasValue || TmMaxSpeed.HasValue || TmMinBlend.HasValue || TmMaxBlend.HasValue ||
            TmRotEnable.HasValue || TmRotMinSpeed.HasValue || TmRotMaxSpeed.HasValue || TmRotMinBlend.HasValue || TmRotMaxBlend.HasValue ||
            GravityScale.HasValue || AirDrag.HasValue || Damping.HasValue ||
            CollidersEnable.HasValue || LocalRangeEnable.HasValue || SubSteps.HasValue ||
            StretchScale.HasValue || BendScale.HasValue || LocalRangeScale.HasValue ||
            VertStiffScale.HasValue || RingStiffScale.HasValue || TetherStiffScale.HasValue || CompLenScale.HasValue ||
            BendVertScale.HasValue || BendHorizScale.HasValue || RestCurvScale.HasValue ||
            LrDepthSlope.HasValue || LrMaxdFrontScale.HasValue || LrMaxdSideScale.HasValue || LrMaxdBackScale.HasValue ||
            LrMinNDeltaMm.HasValue || LrMaxNDeltaMm.HasValue || LrStiffScale.HasValue ||
            ParticleRadiusDeltaMm.HasValue || FrictionScale.HasValue ||
            (ColliderPatches != null && ColliderPatches.Count > 0);
    }

    public class PostSimClipRange {
        public string Name;
        public int StartFrame;
        public int EndFrame;
        public int Frames;
    }

    public class PostSimMeshData {
        public int MeshIndex;
        public string Material;
        public string Node;
        public bool IsCloth;
        public string ClothName;
        public int NumVerts;
        public int NumTris;
        public float[] VertsFlat;      // [totalFrames * NumVerts * 3]
        public int[] Tris;             // [NumTris * 3]
        public bool[] RootExemptTris;  // [NumTris] (cloth only; true = pinned/root seam triangle)
    }

    public class PostSimContext {
        public string OutDir;
        public int TotalFrames;
        public int MaxThreads;
        public bool SkipStatic;
        public List<PostSimClipRange> Clips;
        public List<PostSimMeshData> Meshes;
    }

    public class RunOptions {
        public string PartsBndPath;
        public string AnimDir;
        public string OutDir;
        public string ResFolder;
        public string OodlePath;
        public string ClipsSpec;
        public string SkeletonArchivePath; // Optional custom skeleton .anibnd.dcx
        public bool ExportTelemetry = true;
        public HashSet<string> ClothFilter; // Optional subset of cloth domain names
        public bool SkipStatic = false;
        public ClothOverrides Overrides;
        public int MaxThreads = 0; // 0 = auto (Environment.ProcessorCount)
        public Action<PostSimContext> PostSimHook; // Optional in-memory post-simulation callback (e.g. ClothQaRadar)
    }

    internal class DecodedClip {
        public string Name;
        public float Duration;
        public int NumFrames;
        public List<Matrix4x4[]> WorldPoses;   // per 60Hz frame, [targetBoneCount] (with world root motion)
        public List<Vector3> RootOffsets;      // world root XZ offset per 60Hz frame (for camera-follow display)
        public List<float> RootYaws;
        public List<Matrix4x4[]> WarmupPoses;  // Optional 30-step smooth stand-to-pose blend-in (eliminates frame-0 hard-cut false clipping) [Antigravity]
    }

    internal static void AttachWarmupBlendPoses(IList<DecodedClip> clips, hkaSkeleton dstSkel, Matrix4x4[] dstRefW) {
        if (clips == null || clips.Count == 0 || dstSkel == null || dstRefW == null) return;
        int nBones = dstSkel.m_bones.Count;
        var parents = new int[nBones];
        int pelvIdx = -1, lFootIdx = -1, rFootIdx = -1, lKneeIdx = -1, rKneeIdx = -1;
        for (int i = 0; i < nBones; i++) {
            parents[i] = dstSkel.m_parentIndices[i];
            string bn = dstSkel.m_bones[i].m_name ?? "";
            if (bn.Equals("Pelvis", StringComparison.OrdinalIgnoreCase)) pelvIdx = i;
            else if (bn.Equals("L_Foot", StringComparison.OrdinalIgnoreCase)) lFootIdx = i;
            else if (bn.Equals("R_Foot", StringComparison.OrdinalIgnoreCase)) rFootIdx = i;
            else if (bn.Equals("L_Knee", StringComparison.OrdinalIgnoreCase)) lKneeIdx = i;
            else if (bn.Equals("R_Knee", StringComparison.OrdinalIgnoreCase)) rKneeIdx = i;
        }

        // Prefer an Idle clip's frame 0 in this batch as safe neutral stand pose (arms down + legs straight); fallback to bind pose dstRefW
        Matrix4x4[] safeStandW = dstRefW;
        foreach (var c in clips) {
            if (c != null && c.WorldPoses != null && c.WorldPoses.Count > 0 &&
                c.Name != null && (c.Name.Contains("_000000", StringComparison.OrdinalIgnoreCase) || c.Name.Contains("idle", StringComparison.OrdinalIgnoreCase))) {
                safeStandW = c.WorldPoses[0];
                break;
            }
        }

        (Vector3 t, Quaternion r, Vector3 s)[] WorldToLocal(Matrix4x4[] wp) {
            var loc = new (Vector3, Quaternion, Vector3)[nBones];
            for (int i = 0; i < nBones; i++) {
                Matrix4x4 lm = wp[i];
                int p = parents[i];
                if (p >= 0 && Matrix4x4.Invert(wp[p], out var invP)) lm = wp[i] * invP;
                if (!Matrix4x4.Decompose(lm, out var sc, out var rot, out var tr)) {
                    sc = Vector3.One; rot = Quaternion.Identity; tr = lm.Translation;
                }
                if (rot.LengthSquared() < 1e-10f) rot = Quaternion.Identity;
                else rot = Quaternion.Normalize(rot);
                loc[i] = (tr, rot, sc);
            }
            return loc;
        }

        Matrix4x4[] LocalToWorld((Vector3 t, Quaternion r, Vector3 s)[] loc) {
            var wp = new Matrix4x4[nBones];
            for (int i = 0; i < nBones; i++) {
                var lm = Matrix4x4.CreateScale(loc[i].s) * Matrix4x4.CreateFromQuaternion(loc[i].r) * Matrix4x4.CreateTranslation(loc[i].t);
                int p = parents[i];
                wp[i] = p >= 0 ? (lm * wp[p]) : lm;
            }
            return wp;
        }

        Vector3 RelPelvis(Matrix4x4[] wp, int bi) {
            if (bi < 0 || bi >= wp.Length) return Vector3.Zero;
            if (pelvIdx >= 0 && pelvIdx < wp.Length && Matrix4x4.Invert(wp[pelvIdx], out var invP))
                return Vector3.Transform(wp[bi].Translation, invP);
            return wp[bi].Translation;
        }

        var safeLoc = WorldToLocal(safeStandW);
        Vector3 safeLF = RelPelvis(safeStandW, lFootIdx);
        Vector3 safeRF = RelPelvis(safeStandW, rFootIdx);
        Vector3 safeLK = RelPelvis(safeStandW, lKneeIdx);
        Vector3 safeRK = RelPelvis(safeStandW, rKneeIdx);
        float safePelvY = (pelvIdx >= 0 && pelvIdx < safeStandW.Length) ? safeStandW[pelvIdx].Translation.Y : 0.90f;

        foreach (var clip in clips) {
            if (clip == null || clip.WorldPoses == null || clip.WorldPoses.Count == 0) continue;
            // Keep pure idle clips on classic 30-step stationary settle so idle_jitter stays untouched
            if (clip.Name != null && (clip.Name.Contains("_000000", StringComparison.OrdinalIgnoreCase) || clip.Name.Contains("idle", StringComparison.OrdinalIgnoreCase))) {
                clip.WarmupPoses = null;
                continue;
            }
            var w0 = clip.WorldPoses[0];
            float dLF = Vector3.Distance(RelPelvis(w0, lFootIdx), safeLF);
            float dRF = Vector3.Distance(RelPelvis(w0, rFootIdx), safeRF);
            float dLK = Vector3.Distance(RelPelvis(w0, lKneeIdx), safeLK);
            float dRK = Vector3.Distance(RelPelvis(w0, rKneeIdx), safeRK);
            float footSpreadXZ = (lFootIdx >= 0 && rFootIdx >= 0)
                ? new Vector2(w0[lFootIdx].Translation.X - w0[rFootIdx].Translation.X, w0[lFootIdx].Translation.Z - w0[rFootIdx].Translation.Z).Length()
                : 0f;
            float pelvDy = (pelvIdx >= 0 && pelvIdx < w0.Length) ? MathF.Abs(w0[pelvIdx].Translation.Y - safePelvY) : 0f;

            bool needBlend = (dLF > 0.22f || dRF > 0.22f || dLK > 0.20f || dRK > 0.20f || footSpreadXZ > 0.48f || pelvDy > 0.12f);
            if (!needBlend) {
                clip.WarmupPoses = null;
                continue;
            }

            // Build 30-step smooth stand -> clip[0] warmup: 10f safe stand settle + 16f smoothstep blend + 4f clip[0] settle
            var dstLoc = WorldToLocal(w0);
            var startLoc = new (Vector3 t, Quaternion r, Vector3 s)[nBones];
            for (int i = 0; i < nBones; i++) {
                // Anchor root bone(s) directly to clip[0] so TransferMotion sees zero world teleport
                startLoc[i] = (parents[i] < 0) ? dstLoc[i] : safeLoc[i];
            }
            var startW = LocalToWorld(startLoc);
            var warm = new List<Matrix4x4[]>(30);
            for (int s = 0; s < 10; s++) warm.Add(startW);
            const int blendSteps = 16;
            for (int b = 1; b <= blendSteps; b++) {
                float t = (float)b / (blendSteps + 1);
                float u = t * t * (3f - 2f * t);
                var cur = new (Vector3 t, Quaternion r, Vector3 s)[nBones];
                for (int i = 0; i < nBones; i++) {
                    Quaternion q0 = startLoc[i].r, q1 = dstLoc[i].r;
                    if (Quaternion.Dot(q0, q1) < 0f) q1 = new Quaternion(-q1.X, -q1.Y, -q1.Z, -q1.W);
                    cur[i] = (
                        Vector3.Lerp(startLoc[i].t, dstLoc[i].t, u),
                        Quaternion.Normalize(Quaternion.Slerp(q0, q1, u)),
                        Vector3.Lerp(startLoc[i].s, dstLoc[i].s, u)
                    );
                }
                warm.Add(LocalToWorld(cur));
            }
            for (int s = 0; s < 4; s++) warm.Add(w0);
            clip.WarmupPoses = warm;
        }
    }

    internal static void RunClipWarmup(ClothSimRuntime rt, DecodedClip clip) {
        if (clip.WarmupPoses != null && clip.WarmupPoses.Count > 0) {
            rt.ResetToPose(clip.WarmupPoses[0]);
            for (int s = 0; s < clip.WarmupPoses.Count; s++)
                rt.Step(clip.WarmupPoses[s], 1f / 60f, updateDisplay: false);
        } else {
            rt.ResetToPose(clip.WorldPoses[0]);
            for (int s = 0; s < 30; s++)
                rt.Step(clip.WorldPoses[0], 1f / 60f, updateDisplay: false);
        }
    } // [Antigravity]

    struct RawPoseSample {
        public Vector3 Translation;
        public Quaternion Rotation;
        public Vector3 Scale;
    }

    internal static DecodedClip DecodeAnimContainerToTargetSkeleton(
        string clipName, hkaAnimationContainer ac,
        hkaSkeleton srcSkel, hkaSkeleton dstSkel, int loops, int innerParallelThreads = 1, int maxFrames = 0
    ) {
        var anim = ac.m_animations[0];
        var bind = ac.m_bindings[0];

        int nSrcF, nT;
        RawPoseSample[] samples;
        if (anim is hkaSplineCompressedAnimation sp) {
            var spSamples = HavokSplineDecoder.Decode(
                sp.m_data.ToArray(), sp.m_numberOfTransformTracks, sp.m_numBlocks, sp.m_numFrames, sp.m_maxFramesPerBlock,
                sp.m_blockOffsets != null ? sp.m_blockOffsets.ToArray() : null);
            nSrcF = sp.m_numFrames;
            nT = sp.m_numberOfTransformTracks;
            samples = new RawPoseSample[spSamples.Length];
            for (int i = 0; i < spSamples.Length; i++) {
                var s = spSamples[i];
                samples[i] = new RawPoseSample { Translation = s.Translation, Rotation = s.Rotation, Scale = s.Scale };
            }
        } else if (anim is hkaInterleavedUncompressedAnimation uc) {
            nT = uc.m_numberOfTransformTracks;
            nSrcF = nT > 0 ? uc.m_transforms.Count / nT : 0;
            if (nSrcF <= 0)
                throw new Exception($"Clip {clipName} uncompressed animation has 0 frames (tracks={nT}, transforms={uc.m_transforms.Count})");
            samples = new RawPoseSample[uc.m_transforms.Count];
            for (int i = 0; i < uc.m_transforms.Count; i++) {
                var tr = uc.m_transforms[i];
                samples[i] = new RawPoseSample {
                    Translation = new Vector3(tr.m_translation.X, tr.m_translation.Y, tr.m_translation.Z),
                    Rotation = new Quaternion(tr.m_rotation.X, tr.m_rotation.Y, tr.m_rotation.Z, tr.m_rotation.W),
                    Scale = new Vector3(tr.m_scale.X, tr.m_scale.Y, tr.m_scale.Z),
                };
            }
        } else {
            throw new Exception($"Clip {clipName} unsupported animation type: {anim.GetType().Name} (supported: SplineCompressed, InterleavedUncompressed)");
        }

        // Map bone name -> track index in animation
        var nameToTrack = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int t = 0; t < bind.m_transformTrackToBoneIndices.Count; t++) {
            int sbi = bind.m_transformTrackToBoneIndices[t];
            if (sbi >= 0 && sbi < srcSkel.m_bones.Count)
                nameToTrack[srcSkel.m_bones[sbi].m_name] = t;
        }

        int nDst = dstSkel.m_bones.Count;
        int[] dstToTrack = new int[nDst];
        var dstRefLoc = new Matrix4x4[nDst];
        for (int i = 0; i < nDst; i++) {
            dstToTrack[i] = nameToTrack.TryGetValue(dstSkel.m_bones[i].m_name, out int tr) ? tr : -1;
            var rp = dstSkel.m_referencePose[i];
            dstRefLoc[i] = Matrix4x4.CreateScale(rp.m_scale.X, rp.m_scale.Y, rp.m_scale.Z)
                * Matrix4x4.CreateFromQuaternion(new Quaternion(rp.m_rotation.X, rp.m_rotation.Y, rp.m_rotation.Z, rp.m_rotation.W))
                * Matrix4x4.CreateTranslation(rp.m_translation.X, rp.m_translation.Y, rp.m_translation.Z);
        }

        // Root motion extraction (if present)
        List<Vector4> rmSamples = null;
        float rmZSign = 1f; // NR extractedMotion Z is already in model space (-Z = forward, +Z = backward)
        string logLine;
        if (anim.m_extractedMotion is hkaDefaultAnimatedReferenceFrame rf && rf.m_referenceFrameSamples.Count >= 2) {
            rmSamples = rf.m_referenceFrameSamples;
            logLine = $"  CLIP [{clipName}] dur={anim.m_duration:F2}s srcF={nSrcF} loops={loops} rmForward=({rf.m_forward.X:F1},{rf.m_forward.Y:F1},{rf.m_forward.Z:F1}) rmEnd=({rmSamples[^1].X:F2},{rmSamples[^1].Y:F2},{rmSamples[^1].Z:F2})";
        } else {
            logLine = $"  CLIP [{clipName}] dur={anim.m_duration:F2}s srcF={nSrcF} loops={loops} (in-place)";
        }

        // Resample to 60Hz (with optional loops and optional @maxFrames truncation)
        float fps = 60f;
        int framesPerLoop = Math.Max(2, (int)MathF.Round(anim.m_duration * fps));
        int totalFrames = framesPerLoop * loops;
        if (maxFrames > 0 && maxFrames < totalFrames) {
            totalFrames = maxFrames;
            logLine += $" [trimmed@{maxFrames}f]";
        }
        var worldPosesArr = new Matrix4x4[totalFrames][];
        var rootOffsetsArr = new Vector3[totalFrames];
        var rootYawsArr = new float[totalFrames];

        var loopBasePositions = new Vector3[loops];
        var loopBaseYaws = new float[loops];
        Vector3 rmSpan = Vector3.Zero;
        float rmYawSpan = 0f;
        if (rmSamples != null) {
            var r0 = rmSamples[0]; var rE = rmSamples[^1];
            rmSpan = new Vector3(rE.X - r0.X, 0f, (rE.Z - r0.Z) * rmZSign);
            rmYawSpan = rE.W - r0.W;
        }
        Vector3 curBasePos = Vector3.Zero;
        float curBaseYaw = 0f;
        for (int lp = 0; lp < loops; lp++) {
            loopBasePositions[lp] = curBasePos;
            loopBaseYaws[lp] = curBaseYaw;
            curBasePos += Vector3.Transform(rmSpan, Matrix4x4.CreateRotationY(curBaseYaw));
            curBaseYaw += rmYawSpan;
        }

        void EvalFrame(int globalIdx) {
            int lp = globalIdx / framesPerLoop;
            int f = globalIdx - lp * framesPerLoop;
            float u = framesPerLoop > 1 ? f / (float)(framesPerLoop - 1) : 0f;
            float sf = u * (nSrcF - 1);
            int f0 = Math.Clamp((int)MathF.Floor(sf), 0, nSrcF - 1);
            int f1 = Math.Clamp(f0 + 1, 0, nSrcF - 1);
            float alpha = sf - f0;

            Vector3 loopBasePos = loopBasePositions[lp];
            float loopBaseYaw = loopBaseYaws[lp];
            Vector3 rootPos = loopBasePos;
            float rootYaw = loopBaseYaw;
            if (rmSamples != null) {
                float rfIdx = u * (rmSamples.Count - 1);
                int r0i = Math.Clamp((int)MathF.Floor(rfIdx), 0, rmSamples.Count - 1);
                int r1i = Math.Clamp(r0i + 1, 0, rmSamples.Count - 1);
                float ra = rfIdx - r0i;
                var rv = Vector4.Lerp(rmSamples[r0i], rmSamples[r1i], ra);
                var rStart = rmSamples[0];
                var dLocal = new Vector3(rv.X - rStart.X, 0f, (rv.Z - rStart.Z) * rmZSign);
                rootPos = loopBasePos + Vector3.Transform(dLocal, Matrix4x4.CreateRotationY(loopBaseYaw));
                rootYaw = loopBaseYaw + (rv.W - rStart.W);
            }
            var rootMat = Matrix4x4.CreateRotationY(rootYaw) * Matrix4x4.CreateTranslation(rootPos);

            var wm = new Matrix4x4[nDst];
            for (int bi = 0; bi < nDst; bi++) {
                Matrix4x4 loc;
                int tr = dstToTrack[bi];
                if (tr >= 0) {
                    var s0 = samples[f0 * nT + tr];
                    var s1 = samples[f1 * nT + tr];
                    var pos = Vector3.Lerp(s0.Translation, s1.Translation, alpha);
                    var scl = Vector3.Lerp(s0.Scale, s1.Scale, alpha);
                    var q0 = Quaternion.Normalize(s0.Rotation);
                    var q1 = Quaternion.Normalize(s1.Rotation);
                    if (Quaternion.Dot(q0, q1) < 0f) q1 = new Quaternion(-q1.X, -q1.Y, -q1.Z, -q1.W);
                    var rot = Quaternion.Normalize(Quaternion.Slerp(q0, q1, alpha));
                    loc = Matrix4x4.CreateScale(scl) * Matrix4x4.CreateFromQuaternion(rot) * Matrix4x4.CreateTranslation(pos);
                } else {
                    loc = dstRefLoc[bi];
                }
                int p = dstSkel.m_parentIndices[bi];
                wm[bi] = p >= 0 ? (loc * wm[p]) : (loc * rootMat);
            }
            worldPosesArr[globalIdx] = wm;
            rootOffsetsArr[globalIdx] = rootPos;
            rootYawsArr[globalIdx] = rootYaw;
        }

        if (innerParallelThreads > 1 && totalFrames >= 48) {
            Parallel.For(0, totalFrames, new ParallelOptions { MaxDegreeOfParallelism = innerParallelThreads }, EvalFrame);
        } else {
            for (int g = 0; g < totalFrames; g++) EvalFrame(g);
        }

        Console.WriteLine(logLine);
        return new DecodedClip {
            Name = clipName,
            Duration = totalFrames / fps,
            NumFrames = totalFrames,
            WorldPoses = new List<Matrix4x4[]>(worldPosesArr),
            RootOffsets = new List<Vector3>(rootOffsetsArr),
            RootYaws = new List<float>(rootYawsArr),
        };
    }

    static DecodedClip DecodeClipToTargetSkeleton(
        string clipName, byte[] hkxBytes, HavokProfile nr, HavokCompendium comp,
        hkaSkeleton srcSkel, hkaSkeleton dstSkel, int loops
    ) {
        var doc = HavokFile.Read(hkxBytes, nr, comp);
        var ac = ((hkRootLevelContainer)doc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First();
        return DecodeAnimContainerToTargetSkeleton(clipName, ac, srcSkel, dstSkel, loops, innerParallelThreads: 1);
    }

    // Exact Havok 2018.1.0 (hk2018_1_0_r1) OP[0..5] Cloth Evaluator for a single hclClothData
    // Includes LegacyMode switch for side-by-side v1 vs v2 benchmarking against live .nrcloth captures.
    public class ClothSimRuntime {
        public string Name, DispBufName;
        public int FlverMeshIdx;
        public hclClothData Cd;
        public hclSimClothData Sim;
        public int NumP, NumDispV;
        public Vector3[] Pos, Prev, RefP, RefN;
        public Vector3[] DispOut;

        // Authored simulate operator config (default state 0)
        public int SubSteps = 1;
        public int AuthoredSubSteps = 1;
        public int NumSolveIterations = 1;
        public float AuthoredLinkStiffMean = 0f;
        public float AuthoredBendStiffMean = 0f;
        public float AuthoredStretchStiffMean = 0f;
        public float AuthoredLrStiff = 0f;
        public float AuthoredFrictionMean = 0f;
        public bool AdaptConstraintStiffness = false;
        public bool LegacyMode = false;
        public float AirDragPerSec = 0.0f; // Benchmarked against live .nrcloth (v2 default = 0.0f; v1 legacy = 0.12f)
        public bool EnableColliders = true;
        public bool EnableLocalRange = true;
        public float FrictionMinPenM = 0.0f;
        public float GravityScale = 1.0f;
        public float StretchScale = 1.0f;
        public float BendScale = 1.0f;
        public float LocalRangeScale = 1.0f;
        // v3.7 orthogonal fine-tuning state [Antigravity]
        public float VertStiffScale = 1.0f;
        public float RingStiffScale = 1.0f;
        public float TetherStiffScale = 1.0f;
        public float CompLenScale = 1.0f;
        public float BendVertScale = 1.0f;
        public float BendHorizScale = 1.0f;
        public float RestCurvScale = 1.0f;
        public float LrDepthSlope = 0.0f;
        public float LrMaxdFrontScale = 1.0f;
        public float LrMaxdSideScale = 1.0f;
        public float LrMaxdBackScale = 1.0f;
        public float LrMinNDeltaM = 0.0f;
        public float LrMaxNDeltaM = 0.0f;
        public float LrStiffScale = 1.0f;
        public float ParticleRadiusDeltaM = 0.0f;
        public float FrictionScale = 1.0f;
        public bool HasV37LrOverrides =>
            MathF.Abs(LrDepthSlope) > 1e-6f ||
            MathF.Abs(LrMaxdFrontScale - 1.0f) > 1e-6f ||
            MathF.Abs(LrMaxdSideScale - 1.0f) > 1e-6f ||
            MathF.Abs(LrMaxdBackScale - 1.0f) > 1e-6f ||
            MathF.Abs(LrMinNDeltaM) > 1e-7f ||
            MathF.Abs(LrMaxNDeltaM) > 1e-7f;

        ClothGeomBasis _geomBasis;
        int _geomBasisPelvisIdx = int.MinValue;
        Dictionary<object, float[]> _edgeVertWeights = new();
        public ClothGeomBasis GetGeomBasis(int pelvisIdx = -1) {
            int pIdx = pelvisIdx >= 0 ? pelvisIdx : FallbackTmBoneIdx;
            if (_geomBasis == null || _geomBasisPelvisIdx != pIdx) {
                _geomBasis = ComputeClothGeomBasis(Sim, _refSkelW, pIdx);
                _geomBasisPelvisIdx = pIdx;
            }
            return _geomBasis;
        }
        float[] GetSetVertWeights(object cs) {
            if (_edgeVertWeights.TryGetValue(cs, out var arr)) return arr;
            var restPos = Sim.m_simClothPoses[0].m_positions;
            if (cs is hclCompressibleLinkConstraintSet cmpCs) {
                arr = new float[cmpCs.m_links.Count];
                for (int i = 0; i < arr.Length; i++) {
                    var lk = cmpCs.m_links[i];
                    var pa = new Vector3(restPos[lk.m_particleA].X, restPos[lk.m_particleA].Y, restPos[lk.m_particleA].Z);
                    var pb = new Vector3(restPos[lk.m_particleB].X, restPos[lk.m_particleB].Y, restPos[lk.m_particleB].Z);
                    arr[i] = ComputeEdgeVertWeight(pa, pb);
                }
            } else if (cs is hclStandardLinkConstraintSet stdCs) {
                arr = new float[stdCs.m_links.Count];
                for (int i = 0; i < arr.Length; i++) {
                    var lk = stdCs.m_links[i];
                    var pa = new Vector3(restPos[lk.m_particleA].X, restPos[lk.m_particleA].Y, restPos[lk.m_particleA].Z);
                    var pb = new Vector3(restPos[lk.m_particleB].X, restPos[lk.m_particleB].Y, restPos[lk.m_particleB].Z);
                    arr[i] = ComputeEdgeVertWeight(pa, pb);
                }
            } else if (cs is hclBendStiffnessConstraintSet bndCs) {
                // Invariant #3: 2-way bend strictly split by C->D crease hinge axis
                arr = new float[bndCs.m_links.Count];
                for (int i = 0; i < arr.Length; i++) {
                    var lk = bndCs.m_links[i];
                    var pc = new Vector3(restPos[lk.m_particleC].X, restPos[lk.m_particleC].Y, restPos[lk.m_particleC].Z);
                    var pd = new Vector3(restPos[lk.m_particleD].X, restPos[lk.m_particleD].Y, restPos[lk.m_particleD].Z);
                    arr[i] = ComputeEdgeVertWeight(pc, pd);
                }
            } else {
                arr = Array.Empty<float>();
            }
            _edgeVertWeights[cs] = arr;
            return arr;
        }

        public float? DampingOverride = null;
        public bool? TmEnableOverride = null;
        public float? TmBlendOverride = null;
        public float? TmMinSpeedOverride = null;
        public float? TmMaxSpeedOverride = null;
        public float? TmMinBlendOverride = null;
        public float? TmMaxBlendOverride = null;
        public bool? TmRotEnableOverride = null;
        public float? TmRotMinSpeedOverride = null;
        public float? TmRotMaxSpeedOverride = null;
        public float? TmRotMinBlendOverride = null;
        public float? TmRotMaxBlendOverride = null;
        public int FallbackTmBoneIdx = -1;
        public List<int> ExecOrderFull = new(); // Includes -1 collision passes

        public bool IsTmActive() {
            if (TmEnableOverride.HasValue) return TmEnableOverride.Value;
            if (TmBlendOverride.HasValue || TmMinBlendOverride.HasValue || TmMaxBlendOverride.HasValue ||
                TmMinSpeedOverride.HasValue || TmMaxSpeedOverride.HasValue || TmRotEnableOverride == true ||
                TmRotMinSpeedOverride.HasValue || TmRotMaxSpeedOverride.HasValue ||
                TmRotMinBlendOverride.HasValue || TmRotMaxBlendOverride.HasValue)
                return true;
            return Sim.m_transferMotionEnabled;
        }

        // Shared parameter scaling helpers (single source of truth for M1 simulation & M4 _c.hkx writeback) [Antigravity]
        public static float ComputeAdaptStiffnessFactor(bool adaptStiffness, int numSubSteps) {
            if (!adaptStiffness || numSubSteps <= 1) return 1.0f;
            return MathF.Pow(numSubSteps, -1.725f);
        }

        public static float ScaleLocalRangeValue(float value, float scale) {
            if (MathF.Abs(scale - 1.0f) <= 1e-6f) return value;
            float absV = MathF.Abs(value);
            if (absV > 1e-4f && absV < 1e10f) return value * scale;
            return value;
        }

        public static float ScaleLinkStiffness(float origStiff, float imSum, float cst, float scale) {
            if (MathF.Abs(scale - 1.0f) <= 1e-6f) return origStiff;
            float effDen = imSum * cst;
            float maxStiff = effDen > 1e-6f ? MathF.Max(origStiff, 1.0f / effDen) : origStiff;
            return Math.Clamp(origStiff * scale, 0f, maxStiff);
        }

        public static float ScaleBendStiffness(float rawBs, float denom, float cst, float scale) {
            if (MathF.Abs(scale - 1.0f) <= 1e-6f) return rawBs;
            float absOrig = MathF.Abs(rawBs);
            float effDen = denom * cst;
            float maxAbs = effDen > 1e-6f ? MathF.Max(absOrig, 1.0f / effDen) : absOrig;
            float scaledAbs = Math.Clamp(absOrig * scale, 0f, maxAbs);
            return rawBs < 0f ? -scaledAbs : scaledAbs;
        }

        public static float ScaleStretchStiffness(float origStiff, float cst, float scale) {
            if (MathF.Abs(scale - 1.0f) <= 1e-6f) return origStiff;
            float maxStiff = cst > 1e-4f ? MathF.Max(origStiff, 1.0f / cst) : origStiff;
            return Math.Clamp(origStiff * scale, 0f, maxStiff);
        }

        // v3.7 shared formulas (CPU / GPU / HKXWriter single source of truth) [Antigravity]
        public static float ScaleCompLength(float origCompLen, float restLen, float compLenScale) {
            if (MathF.Abs(compLenScale - 1.0f) <= 1e-6f) return origCompLen;
            return Math.Clamp(origCompLen * compLenScale, 0f, 0.995f * restLen);
        }

        public static float ScaleRestCurvature(float origRestCurv, float restCurvScale) {
            if (MathF.Abs(restCurvScale - 1.0f) <= 1e-6f) return origRestCurv;
            return origRestCurv * Math.Clamp(restCurvScale, 0f, 1.50f);
        }

        public static float ScaleLrStiffness(float origStiff, float lrStiffScale) {
            if (MathF.Abs(lrStiffScale - 1.0f) <= 1e-6f) return origStiff;
            return Math.Clamp(origStiff * lrStiffScale, 0.05f, 1.0f);
        }

        public static float ComputeEffectiveParticleRadius(float origRadius, float invMass, float radiusDeltaM) {
            if (MathF.Abs(radiusDeltaM) <= 1e-7f || invMass <= 0f) return origRadius;
            return MathF.Max(0.005f, origRadius + radiusDeltaM);
        }

        public static float ComputeEffectiveParticleFriction(float origFric, float invMass, float frictionScale) {
            if (MathF.Abs(frictionScale - 1.0f) <= 1e-6f || invMass <= 0f) return origFric;
            return Math.Clamp(origFric * frictionScale, 0f, 1.0f);
        }

        public static (float maxD, float minN, float maxN) ComputeEffectiveLocalRange(
            float origMaxD, float origMinN, float origMaxN,
            float depth, float wFront, float wSide, float wBack,
            float lrScale, bool hasV37Lr,
            float lrDepthSlope, float lrFrontScale, float lrSideScale, float lrBackScale,
            float lrMinNDeltaM, float lrMaxNDeltaM
        ) {
            if (!hasV37Lr) {
                if (MathF.Abs(lrScale - 1.0f) <= 1e-6f) return (origMaxD, origMinN, origMaxN);
                return (
                    ScaleLocalRangeValue(origMaxD, lrScale),
                    ScaleLocalRangeValue(origMinN, lrScale),
                    ScaleLocalRangeValue(origMaxN, lrScale)
                );
            }
            float depthMul = Math.Clamp(1.0f + lrDepthSlope * (depth - 0.5f), 0.55f, 1.55f);
            float sectorScale = wFront * lrFrontScale + wSide * lrSideScale + wBack * lrBackScale;
            float maxD = ScaleLocalRangeValue(origMaxD, lrScale * depthMul * sectorScale);
            float minN = origMinN;
            float maxN = origMaxN;
            bool pinned = MathF.Abs(origMaxD) <= 1e-4f;
            if (!pinned) {
                bool changedN = false;
                if (MathF.Abs(lrMinNDeltaM) > 1e-7f && MathF.Abs(origMinN) < 1e10f) {
                    minN = origMinN + lrMinNDeltaM;
                    changedN = true;
                }
                if (MathF.Abs(lrMaxNDeltaM) > 1e-7f && MathF.Abs(origMaxN) < 1e10f) {
                    maxN = origMaxN + lrMaxNDeltaM;
                    changedN = true;
                }
                // Invariant #2: strictly guard minN <= maxN - 0.002m (2mm anti-inversion)
                if (changedN && MathF.Abs(minN) < 1e10f && MathF.Abs(maxN) < 1e10f && minN > maxN - 0.002f) {
                    float mid = 0.5f * (minN + maxN);
                    minN = mid - 0.001f;
                    maxN = mid + 0.001f;
                }
            }
            return (maxD, minN, maxN);
        }

        public void ResetAndApplyOverrides(ClothOverrides ov, int fallbackTmBoneIdx = -1) {
            SubSteps = AuthoredSubSteps;
            EnableColliders = true;
            EnableLocalRange = true;
            GravityScale = 1.0f;
            AirDragPerSec = 0.0f;
            StretchScale = 1.0f;
            BendScale = 1.0f;
            LocalRangeScale = 1.0f;
            VertStiffScale = 1.0f;
            RingStiffScale = 1.0f;
            TetherStiffScale = 1.0f;
            CompLenScale = 1.0f;
            BendVertScale = 1.0f;
            BendHorizScale = 1.0f;
            RestCurvScale = 1.0f;
            LrDepthSlope = 0.0f;
            LrMaxdFrontScale = 1.0f;
            LrMaxdSideScale = 1.0f;
            LrMaxdBackScale = 1.0f;
            LrMinNDeltaM = 0.0f;
            LrMaxNDeltaM = 0.0f;
            LrStiffScale = 1.0f;
            ParticleRadiusDeltaM = 0.0f;
            FrictionScale = 1.0f;
            DampingOverride = null;
            TmEnableOverride = null;
            TmBlendOverride = null;
            TmMinSpeedOverride = null;
            TmMaxSpeedOverride = null;
            TmMinBlendOverride = null;
            TmMaxBlendOverride = null;
            TmRotEnableOverride = null;
            TmRotMinSpeedOverride = null;
            TmRotMaxSpeedOverride = null;
            TmRotMinBlendOverride = null;
            TmRotMaxBlendOverride = null;
            ResetCollidersToAuthored();
            ApplyOverrides(ov, fallbackTmBoneIdx);
        }

        public void ResetCollidersToAuthored() {
            if (_colBaseLocalA == null) return;
            Array.Copy(_colBaseLocalA, _colEffLocalA, _colBaseLocalA.Length);
            Array.Copy(_colBaseLocalB, _colEffLocalB, _colBaseLocalB.Length);
            Array.Copy(_colBaseRadA, _colRadA, _colBaseRadA.Length);
            Array.Copy(_colBaseRadB, _colRadB, _colBaseRadB.Length);
        }

        public void SetRefSkeleton(Matrix4x4[] refSkelW) {
            _refSkelW = refSkelW;
            _geomBasis = null;
        }

        public void ApplyOverrides(ClothOverrides ov, int fallbackTmBoneIdx = -1) {
            FallbackTmBoneIdx = fallbackTmBoneIdx;
            if (ov == null) return;
            if (ov.TmEnable.HasValue) TmEnableOverride = ov.TmEnable.Value;
            if (ov.TmBlend.HasValue) TmBlendOverride = Math.Clamp(ov.TmBlend.Value, 0f, 1f);
            if (ov.TmMinSpeed.HasValue) TmMinSpeedOverride = MathF.Max(0f, ov.TmMinSpeed.Value);
            if (ov.TmMaxSpeed.HasValue) TmMaxSpeedOverride = MathF.Max(0f, ov.TmMaxSpeed.Value);
            if (ov.TmMinBlend.HasValue) TmMinBlendOverride = Math.Clamp(ov.TmMinBlend.Value, 0f, 1f);
            if (ov.TmMaxBlend.HasValue) TmMaxBlendOverride = Math.Clamp(ov.TmMaxBlend.Value, 0f, 1f);
            if (ov.TmRotEnable.HasValue) TmRotEnableOverride = ov.TmRotEnable.Value;
            if (ov.TmRotMinSpeed.HasValue) TmRotMinSpeedOverride = MathF.Max(0f, ov.TmRotMinSpeed.Value);
            if (ov.TmRotMaxSpeed.HasValue) TmRotMaxSpeedOverride = MathF.Max(0f, ov.TmRotMaxSpeed.Value);
            if (ov.TmRotMinBlend.HasValue) TmRotMinBlendOverride = Math.Clamp(ov.TmRotMinBlend.Value, 0f, 1f);
            if (ov.TmRotMaxBlend.HasValue) TmRotMaxBlendOverride = Math.Clamp(ov.TmRotMaxBlend.Value, 0f, 1f);
            if (ov.GravityScale.HasValue) GravityScale = Math.Clamp(ov.GravityScale.Value, 0f, 5f);
            if (ov.AirDrag.HasValue) AirDragPerSec = Math.Clamp(ov.AirDrag.Value, 0f, 20f);
            if (ov.Damping.HasValue) DampingOverride = Math.Clamp(ov.Damping.Value, 0f, 0.9999f);
            if (ov.CollidersEnable.HasValue) EnableColliders = ov.CollidersEnable.Value;
            if (ov.LocalRangeEnable.HasValue) EnableLocalRange = ov.LocalRangeEnable.Value;
            if (ov.SubSteps.HasValue) SubSteps = Math.Clamp(ov.SubSteps.Value, 1, 8);
            if (ov.StretchScale.HasValue) StretchScale = Math.Clamp(ov.StretchScale.Value, 0.05f, 5.0f);
            if (ov.BendScale.HasValue) BendScale = Math.Clamp(ov.BendScale.Value, 0.05f, 5.0f);
            if (ov.LocalRangeScale.HasValue) LocalRangeScale = Math.Clamp(ov.LocalRangeScale.Value, 0.10f, 5.0f);
            if (ov.VertStiffScale.HasValue) VertStiffScale = Math.Clamp(ov.VertStiffScale.Value, 0.05f, 5.0f);
            if (ov.RingStiffScale.HasValue) RingStiffScale = Math.Clamp(ov.RingStiffScale.Value, 0.05f, 5.0f);
            if (ov.TetherStiffScale.HasValue) TetherStiffScale = Math.Clamp(ov.TetherStiffScale.Value, 0.05f, 5.0f);
            if (ov.CompLenScale.HasValue) CompLenScale = Math.Clamp(ov.CompLenScale.Value, 0.20f, 1.50f);
            if (ov.BendVertScale.HasValue) BendVertScale = Math.Clamp(ov.BendVertScale.Value, 0.05f, 5.0f);
            if (ov.BendHorizScale.HasValue) BendHorizScale = Math.Clamp(ov.BendHorizScale.Value, 0.05f, 5.0f);
            if (ov.RestCurvScale.HasValue) RestCurvScale = Math.Clamp(ov.RestCurvScale.Value, 0.0f, 1.50f);
            if (ov.LrDepthSlope.HasValue) LrDepthSlope = Math.Clamp(ov.LrDepthSlope.Value, -0.80f, 0.80f);
            if (ov.LrMaxdFrontScale.HasValue) LrMaxdFrontScale = Math.Clamp(ov.LrMaxdFrontScale.Value, 0.20f, 3.0f);
            if (ov.LrMaxdSideScale.HasValue) LrMaxdSideScale = Math.Clamp(ov.LrMaxdSideScale.Value, 0.20f, 3.0f);
            if (ov.LrMaxdBackScale.HasValue) LrMaxdBackScale = Math.Clamp(ov.LrMaxdBackScale.Value, 0.20f, 3.0f);
            if (ov.LrMinNDeltaMm.HasValue) LrMinNDeltaM = Math.Clamp(ov.LrMinNDeltaMm.Value, -100f, 100f) * 0.001f;
            if (ov.LrMaxNDeltaMm.HasValue) LrMaxNDeltaM = Math.Clamp(ov.LrMaxNDeltaMm.Value, -100f, 100f) * 0.001f;
            if (ov.LrStiffScale.HasValue) LrStiffScale = Math.Clamp(ov.LrStiffScale.Value, 0.05f, 2.0f);
            if (ov.ParticleRadiusDeltaMm.HasValue) ParticleRadiusDeltaM = Math.Clamp(ov.ParticleRadiusDeltaMm.Value, -15f, 20f) * 0.001f;
            if (ov.FrictionScale.HasValue) FrictionScale = Math.Clamp(ov.FrictionScale.Value, 0f, 5.0f);
            if (ov.ColliderPatches != null && ov.ColliderPatches.Count > 0 && _colBaseLocalA != null) {
                int nCol = _colBaseLocalA.Length;
                foreach (var p in ov.ColliderPatches) {
                    if (p == null || !p.IsNonZero()) continue;
                    int ci = p.Index;
                    if (ci < 0 || ci >= nCol) {
                        if (!string.IsNullOrWhiteSpace(p.Name)) {
                            for (int k = 0; k < nCol; k++) {
                                if (string.Equals(Sim.m_perInstanceCollidables[k].m_name, p.Name, StringComparison.OrdinalIgnoreCase)) {
                                    ci = k; break;
                                }
                            }
                        }
                    }
                    if (ci < 0 || ci >= nCol || _colType[ci] < 0) continue;
                    var (nA, nB, nRA, nRB) = ComputePatchedColliderGeometry(
                        Sim, ci, _refSkelW, _colType[ci],
                        _colEffLocalA[ci], _colEffLocalB[ci], _colRadA[ci], _colRadB[ci], p
                    );
                    _colEffLocalA[ci] = nA;
                    _colEffLocalB[ci] = nB;
                    _colRadA[ci] = nRA;
                    _colRadB[ci] = nRB;
                }
            }
        }
        public bool[] CollidableEnabled;
        public int[] FixedParticles;

        // Pre-decoded OP[0]
        struct SkinVert { public int Idx; public Vector3 LocalP, LocalN; public int Count; public int B0, B1, B2, B3; public float W0, W1, W2, W3; }
        List<SkinVert> _op0Verts = new();
        List<Matrix4x4> _op0Inv = new();
        List<int> _op0Sub = new();

        // Pre-decoded OP[3] MeshMeshDeformPN (pre-transformed local triangle coords to halve per-frame matmuls) [Gemini-Web]
        internal struct MdVert { public int Idx; public Vector3 LocalP, LocalT0, LocalT1, LocalT2; public int T0, T1, T2; public float W0, W1, W2; }
        List<MdVert> _op3Verts = new();
        List<Matrix4x4> _op3TriFromMesh = new();
        bool _op3IgnoreNormalScale = false;
        List<ushort> _simTris;
        internal IReadOnlyList<MdVert> Op3Verts => _op3Verts;
        internal bool Op3IgnoreNormalScale => _op3IgnoreNormalScale;
        internal IReadOnlyList<ushort> SimTris => _simTris;

        // Pre-decoded OP[5] SkinUpdate
        List<SkinVert> _op5Verts = new();
        List<Matrix4x4> _op5Inv = new();
        List<int> _op5Sub = new();
        public int[] GetOp5VertIndices() {
            var arr = new int[_op5Verts.Count];
            for (int i = 0; i < _op5Verts.Count; i++) arr[i] = _op5Verts[i].Idx;
            return arr;
        }

        // Reusable per-frame matrix scratch buffers (zero heap allocation inside Step)
        Matrix4x4[] _op0SkinM;
        Matrix4x4[] _op3TriFrames;
        Matrix4x4[] _op5SkinM;

        hclCompressibleLinkConstraintSet _cmp;
        hclStandardLinkConstraintSet _std;
        hclStretchLinkConstraintSet _str;
        hclLocalRangeConstraintSet _lr;
        hclBendStiffnessConstraintSet _bnd;
        List<int> _execOrderLegacy;

        // Collidable state (v2 exact implicitSet + substep interpolation, plus v1 legacy endpoint tracking)
        Vector3[] _prevColPos;
        Quaternion[] _prevColRot;
        Vector3[] _prevColA, _prevColB;
        bool _colInit = false;
        bool _hasPrevCol = false;
        float _lastSubStepDt = 0f;
        float _prevDt = 0f;

        // TransferMotion state (exact Havok 2018 hclSimulateOperatorCpu.cpp:340-372) [Gemini-Web]
        Vector3 _prevTmPos;
        Quaternion _prevTmRot = Quaternion.Identity;
        bool _tmInit = false;

        // Scratch arrays to avoid per-frame allocations
        Vector3[] _oldFixed;
        Vector3[] _goalPos, _subPos, _linVel, _angVel;
        Quaternion[] _goalRot, _subRot;
        Matrix4x4[] _subColMat, _subColInv;
        Vector3[] _colCapA, _colCapB;
        Vector3[] _colBaseLocalA, _colBaseLocalB;
        public Vector3[] ColEffLocalA => _colEffLocalA;
        public Vector3[] ColEffLocalB => _colEffLocalB;
        public Vector3[] ColCurA => _colCapA; // [Antigravity]
        public Vector3[] ColCurB => _colCapB; // [Antigravity]
        public float[] ColRadA => _colRadA;
        public float[] ColRadB => _colRadB;
        public int[] ColTypes => _colType;
        Vector3[] _colEffLocalA, _colEffLocalB;
        float[] _colBaseRadA, _colBaseRadB;
        float[] _colRadA, _colRadB;
        int[] _colType; // 0=sphere, 1=capsule, 2=taperedCapsule
        bool[] _colOk;
        Matrix4x4[] _refSkelW;

        // Per-frame diagnostic telemetry (read-only observers, never alter solver physics) [Gemini-Web]
        public byte[] LastFlags;
        public float[] LastLrClampM;
        public float[] LastColPenM;
        public float[] LastStretchRatio;
        public float[] LastCompRatio;
        public int[] LastColHits;
        public float[] StaticLrLimits; // [NumP * 3]: minN, maxN, maxDist (NaN if unconstrained)

        public ClothSimRuntime(hclClothData cd, int flverMeshIdx, FLVER2.Mesh dispMesh) {
            Cd = cd; Name = cd.m_name; FlverMeshIdx = flverMeshIdx;
            Sim = cd.m_simClothDatas[0];
            string resolvedDispName = "";
            if (cd.m_bufferDefinitions != null) {
                if (cd.m_bufferDefinitions.Count > 2 && cd.m_bufferDefinitions[2] != null &&
                    cd.m_bufferDefinitions[2].m_numVertices == dispMesh.Vertices.Count)
                    resolvedDispName = cd.m_bufferDefinitions[2].m_name ?? "";
                if (string.IsNullOrEmpty(resolvedDispName)) {
                    foreach (var bd in cd.m_bufferDefinitions) {
                        if (bd != null && bd.m_type == 4 && bd.m_numVertices == dispMesh.Vertices.Count && !string.IsNullOrEmpty(bd.m_name)) {
                            resolvedDispName = bd.m_name;
                            break;
                        }
                    }
                }
                if (string.IsNullOrEmpty(resolvedDispName) && cd.m_bufferDefinitions.Count > 2)
                    resolvedDispName = cd.m_bufferDefinitions[2]?.m_name ?? "";
            }
            DispBufName = resolvedDispName;
            NumP = Sim.m_particleDatas.Count;
            NumDispV = dispMesh.Vertices.Count;
            _simTris = Sim.m_triangleIndices;
            Pos = new Vector3[NumP]; Prev = new Vector3[NumP]; RefP = new Vector3[NumP]; RefN = new Vector3[NumP];
            DispOut = new Vector3[NumDispV];
            int nCol = Sim.m_perInstanceCollidables.Count;
            _prevColPos = new Vector3[nCol]; _prevColRot = new Quaternion[nCol];
            _prevColA = new Vector3[nCol]; _prevColB = new Vector3[nCol];
            _goalPos = new Vector3[nCol]; _subPos = new Vector3[nCol];
            _linVel = new Vector3[nCol]; _angVel = new Vector3[nCol];
            _goalRot = new Quaternion[nCol]; _subRot = new Quaternion[nCol];
            _subColMat = new Matrix4x4[nCol]; _subColInv = new Matrix4x4[nCol];
            _colCapA = new Vector3[nCol]; _colCapB = new Vector3[nCol];
            _colBaseLocalA = new Vector3[nCol]; _colBaseLocalB = new Vector3[nCol];
            _colEffLocalA = new Vector3[nCol]; _colEffLocalB = new Vector3[nCol];
            _colBaseRadA = new float[nCol]; _colBaseRadB = new float[nCol];
            _colRadA = new float[nCol]; _colRadB = new float[nCol];
            _colType = new int[nCol]; _colOk = new bool[nCol];
            CollidableEnabled = new bool[nCol];

            LastFlags = new byte[NumP];
            LastLrClampM = new float[NumP];
            LastColPenM = new float[NumP];
            LastStretchRatio = new float[NumP];
            LastCompRatio = new float[NumP];
            LastColHits = new int[nCol];
            StaticLrLimits = new float[NumP * 3];
            Array.Fill(StaticLrLimits, float.NaN);

            for (int i = 0; i < nCol; i++) _prevColRot[i] = Quaternion.Identity;
            for (int i = 0; i < NumP; i++) { var p = Sim.m_simClothPoses[0].m_positions[i]; Pos[i] = Prev[i] = RefP[i] = new Vector3(p.X, p.Y, p.Z); RefN[i] = Vector3.UnitZ; }
            for (int i = 0; i < NumDispV; i++) DispOut[i] = dispMesh.Vertices[i].Position;

            // Fixed particles list (matches hclSimClothData.m_fixedParticles, fallback to invMass == 0)
            if (Sim.m_fixedParticles != null && Sim.m_fixedParticles.Count > 0) {
                FixedParticles = Sim.m_fixedParticles.Select(u => (int)u).ToArray();
            } else {
                var fp = new List<int>();
                for (int i = 0; i < NumP; i++) if (Sim.m_particleDatas[i].m_invMass == 0f) fp.Add(i);
                FixedParticles = fp.ToArray();
            }
            _oldFixed = new Vector3[FixedParticles.Length];

            // Parse OP[0]
            var op0 = cd.m_operators.OfType<hclObjectSpaceSkinPNOperator>().First();
            _op0Sub = op0.m_transformSubset.Select(u => (int)u).ToList();
            _op0Inv = op0.m_boneFromSkinMeshTransforms;
            _op0SkinM = new Matrix4x4[_op0Sub.Count];
            DecodeObjectSpaceSkin(op0.m_objectSpaceDeformer, op0.m_localPNs, null, _op0Verts);

            // Parse OP[3]
            var op3 = cd.m_operators.OfType<hclObjectSpaceMeshMeshDeformPNOperator>().First();
            _op3TriFromMesh = op3.m_triangleFromMeshTransforms;
            _op3IgnoreNormalScale = (op3.m_scaleNormalBehaviour == hclObjectSpaceMeshMeshDeformOperator.ScaleNormalBehaviour.SCALE_NORMAL_IGNORE);
            _op3TriFrames = new Matrix4x4[_simTris.Count / 3];
            var d3 = op3.m_objectSpaceDeformer;
            for (int b = 0; b < d3.m_threeBlendEntries.Count; b++) {
                var blk = d3.m_threeBlendEntries[b]; var lpn = op3.m_localPNs[b];
                for (int j = 0; j < 16; j++) {
                    var lp = UnpackObjPos(lpn.m_localPosition[j]);
                    int t0 = blk.m_boneIndices[j*3], t1 = blk.m_boneIndices[j*3+1], t2 = blk.m_boneIndices[j*3+2];
                    float w0 = blk.m_boneWeights[j*3]/255f, w1 = blk.m_boneWeights[j*3+1]/255f, w2 = blk.m_boneWeights[j*3+2]/255f;
                    _op3Verts.Add(new MdVert {
                        Idx = blk.m_vertexIndices[j],
                        LocalP = lp,
                        LocalT0 = Vector3.Transform(lp, _op3TriFromMesh[t0]),
                        LocalT1 = w1 > 0f ? Vector3.Transform(lp, _op3TriFromMesh[t1]) : Vector3.Zero,
                        LocalT2 = w2 > 0f ? Vector3.Transform(lp, _op3TriFromMesh[t2]) : Vector3.Zero,
                        T0 = t0, T1 = t1, T2 = t2,
                        W0 = w0, W1 = w1, W2 = w2,
                    });
                }
            }

            // Parse OP[5] (Skin Update Vertex - optional PNTOperator with partialWrite=true)
            var op5 = cd.m_operators.OfType<hclObjectSpaceSkinPNTOperator>().FirstOrDefault(o => o.m_objectSpaceDeformer != null && o.m_objectSpaceDeformer.m_partialWrite);
            if (op5 != null) {
                _op5Sub = op5.m_transformSubset.Select(u => (int)u).ToList();
                _op5Inv = op5.m_boneFromSkinMeshTransforms;
                _op5SkinM = new Matrix4x4[_op5Sub.Count];
                DecodeObjectSpaceSkin(op5.m_objectSpaceDeformer, null, op5.m_localPNTs, _op5Verts);
            } else {
                _op5Sub = new List<int>();
                _op5Inv = new List<Matrix4x4>();
                _op5SkinM = Array.Empty<Matrix4x4>();
            }

            // Constraints & full simulate operator config (default state 0)
            foreach (var cs in Sim.m_staticConstraintSets) {
                if (cs is hclCompressibleLinkConstraintSet c) _cmp = c;
                else if (cs is hclStandardLinkConstraintSet st) _std = st;
                else if (cs is hclStretchLinkConstraintSet s) _str = s;
                else if (cs is hclLocalRangeConstraintSet l) {
                    _lr = l;
                    foreach (var lc in l.m_localConstraints) {
                        int pi = lc.m_particleIndex;
                        if (pi < 0 || pi >= NumP) continue;
                        int off = pi * 3;
                        if (l.m_applyNormalComponent) {
                            StaticLrLimits[off + 0] = float.IsNaN(StaticLrLimits[off + 0]) ? lc.m_minNormalDistance : MathF.Max(StaticLrLimits[off + 0], lc.m_minNormalDistance);
                            StaticLrLimits[off + 1] = float.IsNaN(StaticLrLimits[off + 1]) ? lc.m_maxNormalDistance : MathF.Min(StaticLrLimits[off + 1], lc.m_maxNormalDistance);
                        }
                        StaticLrLimits[off + 2] = float.IsNaN(StaticLrLimits[off + 2]) ? lc.m_maximumDistance : MathF.Min(StaticLrLimits[off + 2], lc.m_maximumDistance);
                    }
                }
                else if (cs is hclBendStiffnessConstraintSet b) _bnd = b;
            }
            var simOp = cd.m_operators.OfType<hclSimulateOperator>().First();
            var cfg = simOp.m_simulateOpConfigs[0];
            SubSteps = Math.Max(1, (int)cfg.m_subSteps);
            AuthoredSubSteps = SubSteps;
            NumSolveIterations = Math.Max(1, (int)cfg.m_numberOfSolveIterations);
            AdaptConstraintStiffness = cfg.m_adaptConstraintStiffness;

            // Compute human-readable effective constraint stiffness & friction summaries for A/B diffing
            {
                double sumLk = 0; int cntLk = 0;
                if (_cmp != null) {
                    foreach (var lk in _cmp.m_links) {
                        float im = Sim.m_particleDatas[lk.m_particleA].m_invMass + Sim.m_particleDatas[lk.m_particleB].m_invMass;
                        if (im > 1e-6f) { sumLk += lk.m_stiffness * im; cntLk++; }
                    }
                }
                if (_std != null) {
                    foreach (var lk in _std.m_links) {
                        float im = Sim.m_particleDatas[lk.m_particleA].m_invMass + Sim.m_particleDatas[lk.m_particleB].m_invMass;
                        if (im > 1e-6f) { sumLk += lk.m_stiffness * im; cntLk++; }
                    }
                }
                AuthoredLinkStiffMean = cntLk > 0 ? (float)(sumLk / cntLk) : 0f;

                double sumB = 0; int cntB = 0;
                if (_bnd != null) {
                    foreach (var lk in _bnd.m_links) {
                        float denom =
                            lk.m_weightA * lk.m_weightA * Sim.m_particleDatas[lk.m_particleA].m_invMass +
                            lk.m_weightB * lk.m_weightB * Sim.m_particleDatas[lk.m_particleB].m_invMass +
                            lk.m_weightC * lk.m_weightC * Sim.m_particleDatas[lk.m_particleC].m_invMass +
                            lk.m_weightD * lk.m_weightD * Sim.m_particleDatas[lk.m_particleD].m_invMass;
                        if (denom > 1e-6f) { sumB += Math.Abs(lk.m_bendStiffness) * denom; cntB++; }
                    }
                }
                AuthoredBendStiffMean = cntB > 0 ? (float)(sumB / cntB) : 0f;

                double sumS = 0; int cntS = 0;
                if (_str != null) {
                    foreach (var lk in _str.m_links) { sumS += lk.m_stiffness; cntS++; }
                }
                AuthoredStretchStiffMean = cntS > 0 ? (float)(sumS / cntS) : 0f;
                AuthoredLrStiff = _lr != null ? _lr.m_stiffness : 0f;

                double sumF = 0; int cntF = 0;
                for (int i = 0; i < NumP; i++) {
                    if (Sim.m_particleDatas[i].m_invMass > 0f) { sumF += Sim.m_particleDatas[i].m_friction; cntF++; }
                }
                AuthoredFrictionMean = cntF > 0 ? (float)(sumF / cntF) : 0f;
            }
            if (cfg.m_constraintExecution != null && cfg.m_constraintExecution.Count > 0) {
                ExecOrderFull = cfg.m_constraintExecution.Select(x => (int)x).ToList();
            } else {
                for (int cid = 0; cid < Sim.m_staticConstraintSets.Count; cid++) ExecOrderFull.Add(cid);
                ExecOrderFull.Add(-1);
            }
            _execOrderLegacy = ExecOrderFull.Where(x => x >= 0).ToList();

            for (int c = 0; c < nCol; c++) {
                bool instEn = Sim.m_perInstanceCollidables[c].m_enabled;
                bool cfgEn = cfg.m_useAllInstanceCollidables || (cfg.m_instanceCollidablesUsed != null && c < cfg.m_instanceCollidablesUsed.Count && cfg.m_instanceCollidablesUsed[c]);
                CollidableEnabled[c] = instEn && cfgEn;
                var shp = Sim.m_perInstanceCollidables[c].m_shape;
                if (shp is hclTaperedCapsuleShape tcap) {
                    _colType[c] = 2;
                    _colBaseLocalA[c] = _colEffLocalA[c] = new Vector3(tcap.m_small.X, tcap.m_small.Y, tcap.m_small.Z);
                    _colBaseLocalB[c] = _colEffLocalB[c] = new Vector3(tcap.m_big.X, tcap.m_big.Y, tcap.m_big.Z);
                    _colBaseRadA[c] = _colRadA[c] = tcap.m_smallRadius;
                    _colBaseRadB[c] = _colRadB[c] = tcap.m_bigRadius;
                } else if (shp is hclCapsuleShape cap) {
                    _colType[c] = 1;
                    _colBaseLocalA[c] = _colEffLocalA[c] = new Vector3(cap.m_start.X, cap.m_start.Y, cap.m_start.Z);
                    _colBaseLocalB[c] = _colEffLocalB[c] = new Vector3(cap.m_end.X, cap.m_end.Y, cap.m_end.Z);
                    _colBaseRadA[c] = _colBaseRadB[c] = _colRadA[c] = _colRadB[c] = cap.m_radius;
                } else if (shp is hclSphereShape sph) {
                    _colType[c] = 0;
                    _colBaseLocalA[c] = _colBaseLocalB[c] = _colEffLocalA[c] = _colEffLocalB[c] = new Vector3(sph.m_sphere.m_pos.X, sph.m_sphere.m_pos.Y, sph.m_sphere.m_pos.Z);
                    _colBaseRadA[c] = _colBaseRadB[c] = _colRadA[c] = _colRadB[c] = sph.m_sphere.m_pos.W;
                } else {
                    _colType[c] = -1;
                }
            }
        }

        static Quaternion ExtractUnitQuat(Matrix4x4 m) {
            // Orthonormalize upper 3x3 rows (row-vector convention) to avoid scale/drift skew
            var x = new Vector3(m.M11, m.M12, m.M13);
            var y = new Vector3(m.M21, m.M22, m.M23);
            var z = new Vector3(m.M31, m.M32, m.M33);
            if (x.LengthSquared() < 1e-10f || y.LengthSquared() < 1e-10f) return Quaternion.Identity;
            x = Vector3.Normalize(x);
            y = y - x * Vector3.Dot(y, x);
            if (y.LengthSquared() < 1e-10f) return Quaternion.Identity;
            y = Vector3.Normalize(y);
            z = Vector3.Cross(x, y);
            var rot = new Matrix4x4(
                x.X, x.Y, x.Z, 0f,
                y.X, y.Y, y.Z, 0f,
                z.X, z.Y, z.Z, 0f,
                0f,  0f,  0f,  1f);
            return Quaternion.Normalize(Quaternion.CreateFromRotationMatrix(rot));
        }

        // Exact world-space angular velocity matching System.Numerics row-vector matrices:
        // r_goal = r_prev * (Transpose(R_prev) * R_goal) ~= r_prev + dt * Cross(angVel, r_prev)
        public static Vector3 ComputeAngularVelocity(Quaternion qPrev, Quaternion qGoal, float dt) {
            if (dt <= 1e-6f) return Vector3.Zero;
            var rPrev = Matrix4x4.CreateFromQuaternion(qPrev);
            var rGoal = Matrix4x4.CreateFromQuaternion(qGoal);
            // v_goal = v_prev * R_rel  => R_rel = Transpose(R_prev) * R_goal
            var rRel = Matrix4x4.Transpose(rPrev) * rGoal;
            var dq = Quaternion.Normalize(Quaternion.CreateFromRotationMatrix(rRel));
            if (dq.W < 0f) dq = new Quaternion(-dq.X, -dq.Y, -dq.Z, -dq.W);
            float vLenSq = dq.X * dq.X + dq.Y * dq.Y + dq.Z * dq.Z;
            if (vLenSq <= 1e-12f) return Vector3.Zero;
            float vLen = MathF.Sqrt(vLenSq);
            float angle = 2f * MathF.Atan2(vLen, Math.Clamp(dq.W, -1f, 1f));
            // For row-vector rotation v' = v * R(axis, angle), v' - v = -angle * Cross(axis, v) -> wait, verified in unit test:
            // R_y(+theta) maps (1,0,0) -> (cos,0,-sin), and Cross((0,+1,0),(1,0,0)) = (0,0,-1) -> SAME sign!
            // Quaternion.CreateFromAxisAngle((0,1,0), +theta) creates R_y(+theta) with row 0 = (cos, 0, -sin).
            // So axis = (dq.X, dq.Y, dq.Z) / vLen, angVel = axis * (angle / dt).
            return new Vector3(dq.X, dq.Y, dq.Z) * (angle / (vLen * dt));
        }

        public void SetParticleState(Vector3[] pos, Vector3[] prev, float lastSubStepDt) {
            Array.Copy(pos, Pos, NumP);
            Array.Copy(prev, Prev, NumP);
            _lastSubStepDt = lastSubStepDt;
            _prevDt = lastSubStepDt;
        }

        public void SetCollidableHistory(Matrix4x4[] skelW) {
            int nCol = Sim.m_perInstanceCollidables.Count;
            for (int ci = 0; ci < nCol; ci++) {
                int bi = (int)Sim.m_collidableTransformMap.m_transformIndices[ci];
                var wm = Sim.m_collidableTransformMap.m_offsets[ci] * skelW[bi];
                _prevColPos[ci] = wm.Translation;
                _prevColRot[ci] = ExtractUnitQuat(wm);
                if (_colType[ci] == 2 || _colType[ci] == 1) {
                    _prevColA[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                    _prevColB[ci] = Vector3.Transform(_colEffLocalB[ci], wm);
                } else if (_colType[ci] == 0) {
                    _prevColA[ci] = _prevColB[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                }
            }
            _colInit = true;
            _hasPrevCol = true;
        }

        public void SetCollidableHistoryRaw(Vector3[] colPos, Quaternion[] colRot) {
            int nCol = Math.Min(Sim.m_perInstanceCollidables.Count, colPos.Length);
            for (int ci = 0; ci < nCol; ci++) {
                _prevColPos[ci] = colPos[ci];
                _prevColRot[ci] = Quaternion.Normalize(colRot[ci]);
                var wm = Matrix4x4.CreateFromQuaternion(_prevColRot[ci]) * Matrix4x4.CreateTranslation(_prevColPos[ci]);
                if (_colType[ci] == 2 || _colType[ci] == 1) {
                    _prevColA[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                    _prevColB[ci] = Vector3.Transform(_colEffLocalB[ci], wm);
                } else if (_colType[ci] == 0) {
                    _prevColA[ci] = _prevColB[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                }
            }
            _colInit = true;
            _hasPrevCol = true;
        }

        public void SetTransferMotionHistory(Matrix4x4 prevWorldFromModel) {
            _prevTmPos = prevWorldFromModel.Translation;
            _prevTmRot = ExtractUnitQuat(prevWorldFromModel);
            _tmInit = true;
        }

        public void ResetToPose(Matrix4x4[] skelW) {
            EvalOp0(skelW);
            for (int i = 0; i < NumP; i++) Pos[i] = Prev[i] = RefP[i];
            SetCollidableHistory(skelW);
            bool tmOn = IsTmActive();
            if (tmOn) {
                int tmBi = (int)Sim.m_transferMotionData.m_transformIndex;
                if (tmBi <= 0 && FallbackTmBoneIdx > 0) tmBi = FallbackTmBoneIdx;
                if (tmBi >= 0 && tmBi < skelW.Length) SetTransferMotionHistory(skelW[tmBi]);
                else _tmInit = false;
            } else {
                _tmInit = false;
            }
            _lastSubStepDt = 0f;
            _prevDt = 0f;
        }

        public void EvalOp0Public(Matrix4x4[] skelW) { EvalOp0(skelW); }

        static void DecodeObjectSpaceSkin(
            hclObjectSpaceDeformer def,
            List<hclObjectSpaceDeformer.LocalBlockPN> pns,
            List<hclObjectSpaceDeformer.LocalBlockPNT> pnts,
            List<SkinVert> dst
        ) {
            int i4 = 0, i3 = 0, i2 = 0, i1 = 0;
            for (int blk = 0; blk < def.m_controlBytes.Count; blk++) {
                byte cb = def.m_controlBytes[blk];
                for (int j = 0; j < 16; j++) {
                    Vector3 lp = pns != null ? UnpackObjPos(pns[blk].m_localPosition[j]) : UnpackObjPos(pnts[blk].m_localPosition[j]);
                    Vector3 ln = pns != null ? UnpackUnitNormal(pns[blk].m_localNormal[j]) : UnpackUnitNormal(pnts[blk].m_localNormal[j]);
                    if (cb == 0) {
                        var fb = def.m_fourBlendEntries[i4];
                        dst.Add(new SkinVert { Idx=fb.m_vertexIndices[j], LocalP=lp, LocalN=ln, Count=4,
                            B0=fb.m_boneIndices[j*4], B1=fb.m_boneIndices[j*4+1], B2=fb.m_boneIndices[j*4+2], B3=fb.m_boneIndices[j*4+3],
                            W0=fb.m_boneWeights[j*4]/255f, W1=fb.m_boneWeights[j*4+1]/255f, W2=fb.m_boneWeights[j*4+2]/255f, W3=fb.m_boneWeights[j*4+3]/255f });
                    } else if (cb == 1) {
                        var tb = def.m_threeBlendEntries[i3];
                        dst.Add(new SkinVert { Idx=tb.m_vertexIndices[j], LocalP=lp, LocalN=ln, Count=3,
                            B0=tb.m_boneIndices[j*3], B1=tb.m_boneIndices[j*3+1], B2=tb.m_boneIndices[j*3+2],
                            W0=tb.m_boneWeights[j*3]/255f, W1=tb.m_boneWeights[j*3+1]/255f, W2=tb.m_boneWeights[j*3+2]/255f });
                    } else if (cb == 2) {
                        var tb = def.m_twoBlendEntries[i2];
                        dst.Add(new SkinVert { Idx=tb.m_vertexIndices[j], LocalP=lp, LocalN=ln, Count=2,
                            B0=tb.m_boneIndices[j*2], B1=tb.m_boneIndices[j*2+1],
                            W0=tb.m_boneWeights[j*2]/255f, W1=tb.m_boneWeights[j*2+1]/255f });
                    } else if (cb == 3) {
                        var ob = def.m_oneBlendEntries[i1];
                        dst.Add(new SkinVert { Idx=ob.m_vertexIndices[j], LocalP=lp, LocalN=ln, Count=1, B0=ob.m_boneIndices[j], W0=1f });
                    }
                }
                if (cb == 0) i4++; else if (cb == 1) i3++; else if (cb == 2) i2++; else if (cb == 3) i1++;
            }
        }

        void EvalOp0(Matrix4x4[] skelW) {
            var skinM = _op0SkinM;
            for (int i = 0; i < skinM.Length; i++) skinM[i] = _op0Inv[i] * skelW[_op0Sub[i]];
            for (int idx = 0; idx < _op0Verts.Count; idx++) {
                var sv = _op0Verts[idx];
                Vector3 wp = Vector3.Transform(sv.LocalP, skinM[sv.B0]) * sv.W0;
                Vector3 wn = Vector3.TransformNormal(sv.LocalN, skinM[sv.B0]) * sv.W0;
                if (sv.Count >= 2 && sv.W1 > 0f) { wp += Vector3.Transform(sv.LocalP, skinM[sv.B1]) * sv.W1; wn += Vector3.TransformNormal(sv.LocalN, skinM[sv.B1]) * sv.W1; }
                if (sv.Count >= 3 && sv.W2 > 0f) { wp += Vector3.Transform(sv.LocalP, skinM[sv.B2]) * sv.W2; wn += Vector3.TransformNormal(sv.LocalN, skinM[sv.B2]) * sv.W2; }
                if (sv.Count >= 4 && sv.W3 > 0f) { wp += Vector3.Transform(sv.LocalP, skinM[sv.B3]) * sv.W3; wn += Vector3.TransformNormal(sv.LocalN, skinM[sv.B3]) * sv.W3; }
                RefP[sv.Idx] = wp;
                RefN[sv.Idx] = wn.LengthSquared() > 1e-8f ? Vector3.Normalize(wn) : Vector3.UnitZ;
            }
        }

        float GetConstraintStiffness(object cs, int subStepIndex, int numSubSteps) {
            if (!AdaptConstraintStiffness || numSubSteps <= 1) return 1.0f;
            if (cs is hclLocalRangeConstraintSet) return (subStepIndex == numSubSteps - 1) ? 1.0f : 0.0f;
            return ComputeAdaptStiffnessFactor(AdaptConstraintStiffness, numSubSteps);
        }

        void SolveSingleCollisionPass(int nCol, float timeSubStep) {
            bool useLandCol = Sim.m_landscapeCollisionEnabled;
            float pRadDelta = ParticleRadiusDeltaM;
            float fricScale = FrictionScale;
            for (int i = 0; i < NumP; i++) {
                float imI = Sim.m_particleDatas[i].m_invMass;
                if (imI == 0f) continue;
                if (EnableColliders) {
                uint mask = Sim.m_staticCollisionMasks[i];
                float pr = ComputeEffectiveParticleRadius(Sim.m_particleDatas[i].m_radius, imI, pRadDelta);
                float fric = Math.Clamp(ComputeEffectiveParticleFriction(Sim.m_particleDatas[i].m_friction, imI, fricScale), 0f, 1f);
                for (int ci = 0; ci < nCol; ci++) {
                    if (!CollidableEnabled[ci] || !_colOk[ci]) continue;
                    if ((mask & (1u << ci)) == 0) continue;

                    bool hit = false;
                    Vector3 newP = Pos[i];
                    Vector3 dir = Vector3.UnitY;

                    if (_colType[ci] == 2) {
                        float rS = _colRadA[ci] + pr, rB = _colRadB[ci] + pr;
                        var ab = _colCapB[ci] - _colCapA[ci];
                        float L = ab.Length();
                        if (L < 1e-6f) {
                            float r = MathF.Max(rS, rB);
                            var diff0 = Pos[i] - _colCapA[ci]; float d2 = diff0.LengthSquared();
                            if (d2 < r * r) {
                                float d = MathF.Sqrt(d2); dir = d > 1e-5f ? diff0 / d : RefN[i];
                                newP = _colCapA[ci] + dir * r; hit = true;
                            }
                        } else {
                            var axis = ab / L;
                            float sinT = Math.Clamp((rB - rS) / L, -0.999f, 0.999f);
                            float cosT = MathF.Sqrt(MathF.Max(1e-6f, 1f - sinT * sinT));
                            float tanT = sinT / cosT;
                            var v = Pos[i] - _colCapA[ci];
                            float h = Vector3.Dot(v, axis);
                            var perp = v - axis * h;
                            float rho = perp.Length();
                            float sProj = h + rho * tanT;
                            if (sProj <= 0f) {
                                float d2 = v.LengthSquared();
                                if (d2 < rS * rS) {
                                    float d = MathF.Sqrt(d2); dir = d > 1e-5f ? v / d : RefN[i];
                                    newP = _colCapA[ci] + dir * rS; hit = true;
                                }
                            } else if (sProj >= L) {
                                var vb = Pos[i] - _colCapB[ci]; float d2 = vb.LengthSquared();
                                if (d2 < rB * rB) {
                                    float d = MathF.Sqrt(d2); dir = d > 1e-5f ? vb / d : RefN[i];
                                    newP = _colCapB[ci] + dir * rB; hit = true;
                                }
                            } else {
                                float sd = rho * cosT - h * sinT - rS;
                                if (sd < 0f) {
                                    Vector3 uPerp;
                                    if (rho > 1e-5f) uPerp = perp / rho;
                                    else {
                                        var fn = RefN[i] - axis * Vector3.Dot(RefN[i], axis);
                                        uPerp = fn.LengthSquared() > 1e-6f ? Vector3.Normalize(fn) : Vector3.Normalize(Vector3.Cross(axis, MathF.Abs(axis.X) < 0.9f ? Vector3.UnitX : Vector3.UnitY));
                                    }
                                    dir = Vector3.Normalize(uPerp * cosT - axis * sinT);
                                    newP = Pos[i] - dir * sd; hit = true;
                                }
                            }
                        }
                    } else if (_colType[ci] == 1) {
                        float rad = _colRadA[ci] + pr;
                        var ab = _colCapB[ci] - _colCapA[ci];
                        float l2 = ab.LengthSquared();
                        float t = l2 > 1e-8f ? Math.Clamp(Vector3.Dot(Pos[i] - _colCapA[ci], ab) / l2, 0f, 1f) : 0f;
                        var closest = _colCapA[ci] + ab * t;
                        var diff = Pos[i] - closest;
                        float dist2 = diff.LengthSquared();
                        if (dist2 < rad * rad) {
                            float d = MathF.Sqrt(dist2);
                            dir = d > 1e-5f ? diff / d : RefN[i];
                            newP = closest + dir * rad; hit = true;
                        }
                    } else if (_colType[ci] == 0) {
                        float rad = _colRadA[ci] + pr;
                        var diff = Pos[i] - _colCapA[ci];
                        float dist2 = diff.LengthSquared();
                        if (dist2 < rad * rad) {
                            float d = MathF.Sqrt(dist2);
                            dir = d > 1e-5f ? diff / d : RefN[i];
                            newP = _colCapA[ci] + dir * rad; hit = true;
                        }
                    }

                    if (hit) {
                        float pen = Vector3.Distance(newP, Pos[i]);
                        LastFlags[i] |= 8;
                        if (pen > LastColPenM[i]) LastColPenM[i] = pen;
                        LastColHits[ci]++;
                        // Exact hclRegularContactHandler::_solveContact (hclContactHandler.h:51-67)
                        if (fric > 0f && pen > FrictionMinPenM) {
                            var contactPoint = newP - dir * pr;
                            var contactVel = _linVel[ci] + Vector3.Cross(_angVel[ci], contactPoint - _subPos[ci]);
                            var tangDisp = (newP - Prev[i]) - timeSubStep * contactVel;
                            tangDisp -= Vector3.Dot(tangDisp, dir) * dir;
                            Prev[i] += fric * tangDisp;
                        }
                        Pos[i] = newP;
                    }
                }
                } // end EnableColliders
                if (useLandCol && Pos[i].Y < 0.004f) {
                    LastFlags[i] |= 16;
                    Pos[i] = new Vector3(Pos[i].X, 0.004f, Pos[i].Z);
                }
            }
        }

        void ComputeFinalStrain() {
            Array.Clear(LastStretchRatio, 0, NumP);
            Array.Clear(LastCompRatio, 0, NumP);
            void Accum(int a, int b, float restLen, bool allowComp) {
                if (restLen <= 1e-6f) return;
                float l = Vector3.Distance(Pos[b], Pos[a]);
                float st = (l - restLen) / restLen;
                if (st > 0f) {
                    if (st > LastStretchRatio[a]) LastStretchRatio[a] = st;
                    if (st > LastStretchRatio[b]) LastStretchRatio[b] = st;
                } else if (allowComp) {
                    float cp = -st;
                    if (cp > LastCompRatio[a]) LastCompRatio[a] = cp;
                    if (cp > LastCompRatio[b]) LastCompRatio[b] = cp;
                }
            }
            foreach (var cs in Sim.m_staticConstraintSets) {
                if (cs is hclCompressibleLinkConstraintSet cmpCs)
                    foreach (var lk in cmpCs.m_links) Accum(lk.m_particleA, lk.m_particleB, lk.m_restLength, true);
                else if (cs is hclStandardLinkConstraintSet stdCs)
                    foreach (var lk in stdCs.m_links) Accum(lk.m_particleA, lk.m_particleB, lk.m_restLength, true);
                else if (cs is hclStretchLinkConstraintSet strCs)
                    foreach (var lk in strCs.m_links) Accum(lk.m_particleA, lk.m_particleB, lk.m_restLength, false);
            }
        }

        public void WriteDispMap(string path) {
            using var bw = new BinaryWriter(File.Create(path));
            bw.Write(_op3Verts.Count);
            foreach (var mv in _op3Verts) {
                bw.Write(mv.Idx);
                bw.Write(mv.T0); bw.Write(mv.T1); bw.Write(mv.T2);
                bw.Write(mv.W0); bw.Write(mv.W1); bw.Write(mv.W2);
            }
            bw.Write(_op5Verts.Count);
            foreach (var sv in _op5Verts) bw.Write(sv.Idx);
        }

        // Compute display-mesh root-exempt triangle mask: excludes triangles touching rigid OP[5] seam vertices
        // or lying inside the first ring of sim triangles attached to fixed (invMass==0 / LocalRange==0) particles. [Gemini-Web]
        public bool[] ComputeRootExemptTris(int[] dispTris) {
            int nTris = dispTris.Length / 3;
            var exempt = new bool[nTris];
            var fixedSim = new bool[NumP];
            for (int k = 0; k < FixedParticles.Length; k++) {
                int pi = FixedParticles[k];
                if (pi >= 0 && pi < NumP) fixedSim[pi] = true;
            }
            for (int i = 0; i < NumP; i++) {
                if (Sim.m_particleDatas[i].m_invMass == 0f) fixedSim[i] = true;
                float lrMax = StaticLrLimits[i * 3 + 2];
                if (!float.IsNaN(lrMax) && lrMax <= 1e-4f) fixedSim[i] = true;
            }
            int nSimT = _simTris.Count / 3;
            var simTriHasFixed = new bool[nSimT];
            for (int t = 0; t < nSimT; t++) {
                int a = _simTris[t * 3], b = _simTris[t * 3 + 1], c = _simTris[t * 3 + 2];
                if ((a < NumP && fixedSim[a]) || (b < NumP && fixedSim[b]) || (c < NumP && fixedSim[c]))
                    simTriHasFixed[t] = true;
            }
            var isPinned = new bool[NumDispV];
            var isNearFixed = new bool[NumDispV];
            foreach (var sv in _op5Verts) {
                if (sv.Idx >= 0 && sv.Idx < NumDispV) isPinned[sv.Idx] = true;
            }
            foreach (var mv in _op3Verts) {
                if (mv.Idx < 0 || mv.Idx >= NumDispV) continue;
                bool near = false;
                if (mv.W0 > 0.25f && mv.T0 >= 0 && mv.T0 < nSimT && simTriHasFixed[mv.T0]) near = true;
                else if (mv.W1 > 0.25f && mv.T1 >= 0 && mv.T1 < nSimT && simTriHasFixed[mv.T1]) near = true;
                else if (mv.W2 > 0.25f && mv.T2 >= 0 && mv.T2 < nSimT && simTriHasFixed[mv.T2]) near = true;
                if (near) isNearFixed[mv.Idx] = true;
            }
            for (int t = 0; t < nTris; t++) {
                int v0 = dispTris[t * 3], v1 = dispTris[t * 3 + 1], v2 = dispTris[t * 3 + 2];
                if ((v0 >= 0 && v0 < NumDispV && isPinned[v0]) ||
                    (v1 >= 0 && v1 < NumDispV && isPinned[v1]) ||
                    (v2 >= 0 && v2 < NumDispV && isPinned[v2])) {
                    exempt[t] = true;
                    continue;
                }
                int nf = 0;
                if (v0 >= 0 && v0 < NumDispV && isNearFixed[v0]) nf++;
                if (v1 >= 0 && v1 < NumDispV && isNearFixed[v1]) nf++;
                if (v2 >= 0 && v2 < NumDispV && isNearFixed[v2]) nf++;
                if (nf >= 2) exempt[t] = true;
            }
            return exempt;
        }

        void UpdateDisplayMesh(Matrix4x4[] skelW) {
            // OP[3]: MeshMeshDeformPN -> DispOut (respects SCALE_NORMAL_IGNORE vs SCALE_NORMAL_APPLY)
            int nSimT = _simTris.Count / 3;
            var triFrames = _op3TriFrames;
            for (int t = 0; t < nSimT; t++) {
                var p0 = Pos[_simTris[t*3]]; var p1 = Pos[_simTris[t*3+1]]; var p2 = Pos[_simTris[t*3+2]];
                var cen = (p0 + p1 + p2) * (1f / 3f); var r0 = p0 - cen; var r1 = p1 - cen; var r2 = Vector3.Cross(r0, r1);
                float r2LenSq = r2.LengthSquared();
                if (r2LenSq < 1e-10f) r2 = _op3IgnoreNormalScale ? Vector3.UnitZ : new Vector3(0, 0, 1e-4f);
                else if (_op3IgnoreNormalScale) r2 /= MathF.Sqrt(r2LenSq);
                triFrames[t] = new Matrix4x4(r0.X,r0.Y,r0.Z,0, r1.X,r1.Y,r1.Z,0, r2.X,r2.Y,r2.Z,0, cen.X,cen.Y,cen.Z,1);
            }
            for (int idx = 0; idx < _op3Verts.Count; idx++) {
                var mv = _op3Verts[idx];
                var r = Vector3.Transform(mv.LocalT0, triFrames[mv.T0]) * mv.W0;
                if (mv.W1 > 0f) r += Vector3.Transform(mv.LocalT1, triFrames[mv.T1]) * mv.W1;
                if (mv.W2 > 0f) r += Vector3.Transform(mv.LocalT2, triFrames[mv.T2]) * mv.W2;
                DispOut[mv.Idx] = r;
            }

            // OP[5]: Skin Update Vertex -> DispOut
            var op5M = _op5SkinM;
            for (int i = 0; i < op5M.Length; i++) op5M[i] = _op5Inv[i] * skelW[_op5Sub[i]];
            for (int idx = 0; idx < _op5Verts.Count; idx++) {
                var sv = _op5Verts[idx];
                var wp = Vector3.Transform(sv.LocalP, op5M[sv.B0]) * sv.W0;
                if (sv.Count >= 2 && sv.W1 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B1]) * sv.W1;
                if (sv.Count >= 3 && sv.W2 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B2]) * sv.W2;
                if (sv.Count >= 4 && sv.W3 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B3]) * sv.W3;
                DispOut[sv.Idx] = wp;
            }
        }

        public void EvalOp5Public(Matrix4x4[] skelW) {
            var op5M = _op5SkinM;
            for (int i = 0; i < op5M.Length; i++) op5M[i] = _op5Inv[i] * skelW[_op5Sub[i]];
            for (int idx = 0; idx < _op5Verts.Count; idx++) {
                var sv = _op5Verts[idx];
                var wp = Vector3.Transform(sv.LocalP, op5M[sv.B0]) * sv.W0;
                if (sv.Count >= 2 && sv.W1 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B1]) * sv.W1;
                if (sv.Count >= 3 && sv.W2 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B2]) * sv.W2;
                if (sv.Count >= 4 && sv.W3 > 0f) wp += Vector3.Transform(sv.LocalP, op5M[sv.B3]) * sv.W3;
                DispOut[sv.Idx] = wp;
            }
        } // [Antigravity]

        public void Step(Matrix4x4[] skelW, float dt, bool updateDisplay = true) {
            if (LegacyMode) { StepLegacy(skelW, dt, updateDisplay); return; }

            // 0. Clear per-frame diagnostic telemetry
            Array.Clear(LastFlags, 0, NumP);
            Array.Clear(LastLrClampM, 0, NumP);
            Array.Clear(LastColPenM, 0, NumP);
            Array.Clear(LastColHits, 0, LastColHits.Length);

            // 1. Save previous fixed positions before OP[0]
            for (int k = 0; k < FixedParticles.Length; k++) _oldFixed[k] = Pos[FixedParticles[k]];

            // 2. Evaluate OP[0] (target fixed positions + LocalRange RefP/RefN)
            EvalOp0(skelW);

            // 2b. TransferMotion (exact Havok 2018 hclSimulateOperatorCpu.cpp:340-372 & hclCharacterUtils.cpp:94-251,532-613) [Gemini-Web]
            bool tmOn = IsTmActive();
            if (tmOn && dt > 1e-6f) {
                var tm = Sim.m_transferMotionData;
                int tmBi = (int)tm.m_transformIndex;
                if (tmBi <= 0 && FallbackTmBoneIdx > 0) tmBi = FallbackTmBoneIdx;
                if (tmBi >= 0 && tmBi < skelW.Length) {
                    var curTmM = skelW[tmBi];
                    var curTmPos = curTmM.Translation;
                    var curTmRot = ExtractUnitQuat(curTmM);
                    if (_tmInit) {
                        var prevM = Matrix4x4.CreateFromQuaternion(_prevTmRot) * Matrix4x4.CreateTranslation(_prevTmPos);
                        var curM = Matrix4x4.CreateFromQuaternion(curTmRot) * Matrix4x4.CreateTranslation(curTmPos);
                        if (Matrix4x4.Invert(prevM, out var invPrevM)) {
                            // Row-vector equivalent of Havok col-vector delta = inv(prev) * cur
                            var deltaM = curM * invPrevM;
                            var deltaTrans = deltaM.Translation;
                            var deltaQ = ExtractUnitQuat(deltaM);
                            if (deltaQ.W < 0f) deltaQ = new Quaternion(-deltaQ.X, -deltaQ.Y, -deltaQ.Z, -deltaQ.W);

                            float tBlend = 0f, rBlend = 0f;
                            float invDt = 1f / dt;
                            bool hasTransCurveOv = TmMinBlendOverride.HasValue || TmMaxBlendOverride.HasValue || TmMinSpeedOverride.HasValue || TmMaxSpeedOverride.HasValue;
                            if (hasTransCurveOv) {
                                float minS = TmMinSpeedOverride ?? tm.m_minTranslationSpeed;
                                float maxS = TmMaxSpeedOverride ?? tm.m_maxTranslationSpeed;
                                if (maxS < minS) maxS = minS;
                                float minB = TmMinBlendOverride ?? (TmBlendOverride ?? tm.m_minTranslationBlend);
                                float maxB = TmMaxBlendOverride ?? (TmBlendOverride ?? tm.m_maxTranslationBlend);
                                float tVel = deltaTrans.Length() * invDt;
                                tBlend = minB;
                                if (tVel >= maxS) tBlend = maxB;
                                else if (tVel > minS) {
                                    float rng = maxS - minS;
                                    tBlend = minB + (rng > 1e-6f ? (maxB - minB) * (tVel - minS) / rng : 0f);
                                }
                            } else if (TmBlendOverride.HasValue) {
                                tBlend = TmBlendOverride.Value;
                            } else if (tm.m_transferTranslationMotion) {
                                float tVel = deltaTrans.Length() * invDt;
                                tBlend = tm.m_minTranslationBlend;
                                if (tVel >= tm.m_maxTranslationSpeed) tBlend = tm.m_maxTranslationBlend;
                                else if (tVel > tm.m_minTranslationSpeed) {
                                    float rng = tm.m_maxTranslationSpeed - tm.m_minTranslationSpeed;
                                    tBlend = tm.m_minTranslationBlend + (rng > 1e-6f ? (tm.m_maxTranslationBlend - tm.m_minTranslationBlend) * (tVel - tm.m_minTranslationSpeed) / rng : 0f);
                                }
                            } else if (TmEnableOverride == true && TmRotEnableOverride != true) {
                                // Authored cloth had TM disabled; default to 0.50 pure translation if user forced TM on without explicit blend
                                tBlend = 0.50f;
                            }

                            bool hasRotCurveOv = TmRotMinSpeedOverride.HasValue || TmRotMaxSpeedOverride.HasValue || TmRotMinBlendOverride.HasValue || TmRotMaxBlendOverride.HasValue;
                            bool rotOn = TmRotEnableOverride ?? (hasRotCurveOv || tm.m_transferRotationMotion);
                            if (rotOn) {
                                float rMinS = TmRotMinSpeedOverride ?? (tm.m_transferRotationMotion ? tm.m_minRotationSpeed : 180f);
                                float rMaxS = TmRotMaxSpeedOverride ?? (tm.m_transferRotationMotion ? tm.m_maxRotationSpeed : 720f);
                                if (rMaxS < rMinS) rMaxS = rMinS;
                                float rMinB = TmRotMinBlendOverride ?? (tm.m_transferRotationMotion ? tm.m_minRotationBlend : 0f);
                                float rMaxB = TmRotMaxBlendOverride ?? (tm.m_transferRotationMotion ? tm.m_maxRotationBlend : 0.60f);
                                float vLenSq = deltaQ.X * deltaQ.X + deltaQ.Y * deltaQ.Y + deltaQ.Z * deltaQ.Z;
                                float rAngleRad = vLenSq > 1e-12f ? 2f * MathF.Atan2(MathF.Sqrt(vLenSq), Math.Clamp(deltaQ.W, -1f, 1f)) : 0f;
                                float rVelDeg = rAngleRad * invDt * 57.2957795f;
                                rBlend = rMinB;
                                if (rVelDeg >= rMaxS) rBlend = rMaxB;
                                else if (rVelDeg > rMinS) {
                                    float rng = rMaxS - rMinS;
                                    rBlend = rMinB + (rng > 1e-6f ? (rMaxB - rMinB) * (rVelDeg - rMinS) / rng : 0f);
                                }
                            }

                            if (tBlend > 0f || rBlend > 0f) {
                                Quaternion blendQ = Quaternion.Identity;
                                if (rBlend > 0f) {
                                    float vLenSq = deltaQ.X * deltaQ.X + deltaQ.Y * deltaQ.Y + deltaQ.Z * deltaQ.Z;
                                    if (vLenSq > 1e-12f) {
                                        float vLen = MathF.Sqrt(vLenSq);
                                        float ang = 2f * MathF.Atan2(vLen, Math.Clamp(deltaQ.W, -1f, 1f)) * rBlend;
                                        blendQ = Quaternion.CreateFromAxisAngle(new Vector3(deltaQ.X / vLen, deltaQ.Y / vLen, deltaQ.Z / vLen), ang);
                                    }
                                }
                                var blendDeltaM = Matrix4x4.CreateFromQuaternion(blendQ) * Matrix4x4.CreateTranslation(deltaTrans * tBlend);
                                var worldDeltaM = invPrevM * blendDeltaM * prevM;
                                var worldDeltaQ = ExtractUnitQuat(worldDeltaM);

                                // Transform dynamic Pos/Prev and fixed Prev (_oldFixed)
                                for (int i = 0; i < NumP; i++) {
                                    if (Sim.m_particleDatas[i].m_invMass > 0f) {
                                        Pos[i] = Vector3.Transform(Pos[i], worldDeltaM);
                                    }
                                    Prev[i] = Vector3.Transform(Prev[i], worldDeltaM);
                                }
                                for (int k = 0; k < FixedParticles.Length; k++) {
                                    _oldFixed[k] = Vector3.Transform(_oldFixed[k], worldDeltaM);
                                }
                                // Reposition previous collidables so implicitSet sees only remaining relative motion
                                if (_colInit) {
                                    int nColTm = Sim.m_perInstanceCollidables.Count;
                                    for (int ci = 0; ci < nColTm; ci++) {
                                        _prevColPos[ci] = Vector3.Transform(_prevColPos[ci], worldDeltaM);
                                        // System.Numerics row-vector M_prev * worldDeltaM corresponds to Hamilton product worldDeltaQ * _prevColRot
                                        _prevColRot[ci] = Quaternion.Normalize(worldDeltaQ * _prevColRot[ci]);
                                    }
                                }
                            }
                        }
                    }
                    _prevTmPos = curTmPos;
                    _prevTmRot = curTmRot;
                    _tmInit = true;
                }
            }

            // 3. Drive collidables & compute implicitSet velocities (hclCollidable.cpp:69-105)
            int nCol = Sim.m_perInstanceCollidables.Count;
            for (int ci = 0; ci < nCol; ci++) {
                int bi = (int)Sim.m_collidableTransformMap.m_transformIndices[ci];
                var wm = Sim.m_collidableTransformMap.m_offsets[ci] * skelW[bi];
                _goalPos[ci] = wm.Translation;
                _goalRot[ci] = ExtractUnitQuat(wm);
                if (!_colInit || dt <= 1e-6f) {
                    _prevColPos[ci] = _goalPos[ci];
                    _prevColRot[ci] = _goalRot[ci];
                    _linVel[ci] = Vector3.Zero;
                    _angVel[ci] = Vector3.Zero;
                } else {
                    _linVel[ci] = (_goalPos[ci] - _prevColPos[ci]) / dt;
                    _angVel[ci] = ComputeAngularVelocity(_prevColRot[ci], _goalRot[ci], dt);
                }
            }

            // 4. Substep timing, variable-dt Prev adjustment (hclSimulateOperatorCpu.cpp:741-754), exact damping
            int subSteps = Math.Max(1, SubSteps);
            float timeSubStep = dt / subSteps;
            if (_lastSubStepDt > 1e-6f && MathF.Abs(timeSubStep - _lastSubStepDt) > 1e-6f) {
                float ratio = 1.0f - timeSubStep / _lastSubStepDt;
                for (int i = 0; i < NumP; i++) {
                    if (Sim.m_particleDatas[i].m_invMass > 0f) {
                        Prev[i] += ratio * (Pos[i] - Prev[i]);
                    }
                }
            }
            _lastSubStepDt = timeSubStep;

            float gDamp = DampingOverride ?? Sim.m_simulationInfo.m_globalDampingPerSecond;
            float effDampInv = gDamp >= 1.0f ? 0.0f : (gDamp <= 0.0f ? 1.0f : MathF.Pow(1.0f - gDamp, timeSubStep));
            if (AirDragPerSec > 0f) effDampInv *= MathF.Max(0f, 1f - AirDragPerSec * timeSubStep);

            var grav = new Vector3(Sim.m_simulationInfo.m_gravity.X, Sim.m_simulationInfo.m_gravity.Y, Sim.m_simulationInfo.m_gravity.Z) * GravityScale;
            var gDt2 = grav * (timeSubStep * timeSubStep);
            bool preserveVel = AdaptConstraintStiffness && (subSteps != 1);

            // 5. Substep loop (hclSimulateOperatorCpu.cpp:470-510)
            for (int sub = 0; sub < subSteps; sub++) {
                float blend = (sub + 1f) / subSteps;

                // 5a. Step collidables forward
                for (int ci = 0; ci < nCol; ci++) {
                    _subPos[ci] = Vector3.Lerp(_prevColPos[ci], _goalPos[ci], blend);
                    var q0 = _prevColRot[ci]; var q1 = _goalRot[ci];
                    if (Quaternion.Dot(q0, q1) < 0f) q1 = new Quaternion(-q1.X, -q1.Y, -q1.Z, -q1.W);
                    _subRot[ci] = Quaternion.Normalize(Quaternion.Slerp(q0, q1, blend));
                    _subColMat[ci] = Matrix4x4.CreateFromQuaternion(_subRot[ci]) * Matrix4x4.CreateTranslation(_subPos[ci]);
                    _colOk[ci] = Matrix4x4.Invert(_subColMat[ci], out _subColInv[ci]);
                    if (_colType[ci] == 2 || _colType[ci] == 1) {
                        _colCapA[ci] = Vector3.Transform(_colEffLocalA[ci], _subColMat[ci]);
                        _colCapB[ci] = Vector3.Transform(_colEffLocalB[ci], _subColMat[ci]);
                    } else if (_colType[ci] == 0) {
                        _colCapA[ci] = _colCapB[ci] = Vector3.Transform(_colEffLocalA[ci], _subColMat[ci]);
                    }
                }

                // 5b. Interpolate fixed particles
                for (int k = 0; k < FixedParticles.Length; k++) {
                    int fIdx = FixedParticles[k];
                    var interp = Vector3.Lerp(_oldFixed[k], RefP[fIdx], blend);
                    Prev[fIdx] = interp;
                    Pos[fIdx] = interp;
                }

                // 5c. Verlet integration (hclIntegrateTaskCpu.cpp:54-60)
                for (int i = 0; i < NumP; i++) {
                    if (Sim.m_particleDatas[i].m_invMass > 0f) {
                        var cur = Pos[i];
                        var next = cur + (cur - Prev[i]) * effDampInv + gDt2;
                        Prev[i] = cur;
                        Pos[i] = next;
                    }
                }

                // 5d. Ordered constraint & collision solve (hclSolveTaskCpu.cpp:121-155)
                for (int iter = 0; iter < NumSolveIterations; iter++) {
                    foreach (int execId in ExecOrderFull) {
                        if (execId == -1) {
                            SolveSingleCollisionPass(nCol, timeSubStep);
                            continue;
                        }
                        if (execId < 0 || execId >= Sim.m_staticConstraintSets.Count) continue;
                        var cs = Sim.m_staticConstraintSets[execId];
                        float cst = GetConstraintStiffness(cs, sub, subSteps);
                        if (cst <= 0f) continue;

                        if (cs is hclLocalRangeConstraintSet lrCs) {
                            if (!EnableLocalRange) continue;
                            // Exact hclLocalRangeConstraintSet.cxx:40-153 + v3.7 depth/sector/normal/stiffness [Antigravity]
                            float lrStiff = ScaleLrStiffness(lrCs.m_stiffness, LrStiffScale) * cst;
                            bool isCyl = (lrCs.m_shapeType == hclLocalRangeConstraintSet.ShapeType.SHAPE_CYLINDER);
                            bool doNorm = lrCs.m_applyNormalComponent;
                            float lrScale = LocalRangeScale;
                            bool hasV37Lr = HasV37LrOverrides;
                            bool doScaleLr = hasV37Lr || MathF.Abs(lrScale - 1.0f) > 1e-6f;
                            ClothGeomBasis gBasis = hasV37Lr ? GetGeomBasis() : null;
                            foreach (var lc in lrCs.m_localConstraints) {
                                int pi = lc.m_particleIndex, ri = lc.m_referenceVertex;
                                float maxD = lc.m_maximumDistance;
                                float minN = lc.m_minNormalDistance;
                                float maxN = lc.m_maxNormalDistance;
                                if (doScaleLr) {
                                    if (hasV37Lr) {
                                        (maxD, minN, maxN) = ComputeEffectiveLocalRange(
                                            maxD, minN, maxN,
                                            gBasis.Depth[pi], gBasis.WFront[pi], gBasis.WSide[pi], gBasis.WBack[pi],
                                            lrScale, true,
                                            LrDepthSlope, LrMaxdFrontScale, LrMaxdSideScale, LrMaxdBackScale,
                                            LrMinNDeltaM, LrMaxNDeltaM
                                        );
                                    } else {
                                        maxD = ScaleLocalRangeValue(maxD, lrScale);
                                        minN = ScaleLocalRangeValue(minN, lrScale);
                                        maxN = ScaleLocalRangeValue(maxN, lrScale);
                                    }
                                }
                                var rP = RefP[ri]; var rN = RefN[ri];
                                var outP = Pos[pi];
                                var origVel = outP - Prev[pi];
                                if (!doNorm) {
                                    var diff = outP - rP;
                                    float dist = diff.Length();
                                    if (dist > 1e-7f) {
                                        float err = (maxD - dist) * lrStiff;
                                        if (err < 0f) {
                                            outP += (diff / dist) * err;
                                            LastFlags[pi] |= 1;
                                            float c = -err; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                        }
                                    }
                                } else if (!isCyl) {
                                    // SHAPE_SPHERE: clip sphere maxDist FIRST, then enforce [minNorm, maxNorm] WITHOUT re-clipping sphere!
                                    var diff = outP - rP;
                                    float dist = diff.Length();
                                    Vector3 dir = dist > 1e-7f ? (diff / dist) : Vector3.Zero;
                                    float err = (maxD - dist) * lrStiff;
                                    if (err < 0f) {
                                        outP += dir * err;
                                        dist += err;
                                        LastFlags[pi] |= 1;
                                        float c = -err; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                    }
                                    float normalDist = dist * Vector3.Dot(dir, rN);
                                    float minErr = normalDist - minN;
                                    if (minErr < 0f) {
                                        outP -= rN * minErr;
                                        LastFlags[pi] |= 2;
                                        float c = -minErr; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                    }
                                    float maxErr = maxN - normalDist;
                                    if (maxErr < 0f) {
                                        outP += rN * maxErr;
                                        LastFlags[pi] |= 4;
                                        float c = -maxErr; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                    }
                                } else {
                                    // SHAPE_CYLINDER: radial clip orthogonal to RefN + stiffness-scaled normal band
                                    var diff = outP - rP;
                                    float normalDist = Vector3.Dot(diff, rN);
                                    var center = rP + rN * normalDist;
                                    var dc = outP - center;
                                    float distC = dc.Length();
                                    if (distC > 1e-7f) {
                                        float err = (maxD - distC) * lrStiff;
                                        if (err < 0f) {
                                            outP += (dc / distC) * err;
                                            LastFlags[pi] |= 1;
                                            float c = -err; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                        }
                                    }
                                    float minErr = (normalDist - minN) * lrStiff;
                                    if (minErr < 0f) {
                                        outP -= rN * minErr;
                                        LastFlags[pi] |= 2;
                                        float c = -minErr; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                    }
                                    float maxErr = (maxN - normalDist) * lrStiff;
                                    if (maxErr < 0f) {
                                        outP += rN * maxErr;
                                        LastFlags[pi] |= 4;
                                        float c = -maxErr; if (c > LastLrClampM[pi]) LastLrClampM[pi] = c;
                                    }
                                }
                                Pos[pi] = outP;
                                if (preserveVel) Prev[pi] = outP - origVel;
                            }
                        } else if (cs is hclCompressibleLinkConstraintSet cmpCs) {
                            // Exact hclCompressibleLinkConstraintSet.cpp:25-70 + v3.7 anisotropic vert/ring & comp_len [Antigravity]
                            bool doAniso = MathF.Abs(VertStiffScale - 1.0f) > 1e-6f || MathF.Abs(RingStiffScale - 1.0f) > 1e-6f;
                            bool doScaleStr = doAniso || MathF.Abs(StretchScale - 1.0f) > 1e-6f;
                            bool doCompScale = MathF.Abs(CompLenScale - 1.0f) > 1e-6f;
                            float[] vwArr = doAniso ? GetSetVertWeights(cmpCs) : null;
                            var links = cmpCs.m_links;
                            for (int li = 0; li < links.Count; li++) {
                                var lk = links[li];
                                int a = lk.m_particleA, b = lk.m_particleB;
                                var d = Pos[b] - Pos[a]; float l = d.Length(); if (l < 1e-7f) continue;
                                float compLen = doCompScale ? ScaleCompLength(lk.m_compressionLength, lk.m_restLength, CompLenScale) : lk.m_compressionLength;
                                float tl = l > lk.m_restLength ? lk.m_restLength : (l < compLen ? compLen : l);
                                if (tl == l) continue;
                                float imA = Sim.m_particleDatas[a].m_invMass;
                                float imB = Sim.m_particleDatas[b].m_invMass;
                                float effScale = doAniso ? StretchScale * (RingStiffScale + (VertStiffScale - RingStiffScale) * vwArr[li]) : StretchScale;
                                float stiff = doScaleStr ? ScaleLinkStiffness(lk.m_stiffness, imA + imB, cst, effScale) : lk.m_stiffness;
                                float factor = (l - tl) * stiff * cst;
                                var dp = (d / l) * factor;
                                Pos[a] += dp * imA;
                                Pos[b] -= dp * imB;
                            }
                        } else if (cs is hclStandardLinkConstraintSet stdCs) {
                            // Exact hclStandardLinkConstraintSet.cpp:24-60 + v3.7 anisotropic vert/ring [Antigravity]
                            bool doAniso = MathF.Abs(VertStiffScale - 1.0f) > 1e-6f || MathF.Abs(RingStiffScale - 1.0f) > 1e-6f;
                            bool doScaleStr = doAniso || MathF.Abs(StretchScale - 1.0f) > 1e-6f;
                            float[] vwArr = doAniso ? GetSetVertWeights(stdCs) : null;
                            var links = stdCs.m_links;
                            for (int li = 0; li < links.Count; li++) {
                                var lk = links[li];
                                int a = lk.m_particleA, b = lk.m_particleB;
                                var d = Pos[b] - Pos[a]; float l = d.Length(); if (l < 1e-7f) continue;
                                float imA = Sim.m_particleDatas[a].m_invMass;
                                float imB = Sim.m_particleDatas[b].m_invMass;
                                float effScale = doAniso ? StretchScale * (RingStiffScale + (VertStiffScale - RingStiffScale) * vwArr[li]) : StretchScale;
                                float stiff = doScaleStr ? ScaleLinkStiffness(lk.m_stiffness, imA + imB, cst, effScale) : lk.m_stiffness;
                                float factor = (l - lk.m_restLength) * stiff * cst;
                                var dp = (d / l) * factor;
                                Pos[a] += dp * imA;
                                Pos[b] -= dp * imB;
                            }
                        } else if (cs is hclBendStiffnessConstraintSet bndCs) {
                            // Exact hclBendStiffnessConstraintSet.cpp:35-175 + v3.7 2-way C->D hinge & rest_curv [Antigravity]
                            bool useRest = bndCs.m_useRestPoseConfig;
                            bool doClamp = bndCs.m_clampBendStiffness;
                            float maxHSq = bndCs.m_maxRestPoseHeightSq;
                            bool doAnisoB = MathF.Abs(BendVertScale - 1.0f) > 1e-6f || MathF.Abs(BendHorizScale - 1.0f) > 1e-6f;
                            bool doScaleBnd = doAnisoB || MathF.Abs(BendScale - 1.0f) > 1e-6f;
                            bool doRestScale = MathF.Abs(RestCurvScale - 1.0f) > 1e-6f;
                            float[] hwArr = doAnisoB ? GetSetVertWeights(bndCs) : null;
                            var links = bndCs.m_links;
                            for (int li = 0; li < links.Count; li++) {
                                var lk = links[li];
                                int a = lk.m_particleA, b = lk.m_particleB, c = lk.m_particleC, d2 = lk.m_particleD;
                                float imA = Sim.m_particleDatas[a].m_invMass;
                                float imB = Sim.m_particleDatas[b].m_invMass;
                                float imC = Sim.m_particleDatas[c].m_invMass;
                                float imD = Sim.m_particleDatas[d2].m_invMass;
                                float rawBs = lk.m_bendStiffness;
                                if (doScaleBnd) {
                                    float denom = lk.m_weightA * lk.m_weightA * imA
                                                + lk.m_weightB * lk.m_weightB * imB
                                                + lk.m_weightC * lk.m_weightC * imC
                                                + lk.m_weightD * lk.m_weightD * imD;
                                    float effB = doAnisoB ? BendScale * (BendHorizScale + (BendVertScale - BendHorizScale) * hwArr[li]) : BendScale;
                                    rawBs = ScaleBendStiffness(rawBs, denom, cst, effB);
                                }
                                float bs = rawBs * cst;
                                var r = lk.m_weightA*Pos[a] + lk.m_weightB*Pos[b] + lk.m_weightC*Pos[c] + lk.m_weightD*Pos[d2];
                                if (useRest) {
                                    var eCA = Pos[a] - Pos[c];
                                    var eCB = Pos[b] - Pos[c];
                                    var eCD = Pos[d2] - Pos[c];
                                    var nC = Vector3.Cross(eCD, eCA);
                                    var nD = Vector3.Cross(eCB, eCD);
                                    float lenNC = nC.Length(), lenND = nD.Length();
                                    float baseSq = eCD.LengthSquared();
                                    if (lenNC > 1e-7f && lenND > 1e-7f && baseSq > 1e-8f) {
                                        nC /= lenNC; nD /= lenND;
                                        var restOff = nC + nD;
                                        float roLen = restOff.Length();
                                        if (roLen > 1e-7f) restOff /= roLen;
                                        float curRC = (lenNC * lenND) / baseSq;
                                        float initRC = doRestScale ? ScaleRestCurvature(lk.m_restCurvature, RestCurvScale) : lk.m_restCurvature;
                                        if (doClamp) {
                                            float rcProd = initRC * curRC;
                                            if (rcProd * rcProd > maxHSq) bs = 0f;
                                        }
                                        r += restOff * (initRC * curRC);
                                    }
                                }
                                Pos[a] += r * (bs * lk.m_weightA * imA);
                                Pos[b] += r * (bs * lk.m_weightB * imB);
                                Pos[c] += r * (bs * lk.m_weightC * imC);
                                Pos[d2] += r * (bs * lk.m_weightD * imD);
                            }
                        } else if (cs is hclStretchLinkConstraintSet strCs) {
                            // Exact hclStretchLinkConstraintSet.cpp:24-46 + v3.7 tether_stiff_scale [Antigravity]
                            float effStr = StretchScale * TetherStiffScale;
                            bool doScaleStr = MathF.Abs(effStr - 1.0f) > 1e-6f;
                            foreach (var lk in strCs.m_links) {
                                int a = lk.m_particleA, b = lk.m_particleB;
                                var d = Pos[b] - Pos[a]; float l = d.Length(); if (l < 1e-7f) continue;
                                float err = lk.m_restLength - l;
                                if (err < 0f) {
                                    float stiff = doScaleStr ? ScaleStretchStiffness(lk.m_stiffness, cst, effStr) : lk.m_stiffness;
                                    Pos[b] += (d / l) * (err * stiff * cst);
                                }
                            }
                        }
                    }
                }
            }

            // 6. Save collidable history & compute final-state strain telemetry
            for (int ci = 0; ci < nCol; ci++) {
                _prevColPos[ci] = _goalPos[ci];
                _prevColRot[ci] = _goalRot[ci];
            }
            _colInit = true;
            ComputeFinalStrain();

            if (updateDisplay) UpdateDisplayMesh(skelW);
        }

        // Preserved v1 solver strictly for side-by-side benchmarking against live .nrcloth captures
        void StepLegacy(Matrix4x4[] skelW, float dt, bool updateDisplay) {
            EvalOp0(skelW);
            var grav = new Vector3(Sim.m_simulationInfo.m_gravity.X, Sim.m_simulationInfo.m_gravity.Y, Sim.m_simulationInfo.m_gravity.Z);
            float damp = MathF.Pow(Math.Max(1e-6f, 1f - Sim.m_simulationInfo.m_globalDampingPerSecond), dt) * MathF.Exp(-0.12f * dt);
            float dtRatio = (_prevDt > 1e-5f) ? (dt / _prevDt) : 1f;
            _prevDt = dt;

            for (int i = 0; i < NumP; i++) {
                if (Sim.m_particleDatas[i].m_invMass == 0f) {
                    Pos[i] = RefP[i]; Prev[i] = RefP[i];
                } else {
                    var v = (Pos[i] - Prev[i]) * (dtRatio * damp) + grav * (dt * dt);
                    Prev[i] = Pos[i];
                    Pos[i] += v;
                }
            }

            foreach (int cid in _execOrderLegacy) {
                var cs = Sim.m_staticConstraintSets[cid];
                if (cs == _lr && _lr != null) {
                    foreach (var lc in _lr.m_localConstraints) {
                        int pi = lc.m_particleIndex, ri = lc.m_referenceVertex;
                        var rP = RefP[ri]; var rN = RefN[ri];
                        var d = Pos[pi] - rP;
                        if (_lr.m_applyNormalComponent) {
                            float dn = Vector3.Dot(d, rN);
                            if (dn < lc.m_minNormalDistance) Pos[pi] += rN * (lc.m_minNormalDistance - dn);
                            else if (dn > lc.m_maxNormalDistance) Pos[pi] += rN * (lc.m_maxNormalDistance - dn);
                            d = Pos[pi] - rP;
                        }
                        float l = d.Length();
                        if (l > lc.m_maximumDistance && l > 1e-6f) Pos[pi] = rP + d * (lc.m_maximumDistance / l);
                    }
                } else if (cs == _cmp && _cmp != null) {
                    foreach (var lk in _cmp.m_links) {
                        int a = lk.m_particleA, b = lk.m_particleB;
                        var d = Pos[b] - Pos[a]; float l = d.Length(); if (l < 1e-6f) continue;
                        float tl = l > lk.m_restLength ? lk.m_restLength : (l < lk.m_compressionLength ? lk.m_compressionLength : l);
                        if (tl == l) continue;
                        var corr = d * (((l - tl) / l) * lk.m_stiffness);
                        Pos[a] += corr * Sim.m_particleDatas[a].m_invMass;
                        Pos[b] -= corr * Sim.m_particleDatas[b].m_invMass;
                    }
                } else if (cs == _bnd && _bnd != null) {
                    foreach (var lk in _bnd.m_links) {
                        int a = lk.m_particleA, b = lk.m_particleB, c = lk.m_particleC, d2 = lk.m_particleD;
                        var r = lk.m_weightA*Pos[a] + lk.m_weightB*Pos[b] + lk.m_weightC*Pos[c] + lk.m_weightD*Pos[d2];
                        float s = lk.m_bendStiffness;
                        Pos[a] += r * (s * lk.m_weightA * Sim.m_particleDatas[a].m_invMass);
                        Pos[b] += r * (s * lk.m_weightB * Sim.m_particleDatas[b].m_invMass);
                        Pos[c] += r * (s * lk.m_weightC * Sim.m_particleDatas[c].m_invMass);
                        Pos[d2] += r * (s * lk.m_weightD * Sim.m_particleDatas[d2].m_invMass);
                    }
                } else if (cs == _str && _str != null) {
                    foreach (var lk in _str.m_links) {
                        int a = lk.m_particleA, b = lk.m_particleB;
                        var d = Pos[b] - Pos[a]; float l = d.Length();
                        if (l > lk.m_restLength && l > 1e-6f) Pos[b] = Pos[a] + d * (lk.m_restLength / l);
                    }
                }
            }

            int nCol = Sim.m_perInstanceCollidables.Count;
            for (int ci = 0; ci < nCol; ci++) {
                int bi = (int)Sim.m_collidableTransformMap.m_transformIndices[ci];
                var wm = Sim.m_collidableTransformMap.m_offsets[ci] * skelW[bi];
                if (_colType[ci] == 2 || _colType[ci] == 1) {
                    _colCapA[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                    _colCapB[ci] = Vector3.Transform(_colEffLocalB[ci], wm);
                } else if (_colType[ci] == 0) {
                    _colCapA[ci] = _colCapB[ci] = Vector3.Transform(_colEffLocalA[ci], wm);
                }
            }
            bool useLandCol = Sim.m_landscapeCollisionEnabled;
            for (int it = 0; it < 5; it++) {
                for (int i = 0; i < NumP; i++) {
                    if (Sim.m_particleDatas[i].m_invMass == 0f) continue;
                    uint mask = Sim.m_staticCollisionMasks[i];
                    float pr = Sim.m_particleDatas[i].m_radius;
                    float fric = Math.Clamp(Sim.m_particleDatas[i].m_friction, 0f, 1f);
                    for (int ci = 0; ci < nCol; ci++) {
                        if ((mask & (1u << ci)) == 0) continue;
                        if (_colType[ci] == 2) {
                            float rS = _colRadA[ci] + pr, rB = _colRadB[ci] + pr;
                            var ab = _colCapB[ci] - _colCapA[ci];
                            float L = ab.Length();
                            if (L < 1e-6f) {
                                float r = MathF.Max(rS, rB);
                                var diff0 = Pos[i] - _colCapA[ci]; float d2 = diff0.LengthSquared();
                                if (d2 < r * r) {
                                    float d = MathF.Sqrt(d2); var dir = d > 1e-5f ? diff0 / d : RefN[i];
                                    Pos[i] = _colCapA[ci] + dir * r;
                                }
                                continue;
                            }
                            var axis = ab / L;
                            float sinT = Math.Clamp((rB - rS) / L, -0.999f, 0.999f);
                            float cosT = MathF.Sqrt(MathF.Max(1e-6f, 1f - sinT * sinT));
                            float tanT = sinT / cosT;
                            var v = Pos[i] - _colCapA[ci];
                            float h = Vector3.Dot(v, axis);
                            var perp = v - axis * h;
                            float rho = perp.Length();
                            float sProj = h + rho * tanT;
                            if (sProj <= 0f) {
                                float d2 = v.LengthSquared();
                                if (d2 < rS * rS) {
                                    float d = MathF.Sqrt(d2); var dir = d > 1e-5f ? v / d : RefN[i];
                                    Pos[i] = _colCapA[ci] + dir * rS;
                                    if (it == 0 && fric > 0f) {
                                        var prevC = _hasPrevCol ? _prevColA[ci] : _colCapA[ci];
                                        var vRel = (Pos[i] - Prev[i]) - (_colCapA[ci] - prevC);
                                        Prev[i] += (vRel - dir * Vector3.Dot(vRel, dir)) * fric;
                                    }
                                }
                            } else if (sProj >= L) {
                                var vb = Pos[i] - _colCapB[ci]; float d2 = vb.LengthSquared();
                                if (d2 < rB * rB) {
                                    float d = MathF.Sqrt(d2); var dir = d > 1e-5f ? vb / d : RefN[i];
                                    Pos[i] = _colCapB[ci] + dir * rB;
                                    if (it == 0 && fric > 0f) {
                                        var prevC = _hasPrevCol ? _prevColB[ci] : _colCapB[ci];
                                        var vRel = (Pos[i] - Prev[i]) - (_colCapB[ci] - prevC);
                                        Prev[i] += (vRel - dir * Vector3.Dot(vRel, dir)) * fric;
                                    }
                                }
                            } else {
                                float sd = rho * cosT - h * sinT - rS;
                                if (sd < 0f) {
                                    Vector3 uPerp;
                                    if (rho > 1e-5f) uPerp = perp / rho;
                                    else {
                                        var fn = RefN[i] - axis * Vector3.Dot(RefN[i], axis);
                                        uPerp = fn.LengthSquared() > 1e-6f ? Vector3.Normalize(fn) : Vector3.Normalize(Vector3.Cross(axis, MathF.Abs(axis.X) < 0.9f ? Vector3.UnitX : Vector3.UnitY));
                                    }
                                    var dir = Vector3.Normalize(uPerp * cosT - axis * sinT);
                                    Pos[i] -= dir * sd;
                                    if (it == 0 && fric > 0f) {
                                        float t = Math.Clamp(sProj / L, 0f, 1f);
                                        var curC = _colCapA[ci] + ab * t;
                                        var prevC = _hasPrevCol ? (_prevColA[ci] + (_prevColB[ci] - _prevColA[ci]) * t) : curC;
                                        var vRel = (Pos[i] - Prev[i]) - (curC - prevC);
                                        Prev[i] += (vRel - dir * Vector3.Dot(vRel, dir)) * fric;
                                    }
                                }
                            }
                            continue;
                        }
                        float rad = _colRadA[ci] + pr;
                        Vector3 closest, prevClosest;
                        if (_colType[ci] == 1) {
                            var ab = _colCapB[ci] - _colCapA[ci];
                            float l2 = ab.LengthSquared();
                            float t = l2 > 1e-8f ? Math.Clamp(Vector3.Dot(Pos[i] - _colCapA[ci], ab) / l2, 0f, 1f) : 0f;
                            closest = _colCapA[ci] + ab * t;
                            prevClosest = _hasPrevCol ? (_prevColA[ci] + (_prevColB[ci] - _prevColA[ci]) * t) : closest;
                        } else {
                            closest = _colCapA[ci];
                            prevClosest = _hasPrevCol ? _prevColA[ci] : closest;
                        }
                        var diff = Pos[i] - closest;
                        float dist2 = diff.LengthSquared();
                        if (dist2 < rad * rad) {
                            float d = MathF.Sqrt(dist2);
                            var dir = d > 1e-5f ? diff / d : RefN[i];
                            Pos[i] = closest + dir * rad;
                            if (it == 0 && fric > 0f) {
                                var vRel = (Pos[i] - Prev[i]) - (closest - prevClosest);
                                var vRelT = vRel - dir * Vector3.Dot(vRel, dir);
                                Prev[i] += vRelT * fric;
                            }
                        }
                    }
                    if (useLandCol && Pos[i].Y < 0.004f) Pos[i] = new Vector3(Pos[i].X, 0.004f, Pos[i].Z);
                }
            }
            for (int ci = 0; ci < nCol; ci++) {
                _prevColA[ci] = _colCapA[ci];
                _prevColB[ci] = _colCapB[ci];
            }
            _hasPrevCol = true;
            if (updateDisplay) UpdateDisplayMesh(skelW);
        }
    }

    static Vector3[] SkinFlverMesh(FLVER2 flv, int meshIdx, Matrix4x4[] flvInvBind, int[] flvNodeToHkxBone, Matrix4x4[] skelW) {
        var m = flv.Meshes[meshIdx];
        var outP = new Vector3[m.Vertices.Count];
        for (int i = 0; i < m.Vertices.Count; i++) {
            var v = m.Vertices[i];
            var acc = Vector3.Zero; float wSum = 0f;
            for (int k = 0; k < 4; k++) {
                float w = v.BoneWeights[k];
                if (w <= 1e-5f) continue;
                int ni = v.BoneIndices[k];
                int bi = (ni >= 0 && ni < flvNodeToHkxBone.Length) ? flvNodeToHkxBone[ni] : -1;
                if (bi >= 0) {
                    acc += Vector3.Transform(Vector3.Transform(v.Position, flvInvBind[ni]), skelW[bi]) * w;
                    wSum += w;
                }
            }
            outP[i] = wSum > 1e-4f ? (acc / wSum) : v.Position;
        }
        return outP;
    }

    internal static (BND4 bnd, HavokCompendium comp) LoadArchiveCached(
        string path, HavokProfile nr, HavokCompendium fallbackComp,
        Dictionary<string, (BND4 bnd, HavokCompendium comp)> cache
    ) {
        string full = Path.GetFullPath(path);
        if (cache.TryGetValue(full, out var hit)) return hit;
        var b = BND4.Read(File.ReadAllBytes(full));
        var cf = b.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
        var c = cf != null ? HavokFile.ReadCompendium(cf.Bytes.ToArray(), nr) : fallbackComp;
        var res = (b, c);
        cache[full] = res;
        return res;
    }

    internal static List<string> CandidateArchivesForClip(string animDir, string clipId) {
        var cands = new List<string>();
        void AddIfExists(string fn) {
            string p = Path.Combine(animDir, fn);
            if (File.Exists(p) && !cands.Contains(p, StringComparer.OrdinalIgnoreCase)) cands.Add(p);
        }
        if (clipId.StartsWith("a000_", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a00_hi.anibnd.dcx");
            AddIfExists("c0000_a00_lo.anibnd.dcx");
            AddIfExists("c0000_a00_md.anibnd.dcx");
        } else if (clipId.StartsWith("a9", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a9x.anibnd.dcx");
        } else if (clipId.StartsWith("a4", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a4x.anibnd.dcx");
        } else if (clipId.StartsWith("a0", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a0x.anibnd.dcx");
        } else if (clipId.StartsWith("a1", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a1x.anibnd.dcx");
        } else if (clipId.StartsWith("a2", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a2x.anibnd.dcx");
        } else if (clipId.StartsWith("a3", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a3x.anibnd.dcx");
        } else if (clipId.StartsWith("a5", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a5x.anibnd.dcx");
        } else if (clipId.StartsWith("a6", StringComparison.OrdinalIgnoreCase)) {
            AddIfExists("c0000_a6x.anibnd.dcx");
        }
        // Fallback: all other *.anibnd.dcx in animDir (skip base c0000.anibnd.dcx last)
        if (Directory.Exists(animDir)) {
            foreach (var p in Directory.GetFiles(animDir, "*.anibnd.dcx").OrderBy(x => x)) {
                string fn = Path.GetFileName(p);
                if (fn.Equals("c0000.anibnd.dcx", StringComparison.OrdinalIgnoreCase)) continue;
                if (!cands.Contains(p, StringComparer.OrdinalIgnoreCase)) cands.Add(p);
            }
        }
        return cands;
    }

    internal static (string clipId, byte[] hkxBytes, HavokCompendium comp, int loops, int maxFrames) ResolveClipToken(
        string rawTok, string animDir, HavokProfile nr, HavokCompendium comp0,
        Dictionary<string, (BND4 bnd, HavokCompendium comp)> arcCache
    ) {
        string tok = rawTok.Trim();
        int maxFrames = 0;
        // Parse optional trailing @maxFrames (e.g. a000_000000:1@60 or a000_000000@60)
        int atIdx = tok.LastIndexOf('@');
        if (atIdx > 0) {
            string atTail = tok.Substring(atIdx + 1).Trim();
            if (int.TryParse(atTail, out int parsedMax) && parsedMax >= 2 && parsedMax <= 10000) {
                maxFrames = parsedMax;
                tok = tok.Substring(0, atIdx).Trim();
            }
        }
        int loops = 1;
        // Parse trailing :loops (careful with Windows drive colon like C:\...)
        int lastColon = tok.LastIndexOf(':');
        if (lastColon > 1) {
            string tail = tok.Substring(lastColon + 1).Trim();
            if (int.TryParse(tail, out int parsedLoops) && parsedLoops >= 1 && parsedLoops <= 20) {
                loops = parsedLoops;
                tok = tok.Substring(0, lastColon).Trim();
            }
        }

        string explicitArc = null;
        string clipId = tok;
        int bar = tok.LastIndexOf('|');
        if (bar >= 0) {
            explicitArc = tok.Substring(0, bar).Trim();
            clipId = tok.Substring(bar + 1).Trim();
        } else if (tok.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase)) {
            explicitArc = tok;
            clipId = Path.GetFileNameWithoutExtension(tok);
        }

        if (!string.IsNullOrEmpty(explicitArc)) {
            string resolvedArc = Path.IsPathRooted(explicitArc) ? explicitArc : Path.Combine(animDir, explicitArc);
            if (!File.Exists(resolvedArc))
                throw new FileNotFoundException($"Animation archive/hkx not found: {resolvedArc}");
            if (resolvedArc.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase)) {
                return (clipId, File.ReadAllBytes(resolvedArc), comp0, loops, maxFrames);
            }
            var (bnd, comp) = LoadArchiveCached(resolvedArc, nr, comp0, arcCache);
            var af = bnd.Files.FirstOrDefault(f => Path.GetFileNameWithoutExtension(f.Name).Equals(clipId, StringComparison.OrdinalIgnoreCase));
            if (af == null)
                throw new KeyNotFoundException($"Clip '{clipId}' not found inside archive '{resolvedArc}'");
            return (clipId, af.Bytes.ToArray(), comp, loops, maxFrames);
        }

        foreach (var cand in CandidateArchivesForClip(animDir, clipId)) {
            var (bnd, comp) = LoadArchiveCached(cand, nr, comp0, arcCache);
            var af = bnd.Files.FirstOrDefault(f => Path.GetFileNameWithoutExtension(f.Name).Equals(clipId, StringComparison.OrdinalIgnoreCase));
            if (af != null)
                return (clipId, af.Bytes.ToArray(), comp, loops, maxFrames);
        }
        throw new KeyNotFoundException($"Clip '{clipId}' not found in any archive under '{animDir}'");
    }

    public static void Run(
        string partsbndPath, string animDir, string outDir,
        string resFolder, string oodlePath, string clipsSpec,
        bool exportTelemetry = true
    ) {
        RunWithOptions(new RunOptions {
            PartsBndPath = partsbndPath,
            AnimDir = animDir,
            OutDir = outDir,
            ResFolder = resFolder,
            OodlePath = oodlePath,
            ClipsSpec = clipsSpec,
            ExportTelemetry = exportTelemetry,
        });
    }

    static void WriteFloatArray(string path, float[] data) {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    static void WriteIntArray(string path, int[] data) {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    static void WriteByteArray(string path, byte[] data) {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16);
        fs.Write(data, 0, data.Length);
    }

    /// <summary>
    /// Single-source-of-truth matcher for all FLVER meshes bound to a ClothData's user display buffers (m_type == 4).
    /// Primary mesh prioritizes buffer[2] (legacy single-display contract), falling back to the first matched type-4 buffer.
    /// All matched display meshes (primary + secondary fur/chainmail/etc.) are returned so secondary display meshes
    /// sharing the same SimCloth are NEVER misclassified into static body skinMeshes. [Gemini-Web]
    /// </summary>
    public static (int primaryMeshIdx, List<int> allDisplayMeshIndices) MatchClothDisplayMeshes(hclClothData cd, FLVER2 flv) {
        var all = new List<int>();
        var seen = new HashSet<int>();
        int primary = -1;
        if (cd == null || flv == null || cd.m_bufferDefinitions == null || cd.m_bufferDefinitions.Count < 3)
            return (-1, all);

        int FindMeshForBuffer(hclBufferDefinition bd) {
            if (bd == null || string.IsNullOrEmpty(bd.m_name)) return -1;
            int fallback = -1;
            for (int m = 0; m < flv.Meshes.Count; m++) {
                var fm = flv.Meshes[m];
                if (fm.Vertices.Count == bd.m_numVertices &&
                    fm.NodeIndex >= 0 && fm.NodeIndex < flv.Nodes.Count &&
                    flv.Nodes[fm.NodeIndex].Name.Equals(bd.m_name, StringComparison.OrdinalIgnoreCase)) {
                    if (fm.FaceSets != null && fm.FaceSets.Count > 0 && fm.FaceSets[0].Indices != null && fm.FaceSets[0].Indices.Count > 0)
                        return m;
                    if (fallback < 0) fallback = m;
                }
            }
            return fallback;
        }

        // 1. Legacy primary contract: buffer[2]
        int mi2 = FindMeshForBuffer(cd.m_bufferDefinitions[2]);
        if (mi2 >= 0) {
            primary = mi2;
            if (seen.Add(mi2)) all.Add(mi2);
        }

        // 2. Collect ALL m_type == 4 user display buffers in this ClothData
        for (int bi = 0; bi < cd.m_bufferDefinitions.Count; bi++) {
            var bd = cd.m_bufferDefinitions[bi];
            if (bd == null || bd.m_type != 4) continue;
            int mi = FindMeshForBuffer(bd);
            if (mi >= 0) {
                if (primary < 0) primary = mi;
                if (seen.Add(mi)) all.Add(mi);
            }
        }
        return (primary, all);
    }

    struct SkinVertCompact {
        public Vector3 Pos;
        public int N0, N1, N2, N3;
        public float W0, W1, W2, W3;
    }

    public static void RunWithOptions(RunOptions opt) {
        var swTotal = System.Diagnostics.Stopwatch.StartNew();
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = maxThreads };

        InitOodle(opt.OodlePath);
        HavokProfile.ResourceFolder = opt.ResFolder;
        var nr = HavokProfile.FromGame("NR");
        Directory.CreateDirectory(opt.OutDir);

        // 1. Read target partsbnd.dcx (FLVER + ANIBND skeleton + HKX cloth)
        var bnd = BND4.Read(File.ReadAllBytes(opt.PartsBndPath));
        var flv = FLVER2.Read(bnd.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
        var clothDoc = HavokFile.Read(bnd.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
        var clothRoot = (hkRootLevelContainer)clothDoc.Root;
        var dstSkel = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
        var cc = clothRoot.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
        var dstSkelMap = Enumerable.Range(0, dstSkel.m_bones.Count).ToDictionary(i => dstSkel.m_bones[i].m_name, i => i, StringComparer.OrdinalIgnoreCase);
        int pelvisIdx = dstSkelMap.TryGetValue("Pelvis", out int piVal) ? piVal : -1;

        // FLVER node bind-pose inverse matrices for rigid/skinned meshes
        int nNodes = flv.Nodes.Count;
        var flvBindW = new Matrix4x4[nNodes];
        var flvInvBind = new Matrix4x4[nNodes];
        var flvNodeToHkx = new int[nNodes];
        var dstRefW = ComputeRefWorldPoses(dstSkel);
        for (int i = 0; i < nNodes; i++) {
            flvNodeToHkx[i] = dstSkelMap.TryGetValue(flv.Nodes[i].Name, out int bi) ? bi : -1;
            if (flvNodeToHkx[i] >= 0) {
                flvBindW[i] = dstRefW[flvNodeToHkx[i]];
                Matrix4x4.Invert(flvBindW[i], out flvInvBind[i]);
            } else {
                flvBindW[i] = Matrix4x4.Identity;
                flvInvBind[i] = Matrix4x4.Identity;
            }
        }

        // 2. Match MeshSim ClothDatas (CD[1..]) to FLVER meshes (primary + all m_type == 4 secondary display buffers)
        var cloths = new List<ClothSimRuntime>();
        var clothMeshSet = new HashSet<int>();
        var secondaryClothMeshes = new List<int>();
        var allClothNames = new List<string>();
        bool hasFilter = opt.ClothFilter != null && opt.ClothFilter.Count > 0;
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            var (mi, allDisps) = MatchClothDisplayMeshes(cd, flv);
            if (mi < 0) continue;
            allClothNames.Add(cd.m_name);
            foreach (int dmi in allDisps) {
                clothMeshSet.Add(dmi);
                if (dmi != mi) secondaryClothMeshes.Add(dmi);
            }
            if (hasFilter && !opt.ClothFilter.Contains(cd.m_name)) continue;
            var rt = new ClothSimRuntime(cd, mi, flv.Meshes[mi]);
            rt.SetRefSkeleton(dstRefW);
            rt.ApplyOverrides(opt.Overrides, pelvisIdx);
            cloths.Add(rt);
        }
        if (hasFilter && cloths.Count == 0)
            throw new Exception($"No matching cloth domains found for filter [{string.Join(",", opt.ClothFilter)}]. Available: [{string.Join(",", allClothNames)}]");
        string secNote = secondaryClothMeshes.Count > 0
            ? $", excluded {secondaryClothMeshes.Count} secondary display mesh(es) [{string.Join(",", secondaryClothMeshes)}] from static body"
            : "";
        Console.WriteLine($"Loaded {cloths.Count}/{allClothNames.Count} MeshSim cloth domains from {Path.GetFileName(opt.PartsBndPath)} (skipStatic={opt.SkipStatic}, threads={maxThreads}{secNote})");

        // 3. Collect static/skinned FLVER meshes unless SkipStatic is enabled
        var skinMeshes = new List<int>();
        if (!opt.SkipStatic) {
            for (int m = 0; m < flv.Meshes.Count; m++) {
                if (flv.Meshes[m].Vertices.Count > 0 && flv.Meshes[m].FaceSets[0].Indices.Count > 0 && !clothMeshSet.Contains(m))
                    skinMeshes.Add(m);
            }
        }

        // 4. Load source skeleton (default c0000.anibnd.dcx or custom --skel) and decode requested clips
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
        var rawAnimContainers = new List<(string cid, hkaAnimationContainer ac, int loops, int maxFrames)>(rawTokens.Length);
        foreach (var rawTok in rawTokens) {
            var (cid, hkxBytes, comp, loops, maxFrames) = ResolveClipToken(rawTok, opt.AnimDir, nr, comp0, arcCache);
            var hdoc = HavokFile.Read(hkxBytes, nr, comp);
            var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First();
            rawAnimContainers.Add((cid, ac, loops, maxFrames));
        }

        // Parallel pure-CPU spline decompression + 60Hz FK resampling
        var decodedArr = new DecodedClip[rawAnimContainers.Count];
        if (rawAnimContainers.Count > 1 && maxThreads > 1) {
            Parallel.For(0, rawAnimContainers.Count, pOpts, idx => {
                var item = rawAnimContainers[idx];
                decodedArr[idx] = DecodeAnimContainerToTargetSkeleton(item.cid, item.ac, srcSkel, dstSkel, item.loops, innerParallelThreads: 1, maxFrames: item.maxFrames);
            });
        } else if (rawAnimContainers.Count == 1) {
            var item = rawAnimContainers[0];
            decodedArr[0] = DecodeAnimContainerToTargetSkeleton(item.cid, item.ac, srcSkel, dstSkel, item.loops, innerParallelThreads: maxThreads, maxFrames: item.maxFrames);
        }
        var decodedClips = decodedArr.ToList();
        AttachWarmupBlendPoses(decodedClips, dstSkel, dstRefW); // [Antigravity]
        long loadDecodeMs = swTotal.ElapsedMilliseconds;

        // 5. Precompute flattened timeline & per-frame transforms for lock-free multi-core simulation + skinning
        int totalFrames = 0;
        var clipRanges = new List<object>(decodedClips.Count);
        foreach (var clip in decodedClips) {
            int startOut = totalFrames;
            totalFrames += clip.NumFrames;
            clipRanges.Add(new { name = clip.Name, startFrame = startOut, endFrame = totalFrames - 1, frames = clip.NumFrames });
        }

        var flatSkelW = new Matrix4x4[totalFrames][];
        var flatInvRoot = new Matrix4x4[totalFrames];
        var pelvisPosBuf = new float[totalFrames * 3];
        {
            int curF = 0;
            foreach (var clip in decodedClips) {
                for (int f = 0; f < clip.NumFrames; f++) {
                    flatSkelW[curF] = clip.WorldPoses[f];
                    flatInvRoot[curF] = Matrix4x4.CreateTranslation(-clip.RootOffsets[f]) * Matrix4x4.CreateRotationY(-clip.RootYaws[f]);
                    Vector3 pp = (pelvisIdx >= 0 && pelvisIdx < flatSkelW[curF].Length)
                        ? Vector3.Transform(flatSkelW[curF][pelvisIdx].Translation, flatInvRoot[curF])
                        : new Vector3(0f, 0.90f, 0f);
                    pelvisPosBuf[curF * 3 + 0] = pp.X;
                    pelvisPosBuf[curF * 3 + 1] = pp.Y;
                    pelvisPosBuf[curF * 3 + 2] = pp.Z;
                    curF++;
                }
            }
        }
        string pelvisFile = "pelvis_pos.f32";
        WriteFloatArray(Path.Combine(opt.OutDir, pelvisFile), pelvisPosBuf);

        var postSimClipRanges = new List<PostSimClipRange>(decodedClips.Count);
        {
            int curStart = 0;
            foreach (var clip in decodedClips) {
                postSimClipRanges.Add(new PostSimClipRange {
                    Name = clip.Name,
                    StartFrame = curStart,
                    EndFrame = curStart + clip.NumFrames - 1,
                    Frames = clip.NumFrames,
                });
                curStart += clip.NumFrames;
            }
        }
        bool capturePostSim = opt.PostSimHook != null;
        var postSimMeshesById = capturePostSim ? new PostSimMeshData[flv.Meshes.Count] : null;

        // Precompute fused bone skinning matrices (invBind * skelW * invRoot) once per frame across all static meshes
        Matrix4x4[][] flatSkinMats = null;
        if (skinMeshes.Count > 0 && totalFrames > 0) {
            flatSkinMats = new Matrix4x4[totalFrames][];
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
        }

        // 6. Parallel cloth simulation + static mesh skinning + zero-copy contiguous binary I/O
        var exportMeshIds = skinMeshes.Concat(cloths.Select(c => c.FlverMeshIdx)).OrderBy(x => x).ToList();
        var meshMetaById = new object[flv.Meshes.Count];
        var clothMetaSlots = new object[cloths.Count];
        var workItems = new List<(long weight, Action work)>(cloths.Count + skinMeshes.Count);

        for (int ciIdx = 0; ciIdx < cloths.Count; ciIdx++) {
            int clothSlot = ciIdx;
            var cl = cloths[clothSlot];
            int nCol = cl.Sim.m_perInstanceCollidables.Count;
            long weight = 1_000_000L + (long)cl.NumP * Math.Max(1, cl.SubSteps) * Math.Max(1, cl.NumSolveIterations) * Math.Max(1, nCol);

            workItems.Add((weight, () => {
                int numDispV = cl.NumDispV;
                int numP = cl.NumP;
                var dispVerts = new float[totalFrames * numDispV * 3];
                var simVerts = new float[totalFrames * numP * 3];
                var colData = new float[totalFrames * nCol * 8];
                float[] strainData = opt.ExportTelemetry ? new float[totalFrames * numP * 2] : null;
                float[] depthData = opt.ExportTelemetry ? new float[totalFrames * numP * 2] : null;
                float[] refData = opt.ExportTelemetry ? new float[totalFrames * numP * 6] : null;
                byte[] flagData = opt.ExportTelemetry ? new byte[totalFrames * numP] : null;
                byte[] colHitData = opt.ExportTelemetry ? new byte[totalFrames * nCol] : null;

                int outF = 0;
                foreach (var clip in decodedClips) {
                    RunClipWarmup(cl, clip); // [Antigravity]
                    for (int f = 0; f < clip.NumFrames; f++) {
                        var skelW = clip.WorldPoses[f];
                        cl.Step(skelW, 1f / 60f);
                        var invRoot = flatInvRoot[outF];

                        int dOff = outF * numDispV * 3;
                        for (int i = 0; i < numDispV; i++) {
                            var q = Vector3.Transform(cl.DispOut[i], invRoot);
                            dispVerts[dOff + i * 3] = q.X;
                            dispVerts[dOff + i * 3 + 1] = q.Y;
                            dispVerts[dOff + i * 3 + 2] = q.Z;
                        }

                        int sOff = outF * numP * 3;
                        for (int i = 0; i < numP; i++) {
                            var q = Vector3.Transform(cl.Pos[i], invRoot);
                            simVerts[sOff + i * 3] = q.X;
                            simVerts[sOff + i * 3 + 1] = q.Y;
                            simVerts[sOff + i * 3 + 2] = q.Z;
                        }

                        int cOff = outF * nCol * 8;
                        for (int ci = 0; ci < nCol; ci++) {
                            int bi = (int)cl.Sim.m_collidableTransformMap.m_transformIndices[ci];
                            var wm = cl.Sim.m_collidableTransformMap.m_offsets[ci] * skelW[bi] * invRoot;
                            var shp = cl.Sim.m_perInstanceCollidables[ci].m_shape;
                            int idx8 = cOff + ci * 8;
                            int ct = cl.ColTypes[ci];
                            if (ct == 2) {
                                var a = Vector3.Transform(cl.ColEffLocalA[ci], wm);
                                var b = Vector3.Transform(cl.ColEffLocalB[ci], wm);
                                colData[idx8 + 0] = 2f + cl.ColRadA[ci];
                                colData[idx8 + 1] = a.X; colData[idx8 + 2] = a.Y; colData[idx8 + 3] = a.Z;
                                colData[idx8 + 4] = b.X; colData[idx8 + 5] = b.Y; colData[idx8 + 6] = b.Z;
                                colData[idx8 + 7] = cl.ColRadB[ci];
                            } else if (ct == 1) {
                                var a = Vector3.Transform(cl.ColEffLocalA[ci], wm);
                                var b = Vector3.Transform(cl.ColEffLocalB[ci], wm);
                                colData[idx8 + 0] = 1f;
                                colData[idx8 + 1] = a.X; colData[idx8 + 2] = a.Y; colData[idx8 + 3] = a.Z;
                                colData[idx8 + 4] = b.X; colData[idx8 + 5] = b.Y; colData[idx8 + 6] = b.Z;
                                colData[idx8 + 7] = cl.ColRadA[ci];
                            } else if (ct == 0) {
                                var a = Vector3.Transform(cl.ColEffLocalA[ci], wm);
                                colData[idx8 + 0] = 0f;
                                colData[idx8 + 1] = a.X; colData[idx8 + 2] = a.Y; colData[idx8 + 3] = a.Z;
                                colData[idx8 + 4] = a.X; colData[idx8 + 5] = a.Y; colData[idx8 + 6] = a.Z;
                                colData[idx8 + 7] = cl.ColRadA[ci];
                            }
                        }

                        if (opt.ExportTelemetry) {
                            int stOff = outF * numP * 2;
                            int rfOff = outF * numP * 6;
                            int flOff = outF * numP;
                            for (int i = 0; i < numP; i++) {
                                strainData[stOff + i * 2] = cl.LastStretchRatio[i];
                                strainData[stOff + i * 2 + 1] = cl.LastCompRatio[i];
                                depthData[stOff + i * 2] = cl.LastLrClampM[i];
                                depthData[stOff + i * 2 + 1] = cl.LastColPenM[i];
                                flagData[flOff + i] = cl.LastFlags[i];
                                var rp = Vector3.Transform(cl.RefP[i], invRoot);
                                var rn = Vector3.TransformNormal(cl.RefN[i], invRoot);
                                if (rn.LengthSquared() > 1e-8f) rn = Vector3.Normalize(rn);
                                int r6 = rfOff + i * 6;
                                refData[r6 + 0] = rp.X; refData[r6 + 1] = rp.Y; refData[r6 + 2] = rp.Z;
                                refData[r6 + 3] = rn.X; refData[r6 + 4] = rn.Y; refData[r6 + 5] = rn.Z;
                            }
                            int chOff = outF * nCol;
                            for (int ci = 0; ci < nCol; ci++) colHitData[chOff + ci] = (byte)Math.Min(255, cl.LastColHits[ci]);
                        }
                        outF++;
                    }
                }

                // Write cloth display mesh & sim/telemetry binary caches directly from this worker
                int mi = cl.FlverMeshIdx;
                var m = flv.Meshes[mi];
                var tris = m.FaceSets[0].Triangulate(false, false);
                var trisArr = new int[tris.Count];
                for (int i = 0; i < tris.Count; i++) trisArr[i] = tris[i];
                string binVerts = $"mesh_{mi}_verts.f32";
                string binTris = $"mesh_{mi}_tris.i32";
                WriteFloatArray(Path.Combine(opt.OutDir, binVerts), dispVerts);
                WriteIntArray(Path.Combine(opt.OutDir, binTris), trisArr);

                meshMetaById[mi] = new {
                    meshIndex = mi,
                    material = flv.Materials[m.MaterialIndex].Name,
                    node = flv.Nodes[m.NodeIndex].Name,
                    isCloth = true,
                    clothName = cl.Name,
                    numVerts = m.Vertices.Count,
                    numTris = tris.Count / 3,
                    vertsFile = binVerts,
                    trisFile = binTris
                };
                if (capturePostSim) {
                    postSimMeshesById[mi] = new PostSimMeshData {
                        MeshIndex = mi,
                        Material = flv.Materials[m.MaterialIndex].Name,
                        Node = flv.Nodes[m.NodeIndex].Name,
                        IsCloth = true,
                        ClothName = cl.Name,
                        NumVerts = m.Vertices.Count,
                        NumTris = tris.Count / 3,
                        VertsFlat = dispVerts,
                        Tris = trisArr,
                        RootExemptTris = cl.ComputeRootExemptTris(trisArr),
                    };
                }

                string simFile = $"sim_{cl.Name}_verts.f32";
                string simTriFile = $"sim_{cl.Name}_tris.i32";
                string colFile = $"col_{cl.Name}.f32";
                WriteFloatArray(Path.Combine(opt.OutDir, simFile), simVerts);
                var simTrisArr = new int[cl.Sim.m_triangleIndices.Count];
                for (int i = 0; i < simTrisArr.Length; i++) simTrisArr[i] = cl.Sim.m_triangleIndices[i];
                WriteIntArray(Path.Combine(opt.OutDir, simTriFile), simTrisArr);
                WriteFloatArray(Path.Combine(opt.OutDir, colFile), colData);

                string strainFile = "", flagsFile = "", depthFile = "", refFile = "", colHitFile = "", dispMapFile = "", lrLimitsFile = "";
                if (opt.ExportTelemetry) {
                    strainFile = $"sim_{cl.Name}_strain.f32";
                    flagsFile = $"sim_{cl.Name}_flags.u8";
                    depthFile = $"sim_{cl.Name}_depth.f32";
                    refFile = $"sim_{cl.Name}_ref.f32";
                    colHitFile = $"colhit_{cl.Name}.u8";
                    dispMapFile = $"dispmap_{cl.Name}.bin";
                    lrLimitsFile = $"lrlimits_{cl.Name}.f32";
                    WriteFloatArray(Path.Combine(opt.OutDir, strainFile), strainData);
                    WriteByteArray(Path.Combine(opt.OutDir, flagsFile), flagData);
                    WriteFloatArray(Path.Combine(opt.OutDir, depthFile), depthData);
                    WriteFloatArray(Path.Combine(opt.OutDir, refFile), refData);
                    WriteByteArray(Path.Combine(opt.OutDir, colHitFile), colHitData);
                    WriteFloatArray(Path.Combine(opt.OutDir, lrLimitsFile), cl.StaticLrLimits);
                    cl.WriteDispMap(Path.Combine(opt.OutDir, dispMapFile));
                }

                var structAudit = ClothQaStructureAudit.AuditDomain(cl, flv.Meshes[cl.FlverMeshIdx], dstRefW, dstSkel, pelvisIdx, decodedClips);
                clothMetaSlots[clothSlot] = new {
                    name = cl.Name,
                    flverMeshIndex = cl.FlverMeshIdx,
                    numParticles = cl.NumP,
                    numSimTris = cl.Sim.m_triangleIndices.Count / 3,
                    numColliders = nCol,
                    clothHeightSpanMm = structAudit.ClothHeightSpanMm,
                    structureAudit = structAudit,
                    authoredTmEnabled = cl.Sim.m_transferMotionEnabled,
                    authoredTmTransEnabled = cl.Sim.m_transferMotionData.m_transferTranslationMotion,
                    authoredTmMinSpeed = cl.Sim.m_transferMotionData.m_minTranslationSpeed,
                    authoredTmMaxSpeed = cl.Sim.m_transferMotionData.m_maxTranslationSpeed,
                    authoredTmBlend = cl.Sim.m_transferMotionData.m_maxTranslationBlend,
                    authoredTmMinBlend = cl.Sim.m_transferMotionData.m_minTranslationBlend,
                    authoredTmRotEnabled = cl.Sim.m_transferMotionData.m_transferRotationMotion,
                    authoredTmRotMinSpeed = cl.Sim.m_transferMotionData.m_minRotationSpeed,
                    authoredTmRotMaxSpeed = cl.Sim.m_transferMotionData.m_maxRotationSpeed,
                    authoredTmRotMinBlend = cl.Sim.m_transferMotionData.m_minRotationBlend,
                    authoredTmRotMaxBlend = cl.Sim.m_transferMotionData.m_maxRotationBlend,
                    authoredDamping = cl.Sim.m_simulationInfo.m_globalDampingPerSecond,
                    authoredGravityY = cl.Sim.m_simulationInfo.m_gravity.Y,
                    authoredSubSteps = cl.AuthoredSubSteps,
                    authoredSolveIterations = cl.NumSolveIterations,
                    authoredLinkStiffMean = Math.Round(cl.AuthoredLinkStiffMean, 4),
                    authoredBendStiffMean = Math.Round(cl.AuthoredBendStiffMean, 4),
                    authoredStretchStiffMean = Math.Round(cl.AuthoredStretchStiffMean, 4),
                    authoredLrStiff = Math.Round(cl.AuthoredLrStiff, 4),
                    authoredFrictionMean = Math.Round(cl.AuthoredFrictionMean, 4),
                    colliderNames = cl.Sim.m_perInstanceCollidables.Select(c => c.m_name).ToList(),
                    colliderEnabled = cl.CollidableEnabled.ToList(),
                    fixedParticles = cl.FixedParticles.ToList(),
                    particleRadii = cl.Sim.m_particleDatas.Select(p => p.m_radius).ToList(),
                    simVertsFile = simFile,
                    simTrisFile = simTriFile,
                    collidersFile = colFile,
                    strainFile,
                    flagsFile,
                    depthFile,
                    refFile,
                    colHitFile,
                    dispMapFile,
                    lrLimitsFile,
                };
            }));
        }

        foreach (int miVal in skinMeshes) {
            int mi = miVal;
            var m = flv.Meshes[mi];
            long weight = m.Vertices.Count;
            workItems.Add((weight, () => {
                int nv = m.Vertices.Count;
                var compact = new SkinVertCompact[nv];
                for (int i = 0; i < nv; i++) {
                    var v = m.Vertices[i];
                    int n0 = v.BoneIndices[0], n1 = v.BoneIndices[1], n2 = v.BoneIndices[2], n3 = v.BoneIndices[3];
                    float w0 = (n0 >= 0 && n0 < nNodes && flvNodeToHkx[n0] >= 0 && v.BoneWeights[0] > 1e-5f) ? v.BoneWeights[0] : 0f;
                    float w1 = (n1 >= 0 && n1 < nNodes && flvNodeToHkx[n1] >= 0 && v.BoneWeights[1] > 1e-5f) ? v.BoneWeights[1] : 0f;
                    float w2 = (n2 >= 0 && n2 < nNodes && flvNodeToHkx[n2] >= 0 && v.BoneWeights[2] > 1e-5f) ? v.BoneWeights[2] : 0f;
                    float w3 = (n3 >= 0 && n3 < nNodes && flvNodeToHkx[n3] >= 0 && v.BoneWeights[3] > 1e-5f) ? v.BoneWeights[3] : 0f;
                    float wSum = w0 + w1 + w2 + w3;
                    if (wSum > 1e-4f) {
                        float invW = 1f / wSum;
                        w0 *= invW; w1 *= invW; w2 *= invW; w3 *= invW;
                    } else {
                        w0 = w1 = w2 = w3 = 0f;
                    }
                    compact[i] = new SkinVertCompact {
                        Pos = v.Position,
                        N0 = w0 > 0f ? n0 : -1, N1 = w1 > 0f ? n1 : -1,
                        N2 = w2 > 0f ? n2 : -1, N3 = w3 > 0f ? n3 : -1,
                        W0 = w0, W1 = w1, W2 = w2, W3 = w3,
                    };
                }

                var vertsBuf = new float[totalFrames * nv * 3];
                for (int fr = 0; fr < totalFrames; fr++) {
                    var sm = flatSkinMats[fr];
                    var invR = flatInvRoot[fr];
                    int fOff = fr * nv * 3;
                    for (int i = 0; i < nv; i++) {
                        ref readonly var cv = ref compact[i];
                        Vector3 q;
                        if (cv.N0 >= 0 || cv.N1 >= 0 || cv.N2 >= 0 || cv.N3 >= 0) {
                            q = Vector3.Zero;
                            if (cv.N0 >= 0) q += Vector3.Transform(cv.Pos, sm[cv.N0]) * cv.W0;
                            if (cv.N1 >= 0) q += Vector3.Transform(cv.Pos, sm[cv.N1]) * cv.W1;
                            if (cv.N2 >= 0) q += Vector3.Transform(cv.Pos, sm[cv.N2]) * cv.W2;
                            if (cv.N3 >= 0) q += Vector3.Transform(cv.Pos, sm[cv.N3]) * cv.W3;
                        } else {
                            q = Vector3.Transform(cv.Pos, invR);
                        }
                        vertsBuf[fOff + i * 3] = q.X;
                        vertsBuf[fOff + i * 3 + 1] = q.Y;
                        vertsBuf[fOff + i * 3 + 2] = q.Z;
                    }
                }

                var tris = m.FaceSets[0].Triangulate(false, false);
                var trisArr = new int[tris.Count];
                for (int i = 0; i < tris.Count; i++) trisArr[i] = tris[i];
                string binVerts = $"mesh_{mi}_verts.f32";
                string binTris = $"mesh_{mi}_tris.i32";
                WriteFloatArray(Path.Combine(opt.OutDir, binVerts), vertsBuf);
                WriteIntArray(Path.Combine(opt.OutDir, binTris), trisArr);

                meshMetaById[mi] = new {
                    meshIndex = mi,
                    material = flv.Materials[m.MaterialIndex].Name,
                    node = flv.Nodes[m.NodeIndex].Name,
                    isCloth = false,
                    clothName = "",
                    numVerts = nv,
                    numTris = tris.Count / 3,
                    vertsFile = binVerts,
                    trisFile = binTris
                };
                if (capturePostSim) {
                    postSimMeshesById[mi] = new PostSimMeshData {
                        MeshIndex = mi,
                        Material = flv.Materials[m.MaterialIndex].Name,
                        Node = flv.Nodes[m.NodeIndex].Name,
                        IsCloth = false,
                        ClothName = "",
                        NumVerts = nv,
                        NumTris = tris.Count / 3,
                        VertsFlat = vertsBuf,
                        Tris = trisArr,
                        RootExemptTris = null,
                    };
                }
            }));
        }

        // Launch heaviest cloth domains first to minimize parallel tail latency
        workItems.Sort((a, b) => b.weight.CompareTo(a.weight));
        if (workItems.Count > 1 && maxThreads > 1) {
            Parallel.ForEach(workItems, pOpts, item => item.work());
        } else {
            foreach (var item in workItems) item.work();
        }

        var meshesMeta = exportMeshIds.Select(mi => meshMetaById[mi]).ToList();
        var clothsMeta = clothMetaSlots.ToList();

        var meta = new {
            solverVersion = "havok2018_exact_v2",
            telemetryVersion = opt.ExportTelemetry ? 1 : 0,
            sourceParts = opt.PartsBndPath,
            animDir = opt.AnimDir,
            clipsSpec = opt.ClipsSpec,
            skeletonArchive = skelPath,
            partialClothOnly = opt.SkipStatic || hasFilter,
            overrides = (opt.Overrides != null && opt.Overrides.HasAny()) ? opt.Overrides : null,
            fps = 60,
            totalFrames = totalFrames,
            pelvisFile = pelvisFile,
            clips = clipRanges,
            meshes = meshesMeta,
            cloths = clothsMeta
        };
        string metaName = (opt.SkipStatic && File.Exists(Path.Combine(opt.OutDir, "qa_meta.json"))) ? "qa_partial.json" : "qa_meta.json";
        File.WriteAllText(Path.Combine(opt.OutDir, metaName), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
        swTotal.Stop();
        long simIoMs = swTotal.ElapsedMilliseconds - loadDecodeMs;
        Console.WriteLine($"CLOTH_QA_SIM_DONE: solver=havok2018_exact_v2 telemetry={(opt.ExportTelemetry ? 1 : 0)} totalFrames={totalFrames} clips={decodedClips.Count} meshes={exportMeshIds.Count} cloths={cloths.Count} threads={maxThreads} loadMs={loadDecodeMs} simIoMs={simIoMs} elapsedMs={swTotal.ElapsedMilliseconds} -> {opt.OutDir} ({metaName})");

        if (opt.PostSimHook != null) {
            var postCtx = new PostSimContext {
                OutDir = opt.OutDir,
                TotalFrames = totalFrames,
                MaxThreads = maxThreads,
                SkipStatic = opt.SkipStatic,
                Clips = postSimClipRanges,
                Meshes = exportMeshIds.Select(mi => postSimMeshesById[mi]).Where(x => x != null).ToList(),
            };
            opt.PostSimHook(postCtx);
        }
    }

    public static void ScanAnibndToJson(
        string targetPath, string outJsonPath, string resFolder, string oodlePath,
        string aliasesJsonPath = "", string skelPath = "", string categoryName = "", bool probeHeaders = true
    ) {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        InitOodle(oodlePath);
        HavokProfile.ResourceFolder = resFolder;
        var nr = HavokProfile.FromGame("NR");

        // Optional English alias map from Smithbox NR Animations.json
        var aliasMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrEmpty(aliasesJsonPath) && File.Exists(aliasesJsonPath)) {
            try {
                using var doc = JsonDocument.Parse(File.ReadAllText(aliasesJsonPath));
                foreach (var el in doc.RootElement.EnumerateArray()) {
                    if (!el.TryGetProperty("ID", out var idP) || !el.TryGetProperty("Name", out var nmP)) continue;
                    string id = idP.GetString() ?? "";
                    string nm = nmP.GetString() ?? "";
                    if (id.StartsWith("c0000_", StringComparison.OrdinalIgnoreCase))
                        aliasMap[id.Substring(6)] = nm;
                    else if (!string.IsNullOrEmpty(id))
                        aliasMap[id] = nm;
                }
            } catch { }
        }

        string fullTarget = Path.GetFullPath(targetPath);
        string outDir = Path.GetDirectoryName(Path.GetFullPath(outJsonPath)) ?? ".";
        Directory.CreateDirectory(outDir);
        string relArchive = Path.GetRelativePath(outDir, fullTarget);
        if (relArchive.StartsWith("..\\..\\..")) relArchive = fullTarget;

        string baseName = Path.GetFileNameWithoutExtension(fullTarget);
        if (baseName.EndsWith(".anibnd", StringComparison.OrdinalIgnoreCase))
            baseName = Path.GetFileNameWithoutExtension(baseName);
        string catId = "ext_" + new string(baseName.Where(c => char.IsLetterOrDigit(c) || c == '_').ToArray()).ToLowerInvariant();
        if (string.IsNullOrWhiteSpace(categoryName)) categoryName = $"[外部] {baseName}";

        var clipsOut = new List<object>();
        int okCount = 0, skipError = 0, skipAdditive = 0, skipStatic = 0;

        void InspectOne(string cid, byte[] bytes, HavokCompendium comp) {
            float dur = 0f;
            int frames60 = 0;
            int srcFrames = 0;
            string animType = "unknown";
            bool hasRm = false;
            if (probeHeaders) {
                try {
                    var hdoc = HavokFile.Read(bytes, nr, comp);
                    var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().FirstOrDefault();
                    if (ac == null || ac.m_animations.Count == 0) { skipError++; return; }
                    if (ac.m_bindings != null && ac.m_bindings.Count > 0 && ac.m_bindings[0].m_blendHint != hkaAnimationBinding.BlendHint.NORMAL) {
                        skipAdditive++;
                        return;
                    }
                    var anim = ac.m_animations[0];
                    dur = anim.m_duration;
                    frames60 = Math.Max(2, (int)MathF.Round(dur * 60f));
                    if (anim is hkaSplineCompressedAnimation sp) {
                        animType = "spline";
                        srcFrames = sp.m_numFrames;
                    } else if (anim is hkaInterleavedUncompressedAnimation uc) {
                        animType = "uncompressed";
                        srcFrames = uc.m_numberOfTransformTracks > 0 ? uc.m_transforms.Count / uc.m_numberOfTransformTracks : 0;
                    } else {
                        skipError++;
                        return;
                    }
                    if (srcFrames <= 2) {
                        skipStatic++;
                        return;
                    }
                    hasRm = anim.m_extractedMotion is hkaDefaultAnimatedReferenceFrame rf && rf.m_referenceFrameSamples.Count >= 2;
                } catch {
                    skipError++;
                    return;
                }
            }
            aliasMap.TryGetValue(cid, out string enName);
            enName ??= "";
            if (!string.IsNullOrEmpty(enName) && (
                enName.StartsWith("Add ", StringComparison.OrdinalIgnoreCase) ||
                enName.StartsWith("Add_", StringComparison.OrdinalIgnoreCase) ||
                enName.Contains("Additive", StringComparison.OrdinalIgnoreCase)
            )) {
                skipAdditive++;
                return;
            }
            string dispName = !string.IsNullOrEmpty(enName) ? $"{enName} ({cid})" : cid;
            clipsOut.Add(new {
                id = cid,
                cn_name = dispName,
                en_name = enName,
                category = catId,
                archive = relArchive,
                default_loops = (dur > 0f && dur < 1.2f) ? 2 : 1,
                duration = Math.Round(dur, 3),
                frames_60fps = frames60,
                anim_type = animType,
                has_root_motion = hasRm,
                note = !string.IsNullOrEmpty(enName) ? $"自动扫描自 {Path.GetFileName(fullTarget)} · {enName}（{dur:F2}s / {frames60}帧）" : $"自动扫描自 {Path.GetFileName(fullTarget)}（{dur:F2}s / {frames60}帧）"
            });
            okCount++;
        }

        if (fullTarget.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase)) {
            HavokCompendium comp = null;
            if (!string.IsNullOrEmpty(skelPath) && File.Exists(skelPath)) {
                var sb = BND4.Read(File.ReadAllBytes(skelPath));
                var cf = sb.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
                if (cf != null) comp = HavokFile.ReadCompendium(cf.Bytes.ToArray(), nr);
            }
            InspectOne(Path.GetFileNameWithoutExtension(fullTarget), File.ReadAllBytes(fullTarget), comp);
        } else {
            var bnd = BND4.Read(File.ReadAllBytes(fullTarget));
            var cf = bnd.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
            HavokCompendium comp = cf != null ? HavokFile.ReadCompendium(cf.Bytes.ToArray(), nr) : null;
            if (comp == null && !string.IsNullOrEmpty(skelPath) && File.Exists(skelPath)) {
                var sb = BND4.Read(File.ReadAllBytes(skelPath));
                var cf0 = sb.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
                if (cf0 != null) comp = HavokFile.ReadCompendium(cf0.Bytes.ToArray(), nr);
            }
            foreach (var f in bnd.Files.OrderBy(x => x.Name, StringComparer.OrdinalIgnoreCase)) {
                if (!f.Name.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase)) continue;
                string cid = Path.GetFileNameWithoutExtension(f.Name);
                if (cid.Contains("skeleton", StringComparison.OrdinalIgnoreCase)) continue;
                InspectOne(cid, f.Bytes.ToArray(), comp);
            }
        }

        string relSkel = "";
        if (!string.IsNullOrEmpty(skelPath) && File.Exists(skelPath)) {
            string fs = Path.GetFullPath(skelPath);
            relSkel = Path.GetRelativePath(outDir, fs);
            if (relSkel.StartsWith("..\\..\\..")) relSkel = fs;
        }

        var dictObj = new {
            version = 1,
            name = categoryName,
            source_file = fullTarget,
            skeleton_archive = relSkel,
            categories = new[] { new { id = catId, name = categoryName } },
            presets = Array.Empty<object>(),
            clips = clipsOut
        };
        File.WriteAllText(outJsonPath, JsonSerializer.Serialize(dictObj, new JsonSerializerOptions {
            WriteIndented = true,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        }));
        sw.Stop();
        int skipCount = skipError + skipAdditive + skipStatic;
        Console.WriteLine($"SCAN_ANIBND_DONE: clips={okCount} skipped={skipCount} (additive={skipAdditive}, static={skipStatic}, err={skipError}) elapsedMs={sw.ElapsedMilliseconds} -> {outJsonPath}");
    }
}
// [Gemini-Web]
// [Antigravity]
