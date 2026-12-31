using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// Stage 3 M4: Safe _c.hkx whitelist parameter writeback & closed-loop roundtrip verification.
// NEVER overwrites the source .partsbnd.dcx; clones into an isolated ME3 test copy,
// patches ONLY the selected cloth domain's runtime-writable whitelist parameters using
// the exact same scaling formulas as ClothQaRunner.cs, automatically attaches Pelvis bone +
// opSim / #01#State TransformSetUsage read bitfields when TransferMotion is newly enabled,
// and re-deserializes + re-simulates to assert < 0.1 mm parity and zero source SHA256 drift. [Antigravity]
public static class ClothQaHkxWriter {
    public sealed class ApplyOptions {
        public string SourcePartsPath = "";
        public string OutPartsPath = "";
        public string ParamsJsonPath = "";
        public string TargetClothName = "";
        public string ChampionSelector = ""; // Optional: "1"/"2"/"3" or candidate id when ParamsJsonPath is M3 candidates.json
        public bool SyncLoVariant = false;
        public string VerifyClipsSpec = "a000_020300:1,a000_026260:1"; // "none" to skip sim parity check
        public string AnimDir = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string OutReportJsonPath = "";
    }

    static readonly HashSet<string> ForbiddenKeys = new(StringComparer.OrdinalIgnoreCase) {
        "airdrag", "collidersenable", "localrangeenable", "lrenable"
    };

    static string Sha256Hex(byte[] data) => Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
    static string Sha256File(string path) => Sha256Hex(File.ReadAllBytes(path));

    static bool GetBit(hkBitField bf, int idx) {
        if (bf?.m_storage?.m_words == null || idx < 0) return false;
        int w = idx >> 5;
        if (w >= bf.m_storage.m_words.Count) return false;
        return ((bf.m_storage.m_words[w] >> (idx & 31)) & 1u) != 0u;
    }

    static void SetBit(hkBitField bf, int idx) {
        if (bf?.m_storage?.m_words == null) throw new Exception("hkBitField storage is null!");
        int w = idx >> 5;
        while (bf.m_storage.m_words.Count <= w) bf.m_storage.m_words.Add(0u);
        bf.m_storage.m_words[w] |= (1u << (idx & 31));
        if (bf.m_storage.m_numBits <= idx) bf.m_storage.m_numBits = idx + 1;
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

    static (ClothQaRunner.ClothOverrides ov, string inferredCloth, string pickedLabel) LoadParamsJson(
        string jsonPath, string explicitCloth, string championSelector
    ) {
        if (!File.Exists(jsonPath))
            throw new FileNotFoundException($"Params JSON not found: {jsonPath}");
        using var doc = JsonDocument.Parse(File.ReadAllText(jsonPath));
        var root = doc.RootElement;

        string inferredCloth = explicitCloth ?? "";
        string pickedLabel = Path.GetFileName(jsonPath);
        JsonElement ovEl = root;

        // Support M3 candidates.json directly (meta.cloth + champions[] / finalists_ranked[])
        if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("champions", out var champs) && champs.ValueKind == JsonValueKind.Array) {
            if (string.IsNullOrWhiteSpace(inferredCloth) &&
                root.TryGetProperty("meta", out var metaEl) &&
                metaEl.TryGetProperty("cloth", out var cProp) &&
                cProp.ValueKind == JsonValueKind.String) {
                inferredCloth = cProp.GetString() ?? "";
            }
            string sel = string.IsNullOrWhiteSpace(championSelector) ? "2" : championSelector.Trim();
            JsonElement? matched = null;
            if (int.TryParse(sel, out int rankNum)) {
                foreach (var ch in champs.EnumerateArray()) {
                    if (ch.TryGetProperty("champion_rank", out var rp) && rp.GetInt32() == rankNum) {
                        matched = ch; break;
                    }
                }
            }
            if (matched == null) {
                foreach (var ch in champs.EnumerateArray()) {
                    string cid = ch.TryGetProperty("id", out var idp) ? (idp.GetString() ?? "") : "";
                    string rid = ch.TryGetProperty("role_id", out var rdp) ? (rdp.GetString() ?? "") : "";
                    if (cid.Equals(sel, StringComparison.OrdinalIgnoreCase) || rid.Equals(sel, StringComparison.OrdinalIgnoreCase)) {
                        matched = ch; break;
                    }
                }
            }
            if (matched == null && root.TryGetProperty("finalists_ranked", out var frEl) && frEl.ValueKind == JsonValueKind.Array) {
                foreach (var ch in frEl.EnumerateArray()) {
                    string cid = ch.TryGetProperty("id", out var idp) ? (idp.GetString() ?? "") : "";
                    if (cid.Equals(sel, StringComparison.OrdinalIgnoreCase)) {
                        matched = ch; break;
                    }
                }
            }
            if (matched == null)
                throw new ArgumentException($"Champion '{sel}' not found in {jsonPath}");
            var m = matched.Value;
            string cidM = m.TryGetProperty("id", out var ip) ? (ip.GetString() ?? "") : "";
            string rtM = m.TryGetProperty("role_title", out var rtp) ? (rtp.GetString() ?? "") : "";
            pickedLabel = string.IsNullOrEmpty(rtM) ? cidM : $"{rtM} ({cidM})";
            if (!m.TryGetProperty("overrides", out ovEl) || ovEl.ValueKind != JsonValueKind.Object)
                throw new ArgumentException($"Matched entry '{pickedLabel}' has no 'overrides' object.");
        } else if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("overrides", out var innerOv) && innerOv.ValueKind == JsonValueKind.Object) {
            if (string.IsNullOrWhiteSpace(inferredCloth) && root.TryGetProperty("cloth", out var cp) && cp.ValueKind == JsonValueKind.String)
                inferredCloth = cp.GetString() ?? "";
            ovEl = innerOv;
        } else if (root.ValueKind == JsonValueKind.Object) {
            if (string.IsNullOrWhiteSpace(inferredCloth) && root.TryGetProperty("cloth", out var cp) && cp.ValueKind == JsonValueKind.String)
                inferredCloth = cp.GetString() ?? "";
        } else {
            throw new ArgumentException("Params JSON root must be a JSON object.");
        }

        var ov = new ClothQaRunner.ClothOverrides();
        foreach (var prop in ovEl.EnumerateObject()) {
            if (prop.Value.ValueKind == JsonValueKind.Null) continue;
            string k = prop.Name.Replace("_", "").ToLowerInvariant();
            if (ForbiddenKeys.Contains(k)) {
                throw new ArgumentException($"Forbidden non-runtime/debug parameter '{prop.Name}' is blocked from _c.hkx writeback!");
            }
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
                case "damping": ov.Damping = prop.Value.GetSingle(); break;
                case "substeps": ov.SubSteps = prop.Value.GetInt32(); break;
                case "stretchscale": ov.StretchScale = prop.Value.GetSingle(); break;
                case "bendscale": ov.BendScale = prop.Value.GetSingle(); break;
                case "localrangescale":
                case "lrscale": ov.LocalRangeScale = prop.Value.GetSingle(); break;
                // v3.7 orthogonal fine-tuning knobs [Antigravity]
                case "vertstiffscale": ov.VertStiffScale = prop.Value.GetSingle(); break;
                case "ringstiffscale": ov.RingStiffScale = prop.Value.GetSingle(); break;
                case "tetherstiffscale": ov.TetherStiffScale = prop.Value.GetSingle(); break;
                case "complenscale": ov.CompLenScale = prop.Value.GetSingle(); break;
                case "bendvertscale": ov.BendVertScale = prop.Value.GetSingle(); break;
                case "bendhorizscale": ov.BendHorizScale = prop.Value.GetSingle(); break;
                case "restcurvscale": ov.RestCurvScale = prop.Value.GetSingle(); break;
                case "lrdepthslope": ov.LrDepthSlope = prop.Value.GetSingle(); break;
                case "lrmaxdfrontscale":
                case "lrfrontscale": ov.LrMaxdFrontScale = prop.Value.GetSingle(); break;
                case "lrmaxdsidescale":
                case "lrsidescale": ov.LrMaxdSideScale = prop.Value.GetSingle(); break;
                case "lrmaxdbackscale":
                case "lrbackscale": ov.LrMaxdBackScale = prop.Value.GetSingle(); break;
                case "lrminndeltamm":
                case "lrminnbackdeltamm": ov.LrMinNDeltaMm = prop.Value.GetSingle(); break;
                case "lrmaxndeltamm":
                case "lrmaxnfrontdeltamm": ov.LrMaxNDeltaMm = prop.Value.GetSingle(); break;
                case "lrstiffscale": ov.LrStiffScale = prop.Value.GetSingle(); break;
                case "particleradiusdeltamm": ov.ParticleRadiusDeltaMm = prop.Value.GetSingle(); break;
                case "frictionscale": ov.FrictionScale = prop.Value.GetSingle(); break;
                case "colliderpatches": ov.ColliderPatches = ClothQaRunner.ParseColliderPatchesJson(prop.Value); break;
            }
        }
        return (ov, inferredCloth, pickedLabel);
    }

    static bool ShouldEnableTm(hclSimClothData sc, ClothQaRunner.ClothOverrides ov) {
        if (ov.TmEnable.HasValue) return ov.TmEnable.Value;
        if (ov.TmBlend.HasValue || ov.TmMinBlend.HasValue || ov.TmMaxBlend.HasValue ||
            ov.TmMinSpeed.HasValue || ov.TmMaxSpeed.HasValue || ov.TmRotEnable == true ||
            ov.TmRotMinSpeed.HasValue || ov.TmRotMaxSpeed.HasValue ||
            ov.TmRotMinBlend.HasValue || ov.TmRotMaxBlend.HasValue)
            return true;
        return sc.m_transferMotionEnabled;
    }

    static bool HasAnyTmOverride(ClothQaRunner.ClothOverrides ov) =>
        ov.TmEnable.HasValue || ov.TmBlend.HasValue ||
        ov.TmMinSpeed.HasValue || ov.TmMaxSpeed.HasValue || ov.TmMinBlend.HasValue || ov.TmMaxBlend.HasValue ||
        ov.TmRotEnable.HasValue || ov.TmRotMinSpeed.HasValue || ov.TmRotMaxSpeed.HasValue ||
        ov.TmRotMinBlend.HasValue || ov.TmRotMaxBlend.HasValue;

    static (byte[] newHkxBytes, Dictionary<string, object> patchSummary) PatchHkxBytes(
        byte[] origHkxBytes, string targetClothName, ClothQaRunner.ClothOverrides ov, HavokProfile nr
    ) {
        var doc = HavokFile.Read(origHkxBytes, nr, null);
        var root = (hkRootLevelContainer)doc.Root;
        var skel = root.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
        var cc = root.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();

        int pelvisIdx = -1;
        for (int i = 0; i < skel.m_bones.Count; i++) {
            if (skel.m_bones[i].m_name.Equals("Pelvis", StringComparison.OrdinalIgnoreCase)) {
                pelvisIdx = i; break;
            }
        }
        if (pelvisIdx <= 0)
            throw new Exception($"Cannot locate valid Pelvis bone (>0) in _c.hkx skeleton (found idx={pelvisIdx}).");

        hclClothData cd = null;
        if (!string.IsNullOrWhiteSpace(targetClothName)) {
            cd = cc.m_clothDatas.Skip(1).FirstOrDefault(c => c.m_name.Equals(targetClothName.Trim(), StringComparison.OrdinalIgnoreCase));
        } else if (cc.m_clothDatas.Count == 2) {
            cd = cc.m_clothDatas[1];
        }
        if (cd == null) {
            var avail = cc.m_clothDatas.Skip(1).Select(c => c.m_name).ToList();
            throw new Exception($"Target cloth '{targetClothName}' not found in _c.hkx. Available: [{string.Join(", ", avail)}]");
        }

        var sc = cd.m_simClothDatas[0];
        var simOp = cd.m_operators.OfType<hclSimulateOperator>().First();
        var cfg = simOp.m_simulateOpConfigs[0];
        var summary = new Dictionary<string, object> {
            ["cloth"] = cd.m_name,
            ["pelvisIndex"] = pelvisIdx,
        };

        // 1. SubSteps
        int finalSubSteps = Math.Max(1, (int)cfg.m_subSteps);
        if (ov.SubSteps.HasValue) {
            finalSubSteps = Math.Clamp(ov.SubSteps.Value, 1, 8);
            cfg.m_subSteps = (byte)finalSubSteps;
            summary["subSteps"] = finalSubSteps;
        }

        // 2. Global damping
        if (ov.Damping.HasValue) {
            float d = Math.Clamp(ov.Damping.Value, 0f, 0.9999f);
            sc.m_simulationInfo.m_globalDampingPerSecond = d;
            summary["damping"] = d;
        }

        // 3. Gravity scale
        if (ov.GravityScale.HasValue) {
            float gs = Math.Clamp(ov.GravityScale.Value, 0f, 5f);
            var g = sc.m_simulationInfo.m_gravity;
            sc.m_simulationInfo.m_gravity = new Vector4(g.X * gs, g.Y * gs, g.Z * gs, g.W);
            summary["gravityScale"] = gs;
        }

        // 4. Constraint stiffness, LocalRange, & particle radius/friction scaling (100% shared formulas with ClothQaRunner.cs!) [Antigravity]
        var refW = ClothQaRunner.ComputeRefWorldPoses(skel);
        var restPos = sc.m_simClothPoses[0].m_positions;
        float cst = ClothQaRunner.ClothSimRuntime.ComputeAdaptStiffnessFactor(cfg.m_adaptConstraintStiffness, finalSubSteps);
        float stretchScale = ov.StretchScale.HasValue ? Math.Clamp(ov.StretchScale.Value, 0.05f, 5.0f) : 1.0f;
        float bendScale = ov.BendScale.HasValue ? Math.Clamp(ov.BendScale.Value, 0.05f, 5.0f) : 1.0f;
        float lrScale = ov.LocalRangeScale.HasValue ? Math.Clamp(ov.LocalRangeScale.Value, 0.10f, 5.0f) : 1.0f;
        float vertStiffScale = ov.VertStiffScale.HasValue ? Math.Clamp(ov.VertStiffScale.Value, 0.05f, 5.0f) : 1.0f;
        float ringStiffScale = ov.RingStiffScale.HasValue ? Math.Clamp(ov.RingStiffScale.Value, 0.05f, 5.0f) : 1.0f;
        float tetherStiffScale = ov.TetherStiffScale.HasValue ? Math.Clamp(ov.TetherStiffScale.Value, 0.05f, 5.0f) : 1.0f;
        float compLenScale = ov.CompLenScale.HasValue ? Math.Clamp(ov.CompLenScale.Value, 0.20f, 1.50f) : 1.0f;
        float bendVertScale = ov.BendVertScale.HasValue ? Math.Clamp(ov.BendVertScale.Value, 0.05f, 5.0f) : 1.0f;
        float bendHorizScale = ov.BendHorizScale.HasValue ? Math.Clamp(ov.BendHorizScale.Value, 0.05f, 5.0f) : 1.0f;
        float restCurvScale = ov.RestCurvScale.HasValue ? Math.Clamp(ov.RestCurvScale.Value, 0.0f, 1.50f) : 1.0f;
        float lrDepthSlope = ov.LrDepthSlope.HasValue ? Math.Clamp(ov.LrDepthSlope.Value, -0.80f, 0.80f) : 0.0f;
        float lrFrontScale = ov.LrMaxdFrontScale.HasValue ? Math.Clamp(ov.LrMaxdFrontScale.Value, 0.20f, 3.0f) : 1.0f;
        float lrSideScale = ov.LrMaxdSideScale.HasValue ? Math.Clamp(ov.LrMaxdSideScale.Value, 0.20f, 3.0f) : 1.0f;
        float lrBackScale = ov.LrMaxdBackScale.HasValue ? Math.Clamp(ov.LrMaxdBackScale.Value, 0.20f, 3.0f) : 1.0f;
        float lrMinNDeltaM = ov.LrMinNDeltaMm.HasValue ? Math.Clamp(ov.LrMinNDeltaMm.Value, -100f, 100f) * 0.001f : 0.0f;
        float lrMaxNDeltaM = ov.LrMaxNDeltaMm.HasValue ? Math.Clamp(ov.LrMaxNDeltaMm.Value, -100f, 100f) * 0.001f : 0.0f;
        float lrStiffScale = ov.LrStiffScale.HasValue ? Math.Clamp(ov.LrStiffScale.Value, 0.05f, 2.0f) : 1.0f;
        float pRadDeltaM = ov.ParticleRadiusDeltaMm.HasValue ? Math.Clamp(ov.ParticleRadiusDeltaMm.Value, -15f, 20f) * 0.001f : 0.0f;
        float fricScale = ov.FrictionScale.HasValue ? Math.Clamp(ov.FrictionScale.Value, 0.0f, 5.0f) : 1.0f;

        bool doAnisoLink = MathF.Abs(vertStiffScale - 1.0f) > 1e-6f || MathF.Abs(ringStiffScale - 1.0f) > 1e-6f;
        bool doLinkStiff = doAnisoLink || MathF.Abs(stretchScale - 1.0f) > 1e-6f;
        bool doCompLen = MathF.Abs(compLenScale - 1.0f) > 1e-6f;
        float effTetherScale = stretchScale * tetherStiffScale;
        bool doTetherStiff = MathF.Abs(effTetherScale - 1.0f) > 1e-6f;
        bool doAnisoBend = MathF.Abs(bendVertScale - 1.0f) > 1e-6f || MathF.Abs(bendHorizScale - 1.0f) > 1e-6f;
        bool doBendStiff = doAnisoBend || MathF.Abs(bendScale - 1.0f) > 1e-6f;
        bool doRestCurv = MathF.Abs(restCurvScale - 1.0f) > 1e-6f;
        bool hasV37Lr = MathF.Abs(lrDepthSlope) > 1e-6f ||
            MathF.Abs(lrFrontScale - 1.0f) > 1e-6f || MathF.Abs(lrSideScale - 1.0f) > 1e-6f || MathF.Abs(lrBackScale - 1.0f) > 1e-6f ||
            MathF.Abs(lrMinNDeltaM) > 1e-7f || MathF.Abs(lrMaxNDeltaM) > 1e-7f;
        bool doLrDist = hasV37Lr || MathF.Abs(lrScale - 1.0f) > 1e-6f;
        bool doLrStiff = MathF.Abs(lrStiffScale - 1.0f) > 1e-6f;
        ClothQaRunner.ClothGeomBasis gBasis = hasV37Lr ? ClothQaRunner.ComputeClothGeomBasis(sc, refW, pelvisIdx) : null;

        int linksScaled = 0, compLensScaled = 0, bendsScaled = 0, restCurvsScaled = 0, stretchesScaled = 0, lrScaled = 0, lrSetsStiffScaled = 0;
        foreach (var cs in sc.m_staticConstraintSets) {
            if (cs is hclCompressibleLinkConstraintSet cmpCs && (doLinkStiff || doCompLen)) {
                foreach (var lk in cmpCs.m_links) {
                    if (doLinkStiff) {
                        float imSum = sc.m_particleDatas[lk.m_particleA].m_invMass + sc.m_particleDatas[lk.m_particleB].m_invMass;
                        float effS = stretchScale;
                        if (doAnisoLink) {
                            var pa = new Vector3(restPos[lk.m_particleA].X, restPos[lk.m_particleA].Y, restPos[lk.m_particleA].Z);
                            var pb = new Vector3(restPos[lk.m_particleB].X, restPos[lk.m_particleB].Y, restPos[lk.m_particleB].Z);
                            float vw = ClothQaRunner.ComputeEdgeVertWeight(pa, pb);
                            effS = stretchScale * (ringStiffScale + (vertStiffScale - ringStiffScale) * vw);
                        }
                        lk.m_stiffness = ClothQaRunner.ClothSimRuntime.ScaleLinkStiffness(lk.m_stiffness, imSum, cst, effS);
                        linksScaled++;
                    }
                    if (doCompLen) {
                        lk.m_compressionLength = ClothQaRunner.ClothSimRuntime.ScaleCompLength(lk.m_compressionLength, lk.m_restLength, compLenScale);
                        compLensScaled++;
                    }
                }
            } else if (cs is hclStandardLinkConstraintSet stdCs && doLinkStiff) {
                foreach (var lk in stdCs.m_links) {
                    float imSum = sc.m_particleDatas[lk.m_particleA].m_invMass + sc.m_particleDatas[lk.m_particleB].m_invMass;
                    float effS = stretchScale;
                    if (doAnisoLink) {
                        var pa = new Vector3(restPos[lk.m_particleA].X, restPos[lk.m_particleA].Y, restPos[lk.m_particleA].Z);
                        var pb = new Vector3(restPos[lk.m_particleB].X, restPos[lk.m_particleB].Y, restPos[lk.m_particleB].Z);
                        float vw = ClothQaRunner.ComputeEdgeVertWeight(pa, pb);
                        effS = stretchScale * (ringStiffScale + (vertStiffScale - ringStiffScale) * vw);
                    }
                    lk.m_stiffness = ClothQaRunner.ClothSimRuntime.ScaleLinkStiffness(lk.m_stiffness, imSum, cst, effS);
                    linksScaled++;
                }
            } else if (cs is hclStretchLinkConstraintSet strCs && doTetherStiff) {
                foreach (var lk in strCs.m_links) {
                    lk.m_stiffness = ClothQaRunner.ClothSimRuntime.ScaleStretchStiffness(lk.m_stiffness, cst, effTetherScale);
                    stretchesScaled++;
                }
            } else if (cs is hclBendStiffnessConstraintSet bndCs && (doBendStiff || doRestCurv)) {
                foreach (var lk in bndCs.m_links) {
                    if (doBendStiff) {
                        float denom =
                            lk.m_weightA * lk.m_weightA * sc.m_particleDatas[lk.m_particleA].m_invMass +
                            lk.m_weightB * lk.m_weightB * sc.m_particleDatas[lk.m_particleB].m_invMass +
                            lk.m_weightC * lk.m_weightC * sc.m_particleDatas[lk.m_particleC].m_invMass +
                            lk.m_weightD * lk.m_weightD * sc.m_particleDatas[lk.m_particleD].m_invMass;
                        float effB = bendScale;
                        if (doAnisoBend) {
                            var pc = new Vector3(restPos[lk.m_particleC].X, restPos[lk.m_particleC].Y, restPos[lk.m_particleC].Z);
                            var pd = new Vector3(restPos[lk.m_particleD].X, restPos[lk.m_particleD].Y, restPos[lk.m_particleD].Z);
                            float hw = ClothQaRunner.ComputeEdgeVertWeight(pc, pd);
                            effB = bendScale * (bendHorizScale + (bendVertScale - bendHorizScale) * hw);
                        }
                        lk.m_bendStiffness = ClothQaRunner.ClothSimRuntime.ScaleBendStiffness(lk.m_bendStiffness, denom, cst, effB);
                        bendsScaled++;
                    }
                    if (doRestCurv) {
                        lk.m_restCurvature = ClothQaRunner.ClothSimRuntime.ScaleRestCurvature(lk.m_restCurvature, restCurvScale);
                        restCurvsScaled++;
                    }
                }
            } else if (cs is hclLocalRangeConstraintSet lrCs && (doLrDist || doLrStiff)) {
                if (doLrStiff) {
                    lrCs.m_stiffness = ClothQaRunner.ClothSimRuntime.ScaleLrStiffness(lrCs.m_stiffness, lrStiffScale);
                    lrSetsStiffScaled++;
                }
                if (doLrDist) {
                    foreach (var lc in lrCs.m_localConstraints) {
                        if (hasV37Lr) {
                            int pi = lc.m_particleIndex;
                            var (nMaxD, nMinN, nMaxN) = ClothQaRunner.ClothSimRuntime.ComputeEffectiveLocalRange(
                                lc.m_maximumDistance, lc.m_minNormalDistance, lc.m_maxNormalDistance,
                                gBasis.Depth[pi], gBasis.WFront[pi], gBasis.WSide[pi], gBasis.WBack[pi],
                                lrScale, true,
                                lrDepthSlope, lrFrontScale, lrSideScale, lrBackScale,
                                lrMinNDeltaM, lrMaxNDeltaM
                            );
                            lc.m_maximumDistance = nMaxD;
                            lc.m_minNormalDistance = nMinN;
                            lc.m_maxNormalDistance = nMaxN;
                        } else {
                            lc.m_maximumDistance = ClothQaRunner.ClothSimRuntime.ScaleLocalRangeValue(lc.m_maximumDistance, lrScale);
                            lc.m_minNormalDistance = ClothQaRunner.ClothSimRuntime.ScaleLocalRangeValue(lc.m_minNormalDistance, lrScale);
                            lc.m_maxNormalDistance = ClothQaRunner.ClothSimRuntime.ScaleLocalRangeValue(lc.m_maxNormalDistance, lrScale);
                        }
                        lrScaled++;
                    }
                }
            }
        }
        summary["linksScaled"] = linksScaled;
        summary["compLensScaled"] = compLensScaled;
        summary["stretchesScaled"] = stretchesScaled;
        summary["bendsScaled"] = bendsScaled;
        summary["restCurvsScaled"] = restCurvsScaled;
        summary["lrScaled"] = lrScaled;
        summary["lrSetsStiffScaled"] = lrSetsStiffScaled;

        // 4b. Particle radius & friction writeback + Invariant #1 (sync m_maxParticleRadius) [Antigravity]
        int particleRadiiPatched = 0, particleFricsPatched = 0;
        bool doRad = MathF.Abs(pRadDeltaM) > 1e-7f;
        bool doFric = MathF.Abs(fricScale - 1.0f) > 1e-6f;
        if (doRad || doFric) {
            float maxR = 0f;
            for (int i = 0; i < sc.m_particleDatas.Count; i++) {
                var pd = sc.m_particleDatas[i];
                if (doRad && pd.m_invMass > 0f) {
                    pd.m_radius = ClothQaRunner.ClothSimRuntime.ComputeEffectiveParticleRadius(pd.m_radius, pd.m_invMass, pRadDeltaM);
                    particleRadiiPatched++;
                }
                if (doFric && pd.m_invMass > 0f) {
                    pd.m_friction = ClothQaRunner.ClothSimRuntime.ComputeEffectiveParticleFriction(pd.m_friction, pd.m_invMass, fricScale);
                    particleFricsPatched++;
                }
                if (pd.m_radius > maxR) maxR = pd.m_radius;
            }
            if (doRad) {
                sc.m_maxParticleRadius = maxR;
            }
            summary["particleRadiiPatched"] = particleRadiiPatched;
            summary["particleFricsPatched"] = particleFricsPatched;
            summary["syncedMaxParticleRadiusMm"] = Math.Round(sc.m_maxParticleRadius * 1000.0, 4);
        }

        if (ov.ColliderPatches != null && ov.ColliderPatches.Count > 0) {
            int colsPatched = ClothQaRunner.ApplyColliderPatchesToSimCloth(sc, refW, ov.ColliderPatches);
            summary["collidersPatched"] = colsPatched;
        }

        // 5. TransferMotion + automatic Pelvis attachment & opSim / #01#State read bitfields
        bool tmBitPatched = false;
        if (HasAnyTmOverride(ov)) {
            bool tmOn = ShouldEnableTm(sc, ov);
            var oldTm = sc.m_transferMotionData;
            if (!tmOn) {
                sc.m_transferMotionEnabled = false;
                summary["tmEnabled"] = false;
            } else {
                int tmBoneIdx = (int)oldTm.m_transformIndex;
                if (tmBoneIdx <= 0) tmBoneIdx = pelvisIdx;

                bool hasTransCurveOv = ov.TmMinBlend.HasValue || ov.TmMaxBlend.HasValue || ov.TmMinSpeed.HasValue || ov.TmMaxSpeed.HasValue;
                bool transOn;
                float tMinS, tMaxS, tMinB, tMaxB;
                if (hasTransCurveOv) {
                    tMinS = MathF.Max(0f, ov.TmMinSpeed ?? oldTm.m_minTranslationSpeed);
                    tMaxS = MathF.Max(tMinS, ov.TmMaxSpeed ?? oldTm.m_maxTranslationSpeed);
                    tMinB = Math.Clamp(ov.TmMinBlend ?? (ov.TmBlend ?? oldTm.m_minTranslationBlend), 0f, 1f);
                    tMaxB = Math.Clamp(ov.TmMaxBlend ?? (ov.TmBlend ?? oldTm.m_maxTranslationBlend), 0f, 1f);
                    transOn = (tMinB > 0f || tMaxB > 0f);
                } else if (ov.TmBlend.HasValue) {
                    float b = Math.Clamp(ov.TmBlend.Value, 0f, 1f);
                    tMinS = 0f; tMaxS = 1f; tMinB = b; tMaxB = b;
                    transOn = b > 0f;
                } else if (oldTm.m_transferTranslationMotion) {
                    tMinS = oldTm.m_minTranslationSpeed;
                    tMaxS = oldTm.m_maxTranslationSpeed;
                    tMinB = oldTm.m_minTranslationBlend;
                    tMaxB = oldTm.m_maxTranslationBlend;
                    transOn = true;
                } else if (ov.TmEnable == true && ov.TmRotEnable != true) {
                    tMinS = 0f; tMaxS = 1f; tMinB = 0.50f; tMaxB = 0.50f;
                    transOn = true;
                } else {
                    tMinS = 0f; tMaxS = 1f; tMinB = 0f; tMaxB = 0f;
                    transOn = false;
                }

                bool hasRotCurveOv = ov.TmRotMinSpeed.HasValue || ov.TmRotMaxSpeed.HasValue || ov.TmRotMinBlend.HasValue || ov.TmRotMaxBlend.HasValue;
                bool rotOn = ov.TmRotEnable ?? (hasRotCurveOv || oldTm.m_transferRotationMotion);
                float rMinS = 180f, rMaxS = 720f, rMinB = 0f, rMaxB = 0f;
                if (rotOn) {
                    rMinS = MathF.Max(0f, ov.TmRotMinSpeed ?? (oldTm.m_transferRotationMotion ? oldTm.m_minRotationSpeed : 180f));
                    rMaxS = MathF.Max(rMinS, ov.TmRotMaxSpeed ?? (oldTm.m_transferRotationMotion ? oldTm.m_maxRotationSpeed : 720f));
                    rMinB = Math.Clamp(ov.TmRotMinBlend ?? (oldTm.m_transferRotationMotion ? oldTm.m_minRotationBlend : 0f), 0f, 1f);
                    rMaxB = Math.Clamp(ov.TmRotMaxBlend ?? (oldTm.m_transferRotationMotion ? oldTm.m_maxRotationBlend : 0.60f), 0f, 1f);
                    if (rMinB <= 0f && rMaxB <= 0f) rotOn = false;
                }

                sc.m_transferMotionEnabled = transOn || rotOn;
                sc.m_transferMotionData = new hclSimClothData.TransferMotionData {
                    m_transformSetIndex = 0u,
                    m_transformIndex = (uint)tmBoneIdx,
                    m_transferTranslationMotion = transOn,
                    m_minTranslationSpeed = tMinS,
                    m_maxTranslationSpeed = tMaxS,
                    m_minTranslationBlend = tMinB,
                    m_maxTranslationBlend = tMaxB,
                    m_transferRotationMotion = rotOn,
                    m_minRotationSpeed = rMinS,
                    m_maxRotationSpeed = rMaxS,
                    m_minRotationBlend = rMinB,
                    m_maxRotationBlend = rMaxB,
                };

                if (sc.m_transferMotionEnabled) {
                    // Patch opSim & #01#State TransformSetUsage read + readBeforeWrite bitfields for tmBoneIdx (Pelvis)
                    var opSimTs = simOp.m_usedTransformSets.FirstOrDefault(t => t.m_transformSetIndex == 0);
                    if (opSimTs?.m_transformSetUsage?.m_perComponentTransformTrackers != null &&
                        opSimTs.m_transformSetUsage.m_perComponentTransformTrackers.Count > 0) {
                        var tr = opSimTs.m_transformSetUsage.m_perComponentTransformTrackers[0];
                        SetBit(tr.m_read, tmBoneIdx);
                        SetBit(tr.m_readBeforeWrite, tmBoneIdx);
                    }
                    var stActive = cd.m_clothStateDatas.FirstOrDefault(s => s.m_name == "#01#State");
                    var stTs = stActive?.m_usedTransformSets?.FirstOrDefault(t => t.m_transformSetIndex == 0);
                    if (stTs?.m_transformSetUsage?.m_perComponentTransformTrackers != null &&
                        stTs.m_transformSetUsage.m_perComponentTransformTrackers.Count > 0) {
                        var tr = stTs.m_transformSetUsage.m_perComponentTransformTrackers[0];
                        SetBit(tr.m_read, tmBoneIdx);
                        SetBit(tr.m_readBeforeWrite, tmBoneIdx);
                    }
                    tmBitPatched = true;
                }

                summary["tmEnabled"] = sc.m_transferMotionEnabled;
                summary["tmBoneIndex"] = tmBoneIdx;
                summary["tmTrans"] = new { enabled = transOn, minS = tMinS, maxS = tMaxS, minB = tMinB, maxB = tMaxB };
                summary["tmRot"] = new { enabled = rotOn, minS = rMinS, maxS = rMaxS, minB = rMinB, maxB = rMaxB };
                summary["tmBitfieldsPatched"] = tmBitPatched;
            }
        }

        byte[] outBytes = HavokFile.Write(doc);
        summary["origHkxBytes"] = origHkxBytes.Length;
        summary["newHkxBytes"] = outBytes.Length;
        return (outBytes, summary);
    }

    static Dictionary<string, object> CloneAndPatchPartsBnd(
        string srcPartsPath, string outPartsPath, string targetClothName,
        ClothQaRunner.ClothOverrides ov, HavokProfile nr
    ) {
        string fullSrc = Path.GetFullPath(srcPartsPath);
        string fullOut = Path.GetFullPath(outPartsPath);
        if (fullSrc.Equals(fullOut, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException($"REFUSED: Output path must NOT overwrite source .partsbnd.dcx! ({fullOut})");

        string srcShaBefore = Sha256File(fullSrc);
        var bnd = BND4.Read(File.ReadAllBytes(fullSrc));
        var hkxEntry = bnd.Files.FirstOrDefault(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase));
        if (hkxEntry == null)
            throw new Exception($"No _c.hkx entry found inside {fullSrc}");

        byte[] origHkxBytes = hkxEntry.Bytes.ToArray();
        var (newHkxBytes, patchSummary) = PatchHkxBytes(origHkxBytes, targetClothName, ov, nr);
        hkxEntry.Bytes = newHkxBytes;

        string outDir = Path.GetDirectoryName(fullOut);
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);
        bnd.Write(fullOut);

        // --- Readback structural & safety assertions ---
        string srcShaAfter = Sha256File(fullSrc);
        if (srcShaBefore != srcShaAfter)
            throw new Exception("CRITICAL: Source .partsbnd.dcx SHA256 changed!");

        var bOrig = BND4.Read(File.ReadAllBytes(fullSrc));
        var bNew = BND4.Read(File.ReadAllBytes(fullOut));
        if (bOrig.Files.Count != bNew.Files.Count)
            throw new Exception($"Readback BND4 file count mismatch: {bOrig.Files.Count} vs {bNew.Files.Count}");

        byte[] readbackHkx = null;
        for (int i = 0; i < bOrig.Files.Count; i++) {
            var fo = bOrig.Files[i];
            var fn = bNew.Files[i];
            if (fo.Name != fn.Name)
                throw new Exception($"Readback BND4 entry name mismatch: {fo.Name} vs {fn.Name}");
            if (fo.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)) {
                readbackHkx = fn.Bytes.ToArray();
            } else {
                if (Sha256Hex(fo.Bytes.ToArray()) != Sha256Hex(fn.Bytes.ToArray()))
                    throw new Exception($"Readback non-HKX entry changed unexpectedly: {fo.Name}");
            }
        }
        if (readbackHkx == null) throw new Exception("Readback missing _c.hkx entry!");

        var ccOrig = ((hkRootLevelContainer)HavokFile.Read(origHkxBytes, nr, null).Root).m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
        var ccNew = ((hkRootLevelContainer)HavokFile.Read(readbackHkx, nr, null).Root).m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
        if (ccOrig.m_clothDatas.Count != ccNew.m_clothDatas.Count)
            throw new Exception("Readback ClothData count mismatch!");

        string resolvedCloth = (string)patchSummary["cloth"];
        int siblingsChecked = 0;
        bool tmBitsVerified = true;
        for (int ci = 1; ci < ccNew.m_clothDatas.Count; ci++) {
            var cdo = ccOrig.m_clothDatas[ci];
            var cdn = ccNew.m_clothDatas[ci];
            var sco = cdo.m_simClothDatas[0];
            var scn = cdn.m_simClothDatas[0];
            if (cdn.m_name.Equals(resolvedCloth, StringComparison.OrdinalIgnoreCase)) {
                // Invariant #1 readback assertion: m_maxParticleRadius must match max(particle.m_radius)
                float maxRCheck = 0f;
                foreach (var pd in scn.m_particleDatas) if (pd.m_radius > maxRCheck) maxRCheck = pd.m_radius;
                if (ov.ParticleRadiusDeltaMm.HasValue && MathF.Abs(ov.ParticleRadiusDeltaMm.Value) > 1e-4f &&
                    MathF.Abs(scn.m_maxParticleRadius - maxRCheck) > 1e-5f) {
                    throw new Exception($"Readback m_maxParticleRadius sync assertion FAILED for {resolvedCloth}: maxParticleRadius={scn.m_maxParticleRadius:F5} vs max(radius)={maxRCheck:F5}");
                }
                if (scn.m_transferMotionEnabled) {
                    int bIdx = (int)scn.m_transferMotionData.m_transformIndex;
                    var opSim = cdn.m_operators.OfType<hclSimulateOperator>().First();
                    var opTr = opSim.m_usedTransformSets.First(t => t.m_transformSetIndex == 0).m_transformSetUsage.m_perComponentTransformTrackers[0];
                    var stAct = cdn.m_clothStateDatas.First(s => s.m_name == "#01#State");
                    var stTr = stAct.m_usedTransformSets.First(t => t.m_transformSetIndex == 0).m_transformSetUsage.m_perComponentTransformTrackers[0];
                    if (bIdx <= 0 || !GetBit(opTr.m_read, bIdx) || !GetBit(opTr.m_readBeforeWrite, bIdx) ||
                        !GetBit(stTr.m_read, bIdx) || !GetBit(stTr.m_readBeforeWrite, bIdx)) {
                        tmBitsVerified = false;
                        throw new Exception($"Readback TransferMotion Pelvis/bitfield assertion FAILED for {resolvedCloth} (boneIdx={bIdx})!");
                    }
                }
            } else {
                if (sco.m_particleDatas.Count != scn.m_particleDatas.Count ||
                    sco.m_transferMotionEnabled != scn.m_transferMotionEnabled ||
                    MathF.Abs(sco.m_simulationInfo.m_globalDampingPerSecond - scn.m_simulationInfo.m_globalDampingPerSecond) > 1e-6f) {
                    throw new Exception($"Readback sibling cloth domain '{cdn.m_name}' changed unexpectedly!");
                }
                siblingsChecked++;
            }
        }

        patchSummary["sourcePath"] = fullSrc;
        patchSummary["outPath"] = fullOut;
        patchSummary["sourceSha256"] = srcShaBefore;
        patchSummary["sourceSha256Unchanged"] = (srcShaBefore == srcShaAfter);
        patchSummary["outSha256"] = Sha256File(fullOut);
        patchSummary["nonHkxEntriesBitIdentical"] = true;
        patchSummary["siblingDomainsUnchanged"] = siblingsChecked;
        patchSummary["tmBitfieldsVerified"] = tmBitsVerified;
        return patchSummary;
    }

    static Dictionary<string, object> VerifySimulationParity(
        string origPartsPath, string newPartsPath, string targetClothName,
        ClothQaRunner.ClothOverrides ov, string clipsSpec, string animDir, string skelArchivePath, HavokProfile nr
    ) {
        var sw = Stopwatch.StartNew();
        var bOrig = BND4.Read(File.ReadAllBytes(origPartsPath));
        var flvOrig = FLVER2.Read(bOrig.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
        var docOrig = HavokFile.Read(bOrig.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
        var rootOrig = (hkRootLevelContainer)docOrig.Root;
        var dstSkel = rootOrig.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
        var ccOrig = rootOrig.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();

        var bNew = BND4.Read(File.ReadAllBytes(newPartsPath));
        var flvNew = FLVER2.Read(bNew.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
        var docNew = HavokFile.Read(bNew.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
        var ccNew = ((hkRootLevelContainer)docNew.Root).m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();

        int pelvisIdx = -1;
        for (int i = 0; i < dstSkel.m_bones.Count; i++) {
            if (dstSkel.m_bones[i].m_name.Equals("Pelvis", StringComparison.OrdinalIgnoreCase)) { pelvisIdx = i; break; }
        }

        (hclClothData cd, int mi) FindCloth(hclClothContainer cc, FLVER2 flv) {
            for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
                var cd = cc.m_clothDatas[ci];
                if (!cd.m_name.Equals(targetClothName, StringComparison.OrdinalIgnoreCase)) continue;
                string b2Name = cd.m_bufferDefinitions[2].m_name;
                for (int m = 0; m < flv.Meshes.Count; m++) {
                    if (flv.Meshes[m].Vertices.Count == cd.m_bufferDefinitions[2].m_numVertices &&
                        flv.Nodes[flv.Meshes[m].NodeIndex].Name.Equals(b2Name, StringComparison.OrdinalIgnoreCase)) {
                        return (cd, m);
                    }
                }
            }
            throw new Exception($"Cannot match cloth '{targetClothName}' to FLVER mesh for parity check.");
        }

        var (cdOrig, miOrig) = FindCloth(ccOrig, flvOrig);
        var (cdNew, miNew) = FindCloth(ccNew, flvNew);

        var rtPred = new ClothQaRunner.ClothSimRuntime(cdOrig, miOrig, flvOrig.Meshes[miOrig]);
        rtPred.SetRefSkeleton(ClothQaRunner.ComputeRefWorldPoses(dstSkel));
        rtPred.ApplyOverrides(ov, pelvisIdx);
        var rtWritten = new ClothQaRunner.ClothSimRuntime(cdNew, miNew, flvNew.Meshes[miNew]);
        // Intentionally NO overrides on rtWritten: it must match rtPred purely from its written _c.hkx!

        string skelPath = !string.IsNullOrEmpty(skelArchivePath)
            ? (Path.IsPathRooted(skelArchivePath) ? skelArchivePath : Path.Combine(animDir, skelArchivePath))
            : Path.Combine(animDir, "c0000.anibnd.dcx");
        var b0 = BND4.Read(File.ReadAllBytes(skelPath));
        var comp0f = b0.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
        var comp0 = comp0f != null ? HavokFile.ReadCompendium(comp0f.Bytes.ToArray(), nr) : null;
        var srcSkel = ((hkRootLevelContainer)HavokFile.Read(b0.Files.First(f => f.Name.Contains("skeleton", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, comp0).Root)
            .m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];

        var arcCache = new Dictionary<string, (BND4 bnd, HavokCompendium comp)>(StringComparer.OrdinalIgnoreCase);
        char sep = clipsSpec.Contains(';') ? ';' : ',';
        double maxSimMm = 0.0, sumSimMm = 0.0;
        double maxDispMm = 0.0, sumDispMm = 0.0;
        long simCnt = 0, dispCnt = 0;
        int totalFrames = 0;

        foreach (var rawTok in clipsSpec.Split(sep, StringSplitOptions.RemoveEmptyEntries)) {
            var (cid, hkxBytes, comp, loops, maxFrames) = ClothQaRunner.ResolveClipToken(rawTok, animDir, nr, comp0, arcCache);
            var hdoc = HavokFile.Read(hkxBytes, nr, comp);
            var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First();
            var dc = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(cid, ac, srcSkel, dstSkel, loops, innerParallelThreads: 4, maxFrames: maxFrames);

            rtPred.ResetToPose(dc.WorldPoses[0]);
            rtWritten.ResetToPose(dc.WorldPoses[0]);
            for (int s = 0; s < 30; s++) {
                rtPred.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);
                rtWritten.Step(dc.WorldPoses[0], 1f / 60f, updateDisplay: false);
            }
            for (int f = 0; f < dc.NumFrames; f++) {
                var skelW = dc.WorldPoses[f];
                rtPred.Step(skelW, 1f / 60f, updateDisplay: true);
                rtWritten.Step(skelW, 1f / 60f, updateDisplay: true);
                for (int i = 0; i < rtPred.NumP; i++) {
                    double dMm = Vector3.Distance(rtPred.Pos[i], rtWritten.Pos[i]) * 1000.0;
                    if (dMm > maxSimMm) maxSimMm = dMm;
                    sumSimMm += dMm;
                    simCnt++;
                }
                for (int i = 0; i < rtPred.NumDispV; i++) {
                    double dMm = Vector3.Distance(rtPred.DispOut[i], rtWritten.DispOut[i]) * 1000.0;
                    if (dMm > maxDispMm) maxDispMm = dMm;
                    sumDispMm += dMm;
                    dispCnt++;
                }
                totalFrames++;
            }
        }

        sw.Stop();
        bool passed = maxSimMm < 0.1 && maxDispMm < 0.1;
        var res = new Dictionary<string, object> {
            ["checked"] = true,
            ["clipsSpec"] = clipsSpec,
            ["totalFrames"] = totalFrames,
            ["maxSimErrMm"] = Math.Round(maxSimMm, 6),
            ["meanSimErrMm"] = Math.Round(simCnt > 0 ? sumSimMm / simCnt : 0.0, 6),
            ["maxDispErrMm"] = Math.Round(maxDispMm, 6),
            ["meanDispErrMm"] = Math.Round(dispCnt > 0 ? sumDispMm / dispCnt : 0.0, 6),
            ["thresholdMm"] = 0.1,
            ["passed"] = passed,
            ["elapsedMs"] = sw.ElapsedMilliseconds,
        };
        if (!passed) {
            throw new Exception($"PARITY_CHECK_FAILED: maxSimErr={maxSimMm:F4}mm, maxDispErr={maxDispMm:F4}mm (threshold < 0.1mm)!");
        }
        return res;
    }

    public static int Run(ApplyOptions opt) {
        var sw = Stopwatch.StartNew();
        if (string.IsNullOrWhiteSpace(opt.SourcePartsPath))
            throw new ArgumentException("--parts is required for --apply-params.");
        if (string.IsNullOrWhiteSpace(opt.OutPartsPath))
            throw new ArgumentException("--out-parts is required for --apply-params (must be an isolated test copy, NEVER source).");
        if (string.IsNullOrWhiteSpace(opt.ParamsJsonPath))
            throw new ArgumentException("--apply-params <json> path is required.");

        ClothQaRunner.InitOodle(opt.OodlePath);
        HavokProfile.ResourceFolder = opt.ResFolder;
        var nr = HavokProfile.FromGame("NR");

        var (ov, clothName, pickedLabel) = LoadParamsJson(opt.ParamsJsonPath, opt.TargetClothName, opt.ChampionSelector);
        if (!ov.HasAny())
            throw new ArgumentException($"No supported whitelist overrides found in {opt.ParamsJsonPath}");

        var hiSummary = CloneAndPatchPartsBnd(opt.SourcePartsPath, opt.OutPartsPath, clothName, ov, nr);
        string resolvedCloth = (string)hiSummary["cloth"];

        // Optional: also clone & patch sibling *_l.partsbnd.dcx if present
        Dictionary<string, object> loSummary = null;
        if (opt.SyncLoVariant) {
            string srcFull = Path.GetFullPath(opt.SourcePartsPath);
            string outFull = Path.GetFullPath(opt.OutPartsPath);
            string srcFn = Path.GetFileName(srcFull);
            if (srcFn.EndsWith(".partsbnd.dcx", StringComparison.OrdinalIgnoreCase) && !srcFn.EndsWith("_l.partsbnd.dcx", StringComparison.OrdinalIgnoreCase)) {
                string loSrc = Path.Combine(Path.GetDirectoryName(srcFull) ?? ".", srcFn.Substring(0, srcFn.Length - ".partsbnd.dcx".Length) + "_l.partsbnd.dcx");
                if (File.Exists(loSrc)) {
                    string outFn = Path.GetFileName(outFull);
                    string loOutFn = outFn.EndsWith(".partsbnd.dcx", StringComparison.OrdinalIgnoreCase)
                        ? outFn.Substring(0, outFn.Length - ".partsbnd.dcx".Length) + "_l.partsbnd.dcx"
                        : outFn + "_l.partsbnd.dcx";
                    string loOut = Path.Combine(Path.GetDirectoryName(outFull) ?? ".", loOutFn);
                    loSummary = CloneAndPatchPartsBnd(loSrc, loOut, resolvedCloth, ov, nr);
                }
            }
        }

        Dictionary<string, object> parity = new() { ["checked"] = false };
        if (!string.IsNullOrWhiteSpace(opt.VerifyClipsSpec) &&
            !opt.VerifyClipsSpec.Equals("none", StringComparison.OrdinalIgnoreCase) &&
            !opt.VerifyClipsSpec.Equals("skip", StringComparison.OrdinalIgnoreCase)) {
            parity = VerifySimulationParity(
                opt.SourcePartsPath, opt.OutPartsPath, resolvedCloth, ov,
                opt.VerifyClipsSpec, opt.AnimDir, opt.SkeletonArchivePath, nr
            );
        }

        sw.Stop();
        var report = new {
            ok = true,
            pickedLabel,
            cloth = resolvedCloth,
            overrides = ov,
            hi = hiSummary,
            lo = loSummary,
            parity,
            elapsedMs = sw.ElapsedMilliseconds,
        };
        if (!string.IsNullOrWhiteSpace(opt.OutReportJsonPath)) {
            string rDir = Path.GetDirectoryName(Path.GetFullPath(opt.OutReportJsonPath));
            if (!string.IsNullOrEmpty(rDir)) Directory.CreateDirectory(rDir);
            File.WriteAllText(opt.OutReportJsonPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        }

        string parityMsg = (bool)parity["checked"]
            ? $"parity=PASS(maxSim={parity["maxSimErrMm"]}mm, maxDisp={parity["maxDispErrMm"]}mm, frames={parity["totalFrames"]})"
            : "parity=SKIPPED";
        Console.WriteLine(
            $"APPLY_PARAMS_OK: cloth={resolvedCloth} picked=\"{pickedLabel}\" srcShaUnchanged=True " +
            $"loSynced={(loSummary != null)} {parityMsg} elapsedMs={sw.ElapsedMilliseconds} -> {Path.GetFullPath(opt.OutPartsPath)}"
        );
        return 0;
    }
}
// [Antigravity]
