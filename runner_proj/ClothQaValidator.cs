using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// 5-Point Skeleton & Cloth Dry-Run Clip Validator (--validate-clips) [v3.1.0]
// Gate 1 for Exam Suites:
//  1) blend_hint    : m_blendHint == NORMAL + non-additive name + supported anim type
//  2) bone_coverage : >= 85% coverage of core humanoid bones
//  3) bone_length   : anatomical limb/spine bone length distortion <= 30% & scale in [0.5, 1.8]
//  4) motion_sanity : srcFrames > 2, 0.08s <= dur <= 60s, no NaN/teleport/underground/sky
//  5) cloth_dry_run : optional authored-param cloth dry-run (0 NaN, <= 3.5m radius, <= 1.5m/frame jump)
public static class ClothQaValidator {
    public class ValidateOptions {
        public string Target;           // dict.json path OR .anibnd.dcx/.hkx path OR clipsSpec string
        public string AnimDir;
        public string SkeletonArchivePath;
        public string PartsBndPath;     // Optional: enables Check 5 cloth_dry_run
        public string AliasesJsonPath;
        public string ResFolder;
        public string OodlePath;
        public string OutJsonPath;      // Optional JSON report output
        public int MaxThreads = 0;
    }

    sealed class ClipJob {
        public string ClipId;
        public string CnName;
        public string EnName;
        public string SourceLabel;
        public byte[] HkxBytes;
        public HavokCompendium Comp;
        public string PreError;
    }

    sealed class CheckStatus {
        public string Status { get; set; } // "PASS", "FAIL", "SKIPPED"
        public string Detail { get; set; }
    }

    sealed class ClipResult {
        public string ClipId { get; set; }
        public string CnName { get; set; }
        public string EnName { get; set; }
        public string Source { get; set; }
        public bool Passed { get; set; }
        public float DurationSec { get; set; }
        public int SrcFrames { get; set; }
        public int Frames60 { get; set; }
        public string BlendHint { get; set; }
        public double CoreBoneCoveragePct { get; set; }
        public double MaxBoneLenDistortPct { get; set; }
        public string WorstBonePair { get; set; }
        public double MaxLocalPelvisJumpM { get; set; }
        public double MaxRootStepM { get; set; }
        public double MinPelvisY { get; set; }
        public double MaxPelvisY { get; set; }
        public double MaxClothStepM { get; set; }
        public double MaxClothRadiusM { get; set; }
        public Dictionary<string, CheckStatus> Checks { get; set; }
        public List<string> FailReasons { get; set; }
    }

    static readonly string[] CoreBoneNames = {
        "Pelvis", "Spine", "Spine1", "Neck", "Head",
        "L_Thigh", "L_Calf", "L_Foot",
        "R_Thigh", "R_Calf", "R_Foot",
        "L_UpperArm", "L_Forearm", "L_Hand",
        "R_UpperArm", "R_Forearm", "R_Hand",
    };

    static readonly (string Parent, string Child)[] AnatomicalBonePairs = {
        ("Pelvis", "Spine"),
        ("Spine", "Spine1"),
        ("Spine1", "Spine2"),
        ("Spine2", "Neck"),
        ("Spine1", "Neck"),
        ("Neck", "Head"),
        ("Pelvis", "L_Thigh"),
        ("L_Thigh", "L_Calf"),
        ("L_Calf", "L_Foot"),
        ("Pelvis", "R_Thigh"),
        ("R_Thigh", "R_Calf"),
        ("R_Calf", "R_Foot"),
        ("L_Clavicle", "L_UpperArm"),
        ("L_UpperArm", "L_Forearm"),
        ("L_Forearm", "L_Hand"),
        ("R_Clavicle", "R_UpperArm"),
        ("R_UpperArm", "R_Forearm"),
        ("R_Forearm", "R_Hand"),
    };

    static bool IsFinite(Vector3 v) => float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);

    static Dictionary<string, string> LoadAliases(string path) {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrEmpty(path) || !File.Exists(path)) return map;
        try {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            foreach (var el in doc.RootElement.EnumerateArray()) {
                if (!el.TryGetProperty("ID", out var idP) || !el.TryGetProperty("Name", out var nmP)) continue;
                string id = idP.GetString() ?? "";
                string nm = nmP.GetString() ?? "";
                if (id.StartsWith("c0000_", StringComparison.OrdinalIgnoreCase)) map[id.Substring(6)] = nm;
                else if (!string.IsNullOrEmpty(id)) map[id] = nm;
            }
        } catch { }
        return map;
    }

    static bool IsAdditiveName(string name) {
        if (string.IsNullOrWhiteSpace(name)) return false;
        return name.StartsWith("Add ", StringComparison.OrdinalIgnoreCase)
            || name.StartsWith("Add_", StringComparison.OrdinalIgnoreCase)
            || name.Contains("Additive", StringComparison.OrdinalIgnoreCase);
    }

    static string ResolveRelativePath(string raw, string baseDir, string fallbackDir) {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        if (Path.IsPathRooted(raw)) return raw;
        if (!string.IsNullOrEmpty(baseDir)) {
            string p1 = Path.GetFullPath(Path.Combine(baseDir, raw));
            if (File.Exists(p1) || Directory.Exists(p1)) return p1;
        }
        if (!string.IsNullOrEmpty(fallbackDir)) {
            string p2 = Path.GetFullPath(Path.Combine(fallbackDir, raw));
            if (File.Exists(p2) || Directory.Exists(p2)) return p2;
        }
        return raw;
    }

    public static int ValidateClips(ValidateOptions opt) {
        var sw = Stopwatch.StartNew();
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = maxThreads };

        ClothQaRunner.InitOodle(opt.OodlePath);
        HavokProfile.ResourceFolder = opt.ResFolder;
        var nr = HavokProfile.FromGame("NR");
        var aliases = LoadAliases(opt.AliasesJsonPath);

        string animDir = opt.AnimDir;
        string skelPath = opt.SkeletonArchivePath;

        // Parse target input (dict.json / .anibnd.dcx / .hkx / clipsSpec)
        bool isJson = File.Exists(opt.Target) && opt.Target.EndsWith(".json", StringComparison.OrdinalIgnoreCase);
        bool isArchive = File.Exists(opt.Target) && opt.Target.EndsWith(".anibnd.dcx", StringComparison.OrdinalIgnoreCase);
        bool isHkx = File.Exists(opt.Target) && opt.Target.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase);

        string jsonDir = isJson ? (Path.GetDirectoryName(Path.GetFullPath(opt.Target)) ?? "") : "";
        var dictEntries = new List<(string id, string cn, string en, string archive)>();
        if (isJson) {
            using var jdoc = JsonDocument.Parse(File.ReadAllText(opt.Target));
            var root = jdoc.RootElement;
            if (root.TryGetProperty("anim_dir", out var adEl)) {
                string ad = ResolveRelativePath(adEl.GetString() ?? "", jsonDir, animDir);
                if (Directory.Exists(ad)) animDir = ad;
            }
            if (string.IsNullOrEmpty(skelPath) && root.TryGetProperty("skeleton_archive", out var skEl)) {
                string sk = ResolveRelativePath(skEl.GetString() ?? "", jsonDir, animDir);
                if (File.Exists(sk)) skelPath = sk;
            }
            if (root.TryGetProperty("clips", out var clipsEl)) {
                foreach (var c in clipsEl.EnumerateArray()) {
                    string cid = c.TryGetProperty("id", out var idP) ? (idP.GetString() ?? "") : "";
                    if (string.IsNullOrWhiteSpace(cid)) continue;
                    string cn = c.TryGetProperty("cn_name", out var cnP) ? (cnP.GetString() ?? "") : "";
                    string en = c.TryGetProperty("en_name", out var enP) ? (enP.GetString() ?? "") : "";
                    string arc = c.TryGetProperty("archive", out var aP) ? (aP.GetString() ?? "") : "";
                    if (!string.IsNullOrEmpty(arc)) arc = ResolveRelativePath(arc, jsonDir, animDir);
                    dictEntries.Add((cid, cn, en, arc));
                }
            }
        }

        if (string.IsNullOrEmpty(skelPath)) {
            skelPath = Path.Combine(animDir, "c0000.anibnd.dcx");
        } else if (!Path.IsPathRooted(skelPath)) {
            skelPath = Path.Combine(animDir, skelPath);
        }
        if (!File.Exists(skelPath))
            throw new FileNotFoundException($"Skeleton archive not found: {skelPath}");

        var b0 = BND4.Read(File.ReadAllBytes(skelPath));
        var comp0f = b0.Files.FirstOrDefault(f => f.Name.EndsWith(".compendium", StringComparison.OrdinalIgnoreCase));
        var comp0 = comp0f != null ? HavokFile.ReadCompendium(comp0f.Bytes.ToArray(), nr) : null;
        var srcSkel = ((hkRootLevelContainer)HavokFile.Read(
            b0.Files.First(f => f.Name.Contains("skeleton", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, comp0).Root)
            .m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];

        // Optional partsbnd for Check 5 (cloth_dry_run)
        FLVER2 flv = null;
        hclClothContainer clothContainer = null;
        hkaSkeleton dstSkel = srcSkel;
        var matchedClothDefs = new List<(hclClothData cd, int flvMeshIdx)>();
        int dstPelvisIdx = -1;

        if (!string.IsNullOrEmpty(opt.PartsBndPath)) {
            if (!File.Exists(opt.PartsBndPath))
                throw new FileNotFoundException($"Parts archive not found: {opt.PartsBndPath}");
            var pbnd = BND4.Read(File.ReadAllBytes(opt.PartsBndPath));
            flv = FLVER2.Read(pbnd.Files.First(f => f.Name.EndsWith(".flver", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray());
            var cdoc = HavokFile.Read(pbnd.Files.First(f => f.Name.EndsWith("_c.hkx", StringComparison.OrdinalIgnoreCase)).Bytes.ToArray(), nr, null);
            var croot = (hkRootLevelContainer)cdoc.Root;
            dstSkel = croot.m_namedVariants.Select(v => v.m_variant).OfType<hkaAnimationContainer>().First().m_skeletons[0];
            clothContainer = croot.m_namedVariants.Select(v => v.m_variant).OfType<hclClothContainer>().First();
            for (int ci = 1; ci < clothContainer.m_clothDatas.Count; ci++) {
                var cd = clothContainer.m_clothDatas[ci];
                if (cd.m_bufferDefinitions.Count < 3) continue;
                string b2Name = cd.m_bufferDefinitions[2].m_name;
                for (int m = 0; m < flv.Meshes.Count; m++) {
                    if (flv.Meshes[m].Vertices.Count == cd.m_bufferDefinitions[2].m_numVertices &&
                        flv.Nodes[flv.Meshes[m].NodeIndex].Name.Equals(b2Name, StringComparison.OrdinalIgnoreCase)) {
                        matchedClothDefs.Add((cd, m));
                        break;
                    }
                }
            }
        }

        // Precompute skeleton reference geometry & anatomical pairs
        var srcSkelMap = Enumerable.Range(0, srcSkel.m_bones.Count)
            .ToDictionary(i => srcSkel.m_bones[i].m_name, i => i, StringComparer.OrdinalIgnoreCase);
        var dstSkelMap = Enumerable.Range(0, dstSkel.m_bones.Count)
            .ToDictionary(i => dstSkel.m_bones[i].m_name, i => i, StringComparer.OrdinalIgnoreCase);
        dstPelvisIdx = dstSkelMap.TryGetValue("Pelvis", out int pv) ? pv : 0;

        var existingCoreInSrc = CoreBoneNames.Where(n => srcSkelMap.ContainsKey(n)).ToList();
        var existingCoreDstIdx = CoreBoneNames.Where(n => dstSkelMap.ContainsKey(n)).Select(n => (name: n, idx: dstSkelMap[n])).ToList();

        var dstRefW = ClothQaRunner.ComputeRefWorldPoses(dstSkel);
        var activePairs = new List<(string label, int pIdx, int cIdx, float refLen)>();
        bool hasSpine2 = dstSkelMap.ContainsKey("Spine2");
        foreach (var (pName, cName) in AnatomicalBonePairs) {
            if (pName == "Spine1" && cName == "Neck" && hasSpine2) continue;
            if (!dstSkelMap.TryGetValue(pName, out int pIdx) || !dstSkelMap.TryGetValue(cName, out int cIdx)) continue;
            float rLen = Vector3.Distance(dstRefW[cIdx].Translation, dstRefW[pIdx].Translation);
            if (rLen >= 0.03f) {
                activePairs.Add(($"{pName}->{cName}", pIdx, cIdx, rLen));
            }
        }

        // Collect all ClipJobs
        var jobs = new List<ClipJob>();
        var arcCache = new Dictionary<string, (BND4 bnd, HavokCompendium comp)>(StringComparer.OrdinalIgnoreCase);

        if (isJson) {
            foreach (var (cid, cn, en, arc) in dictEntries) {
                string tok = !string.IsNullOrEmpty(arc)
                    ? (arc.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase) ? $"{arc}:1" : $"{arc}|{cid}:1")
                    : $"{cid}:1";
                try {
                    var (resolvedId, bytes, comp, _, _) = ClothQaRunner.ResolveClipToken(tok, animDir, nr, comp0, arcCache);
                    string finalEn = !string.IsNullOrEmpty(en) ? en : (aliases.TryGetValue(resolvedId, out var a) ? a : "");
                    jobs.Add(new ClipJob {
                        ClipId = resolvedId, CnName = cn, EnName = finalEn,
                        SourceLabel = !string.IsNullOrEmpty(arc) ? Path.GetFileName(arc) : "auto",
                        HkxBytes = bytes, Comp = comp,
                    });
                } catch (Exception ex) {
                    jobs.Add(new ClipJob { ClipId = cid, CnName = cn, EnName = en, SourceLabel = Path.GetFileName(arc), PreError = ex.Message });
                }
            }
        } else if (isArchive) {
            var (bnd, comp) = ClothQaRunner.LoadArchiveCached(opt.Target, nr, comp0, arcCache);
            string srcName = Path.GetFileName(opt.Target);
            foreach (var f in bnd.Files.OrderBy(x => x.Name, StringComparer.OrdinalIgnoreCase)) {
                if (!f.Name.EndsWith(".hkx", StringComparison.OrdinalIgnoreCase)) continue;
                string cid = Path.GetFileNameWithoutExtension(f.Name);
                if (cid.Contains("skeleton", StringComparison.OrdinalIgnoreCase)) continue;
                aliases.TryGetValue(cid, out var en);
                jobs.Add(new ClipJob {
                    ClipId = cid, CnName = en ?? cid, EnName = en ?? "",
                    SourceLabel = srcName, HkxBytes = f.Bytes.ToArray(), Comp = comp,
                });
            }
        } else if (isHkx) {
            string cid = Path.GetFileNameWithoutExtension(opt.Target);
            aliases.TryGetValue(cid, out var en);
            jobs.Add(new ClipJob {
                ClipId = cid, CnName = en ?? cid, EnName = en ?? "",
                SourceLabel = Path.GetFileName(opt.Target), HkxBytes = File.ReadAllBytes(opt.Target), Comp = comp0,
            });
        } else {
            char sep = opt.Target.Contains(';') ? ';' : ',';
            foreach (var rawTok in opt.Target.Split(sep, StringSplitOptions.RemoveEmptyEntries)) {
                try {
                    var (cid, bytes, comp, _, _) = ClothQaRunner.ResolveClipToken(rawTok, animDir, nr, comp0, arcCache);
                    aliases.TryGetValue(cid, out var en);
                    jobs.Add(new ClipJob {
                        ClipId = cid, CnName = en ?? cid, EnName = en ?? "",
                        SourceLabel = rawTok.Trim(), HkxBytes = bytes, Comp = comp,
                    });
                } catch (Exception ex) {
                    jobs.Add(new ClipJob { ClipId = rawTok.Trim(), CnName = "", EnName = "", SourceLabel = rawTok.Trim(), PreError = ex.Message });
                }
            }
        }

        // Decode Havok containers serially (HavokFile.Read uses shared profile/compendium cleanly), then validate in parallel
        var parsedAcs = new (hkaAnimationContainer ac, string err)[jobs.Count];
        for (int i = 0; i < jobs.Count; i++) {
            if (!string.IsNullOrEmpty(jobs[i].PreError)) {
                parsedAcs[i] = (null, jobs[i].PreError);
                continue;
            }
            try {
                var hdoc = HavokFile.Read(jobs[i].HkxBytes, nr, jobs[i].Comp);
                var ac = ((hkRootLevelContainer)hdoc.Root).m_namedVariants
                    .Select(v => v.m_variant).OfType<hkaAnimationContainer>().FirstOrDefault();
                if (ac == null || ac.m_animations.Count == 0 || ac.m_bindings.Count == 0)
                    parsedAcs[i] = (null, "Missing hkaAnimationContainer/animations/bindings");
                else
                    parsedAcs[i] = (ac, null);
            } catch (Exception ex) {
                parsedAcs[i] = (null, $"HKX read error: {ex.Message}");
            }
        }

        var results = new ClipResult[jobs.Count];
        Parallel.For(0, jobs.Count, pOpts, idx => {
            var job = jobs[idx];
            var (ac, parseErr) = parsedAcs[idx];
            var checks = new Dictionary<string, CheckStatus>();
            var fails = new List<string>();
            var res = new ClipResult {
                ClipId = job.ClipId,
                CnName = job.CnName ?? "",
                EnName = job.EnName ?? "",
                Source = job.SourceLabel ?? "",
                Checks = checks,
                FailReasons = fails,
            };

            if (ac == null) {
                checks["blend_hint"] = new CheckStatus { Status = "FAIL", Detail = parseErr };
                checks["bone_coverage"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode failed" };
                checks["bone_length"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode failed" };
                checks["motion_sanity"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode failed" };
                checks["cloth_dry_run"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode failed" };
                fails.Add($"parse: {parseErr}");
                res.Passed = false;
                results[idx] = res;
                return;
            }

            var anim = ac.m_animations[0];
            var bind = ac.m_bindings[0];
            res.BlendHint = bind.m_blendHint.ToString();
            res.DurationSec = (float)Math.Round(anim.m_duration, 4);

            int srcFrames = 0;
            bool supportedType = true;
            if (anim is hkaSplineCompressedAnimation sp) srcFrames = sp.m_numFrames;
            else if (anim is hkaInterleavedUncompressedAnimation uc) srcFrames = uc.m_numberOfTransformTracks > 0 ? uc.m_transforms.Count / uc.m_numberOfTransformTracks : 0;
            else supportedType = false;
            res.SrcFrames = srcFrames;

            // 1. Check blend_hint
            bool hintOk = (bind.m_blendHint == hkaAnimationBinding.BlendHint.NORMAL);
            bool nameAdd = IsAdditiveName(job.EnName);
            if (!supportedType) {
                checks["blend_hint"] = new CheckStatus { Status = "FAIL", Detail = $"Unsupported anim type {anim.GetType().Name}" };
                fails.Add($"blend_hint: unsupported {anim.GetType().Name}");
            } else if (!hintOk) {
                checks["blend_hint"] = new CheckStatus { Status = "FAIL", Detail = $"m_blendHint={bind.m_blendHint} (expected NORMAL)" };
                fails.Add($"blend_hint: {bind.m_blendHint}");
            } else if (nameAdd) {
                checks["blend_hint"] = new CheckStatus { Status = "FAIL", Detail = $"Additive name detected ({job.EnName})" };
                fails.Add($"blend_hint: additive name '{job.EnName}'");
            } else {
                checks["blend_hint"] = new CheckStatus { Status = "PASS", Detail = "NORMAL" };
            }

            // 2. Check core bone coverage
            var coveredBones = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int t = 0; t < bind.m_transformTrackToBoneIndices.Count; t++) {
                int sbi = bind.m_transformTrackToBoneIndices[t];
                if (sbi >= 0 && sbi < srcSkel.m_bones.Count) coveredBones.Add(srcSkel.m_bones[sbi].m_name);
            }
            int covCount = existingCoreInSrc.Count(b => coveredBones.Contains(b));
            double covPct = existingCoreInSrc.Count > 0 ? (100.0 * covCount / existingCoreInSrc.Count) : 100.0;
            res.CoreBoneCoveragePct = Math.Round(covPct, 1);
            if (covPct < 85.0) {
                var missing = existingCoreInSrc.Where(b => !coveredBones.Contains(b)).Take(5);
                string det = $"{covCount}/{existingCoreInSrc.Count} ({covPct:F1}% < 85%, missing: {string.Join(",", missing)})";
                checks["bone_coverage"] = new CheckStatus { Status = "FAIL", Detail = det };
                fails.Add($"bone_coverage: {covPct:F1}%");
            } else {
                checks["bone_coverage"] = new CheckStatus { Status = "PASS", Detail = $"{covCount}/{existingCoreInSrc.Count} ({covPct:F1}%)" };
            }

            if (!supportedType || srcFrames <= 0) {
                checks["bone_length"] = new CheckStatus { Status = "SKIPPED", Detail = "Unsupported or empty anim" };
                checks["motion_sanity"] = new CheckStatus { Status = "FAIL", Detail = $"srcFrames={srcFrames}" };
                checks["cloth_dry_run"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode skipped" };
                fails.Add($"motion_sanity: srcFrames={srcFrames}");
                res.Passed = false;
                results[idx] = res;
                return;
            }

            // Decode to 60Hz world poses (1 loop)
            ClothQaRunner.DecodedClip dec;
            try {
                dec = ClothQaRunner.DecodeAnimContainerToTargetSkeleton(job.ClipId, ac, srcSkel, dstSkel, loops: 1, innerParallelThreads: 1);
            } catch (Exception ex) {
                checks["bone_length"] = new CheckStatus { Status = "FAIL", Detail = ex.Message };
                checks["motion_sanity"] = new CheckStatus { Status = "FAIL", Detail = ex.Message };
                checks["cloth_dry_run"] = new CheckStatus { Status = "SKIPPED", Detail = "Decode failed" };
                fails.Add($"decode: {ex.Message}");
                res.Passed = false;
                results[idx] = res;
                return;
            }
            res.Frames60 = dec.NumFrames;

            // 3. Check anatomical bone length conservation + core scale sanity
            double maxDistortPct = 0.0;
            string worstPair = "";
            double minCoreScale = double.PositiveInfinity, maxCoreScale = 0.0;
            string worstScaleBone = "";
            bool hasNaN = false;

            for (int f = 0; f < dec.NumFrames; f++) {
                var wp = dec.WorldPoses[f];
                foreach (var (bName, bIdx) in existingCoreDstIdx) {
                    var m = wp[bIdx];
                    if (!IsFinite(m.Translation)) { hasNaN = true; break; }
                    float sx = new Vector3(m.M11, m.M12, m.M13).Length();
                    float sy = new Vector3(m.M21, m.M22, m.M23).Length();
                    float sz = new Vector3(m.M31, m.M32, m.M33).Length();
                    float mn = MathF.Min(sx, MathF.Min(sy, sz));
                    float mx = MathF.Max(sx, MathF.Max(sy, sz));
                    if (mn < minCoreScale) { minCoreScale = mn; worstScaleBone = bName; }
                    if (mx > maxCoreScale) { maxCoreScale = mx; worstScaleBone = bName; }
                }
                if (hasNaN) break;
                foreach (var (label, pIdx, cIdx, refLen) in activePairs) {
                    float curLen = Vector3.Distance(wp[cIdx].Translation, wp[pIdx].Translation);
                    double pct = Math.Abs(curLen - refLen) / refLen * 100.0;
                    if (pct > maxDistortPct) {
                        maxDistortPct = pct;
                        worstPair = label;
                    }
                }
            }
            res.MaxBoneLenDistortPct = Math.Round(maxDistortPct, 2);
            res.WorstBonePair = worstPair;

            if (hasNaN) {
                checks["bone_length"] = new CheckStatus { Status = "FAIL", Detail = "NaN/Inf in decoded bone transforms" };
                fails.Add("bone_length: NaN");
            } else if (maxDistortPct > 30.0) {
                checks["bone_length"] = new CheckStatus { Status = "FAIL", Detail = $"maxDistort={maxDistortPct:F1}% > 30% ({worstPair})" };
                fails.Add($"bone_length: {maxDistortPct:F1}% ({worstPair})");
            } else if (minCoreScale < 0.50 || maxCoreScale > 1.80) {
                checks["bone_length"] = new CheckStatus { Status = "FAIL", Detail = $"abnormal core scale [{minCoreScale:F2}, {maxCoreScale:F2}] ({worstScaleBone})" };
                fails.Add($"bone_length: scale [{minCoreScale:F2},{maxCoreScale:F2}]");
            } else {
                checks["bone_length"] = new CheckStatus { Status = "PASS", Detail = $"maxDistort={maxDistortPct:F1}% ({worstPair}), scale=[{minCoreScale:F2},{maxCoreScale:F2}]" };
            }

            // 4. Check motion sanity (duration, frames, pelvis teleport, ground/sky bounds)
            double maxLocalJump = 0.0, maxRootStep = 0.0;
            double minPelvisY = double.PositiveInfinity, maxPelvisY = double.NegativeInfinity;
            Vector3 prevLocalP = Vector3.Zero;
            Vector3 prevRootP = Vector3.Zero;
            for (int f = 0; f < dec.NumFrames; f++) {
                var invR = Matrix4x4.CreateTranslation(-dec.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dec.RootYaws[f]);
                var lp = Vector3.Transform(dec.WorldPoses[f][dstPelvisIdx].Translation, invR);
                if (!IsFinite(lp)) { hasNaN = true; break; }
                if (lp.Y < minPelvisY) minPelvisY = lp.Y;
                if (lp.Y > maxPelvisY) maxPelvisY = lp.Y;
                if (f > 0) {
                    double lj = Vector3.Distance(lp, prevLocalP);
                    if (lj > maxLocalJump) maxLocalJump = lj;
                    double rs = Vector3.Distance(dec.RootOffsets[f], prevRootP);
                    if (rs > maxRootStep) maxRootStep = rs;
                }
                prevLocalP = lp;
                prevRootP = dec.RootOffsets[f];
            }
            res.MaxLocalPelvisJumpM = Math.Round(maxLocalJump, 4);
            res.MaxRootStepM = Math.Round(maxRootStep, 4);
            res.MinPelvisY = double.IsFinite(minPelvisY) ? Math.Round(minPelvisY, 3) : 0.0;
            res.MaxPelvisY = double.IsFinite(maxPelvisY) ? Math.Round(maxPelvisY, 3) : 0.0;

            var mIssues = new List<string>();
            if (hasNaN) mIssues.Add("NaN");
            if (srcFrames <= 2) mIssues.Add($"static srcFrames={srcFrames}");
            if (anim.m_duration < 0.08f || anim.m_duration > 60.0f) mIssues.Add($"dur={anim.m_duration:F2}s");
            if (maxLocalJump > 0.65) mIssues.Add($"pelvisJump={maxLocalJump:F2}m/f");
            if (maxRootStep > 1.00) mIssues.Add($"rootStep={maxRootStep:F2}m/f");
            if (minPelvisY < -1.5 || maxPelvisY > 4.5) mIssues.Add($"pelvisY=[{minPelvisY:F2},{maxPelvisY:F2}]");

            if (mIssues.Count > 0) {
                checks["motion_sanity"] = new CheckStatus { Status = "FAIL", Detail = string.Join("; ", mIssues) };
                fails.Add($"motion_sanity: {string.Join("; ", mIssues)}");
            } else {
                checks["motion_sanity"] = new CheckStatus { Status = "PASS", Detail = $"dur={anim.m_duration:F2}s srcF={srcFrames} jump={maxLocalJump:F3}m/f y=[{minPelvisY:F2},{maxPelvisY:F2}]" };
            }

            // 5. Optional Check 5: authored cloth dry-run (0 NaN / no explosion)
            if (matchedClothDefs.Count == 0) {
                checks["cloth_dry_run"] = new CheckStatus { Status = "SKIPPED", Detail = "No --parts specified" };
            } else if (!hintOk || hasNaN) {
                checks["cloth_dry_run"] = new CheckStatus { Status = "SKIPPED", Detail = "Skipped due to prior skeleton failure" };
            } else {
                bool clothNaN = false;
                double maxClothStep = 0.0, maxClothRad = 0.0;
                string worstCloth = "";
                foreach (var (cd, mi) in matchedClothDefs) {
                    var rt = new ClothQaRunner.ClothSimRuntime(cd, mi, flv.Meshes[mi]);
                    rt.ApplyOverrides(null, dstPelvisIdx);
                    rt.ResetToPose(dec.WorldPoses[0]);
                    for (int s = 0; s < 30; s++) rt.Step(dec.WorldPoses[0], 1f / 60f, updateDisplay: false);
                    var prevP = new Vector3[rt.NumP];
                    for (int f = 0; f < dec.NumFrames; f++) {
                        rt.Step(dec.WorldPoses[f], 1f / 60f, updateDisplay: false);
                        var pelW = dec.WorldPoses[f][dstPelvisIdx].Translation;
                        for (int p = 0; p < rt.NumP; p++) {
                            var cur = rt.Pos[p];
                            if (!IsFinite(cur)) { clothNaN = true; worstCloth = rt.Name; break; }
                            double rDist = Vector3.Distance(cur, pelW);
                            if (rDist > maxClothRad) { maxClothRad = rDist; worstCloth = rt.Name; }
                            if (f > 0) {
                                double st = Vector3.Distance(cur, prevP[p]);
                                if (st > maxClothStep) { maxClothStep = st; if (st > 1.5) worstCloth = rt.Name; }
                            }
                            prevP[p] = cur;
                        }
                        if (clothNaN) break;
                    }
                    if (clothNaN) break;
                }
                res.MaxClothStepM = Math.Round(maxClothStep, 3);
                res.MaxClothRadiusM = Math.Round(maxClothRad, 3);
                if (clothNaN || maxClothRad > 3.5 || maxClothStep > 1.5) {
                    string det = clothNaN
                        ? $"NaN in {worstCloth}"
                        : $"blowup in {worstCloth} (maxRad={maxClothRad:F2}m, maxStep={maxClothStep:F2}m/f)";
                    checks["cloth_dry_run"] = new CheckStatus { Status = "FAIL", Detail = det };
                    fails.Add($"cloth_dry_run: {det}");
                } else {
                    checks["cloth_dry_run"] = new CheckStatus { Status = "PASS", Detail = $"{matchedClothDefs.Count} cloths OK (maxRad={maxClothRad:F2}m, maxStep={maxClothStep:F2}m/f)" };
                }
            }

            res.Passed = (fails.Count == 0);
            results[idx] = res;
        });

        sw.Stop();
        int passed = results.Count(r => r.Passed);
        int failed = results.Length - passed;

        Console.WriteLine($"=== VALIDATE_CLIPS SUMMARY ({passed}/{results.Length} PASS, {failed} FAIL, {sw.ElapsedMilliseconds}ms, threads={maxThreads}) ===");
        foreach (var r in results) {
            string tag = r.Passed ? "PASS" : "FAIL";
            string label = !string.IsNullOrEmpty(r.CnName) ? $"{r.ClipId} ({r.CnName})" : r.ClipId;
            if (r.Passed) {
                Console.WriteLine($"  [{tag}] {label,-42} dur={r.DurationSec:F2}s cov={r.CoreBoneCoveragePct:F0}% lenDist={r.MaxBoneLenDistortPct:F1}% jump={r.MaxLocalPelvisJumpM:F3}m clothRad={r.MaxClothRadiusM:F2}m");
            } else {
                Console.WriteLine($"  [{tag}] {label,-42} REASONS: {string.Join(" | ", r.FailReasons)}");
            }
        }

        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string outFull = Path.GetFullPath(opt.OutJsonPath);
            Directory.CreateDirectory(Path.GetDirectoryName(outFull) ?? ".");
            var payload = new {
                validatorVersion = 1,
                target = opt.Target,
                partsTested = opt.PartsBndPath ?? "",
                total = results.Length,
                passed,
                failed,
                elapsedMs = sw.ElapsedMilliseconds,
                results,
            };
            File.WriteAllText(outFull, JsonSerializer.Serialize(payload, new JsonSerializerOptions {
                WriteIndented = true,
                Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            }));
            Console.WriteLine($"WROTE_VALIDATE_REPORT: {outFull}");
        }

        Console.WriteLine($"VALIDATE_CLIPS_DONE: passed={passed} failed={failed} total={results.Length} elapsedMs={sw.ElapsedMilliseconds}");
        return failed == 0 ? 0 : 2;
    }
}
// [Gemini-Web]
