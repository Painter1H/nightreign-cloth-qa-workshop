using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;

internal static class Program {
    static string GetEnvPath(string name) => (Environment.GetEnvironmentVariable(name) ?? "").Trim().Trim('"');

    static IEnumerable<string> ProbeSteamGameDirs() {
        var envGame = GetEnvPath("NIGHTREIGN_GAME_DIR");
        if (!string.IsNullOrEmpty(envGame)) yield return envGame;
        foreach (char drv in new[] { 'C', 'D', 'E', 'F', 'G', 'H' }) {
            yield return $@"{drv}:\Program Files (x86)\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game";
            yield return $@"{drv}:\Program Files\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game";
            yield return $@"{drv}:\SteamLibrary\steamapps\common\ELDEN RING NIGHTREIGN\Game";
            yield return $@"{drv}:\Steam\steamapps\common\ELDEN RING NIGHTREIGN\Game";
        }
    }

    static int Main(string[] args) {
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        var probeList = new List<string>();
        string smithboxDir = GetEnvPath("SMITHBOX_DIR");
        for (int i = 0; i < args.Length - 1; i++) {
            if (args[i] == "--smithbox" && !string.IsNullOrWhiteSpace(args[i + 1])) {
                smithboxDir = args[i + 1].Trim().Trim('"');
            } else if (args[i] == "--libs-dir" && !string.IsNullOrWhiteSpace(args[i + 1])) {
                foreach (var p in args[i + 1].Split(';', StringSplitOptions.RemoveEmptyEntries)) {
                    var trimmed = p.Trim().Trim('"');
                    if (!string.IsNullOrEmpty(trimmed)) probeList.Add(trimmed);
                }
            }
        }
        if (!string.IsNullOrEmpty(smithboxDir)) {
            probeList.Add(Path.Combine(smithboxDir, "Libs"));
            probeList.Add(smithboxDir);
        }
        probeList.Add(Path.Combine(AppContext.BaseDirectory, "libs"));
        probeList.Add(AppContext.BaseDirectory);

        AssemblyLoadContext.Default.Resolving += (ctx, asmName) => {
            foreach (var dir in probeList) {
                if (string.IsNullOrEmpty(dir)) continue;
                string cand = Path.Combine(dir, asmName.Name + ".dll");
                if (File.Exists(cand)) {
                    return ctx.LoadFromAssemblyPath(cand);
                }
            }
            return null;
        };
        try {
            return RunCli(args, smithboxDir);
        } catch (Exception ex) {
            Console.Error.WriteLine($"[ClothQaRunner ERROR] {ex.GetType().Name}: {ex.Message}");
            if (Environment.GetEnvironmentVariable("CLOTH_QA_DEBUG") == "1")
                Console.Error.WriteLine(ex.StackTrace);
            return 1;
        }
    }

    static string PickFirstExistingFile(IEnumerable<string> candidates) {
        string last = "";
        foreach (var c in candidates) {
            if (string.IsNullOrEmpty(c)) continue;
            last = c;
            if (File.Exists(c)) return c;
        }
        return last;
    }

    static string PickFirstResFolder(string smithboxDir, string libsArg) {
        string localRes = Path.Combine(AppContext.BaseDirectory, "res");
        if (File.Exists(Path.Combine(localRes, "HavokTypeRegistry20180100_NR.xml"))) return localRes;
        if (!string.IsNullOrEmpty(smithboxDir)) {
            string sbRes = Path.Combine(smithboxDir, "Res");
            if (File.Exists(Path.Combine(sbRes, "HavokTypeRegistry20180100_NR.xml"))) return sbRes;
        }
        if (!string.IsNullOrEmpty(libsArg)) {
            foreach (var p in libsArg.Split(';', StringSplitOptions.RemoveEmptyEntries)) {
                var parent = Path.GetDirectoryName(p.Trim().TrimEnd('\\', '/'));
                if (!string.IsNullOrEmpty(parent)) {
                    string cand = Path.Combine(parent, "Res");
                    if (File.Exists(Path.Combine(cand, "HavokTypeRegistry20180100_NR.xml"))) return cand;
                }
            }
        }
        return localRes;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static int RunCli(string[] args, string smithboxDir) {
        if (args.Length == 0 || Array.Exists(args, a => a is "-h" or "--help")) {
            PrintHelp();
            return 0;
        }
        if (Array.Exists(args, a => a == "--check-opencl")) {
            return ClothQaGpuBatch.RunCheckOpenCl();
        }

        string libsArgForInfer = "";
        for (int i = 0; i < args.Length - 1; i++) {
            if (args[i] == "--libs-dir") libsArgForInfer = args[i + 1];
        }

        string resFolder = PickFirstResFolder(smithboxDir, libsArgForInfer);
        var oodleCands = new List<string> {
            Path.Combine(AppContext.BaseDirectory, "oo2core_9_win64.dll"),
            Path.Combine(AppContext.BaseDirectory, "libs", "oo2core_9_win64.dll"),
        };
        foreach (var gd in ProbeSteamGameDirs())
            oodleCands.Add(Path.Combine(gd, "oo2core_9_win64.dll"));
        string oodlePath = PickFirstExistingFile(oodleCands);

        var aliasCands = new List<string> {
            Path.Combine(AppContext.BaseDirectory, "res", "Animations.json"),
        };
        if (!string.IsNullOrEmpty(smithboxDir))
            aliasCands.Add(Path.Combine(smithboxDir, "Assets", "Aliases", "NR", "Animations.json"));
        string aliasesPath = PickFirstExistingFile(aliasCands);

        string animDir = GetEnvPath("CLOTH_QA_ANIM_DIR");
        if (string.IsNullOrEmpty(animDir)) {
            string siblingAnims = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "nr_c0000_anims"));
            if (Directory.Exists(siblingAnims)) animDir = siblingAnims;
        }
        string partsPath = "";
        string outDir = "";
        string clipsSpec = "a000_020000:2,a000_023200:3,a000_027000:1,a000_050020:1";
        bool clipsExplicit = false;
        string examSpec = "";
        string skelPath = "";
        bool exportTelemetry = true;
        bool skipStatic = false;
        int maxThreads = 0;
        HashSet<string> clothFilter = null;
        var ov = new ClothQaRunner.ClothOverrides();

        // Scan mode
        string scanTarget = "";
        string scanOutJson = "";
        string scanCategory = "";
        bool scanFastNamesOnly = false;

        // Radar v2 mode (inline after simulation OR standalone --radar-dir)
        bool runRadar = false;
        string radarDir = "";
        string staticCacheDir = "";
        bool radarClothCloth = true;
        bool radarRootExempt = true;
        bool radarLegacyJson = false;

        // Validate clips mode (--validate-clips)
        string validateTarget = "";

        // Batch eval mode (--batch-eval <candidates.json|->)
        string batchEvalTarget = "";
        string exportBaseDir = "";
        int radarStride = 1;
        string fullClipsSpec = "";
        int fullRadarStride = 1;

        // GPU Stage-1/2/3 OpenCL flags
        bool runGpuBench = false;
        bool runGpuRadarBench = false;
        bool runGpuRecallBench = false;
        string gpuBatchEvalTarget = "";
        int gpuParityCount = 16;
        int gpuRecallCount = 96;
        int gpuLocalWorkSize = 128;
        int gpuChunkCands = 32;
        int gpuMaxParticles = ClothQaGpuBatch.DefaultMaxGpuParticles;
        bool gpuStrictOrder = false;
        bool gpuVisEnable = false;
        string gpuVisPreset = "RELEASE_FULL";
        int gpuVisFrameStride = 2;
        int gpuStage1VisCams = 0;
        string gpuBenchSizes = "16,32,256,512";

        // Safe writeback mode (--apply-params <params.json|candidates.json>)
        string applyParamsPath = "";
        string outPartsPath = "";
        string championSel = "";
        bool syncLoVariant = false;
        string verifyClipsSpec = "a000_020300:1,a000_026260:1";

        // Read-only animation archive extraction mode (--extract-anims)
        bool extractAnimsMode = false;
        string gameDir = GetEnvPath("NIGHTREIGN_GAME_DIR");

        // <1s static structure pre-flight audit (--audit-structure)
        bool auditStructureMode = false;

        string NextVal(ref int i, string flag) {
            if (i + 1 >= args.Length) throw new ArgumentException($"Missing value after {flag}");
            return args[++i];
        }
        static bool ParseBool01(string v) => v is "1" or "true" or "True" or "TRUE" or "on" or "yes";
        static float ParseFloat(string v) => float.Parse(v, CultureInfo.InvariantCulture);

        for (int i = 0; i < args.Length; i++) {
            string a = args[i];
            switch (a) {
                case "--parts": partsPath = NextVal(ref i, a); break;
                case "--out": outDir = NextVal(ref i, a); break;
                case "--anim-dir": animDir = NextVal(ref i, a); break;
                case "--clips": clipsSpec = NextVal(ref i, a); clipsExplicit = true; break;
                case "--exam": examSpec = NextVal(ref i, a); break;
                case "--skel": skelPath = NextVal(ref i, a); break;
                case "--res": resFolder = NextVal(ref i, a); break;
                case "--oodle": oodlePath = NextVal(ref i, a); break;
                case "--smithbox": _ = NextVal(ref i, a); break; // Already handled in Main assembly resolver
                case "--libs-dir": _ = NextVal(ref i, a); break; // Already handled in Main assembly resolver
                case "--no-telemetry": exportTelemetry = false; break;
                case "--skip-static": skipStatic = true; break;
                case "--threads": maxThreads = Math.Max(1, int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture)); break;
                case "--cloth": {
                    clothFilter ??= new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    foreach (var n in NextVal(ref i, a).Split(',', StringSplitOptions.RemoveEmptyEntries))
                        clothFilter.Add(n.Trim());
                    break;
                }
                case "--tm-enable": ov.TmEnable = ParseBool01(NextVal(ref i, a)); break;
                case "--tm-blend": ov.TmBlend = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-min-speed": ov.TmMinSpeed = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-max-speed": ov.TmMaxSpeed = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-min-blend": ov.TmMinBlend = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-max-blend": ov.TmMaxBlend = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-rot-enable": ov.TmRotEnable = ParseBool01(NextVal(ref i, a)); break;
                case "--tm-rot-min-speed": ov.TmRotMinSpeed = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-rot-max-speed": ov.TmRotMaxSpeed = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-rot-min-blend": ov.TmRotMinBlend = ParseFloat(NextVal(ref i, a)); break;
                case "--tm-rot-max-blend": ov.TmRotMaxBlend = ParseFloat(NextVal(ref i, a)); break;
                case "--gravity-scale": ov.GravityScale = ParseFloat(NextVal(ref i, a)); break;
                case "--air-drag": ov.AirDrag = ParseFloat(NextVal(ref i, a)); break;
                case "--damping": ov.Damping = ParseFloat(NextVal(ref i, a)); break;
                case "--colliders-enable": ov.CollidersEnable = ParseBool01(NextVal(ref i, a)); break;
                case "--lr-enable": ov.LocalRangeEnable = ParseBool01(NextVal(ref i, a)); break;
                case "--substeps": ov.SubSteps = int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture); break;
                case "--stretch-scale": ov.StretchScale = ParseFloat(NextVal(ref i, a)); break;
                case "--bend-scale": ov.BendScale = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-scale": ov.LocalRangeScale = ParseFloat(NextVal(ref i, a)); break;
                // v3.7 orthogonal fine-tuning CLI flags [Antigravity]
                case "--vert-stiff-scale": ov.VertStiffScale = ParseFloat(NextVal(ref i, a)); break;
                case "--ring-stiff-scale": ov.RingStiffScale = ParseFloat(NextVal(ref i, a)); break;
                case "--tether-stiff-scale": ov.TetherStiffScale = ParseFloat(NextVal(ref i, a)); break;
                case "--comp-len-scale": ov.CompLenScale = ParseFloat(NextVal(ref i, a)); break;
                case "--bend-vert-scale": ov.BendVertScale = ParseFloat(NextVal(ref i, a)); break;
                case "--bend-horiz-scale": ov.BendHorizScale = ParseFloat(NextVal(ref i, a)); break;
                case "--rest-curv-scale": ov.RestCurvScale = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-depth-slope": ov.LrDepthSlope = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-front-scale": ov.LrMaxdFrontScale = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-side-scale": ov.LrMaxdSideScale = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-back-scale": ov.LrMaxdBackScale = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-minn-delta-mm": ov.LrMinNDeltaMm = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-maxn-delta-mm": ov.LrMaxNDeltaMm = ParseFloat(NextVal(ref i, a)); break;
                case "--lr-stiff-scale": ov.LrStiffScale = ParseFloat(NextVal(ref i, a)); break;
                case "--particle-radius-delta-mm": ov.ParticleRadiusDeltaMm = ParseFloat(NextVal(ref i, a)); break;
                case "--friction-scale": ov.FrictionScale = ParseFloat(NextVal(ref i, a)); break;
                case "--collider-patches": ov.ColliderPatches = ClothQaRunner.ParseColliderPatchesArg(NextVal(ref i, a)); break;

                case "--batch-eval": batchEvalTarget = NextVal(ref i, a); break;
                case "--export-base-dir": exportBaseDir = NextVal(ref i, a); break;
                case "--radar-stride": radarStride = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 1, 4); break;
                case "--full-clips": fullClipsSpec = NextVal(ref i, a); break;
                case "--full-radar-stride": fullRadarStride = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 1, 4); break;

                case "--gpu-bench": runGpuBench = true; break;
                case "--gpu-radar-bench": runGpuRadarBench = true; break;
                case "--gpu-recall-bench": runGpuRecallBench = true; break;
                case "--gpu-batch-eval": gpuBatchEvalTarget = NextVal(ref i, a); break;
                case "--gpu-cands": gpuRecallCount = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 16, 256); break;
                case "--gpu-strict": gpuStrictOrder = true; break;
                case "--vis-enable": gpuVisEnable = true; break;
                case "--vis-preset": gpuVisPreset = NextVal(ref i, a); break;
                case "--vis-frame-stride": gpuVisFrameStride = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 1, 4); break;
                case "--stage1-vis-cams": gpuStage1VisCams = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 0, 14); break;
                case "--gpu-parity": gpuParityCount = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 1, 64); break;
                case "--gpu-lws": gpuLocalWorkSize = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 32, 256); break;
                case "--gpu-chunk": gpuChunkCands = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 1, 512); break;
                case "--gpu-sizes": gpuBenchSizes = NextVal(ref i, a); break;
                case "--gpu-max-particles": gpuMaxParticles = Math.Clamp(int.Parse(NextVal(ref i, a), CultureInfo.InvariantCulture), 64, 4096); break;

                case "--apply-params": applyParamsPath = NextVal(ref i, a); break;
                case "--out-parts": outPartsPath = NextVal(ref i, a); break;
                case "--champion": championSel = NextVal(ref i, a); break;
                case "--sync-lo": syncLoVariant = true; break;
                case "--verify-clips": verifyClipsSpec = NextVal(ref i, a); break;

                case "--scan-anibnd": scanTarget = NextVal(ref i, a); break;
                case "--out-json": scanOutJson = NextVal(ref i, a); break;
                case "--aliases": aliasesPath = NextVal(ref i, a); break;
                case "--category-name": scanCategory = NextVal(ref i, a); break;
                case "--scan-names-only": scanFastNamesOnly = true; break;

                case "--radar": runRadar = true; break;
                case "--radar-dir": radarDir = NextVal(ref i, a); break;
                case "--static-cache-dir": staticCacheDir = NextVal(ref i, a); break;
                case "--radar-no-cloth-cloth": radarClothCloth = false; break;
                case "--radar-no-root-exempt": radarRootExempt = false; break;
                case "--radar-legacy-json": radarLegacyJson = true; break;

                case "--validate-clips": validateTarget = NextVal(ref i, a); break;
                case "--extract-anims": extractAnimsMode = true; break;
                case "--game-dir": gameDir = NextVal(ref i, a); break;
                case "--audit-structure": auditStructureMode = true; break;
                default:
                    throw new ArgumentException($"Unknown argument: {a}");
            }
        }

        if (extractAnimsMode) {
            return ClothQaAnimExtractor.Run(gameDir, smithboxDir, outDir, oodlePath);
        }

        if (auditStructureMode) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --audit-structure mode.");
            return ClothQaStructureAudit.RunCliAudit(
                partsPath, resFolder, oodlePath, clothFilter, scanOutJson,
                animDir: animDir,
                clipsSpec: clipsExplicit ? clipsSpec : "",
                examSpec: examSpec,
                skelPath: skelPath,
                maxThreads: maxThreads);
        }

        if (!string.IsNullOrEmpty(applyParamsPath)) {
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            int applyRc = ClothQaHkxWriter.Run(new ClothQaHkxWriter.ApplyOptions {
                SourcePartsPath = partsPath,
                OutPartsPath = outPartsPath,
                ParamsJsonPath = applyParamsPath,
                TargetClothName = singleCloth,
                ChampionSelector = championSel,
                SyncLoVariant = syncLoVariant,
                VerifyClipsSpec = verifyClipsSpec,
                AnimDir = animDir,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                OutReportJsonPath = scanOutJson,
            });
            // v3.8.1: Post-sync LO texture _l suffix audit without touching frozen ClothQaHkxWriter.cs [Antigravity]
            if (applyRc == 0 && syncLoVariant && !string.IsNullOrWhiteSpace(outPartsPath)) {
                try {
                    var loAud = ClothQaStructureAudit.AuditLoTextureSuffix(outPartsPath, oodlePath);
                    if (!string.IsNullOrWhiteSpace(scanOutJson) && File.Exists(scanOutJson)) {
                        var rootNode = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(scanOutJson)) as System.Text.Json.Nodes.JsonObject;
                        if (rootNode != null) {
                            rootNode["lo_texture_audit"] = System.Text.Json.JsonSerializer.SerializeToNode(loAud);
                            var jsonText = rootNode.ToJsonString(new System.Text.Json.JsonSerializerOptions {
                                WriteIndented = true,
                                Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
                            });
                            string tmpJson = scanOutJson + ".tmp." + Environment.ProcessId;
                            File.WriteAllText(tmpJson, jsonText, new System.Text.UTF8Encoding(false));
                            File.Move(tmpJson, scanOutJson, overwrite: true);
                        }
                    }
                    if (loAud.Status != "PASS") {
                        var prevColor = Console.ForegroundColor;
                        try {
                            if (!Console.IsOutputRedirected)
                                Console.ForegroundColor = loAud.Status == "CRITICAL" ? ConsoleColor.Red : ConsoleColor.Yellow;
                            Console.WriteLine($"LO_TEXTURE_AUDIT_{loAud.Status}: {loAud.SummaryCn}");
                        } finally {
                            if (!Console.IsOutputRedirected) Console.ForegroundColor = prevColor;
                        }
                    } else {
                        Console.WriteLine($"LO_TEXTURE_AUDIT_PASS: {loAud.SummaryCn}");
                    }
                } catch (Exception loEx) {
                    Console.Error.WriteLine($"LO_TEXTURE_AUDIT_ERROR: {loEx.Message}");
                }
            }
            return applyRc;
        }

        if (runGpuBench) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --gpu-bench mode.");
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            var sizeList = new List<int>();
            foreach (var sTok in gpuBenchSizes.Split(',', StringSplitOptions.RemoveEmptyEntries)) {
                if (int.TryParse(sTok.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int bn) && bn > 0)
                    sizeList.Add(bn);
            }
            if (sizeList.Count == 0) sizeList.AddRange(new[] { 16, 32, 256, 512 });
            return ClothQaGpuBatch.RunBench(new ClothQaGpuBatch.GpuBenchOptions {
                PartsBndPath = partsPath,
                AnimDir = animDir,
                ClipsSpec = clipsSpec,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                TargetClothName = singleCloth,
                OutJsonPath = scanOutJson,
                ParityCount = gpuParityCount,
                BenchBatchSizes = sizeList.ToArray(),
                LocalWorkSize = gpuLocalWorkSize,
                MaxGpuParticles = gpuMaxParticles,
                MaxThreads = maxThreads,
            });
        }

        if (runGpuRadarBench) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --gpu-radar-bench mode.");
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            var sizeList = new List<int>();
            foreach (var sTok in gpuBenchSizes.Split(',', StringSplitOptions.RemoveEmptyEntries)) {
                if (int.TryParse(sTok.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int bn) && bn > 0)
                    sizeList.Add(bn);
            }
            if (sizeList.Count == 0) sizeList.AddRange(new[] { 16, 32, 64, 256 });
            return ClothQaGpuRadar.RunRadarBench(new ClothQaGpuRadar.GpuRadarBenchOptions {
                PartsBndPath = partsPath,
                AnimDir = animDir,
                ClipsSpec = clipsSpec,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                TargetClothName = singleCloth,
                OutJsonPath = scanOutJson,
                ParityCount = gpuParityCount,
                RadarStride = radarStride,
                LocalWorkSize = gpuLocalWorkSize,
                ChunkCands = gpuChunkCands,
                BenchBatchSizes = sizeList.ToArray(),
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                MaxThreads = maxThreads,
            });
        }

        if (runGpuRecallBench) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --gpu-recall-bench mode.");
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            return ClothQaGpuPipeline.RunRecallBench(new ClothQaGpuPipeline.GpuRecallBenchOptions {
                PartsBndPath = partsPath,
                AnimDir = animDir,
                ClipsSpec = clipsSpec,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                TargetClothName = singleCloth,
                OutJsonPath = scanOutJson,
                CandidateCount = gpuRecallCount,
                RadarStride = radarStride,
                LocalWorkSize = gpuLocalWorkSize,
                ChunkCands = gpuChunkCands,
                MaxGpuParticles = gpuMaxParticles,
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                MaxThreads = maxThreads,
            });
        }

        if (!string.IsNullOrEmpty(gpuBatchEvalTarget)) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --gpu-batch-eval mode.");
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            return ClothQaGpuPipeline.RunGpuBatchEval(new ClothQaGpuPipeline.GpuBatchEvalOptions {
                PartsBndPath = partsPath,
                AnimDir = animDir,
                ClipsSpec = clipsSpec,
                FullClipsSpec = fullClipsSpec,
                FullRadarStride = fullRadarStride,
                ExportBaseDir = exportBaseDir,
                VisEnable = gpuVisEnable,
                VisPreset = gpuVisPreset,
                VisFrameStride = gpuVisFrameStride,
                Stage1VisCams = gpuStage1VisCams,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                TargetClothName = singleCloth,
                BatchInputPath = gpuBatchEvalTarget,
                OutJsonPath = scanOutJson,
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                RadarStride = radarStride,
                LocalWorkSize = gpuLocalWorkSize,
                ChunkCands = gpuChunkCands,
                MaxGpuParticles = gpuMaxParticles,
                UseStrictOrder = gpuStrictOrder,
                MaxThreads = maxThreads,
            });
        }

        if (!string.IsNullOrEmpty(batchEvalTarget)) {
            if (string.IsNullOrEmpty(partsPath))
                throw new ArgumentException("--parts is required for --batch-eval mode.");
            string singleCloth = (clothFilter != null && clothFilter.Count > 0) ? System.Linq.Enumerable.First(clothFilter) : "";
            return ClothQaBatchEval.Run(new ClothQaBatchEval.BatchEvalOptions {
                PartsBndPath = partsPath,
                AnimDir = animDir,
                ClipsSpec = clipsSpec,
                SkeletonArchivePath = skelPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                TargetClothName = singleCloth,
                BatchInputPath = batchEvalTarget,
                OutJsonPath = scanOutJson,
                ExportBaseDir = exportBaseDir,
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                RadarStride = radarStride,
                MaxThreads = maxThreads,
            });
        }

        if (!string.IsNullOrEmpty(validateTarget)) {
            return ClothQaValidator.ValidateClips(new ClothQaValidator.ValidateOptions {
                Target = validateTarget,
                AnimDir = animDir,
                SkeletonArchivePath = skelPath,
                PartsBndPath = partsPath,
                AliasesJsonPath = aliasesPath,
                ResFolder = resFolder,
                OodlePath = oodlePath,
                OutJsonPath = scanOutJson,
                MaxThreads = maxThreads,
            });
        }

        if (!string.IsNullOrEmpty(radarDir)) {
            ClothQaRadar.RunFromDir(radarDir, new ClothQaRadar.RadarOptions {
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                StaticCacheDir = staticCacheDir,
                MaxThreads = maxThreads,
                WriteLegacyHitVisJson = radarLegacyJson,
            });
            return 0;
        }

        if (!string.IsNullOrEmpty(scanTarget)) {
            if (string.IsNullOrEmpty(scanOutJson)) {
                string stem = Path.GetFileNameWithoutExtension(scanTarget);
                if (stem.EndsWith(".anibnd", StringComparison.OrdinalIgnoreCase))
                    stem = Path.GetFileNameWithoutExtension(stem);
                scanOutJson = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(scanTarget)) ?? ".", stem + "_dict.json");
            }
            if (string.IsNullOrEmpty(skelPath)) {
                string defSkel = Path.Combine(animDir, "c0000.anibnd.dcx");
                if (File.Exists(defSkel)) skelPath = defSkel;
            }
            ClothQaRunner.ScanAnibndToJson(scanTarget, scanOutJson, resFolder, oodlePath, aliasesPath, skelPath, scanCategory, probeHeaders: !scanFastNamesOnly);
            return 0;
        }

        if (string.IsNullOrEmpty(partsPath) || string.IsNullOrEmpty(outDir)) {
            throw new ArgumentException("Both --parts and --out are required for simulation mode.");
        }

        Action<ClothQaRunner.PostSimContext> postSimHook = null;
        if (runRadar) {
            var ropt = new ClothQaRadar.RadarOptions {
                EnableClothCloth = radarClothCloth,
                EnableRootExempt = radarRootExempt,
                StaticCacheDir = staticCacheDir,
                MaxThreads = maxThreads,
                WriteLegacyHitVisJson = radarLegacyJson,
            };
            postSimHook = ctx => ClothQaRadar.RunFromMemory(ctx, ropt);
        }

        ClothQaRunner.RunWithOptions(new ClothQaRunner.RunOptions {
            PartsBndPath = partsPath,
            AnimDir = animDir,
            OutDir = outDir,
            ResFolder = resFolder,
            OodlePath = oodlePath,
            ClipsSpec = clipsSpec,
            SkeletonArchivePath = skelPath,
            ExportTelemetry = exportTelemetry,
            ClothFilter = clothFilter,
            SkipStatic = skipStatic,
            Overrides = ov.HasAny() ? ov : null,
            MaxThreads = maxThreads,
            PostSimHook = postSimHook,
        });
        return 0;
    }

    static void PrintHelp() {
        Console.WriteLine(
@"ClothQaRunner.exe (Havok 2018.1.0 Exact Cloth QA Engine v3)

Simulation mode:
  ClothQaRunner.exe --parts <bd_m_XXXX.partsbnd.dcx> --out <outDir> [options]
    --clips <spec>          Clips list: ""a000_020000:2,c0000_a9x.anibnd.dcx|a906_560000:1""
    --anim-dir <dir>        Base animation archive folder
    --skel <anibnd.dcx>     Optional custom skeleton archive (default: <anim-dir>\c0000.anibnd.dcx)
    --cloth <name1,name2>   Simulate only specified cloth domain(s)
    --skip-static           Skip skinning/writing static body meshes (fast single-domain refresh)
    --no-telemetry          Disable telemetry export
    --tm-enable <0|1>       Override TransferMotion on/off
    --tm-blend <0..1>       Override constant translation blend (shorthand)
    --tm-min-speed <m/s>    Override translation min speed threshold
    --tm-max-speed <m/s>    Override translation max speed threshold
    --tm-min-blend <0..1>   Override translation blend at/below min speed
    --tm-max-blend <0..1>   Override translation blend at/above max speed
    --tm-rot-enable <0|1>   Override rotational TransferMotion on/off
    --tm-rot-min-speed <d/s> Override rotation min angular speed (deg/s)
    --tm-rot-max-speed <d/s> Override rotation max angular speed (deg/s)
    --tm-rot-min-blend <0..1> Override rotation blend at/below min speed
    --tm-rot-max-blend <0..1> Override rotation blend at/above max speed
    --gravity-scale <0..5>  Scale authored gravity vector
    --air-drag <0..20>      Override AirDragPerSec (default 0.0)
    --damping <0..0.9999>   Override globalDampingPerSecond
    --colliders-enable <0|1> Override body colliders on/off
    --lr-enable <0|1>       Override LocalRange constraints on/off
    --substeps <1..8>       Override solver substeps
    --stretch-scale <0.05..5> Scale link/stretch stiffness (clamped to PBD ceiling)
    --bend-scale <0.05..5>  Scale bend stiffness (clamped to PBD ceiling)
    --lr-scale <0.1..5>     Scale finite LocalRange distances (preserves pinned & unconstrained)
    --radar                 Run 16-core universal dual-track clipping radar in memory after sim
    --static-cache-dir <d>  Fallback cache dir for static/other meshes during --skip-static --radar
    --radar-no-cloth-cloth  Disable Track B (cloth vs cloth) radar
    --radar-no-root-exempt  Disable root-seam triangle exemption

In-memory multi-core batch evaluation (Stage 3 optimizer & calibration):
  ClothQaRunner.exe --batch-eval <candidates.json|-> --parts <dcx> --cloth <name> --clips <spec> [--out-json <res.json>]
  ClothQaRunner.exe --gpu-batch-eval <candidates.json|-> --parts <dcx> --cloth <name> --clips <spec>
    [--full-clips <spec>] [--full-radar-stride <1..4>] [--gpu-strict] [--gpu-chunk <N>] [--gpu-max-particles <N>]
    [--vis-enable] [--vis-preset <RELEASE_FULL|COMBAT_BACK>] [--vis-frame-stride <1..4>] [--stage1-vis-cams <0|4|6|14>]
  ClothQaRunner.exe --check-opencl

Safe isolated _c.hkx whitelist parameter writeback & parity verification (Stage 3 M4):
  ClothQaRunner.exe --apply-params <params.json|candidates.json> --parts <orig.dcx> --out-parts <copy.dcx> [--cloth <name>] [--champion <1|2|3|id>] [--sync-lo] [--verify-clips <spec|none>] [--out-json <report.json>]

Standalone dual-track clipping radar on existing cache dir:
  ClothQaRunner.exe --radar-dir <qaDir> [--static-cache-dir <dir>] [--radar-no-cloth-cloth] [--radar-no-root-exempt]

Validate animation clips (5-point skeleton & optional cloth dry-run):
  ClothQaRunner.exe --validate-clips <dict.json|anibnd|hkx|clipsSpec> [--parts <dcx>] [--out-json <report.json>]

Scan external archive to dictionary JSON:
  ClothQaRunner.exe --scan-anibnd <file.anibnd.dcx|anim.hkx> --out-json <dict.json> [--category-name <name>] [--skel <anibnd.dcx>]

Read-only extract c0000 animation archives from local legal game install:
  ClothQaRunner.exe --extract-anims --game-dir <GameDir> --smithbox <SmithboxDir> --out <outDir>
");
    }
}
// [Gemini-Web]
// [Antigravity]
