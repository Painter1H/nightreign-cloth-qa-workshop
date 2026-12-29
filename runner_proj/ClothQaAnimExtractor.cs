using System;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

internal static class ClothQaAnimExtractor {
    private static readonly string[] TargetPaths = new[] {
        "/chr/c0000.anibnd.dcx",
        "/chr/c0000_a00_hi.anibnd.dcx",
        "/chr/c0000_a00_lo.anibnd.dcx",
        "/chr/c0000_a2x.anibnd.dcx",
        "/chr/c0000_a4x.anibnd.dcx",
        "/chr/c0000_a9x.anibnd.dcx",
    };

    [MethodImpl(MethodImplOptions.NoInlining)]
    public static int Run(string gameDir, string smithboxDir, string outDir, string oodlePath) {
        if (string.IsNullOrWhiteSpace(gameDir))
            throw new ArgumentException("缺少 --game-dir 参数（请指向《黑夜君临》Game 文件夹）。");
        if (string.IsNullOrWhiteSpace(smithboxDir))
            throw new ArgumentException("缺少 --smithbox 参数（请指向本机 Smithbox 3.0+ 根目录）。");
        if (string.IsNullOrWhiteSpace(outDir))
            throw new ArgumentException("缺少 --out 参数（请指定动作包输出目录）。");

        gameDir = Path.GetFullPath(gameDir.Trim().Trim('"'));
        smithboxDir = Path.GetFullPath(smithboxDir.Trim().Trim('"'));
        outDir = Path.GetFullPath(outDir.Trim().Trim('"'));

        // Normalize if user selected the parent folder of Game
        if (!File.Exists(Path.Combine(gameDir, "oo2core_9_win64.dll"))
            && File.Exists(Path.Combine(gameDir, "Game", "oo2core_9_win64.dll"))) {
            gameDir = Path.Combine(gameDir, "Game");
        }

        string effectiveOodle = !string.IsNullOrWhiteSpace(oodlePath) && File.Exists(oodlePath)
            ? oodlePath
            : Path.Combine(gameDir, "oo2core_9_win64.dll");
        if (!File.Exists(effectiveOodle)) {
            throw new FileNotFoundException($"未在游戏目录找到 oo2core_9_win64.dll：{gameDir}（请确认指向 ELDEN RING NIGHTREIGN\\Game 文件夹）");
        }

        string sbRoot = smithboxDir;
        if (string.Equals(Path.GetFileName(sbRoot.TrimEnd('\\', '/')), "Libs", StringComparison.OrdinalIgnoreCase)) {
            sbRoot = Path.GetDirectoryName(sbRoot.TrimEnd('\\', '/')) ?? sbRoot;
        }
        string dictDir = Path.Combine(sbRoot, "Assets", "UXM Dictionaries");
        if (!Directory.Exists(dictDir)) {
            throw new DirectoryNotFoundException($"未找到 Smithbox 的 UXM 词典目录：{dictDir}（请确认已下载完整 Smithbox 3.0+）");
        }

        // Preload Oodle native DLL so Andre.SoulsFormats can decompress DCX_KRAK directly
        IntPtr oodleHandle = NativeLibrary.Load(effectiveOodle);
        try {
            NativeLibrary.SetDllImportResolver(typeof(SoulsFormats.Oodle).Assembly, (name, _, _) =>
                name.Contains("oo2core", StringComparison.OrdinalIgnoreCase) ? oodleHandle : IntPtr.Zero);
        } catch (InvalidOperationException) {
            // Resolver already registered in this process
        }

        Console.WriteLine("[1/2] 正在只读挂载正版游戏虚拟文件系统（绝不改动任何游戏文件）...");
        using var vfs = Andre.IO.VFS.ArchiveBinderVirtualFileSystem.FromGameFolder(gameDir, Andre.Core.Game.NR, dictDir);

        Directory.CreateDirectory(outDir);
        int okCount = 0;
        Console.WriteLine($"[2/2] 正在提取 {TargetPaths.Length} 个基础与夜行者动作包到：{outDir}");
        foreach (string vpath in TargetPaths) {
            if (!vfs.FileExists(vpath)) {
                Console.WriteLine($"  [WARN] 游戏归档中未找到：{vpath}（跳过）");
                continue;
            }
            var mem = vfs.ReadFileOrThrow(vpath);
            byte[] bytes = mem.ToArray();
            string fn = Path.GetFileName(vpath);
            string dst = Path.Combine(outDir, fn);
            File.WriteAllBytes(dst, bytes);
            double mb = bytes.Length / (1024.0 * 1024.0);
            Console.WriteLine($"  [OK] {fn} ({mb:F2} MB)");
            okCount++;
        }

        if (okCount < 2) {
            throw new InvalidOperationException($"核心动作包提取不足（仅成功 {okCount} 个），请检查游戏目录与 Smithbox 版本。");
        }
        Console.WriteLine($"EXTRACT_ANIMS_OK: 共提取 {okCount} / {TargetPaths.Length} 个动作包 -> {outDir}");
        return 0;
    }
}
// [Antigravity]
