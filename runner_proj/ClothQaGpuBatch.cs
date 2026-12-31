using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using SoulsFormats;
using Havok;
using Havok.Files;
using Havok.hk2018;

// Stage 1 Prototype v2-P1 (v3.5.0): Native OpenCL.dll GPU Batch Cloth Physics Engine.
// Architecture: 1 Workgroup (128 threads) = 1 (Candidate x Clip/Rest) task, keeping Pos/Prev/Colliders in dynamic
// on-chip __local shared memory (~12-15 KB/WG), saturating modern OpenCL GPUs even at Batch=16..32.
// Supports strict-order and graph-colored parallel solve, with automatic CPU fallback guardrail (>1300 particles or >48KB local mem).
// Strictly enforces runtime-writable whitelist (AirDrag=0, Colliders=ON, LocalRange=ON hardwired). [Antigravity / Gemini-Web]
public static class ClothQaGpuBatch {

    #region OpenCL 1.2/3.0 Native P/Invoke (system OpenCL.dll, zero NuGet)

    internal static class Cl {
        const string Lib = "OpenCL.dll";

        public const int SUCCESS = 0;
        public const ulong DEVICE_TYPE_GPU = 1UL << 2;
        public const uint PLATFORM_NAME = 0x0902;
        public const uint PLATFORM_VERSION = 0x0901;
        public const uint DEVICE_NAME = 0x102B;
        public const uint DEVICE_MAX_COMPUTE_UNITS = 0x1002;
        public const uint DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
        public const uint DEVICE_GLOBAL_MEM_SIZE = 0x101F;
        public const uint DEVICE_LOCAL_MEM_SIZE = 0x1023;
        public const uint KERNEL_LOCAL_MEM_SIZE = 0x11B2;
        public const uint PROGRAM_BUILD_LOG = 0x1183;
        public const ulong QUEUE_PROFILING_ENABLE = 1UL << 1;
        public const uint PROFILING_COMMAND_START = 0x1282;
        public const uint PROFILING_COMMAND_END = 0x1283;

        public const ulong MEM_READ_WRITE = 1UL << 0;
        public const ulong MEM_WRITE_ONLY = 1UL << 1;
        public const ulong MEM_READ_ONLY = 1UL << 2;
        public const ulong MEM_COPY_HOST_PTR = 1UL << 5;

        [DllImport(Lib)] public static extern int clGetPlatformIDs(uint numEntries, [Out] IntPtr[] platforms, out uint numPlatforms);
        [DllImport(Lib)] public static extern int clGetPlatformInfo(IntPtr platform, uint paramName, nuint paramValueSize, byte[] paramValue, out nuint paramValueSizeRet);
        [DllImport(Lib)] public static extern int clGetDeviceIDs(IntPtr platform, ulong deviceType, uint numEntries, [Out] IntPtr[] devices, out uint numDevices);
        [DllImport(Lib)] public static extern int clGetDeviceInfo(IntPtr device, uint paramName, nuint paramValueSize, byte[] paramValue, out nuint paramValueSizeRet);
        [DllImport(Lib)] public static extern IntPtr clCreateContext(IntPtr properties, uint numDevices, [In] IntPtr[] devices, IntPtr pfnNotify, IntPtr userData, out int errcodeRet);
        [DllImport(Lib)] public static extern int clReleaseContext(IntPtr context);
        [DllImport(Lib)] public static extern IntPtr clCreateCommandQueue(IntPtr context, IntPtr device, ulong properties, out int errcodeRet);
        [DllImport(Lib)] public static extern int clReleaseCommandQueue(IntPtr queue);
        [DllImport(Lib)] public static extern IntPtr clCreateProgramWithSource(IntPtr context, uint count, [In] IntPtr[] strings, [In] nuint[] lengths, out int errcodeRet);
        [DllImport(Lib)] public static extern int clBuildProgram(IntPtr program, uint numDevices, [In] IntPtr[] deviceList, [MarshalAs(UnmanagedType.LPStr)] string options, IntPtr pfnNotify, IntPtr userData);
        [DllImport(Lib)] public static extern int clGetProgramBuildInfo(IntPtr program, IntPtr device, uint paramName, nuint paramValueSize, byte[] paramValue, out nuint paramValueSizeRet);
        [DllImport(Lib)] public static extern int clReleaseProgram(IntPtr program);
        [DllImport(Lib)] public static extern IntPtr clCreateKernel(IntPtr program, [MarshalAs(UnmanagedType.LPStr)] string kernelName, out int errcodeRet);
        [DllImport(Lib)] public static extern int clGetKernelWorkGroupInfo(IntPtr kernel, IntPtr device, uint paramName, nuint paramValueSize, out ulong paramValue, out nuint paramValueSizeRet);
        [DllImport(Lib)] public static extern int clReleaseKernel(IntPtr kernel);
        [DllImport(Lib)] public static extern int clSetKernelArg(IntPtr kernel, uint argIndex, nuint argSize, ref IntPtr argValue);
        [DllImport(Lib)] public static extern int clSetKernelArg(IntPtr kernel, uint argIndex, nuint argSize, ref int argValue);
        [DllImport(Lib)] public static extern int clSetKernelArg(IntPtr kernel, uint argIndex, nuint argSize, ref float argValue);
        [DllImport(Lib, EntryPoint = "clSetKernelArg")] public static extern int clSetKernelArgNull(IntPtr kernel, uint argIndex, nuint argSize, IntPtr nullPtr);
        [DllImport(Lib)] public static extern IntPtr clCreateBuffer(IntPtr context, ulong flags, nuint size, IntPtr hostPtr, out int errcodeRet);
        [DllImport(Lib)] public static extern int clReleaseMemObject(IntPtr memobj);
        [DllImport(Lib)] public static extern int clEnqueueWriteBuffer(IntPtr queue, IntPtr buffer, uint blockingWrite, nuint offset, nuint size, IntPtr ptr, uint numEvents, IntPtr waitList, IntPtr ev);
        [DllImport(Lib)] public static extern int clEnqueueReadBuffer(IntPtr queue, IntPtr buffer, uint blockingRead, nuint offset, nuint size, IntPtr ptr, uint numEvents, IntPtr waitList, IntPtr ev);
        [DllImport(Lib)] public static extern int clEnqueueNDRangeKernel(IntPtr queue, IntPtr kernel, uint workDim, IntPtr globalWorkOffset, [In] nuint[] globalWorkSize, [In] nuint[] localWorkSize, uint numEvents, IntPtr waitList, out IntPtr ev);
        [DllImport(Lib)] public static extern int clWaitForEvents(uint numEvents, [In] IntPtr[] eventList);
        [DllImport(Lib)] public static extern int clGetEventProfilingInfo(IntPtr ev, uint paramName, nuint paramValueSize, out ulong paramValue, out nuint paramValueSizeRet);
        [DllImport(Lib)] public static extern int clReleaseEvent(IntPtr ev);

        public static void Check(int err, string where) {
            if (err != SUCCESS) throw new InvalidOperationException($"OpenCL error {err} at {where}");
        }

        public static string GetPlatformString(IntPtr platform, uint param) {
            Check(clGetPlatformInfo(platform, param, 0, null, out nuint sz), "clGetPlatformInfo(size)");
            if (sz == 0) return "";
            var buf = new byte[(int)sz];
            Check(clGetPlatformInfo(platform, param, sz, buf, out _), "clGetPlatformInfo(val)");
            return Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\r', '\n');
        }

        public static string GetDeviceString(IntPtr dev, uint param) {
            Check(clGetDeviceInfo(dev, param, 0, null, out nuint sz), "clGetDeviceInfo(size)");
            if (sz == 0) return "";
            var buf = new byte[(int)sz];
            Check(clGetDeviceInfo(dev, param, sz, buf, out _), "clGetDeviceInfo(val)");
            return Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\r', '\n');
        }

        public static ulong GetDeviceUlong(IntPtr dev, uint param) {
            var buf = new byte[8];
            Check(clGetDeviceInfo(dev, param, 8, buf, out nuint sz), "clGetDeviceInfo(ulong)");
            return sz == 4 ? BitConverter.ToUInt32(buf, 0) : BitConverter.ToUInt64(buf, 0);
        }

        public static IntPtr CreateBufferFromArray<T>(IntPtr ctx, ulong flags, T[] data) where T : unmanaged {
            int elemSize = Marshal.SizeOf<T>();
            nuint bytes = (nuint)Math.Max(16, (data?.Length ?? 0) * elemSize);
            if (data == null || data.Length == 0) {
                var b = clCreateBuffer(ctx, flags & ~MEM_COPY_HOST_PTR, bytes, IntPtr.Zero, out int e0);
                Check(e0, "clCreateBuffer(empty)");
                return b;
            }
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try {
                var b = clCreateBuffer(ctx, flags | MEM_COPY_HOST_PTR, bytes, h.AddrOfPinnedObject(), out int err);
                Check(err, $"clCreateBuffer({typeof(T).Name}[{data.Length}])");
                return b;
            } finally { h.Free(); }
        }

        public static IntPtr CreateEmptyBuffer(IntPtr ctx, ulong flags, nuint bytes) {
            var b = clCreateBuffer(ctx, flags, bytes > 0 ? bytes : 16, IntPtr.Zero, out int err);
            Check(err, $"clCreateBuffer(empty,{bytes}B)");
            return b;
        }

        public static void WriteArray<T>(IntPtr queue, IntPtr buf, T[] data) where T : unmanaged {
            if (data == null || data.Length == 0) return;
            nuint bytes = (nuint)(data.Length * Marshal.SizeOf<T>());
            var h = GCHandle.Alloc(data, GCHandleType.Pinned);
            try {
                Check(clEnqueueWriteBuffer(queue, buf, 1, 0, bytes, h.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "clEnqueueWriteBuffer");
            } finally { h.Free(); }
        }

        public static void ReadArray<T>(IntPtr queue, IntPtr buf, T[] dst) where T : unmanaged {
            if (dst == null || dst.Length == 0) return;
            nuint bytes = (nuint)(dst.Length * Marshal.SizeOf<T>());
            var h = GCHandle.Alloc(dst, GCHandleType.Pinned);
            try {
                Check(clEnqueueReadBuffer(queue, buf, 1, 0, bytes, h.AddrOfPinnedObject(), 0, IntPtr.Zero, IntPtr.Zero), "clEnqueueReadBuffer");
            } finally { h.Free(); }
        }
    }

    public static int RunCheckOpenCl() {
        try {
            Cl.Check(Cl.clGetPlatformIDs(0, null, out uint nPlat), "clGetPlatformIDs");
            if (nPlat == 0) {
                Console.WriteLine("{\"ok\":false,\"error\":\"No OpenCL platforms found\"}");
                return 0;
            }
            var plats = new IntPtr[nPlat];
            Cl.Check(Cl.clGetPlatformIDs(nPlat, plats, out _), "clGetPlatformIDs");
            IntPtr bestPlat = IntPtr.Zero, bestDev = IntPtr.Zero;
            int bestScore = -1;
            foreach (var p in plats) {
                int err = Cl.clGetDeviceIDs(p, Cl.DEVICE_TYPE_GPU, 0, null, out uint nDev);
                if (err != Cl.SUCCESS || nDev == 0) continue;
                var devs = new IntPtr[nDev];
                Cl.Check(Cl.clGetDeviceIDs(p, Cl.DEVICE_TYPE_GPU, nDev, devs, out _), "clGetDeviceIDs");
                string pname = Cl.GetPlatformString(p, Cl.PLATFORM_NAME);
                foreach (var d in devs) {
                    string dname = Cl.GetDeviceString(d, Cl.DEVICE_NAME);
                    int score = 10;
                    if (pname.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase) || dname.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase)) score += 100;
                    if (dname.Contains("RTX", StringComparison.OrdinalIgnoreCase)) score += 50;
                    if (score > bestScore) { bestScore = score; bestPlat = p; bestDev = d; }
                }
            }
            if (bestDev == IntPtr.Zero) {
                Console.WriteLine("{\"ok\":false,\"error\":\"No OpenCL GPU device found\"}");
                return 0;
            }
            var info = new {
                ok = true,
                device = Cl.GetDeviceString(bestDev, Cl.DEVICE_NAME),
                platform = Cl.GetPlatformString(bestPlat, Cl.PLATFORM_NAME),
                compute_units = (uint)Cl.GetDeviceUlong(bestDev, Cl.DEVICE_MAX_COMPUTE_UNITS),
                local_mem_kb = Cl.GetDeviceUlong(bestDev, Cl.DEVICE_LOCAL_MEM_SIZE) / 1024UL,
                global_mem_mb = Math.Round(Cl.GetDeviceUlong(bestDev, Cl.DEVICE_GLOBAL_MEM_SIZE) / (1024.0 * 1024.0), 1),
                max_mem_alloc_mb = Math.Round(Cl.GetDeviceUlong(bestDev, Cl.DEVICE_MAX_MEM_ALLOC_SIZE) / (1024.0 * 1024.0), 1),
            };
            Console.WriteLine(JsonSerializer.Serialize(info));
            return 0;
        } catch (Exception ex) {
            Console.WriteLine(JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
            return 0;
        }
    }

    internal sealed class OpenClDeviceContext : IDisposable {
        public IntPtr Platform, Device, Context, Queue, Program, Kernel;
        public string PlatformName = "", PlatformVersion = "", DeviceName = "";
        public uint ComputeUnits;
        public ulong GlobalMemBytes, MaxMemAllocBytes, LocalMemBytes, KernelStaticLocalMemBytes;
        public long BuildMs;
        public string BuildOptsUsed = "";

        public OpenClDeviceContext(string kernelSource, string kernelName, string extraBuildOpts = "") {
            Cl.Check(Cl.clGetPlatformIDs(0, null, out uint nPlat), "clGetPlatformIDs(count)");
            if (nPlat == 0) throw new InvalidOperationException("No OpenCL platforms found.");
            var plats = new IntPtr[nPlat];
            Cl.Check(Cl.clGetPlatformIDs(nPlat, plats, out _), "clGetPlatformIDs(list)");

            IntPtr bestPlat = IntPtr.Zero, bestDev = IntPtr.Zero;
            int bestScore = -1;
            foreach (var p in plats) {
                int err = Cl.clGetDeviceIDs(p, Cl.DEVICE_TYPE_GPU, 0, null, out uint nDev);
                if (err != Cl.SUCCESS || nDev == 0) continue;
                var devs = new IntPtr[nDev];
                Cl.Check(Cl.clGetDeviceIDs(p, Cl.DEVICE_TYPE_GPU, nDev, devs, out _), "clGetDeviceIDs");
                string pname = Cl.GetPlatformString(p, Cl.PLATFORM_NAME);
                foreach (var d in devs) {
                    string dname = Cl.GetDeviceString(d, Cl.DEVICE_NAME);
                    int score = 10;
                    if (pname.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase) || dname.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase)) score += 100;
                    if (dname.Contains("RTX", StringComparison.OrdinalIgnoreCase)) score += 50;
                    if (score > bestScore) { bestScore = score; bestPlat = p; bestDev = d; }
                }
            }
            if (bestDev == IntPtr.Zero) throw new InvalidOperationException("No OpenCL GPU device found.");

            Platform = bestPlat; Device = bestDev;
            PlatformName = Cl.GetPlatformString(Platform, Cl.PLATFORM_NAME);
            PlatformVersion = Cl.GetPlatformString(Platform, Cl.PLATFORM_VERSION);
            DeviceName = Cl.GetDeviceString(Device, Cl.DEVICE_NAME);
            ComputeUnits = (uint)Cl.GetDeviceUlong(Device, Cl.DEVICE_MAX_COMPUTE_UNITS);
            GlobalMemBytes = Cl.GetDeviceUlong(Device, Cl.DEVICE_GLOBAL_MEM_SIZE);
            MaxMemAllocBytes = Cl.GetDeviceUlong(Device, Cl.DEVICE_MAX_MEM_ALLOC_SIZE);
            LocalMemBytes = Cl.GetDeviceUlong(Device, Cl.DEVICE_LOCAL_MEM_SIZE);

            var devArr = new[] { Device };
            Context = Cl.clCreateContext(IntPtr.Zero, 1, devArr, IntPtr.Zero, IntPtr.Zero, out int errCtx);
            Cl.Check(errCtx, "clCreateContext");
            Queue = Cl.clCreateCommandQueue(Context, Device, Cl.QUEUE_PROFILING_ENABLE, out int errQ);
            Cl.Check(errQ, "clCreateCommandQueue");

            var swBuild = Stopwatch.StartNew();
            if (!string.IsNullOrEmpty(kernelSource)) {
                Program = BuildExtraProgram(kernelSource, extraBuildOpts, out string usedOpts);
                BuildOptsUsed = usedOpts;
                if (!string.IsNullOrEmpty(kernelName)) {
                    Kernel = Cl.clCreateKernel(Program, kernelName, out int errK);
                    Cl.Check(errK, $"clCreateKernel({kernelName})");
                    if (Cl.clGetKernelWorkGroupInfo(Kernel, Device, Cl.KERNEL_LOCAL_MEM_SIZE, 8, out ulong kStaticLmem, out _) == Cl.SUCCESS)
                        KernelStaticLocalMemBytes = kStaticLmem;
                }
            }
            swBuild.Stop();
            BuildMs = swBuild.ElapsedMilliseconds;
        }

        public IntPtr BuildExtraProgram(string src, string extraBuildOpts, out string usedOpts) {
            var devArr = new[] { Device };
            byte[] srcBytes = Encoding.UTF8.GetBytes(src);
            IntPtr prog;
            var hSrc = GCHandle.Alloc(srcBytes, GCHandleType.Pinned);
            try {
                prog = Cl.clCreateProgramWithSource(Context, 1, new[] { hSrc.AddrOfPinnedObject() }, new[] { (nuint)srcBytes.Length }, out int errP);
                Cl.Check(errP, "clCreateProgramWithSource");
            } finally { hSrc.Free(); }

            string baseOpts = "-cl-fp32-correctly-rounded-divide-sqrt";
            string buildOpts = string.IsNullOrWhiteSpace(extraBuildOpts) ? baseOpts : $"{baseOpts} {extraBuildOpts.Trim()}";
            int buildErr = Cl.clBuildProgram(prog, 1, devArr, buildOpts, IntPtr.Zero, IntPtr.Zero);
            if (buildErr != Cl.SUCCESS) {
                buildOpts = extraBuildOpts?.Trim() ?? "";
                buildErr = Cl.clBuildProgram(prog, 1, devArr, buildOpts, IntPtr.Zero, IntPtr.Zero);
            }
            usedOpts = buildOpts;
            if (buildErr != Cl.SUCCESS) {
                Cl.clGetProgramBuildInfo(prog, Device, Cl.PROGRAM_BUILD_LOG, 0, null, out nuint logSz);
                string log = "";
                if (logSz > 0) {
                    var logBuf = new byte[(int)logSz];
                    Cl.clGetProgramBuildInfo(prog, Device, Cl.PROGRAM_BUILD_LOG, logSz, logBuf, out _);
                    log = Encoding.UTF8.GetString(logBuf).TrimEnd('\0');
                }
                Cl.clReleaseProgram(prog);
                throw new InvalidOperationException($"OpenCL kernel build failed (err={buildErr}):\n{log}");
            }
            return prog;
        }

        public void Dispose() {
            if (Kernel != IntPtr.Zero) { Cl.clReleaseKernel(Kernel); Kernel = IntPtr.Zero; }
            if (Program != IntPtr.Zero) { Cl.clReleaseProgram(Program); Program = IntPtr.Zero; }
            if (Queue != IntPtr.Zero) { Cl.clReleaseCommandQueue(Queue); Queue = IntPtr.Zero; }
            if (Context != IntPtr.Zero) { Cl.clReleaseContext(Context); Context = IntPtr.Zero; }
        }
    }

    #endregion

    #region Blittable GPU Structs (Exact 16-Byte Aligned)

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuParticleStatic {
        public float InvMass, Radius, Friction;
        public uint ColMask;
    }

    // Type: -1=Collision(Count=consecutive passes), 1=LR, 2=Cmp, 3=Std, 4=Bend, 5=Stretch
    // ColorStart..ColorStart+ColorCount-1 indexes into colorRanges[] (each range = [start, end) conflict-free parallel batch)
    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuExecStep {
        public int Type;
        public int Offset;
        public int Count;
        public int Flags;
        public float Param0;
        public int ColorStart;
        public int ColorCount;
        public int Pad3;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuColorRange {
        public int Start;
        public int Count;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuLrItem {
        public int ParticleIdx, RefIdx;
        public float MaxDist, MinNorm, MaxNorm;
        public float WFront, WSide, WBack; // v3.7: shape-adaptive sector weights (+0 B) [Antigravity]
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuLinkItem {
        public int A, B;
        public float RestLen, CompLen, Stiffness;
        public float VertWeight, Pad1, Pad2; // v3.7: vert/ring anisotropy weight (+0 B) [Antigravity]
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuBendItem {
        public int A, B, C, D;
        public float WA, WB, WC, WD;
        public float BendStiff, RestCurv;
        public float HingeVertWeight, Pad1; // v3.7: C->D hinge axis weight (+0 B) [Antigravity]
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuClipDesc {
        public int StartFrame, NumFrames, IsIdle, IsTurn;
        public int WarmupStart, WarmupCount, Pad0, Pad1; // [Antigravity]
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuTmFrame {
        public float DeltaTx, DeltaTy, DeltaTz;
        public int HasDelta;
        public float DqX, DqY, DqZ, DqW;
        public float P00, P01, P02, Ptx;
        public float P10, P11, P12, Pty;
        public float P20, P21, P22, Ptz;
        public float I00, I01, I02, Itx;
        public float I10, I11, I12, Ity;
        public float I20, I21, I22, Itz;
    }

    // Exact 144 B (36 x 4 B, 16-byte aligned) [Antigravity]
    [StructLayout(LayoutKind.Sequential)]
    struct GpuCandParams {
        public float EffDamping, GravityScale, StretchScale, BendScale;
        public float LocalRangeScale;
        public int SubSteps, TmEnabled, TmTransEnabled;
        public float TmMinSpeed, TmMaxSpeed, TmMinBlend, TmMaxBlend;
        public int TmRotEnabled;
        public float TmRotMinSpeed, TmRotMaxSpeed, TmRotMinBlend;
        public float TmRotMaxBlend, VertStiffScale, RingStiffScale, TetherStiffScale;
        public float CompLenScale, BendVertScale, BendHorizScale, RestCurvScale;
        public float LrDepthSlope, LrFrontScale, LrSideScale, LrBackScale;
        public float LrMinNDeltaM, LrMaxNDeltaM, LrStiffScale, ParticleRadiusDeltaM;
        public float FrictionScale;
        public int HasV37Lr;
        public float Pad0, Pad1;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuCandColGeom {
        public float Ax, Ay, Az, RadA;
        public float Bx, By, Bz, RadB;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuVisEdge {
        public int A, B;
        public float InvRestLen, IsHorizontal; // v3.7: 1.0f if |dY|/restLen < 0.45 (+0 B) [Antigravity]
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuCandStats {
        public int NanOrExplodeFrames, GroundPenFrames, GroundExcessFrames, LrLockCount, LrTotalCount;
        public int TailCrossCnt, TailSideTotal, VisFoldCnt, VisEdgeTotal, VisExtStretchCnt;
        public int HemInvCnt, HemInvTotal, SimCreaseCnt, SimDihedralTotal;
        public int SimCreasePeakEdges, SimZoneBunchFrames, SimZoneEvalFrames;
        public int HasIdleClip;
        public int PopFrames, MotionStepFrames, RingTearCnt, RingEdgeTotal, LimbExpCnt, LimbExpTotal;
        public float MaxPelvisDistM, RestBulgeMeanMm, RestBulgeMaxMm, RestIndentMeanMm, RestIndentMaxMm, MotionLagMeanMm;
        public float MotionOffsetRefMeanMm, MotionRelVelMeanMps, JitterMaxMm, IdleJitterMeanMm;
        public float IdleJitterMaxMm, GroundPenMaxMm, GroundExcessMaxMm, HemLiftMaxMm, TurnRecoveryErrMm;
        public float TurnCrossMidlineRatio, FoldCreaseRatio;
        public float SimExtStretchRatio, HemInvRatio, HemInvMaxMm, SimCreaseRatio, SimZoneMinRatio, SimLocalBunchFrameRatio;
        public float PopMaxMm, PopFrameRatio, RingStretchMax, RingTearRatio, DynAreaMaxRatio, DynZoneMaxRatio;
        public float LimbExpRatio, LimbExpMaxMm;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuRestStats {
        public float RestBulgeMeanMm, RestBulgeMaxMm, RestIndentMeanMm, RestIndentMaxMm;
    }

    // Exact 208 B (32 int + 20 float = 52 x 4 B, 16-byte aligned) [Antigravity]
    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuClipStats {
        public int NanOrExplodeFrames, GroundPenFrames, LrLockCount, RunFrames;
        public int MotionFrames, IdleFrames, IsTurn, HasTail;
        public int MotionStepFrames, IdleStepFrames, GroundExcessFrames, TailCrossCnt;
        public int TailSideTotal, VisFoldCnt, VisEdgeTotal, VisExtStretchCnt;
        public int HemInvCnt, HemInvTotal, SimCreaseCnt, SimDihedralTotal;
        public int SimCreasePeakEdges, SimZoneBunchFrames, SimZoneEvalFrames, PopFrames;
        public int RingTearCnt, RingEdgeTotal, LimbExpCnt, LimbExpTotal;
        public int PopPeakFrame, RingPeakFrame, DynAreaPeakFrame, LimbPeakFrame; // v3.8 (+0 B) [Antigravity]
        public float MaxPelvisDistM, MotionLagSumMm, MotionOffsetRefSumMm, MotionRelVelSumMps;
        public float JitterMaxMm, IdleJitterSumMm, IdleJitterMaxMm, GroundPenMaxMm;
        public float GroundExcessMaxMm, HemLiftMaxMm, EndRmsMm, HemInvMaxMm;
        public float SimZoneMinRatio, PopMaxMm, RingStretchMax, DynAreaMaxRatio;
        public float DynZoneMaxRatio, LimbExpMaxMm, PadF0, PadF1;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuMat34 {
        public float R00, R01, R02, Tx;
        public float R10, R11, R12, Ty;
        public float R20, R21, R22, Tz;
        public static GpuMat34 FromMatrix4x4(Matrix4x4 m) => new GpuMat34 {
            R00 = m.M11, R01 = m.M12, R02 = m.M13, Tx = m.M41,
            R10 = m.M21, R11 = m.M22, R12 = m.M23, Ty = m.M42,
            R20 = m.M31, R21 = m.M32, R22 = m.M33, Tz = m.M43,
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuFloat4 {
        public float X, Y, Z, W;
        public GpuFloat4(float x, float y, float z, float w) { X = x; Y = y; Z = z; W = w; }
        public GpuFloat4(Vector3 v, float w = 0f) { X = v.X; Y = v.Y; Z = v.Z; W = w; }
        public GpuFloat4(Quaternion q) { X = q.X; Y = q.Y; Z = q.Z; W = q.W; }
    }

    #endregion

    #region OpenCL C Kernel Source (Workgroup-per-Candidate + Dynamic On-Chip __local Memory + Optional Graph Coloring)

    internal const string KernelSource = @"
#pragma OPENCL FP_CONTRACT OFF

typedef struct __attribute__((aligned(16))) {
    float invMass, radius, friction;
    uint colMask;
} ParticleStatic;

typedef struct __attribute__((aligned(16))) {
    int type;
    int offset;
    int count;
    int flags;
    float param0;
    int colorStart;
    int colorCount;
    int pad3;
} ExecStep;

typedef struct {
    int start;
    int count;
} ColorRange;

typedef struct __attribute__((aligned(16))) {
    int particleIdx, refIdx;
    float maxDist, minNorm, maxNorm;
    float wFront, wSide, wBack;
} LrItem;

typedef struct __attribute__((aligned(16))) {
    int a, b;
    float restLen, compLen, stiffness;
    float vertWeight, pad1, pad2;
} LinkItem;

typedef struct __attribute__((aligned(16))) {
    int a, b, c, d;
    float wA, wB, wC, wD;
    float bendStiff, restCurv;
    float hingeVertWeight, pad1;
} BendItem;

typedef struct __attribute__((aligned(16))) {
    int startFrame, numFrames, isIdle, isTurn;
    int warmupStart, warmupCount, pad0, pad1;
} ClipDesc;

typedef struct __attribute__((aligned(16))) {
    float deltaTx, deltaTy, deltaTz;
    int hasDelta;
    float dqX, dqY, dqZ, dqW;
    float p00, p01, p02, ptx;
    float p10, p11, p12, pty;
    float p20, p21, p22, ptz;
    float i00, i01, i02, itx;
    float i10, i11, i12, ity;
    float i20, i21, i22, itz;
} TmFrame;

typedef struct __attribute__((aligned(16))) {
    float effDamping, gravityScale, stretchScale, bendScale;
    float localRangeScale;
    int subSteps, tmEnabled, tmTransEnabled;
    float tmMinSpeed, tmMaxSpeed, tmMinBlend, tmMaxBlend;
    int tmRotEnabled;
    float tmRotMinSpeed, tmRotMaxSpeed, tmRotMinBlend;
    float tmRotMaxBlend, vertStiffScale, ringStiffScale, tetherStiffScale;
    float compLenScale, bendVertScale, bendHorizScale, restCurvScale;
    float lrDepthSlope, lrFrontScale, lrSideScale, lrBackScale;
    float lrMinNDeltaM, lrMaxNDeltaM, lrStiffScale, particleRadiusDeltaM;
    float frictionScale;
    int hasV37Lr;
    float pad0, pad1;
} CandParams;

typedef struct __attribute__((aligned(16))) {
    float ax, ay, az, radA;
    float bx, by, bz, radB;
} CandColGeom;

typedef struct __attribute__((aligned(16))) {
    int a, b;
    float invRestLen, isHorizontal;
} VisEdge;

typedef struct __attribute__((aligned(16))) {
    int lower, upper;
    float restDy, pad;
} VertEdge;

typedef struct __attribute__((aligned(16))) {
    int a, b, c, d;
    float restAngleDeg, flipSign, pad0, pad1;
} SimDihedralEdge;

typedef struct __attribute__((aligned(16))) {
    int a, b, c, zone;
} SimZoneTri;

typedef struct __attribute__((aligned(16))) {
    float restBulgeMeanMm, restBulgeMaxMm, restIndentMeanMm, restIndentMaxMm;
} RestStats;

typedef struct __attribute__((aligned(16))) {
    int nanOrExplodeFrames, groundPenFrames, lrLockCount, runFrames;
    int motionFrames, idleFrames, isTurn, hasTail;
    int motionStepFrames, idleStepFrames, groundExcessFrames, tailCrossCnt;
    int tailSideTotal, visFoldCnt, visEdgeTotal, visExtStretchCnt;
    int hemInvCnt, hemInvTotal, simCreaseCnt, simDihedralTotal;
    int simCreasePeakEdges, simZoneBunchFrames, simZoneEvalFrames, popFrames;
    int ringTearCnt, ringEdgeTotal, limbExpCnt, limbExpTotal;
    int popPeakFrame, ringPeakFrame, dynAreaPeakFrame, limbPeakFrame;
    float maxPelvisDistM, motionLagSumMm, motionOffsetRefSumMm, motionRelVelSumMps;
    float jitterMaxMm, idleJitterSumMm, idleJitterMaxMm, groundPenMaxMm;
    float groundExcessMaxMm, hemLiftMaxMm, endRmsMm, hemInvMaxMm;
    float simZoneMinRatio, popMaxMm, ringStretchMax, dynAreaMaxRatio;
    float dynZoneMaxRatio, limbExpMaxMm, padF0, padF1;
} ClipStats;

typedef struct __attribute__((aligned(16))) {
    float r00, r01, r02, tx;
    float r10, r11, r12, ty;
    float r20, r21, r22, tz;
} Mat34;

inline float v3_dot(float3 a, float3 b) { return (a.x * b.x + a.y * b.y) + a.z * b.z; }
inline float v3_len(float3 v) { return sqrt(v3_dot(v, v)); }
inline float3 v3_norm(float3 v) { return v / v3_len(v); }

inline float4 quat_norm(float4 q) {
    float lsq = ((q.x*q.x + q.y*q.y) + q.z*q.z) + q.w*q.w;
    if (lsq <= 1e-20f) return (float4)(0.0f, 0.0f, 0.0f, 1.0f);
    return q / sqrt(lsq);
}

inline float4 quat_mul(float4 a, float4 b) {
    return (float4)(
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z
    );
}

inline void quat_to_mat3(float4 q, float* m) {
    float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    float xy = q.x * q.y, wz = q.z * q.w, xz = q.z * q.x;
    float wy = q.y * q.w, yz = q.y * q.z, wx = q.x * q.w;
    m[0] = 1.0f - 2.0f * (yy + zz); m[1] = 2.0f * (xy + wz);        m[2] = 2.0f * (xz - wy);
    m[3] = 2.0f * (xy - wz);        m[4] = 1.0f - 2.0f * (zz + xx); m[5] = 2.0f * (yz + wx);
    m[6] = 2.0f * (xz + wy);        m[7] = 2.0f * (yz - wx);        m[8] = 1.0f - 2.0f * (yy + xx);
}

inline float4 mat3_to_quat(const float* m) {
    float m00 = m[0], m01 = m[1], m02 = m[2];
    float m10 = m[3], m11 = m[4], m12 = m[5];
    float m20 = m[6], m21 = m[7], m22 = m[8];
    float trace = m00 + m11 + m22;
    float4 q;
    if (trace > 0.0f) {
        float s = sqrt(trace + 1.0f);
        q.w = s * 0.5f;
        float invS = 0.5f / s;
        q.x = (m12 - m21) * invS;
        q.y = (m20 - m02) * invS;
        q.z = (m01 - m10) * invS;
    } else if (m00 >= m11 && m00 >= m22) {
        float s = sqrt(1.0f + m00 - m11 - m22);
        float invS = 0.5f / s;
        q.x = 0.5f * s;
        q.y = (m01 + m10) * invS;
        q.z = (m02 + m20) * invS;
        q.w = (m12 - m21) * invS;
    } else if (m11 > m22) {
        float s = sqrt(1.0f + m11 - m00 - m22);
        float invS = 0.5f / s;
        q.x = (m10 + m01) * invS;
        q.y = 0.5f * s;
        q.z = (m21 + m12) * invS;
        q.w = (m20 - m02) * invS;
    } else {
        float s = sqrt(1.0f + m22 - m00 - m11);
        float invS = 0.5f / s;
        q.x = (m20 + m02) * invS;
        q.y = (m21 + m12) * invS;
        q.z = 0.5f * s;
        q.w = (m01 - m10) * invS;
    }
    return quat_norm(q);
}

inline float4 extract_unit_quat_m34(Mat34 M) {
    float3 x = (float3)(M.r00, M.r01, M.r02);
    float3 y = (float3)(M.r10, M.r11, M.r12);
    if (v3_dot(x, x) < 1e-10f || v3_dot(y, y) < 1e-10f) return (float4)(0.0f, 0.0f, 0.0f, 1.0f);
    x = v3_norm(x);
    y = y - x * v3_dot(y, x);
    if (v3_dot(y, y) < 1e-10f) return (float4)(0.0f, 0.0f, 0.0f, 1.0f);
    y = v3_norm(y);
    float3 z = cross(x, y);
    float rm[9] = { x.x, x.y, x.z, y.x, y.y, y.z, z.x, z.y, z.z };
    return mat3_to_quat(rm);
}

inline float4 quat_slerp(float4 q0, float4 q1, float t) {
    float cosOmega = ((q0.x*q1.x + q0.y*q1.y) + q0.z*q1.z) + q0.w*q1.w;
    if (cosOmega < 0.0f) { q1 = -q1; cosOmega = -cosOmega; }
    float s0, s1;
    if (cosOmega > 0.999999f) { s0 = 1.0f - t; s1 = t; }
    else {
        float omega = acos(clamp(cosOmega, -1.0f, 1.0f));
        float invSin = 1.0f / sin(omega);
        s0 = sin((1.0f - t) * omega) * invSin;
        s1 = sin(t * omega) * invSin;
    }
    return quat_norm(q0 * s0 + q1 * s1);
}

inline float3 compute_angular_velocity(float4 qPrev, float4 qGoal, float dt) {
    if (dt <= 1e-6f) return (float3)(0.0f);
    float rp[9], rg[9], rr[9];
    quat_to_mat3(qPrev, rp);
    quat_to_mat3(qGoal, rg);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            rr[i*3 + j] = (rp[0*3 + i]*rg[0*3 + j] + rp[1*3 + i]*rg[1*3 + j]) + rp[2*3 + i]*rg[2*3 + j];
        }
    }
    float4 dq = mat3_to_quat(rr);
    if (dq.w < 0.0f) dq = -dq;
    float vLenSq = (dq.x*dq.x + dq.y*dq.y) + dq.z*dq.z;
    if (vLenSq <= 1e-12f) return (float3)(0.0f);
    float vLen = sqrt(vLenSq);
    float angle = 2.0f * atan2(vLen, clamp(dq.w, -1.0f, 1.0f));
    return (float3)(dq.x, dq.y, dq.z) * (angle / (vLen * dt));
}

inline float3 m34_xform_pt(float3 v, Mat34 M) {
    return (float3)(
        ((v.x*M.r00 + v.y*M.r10) + v.z*M.r20) + M.tx,
        ((v.x*M.r01 + v.y*M.r11) + v.z*M.r21) + M.ty,
        ((v.x*M.r02 + v.y*M.r12) + v.z*M.r22) + M.tz
    );
}

inline Mat34 m34_mul(Mat34 A, Mat34 B) {
    Mat34 C;
    C.r00 = (A.r00*B.r00 + A.r01*B.r10) + A.r02*B.r20;
    C.r01 = (A.r00*B.r01 + A.r01*B.r11) + A.r02*B.r21;
    C.r02 = (A.r00*B.r02 + A.r01*B.r12) + A.r02*B.r22;
    C.r10 = (A.r10*B.r00 + A.r11*B.r10) + A.r12*B.r20;
    C.r11 = (A.r10*B.r01 + A.r11*B.r11) + A.r12*B.r21;
    C.r12 = (A.r10*B.r02 + A.r11*B.r12) + A.r12*B.r22;
    C.r20 = (A.r20*B.r00 + A.r21*B.r10) + A.r22*B.r20;
    C.r21 = (A.r20*B.r01 + A.r21*B.r11) + A.r22*B.r21;
    C.r22 = (A.r20*B.r02 + A.r21*B.r12) + A.r22*B.r22;
    C.tx  = ((A.tx *B.r00 + A.ty *B.r10) + A.tz *B.r20) + B.tx;
    C.ty  = ((A.tx *B.r01 + A.ty *B.r11) + A.tz *B.r21) + B.ty;
    C.tz  = ((A.tx *B.r02 + A.ty *B.r12) + A.tz *B.r22) + B.tz;
    return C;
}

inline float3 rot_m3_xform_pt(float3 v, const float* rm, float3 tr) {
    return (float3)(
        ((v.x*rm[0] + v.y*rm[3]) + v.z*rm[6]) + tr.x,
        ((v.x*rm[1] + v.y*rm[4]) + v.z*rm[7]) + tr.y,
        ((v.x*rm[2] + v.y*rm[5]) + v.z*rm[8]) + tr.z
    );
}

inline float scale_lr_val(float v, float s) {
    if (fabs(s - 1.0f) <= 1e-6f) return v;
    float av = fabs(v);
    if (av > 1e-4f && av < 1e10f) return v * s;
    return v;
}

inline float scale_link_stiff(float origStiff, float imSum, float cst, float s) {
    if (fabs(s - 1.0f) <= 1e-6f) return origStiff;
    float effDen = imSum * cst;
    float maxStiff = effDen > 1e-6f ? fmax(origStiff, 1.0f / effDen) : origStiff;
    return clamp(origStiff * s, 0.0f, maxStiff);
}

inline float scale_bend_stiff(float rawBs, float denom, float cst, float s) {
    if (fabs(s - 1.0f) <= 1e-6f) return rawBs;
    float absOrig = fabs(rawBs);
    float effDen = denom * cst;
    float maxAbs = effDen > 1e-6f ? fmax(absOrig, 1.0f / effDen) : absOrig;
    float scaledAbs = clamp(absOrig * s, 0.0f, maxAbs);
    return rawBs < 0.0f ? -scaledAbs : scaledAbs;
}

inline float scale_stretch_stiff(float origStiff, float cst, float s) {
    if (fabs(s - 1.0f) <= 1e-6f) return origStiff;
    float maxStiff = cst > 1e-4f ? fmax(origStiff, 1.0f / cst) : origStiff;
    return clamp(origStiff * s, 0.0f, maxStiff);
}

inline float3 ld3(__local const float* p, int i, int cap) {
    return (float3)(p[i], p[cap + i], p[2 * cap + i]);
}
inline void st3(__local float* p, int i, int cap, float3 v) {
    p[i] = v.x; p[cap + i] = v.y; p[2 * cap + i] = v.z;
}
inline float4 ld4(__local const float* p, int i, int cap) {
    return (float4)(p[i], p[cap + i], p[2 * cap + i], p[3 * cap + i]);
}
inline void st4(__local float* p, int i, int cap, float4 v) {
    p[i] = v.x; p[cap + i] = v.y; p[2 * cap + i] = v.z; p[3 * cap + i] = v.w;
}

// Single-constraint inline solvers on on-chip __local memory (v3.7 anisotropic + compLen + restCurv)
inline void solve_cmp_one(LinkItem lk, float cst, int doScaleStr, int doAnisoLink,
                          float strScale, float vertScale, float ringScale,
                          int doCompScale, float compLenScale,
                          __global const ParticleStatic* pStatic, __local float* lPos, int numP) {
    float3 pA = ld3(lPos, lk.a, numP);
    float3 pB = ld3(lPos, lk.b, numP);
    float3 d = pB - pA;
    float l = v3_len(d);
    if (l < 1e-7f) return;
    float compLen = doCompScale != 0 ? clamp(lk.compLen * compLenScale, 0.0f, 0.995f * lk.restLen) : lk.compLen;
    float tl = l > lk.restLen ? lk.restLen : (l < compLen ? compLen : l);
    if (tl == l) return;
    float imA = pStatic[lk.a].invMass;
    float imB = pStatic[lk.b].invMass;
    float effScale = doAnisoLink != 0 ? (strScale * (ringScale + (vertScale - ringScale) * lk.vertWeight)) : strScale;
    float stiff = doScaleStr != 0 ? scale_link_stiff(lk.stiffness, imA + imB, cst, effScale) : lk.stiffness;
    float3 dp = (d / l) * ((l - tl) * stiff * cst);
    if (imA > 0.0f) st3(lPos, lk.a, numP, pA + dp * imA);
    if (imB > 0.0f) st3(lPos, lk.b, numP, pB - dp * imB);
}

inline void solve_std_one(LinkItem lk, float cst, int doScaleStr, int doAnisoLink,
                          float strScale, float vertScale, float ringScale,
                          __global const ParticleStatic* pStatic, __local float* lPos, int numP) {
    float3 pA = ld3(lPos, lk.a, numP);
    float3 pB = ld3(lPos, lk.b, numP);
    float3 d = pB - pA;
    float l = v3_len(d);
    if (l < 1e-7f) return;
    float imA = pStatic[lk.a].invMass;
    float imB = pStatic[lk.b].invMass;
    float effScale = doAnisoLink != 0 ? (strScale * (ringScale + (vertScale - ringScale) * lk.vertWeight)) : strScale;
    float stiff = doScaleStr != 0 ? scale_link_stiff(lk.stiffness, imA + imB, cst, effScale) : lk.stiffness;
    float3 dp = (d / l) * ((l - lk.restLen) * stiff * cst);
    if (imA > 0.0f) st3(lPos, lk.a, numP, pA + dp * imA);
    if (imB > 0.0f) st3(lPos, lk.b, numP, pB - dp * imB);
}

inline void solve_bnd_one(BendItem lk, float cst, int useRest, int doClamp, float maxHSq,
                          int doScaleBnd, int doAnisoBnd, float bndScale, float bendVertScale, float bendHorizScale,
                          int doRestScale, float restCurvScale,
                          __global const ParticleStatic* pStatic, __local float* lPos, int numP) {
    float imA = pStatic[lk.a].invMass;
    float imB = pStatic[lk.b].invMass;
    float imC = pStatic[lk.c].invMass;
    float imD = pStatic[lk.d].invMass;
    float rawBs = lk.bendStiff;
    if (doScaleBnd != 0) {
        float denom = ((lk.wA*lk.wA*imA + lk.wB*lk.wB*imB) + lk.wC*lk.wC*imC) + lk.wD*lk.wD*imD;
        float effB = doAnisoBnd != 0 ? (bndScale * (bendHorizScale + (bendVertScale - bendHorizScale) * lk.hingeVertWeight)) : bndScale;
        rawBs = scale_bend_stiff(rawBs, denom, cst, effB);
    }
    float bs = rawBs * cst;
    float3 pA = ld3(lPos, lk.a, numP);
    float3 pB = ld3(lPos, lk.b, numP);
    float3 pC = ld3(lPos, lk.c, numP);
    float3 pD = ld3(lPos, lk.d, numP);
    float3 r = ((lk.wA*pA + lk.wB*pB) + lk.wC*pC) + lk.wD*pD;
    if (useRest != 0) {
        float3 eCA = pA - pC;
        float3 eCB = pB - pC;
        float3 eCD = pD - pC;
        float3 nC = cross(eCD, eCA);
        float3 nD = cross(eCB, eCD);
        float lenNC = v3_len(nC);
        float lenND = v3_len(nD);
        float baseSq = v3_dot(eCD, eCD);
        if (lenNC > 1e-7f && lenND > 1e-7f && baseSq > 1e-8f) {
            nC /= lenNC; nD /= lenND;
            float3 restOff = nC + nD;
            float roLen = v3_len(restOff);
            if (roLen > 1e-7f) restOff /= roLen;
            float curRC = (lenNC * lenND) / baseSq;
            float initRC = doRestScale != 0 ? (lk.restCurv * clamp(restCurvScale, 0.0f, 1.50f)) : lk.restCurv;
            if (doClamp != 0) {
                float rcProd = initRC * curRC;
                if (rcProd * rcProd > maxHSq) bs = 0.0f;
            }
            r += restOff * (initRC * curRC);
        }
    }
    if (imA > 0.0f) st3(lPos, lk.a, numP, pA + r * (bs * lk.wA * imA));
    if (imB > 0.0f) st3(lPos, lk.b, numP, pB + r * (bs * lk.wB * imB));
    if (imC > 0.0f) st3(lPos, lk.c, numP, pC + r * (bs * lk.wC * imC));
    if (imD > 0.0f) st3(lPos, lk.d, numP, pD + r * (bs * lk.wD * imD));
}

inline void solve_str_one(LinkItem lk, float cst, int doScaleStr, float effTetherScale,
                          __global const ParticleStatic* pStatic, __local float* lPos, int numP) {
    if (pStatic[lk.b].invMass <= 0.0f) return;
    float3 pA = ld3(lPos, lk.a, numP);
    float3 pB = ld3(lPos, lk.b, numP);
    float3 d = pB - pA;
    float l = v3_len(d);
    if (l < 1e-7f) return;
    float err = lk.restLen - l;
    if (err < 0.0f) {
        float stiff = doScaleStr != 0 ? scale_stretch_stiff(lk.stiffness, cst, effTetherScale) : lk.stiffness;
        st3(lPos, lk.b, numP, pB + (d / l) * (err * stiff * cst));
    }
}

void step_cloth_frame_wg(
    int lid, int wgSize, int frameIdx, int isSettle, int useColorParallel,
    int numP, int numFixed, int fixCap, int nCol, int colCap, int nExec, int numSolveIters,
    int adaptStiff, int useLandCol, float3 baseGrav,
    CandParams cp,
    __global const ParticleStatic* pStatic,
    __global const float* particleDepth,
    __global const int* fixedIdx,
    __global const int* colType,
    __global const int* colEnabled,
    __global const ExecStep* execSteps,
    __global const ColorRange* colorRanges,
    __global const LrItem* lrItems,
    __global const LinkItem* cmpItems,
    __global const LinkItem* stdItems,
    __global const BendItem* bndItems,
    __global const LinkItem* strItems,
    __global const float4* frameRefP,
    __global const float4* frameRefN,
    __global const float4* frameColGoalPos,
    __global const float4* frameColGoalRot,
    __global const TmFrame* frameTm,
    __local float* lPos,
    __local float* lPrev,
    __local float* lOldFix,
    __local float* lColPrevPos,
    __local float* lColPrevRot,
    __local float* lColLinVel,
    __local float* lColAngVel,
    __local float* lColSubPos,
    __local float* lColCapA,
    __local float* lColCapB,
    __local float* lColLocA,
    __local float* lColLocB,
    __local float* lColRadA,
    __local float* lColRadB,
    __local float* lTmShared,
    int* outLrLockThread,
    int recordColHits,
    __local uint* lColHits
) {
    const float dt = 1.0f / 60.0f;
    const int refBase = frameIdx * numP;
    const int colBase = frameIdx * colCap;

    // 1. Save previous fixed positions (parallel)
    for (int k = lid; k < numFixed; k += wgSize) {
        int fi = fixedIdx[k];
        st3(lOldFix, k, fixCap, ld3(lPos, fi, numP));
    }

    // 2. TransferMotion matrix prep on lid==0, broadcast via lTmShared
    if (lid == 0) {
        lTmShared[16] = 0.0f;
        if (isSettle == 0 && cp.tmEnabled != 0) {
            TmFrame tm = frameTm[frameIdx];
            if (tm.hasDelta != 0) {
                float3 deltaTrans = (float3)(tm.deltaTx, tm.deltaTy, tm.deltaTz);
                float4 deltaQ = (float4)(tm.dqX, tm.dqY, tm.dqZ, tm.dqW);
                float invDt = 60.0f;
                float tBlend = 0.0f;
                if (cp.tmTransEnabled != 0) {
                    float tVel = v3_len(deltaTrans) * invDt;
                    tBlend = cp.tmMinBlend;
                    if (tVel >= cp.tmMaxSpeed) tBlend = cp.tmMaxBlend;
                    else if (tVel > cp.tmMinSpeed) {
                        float rng = cp.tmMaxSpeed - cp.tmMinSpeed;
                        tBlend = cp.tmMinBlend + (rng > 1e-6f ? (cp.tmMaxBlend - cp.tmMinBlend) * (tVel - cp.tmMinSpeed) / rng : 0.0f);
                    }
                }
                float rBlend = 0.0f;
                if (cp.tmRotEnabled != 0) {
                    float vLenSq = (deltaQ.x*deltaQ.x + deltaQ.y*deltaQ.y) + deltaQ.z*deltaQ.z;
                    float rAngleRad = vLenSq > 1e-12f ? 2.0f * atan2(sqrt(vLenSq), clamp(deltaQ.w, -1.0f, 1.0f)) : 0.0f;
                    float rVelDeg = rAngleRad * invDt * 57.2957795f;
                    rBlend = cp.tmRotMinBlend;
                    if (rVelDeg >= cp.tmRotMaxSpeed) rBlend = cp.tmRotMaxBlend;
                    else if (rVelDeg > cp.tmRotMinSpeed) {
                        float rng = cp.tmRotMaxSpeed - cp.tmRotMinSpeed;
                        rBlend = cp.tmRotMinBlend + (rng > 1e-6f ? (cp.tmRotMaxBlend - cp.tmRotMinBlend) * (rVelDeg - cp.tmRotMinSpeed) / rng : 0.0f);
                    }
                }
                if (tBlend > 0.0f || rBlend > 0.0f) {
                    float4 blendQ = (float4)(0.0f, 0.0f, 0.0f, 1.0f);
                    if (rBlend > 0.0f) {
                        float vLenSq = (deltaQ.x*deltaQ.x + deltaQ.y*deltaQ.y) + deltaQ.z*deltaQ.z;
                        if (vLenSq > 1e-12f) {
                            float vLen = sqrt(vLenSq);
                            float halfAng = atan2(vLen, clamp(deltaQ.w, -1.0f, 1.0f)) * rBlend;
                            float s = sin(halfAng) / vLen;
                            blendQ = (float4)(deltaQ.x * s, deltaQ.y * s, deltaQ.z * s, cos(halfAng));
                        }
                    }
                    float bm[9];
                    quat_to_mat3(blendQ, bm);
                    Mat34 blendDeltaM;
                    blendDeltaM.r00 = bm[0]; blendDeltaM.r01 = bm[1]; blendDeltaM.r02 = bm[2];
                    blendDeltaM.r10 = bm[3]; blendDeltaM.r11 = bm[4]; blendDeltaM.r12 = bm[5];
                    blendDeltaM.r20 = bm[6]; blendDeltaM.r21 = bm[7]; blendDeltaM.r22 = bm[8];
                    blendDeltaM.tx = deltaTrans.x * tBlend;
                    blendDeltaM.ty = deltaTrans.y * tBlend;
                    blendDeltaM.tz = deltaTrans.z * tBlend;

                    Mat34 prevM;
                    prevM.r00 = tm.p00; prevM.r01 = tm.p01; prevM.r02 = tm.p02; prevM.tx = tm.ptx;
                    prevM.r10 = tm.p10; prevM.r11 = tm.p11; prevM.r12 = tm.p12; prevM.ty = tm.pty;
                    prevM.r20 = tm.p20; prevM.r21 = tm.p21; prevM.r22 = tm.p22; prevM.tz = tm.ptz;

                    Mat34 invPrevM;
                    invPrevM.r00 = tm.i00; invPrevM.r01 = tm.i01; invPrevM.r02 = tm.i02; invPrevM.tx = tm.itx;
                    invPrevM.r10 = tm.i10; invPrevM.r11 = tm.i11; invPrevM.r12 = tm.i12; invPrevM.ty = tm.ity;
                    invPrevM.r20 = tm.i20; invPrevM.r21 = tm.i21; invPrevM.r22 = tm.i22; invPrevM.tz = tm.itz;

                    Mat34 wm = m34_mul(m34_mul(invPrevM, blendDeltaM), prevM);
                    float4 wq = extract_unit_quat_m34(wm);
                    lTmShared[0]=wm.r00; lTmShared[1]=wm.r01; lTmShared[2]=wm.r02; lTmShared[3]=wm.tx;
                    lTmShared[4]=wm.r10; lTmShared[5]=wm.r11; lTmShared[6]=wm.r12; lTmShared[7]=wm.ty;
                    lTmShared[8]=wm.r20; lTmShared[9]=wm.r21; lTmShared[10]=wm.r22; lTmShared[11]=wm.tz;
                    lTmShared[12]=wq.x; lTmShared[13]=wq.y; lTmShared[14]=wq.z; lTmShared[15]=wq.w;
                    lTmShared[16] = 1.0f;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lTmShared[16] > 0.5f) {
        Mat34 wm;
        wm.r00=lTmShared[0]; wm.r01=lTmShared[1]; wm.r02=lTmShared[2]; wm.tx=lTmShared[3];
        wm.r10=lTmShared[4]; wm.r11=lTmShared[5]; wm.r12=lTmShared[6]; wm.ty=lTmShared[7];
        wm.r20=lTmShared[8]; wm.r21=lTmShared[9]; wm.r22=lTmShared[10]; wm.tz=lTmShared[11];
        float4 wq = (float4)(lTmShared[12], lTmShared[13], lTmShared[14], lTmShared[15]);
        for (int i = lid; i < numP; i += wgSize) {
            if (pStatic[i].invMass > 0.0f) st3(lPos, i, numP, m34_xform_pt(ld3(lPos, i, numP), wm));
            st3(lPrev, i, numP, m34_xform_pt(ld3(lPrev, i, numP), wm));
        }
        for (int k = lid; k < numFixed; k += wgSize) {
            st3(lOldFix, k, fixCap, m34_xform_pt(ld3(lOldFix, k, fixCap), wm));
        }
        for (int ci = lid; ci < nCol; ci += wgSize) {
            st3(lColPrevPos, ci, colCap, m34_xform_pt(ld3(lColPrevPos, ci, colCap), wm));
            st4(lColPrevRot, ci, colCap, quat_norm(quat_mul(wq, ld4(lColPrevRot, ci, colCap))));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // 3. Drive collidables & implicitSet velocities (parallel across nCol)
    for (int ci = lid; ci < nCol; ci += wgSize) {
        float3 gPos = frameColGoalPos[colBase + ci].xyz;
        float4 gRot = frameColGoalRot[colBase + ci];
        float3 pPos = ld3(lColPrevPos, ci, colCap);
        float4 pRot = ld4(lColPrevRot, ci, colCap);
        st3(lColLinVel, ci, colCap, (gPos - pPos) * 60.0f);
        st3(lColAngVel, ci, colCap, compute_angular_velocity(pRot, gRot, dt));
    }

    // 4. Substep parameters
    int subSteps = cp.subSteps > 0 ? cp.subSteps : 1;
    float timeSubStep = dt / (float)subSteps;
    float gDamp = cp.effDamping;
    float effDampInv = (gDamp >= 1.0f) ? 0.0f : ((gDamp <= 0.0f) ? 1.0f : pow(1.0f - gDamp, timeSubStep));
    float3 gDt2 = (baseGrav * cp.gravityScale) * (timeSubStep * timeSubStep);
    int preserveVel = (adaptStiff != 0 && subSteps != 1) ? 1 : 0;
    float cstNonLr = (adaptStiff != 0 && subSteps > 1) ? pow((float)subSteps, -1.725f) : 1.0f;
    int doScaleLr = (cp.hasV37Lr != 0 || fabs(cp.localRangeScale - 1.0f) > 1e-6f) ? 1 : 0;
    int doLrStiff = fabs(cp.lrStiffScale - 1.0f) > 1e-6f ? 1 : 0;
    int doAnisoLink = (fabs(cp.vertStiffScale - 1.0f) > 1e-6f || fabs(cp.ringStiffScale - 1.0f) > 1e-6f) ? 1 : 0;
    int doScaleLink = (doAnisoLink != 0 || fabs(cp.stretchScale - 1.0f) > 1e-6f) ? 1 : 0;
    int doCompScale = fabs(cp.compLenScale - 1.0f) > 1e-6f ? 1 : 0;
    float effTetherScale = cp.stretchScale * cp.tetherStiffScale;
    int doScaleTether = fabs(effTetherScale - 1.0f) > 1e-6f ? 1 : 0;
    int doAnisoBnd = (fabs(cp.bendVertScale - 1.0f) > 1e-6f || fabs(cp.bendHorizScale - 1.0f) > 1e-6f) ? 1 : 0;
    int doScaleBnd = (doAnisoBnd != 0 || fabs(cp.bendScale - 1.0f) > 1e-6f) ? 1 : 0;
    int doRestScale = fabs(cp.restCurvScale - 1.0f) > 1e-6f ? 1 : 0;
    int doRadDelta = fabs(cp.particleRadiusDeltaM) > 1e-7f ? 1 : 0;
    int doFricScale = fabs(cp.frictionScale - 1.0f) > 1e-6f ? 1 : 0;

    // 5. Substep loop
    for (int sub = 0; sub < subSteps; sub++) {
        float blend = (float)(sub + 1) / (float)subSteps;

        // 5a. Step collidables forward (parallel)
        for (int ci = lid; ci < nCol; ci += wgSize) {
            float3 pPos = ld3(lColPrevPos, ci, colCap);
            float4 pRot = ld4(lColPrevRot, ci, colCap);
            float3 gPos = frameColGoalPos[colBase + ci].xyz;
            float4 gRot = frameColGoalRot[colBase + ci];
            float3 sPos = mix(pPos, gPos, blend);
            float4 sRot = quat_slerp(pRot, gRot, blend);
            st3(lColSubPos, ci, colCap, sPos);
            int ct = colType[ci];
            if (ct >= 0) {
                float sm[9];
                quat_to_mat3(sRot, sm);
                float3 wA = rot_m3_xform_pt(ld3(lColLocA, ci, colCap), sm, sPos);
                st3(lColCapA, ci, colCap, wA);
                if (ct == 2 || ct == 1) {
                    float3 wB = rot_m3_xform_pt(ld3(lColLocB, ci, colCap), sm, sPos);
                    st3(lColCapB, ci, colCap, wB);
                } else {
                    st3(lColCapB, ci, colCap, wA);
                }
            }
        }

        // 5b. Interpolate fixed particles (parallel)
        for (int k = lid; k < numFixed; k += wgSize) {
            int fIdx = fixedIdx[k];
            float3 interp = mix(ld3(lOldFix, k, fixCap), frameRefP[refBase + fIdx].xyz, blend);
            st3(lPrev, fIdx, numP, interp);
            st3(lPos, fIdx, numP, interp);
        }

        // 5c. Verlet integration (parallel)
        for (int i = lid; i < numP; i += wgSize) {
            if (pStatic[i].invMass > 0.0f) {
                float3 cur = ld3(lPos, i, numP);
                float3 prv = ld3(lPrev, i, numP);
                st3(lPrev, i, numP, cur);
                st3(lPos, i, numP, cur + (cur - prv) * effDampInv + gDt2);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 5d. Ordered constraint & collision solve
        for (int iter = 0; iter < numSolveIters; iter++) {
            for (int eIdx = 0; eIdx < nExec; eIdx++) {
                ExecStep es = execSteps[eIdx];
                if (es.type == -1) {
                    // Coalesced consecutive collision passes (100% parallel across numP + early-out when no hit!)
                    int nPasses = es.count > 0 ? es.count : 1;
                    for (int i = lid; i < numP; i += wgSize) {
                        ParticleStatic ps = pStatic[i];
                        if (ps.invMass == 0.0f) continue;
                        float3 posI = ld3(lPos, i, numP);
                        float3 prevI = ld3(lPrev, i, numP);
                        float3 refNI = frameRefN[refBase + i].xyz;
                        uint mask = ps.colMask;
                        float pr = doRadDelta != 0 ? fmax(0.005f, ps.radius + cp.particleRadiusDeltaM) : ps.radius;
                        float fric = doFricScale != 0 ? clamp(ps.friction * cp.frictionScale, 0.0f, 1.0f) : clamp(ps.friction, 0.0f, 1.0f);

                        for (int pass = 0; pass < nPasses; pass++) {
                            int anyHit = 0;
                            for (int ci = 0; ci < nCol; ci++) {
                                if (colEnabled[ci] == 0) continue;
                                if ((mask & (1u << ci)) == 0u) continue;
                                int ct = colType[ci];
                                if (ct < 0) continue;

                                float3 capA = ld3(lColCapA, ci, colCap);
                                float3 capB = ld3(lColCapB, ci, colCap);
                                float radA = lColRadA[ci];
                                float radB = lColRadB[ci];

                                int hit = 0;
                                float3 newP = posI;
                                float3 dir = (float3)(0.0f, 1.0f, 0.0f);

                                if (ct == 2) {
                                    float rS = radA + pr;
                                    float rB = radB + pr;
                                    float3 ab = capB - capA;
                                    float L = v3_len(ab);
                                    if (L < 1e-6f) {
                                        float r = fmax(rS, rB);
                                        float3 diff0 = posI - capA;
                                        float d2 = v3_dot(diff0, diff0);
                                        if (d2 < r * r) {
                                            float d = sqrt(d2);
                                            dir = d > 1e-5f ? (diff0 / d) : refNI;
                                            newP = capA + dir * r;
                                            hit = 1;
                                        }
                                    } else {
                                        float3 axis = ab / L;
                                        float sinT = clamp((rB - rS) / L, -0.999f, 0.999f);
                                        float cosT = sqrt(fmax(1e-6f, 1.0f - sinT * sinT));
                                        float tanT = sinT / cosT;
                                        float3 v = posI - capA;
                                        float h = v3_dot(v, axis);
                                        float3 perp = v - axis * h;
                                        float rho = v3_len(perp);
                                        float sProj = h + rho * tanT;
                                        if (sProj <= 0.0f) {
                                            float d2 = v3_dot(v, v);
                                            if (d2 < rS * rS) {
                                                float d = sqrt(d2);
                                                dir = d > 1e-5f ? (v / d) : refNI;
                                                newP = capA + dir * rS;
                                                hit = 1;
                                            }
                                        } else if (sProj >= L) {
                                            float3 vb = posI - capB;
                                            float d2 = v3_dot(vb, vb);
                                            if (d2 < rB * rB) {
                                                float d = sqrt(d2);
                                                dir = d > 1e-5f ? (vb / d) : refNI;
                                                newP = capB + dir * rB;
                                                hit = 1;
                                            }
                                        } else {
                                            float sd = rho * cosT - h * sinT - rS;
                                            if (sd < 0.0f) {
                                                float3 uPerp;
                                                if (rho > 1e-5f) uPerp = perp / rho;
                                                else {
                                                    float3 fn = refNI - axis * v3_dot(refNI, axis);
                                                    if (v3_dot(fn, fn) > 1e-6f) uPerp = v3_norm(fn);
                                                    else {
                                                        float3 axF = fabs(axis.x) < 0.9f ? (float3)(1.0f, 0.0f, 0.0f) : (float3)(0.0f, 1.0f, 0.0f);
                                                        uPerp = v3_norm(cross(axis, axF));
                                                    }
                                                }
                                                dir = v3_norm(uPerp * cosT - axis * sinT);
                                                newP = posI - dir * sd;
                                                hit = 1;
                                            }
                                        }
                                    }
                                } else if (ct == 1) {
                                    float rad = radA + pr;
                                    float3 ab = capB - capA;
                                    float l2 = v3_dot(ab, ab);
                                    float t = l2 > 1e-8f ? clamp(v3_dot(posI - capA, ab) / l2, 0.0f, 1.0f) : 0.0f;
                                    float3 closest = capA + ab * t;
                                    float3 diff = posI - closest;
                                    float dist2 = v3_dot(diff, diff);
                                    if (dist2 < rad * rad) {
                                        float d = sqrt(dist2);
                                        dir = d > 1e-5f ? (diff / d) : refNI;
                                        newP = closest + dir * rad;
                                        hit = 1;
                                    }
                                } else if (ct == 0) {
                                    float rad = radA + pr;
                                    float3 diff = posI - capA;
                                    float dist2 = v3_dot(diff, diff);
                                    if (dist2 < rad * rad) {
                                        float d = sqrt(dist2);
                                        dir = d > 1e-5f ? (diff / d) : refNI;
                                        newP = capA + dir * rad;
                                        hit = 1;
                                    }
                                }

                                if (hit != 0) {
                                    if (recordColHits != 0) atomic_inc(&lColHits[ci]);
                                    float pen = v3_len(newP - posI);
                                    if (pen > 1e-5f) {
                                        anyHit = 1;
                                        if (fric > 0.0f) {
                                            float3 lv = ld3(lColLinVel, ci, colCap);
                                            float3 av = ld3(lColAngVel, ci, colCap);
                                            float3 sPos = ld3(lColSubPos, ci, colCap);
                                            float3 contactPoint = newP - dir * pr;
                                            float3 contactVel = lv + cross(av, contactPoint - sPos);
                                            float3 tangDisp = (newP - prevI) - timeSubStep * contactVel;
                                            tangDisp -= v3_dot(tangDisp, dir) * dir;
                                            prevI += fric * tangDisp;
                                        }
                                    }
                                    posI = newP;
                                }
                            }
                            if (useLandCol != 0 && posI.y < 0.004f) {
                                posI.y = 0.004f;
                            }
                            if (anyHit == 0) break;
                        }
                        st3(lPos, i, numP, posI);
                        st3(lPrev, i, numP, prevI);
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                    continue;
                }

                float cst = (es.type == 1)
                    ? ((adaptStiff != 0 && subSteps > 1) ? ((sub == subSteps - 1) ? 1.0f : 0.0f) : 1.0f)
                    : cstNonLr;
                if (cst <= 0.0f) continue;

                if (es.type == 1) {
                    // LocalRange: always parallel per conflict-free color bucket (normally 1 bucket!)
                    float baseLrStiff = doLrStiff != 0 ? clamp(es.param0 * cp.lrStiffScale, 0.05f, 1.0f) : es.param0;
                    float lrStiff = baseLrStiff * cst;
                    int doNorm = (es.flags & 1);
                    int isCyl = (es.flags & 2);
                    for (int cb = 0; cb < es.colorCount; cb++) {
                        ColorRange cr = colorRanges[es.colorStart + cb];
                        for (int k = cr.start + lid; k < cr.start + cr.count; k += wgSize) {
                            LrItem lc = lrItems[k];
                            int pi = lc.particleIdx;
                            int ri = lc.refIdx;
                            float maxD = lc.maxDist, minN = lc.minNorm, maxN = lc.maxNorm;
                            if (doScaleLr != 0) {
                                if (cp.hasV37Lr != 0) {
                                    float depth = particleDepth[pi];
                                    float depthMul = clamp(1.0f + cp.lrDepthSlope * (depth - 0.5f), 0.55f, 1.55f);
                                    float secScale = (lc.wFront * cp.lrFrontScale + lc.wSide * cp.lrSideScale) + lc.wBack * cp.lrBackScale;
                                    maxD = scale_lr_val(maxD, cp.localRangeScale * depthMul * secScale);
                                    if (fabs(lc.maxDist) > 1e-4f) {
                                        int changedN = 0;
                                        if (fabs(cp.lrMinNDeltaM) > 1e-7f && fabs(minN) < 1e10f) { minN += cp.lrMinNDeltaM; changedN = 1; }
                                        if (fabs(cp.lrMaxNDeltaM) > 1e-7f && fabs(maxN) < 1e10f) { maxN += cp.lrMaxNDeltaM; changedN = 1; }
                                        if (changedN != 0 && fabs(minN) < 1e10f && fabs(maxN) < 1e10f && minN > maxN - 0.002f) {
                                            float mid = 0.5f * (minN + maxN);
                                            minN = mid - 0.001f;
                                            maxN = mid + 0.001f;
                                        }
                                    }
                                } else {
                                    maxD = scale_lr_val(maxD, cp.localRangeScale);
                                    minN = scale_lr_val(minN, cp.localRangeScale);
                                    maxN = scale_lr_val(maxN, cp.localRangeScale);
                                }
                            }
                            float3 rP = frameRefP[refBase + ri].xyz;
                            float3 rN = frameRefN[refBase + ri].xyz;
                            float3 outP = ld3(lPos, pi, numP);
                            float3 origVel = outP - ld3(lPrev, pi, numP);
                            int locked = 0;

                            if (doNorm == 0) {
                                float3 diff = outP - rP;
                                float dist = v3_len(diff);
                                if (dist > 1e-7f) {
                                    float err = (maxD - dist) * lrStiff;
                                    if (err < 0.0f) { outP += (diff / dist) * err; locked = 1; }
                                }
                            } else if (isCyl == 0) {
                                float3 diff = outP - rP;
                                float dist = v3_len(diff);
                                float3 dir = dist > 1e-7f ? (diff / dist) : (float3)(0.0f);
                                float err = (maxD - dist) * lrStiff;
                                if (err < 0.0f) { outP += dir * err; dist += err; locked = 1; }
                                float normalDist = dist * v3_dot(dir, rN);
                                float minErr = normalDist - minN;
                                if (minErr < 0.0f) { outP -= rN * minErr; locked = 1; }
                                float maxErr = maxN - normalDist;
                                if (maxErr < 0.0f) { outP += rN * maxErr; locked = 1; }
                            } else {
                                float3 diff = outP - rP;
                                float normalDist = v3_dot(diff, rN);
                                float3 center = rP + rN * normalDist;
                                float3 dc = outP - center;
                                float distC = v3_len(dc);
                                if (distC > 1e-7f) {
                                    float err = (maxD - distC) * lrStiff;
                                    if (err < 0.0f) { outP += (dc / distC) * err; locked = 1; }
                                }
                                float minErr = (normalDist - minN) * lrStiff;
                                if (minErr < 0.0f) { outP -= rN * minErr; locked = 1; }
                                float maxErr = (maxN - normalDist) * lrStiff;
                                if (maxErr < 0.0f) { outP += rN * maxErr; locked = 1; }
                            }
                            if (locked != 0 && sub == subSteps - 1 && iter == numSolveIters - 1) (*outLrLockThread)++;
                            st3(lPos, pi, numP, outP);
                            if (preserveVel != 0) st3(lPrev, pi, numP, outP - origVel);
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                } else if (useColorParallel != 0) {
                    // Full-parallel Graph-Colored Gauss-Seidel across all WG threads!
                    for (int cb = 0; cb < es.colorCount; cb++) {
                        ColorRange cr = colorRanges[es.colorStart + cb];
                        if (es.type == 2) {
                            for (int k = cr.start + lid; k < cr.start + cr.count; k += wgSize)
                                solve_cmp_one(cmpItems[k], cst, doScaleLink, doAnisoLink, cp.stretchScale, cp.vertStiffScale, cp.ringStiffScale, doCompScale, cp.compLenScale, pStatic, lPos, numP);
                        } else if (es.type == 3) {
                            for (int k = cr.start + lid; k < cr.start + cr.count; k += wgSize)
                                solve_std_one(stdItems[k], cst, doScaleLink, doAnisoLink, cp.stretchScale, cp.vertStiffScale, cp.ringStiffScale, pStatic, lPos, numP);
                        } else if (es.type == 4) {
                            int useRest = (es.flags & 1), doClamp = (es.flags & 2);
                            for (int k = cr.start + lid; k < cr.start + cr.count; k += wgSize)
                                solve_bnd_one(bndItems[k], cst, useRest, doClamp, es.param0, doScaleBnd, doAnisoBnd, cp.bendScale, cp.bendVertScale, cp.bendHorizScale, doRestScale, cp.restCurvScale, pStatic, lPos, numP);
                        } else if (es.type == 5) {
                            for (int k = cr.start + lid; k < cr.start + cr.count; k += wgSize)
                                solve_str_one(strItems[k], cst, doScaleTether, effTetherScale, pStatic, lPos, numP);
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                } else {
                    // Strict authored serial order on lid==0 in on-chip __local memory
                    if (lid == 0) {
                        int endOff = es.offset + es.count;
                        if (es.type == 2) {
                            for (int k = es.offset; k < endOff; k++)
                                solve_cmp_one(cmpItems[k], cst, doScaleLink, doAnisoLink, cp.stretchScale, cp.vertStiffScale, cp.ringStiffScale, doCompScale, cp.compLenScale, pStatic, lPos, numP);
                        } else if (es.type == 3) {
                            for (int k = es.offset; k < endOff; k++)
                                solve_std_one(stdItems[k], cst, doScaleLink, doAnisoLink, cp.stretchScale, cp.vertStiffScale, cp.ringStiffScale, pStatic, lPos, numP);
                        } else if (es.type == 4) {
                            int useRest = (es.flags & 1), doClamp = (es.flags & 2);
                            for (int k = es.offset; k < endOff; k++)
                                solve_bnd_one(bndItems[k], cst, useRest, doClamp, es.param0, doScaleBnd, doAnisoBnd, cp.bendScale, cp.bendVertScale, cp.bendHorizScale, doRestScale, cp.restCurvScale, pStatic, lPos, numP);
                        } else if (es.type == 5) {
                            for (int k = es.offset; k < endOff; k++)
                                solve_str_one(strItems[k], cst, doScaleTether, effTetherScale, pStatic, lPos, numP);
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
        }
    }

    // 6. Save collidable history (parallel)
    for (int ci = lid; ci < nCol; ci += wgSize) {
        st3(lColPrevPos, ci, colCap, frameColGoalPos[colBase + ci].xyz);
        st4(lColPrevRot, ci, colCap, frameColGoalRot[colBase + ci]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

__kernel void cloth_batch_solve_wg(
    /* 0..5   */ int numCands, int numP, int numFixed, int nDyn, int nHem, int nCol,
    /* 6..9   */ int nExec, int nClips, int totalFrames, int restFrameIdx,
    /* 10..14 */ int numSolveIters, int adaptStiff, int useLandCol, int dumpMode, int useColorParallel,
    /* 15..17 */ float gravX, float gravY, float gravZ,
    /* 18..20 */ int nVisEdges, int nEvalFrames, int evalSimOutMode,
    /* 21..26 */ __global const ParticleStatic* pStatic, __global const int* fixedIdx, __global const int* dynIdx, __global const int* hemIdx, __global const int* colType, __global const int* colEnabled,
    /* 27..33 */ __global const ExecStep* execSteps, __global const ColorRange* colorRanges, __global const LrItem* lrItems, __global const LinkItem* cmpItems, __global const LinkItem* stdItems, __global const BendItem* bndItems, __global const LinkItem* strItems,
    /* 34..39 */ __global const ClipDesc* clips, __global const float4* frameRefP, __global const float4* frameRefN, __global const float4* frameColGoalPos, __global const float4* frameColGoalRot, __global const TmFrame* frameTm,
    /* 40..44 */ __global const Mat34* frameInvRoot, __global const float4* framePelvisGround, __global const float4* authoredRestPos, __global const float4* authoredRestNorm, __global const int* taskClipMap,
    /* 45..48 */ __global const int* particleSideSign, __global const VisEdge* visualEdges, __global const float* frameRefFloorY, __global const int* frameToEvalIdx,
    /* 49..52 */ __global const CandParams* candParams, __global const CandColGeom* candColGeom, __global float4* kinScratch, __global RestStats* outRestStats,
    /* 53..56 */ __global ClipStats* outClipStats, __global float* outRestBulgeDyn, __global float4* outDumpRest, __global float4* outDumpFrames,
    /* 57..59 */ __global uint* outClipHists, __global float4* outEvalSimPos, __local float* lmem,
    /* 60..66 */ int nVertEdges, int nSimDihedral, int nSimZoneTris,
    __global const VertEdge* vertEdges, __global const SimDihedralEdge* simDihedralEdges,
    __global const SimZoneTri* simZoneTris, __global const float* simZoneRestArea,
    /* 67..70 */ __global const float* particleDepth, int nLimbProbes,
    __global const float4* frameProbePos, __global const float4* frameProbeAxis,
    /* 71..72 */ __global uint* outClipColHits, __global uint* outClipColLimbBlame
) {
    int wgId = (int)get_group_id(0);
    int lid = (int)get_local_id(0);
    int wgSize = (int)get_local_size(0);
    int nTasks = nClips + 1;
    int slot = wgId / numCands;
    int cid = wgId - slot * numCands;
    if (cid < 0 || cid >= numCands || slot < 0 || slot >= nTasks) return;

    int cIdx = taskClipMap[slot];
    int fixCap = numFixed > 0 ? numFixed : 1;
    int colCap = nCol > 0 ? nCol : 1;

    // Partition dynamic on-chip __local memory
    __local float* ptr = lmem;
    __local float* lPos = ptr;        ptr += 3 * numP;
    __local float* lPrev = ptr;       ptr += 3 * numP;
    __local float* lOldFix = ptr;     ptr += 3 * fixCap;
    __local float* lColPrevPos = ptr; ptr += 3 * colCap;
    __local float* lColPrevRot = ptr; ptr += 4 * colCap;
    __local float* lColLinVel = ptr;  ptr += 3 * colCap;
    __local float* lColAngVel = ptr;  ptr += 3 * colCap;
    __local float* lColSubPos = ptr;  ptr += 3 * colCap;
    __local float* lColCapA = ptr;    ptr += 3 * colCap;
    __local float* lColCapB = ptr;    ptr += 3 * colCap;
    __local float* lColLocA = ptr;    ptr += 3 * colCap;
    __local float* lColLocB = ptr;    ptr += 3 * colCap;
    __local float* lColRadA = ptr;    ptr += colCap;
    __local float* lColRadB = ptr;    ptr += colCap;
    __local float* lTmShared = ptr;   ptr += 20; // [0..16]=TM, [17..19]=pad
    __local float* lRed = ptr;        ptr += wgSize;
    // [616]: [0..63]=jitter(1mm), [64..127]=visStretch(0.80+0.04), [128..191]=hemLift(25mm),
    // [192..223]=minZoneArea(0.04), [224..287]=dynArea(0.80+0.04), [288..351]=dynZoneMax(0.80+0.04),
    // [352..415]=ringStretch(0.80+0.10), [416..615]=limbExpMm(1.0mm, 200 bins) [Antigravity]
    __local uint* lHist = (__local uint*)ptr; ptr += 616;
    __local uint* lColHits = (__local uint*)ptr; ptr += colCap;
    __local uint* lColLimbBlame = (__local uint*)ptr;

    CandParams cp = candParams[cid];
    float3 baseGrav = (float3)(gravX, gravY, gravZ);

    // Load this candidate's patched collider geometry into on-chip __local memory once
    for (int ci = lid; ci < nCol; ci += wgSize) {
        CandColGeom cg = candColGeom[cid * colCap + ci];
        st3(lColLocA, ci, colCap, (float3)(cg.ax, cg.ay, cg.az));
        st3(lColLocB, ci, colCap, (float3)(cg.bx, cg.by, cg.bz));
        lColRadA[ci] = cg.radA;
        lColRadB[ci] = cg.radB;
    }

    int dummyLr = 0;

    // --- Task Type A (cIdx < 0): 30-step bind-pose settle for anti-balloon rest bulge ---
    if (cIdx < 0) {
        int rBase = restFrameIdx * numP;
        int rcBase = restFrameIdx * colCap;
        for (int i = lid; i < numP; i += wgSize) {
            float3 rp = frameRefP[rBase + i].xyz;
            st3(lPos, i, numP, rp);
            st3(lPrev, i, numP, rp);
        }
        for (int ci = lid; ci < nCol; ci += wgSize) {
            st3(lColPrevPos, ci, colCap, frameColGoalPos[rcBase + ci].xyz);
            st4(lColPrevRot, ci, colCap, frameColGoalRot[rcBase + ci]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int s = 0; s < 30; s++) {
            step_cloth_frame_wg(
                lid, wgSize, restFrameIdx, 1, useColorParallel,
                numP, numFixed, fixCap, nCol, colCap, nExec, numSolveIters,
                adaptStiff, useLandCol, baseGrav, cp,
                pStatic, particleDepth, fixedIdx, colType, colEnabled, execSteps, colorRanges,
                lrItems, cmpItems, stdItems, bndItems, strItems,
                frameRefP, frameRefN, frameColGoalPos, frameColGoalRot, frameTm,
                lPos, lPrev, lOldFix, lColPrevPos, lColPrevRot, lColLinVel, lColAngVel,
                lColSubPos, lColCapA, lColCapB, lColLocA, lColLocB, lColRadA, lColRadB, lTmShared,
                &dummyLr, 0, lColHits
            );
        }

        if (dumpMode != 0) {
            long dOff = (long)cid * (long)numP;
            for (int i = lid; i < numP; i += wgSize) {
                float3 p = ld3(lPos, i, numP);
                outDumpRest[dOff + i] = (float4)(p.x, p.y, p.z, 0.0f);
            }
        }

        float localBSum = 0.0f, localBMax = 0.0f;
        float localInSum = 0.0f, localInMax = 0.0f;
        long rbOff = (long)cid * (long)(nDyn > 0 ? nDyn : 1);
        for (int k = lid; k < nDyn; k += wgSize) {
            int pi = dynIdx[k];
            float3 p = ld3(lPos, pi, numP);
            float signedMm = v3_dot(p - authoredRestPos[pi].xyz, authoredRestNorm[pi].xyz) * 1000.0f;
            float outMm = fmax(0.0f, signedMm);
            float inMm = fmax(0.0f, -signedMm);
            localBSum += outMm;
            if (outMm > localBMax) localBMax = outMm;
            localInSum += inMm;
            if (inMm > localInMax) localInMax = inMm;
            outRestBulgeDyn[rbOff + k] = outMm;
        }
        lRed[lid] = localBSum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) {
            if (lid < off) lRed[lid] += lRed[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float restBulgeMeanMm = (nDyn > 0) ? (lRed[0] / (float)nDyn) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        lRed[lid] = localBMax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) {
            if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float restBulgeMaxMm = lRed[0];
        barrier(CLK_LOCAL_MEM_FENCE);
        lRed[lid] = localInSum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) {
            if (lid < off) lRed[lid] += lRed[lid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float restIndentMeanMm = (nDyn > 0) ? (lRed[0] / (float)nDyn) : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        lRed[lid] = localInMax;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) {
            if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float restIndentMaxMm = lRed[0];
        if (lid == 0) {
            RestStats rs;
            rs.restBulgeMeanMm = restBulgeMeanMm;
            rs.restBulgeMaxMm = restBulgeMaxMm;
            rs.restIndentMeanMm = restIndentMeanMm;
            rs.restIndentMaxMm = restIndentMaxMm;
            outRestStats[cid] = rs;
        }
        return;
    }

    // --- Task Type B (cIdx >= 0): Single clip 30-step settle (or smooth stand->pose warmup) + 60Hz simulation ---
    ClipDesc cl = clips[cIdx];
    int f0 = cl.startFrame;
    int r0Base = f0 * numP;
    int wInit = (cl.warmupCount > 0 && cl.warmupStart >= 0) ? cl.warmupStart : f0;
    int wInitR = wInit * numP;
    int wInitC = wInit * colCap;

    for (int i = lid; i < numP; i += wgSize) {
        float3 rp = frameRefP[wInitR + i].xyz;
        st3(lPos, i, numP, rp);
        st3(lPrev, i, numP, rp);
    }
    for (int ci = lid; ci < nCol; ci += wgSize) {
        st3(lColPrevPos, ci, colCap, frameColGoalPos[wInitC + ci].xyz);
        st4(lColPrevRot, ci, colCap, frameColGoalRot[wInitC + ci]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (cl.warmupCount > 0 && cl.warmupStart >= 0) {
        for (int s = 0; s < cl.warmupCount; s++) {
            step_cloth_frame_wg(
                lid, wgSize, cl.warmupStart + s, 0, useColorParallel,
                numP, numFixed, fixCap, nCol, colCap, nExec, numSolveIters,
                adaptStiff, useLandCol, baseGrav, cp,
                pStatic, particleDepth, fixedIdx, colType, colEnabled, execSteps, colorRanges,
                lrItems, cmpItems, stdItems, bndItems, strItems,
                frameRefP, frameRefN, frameColGoalPos, frameColGoalRot, frameTm,
                lPos, lPrev, lOldFix, lColPrevPos, lColPrevRot, lColLinVel, lColAngVel,
                lColSubPos, lColCapA, lColCapB, lColLocA, lColLocB, lColRadA, lColRadB, lTmShared,
                &dummyLr, 0, lColHits
            );
        }
    } else {
        for (int s = 0; s < 30; s++) {
            step_cloth_frame_wg(
                lid, wgSize, f0, 1, useColorParallel,
                numP, numFixed, fixCap, nCol, colCap, nExec, numSolveIters,
                adaptStiff, useLandCol, baseGrav, cp,
                pStatic, particleDepth, fixedIdx, colType, colEnabled, execSteps, colorRanges,
                lrItems, cmpItems, stdItems, bndItems, strItems,
                frameRefP, frameRefN, frameColGoalPos, frameColGoalRot, frameTm,
                lPos, lPrev, lOldFix, lColPrevPos, lColPrevRot, lColLinVel, lColAngVel,
                lColSubPos, lColCapA, lColCapB, lColLocA, lColLocB, lColRadA, lColRadB, lTmShared,
                &dummyLr, 0, lColHits
            );
        }
    }

    long kinBase = ((long)cid * (long)nClips + (long)slot) * 3L * (long)numP;
    __global float4* gU0 = kinScratch + kinBase;
    __global float4* gUPrev = kinScratch + kinBase + (long)numP;
    __global float4* gUPrev2 = kinScratch + kinBase + 2L * (long)numP;

    Mat34 invR0 = frameInvRoot[f0];
    for (int k = lid; k < nDyn; k += wgSize) {
        int pi = dynIdx[k];
        float3 p0 = m34_xform_pt(ld3(lPos, pi, numP), invR0);
        float3 r0 = m34_xform_pt(frameRefP[r0Base + pi].xyz, invR0);
        float4 u0 = (float4)(p0 - r0, 0.0f);
        gU0[pi] = u0; gUPrev[pi] = u0; gUPrev2[pi] = u0;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    // Clear per-clip lightweight histograms + collider blame counters in on-chip __local memory
    for (int hi = lid; hi < 616; hi += wgSize) lHist[hi] = 0u;
    for (int ci = lid; ci < colCap; ci += wgSize) { lColHits[ci] = 0u; lColLimbBlame[ci] = 0u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Thread-local accumulators for this (cid, cIdx)
    float tMotionLagSum = 0.0f, tMotionOffSum = 0.0f, tMotionVelSum = 0.0f, tIdleJitSum = 0.0f;
    float tMaxPelvis = 0.0f, tJitterMax = 0.0f, tIdleJitMax = 0.0f;
    int tLrLock = 0;
    int tTailCrossCnt = 0, tTailSideTotal = 0;
    int tVisFoldCnt = 0, tVisExtStretchCnt = 0, tVisEdgeTotal = 0;
    int tHemInvCnt = 0, tHemInvTotal = 0;
    float tHemInvMaxMm = 0.0f;
    int tSimCreaseCnt = 0, tSimDihedralTotal = 0;
    int gSimCreasePeak = 0, gSimZoneBunchFrames = 0, gSimZoneEvalFrames = 0;
    float gSimZoneMinRatio = 1.0f;
    int gPopFrames = 0;
    int gPopPeakFrame = -1, gDynAreaPeakFrame = -1;
    int tRingPeakFrame = -1, tLimbPeakFrame = -1;
    float gPopMaxMm = 0.0f, gDynAreaMaxRatio = 1.0f, gDynZoneMaxRatio = 1.0f;
    int tRingTearCnt = 0, tRingEdgeTotal = 0;
    float tRingStretchMax = 1.0f;
    int tLimbExpCnt = 0, tLimbExpTotal = 0;
    float tLimbExpMaxMm = 0.0f;
    int gNanFrames = 0, gGroundPenFrames = 0, gGroundExFrames = 0;
    float gGroundPenMax = 0.0f, gGroundExMax = 0.0f, gHemLiftMax = 0.0f;
    int gMotionFrames = 0, gIdleFrames = 0, gRunFrames = 0;
    int gMotionStepFrames = 0, gIdleStepFrames = 0;

    int tailStart = cl.numFrames > 12 ? (cl.numFrames - 12) : 0;
    float tTailSqSum = 0.0f;
    int tTailCnt = 0;

    for (int f = 0; f < cl.numFrames; f++) {
        int gf = f0 + f;
        step_cloth_frame_wg(
            lid, wgSize, gf, 0, useColorParallel,
            numP, numFixed, fixCap, nCol, colCap, nExec, numSolveIters,
            adaptStiff, useLandCol, baseGrav, cp,
            pStatic, particleDepth, fixedIdx, colType, colEnabled, execSteps, colorRanges,
            lrItems, cmpItems, stdItems, bndItems, strItems,
            frameRefP, frameRefN, frameColGoalPos, frameColGoalRot, frameTm,
            lPos, lPrev, lOldFix, lColPrevPos, lColPrevRot, lColLinVel, lColAngVel,
            lColSubPos, lColCapA, lColCapB, lColLocA, lColLocB, lColRadA, lColRadB, lTmShared,
            &tLrLock, (cl.isIdle == 0) ? 1 : 0, lColHits
        );

        if (dumpMode != 0) {
            long fBase = ((long)cid * (long)totalFrames + (long)gf) * (long)numP;
            for (int i = lid; i < numP; i += wgSize) {
                float3 p = ld3(lPos, i, numP);
                outDumpFrames[fBase + i] = (float4)(p.x, p.y, p.z, 0.0f);
            }
        }
        if (evalSimOutMode != 0) {
            int ef = frameToEvalIdx[gf];
            if (ef >= 0) {
                long eBase = ((long)cid * (long)nEvalFrames + (long)ef) * (long)numP;
                for (int i = lid; i < numP; i += wgSize) {
                    float3 p = ld3(lPos, i, numP);
                    outEvalSimPos[eBase + i] = (float4)(p.x, p.y, p.z, 0.0f);
                }
            }
        }

        Mat34 invR = frameInvRoot[gf];
        float4 pg = framePelvisGround[gf];
        float3 pelvis = pg.xyz;
        float groundY = pg.w;
        float refFloorY = frameRefFloorY[gf];
        int rfBase = gf * numP;
        int localExp = 0;
        float localMinY = 1e9f;
        float localMaxStepMm = 0.0f;

        for (int k = lid; k < nDyn; k += wgSize) {
            int pi = dynIdx[k];
            float3 pInv = m34_xform_pt(ld3(lPos, pi, numP), invR);
            if (!isfinite(pInv.x) || !isfinite(pInv.y) || !isfinite(pInv.z)) { localExp = 1; continue; }
            float distP = v3_len(pInv - pelvis);
            if (distP > tMaxPelvis) tMaxPelvis = distP;
            if (distP > 3.5f) { localExp = 1; continue; }
            if (pInv.y < localMinY) localMinY = pInv.y;

            float3 rInv = m34_xform_pt(frameRefP[rfBase + pi].xyz, invR);
            float3 u = pInv - rInv;
            float3 u0 = gU0[pi].xyz;
            float3 uPrev = gUPrev[pi].xyz;
            float3 uPrev2 = gUPrev2[pi].xyz;

            float lagMm = v3_len(u - u0) * 1000.0f;
            if (cl.isIdle == 0) {
                tMotionLagSum += lagMm;
                tMotionOffSum += v3_len(u) * 1000.0f;
            }
            if (f >= 1) {
                float stepMm = v3_len(u - uPrev) * 1000.0f;
                if (stepMm > localMaxStepMm) localMaxStepMm = stepMm;
                if (cl.isIdle != 0) {
                    tIdleJitSum += stepMm;
                    if (stepMm > tIdleJitMax) tIdleJitMax = stepMm;
                } else {
                    tMotionVelSum += stepMm * 0.06f;
                }
            }
            if (f >= 2) {
                float jitMm = v3_len(u - 2.0f * uPrev + uPrev2) * 1000.0f;
                if (jitMm > tJitterMax) tJitterMax = jitMm;
                if (cl.isIdle == 0 && (f & 1) == 0) {
                    int jBin = clamp((int)floor(jitMm), 0, 63);
                    atomic_inc(&lHist[jBin]);
                }
            }
            if (f >= tailStart) {
                tTailSqSum += lagMm * lagMm;
                tTailCnt++;
                int sgn = particleSideSign[pi];
                if (sgn != 0) {
                    tTailSideTotal++;
                    float dxP = pInv.x - pelvis.x;
                    if ((sgn > 0 && dxP < -0.02f) || (sgn < 0 && dxP > 0.02f)) tTailCrossCnt++;
                }
            }
            gUPrev2[pi] = (float4)(uPrev, 0.0f);
            gUPrev[pi] = (float4)(u, 0.0f);
        }

        // Fast parallel check: explosion + frame minY
        lRed[lid] = (localExp != 0) ? -1e9f : localMinY;
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        for (int off = wgSize >> 1; off > 0; off >>= 1) {
            if (lid < off) lRed[lid] = fmin(lRed[lid], lRed[lid + off]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float frameMinY = lRed[0];
        barrier(CLK_LOCAL_MEM_FENCE); // Guard lRed[0] against WAR before hem lift / tail reduction!
        int frameExp = (frameMinY < -1e8f) ? 1 : 0;
        if (frameExp != 0) {
            gNanFrames++;
            if (gNanFrames >= 5 && dumpMode == 0) {
                // Zero-fill remaining eval sim frames so Kernel 2a/2b never reads uninitialized VRAM
                if (evalSimOutMode != 0) {
                    for (int rf = f + 1; rf < cl.numFrames; rf++) {
                        int efRem = frameToEvalIdx[f0 + rf];
                        if (efRem >= 0) {
                            long eBase = ((long)cid * (long)nEvalFrames + (long)efRem) * (long)numP;
                            for (int i = lid; i < numP; i += wgSize) outEvalSimPos[eBase + i] = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    }
                }
                break;
            }
            continue;
        }
        gRunFrames++;
        if (cl.isIdle == 0) {
            gMotionFrames++;
            if (f >= 1) gMotionStepFrames++;
        } else {
            gIdleFrames++;
            if (f >= 1) gIdleStepFrames++;
        }
        if (frameMinY < groundY - 0.002f) {
            float penMm = (groundY - frameMinY) * 1000.0f;
            gGroundPenFrames++;
            if (penMm > gGroundPenMax) gGroundPenMax = penMm;
        }
        if (frameMinY < refFloorY - 0.002f) {
            float exMm = (refFloorY - frameMinY) * 1000.0f;
            gGroundExFrames++;
            if (exMm > gGroundExMax) gGroundExMax = exMm;
        }
        // v3.7: Pop / transient teleport frame capture (> 80mm per-frame step on non-idle frames)
        if (cl.isIdle == 0 && f >= 1) {
            lRed[lid] = localMaxStepMm;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = wgSize >> 1; off > 0; off >>= 1) {
                if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float fMaxStep = lRed[0];
            if (fMaxStep > gPopMaxMm) { gPopMaxMm = fMaxStep; gPopPeakFrame = f; }
            if (fMaxStep > 80.0f) gPopFrames++;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        // Recipe-agnostic visual edge length ratio + v3.7 ring_stretch/tear
        if (nVisEdges > 0 && (f & 1) == 0) {
            int sampleHist = ((f & 3) == 0) ? 1 : 0;
            for (int ei = lid; ei < nVisEdges; ei += wgSize) {
                VisEdge eg = visualEdges[ei];
                float ratio = v3_len(ld3(lPos, eg.a, numP) - ld3(lPos, eg.b, numP)) * eg.invRestLen;
                tVisEdgeTotal++;
                if (ratio < 0.65f) tVisFoldCnt++;
                if (ratio > 1.60f) tVisExtStretchCnt++;
                if (sampleHist != 0) {
                    int vBin = clamp((int)floor((ratio - 0.80f) * 25.0f), 0, 63);
                    atomic_inc(&lHist[64 + vBin]);
                }
                if (cl.isIdle == 0 && eg.isHorizontal > 0.5f) {
                    tRingEdgeTotal++;
                    if (ratio > tRingStretchMax) { tRingStretchMax = ratio; tRingPeakFrame = f; }
                    if (ratio > 2.20f) tRingTearCnt++;
                    int rBin = clamp((int)floor((ratio - 0.80f) * 10.0f), 0, 63);
                    atomic_inc(&lHist[352 + rBin]);
                }
            }
        }
        // v3.7: Universal local-axis limb_exposure check (30Hz non-idle frames, exact CPU parity)
        if (cl.isIdle == 0 && (f & 1) == 0 && nLimbProbes > 0) {
            float3 axis = frameProbeAxis[gf].xyz;
            int pBase = gf * nLimbProbes;
            for (int prIdx = lid; prIdx < nLimbProbes; prIdx += wgSize) {
                float3 p = frameProbePos[pBase + prIdx].xyz;
                float dx = p.x - axis.x;
                float dz = p.z - axis.z;
                float rProbe = sqrt(dx * dx + dz * dz);
                float expMm = 0.0f;
                if (rProbe >= 0.015f) {
                    float invRP = 1.0f / rProbe;
                    float ux = dx * invRP;
                    float uz = dz * invRP;
                    float rClothMax = 0.0f;
                    int found = 0;
                    for (int k = 0; k < nDyn; k++) {
                        int pi = dynIdx[k];
                        float3 q = m34_xform_pt(ld3(lPos, pi, numP), invR);
                        if (fabs(q.y - p.y) > 0.14f) continue;
                        float cdx = q.x - axis.x;
                        float cdz = q.z - axis.z;
                        float rC = sqrt(cdx * cdx + cdz * cdz);
                        if (rC > 1e-4f && ((cdx * ux + cdz * uz) / rC) >= 0.88f) {
                            found = 1;
                            if (rC > rClothMax) rClothMax = rC;
                        }
                    }
                    if (found != 0) {
                        float diffM = rProbe - rClothMax;
                        if (diffM > 0.015f) expMm = diffM * 1000.0f;
                    } else if (p.y >= frameMinY - 0.02f) {
                        expMm = fmin(150.0f, rProbe * 1000.0f);
                    }
                }
                tLimbExpTotal++;
                if (expMm > 0.0f) {
                    tLimbExpCnt++;
                    if (nCol > 0) {
                        int nearCi = -1;
                        float bestSd = 1e9f;
                        for (int ci = 0; ci < nCol; ci++) {
                            if (colEnabled[ci] == 0 || colType[ci] < 0) continue;
                            float3 ca = m34_xform_pt(ld3(lColCapA, ci, colCap), invR);
                            float3 cb = m34_xform_pt(ld3(lColCapB, ci, colCap), invR);
                            float3 ab = cb - ca;
                            float l2 = v3_dot(ab, ab);
                            float t = l2 > 1e-8f ? clamp(v3_dot(p - ca, ab) / l2, 0.0f, 1.0f) : 0.0f;
                            float3 clPt = ca + ab * t;
                            float r = lColRadA[ci] + (lColRadB[ci] - lColRadA[ci]) * t;
                            float sd = v3_len(p - clPt) - r;
                            if (sd < bestSd) { bestSd = sd; nearCi = ci; }
                        }
                        if (nearCi >= 0 && isfinite(expMm)) {
                            uint addQ = (uint)(fmin(expMm, 1.0e5f) * 100.0f + 0.5f);
                            if (addQ > 0u) atomic_add(&lColLimbBlame[nearCi], addQ);
                        }
                    }
                }
                if (expMm > tLimbExpMaxMm) { tLimbExpMaxMm = expMm; tLimbPeakFrame = f; }
                int eBin = clamp((int)floor(expMm), 0, 199);
                atomic_inc(&lHist[416 + eBin]);
            }
        }
        // v3.6: Hem inversion monitor (even motion frames, zero extra local memory)
        if (cl.isIdle == 0 && nVertEdges > 0 && (f & 1) == 0) {
            for (int vi = lid; vi < nVertEdges; vi += wgSize) {
                VertEdge ve = vertEdges[vi];
                float yLo = m34_xform_pt(ld3(lPos, ve.lower, numP), invR).y;
                float yUp = m34_xform_pt(ld3(lPos, ve.upper, numP), invR).y;
                float invMm = (yLo - yUp) * 1000.0f;
                tHemInvTotal++;
                if (invMm > 5.0f) tHemInvCnt++;
                if (invMm > tHemInvMaxMm) tHemInvMaxMm = invMm;
            }
        }
        // v3.6: Sim-mesh dihedral hard crease + spatial zone area retention (f%4==0 motion frames)
        if (cl.isIdle == 0 && (f & 3) == 0) {
            if (nSimDihedral > 0) {
                int localCr = 0;
                for (int di = lid; di < nSimDihedral; di += wgSize) {
                    SimDihedralEdge de = simDihedralEdges[di];
                    float3 pA = ld3(lPos, de.a, numP), pB = ld3(lPos, de.b, numP);
                    float3 pC = ld3(lPos, de.c, numP), pD = ld3(lPos, de.d, numP);
                    float3 n1 = cross(pB - pA, pC - pA);
                    float3 n2 = cross(pA - pB, pD - pB);
                    float l1 = v3_len(n1), l2 = v3_len(n2);
                    if (l1 < 1e-7f || l2 < 1e-7f) continue;
                    float dotv = clamp((v3_dot(n1, n2) / (l1 * l2)) * de.flipSign, -1.0f, 1.0f);
                    float deg = acos(dotv) * 57.2957795f;
                    float delta = fabs(deg - de.restAngleDeg);
                    tSimDihedralTotal++;
                    if ((deg > 110.0f && delta > 45.0f) || (deg > 135.0f && delta > 25.0f)) {
                        tSimCreaseCnt++;
                        localCr++;
                    }
                }
                lRed[lid] = (float)localCr;
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int off = wgSize >> 1; off > 0; off >>= 1) {
                    if (lid < off) lRed[lid] += lRed[lid + off];
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                int fCreases = (int)(lRed[0] + 0.5f);
                if (fCreases > gSimCreasePeak) gSimCreasePeak = fCreases;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (nSimZoneTris > 0) {
                float za0 = 0.0f, za1 = 0.0f, za2 = 0.0f, za3 = 0.0f;
                for (int ti = lid; ti < nSimZoneTris; ti += wgSize) {
                    SimZoneTri zt = simZoneTris[ti];
                    float3 pA = ld3(lPos, zt.a, numP), pB = ld3(lPos, zt.b, numP), pC = ld3(lPos, zt.c, numP);
                    float area = 0.5f * v3_len(cross(pB - pA, pC - pA));
                    if (zt.zone == 0) za0 += area;
                    else if (zt.zone == 1) za1 += area;
                    else if (zt.zone == 2) za2 += area;
                    else za3 += area;
                }
                float rMin = 10.0f;
                float rMax = 0.0f;
                float sumCurA = 0.0f, sumRestA = 0.0f;
                float zLoc[4] = { za0, za1, za2, za3 };
                for (int z = 0; z < 4; z++) {
                    float ra = simZoneRestArea[z];
                    if (ra <= 1e-6f) continue;
                    lRed[lid] = zLoc[z];
                    barrier(CLK_LOCAL_MEM_FENCE);
                    for (int off = wgSize >> 1; off > 0; off >>= 1) {
                        if (lid < off) lRed[lid] += lRed[lid + off];
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                    float zArea = lRed[0];
                    sumCurA += zArea;
                    sumRestA += ra;
                    float zr = zArea / ra;
                    if (zr < rMin) rMin = zr;
                    if (zr > rMax) rMax = zr;
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                if (rMin < 9.0f) {
                    gSimZoneEvalFrames++;
                    if (rMin < 0.72f) gSimZoneBunchFrames++;
                    if (rMin < gSimZoneMinRatio) gSimZoneMinRatio = rMin;
                    if (lid == 0) {
                        int zBin = clamp((int)floor(rMin * 25.0f), 0, 31);
                        lHist[192 + zBin]++;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
                if (sumRestA > 1e-6f) {
                    float totR = sumCurA / sumRestA;
                    if (totR > gDynAreaMaxRatio) { gDynAreaMaxRatio = totR; gDynAreaPeakFrame = f; }
                    if (rMax > gDynZoneMaxRatio) gDynZoneMaxRatio = rMax;
                    if (lid == 0) {
                        int daBin = clamp((int)floor((totR - 0.80f) * 25.0f), 0, 63);
                        int dzBin = clamp((int)floor((rMax - 0.80f) * 25.0f), 0, 63);
                        lHist[224 + daBin]++;
                        lHist[288 + dzBin]++;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
        }
        if (cl.isIdle == 0) {
            float lh = 0.0f;
            for (int k = lid; k < nHem; k += wgSize) {
                int pi = hemIdx[k];
                float lift = (gUPrev[pi].y - gU0[pi].y) * 1000.0f;
                if (lift > lh) lh = lift;
            }
            lRed[lid] = lh;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = wgSize >> 1; off > 0; off >>= 1) {
                if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]);
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float fHemMax = lRed[0];
            if (fHemMax > gHemLiftMax) gHemLiftMax = fHemMax;
            if (lid == 0) {
                int hBin = clamp((int)floor(fHemMax * 0.04f), 0, 63);
                lHist[128 + hBin]++;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // Flush per-clip histograms & collider blame counters to global memory
    barrier(CLK_LOCAL_MEM_FENCE);
    long histBase = ((long)cid * (long)nClips + (long)slot) * 616L;
    for (int hi = lid; hi < 616; hi += wgSize) {
        outClipHists[histBase + hi] = lHist[hi];
    }
    long colBlameBase = ((long)cid * (long)nClips + (long)slot) * (long)colCap;
    for (int ci = lid; ci < colCap; ci += wgSize) {
        outClipColHits[colBlameBase + ci] = lColHits[ci];
        outClipColLimbBlame[colBlameBase + ci] = lColLimbBlame[ci];
    }

    // Reduce per-clip stats into outClipStats[cid * nClips + cIdx]
    lRed[lid] = tTailSqSum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    float clipTailSq = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tTailCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    float clipTailCnt = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float endRms = clipTailCnt > 0.5f ? sqrt(clipTailSq / clipTailCnt) : 0.0f;

    float rLagSum, rOffSum, rVelSum, rIdleSum, rMaxPel, rJitMax, rIdleMax, rLrLock;
    float rTailCross, rTailSide, rVisFold, rVisTotal;
    lRed[lid] = tMotionLagSum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rLagSum = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tMotionOffSum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rOffSum = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tMotionVelSum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rVelSum = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tIdleJitSum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rIdleSum = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tMaxPelvis; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rMaxPel = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tJitterMax; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rJitMax = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tIdleJitMax; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rIdleMax = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tLrLock; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rLrLock = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tTailCrossCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rTailCross = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tTailSideTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rTailSide = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tVisFoldCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rVisFold = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tVisEdgeTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rVisTotal = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    float rVisExtStr, rHemInvCnt, rHemInvTot, rHemInvMax, rSimCrCnt, rSimDehTot;
    lRed[lid] = (float)tVisExtStretchCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rVisExtStr = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tHemInvCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rHemInvCnt = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tHemInvTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rHemInvTot = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tHemInvMaxMm; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rHemInvMax = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tSimCreaseCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rSimCrCnt = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tSimDihedralTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rSimDehTot = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    float rRingTear, rRingTot, rRingMax, rLimbCnt, rLimbTot, rLimbMax;
    lRed[lid] = (float)tRingTearCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rRingTear = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tRingEdgeTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rRingTot = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tRingStretchMax; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rRingMax = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (tRingPeakFrame >= 0 && fabs(tRingStretchMax - rRingMax) <= 1e-6f) ? (float)tRingPeakFrame : -1.0f; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    int gRingPeakFrame = (int)(lRed[0] + (lRed[0] >= 0.0f ? 0.5f : -0.5f)); barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tLimbExpCnt; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rLimbCnt = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (float)tLimbExpTotal; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] += lRed[lid + off]; barrier(CLK_LOCAL_MEM_FENCE); }
    rLimbTot = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = tLimbExpMaxMm; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    rLimbMax = lRed[0]; barrier(CLK_LOCAL_MEM_FENCE);

    lRed[lid] = (tLimbPeakFrame >= 0 && fabs(tLimbExpMaxMm - rLimbMax) <= 1e-5f) ? (float)tLimbPeakFrame : -1.0f; barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = wgSize >> 1; off > 0; off >>= 1) { if (lid < off) lRed[lid] = fmax(lRed[lid], lRed[lid + off]); barrier(CLK_LOCAL_MEM_FENCE); }
    int gLimbPeakFrame = (int)(lRed[0] + (lRed[0] >= 0.0f ? 0.5f : -0.5f));

    if (lid == 0) {
        ClipStats cs;
        cs.nanOrExplodeFrames = gNanFrames;
        cs.groundPenFrames = gGroundPenFrames;
        cs.lrLockCount = (int)(rLrLock + 0.5f);
        cs.runFrames = gRunFrames;
        cs.motionFrames = gMotionFrames;
        cs.idleFrames = gIdleFrames;
        cs.isTurn = cl.isTurn;
        cs.hasTail = (clipTailCnt > 0.5f) ? 1 : 0;
        cs.motionStepFrames = gMotionStepFrames;
        cs.idleStepFrames = gIdleStepFrames;
        cs.groundExcessFrames = gGroundExFrames;
        cs.tailCrossCnt = (int)(rTailCross + 0.5f);
        cs.tailSideTotal = (int)(rTailSide + 0.5f);
        cs.visFoldCnt = (int)(rVisFold + 0.5f);
        cs.visEdgeTotal = (int)(rVisTotal + 0.5f);
        cs.visExtStretchCnt = (int)(rVisExtStr + 0.5f);
        cs.hemInvCnt = (int)(rHemInvCnt + 0.5f);
        cs.hemInvTotal = (int)(rHemInvTot + 0.5f);
        cs.simCreaseCnt = (int)(rSimCrCnt + 0.5f);
        cs.simDihedralTotal = (int)(rSimDehTot + 0.5f);
        cs.simCreasePeakEdges = gSimCreasePeak;
        cs.simZoneBunchFrames = gSimZoneBunchFrames;
        cs.simZoneEvalFrames = gSimZoneEvalFrames;
        cs.popFrames = gPopFrames;
        cs.ringTearCnt = (int)(rRingTear + 0.5f);
        cs.ringEdgeTotal = (int)(rRingTot + 0.5f);
        cs.limbExpCnt = (int)(rLimbCnt + 0.5f);
        cs.limbExpTotal = (int)(rLimbTot + 0.5f);
        cs.popPeakFrame = gPopPeakFrame;
        cs.ringPeakFrame = gRingPeakFrame;
        cs.dynAreaPeakFrame = gDynAreaPeakFrame;
        cs.limbPeakFrame = gLimbPeakFrame;
        cs.maxPelvisDistM = rMaxPel;
        cs.motionLagSumMm = rLagSum;
        cs.motionOffsetRefSumMm = rOffSum;
        cs.motionRelVelSumMps = rVelSum;
        cs.jitterMaxMm = rJitMax;
        cs.idleJitterSumMm = rIdleSum;
        cs.idleJitterMaxMm = rIdleMax;
        cs.groundPenMaxMm = gGroundPenMax;
        cs.groundExcessMaxMm = gGroundExMax;
        cs.hemLiftMaxMm = gHemLiftMax;
        cs.endRmsMm = endRms;
        cs.hemInvMaxMm = rHemInvMax;
        cs.simZoneMinRatio = gSimZoneMinRatio;
        cs.popMaxMm = gPopMaxMm;
        cs.ringStretchMax = rRingMax;
        cs.dynAreaMaxRatio = gDynAreaMaxRatio;
        cs.dynZoneMaxRatio = gDynZoneMaxRatio;
        cs.limbExpMaxMm = rLimbMax;
        cs.padF0 = 0.0f; cs.padF1 = 0.0f;
        outClipStats[cid * nClips + slot] = cs;
    }
}
";

    #endregion

    #region Host-Side Packing, Graph Coloring, Parity Verification & Benchmark [Gemini-Web]

    public const int DefaultMaxGpuParticles = 1300;
    public const ulong LocalMemSafetyReserveBytes = 512;
    public const int HistBins = 616; // v3.8: 416 + 200 (1.0mm precision limbExpMm) [Antigravity]

    public sealed class GpuBenchOptions {
        public string PartsBndPath = "";
        public string AnimDir = "";
        public string ClipsSpec = "";
        public string SkeletonArchivePath = "";
        public string ResFolder = "";
        public string OodlePath = "";
        public string TargetClothName = "";
        public string OutJsonPath = "";
        public int ParityCount = 16;
        public int[] BenchBatchSizes = new[] { 16, 32, 256, 512 };
        public int LocalWorkSize = 128;
        public int MaxGpuParticles = DefaultMaxGpuParticles;
        public int MaxThreads = 0;
    }

    internal sealed class BenchCandidate {
        public string Id = "";
        public ClothQaRunner.ClothOverrides Overrides;
    }

    internal sealed class ColorStats {
        public string Name = "";
        public int TotalItems;
        public int NumColors;
        public int MaxBucket;
    }

    internal sealed class GpuHostPack : IDisposable {
        public int NumP, NumFixed, FixCap, NDyn, NHem, NCol, ColCap, NExec, NClips, TotalFrames, RestFrameIdx;
        public int NumSolveIters, AdaptStiff, UseLandCol;
        public int NVisEdges, NEvalFrames;
        public int NVertEdges, NSimDihedral, NSimZoneTris, NLimbProbes;
        public float ClothHeightSpanMm;
        public float GravX, GravY, GravZ;

        public GpuParticleStatic[] PStatic;
        public float[] ParticleDepth;
        public GpuFloat4[] FrameProbePos, FrameProbeAxis;
        public int[] FixedIdx, DynIdx, HemIdx, ColType, ColEnabled;
        public GpuExecStep[] ExecSteps;
        public GpuColorRange[] ColorRanges;
        public GpuLrItem[] LrItems;
        public GpuLinkItem[] CmpItems, StdItems, StrItems;
        public GpuBendItem[] BndItems;
        public GpuClipDesc[] Clips;
        public GpuFloat4[] FrameRefP, FrameRefN, FrameColGoalPos, FrameColGoalRot, FramePelvisGround;
        public GpuTmFrame[] FrameTm;
        public GpuMat34[] FrameInvRoot;
        public GpuFloat4[] AuthoredRestPos, AuthoredRestNorm;
        public int[] TaskClipMap; // [NClips + 1]: clip indices sorted by NumFrames desc, last = -1 (bind-pose rest)
        public int[] ParticleSideSign;
        public GpuVisEdge[] VisualEdges;
        public ClothQaStructureAudit.VertEdge[] VertEdges;
        public ClothQaStructureAudit.SimDihedralEdge[] SimDihedralEdges;
        public ClothQaStructureAudit.SimZoneTri[] SimZoneTris;
        public float[] SimZoneRestArea;
        public float[] FrameRefFloorY;
        public int[] FrameToEvalIdx;
        public List<ColorStats> ColoringInfo = new();

        public IntPtr BufPStatic, BufFixedIdx, BufDynIdx, BufHemIdx, BufColType, BufColEnabled;
        public IntPtr BufExecSteps, BufColorRanges, BufLrItems, BufCmpItems, BufStdItems, BufBndItems, BufStrItems;
        public IntPtr BufClips, BufFrameRefP, BufFrameRefN, BufFrameColGoalPos, BufFrameColGoalRot;
        public IntPtr BufFrameTm, BufFrameInvRoot, BufFramePelvisGround, BufAuthoredRestPos, BufAuthoredRestNorm;
        public IntPtr BufTaskClipMap, BufParticleSideSign, BufVisualEdges, BufFrameRefFloorY, BufFrameToEvalIdx;
        public IntPtr BufVertEdges, BufSimDihedralEdges, BufSimZoneTris, BufSimZoneRestArea;
        public IntPtr BufParticleDepth, BufFrameProbePos, BufFrameProbeAxis;

        public long UploadMs;
        public double UploadMB;

        public void UploadAll(OpenClDeviceContext dev) {
            var sw = Stopwatch.StartNew();
            ulong ro = Cl.MEM_READ_ONLY;
            BufPStatic = Cl.CreateBufferFromArray(dev.Context, ro, PStatic);
            BufParticleDepth = Cl.CreateBufferFromArray(dev.Context, ro, ParticleDepth);
            BufFrameProbePos = Cl.CreateBufferFromArray(dev.Context, ro, FrameProbePos);
            BufFrameProbeAxis = Cl.CreateBufferFromArray(dev.Context, ro, FrameProbeAxis);
            BufFixedIdx = Cl.CreateBufferFromArray(dev.Context, ro, FixedIdx);
            BufDynIdx = Cl.CreateBufferFromArray(dev.Context, ro, DynIdx);
            BufHemIdx = Cl.CreateBufferFromArray(dev.Context, ro, HemIdx);
            BufColType = Cl.CreateBufferFromArray(dev.Context, ro, ColType);
            BufColEnabled = Cl.CreateBufferFromArray(dev.Context, ro, ColEnabled);
            BufExecSteps = Cl.CreateBufferFromArray(dev.Context, ro, ExecSteps);
            BufColorRanges = Cl.CreateBufferFromArray(dev.Context, ro, ColorRanges);
            BufLrItems = Cl.CreateBufferFromArray(dev.Context, ro, LrItems);
            BufCmpItems = Cl.CreateBufferFromArray(dev.Context, ro, CmpItems);
            BufStdItems = Cl.CreateBufferFromArray(dev.Context, ro, StdItems);
            BufBndItems = Cl.CreateBufferFromArray(dev.Context, ro, BndItems);
            BufStrItems = Cl.CreateBufferFromArray(dev.Context, ro, StrItems);
            BufClips = Cl.CreateBufferFromArray(dev.Context, ro, Clips);
            BufFrameRefP = Cl.CreateBufferFromArray(dev.Context, ro, FrameRefP);
            BufFrameRefN = Cl.CreateBufferFromArray(dev.Context, ro, FrameRefN);
            BufFrameColGoalPos = Cl.CreateBufferFromArray(dev.Context, ro, FrameColGoalPos);
            BufFrameColGoalRot = Cl.CreateBufferFromArray(dev.Context, ro, FrameColGoalRot);
            BufFrameTm = Cl.CreateBufferFromArray(dev.Context, ro, FrameTm);
            BufFrameInvRoot = Cl.CreateBufferFromArray(dev.Context, ro, FrameInvRoot);
            BufFramePelvisGround = Cl.CreateBufferFromArray(dev.Context, ro, FramePelvisGround);
            BufAuthoredRestPos = Cl.CreateBufferFromArray(dev.Context, ro, AuthoredRestPos);
            BufAuthoredRestNorm = Cl.CreateBufferFromArray(dev.Context, ro, AuthoredRestNorm);
            BufTaskClipMap = Cl.CreateBufferFromArray(dev.Context, ro, TaskClipMap);
            BufParticleSideSign = Cl.CreateBufferFromArray(dev.Context, ro, ParticleSideSign);
            BufVisualEdges = Cl.CreateBufferFromArray(dev.Context, ro, VisualEdges);
            BufVertEdges = Cl.CreateBufferFromArray(dev.Context, ro, VertEdges);
            BufSimDihedralEdges = Cl.CreateBufferFromArray(dev.Context, ro, SimDihedralEdges);
            BufSimZoneTris = Cl.CreateBufferFromArray(dev.Context, ro, SimZoneTris);
            BufSimZoneRestArea = Cl.CreateBufferFromArray(dev.Context, ro, SimZoneRestArea);
            BufFrameRefFloorY = Cl.CreateBufferFromArray(dev.Context, ro, FrameRefFloorY);
            BufFrameToEvalIdx = Cl.CreateBufferFromArray(dev.Context, ro, FrameToEvalIdx);
            sw.Stop();
            UploadMs = sw.ElapsedMilliseconds;

            long totalBytes =
                (long)PStatic.Length * 16 +
                (long)(FixedIdx.Length + DynIdx.Length + HemIdx.Length + ColType.Length + ColEnabled.Length + TaskClipMap.Length + ParticleSideSign.Length + FrameRefFloorY.Length + FrameToEvalIdx.Length) * 4 +
                (long)VisualEdges.Length * 16 +
                (long)ExecSteps.Length * 32 +
                (long)ColorRanges.Length * 8 +
                (long)(LrItems.Length + CmpItems.Length + StdItems.Length + StrItems.Length) * 32 +
                (long)BndItems.Length * 48 +
                (long)Clips.Length * 16 +
                (long)(FrameRefP.Length + FrameRefN.Length + FrameColGoalPos.Length + FrameColGoalRot.Length + FramePelvisGround.Length + AuthoredRestPos.Length + AuthoredRestNorm.Length) * 16 +
                (long)FrameTm.Length * 128 +
                (long)FrameInvRoot.Length * 48;
            UploadMB = totalBytes / (1024.0 * 1024.0);
        }

        static void Rel(ref IntPtr p) {
            if (p != IntPtr.Zero) { Cl.clReleaseMemObject(p); p = IntPtr.Zero; }
        }

        public void Dispose() {
            Rel(ref BufPStatic); Rel(ref BufFixedIdx); Rel(ref BufDynIdx); Rel(ref BufHemIdx);
            Rel(ref BufColType); Rel(ref BufColEnabled); Rel(ref BufExecSteps); Rel(ref BufColorRanges);
            Rel(ref BufLrItems); Rel(ref BufCmpItems); Rel(ref BufStdItems); Rel(ref BufBndItems); Rel(ref BufStrItems);
            Rel(ref BufClips); Rel(ref BufFrameRefP); Rel(ref BufFrameRefN);
            Rel(ref BufFrameColGoalPos); Rel(ref BufFrameColGoalRot); Rel(ref BufFrameTm);
            Rel(ref BufFrameInvRoot); Rel(ref BufFramePelvisGround);
            Rel(ref BufAuthoredRestPos); Rel(ref BufAuthoredRestNorm);
            Rel(ref BufTaskClipMap); Rel(ref BufParticleSideSign); Rel(ref BufVisualEdges);
            Rel(ref BufVertEdges); Rel(ref BufSimDihedralEdges); Rel(ref BufSimZoneTris); Rel(ref BufSimZoneRestArea);
            Rel(ref BufParticleDepth); Rel(ref BufFrameProbePos); Rel(ref BufFrameProbeAxis);
            Rel(ref BufFrameRefFloorY); Rel(ref BufFrameToEvalIdx);
        }
    }

    static Quaternion ExtractUnitQuat(Matrix4x4 m) {
        var x = new Vector3(m.M11, m.M12, m.M13);
        var y = new Vector3(m.M21, m.M22, m.M23);
        if (x.LengthSquared() < 1e-10f || y.LengthSquared() < 1e-10f) return Quaternion.Identity;
        x = Vector3.Normalize(x);
        y = y - x * Vector3.Dot(y, x);
        if (y.LengthSquared() < 1e-10f) return Quaternion.Identity;
        y = Vector3.Normalize(y);
        var z = Vector3.Cross(x, y);
        var rot = new Matrix4x4(
            x.X, x.Y, x.Z, 0f,
            y.X, y.Y, y.Z, 0f,
            z.X, z.Y, z.Z, 0f,
            0f,  0f,  0f,  1f);
        return Quaternion.Normalize(Quaternion.CreateFromRotationMatrix(rot));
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

    static int SnapPowerOfTwo(int v, int minV = 32, int maxV = 256) {
        int c = Math.Clamp(v, minV, maxV);
        int p = minV;
        while (p * 2 <= c && p * 2 <= maxV) p *= 2;
        return p;
    }

    // Greedy graph coloring for conflict-free parallel Gauss-Seidel batches on dynamic particles.
    // Returns (colorStart, colorCount) pointing into colorRanges; emitted bucket items start at outList.Count before call.
    static (int colorStart, int colorCount, int maxBucket) AppendColorBuckets<T>(
        List<T> srcItems, int numP, Func<T, int[]> getConflictNodes,
        List<T> outList, List<GpuColorRange> colorRanges)
    {
        if (srcItems.Count == 0) return (colorRanges.Count, 0, 0);
        // Track assigned color per particle via adjacency list of colors (compact bitmask/List per particle)
        var usedByNode = new HashSet<int>[numP];
        for (int i = 0; i < numP; i++) usedByNode[i] = new HashSet<int>();
        var buckets = new List<List<T>>();

        for (int i = 0; i < srcItems.Count; i++) {
            var nodes = getConflictNodes(srcItems[i]);
            int chosen = 0;
            while (true) {
                bool ok = true;
                for (int k = 0; k < nodes.Length; k++) {
                    int ni = nodes[k];
                    if (ni >= 0 && ni < numP && usedByNode[ni].Contains(chosen)) { ok = false; break; }
                }
                if (ok) break;
                chosen++;
            }
            for (int k = 0; k < nodes.Length; k++) {
                int ni = nodes[k];
                if (ni >= 0 && ni < numP) usedByNode[ni].Add(chosen);
            }
            while (buckets.Count <= chosen) buckets.Add(new List<T>());
            buckets[chosen].Add(srcItems[i]);
        }

        int colorStart = colorRanges.Count;
        int maxBucket = 0;
        for (int c = 0; c < buckets.Count; c++) {
            var b = buckets[c];
            if (b.Count == 0) continue;
            if (b.Count > maxBucket) maxBucket = b.Count;
            int st = outList.Count;
            outList.AddRange(b);
            colorRanges.Add(new GpuColorRange { Start = st, Count = b.Count });
        }
        return (colorStart, colorRanges.Count - colorStart, maxBucket);
    }

    static GpuCandParams PackCandParams(ClothQaRunner.ClothSimRuntime probeRt, ClothQaRunner.ClothOverrides ov, int pelvisIdx) {
        probeRt.ResetAndApplyOverrides(ov, pelvisIdx);
        var sim = probeRt.Sim;
        var tm = sim.m_transferMotionData;
        bool tmActive = probeRt.IsTmActive();
        int tmTransOn = 0;
        float tMinS = tm.m_minTranslationSpeed, tMaxS = tm.m_maxTranslationSpeed;
        float tMinB = tm.m_minTranslationBlend, tMaxB = tm.m_maxTranslationBlend;
        int tmRotOn = 0;
        float rMinS = tm.m_minRotationSpeed, rMaxS = tm.m_maxRotationSpeed;
        float rMinB = tm.m_minRotationBlend, rMaxB = tm.m_maxRotationBlend;

        if (tmActive) {
            bool hasTransCurveOv = probeRt.TmMinBlendOverride.HasValue || probeRt.TmMaxBlendOverride.HasValue ||
                                   probeRt.TmMinSpeedOverride.HasValue || probeRt.TmMaxSpeedOverride.HasValue;
            if (hasTransCurveOv) {
                tmTransOn = 1;
                tMinS = probeRt.TmMinSpeedOverride ?? tm.m_minTranslationSpeed;
                tMaxS = probeRt.TmMaxSpeedOverride ?? tm.m_maxTranslationSpeed;
                if (tMaxS < tMinS) tMaxS = tMinS;
                tMinB = probeRt.TmMinBlendOverride ?? (probeRt.TmBlendOverride ?? tm.m_minTranslationBlend);
                tMaxB = probeRt.TmMaxBlendOverride ?? (probeRt.TmBlendOverride ?? tm.m_maxTranslationBlend);
            } else if (probeRt.TmBlendOverride.HasValue) {
                tmTransOn = 1;
                tMinS = 0f; tMaxS = 0f;
                tMinB = probeRt.TmBlendOverride.Value;
                tMaxB = probeRt.TmBlendOverride.Value;
            } else if (tm.m_transferTranslationMotion) {
                tmTransOn = 1;
            } else if (probeRt.TmEnableOverride == true && probeRt.TmRotEnableOverride != true) {
                tmTransOn = 1;
                tMinS = 0f; tMaxS = 0f;
                tMinB = 0.50f; tMaxB = 0.50f;
            }

            bool hasRotCurveOv = probeRt.TmRotMinSpeedOverride.HasValue || probeRt.TmRotMaxSpeedOverride.HasValue ||
                                 probeRt.TmRotMinBlendOverride.HasValue || probeRt.TmRotMaxBlendOverride.HasValue;
            bool rotOn = probeRt.TmRotEnableOverride ?? (hasRotCurveOv || tm.m_transferRotationMotion);
            if (rotOn) {
                tmRotOn = 1;
                rMinS = probeRt.TmRotMinSpeedOverride ?? (tm.m_transferRotationMotion ? tm.m_minRotationSpeed : 180f);
                rMaxS = probeRt.TmRotMaxSpeedOverride ?? (tm.m_transferRotationMotion ? tm.m_maxRotationSpeed : 720f);
                if (rMaxS < rMinS) rMaxS = rMinS;
                rMinB = probeRt.TmRotMinBlendOverride ?? (tm.m_transferRotationMotion ? tm.m_minRotationBlend : 0f);
                rMaxB = probeRt.TmRotMaxBlendOverride ?? (tm.m_transferRotationMotion ? tm.m_maxRotationBlend : 0.60f);
            }
        }

        return new GpuCandParams {
            EffDamping = probeRt.DampingOverride ?? sim.m_simulationInfo.m_globalDampingPerSecond,
            GravityScale = probeRt.GravityScale,
            StretchScale = probeRt.StretchScale,
            BendScale = probeRt.BendScale,
            LocalRangeScale = probeRt.LocalRangeScale,
            SubSteps = Math.Max(1, probeRt.SubSteps),
            TmEnabled = tmActive ? 1 : 0,
            TmTransEnabled = tmTransOn,
            TmMinSpeed = tMinS,
            TmMaxSpeed = tMaxS,
            TmMinBlend = tMinB,
            TmMaxBlend = tMaxB,
            TmRotEnabled = tmRotOn,
            TmRotMinSpeed = rMinS,
            TmRotMaxSpeed = rMaxS,
            TmRotMinBlend = rMinB,
            TmRotMaxBlend = rMaxB,
            VertStiffScale = probeRt.VertStiffScale,
            RingStiffScale = probeRt.RingStiffScale,
            TetherStiffScale = probeRt.TetherStiffScale,
            CompLenScale = probeRt.CompLenScale,
            BendVertScale = probeRt.BendVertScale,
            BendHorizScale = probeRt.BendHorizScale,
            RestCurvScale = probeRt.RestCurvScale,
            LrDepthSlope = probeRt.LrDepthSlope,
            LrFrontScale = probeRt.LrMaxdFrontScale,
            LrSideScale = probeRt.LrMaxdSideScale,
            LrBackScale = probeRt.LrMaxdBackScale,
            LrMinNDeltaM = probeRt.LrMinNDeltaM,
            LrMaxNDeltaM = probeRt.LrMaxNDeltaM,
            LrStiffScale = probeRt.LrStiffScale,
            ParticleRadiusDeltaM = probeRt.ParticleRadiusDeltaM,
            FrictionScale = probeRt.FrictionScale,
            HasV37Lr = probeRt.HasV37LrOverrides ? 1 : 0,
        };
    }

    static void PackCandidates(
        ClothQaRunner.ClothSimRuntime probeRt, int pelvisIdx, int colCap,
        List<BenchCandidate> cands, out GpuCandParams[] outParams, out GpuCandColGeom[] outColGeom)
    {
        int nC = cands.Count;
        int nCol = probeRt.Sim.m_perInstanceCollidables.Count;
        outParams = new GpuCandParams[nC];
        outColGeom = new GpuCandColGeom[nC * colCap];
        for (int ci = 0; ci < nC; ci++) {
            outParams[ci] = PackCandParams(probeRt, cands[ci].Overrides, pelvisIdx);
            int baseOff = ci * colCap;
            for (int k = 0; k < nCol; k++) {
                var a = probeRt.ColEffLocalA[k];
                var b = probeRt.ColEffLocalB[k];
                outColGeom[baseOff + k] = new GpuCandColGeom {
                    Ax = a.X, Ay = a.Y, Az = a.Z, RadA = probeRt.ColRadA[k],
                    Bx = b.X, By = b.Y, Bz = b.Z, RadB = probeRt.ColRadB[k],
                };
            }
        }
        probeRt.ResetAndApplyOverrides(null, pelvisIdx);
    }

    static List<BenchCandidate> BuildTestCandidates(int count, int nCol, bool forParity) {
        var list = new List<BenchCandidate>(count);
        int c0 = nCol > 0 ? 0 : -1;
        int c1 = nCol > 1 ? 1 : c0;
        int c2 = nCol > 2 ? Math.Min(nCol - 1, 4) : c0;

        List<ClothQaRunner.ColliderPatch> MakePatches(float rDelta, float offZ, float lenA = 0f, float lenB = 0f) {
            if (c0 < 0) return null;
            var ps = new List<ClothQaRunner.ColliderPatch>();
            ps.Add(new ClothQaRunner.ColliderPatch { Index = c0, RadiusDeltaM = rDelta, OffsetZ = offZ, LenADeltaM = lenA, LenBDeltaM = lenB });
            if (c1 != c0) ps.Add(new ClothQaRunner.ColliderPatch { Index = c1, RadiusSmallDeltaM = rDelta * 0.6f, RadiusBigDeltaM = rDelta * 1.1f, OffsetZ = offZ * 0.5f, LenADeltaM = lenA * 0.8f, LenBDeltaM = lenB * 0.8f });
            if (c2 != c0 && c2 != c1) ps.Add(new ClothQaRunner.ColliderPatch { Index = c2, RadiusDeltaM = -rDelta * 0.35f, OffsetX = offZ * 0.4f, LenBDeltaM = lenB * 0.5f });
            return ps;
        }

        var seeds = new List<BenchCandidate> {
            new() { Id = "authored", Overrides = null },
            new() { Id = "soft_heavy_loose", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.72f, GravityScale = 1.45f, StretchScale = 0.55f, BendScale = 0.30f, LocalRangeScale = 1.75f } },
            new() { Id = "stiff_damped_tight", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.996f, GravityScale = 0.65f, StretchScale = 1.65f, BendScale = 2.40f, LocalRangeScale = 0.55f } },
            new() { Id = "tm_off", Overrides = new ClothQaRunner.ClothOverrides { TmEnable = false, TmRotEnable = false } },
            new() { Id = "tm_trans_graded", Overrides = new ClothQaRunner.ClothOverrides { TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f, TmMinBlend = 0.10f, TmMaxBlend = 0.85f, TmRotEnable = false } },
            new() { Id = "tm_trans_plus_rot", Overrides = new ClothQaRunner.ClothOverrides { TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f, TmMinBlend = 0.0f, TmMaxBlend = 0.65f, TmRotEnable = true, TmRotMinSpeed = 240f, TmRotMaxSpeed = 720f, TmRotMinBlend = 0.0f, TmRotMaxBlend = 0.55f } },
            new() { Id = "tm_rot_only", Overrides = new ClothQaRunner.ClothOverrides { TmEnable = true, TmMinBlend = 0.0f, TmMaxBlend = 0.0f, TmRotEnable = true, TmRotMinSpeed = 180f, TmRotMaxSpeed = 720f, TmRotMinBlend = 0.0f, TmRotMaxBlend = 0.70f } },
            new() { Id = "col_inflate_shift", Overrides = new ClothQaRunner.ClothOverrides { ColliderPatches = MakePatches(0.025f, 0.020f, 0.015f, 0.022f) } },
            new() { Id = "col_shrink_back", Overrides = new ClothQaRunner.ClothOverrides { ColliderPatches = MakePatches(-0.015f, -0.018f, -0.010f, 0.012f) } },
            new() { Id = "substeps_1_combo", Overrides = new ClothQaRunner.ClothOverrides { SubSteps = 1, Damping = 0.96f, StretchScale = 0.85f, BendScale = 0.70f, LocalRangeScale = 1.25f } },
            new() { Id = "substeps_3_combo", Overrides = new ClothQaRunner.ClothOverrides { SubSteps = 3, Damping = 0.93f, GravityScale = 1.25f, StretchScale = 1.25f, BendScale = 1.40f, LocalRangeScale = 0.85f, TmEnable = true, TmRotEnable = true, TmRotMaxBlend = 0.40f } },
            // v3.7 full orthogonal knob parity seeds [Antigravity]
            new() { Id = "v37_aniso_stiff_bend", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.985f, VertStiffScale = 1.45f, RingStiffScale = 0.72f, TetherStiffScale = 1.60f, CompLenScale = 0.82f, BendVertScale = 0.65f, BendHorizScale = 1.75f, RestCurvScale = 0.55f } },
            new() { Id = "v37_lr_depth_sector", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.988f, LocalRangeScale = 1.10f, LrDepthSlope = -0.28f, LrMaxdFrontScale = 1.32f, LrMaxdSideScale = 0.88f, LrMaxdBackScale = 0.78f, LrMinNDeltaMm = -18.0f, LrMaxNDeltaMm = 22.0f, LrStiffScale = 0.65f } },
            new() { Id = "v37_rad_fric_ext", Overrides = new ClothQaRunner.ClothOverrides { Damping = 0.990f, ParticleRadiusDeltaMm = 3.5f, FrictionScale = 1.45f, ColliderPatches = MakePatches(0.012f, 0.008f, 0.020f, 0.028f) } },
            new() { Id = "v37_full_kitchen_sink", Overrides = new ClothQaRunner.ClothOverrides {
                Damping = 0.986f, GravityScale = 1.08f,
                TmEnable = true, TmMinSpeed = 1.5f, TmMaxSpeed = 5.5f, TmMinBlend = 0.20f, TmMaxBlend = 0.55f,
                TmRotEnable = true, TmRotMinSpeed = 240f, TmRotMaxSpeed = 720f, TmRotMinBlend = 0.0f, TmRotMaxBlend = 0.30f,
                VertStiffScale = 1.35f, RingStiffScale = 0.82f, TetherStiffScale = 1.30f, CompLenScale = 0.88f,
                BendVertScale = 0.80f, BendHorizScale = 1.55f, RestCurvScale = 1.20f,
                LrDepthSlope = 0.22f, LrMaxdFrontScale = 1.20f, LrMaxdSideScale = 0.92f, LrMaxdBackScale = 0.85f,
                LrMinNDeltaMm = 12.0f, LrMaxNDeltaMm = -10.0f, LrStiffScale = 0.75f,
                ParticleRadiusDeltaMm = -2.5f, FrictionScale = 0.70f,
                ColliderPatches = MakePatches(0.010f, -0.006f, 0.014f, 0.020f),
            } },
        };

        var rng = new Random(20261229);
        for (int i = 0; i < count; i++) {
            if (i < seeds.Count) { list.Add(seeds[i]); continue; }
            var ov = new ClothQaRunner.ClothOverrides {
                Damping = (float)Math.Round(0.70 + rng.NextDouble() * 0.295, 4),
                GravityScale = (float)Math.Round(0.65 + rng.NextDouble() * 0.85, 3),
                StretchScale = (float)Math.Round(0.55 + rng.NextDouble() * 1.25, 3),
                BendScale = (float)Math.Round(0.25 + rng.NextDouble() * 2.15, 3),
                LocalRangeScale = (float)Math.Round(0.50 + rng.NextDouble() * 1.40, 3),
                TmEnable = true,
                TmMinSpeed = 1.5f,
                TmMaxSpeed = 5.5f,
                TmMinBlend = (float)Math.Round(rng.NextDouble() * 0.20, 3),
                TmMaxBlend = (float)Math.Round(rng.NextDouble() * 0.90, 3),
                TmRotEnable = true,
                TmRotMinSpeed = 240f,
                TmRotMaxSpeed = 720f,
                TmRotMinBlend = 0f,
                TmRotMaxBlend = (float)Math.Round(rng.NextDouble() * 0.70, 3),
            };
            if (!forParity && c0 >= 0 && rng.NextDouble() < 0.45) {
                ov.ColliderPatches = MakePatches((float)((rng.NextDouble() * 2 - 1) * 0.015), (float)((rng.NextDouble() * 2 - 1) * 0.012));
            } else if (forParity && c0 >= 0 && (i % 2 == 1)) {
                ov.ColliderPatches = MakePatches((float)((rng.NextDouble() * 2 - 1) * 0.018), (float)((rng.NextDouble() * 2 - 1) * 0.015));
            }
            list.Add(new BenchCandidate { Id = $"rand_{i}", Overrides = ov });
        }
        return list;
    }

    internal const float ParityFrictionMinPenM = 1e-5f;

    internal static GpuHostPack BuildGpuPack(
        ClothQaRunner.ClothSimRuntime probeRt, Matrix4x4[] dstRefW, List<ClothQaRunner.DecodedClip> clips,
        int pelvisIdx, float[] bodyMinY = null, float[] targetRefMinY = null, int[] frameToEvalIdx = null, int nEvalFrames = 0,
        ClothQaBatchEval.CoveredBodyProbePack limbProbes = null)
    {
        var sim = probeRt.Sim;
        int numP = probeRt.NumP;
        int nCol = sim.m_perInstanceCollidables.Count;
        int colCap = Math.Max(1, nCol);
        int numFixed = probeRt.FixedParticles.Length;
        int fixCap = Math.Max(1, numFixed);
        probeRt.SetRefSkeleton(dstRefW);
        var geomBasis = probeRt.GetGeomBasis(pelvisIdx);

        var pStatic = new GpuParticleStatic[numP];
        var dynList = new List<int>(numP);
        for (int i = 0; i < numP; i++) {
            var pd = sim.m_particleDatas[i];
            pStatic[i] = new GpuParticleStatic {
                InvMass = pd.m_invMass,
                Radius = pd.m_radius,
                Friction = pd.m_friction,
                ColMask = sim.m_staticCollisionMasks[i],
            };
            if (pd.m_invMass > 0f) dynList.Add(i);
        }

        probeRt.EvalOp0Public(dstRefW);
        float restPelvisX = (pelvisIdx >= 0 && pelvisIdx < dstRefW.Length) ? dstRefW[pelvisIdx].Translation.X : 0f;
        var particleSideSign = new int[numP];
        for (int i = 0; i < numP; i++) {
            if (pStatic[i].InvMass > 0f) {
                float dx = probeRt.RefP[i].X - restPelvisX;
                if (dx > 0.05f) particleSideSign[i] = 1;
                else if (dx < -0.05f) particleSideSign[i] = -1;
            }
        }
        var visualEdgesList = new List<GpuVisEdge>();
        {
            var restPos = sim.m_simClothPoses[0].m_positions;
            var simT = sim.m_triangleIndices;
            var seen = new HashSet<long>();
            void AddVisEdge(int a, int b) {
                if (a == b) return;
                if (pStatic[a].InvMass == 0f && pStatic[b].InvMass == 0f) return;
                int lo = a < b ? a : b, hi = a < b ? b : a;
                long key = ((long)lo << 32) | (uint)hi;
                if (!seen.Add(key)) return;
                var pa = new Vector3(restPos[lo].X, restPos[lo].Y, restPos[lo].Z);
                var pb = new Vector3(restPos[hi].X, restPos[hi].Y, restPos[hi].Z);
                float len = Vector3.Distance(pa, pb);
                if (len > 1e-4f) {
                    float isHoriz = (MathF.Abs(pb.Y - pa.Y) / len) < 0.45f ? 1.0f : 0.0f;
                    visualEdgesList.Add(new GpuVisEdge { A = lo, B = hi, InvRestLen = 1f / len, IsHorizontal = isHoriz });
                }
            }
            for (int t = 0; t + 2 < simT.Count; t += 3) {
                AddVisEdge(simT[t], simT[t + 1]);
                AddVisEdge(simT[t + 1], simT[t + 2]);
                AddVisEdge(simT[t + 2], simT[t]);
            }
        }
        var dynArr = dynList.ToArray();
        var dynSortedByY = dynList.OrderBy(i => probeRt.RefP[i].Y).ToArray();
        var hemArr = dynSortedByY.Take(Math.Max(1, (int)Math.Ceiling(dynSortedByY.Length * 0.25))).ToArray();

        // Authored 30-step bind-pose settled contour (anti-balloon baseline)
        probeRt.SetRefSkeleton(dstRefW);
        probeRt.FrictionMinPenM = ParityFrictionMinPenM;
        probeRt.ResetAndApplyOverrides(null, pelvisIdx);
        probeRt.ResetToPose(dstRefW);
        for (int s = 0; s < 30; s++) probeRt.Step(dstRefW, 1f / 60f, updateDisplay: false);
        var authoredRestPos = new GpuFloat4[numP];
        var authoredRestNorm = new GpuFloat4[numP];
        for (int i = 0; i < numP; i++) {
            authoredRestPos[i] = new GpuFloat4(probeRt.Pos[i], 0f);
            var n = probeRt.RefN[i];
            authoredRestNorm[i] = new GpuFloat4(n.LengthSquared() > 1e-8f ? Vector3.Normalize(n) : Vector3.UnitZ, 0f);
        }

        // Pack constraints in BOTH authored serial order (for useColorParallel=0) AND
        // conflict-free graph-colored buckets right after (for useColorParallel=1)!
        var colTypes = new int[colCap];
        var colEnabled = new int[colCap];
        for (int c = 0; c < nCol; c++) {
            colTypes[c] = probeRt.ColTypes[c];
            colEnabled[c] = probeRt.CollidableEnabled[c] ? 1 : 0;
        }

        var execSteps = new List<GpuExecStep>();
        var colorRanges = new List<GpuColorRange>();
        var lrAll = new List<GpuLrItem>();
        var cmpAuth = new List<GpuLinkItem>();
        var stdAuth = new List<GpuLinkItem>();
        var bndAuth = new List<GpuBendItem>();
        var strAuth = new List<GpuLinkItem>();

        var pack = new GpuHostPack();

        // First pass: coalesce consecutive -1 collision passes and emit constraint sets
        var rawExec = probeRt.ExecOrderFull;
        int e = 0;
        var setColorMeta = new Dictionary<int, (int offset, int count, int cStart, int cCount)>();
        // Pre-populate per-set lists so authored slices are contiguous at [0..totalAuth-1]
        var perSetCmp = new Dictionary<int, List<GpuLinkItem>>();
        var perSetStd = new Dictionary<int, List<GpuLinkItem>>();
        var perSetBnd = new Dictionary<int, List<GpuBendItem>>();
        var perSetStr = new Dictionary<int, List<GpuLinkItem>>();
        var perSetLr = new Dictionary<int, List<GpuLrItem>>();

        var restPos0 = sim.m_simClothPoses[0].m_positions;
        for (int csIdx = 0; csIdx < sim.m_staticConstraintSets.Count; csIdx++) {
            var cs = sim.m_staticConstraintSets[csIdx];
            if (cs is hclLocalRangeConstraintSet lrCs) {
                var items = new List<GpuLrItem>(lrCs.m_localConstraints.Count);
                foreach (var lc in lrCs.m_localConstraints) {
                    int pi = lc.m_particleIndex;
                    items.Add(new GpuLrItem {
                        ParticleIdx = pi,
                        RefIdx = lc.m_referenceVertex,
                        MaxDist = lc.m_maximumDistance,
                        MinNorm = lc.m_minNormalDistance,
                        MaxNorm = lc.m_maxNormalDistance,
                        WFront = geomBasis.WFront[pi],
                        WSide = geomBasis.WSide[pi],
                        WBack = geomBasis.WBack[pi],
                    });
                }
                perSetLr[csIdx] = items;
            } else if (cs is hclCompressibleLinkConstraintSet cmpCs) {
                var items = new List<GpuLinkItem>(cmpCs.m_links.Count);
                foreach (var lk in cmpCs.m_links) {
                    var pa = new Vector3(restPos0[lk.m_particleA].X, restPos0[lk.m_particleA].Y, restPos0[lk.m_particleA].Z);
                    var pb = new Vector3(restPos0[lk.m_particleB].X, restPos0[lk.m_particleB].Y, restPos0[lk.m_particleB].Z);
                    items.Add(new GpuLinkItem {
                        A = lk.m_particleA, B = lk.m_particleB,
                        RestLen = lk.m_restLength, CompLen = lk.m_compressionLength, Stiffness = lk.m_stiffness,
                        VertWeight = ClothQaRunner.ComputeEdgeVertWeight(pa, pb),
                    });
                }
                perSetCmp[csIdx] = items;
            } else if (cs is hclStandardLinkConstraintSet stdCs) {
                var items = new List<GpuLinkItem>(stdCs.m_links.Count);
                foreach (var lk in stdCs.m_links) {
                    var pa = new Vector3(restPos0[lk.m_particleA].X, restPos0[lk.m_particleA].Y, restPos0[lk.m_particleA].Z);
                    var pb = new Vector3(restPos0[lk.m_particleB].X, restPos0[lk.m_particleB].Y, restPos0[lk.m_particleB].Z);
                    items.Add(new GpuLinkItem {
                        A = lk.m_particleA, B = lk.m_particleB,
                        RestLen = lk.m_restLength, CompLen = lk.m_restLength, Stiffness = lk.m_stiffness,
                        VertWeight = ClothQaRunner.ComputeEdgeVertWeight(pa, pb),
                    });
                }
                perSetStd[csIdx] = items;
            } else if (cs is hclBendStiffnessConstraintSet bndCs) {
                var items = new List<GpuBendItem>(bndCs.m_links.Count);
                foreach (var lk in bndCs.m_links) {
                    // Invariant #3: C->D crease hinge axis
                    var pc = new Vector3(restPos0[lk.m_particleC].X, restPos0[lk.m_particleC].Y, restPos0[lk.m_particleC].Z);
                    var pd = new Vector3(restPos0[lk.m_particleD].X, restPos0[lk.m_particleD].Y, restPos0[lk.m_particleD].Z);
                    items.Add(new GpuBendItem {
                        A = lk.m_particleA, B = lk.m_particleB, C = lk.m_particleC, D = lk.m_particleD,
                        WA = lk.m_weightA, WB = lk.m_weightB, WC = lk.m_weightC, WD = lk.m_weightD,
                        BendStiff = lk.m_bendStiffness, RestCurv = lk.m_restCurvature,
                        HingeVertWeight = ClothQaRunner.ComputeEdgeVertWeight(pc, pd),
                    });
                }
                perSetBnd[csIdx] = items;
            } else if (cs is hclStretchLinkConstraintSet strCs) {
                var items = new List<GpuLinkItem>(strCs.m_links.Count);
                foreach (var lk in strCs.m_links) {
                    items.Add(new GpuLinkItem {
                        A = lk.m_particleA, B = lk.m_particleB,
                        RestLen = lk.m_restLength, CompLen = 0f, Stiffness = lk.m_stiffness,
                    });
                }
                perSetStr[csIdx] = items;
            }
        }

        // First put all authored items into *Auth so offsets are finalized before appending color buckets
        var setAuthOff = new Dictionary<int, int>();
        foreach (var kv in perSetCmp) { setAuthOff[kv.Key] = cmpAuth.Count; cmpAuth.AddRange(kv.Value); }
        foreach (var kv in perSetStd) { setAuthOff[kv.Key] = stdAuth.Count; stdAuth.AddRange(kv.Value); }
        foreach (var kv in perSetBnd) { setAuthOff[kv.Key] = bndAuth.Count; bndAuth.AddRange(kv.Value); }
        foreach (var kv in perSetStr) { setAuthOff[kv.Key] = strAuth.Count; strAuth.AddRange(kv.Value); }

        var cmpAll = new List<GpuLinkItem>(cmpAuth.Count * 2); cmpAll.AddRange(cmpAuth);
        var stdAll = new List<GpuLinkItem>(stdAuth.Count * 2); stdAll.AddRange(stdAuth);
        var bndAll = new List<GpuBendItem>(bndAuth.Count * 2); bndAll.AddRange(bndAuth);
        var strAll = new List<GpuLinkItem>(strAuth.Count * 2); strAll.AddRange(strAuth);

        bool IsDyn(int pi) => pi >= 0 && pi < numP && pStatic[pi].InvMass > 0f;
        int[] DynNodes2(int a, int b) {
            bool da = IsDyn(a), db = IsDyn(b);
            if (da && db) return new[] { a, b };
            if (da) return new[] { a };
            if (db) return new[] { b };
            return Array.Empty<int>();
        }
        int[] DynNodes4(int a, int b, int c, int d) {
            var tmp = new List<int>(4);
            if (IsDyn(a)) tmp.Add(a);
            if (IsDyn(b)) tmp.Add(b);
            if (IsDyn(c)) tmp.Add(c);
            if (IsDyn(d)) tmp.Add(d);
            return tmp.ToArray();
        }

        // Now color each set ONCE and record colorRanges pointing into *All (right after authored region)
        for (int csIdx = 0; csIdx < sim.m_staticConstraintSets.Count; csIdx++) {
            var cs = sim.m_staticConstraintSets[csIdx];
            if (perSetLr.TryGetValue(csIdx, out var lrs)) {
                var (cs0, cc0, mb) = AppendColorBuckets(lrs, numP, x => new[] { x.ParticleIdx }, lrAll, colorRanges);
                setColorMeta[csIdx] = (0, lrs.Count, cs0, cc0);
                pack.ColoringInfo.Add(new ColorStats { Name = $"LR[{csIdx}]", TotalItems = lrs.Count, NumColors = cc0, MaxBucket = mb });
            } else if (perSetCmp.TryGetValue(csIdx, out var cmps)) {
                var (cs0, cc0, mb) = AppendColorBuckets(cmps, numP, x => DynNodes2(x.A, x.B), cmpAll, colorRanges);
                setColorMeta[csIdx] = (setAuthOff[csIdx], cmps.Count, cs0, cc0);
                pack.ColoringInfo.Add(new ColorStats { Name = $"Cmp[{csIdx}]", TotalItems = cmps.Count, NumColors = cc0, MaxBucket = mb });
            } else if (perSetStd.TryGetValue(csIdx, out var stds)) {
                var (cs0, cc0, mb) = AppendColorBuckets(stds, numP, x => DynNodes2(x.A, x.B), stdAll, colorRanges);
                setColorMeta[csIdx] = (setAuthOff[csIdx], stds.Count, cs0, cc0);
                pack.ColoringInfo.Add(new ColorStats { Name = $"Std[{csIdx}]", TotalItems = stds.Count, NumColors = cc0, MaxBucket = mb });
            } else if (perSetBnd.TryGetValue(csIdx, out var bnds)) {
                var (cs0, cc0, mb) = AppendColorBuckets(bnds, numP, x => DynNodes4(x.A, x.B, x.C, x.D), bndAll, colorRanges);
                setColorMeta[csIdx] = (setAuthOff[csIdx], bnds.Count, cs0, cc0);
                pack.ColoringInfo.Add(new ColorStats { Name = $"Bend[{csIdx}]", TotalItems = bnds.Count, NumColors = cc0, MaxBucket = mb });
            } else if (perSetStr.TryGetValue(csIdx, out var strs)) {
                var (cs0, cc0, mb) = AppendColorBuckets(strs, numP, x => DynNodes2(x.A, x.B), strAll, colorRanges);
                setColorMeta[csIdx] = (setAuthOff[csIdx], strs.Count, cs0, cc0);
                pack.ColoringInfo.Add(new ColorStats { Name = $"Stretch[{csIdx}]", TotalItems = strs.Count, NumColors = cc0, MaxBucket = mb });
            }
        }

        // Emit coalesced execution schedule
        while (e < rawExec.Count) {
            int eid = rawExec[e];
            if (eid == -1) {
                int run = 0;
                while (e < rawExec.Count && rawExec[e] == -1) { run++; e++; }
                execSteps.Add(new GpuExecStep { Type = -1, Count = run });
                continue;
            }
            e++;
            if (eid < 0 || eid >= sim.m_staticConstraintSets.Count || !setColorMeta.TryGetValue(eid, out var meta)) continue;
            var cs = sim.m_staticConstraintSets[eid];
            if (cs is hclLocalRangeConstraintSet lrCs) {
                int flags = (lrCs.m_applyNormalComponent ? 1 : 0) |
                            (lrCs.m_shapeType == hclLocalRangeConstraintSet.ShapeType.SHAPE_CYLINDER ? 2 : 0);
                execSteps.Add(new GpuExecStep { Type = 1, Offset = meta.offset, Count = meta.count, Flags = flags, Param0 = lrCs.m_stiffness, ColorStart = meta.cStart, ColorCount = meta.cCount });
            } else if (cs is hclCompressibleLinkConstraintSet) {
                execSteps.Add(new GpuExecStep { Type = 2, Offset = meta.offset, Count = meta.count, ColorStart = meta.cStart, ColorCount = meta.cCount });
            } else if (cs is hclStandardLinkConstraintSet) {
                execSteps.Add(new GpuExecStep { Type = 3, Offset = meta.offset, Count = meta.count, ColorStart = meta.cStart, ColorCount = meta.cCount });
            } else if (cs is hclBendStiffnessConstraintSet bndCs) {
                int flags = (bndCs.m_useRestPoseConfig ? 1 : 0) | (bndCs.m_clampBendStiffness ? 2 : 0);
                execSteps.Add(new GpuExecStep { Type = 4, Offset = meta.offset, Count = meta.count, Flags = flags, Param0 = bndCs.m_maxRestPoseHeightSq, ColorStart = meta.cStart, ColorCount = meta.cCount });
            } else if (cs is hclStretchLinkConstraintSet) {
                execSteps.Add(new GpuExecStep { Type = 5, Offset = meta.offset, Count = meta.count, ColorStart = meta.cStart, ColorCount = meta.cCount });
            }
        }

        // Precompute per-frame data for all clips + 1 bind-pose rest frame + optional per-clip smooth warmup frames [Antigravity]
        int totalFrames = clips.Sum(c => c.NumFrames);
        int restFrameIdx = totalFrames;
        int totalWarmupFrames = clips.Sum(c => (c.WarmupPoses != null ? c.WarmupPoses.Count : 0));
        int nFramesAll = totalFrames + 1 + totalWarmupFrames;

        var clipDescs = new GpuClipDesc[clips.Count];
        var frameRefP = new GpuFloat4[nFramesAll * numP];
        var frameRefN = new GpuFloat4[nFramesAll * numP];
        var frameColGoalPos = new GpuFloat4[nFramesAll * colCap];
        var frameColGoalRot = new GpuFloat4[nFramesAll * colCap];
        var frameTm = new GpuTmFrame[nFramesAll];
        var frameInvRoot = new GpuMat34[nFramesAll];
        var framePelvisGround = new GpuFloat4[nFramesAll];

        int tmBi = (int)sim.m_transferMotionData.m_transformIndex;
        if (tmBi <= 0 && pelvisIdx > 0) tmBi = pelvisIdx;

        void FillFrame(int gf, Matrix4x4[] skelW, Matrix4x4[] prevSkelW, bool hasPrev, Matrix4x4 invRoot) {
            probeRt.EvalOp0Public(skelW);
            int rBase = gf * numP;
            for (int i = 0; i < numP; i++) {
                frameRefP[rBase + i] = new GpuFloat4(probeRt.RefP[i], 0f);
                frameRefN[rBase + i] = new GpuFloat4(probeRt.RefN[i], 0f);
            }
            int cBase = gf * colCap;
            for (int ci = 0; ci < nCol; ci++) {
                int bi = (int)sim.m_collidableTransformMap.m_transformIndices[ci];
                var wm = sim.m_collidableTransformMap.m_offsets[ci] * skelW[bi];
                frameColGoalPos[cBase + ci] = new GpuFloat4(wm.Translation, 0f);
                frameColGoalRot[cBase + ci] = new GpuFloat4(ExtractUnitQuat(wm));
            }
            if (hasPrev && tmBi >= 0 && tmBi < skelW.Length && prevSkelW != null) {
                var prevM = Matrix4x4.CreateFromQuaternion(ExtractUnitQuat(prevSkelW[tmBi])) * Matrix4x4.CreateTranslation(prevSkelW[tmBi].Translation);
                var curM = Matrix4x4.CreateFromQuaternion(ExtractUnitQuat(skelW[tmBi])) * Matrix4x4.CreateTranslation(skelW[tmBi].Translation);
                if (Matrix4x4.Invert(prevM, out var invPrevM)) {
                    var deltaM = curM * invPrevM;
                    var deltaTrans = deltaM.Translation;
                    var deltaQ = ExtractUnitQuat(deltaM);
                    if (deltaQ.W < 0f) deltaQ = new Quaternion(-deltaQ.X, -deltaQ.Y, -deltaQ.Z, -deltaQ.W);
                    frameTm[gf] = new GpuTmFrame {
                        DeltaTx = deltaTrans.X, DeltaTy = deltaTrans.Y, DeltaTz = deltaTrans.Z,
                        HasDelta = 1,
                        DqX = deltaQ.X, DqY = deltaQ.Y, DqZ = deltaQ.Z, DqW = deltaQ.W,
                        P00 = prevM.M11, P01 = prevM.M12, P02 = prevM.M13, Ptx = prevM.M41,
                        P10 = prevM.M21, P11 = prevM.M22, P12 = prevM.M23, Pty = prevM.M42,
                        P20 = prevM.M31, P21 = prevM.M32, P22 = prevM.M33, Ptz = prevM.M43,
                        I00 = invPrevM.M11, I01 = invPrevM.M12, I02 = invPrevM.M13, Itx = invPrevM.M41,
                        I10 = invPrevM.M21, I11 = invPrevM.M22, I12 = invPrevM.M23, Ity = invPrevM.M42,
                        I20 = invPrevM.M31, I21 = invPrevM.M32, I22 = invPrevM.M33, Itz = invPrevM.M43,
                    };
                }
            }
            frameInvRoot[gf] = GpuMat34.FromMatrix4x4(invRoot);
            var pelvis = (pelvisIdx >= 0 && pelvisIdx < skelW.Length)
                ? Vector3.Transform(skelW[pelvisIdx].Translation, invRoot)
                : new Vector3(0f, 0.90f, 0f);
            float gY = (bodyMinY != null && gf < bodyMinY.Length) ? MathF.Min(0.0f, bodyMinY[gf]) : 0.0f;
            framePelvisGround[gf] = new GpuFloat4(pelvis.X, pelvis.Y, pelvis.Z, gY);
        }

        int curF = 0;
        int curWarmF = restFrameIdx + 1;
        for (int ci = 0; ci < clips.Count; ci++) {
            var dc = clips[ci];
            int wStart = -1, wCnt = 0;
            if (dc.WarmupPoses != null && dc.WarmupPoses.Count > 0) {
                wStart = curWarmF;
                wCnt = dc.WarmupPoses.Count;
                var invR0 = Matrix4x4.CreateTranslation(-dc.RootOffsets[0]) * Matrix4x4.CreateRotationY(-dc.RootYaws[0]);
                for (int s = 0; s < wCnt; s++) {
                    FillFrame(curWarmF, dc.WarmupPoses[s], s > 0 ? dc.WarmupPoses[s - 1] : null, s > 0, invR0);
                    curWarmF++;
                }
            }
            clipDescs[ci] = new GpuClipDesc {
                StartFrame = curF,
                NumFrames = dc.NumFrames,
                IsIdle = IsIdleClipName(dc.Name) ? 1 : 0,
                IsTurn = IsTurnClipName(dc.Name) ? 1 : 0,
                WarmupStart = wStart,
                WarmupCount = wCnt,
            };
            for (int f = 0; f < dc.NumFrames; f++) {
                var invR = Matrix4x4.CreateTranslation(-dc.RootOffsets[f]) * Matrix4x4.CreateRotationY(-dc.RootYaws[f]);
                FillFrame(curF, dc.WorldPoses[f], f > 0 ? dc.WorldPoses[f - 1] : null, f > 0, invR);
                curF++;
            }
        }
        FillFrame(restFrameIdx, dstRefW, null, false, Matrix4x4.Identity);

        var frameRefFloorY = new float[nFramesAll];
        for (int gf = 0; gf < totalFrames; gf++) {
            float gY = framePelvisGround[gf].W;
            float rMinY = (targetRefMinY != null && gf < targetRefMinY.Length) ? targetRefMinY[gf] : gY;
            frameRefFloorY[gf] = MathF.Min(gY, rMinY);
        }
        var f2e = new int[nFramesAll];
        Array.Fill(f2e, -1);
        if (frameToEvalIdx != null) {
            int cpLen = Math.Min(totalFrames, frameToEvalIdx.Length);
            Array.Copy(frameToEvalIdx, f2e, cpLen);
        }

        pack.NumP = numP;
        pack.NumFixed = numFixed;
        pack.FixCap = fixCap;
        pack.NDyn = dynArr.Length;
        pack.NHem = hemArr.Length;
        pack.NCol = nCol;
        pack.ColCap = colCap;
        pack.NExec = execSteps.Count;
        pack.NClips = clips.Count;
        pack.TotalFrames = totalFrames;
        pack.RestFrameIdx = restFrameIdx;
        pack.NumSolveIters = probeRt.NumSolveIterations;
        pack.AdaptStiff = probeRt.AdaptConstraintStiffness ? 1 : 0;
        pack.UseLandCol = sim.m_landscapeCollisionEnabled ? 1 : 0;
        pack.NVisEdges = visualEdgesList.Count;
        pack.NEvalFrames = nEvalFrames;
        pack.GravX = sim.m_simulationInfo.m_gravity.X;
        pack.GravY = sim.m_simulationInfo.m_gravity.Y;
        pack.GravZ = sim.m_simulationInfo.m_gravity.Z;

        pack.PStatic = pStatic;
        pack.ParticleDepth = geomBasis.Depth;
        if (limbProbes != null && limbProbes.Enabled && limbProbes.ProbePosFlat.Length >= totalFrames * limbProbes.NumProbes) {
            pack.NLimbProbes = limbProbes.NumProbes;
            var pPos = new GpuFloat4[limbProbes.ProbePosFlat.Length];
            for (int i = 0; i < pPos.Length; i++) pPos[i] = new GpuFloat4(limbProbes.ProbePosFlat[i], 0f);
            var pAx = new GpuFloat4[limbProbes.ProbeRefAxis.Length];
            for (int i = 0; i < pAx.Length; i++) pAx[i] = new GpuFloat4(limbProbes.ProbeRefAxis[i], 0f);
            pack.FrameProbePos = pPos;
            pack.FrameProbeAxis = pAx;
        } else {
            pack.NLimbProbes = 0;
            pack.FrameProbePos = new GpuFloat4[1];
            pack.FrameProbeAxis = new GpuFloat4[1];
        }
        pack.FixedIdx = numFixed > 0 ? probeRt.FixedParticles : new int[1];
        pack.DynIdx = dynArr.Length > 0 ? dynArr : new int[1];
        pack.HemIdx = hemArr.Length > 0 ? hemArr : new int[1];
        pack.ColType = colTypes;
        pack.ColEnabled = colEnabled;
        pack.ExecSteps = execSteps.ToArray();
        pack.ColorRanges = colorRanges.Count > 0 ? colorRanges.ToArray() : new GpuColorRange[1];
        pack.LrItems = lrAll.Count > 0 ? lrAll.ToArray() : new GpuLrItem[1];
        pack.CmpItems = cmpAll.Count > 0 ? cmpAll.ToArray() : new GpuLinkItem[1];
        pack.StdItems = stdAll.Count > 0 ? stdAll.ToArray() : new GpuLinkItem[1];
        pack.BndItems = bndAll.Count > 0 ? bndAll.ToArray() : new GpuBendItem[1];
        pack.StrItems = strAll.Count > 0 ? strAll.ToArray() : new GpuLinkItem[1];
        pack.Clips = clipDescs;
        pack.FrameRefP = frameRefP;
        pack.FrameRefN = frameRefN;
        pack.FrameColGoalPos = frameColGoalPos;
        pack.FrameColGoalRot = frameColGoalRot;
        pack.FrameTm = frameTm;
        pack.FrameInvRoot = frameInvRoot;
        pack.FramePelvisGround = framePelvisGround;
        pack.AuthoredRestPos = authoredRestPos;
        pack.AuthoredRestNorm = authoredRestNorm;
        pack.ParticleSideSign = particleSideSign;
        pack.VisualEdges = visualEdgesList.Count > 0 ? visualEdgesList.ToArray() : new GpuVisEdge[1];
        var vertEdgesArr = ClothQaStructureAudit.BuildVerticalEdges(probeRt, dstRefW);
        var simDehArr = ClothQaStructureAudit.BuildSimDihedralEdges(probeRt);
        var simZones = ClothQaStructureAudit.BuildSimZoneTopology(probeRt);
        pack.ClothHeightSpanMm = ClothQaStructureAudit.ComputeClothHeightSpanMm(probeRt, dstRefW);
        pack.NVertEdges = vertEdgesArr.Length;
        pack.NSimDihedral = simDehArr.Length;
        pack.NSimZoneTris = simZones.ActiveZoneCount > 0 ? simZones.Tris.Length : 0;
        pack.VertEdges = vertEdgesArr.Length > 0 ? vertEdgesArr : new ClothQaStructureAudit.VertEdge[1];
        pack.SimDihedralEdges = simDehArr.Length > 0 ? simDehArr : new ClothQaStructureAudit.SimDihedralEdge[1];
        pack.SimZoneTris = simZones.Tris.Length > 0 ? simZones.Tris : new ClothQaStructureAudit.SimZoneTri[1];
        pack.SimZoneRestArea = simZones.ZoneRestArea;
        pack.FrameRefFloorY = frameRefFloorY;
        pack.FrameToEvalIdx = f2e;
        // Order tasks longest-clip-first so hardware scheduler eliminates tail stragglers and maximizes L2 cache reuse across candidates
        var sortedClips = Enumerable.Range(0, clips.Count).OrderByDescending(i => clips[i].NumFrames).ToList();
        sortedClips.Add(-1); // Bind-pose 30-step rest task backfills tail gaps
        pack.TaskClipMap = sortedClips.ToArray();
        return pack;
    }

    internal static ulong CalcLocalMemBytes(GpuHostPack p, int lws) {
        int floats = 6 * p.NumP + 3 * p.FixCap + 30 * p.ColCap + 20 + lws + HistBins + 2 * p.ColCap;
        return (ulong)floats * 4UL;
    }

    internal static bool CheckGpuEligibility(
        OpenClDeviceContext dev, GpuHostPack p, int lws, int maxGpuParticles,
        out ulong dynLocalBytes, out string fallbackReason)
    {
        dynLocalBytes = CalcLocalMemBytes(p, lws);
        ulong physTotalLocalBytes = dynLocalBytes + dev.KernelStaticLocalMemBytes + LocalMemSafetyReserveBytes;
        ulong selfRadarLocalBytes = (ulong)(4097 + 256 + Math.Max(64, lws) + 16) * 4UL + LocalMemSafetyReserveBytes;
        int limitP = maxGpuParticles > 0 ? maxGpuParticles : DefaultMaxGpuParticles;
        if (p.NumP > limitP) {
            fallbackReason = $"Super-dense cloth ({p.NumP} particles > GPU guardrail limit {limitP}; needs {dynLocalBytes / 1024.0:F1} KB local mem)";
            return false;
        }
        if (physTotalLocalBytes > dev.LocalMemBytes) {
            fallbackReason = $"On-chip __local memory overflow ({dynLocalBytes} B dyn + {dev.KernelStaticLocalMemBytes} B static + {LocalMemSafetyReserveBytes} B reserve > device {dev.LocalMemBytes} B)";
            return false;
        }
        if (selfRadarLocalBytes > dev.LocalMemBytes) {
            fallbackReason = $"Track C self-radar __local memory overflow ({selfRadarLocalBytes} B > device {dev.LocalMemBytes} B)";
            return false;
        }
        fallbackReason = "";
        return true;
    }

    internal static void BindStaticKernelArgs(IntPtr k, GpuHostPack p) {
        int v; float fv;
        v = p.NumP; Cl.Check(Cl.clSetKernelArg(k, 1, 4, ref v), "arg1");
        v = p.NumFixed; Cl.Check(Cl.clSetKernelArg(k, 2, 4, ref v), "arg2");
        v = p.NDyn; Cl.Check(Cl.clSetKernelArg(k, 3, 4, ref v), "arg3");
        v = p.NHem; Cl.Check(Cl.clSetKernelArg(k, 4, 4, ref v), "arg4");
        v = p.NCol; Cl.Check(Cl.clSetKernelArg(k, 5, 4, ref v), "arg5");
        v = p.NExec; Cl.Check(Cl.clSetKernelArg(k, 6, 4, ref v), "arg6");
        v = p.NClips; Cl.Check(Cl.clSetKernelArg(k, 7, 4, ref v), "arg7");
        v = p.TotalFrames; Cl.Check(Cl.clSetKernelArg(k, 8, 4, ref v), "arg8");
        v = p.RestFrameIdx; Cl.Check(Cl.clSetKernelArg(k, 9, 4, ref v), "arg9");
        v = p.NumSolveIters; Cl.Check(Cl.clSetKernelArg(k, 10, 4, ref v), "arg10");
        v = p.AdaptStiff; Cl.Check(Cl.clSetKernelArg(k, 11, 4, ref v), "arg11");
        v = p.UseLandCol; Cl.Check(Cl.clSetKernelArg(k, 12, 4, ref v), "arg12");
        fv = p.GravX; Cl.Check(Cl.clSetKernelArg(k, 15, 4, ref fv), "arg15");
        fv = p.GravY; Cl.Check(Cl.clSetKernelArg(k, 16, 4, ref fv), "arg16");
        fv = p.GravZ; Cl.Check(Cl.clSetKernelArg(k, 17, 4, ref fv), "arg17");
        v = p.NVisEdges; Cl.Check(Cl.clSetKernelArg(k, 18, 4, ref v), "arg18");
        v = p.NEvalFrames; Cl.Check(Cl.clSetKernelArg(k, 19, 4, ref v), "arg19");

        IntPtr[] bufs = {
            p.BufPStatic, p.BufFixedIdx, p.BufDynIdx, p.BufHemIdx, p.BufColType, p.BufColEnabled,
            p.BufExecSteps, p.BufColorRanges, p.BufLrItems, p.BufCmpItems, p.BufStdItems, p.BufBndItems, p.BufStrItems,
            p.BufClips, p.BufFrameRefP, p.BufFrameRefN, p.BufFrameColGoalPos, p.BufFrameColGoalRot,
            p.BufFrameTm, p.BufFrameInvRoot, p.BufFramePelvisGround, p.BufAuthoredRestPos, p.BufAuthoredRestNorm,
            p.BufTaskClipMap, p.BufParticleSideSign, p.BufVisualEdges, p.BufFrameRefFloorY, p.BufFrameToEvalIdx
        };
        nuint ptrSz = (nuint)IntPtr.Size;
        for (int i = 0; i < bufs.Length; i++) {
            IntPtr b = bufs[i];
            Cl.Check(Cl.clSetKernelArg(k, (uint)(21 + i), ptrSz, ref b), $"arg{21 + i}");
        }
        v = p.NVertEdges; Cl.Check(Cl.clSetKernelArg(k, 60, 4, ref v), "arg60");
        v = p.NSimDihedral; Cl.Check(Cl.clSetKernelArg(k, 61, 4, ref v), "arg61");
        v = p.NSimZoneTris; Cl.Check(Cl.clSetKernelArg(k, 62, 4, ref v), "arg62");
        IntPtr b63 = p.BufVertEdges; Cl.Check(Cl.clSetKernelArg(k, 63, ptrSz, ref b63), "arg63");
        IntPtr b64 = p.BufSimDihedralEdges; Cl.Check(Cl.clSetKernelArg(k, 64, ptrSz, ref b64), "arg64");
        IntPtr b65 = p.BufSimZoneTris; Cl.Check(Cl.clSetKernelArg(k, 65, ptrSz, ref b65), "arg65");
        IntPtr b66 = p.BufSimZoneRestArea; Cl.Check(Cl.clSetKernelArg(k, 66, ptrSz, ref b66), "arg66");
        IntPtr b67 = p.BufParticleDepth; Cl.Check(Cl.clSetKernelArg(k, 67, ptrSz, ref b67), "arg67");
        v = p.NLimbProbes; Cl.Check(Cl.clSetKernelArg(k, 68, 4, ref v), "arg68");
        IntPtr b69 = p.BufFrameProbePos; Cl.Check(Cl.clSetKernelArg(k, 69, ptrSz, ref b69), "arg69");
        IntPtr b70 = p.BufFrameProbeAxis; Cl.Check(Cl.clSetKernelArg(k, 70, ptrSz, ref b70), "arg70");
    }

    internal static double EvalHistogramQuantile(uint[] hist, int offset, int bins, double minVal, double step, double q, double maxCap) {
        ulong total = 0;
        for (int i = 0; i < bins; i++) total += hist[offset + i];
        if (total == 0) return minVal;
        double target = Math.Clamp(q, 0.0, 1.0) * total;
        ulong cum = 0;
        for (int i = 0; i < bins; i++) {
            uint c = hist[offset + i];
            if (cum + c >= target && c > 0) {
                double frac = Math.Clamp((target - cum) / c, 0.0, 1.0);
                double val = minVal + (i + frac) * step;
                return Math.Min(val, maxCap);
            }
            cum += c;
        }
        return Math.Min(minVal + bins * step, maxCap);
    }

    internal static GpuCandStats[] MergeCandStats(int nC, int nClips, int nDyn, GpuRestStats[] restStats, GpuClipStats[] clipStats) {
        var res = new GpuCandStats[nC];
        for (int cid = 0; cid < nC; cid++) {
            int nanF = 0, gPenF = 0, gExF = 0, lrLock = 0, runF = 0, motF = 0, idlF = 0, motStepF = 0, idlStepF = 0;
            int visFold = 0, visExtStr = 0, visTotal = 0;
            int hemInvCnt = 0, hemInvTotal = 0, simCrCnt = 0, simDehTot = 0;
            int simCrPeak = 0, simZoneBunchF = 0, simZoneEvalF = 0;
            float hemInvMax = 0f, simZoneMin = 1f;
            int popF = 0, ringTear = 0, ringTot = 0, limbCnt = 0, limbTot = 0;
            float popMax = 0f, ringMax = 1f, dynAreaMax = 1f, dynZoneMax = 1f, limbMax = 0f;
            int hasIdle = 0;
            float maxPel = 0f, lagSum = 0f, offSum = 0f, velSum = 0f, jitMax = 0f;
            float idlSum = 0f, idlMax = 0f, gPenMax = 0f, gExMax = 0f, hemMax = 0f;
            float turnErrSum = 0f, allErrSum = 0f;
            float turnCrossMax = 0f, allCrossMax = 0f;
            int turnCnt = 0, allCnt = 0;

            int baseOff = cid * nClips;
            for (int cIdx = 0; cIdx < nClips; cIdx++) {
                var cs = clipStats[baseOff + cIdx];
                nanF += cs.NanOrExplodeFrames;
                gPenF += cs.GroundPenFrames;
                gExF += cs.GroundExcessFrames;
                lrLock += cs.LrLockCount;
                runF += cs.RunFrames;
                motF += cs.MotionFrames;
                idlF += cs.IdleFrames;
                motStepF += cs.MotionStepFrames;
                idlStepF += cs.IdleStepFrames;
                visFold += cs.VisFoldCnt;
                visExtStr += cs.VisExtStretchCnt;
                visTotal += cs.VisEdgeTotal;
                hemInvCnt += cs.HemInvCnt;
                hemInvTotal += cs.HemInvTotal;
                simCrCnt += cs.SimCreaseCnt;
                simDehTot += cs.SimDihedralTotal;
                if (cs.SimCreasePeakEdges > simCrPeak) simCrPeak = cs.SimCreasePeakEdges;
                simZoneBunchF += cs.SimZoneBunchFrames;
                simZoneEvalF += cs.SimZoneEvalFrames;
                if (cs.HemInvMaxMm > hemInvMax) hemInvMax = cs.HemInvMaxMm;
                if (cs.SimZoneEvalFrames > 0 && cs.SimZoneMinRatio < simZoneMin) simZoneMin = cs.SimZoneMinRatio;
                popF += cs.PopFrames;
                if (cs.PopMaxMm > popMax) popMax = cs.PopMaxMm;
                ringTear += cs.RingTearCnt;
                ringTot += cs.RingEdgeTotal;
                if (cs.RingStretchMax > ringMax) ringMax = cs.RingStretchMax;
                if (cs.DynAreaMaxRatio > dynAreaMax) dynAreaMax = cs.DynAreaMaxRatio;
                if (cs.DynZoneMaxRatio > dynZoneMax) dynZoneMax = cs.DynZoneMaxRatio;
                limbCnt += cs.LimbExpCnt;
                limbTot += cs.LimbExpTotal;
                if (cs.LimbExpMaxMm > limbMax) limbMax = cs.LimbExpMaxMm;
                if (cs.IdleFrames > 0) hasIdle = 1;
                if (cs.MaxPelvisDistM > maxPel) maxPel = cs.MaxPelvisDistM;
                lagSum += cs.MotionLagSumMm;
                offSum += cs.MotionOffsetRefSumMm;
                velSum += cs.MotionRelVelSumMps;
                if (cs.JitterMaxMm > jitMax) jitMax = cs.JitterMaxMm;
                idlSum += cs.IdleJitterSumMm;
                if (cs.IdleJitterMaxMm > idlMax) idlMax = cs.IdleJitterMaxMm;
                if (cs.GroundPenMaxMm > gPenMax) gPenMax = cs.GroundPenMaxMm;
                if (cs.GroundExcessMaxMm > gExMax) gExMax = cs.GroundExcessMaxMm;
                if (cs.HemLiftMaxMm > hemMax) hemMax = cs.HemLiftMaxMm;
                float crossR = cs.TailSideTotal > 0 ? ((float)cs.TailCrossCnt / cs.TailSideTotal) : 0f;
                if (cs.HasTail != 0) {
                    allErrSum += cs.EndRmsMm;
                    allCnt++;
                    if (crossR > allCrossMax) allCrossMax = crossR;
                    if (cs.IsTurn != 0) {
                        turnErrSum += cs.EndRmsMm;
                        turnCnt++;
                        if (crossR > turnCrossMax) turnCrossMax = crossR;
                    }
                }
            }

            float mDen = (float)(motF * nDyn);
            float mStepDen = (float)(motStepF * nDyn);
            float iStepDen = (float)(idlStepF * nDyn);
            res[cid] = new GpuCandStats {
                NanOrExplodeFrames = nanF,
                GroundPenFrames = gPenF,
                GroundExcessFrames = gExF,
                LrLockCount = lrLock,
                LrTotalCount = runF * nDyn,
                VisFoldCnt = visFold,
                VisExtStretchCnt = visExtStr,
                VisEdgeTotal = visTotal,
                HemInvCnt = hemInvCnt,
                HemInvTotal = hemInvTotal,
                SimCreaseCnt = simCrCnt,
                SimDihedralTotal = simDehTot,
                SimCreasePeakEdges = simCrPeak,
                SimZoneBunchFrames = simZoneBunchF,
                SimZoneEvalFrames = simZoneEvalF,
                HasIdleClip = hasIdle,
                PopFrames = popF,
                MotionStepFrames = motStepF,
                RingTearCnt = ringTear,
                RingEdgeTotal = ringTot,
                LimbExpCnt = limbCnt,
                LimbExpTotal = limbTot,
                MaxPelvisDistM = maxPel,
                RestBulgeMeanMm = restStats[cid].RestBulgeMeanMm,
                RestBulgeMaxMm = restStats[cid].RestBulgeMaxMm,
                RestIndentMeanMm = restStats[cid].RestIndentMeanMm,
                RestIndentMaxMm = restStats[cid].RestIndentMaxMm,
                MotionLagMeanMm = mDen > 0.5f ? (lagSum / mDen) : 0f,
                MotionOffsetRefMeanMm = mDen > 0.5f ? (offSum / mDen) : 0f,
                MotionRelVelMeanMps = mStepDen > 0.5f ? (velSum / mStepDen) : 0f,
                JitterMaxMm = jitMax,
                IdleJitterMeanMm = iStepDen > 0.5f ? (idlSum / iStepDen) : 0f,
                IdleJitterMaxMm = idlMax,
                GroundPenMaxMm = gPenMax,
                GroundExcessMaxMm = gExMax,
                HemLiftMaxMm = hemMax,
                TurnRecoveryErrMm = turnCnt > 0 ? (turnErrSum / turnCnt) : (allCnt > 0 ? (allErrSum / allCnt) : 0f),
                TurnCrossMidlineRatio = turnCnt > 0 ? turnCrossMax : allCrossMax,
                FoldCreaseRatio = visTotal > 0 ? ((float)visFold / visTotal) : 0f,
                SimExtStretchRatio = visTotal > 0 ? ((float)visExtStr / visTotal) : 0f,
                HemInvRatio = hemInvTotal > 0 ? ((float)hemInvCnt / hemInvTotal) : 0f,
                HemInvMaxMm = hemInvMax,
                SimCreaseRatio = simDehTot > 0 ? ((float)simCrCnt / simDehTot) : 0f,
                SimZoneMinRatio = simZoneEvalF > 0 ? simZoneMin : 1f,
                SimLocalBunchFrameRatio = simZoneEvalF > 0 ? ((float)simZoneBunchF / simZoneEvalF) : 0f,
                PopMaxMm = popMax,
                PopFrameRatio = motStepF > 0 ? ((float)popF / motStepF) : 0f,
                RingStretchMax = ringMax,
                RingTearRatio = ringTot > 0 ? ((float)ringTear / ringTot) : 0f,
                DynAreaMaxRatio = dynAreaMax,
                DynZoneMaxRatio = dynZoneMax,
                LimbExpRatio = limbTot > 0 ? ((float)limbCnt / limbTot) : 0f,
                LimbExpMaxMm = limbMax,
            };
        }
        return res;
    }

    internal sealed class GpuDispatchView {
        public int NActiveClips;
        public int NEvalFrames;
        public IntPtr BufTaskClipMap;
        public IntPtr BufFrameToEvalIdx;
    }

    internal sealed class GpuDispatchResult {
        public GpuCandStats[] Stats;
        public GpuClipStats[] ClipStats;
        public uint[] ClipHists;
        public float[] RestBulgeDyn;
        public long[] ColContactHits;     // [nC * colCap] summed over active clips [Antigravity]
        public double[] ColLimbBlameMm;   // [nC * colCap] summed over active clips [Antigravity]
        public GpuCandColGeom[] CandColGeom; // [nC * colCap] patched collider geom for Kernel 2b body blame [Antigravity]
        public GpuFloat4[] DumpRest;
        public GpuFloat4[] DumpFrames;
        public double PackMs, WriteMs, KernelMs, ReadMs, WallMs, HostCpuPct;
        public int NanCount;
    }

    internal static GpuDispatchResult DispatchGpuBatch(
        OpenClDeviceContext dev, GpuHostPack pack, ClothQaRunner.ClothSimRuntime probeRt,
        int pelvisIdx, List<BenchCandidate> cands, int lws, bool dumpMode, bool useColorParallel,
        int maxGpuParticles = DefaultMaxGpuParticles, IntPtr bEvalSimPosOut = default, GpuDispatchView view = null)
    {
        int nC = cands.Count;
        int nActiveClips = view != null ? view.NActiveClips : pack.NClips;
        int nActiveEval = view != null ? view.NEvalFrames : pack.NEvalFrames;
        int nTasks = nActiveClips + 1;
        bool writeEvalSim = bEvalSimPosOut != IntPtr.Zero && nActiveEval > 0;
        if (Marshal.SizeOf<GpuCandParams>() != 144 || Marshal.SizeOf<GpuClipStats>() != 208) {
            throw new InvalidOperationException($"Struct 16B alignment mismatch: CandParams={Marshal.SizeOf<GpuCandParams>()}B (expect 144), ClipStats={Marshal.SizeOf<GpuClipStats>()}B (expect 208)");
        }
        if (!CheckGpuEligibility(dev, pack, lws, maxGpuParticles, out ulong lmemBytes, out string fbReason)) {
            throw new InvalidOperationException($"GPU guardrail triggered for {probeRt.Name}: {fbReason}");
        }

        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var swWall = Stopwatch.StartNew();

        var sw = Stopwatch.StartNew();
        PackCandidates(probeRt, pelvisIdx, pack.ColCap, cands, out var cParams, out var cColGeom);
        sw.Stop();
        double packMs = sw.Elapsed.TotalMilliseconds;

        ulong rw = Cl.MEM_READ_WRITE;
        ulong wo = Cl.MEM_WRITE_ONLY;
        IntPtr bParams = IntPtr.Zero, bColGeom = IntPtr.Zero, bKin = IntPtr.Zero;
        IntPtr bRestStats = IntPtr.Zero, bClipStats = IntPtr.Zero, bBulge = IntPtr.Zero, bDumpR = IntPtr.Zero, bDumpF = IntPtr.Zero;
        IntPtr bClipHists = IntPtr.Zero, bEvalSimDummy = IntPtr.Zero;
        IntPtr bClipColHits = IntPtr.Zero, bClipColLimbBlame = IntPtr.Zero;
        IntPtr ev = IntPtr.Zero;

        try {
            sw.Restart();
            bParams = Cl.CreateBufferFromArray(dev.Context, Cl.MEM_READ_ONLY, cParams);
            bColGeom = Cl.CreateBufferFromArray(dev.Context, Cl.MEM_READ_ONLY, cColGeom);
            bKin = Cl.CreateEmptyBuffer(dev.Context, rw, (nuint)((long)nC * Math.Max(1, nActiveClips) * 3L * pack.NumP * 16L));
            bRestStats = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Marshal.SizeOf<GpuRestStats>()));
            bClipStats = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Math.Max(1, nActiveClips) * Marshal.SizeOf<GpuClipStats>()));
            bBulge = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Math.Max(1, pack.NDyn) * 4L));
            bDumpR = Cl.CreateEmptyBuffer(dev.Context, wo, dumpMode ? (nuint)((long)nC * pack.NumP * 16L) : 16);
            bDumpF = Cl.CreateEmptyBuffer(dev.Context, wo, dumpMode ? (nuint)((long)nC * pack.TotalFrames * pack.NumP * 16L) : 16);
            bClipHists = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Math.Max(1, nActiveClips) * HistBins * 4L));
            bClipColHits = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Math.Max(1, nActiveClips) * pack.ColCap * 4L));
            bClipColLimbBlame = Cl.CreateEmptyBuffer(dev.Context, wo, (nuint)((long)nC * Math.Max(1, nActiveClips) * pack.ColCap * 4L));
            IntPtr bEvalArg = bEvalSimPosOut;
            if (!writeEvalSim) {
                bEvalSimDummy = Cl.CreateEmptyBuffer(dev.Context, wo, 16);
                bEvalArg = bEvalSimDummy;
            }
            sw.Stop();
            double writeMs = sw.Elapsed.TotalMilliseconds;

            IntPtr k = dev.Kernel;
            nuint ptrSz = (nuint)IntPtr.Size;
            int v;
            v = nC; Cl.Check(Cl.clSetKernelArg(k, 0, 4, ref v), "arg0");
            v = dumpMode ? 1 : 0; Cl.Check(Cl.clSetKernelArg(k, 13, 4, ref v), "arg13");
            v = useColorParallel ? 1 : 0; Cl.Check(Cl.clSetKernelArg(k, 14, 4, ref v), "arg14");
            v = writeEvalSim ? 1 : 0; Cl.Check(Cl.clSetKernelArg(k, 20, 4, ref v), "arg20");
            BindStaticKernelArgs(k, pack);
            if (view != null) {
                v = nActiveClips; Cl.Check(Cl.clSetKernelArg(k, 7, 4, ref v), "arg7_view");
                v = nActiveEval; Cl.Check(Cl.clSetKernelArg(k, 19, 4, ref v), "arg19_view");
                IntPtr bTm = view.BufTaskClipMap; Cl.Check(Cl.clSetKernelArg(k, 44, ptrSz, ref bTm), "arg44_view");
                IntPtr bF2e = view.BufFrameToEvalIdx; Cl.Check(Cl.clSetKernelArg(k, 48, ptrSz, ref bF2e), "arg48_view");
            }
            Cl.Check(Cl.clSetKernelArg(k, 49, ptrSz, ref bParams), "arg49");
            Cl.Check(Cl.clSetKernelArg(k, 50, ptrSz, ref bColGeom), "arg50");
            Cl.Check(Cl.clSetKernelArg(k, 51, ptrSz, ref bKin), "arg51");
            Cl.Check(Cl.clSetKernelArg(k, 52, ptrSz, ref bRestStats), "arg52");
            Cl.Check(Cl.clSetKernelArg(k, 53, ptrSz, ref bClipStats), "arg53");
            Cl.Check(Cl.clSetKernelArg(k, 54, ptrSz, ref bBulge), "arg54");
            Cl.Check(Cl.clSetKernelArg(k, 55, ptrSz, ref bDumpR), "arg55");
            Cl.Check(Cl.clSetKernelArg(k, 56, ptrSz, ref bDumpF), "arg56");
            Cl.Check(Cl.clSetKernelArg(k, 57, ptrSz, ref bClipHists), "arg57");
            Cl.Check(Cl.clSetKernelArg(k, 58, ptrSz, ref bEvalArg), "arg58");
            Cl.Check(Cl.clSetKernelArgNull(k, 59, (nuint)lmemBytes, IntPtr.Zero), "arg59(lmem)");
            Cl.Check(Cl.clSetKernelArg(k, 71, ptrSz, ref bClipColHits), "arg71");
            Cl.Check(Cl.clSetKernelArg(k, 72, ptrSz, ref bClipColLimbBlame), "arg72");

            long totalWgs = (long)nC * nTasks;
            var gws = new[] { (nuint)(totalWgs * lws) };
            var lwsArr = new[] { (nuint)lws };
            Cl.Check(Cl.clEnqueueNDRangeKernel(dev.Queue, k, 1, IntPtr.Zero, gws, lwsArr, 0, IntPtr.Zero, out ev), "clEnqueueNDRangeKernel");
            Cl.Check(Cl.clWaitForEvents(1, new[] { ev }), "clWaitForEvents");
            Cl.Check(Cl.clGetEventProfilingInfo(ev, Cl.PROFILING_COMMAND_START, 8, out ulong tStart, out _), "profStart");
            Cl.Check(Cl.clGetEventProfilingInfo(ev, Cl.PROFILING_COMMAND_END, 8, out ulong tEnd, out _), "profEnd");
            double kernelMs = (tEnd >= tStart ? (tEnd - tStart) : 0UL) / 1e6;

            sw.Restart();
            var restStats = new GpuRestStats[nC];
            var clipStats = new GpuClipStats[nC * Math.Max(1, nActiveClips)];
            var bulge = new float[nC * Math.Max(1, pack.NDyn)];
            var clipHists = writeEvalSim ? new uint[nC * Math.Max(1, nActiveClips) * HistBins] : null;
            var clipColHits = writeEvalSim ? new uint[nC * Math.Max(1, nActiveClips) * pack.ColCap] : null;
            var clipColLimb = writeEvalSim ? new uint[nC * Math.Max(1, nActiveClips) * pack.ColCap] : null;
            Cl.ReadArray(dev.Queue, bRestStats, restStats);
            Cl.ReadArray(dev.Queue, bClipStats, clipStats);
            var stats = MergeCandStats(nC, nActiveClips, pack.NDyn, restStats, clipStats);
            if (dumpMode || writeEvalSim) Cl.ReadArray(dev.Queue, bBulge, bulge);
            if (writeEvalSim) {
                Cl.ReadArray(dev.Queue, bClipHists, clipHists);
                Cl.ReadArray(dev.Queue, bClipColHits, clipColHits);
                Cl.ReadArray(dev.Queue, bClipColLimbBlame, clipColLimb);
            }
            var colHitsAgg = new long[nC * pack.ColCap];
            var colLimbAgg = new double[nC * pack.ColCap];
            if (writeEvalSim && pack.NCol > 0) {
                for (int ci = 0; ci < nC; ci++) {
                    for (int sl = 0; sl < nActiveClips; sl++) {
                        int srcOff = (ci * nActiveClips + sl) * pack.ColCap;
                        int dstOff = ci * pack.ColCap;
                        for (int kCol = 0; kCol < pack.NCol; kCol++) {
                            colHitsAgg[dstOff + kCol] += clipColHits[srcOff + kCol];
                            colLimbAgg[dstOff + kCol] += clipColLimb[srcOff + kCol] * 0.01;
                        }
                    }
                }
            }
            GpuFloat4[] dumpR = null, dumpF = null;
            if (dumpMode) {
                dumpR = new GpuFloat4[nC * pack.NumP];
                dumpF = new GpuFloat4[nC * pack.TotalFrames * pack.NumP];
                Cl.ReadArray(dev.Queue, bDumpR, dumpR);
                Cl.ReadArray(dev.Queue, bDumpF, dumpF);
            }
            sw.Stop();
            double readMs = sw.Elapsed.TotalMilliseconds;

            swWall.Stop();
            double wallMs = swWall.Elapsed.TotalMilliseconds;
            double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
            double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;

            return new GpuDispatchResult {
                Stats = stats,
                ClipStats = clipStats,
                ClipHists = clipHists,
                RestBulgeDyn = bulge,
                ColContactHits = colHitsAgg,
                ColLimbBlameMm = colLimbAgg,
                CandColGeom = cColGeom,
                DumpRest = dumpR,
                DumpFrames = dumpF,
                PackMs = packMs,
                WriteMs = writeMs,
                KernelMs = kernelMs,
                ReadMs = readMs,
                WallMs = wallMs,
                HostCpuPct = hostCpuPct,
                NanCount = stats.Sum(s => s.NanOrExplodeFrames),
            };
        } finally {
            if (ev != IntPtr.Zero) Cl.clReleaseEvent(ev);
            if (bParams != IntPtr.Zero) Cl.clReleaseMemObject(bParams);
            if (bColGeom != IntPtr.Zero) Cl.clReleaseMemObject(bColGeom);
            if (bKin != IntPtr.Zero) Cl.clReleaseMemObject(bKin);
            if (bRestStats != IntPtr.Zero) Cl.clReleaseMemObject(bRestStats);
            if (bClipStats != IntPtr.Zero) Cl.clReleaseMemObject(bClipStats);
            if (bBulge != IntPtr.Zero) Cl.clReleaseMemObject(bBulge);
            if (bDumpR != IntPtr.Zero) Cl.clReleaseMemObject(bDumpR);
            if (bDumpF != IntPtr.Zero) Cl.clReleaseMemObject(bDumpF);
            if (bClipHists != IntPtr.Zero) Cl.clReleaseMemObject(bClipHists);
            if (bClipColHits != IntPtr.Zero) Cl.clReleaseMemObject(bClipColHits);
            if (bClipColLimbBlame != IntPtr.Zero) Cl.clReleaseMemObject(bClipColLimbBlame);
            if (bEvalSimDummy != IntPtr.Zero) Cl.clReleaseMemObject(bEvalSimDummy);
        }
    }

    static object RunParityCheck(
        OpenClDeviceContext dev, GpuHostPack pack, hclClothData targetCd, int targetMeshIdx, FLVER2.Mesh targetMesh,
        Matrix4x4[] dstRefW, List<ClothQaRunner.DecodedClip> clips, int pelvisIdx,
        List<BenchCandidate> cands, int lws, bool useColorParallel, string modeLabel,
        Vector3[][] cpuRestCache, Vector3[][][] cpuFrameCache, float[][] cpuBulgeCache, int[] cpuNanCache,
        int maxGpuParticles, double passLimitMm = 0.10)
    {
        var gpu = DispatchGpuBatch(dev, pack,
            new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetMesh).AlsoSetRef(dstRefW),
            pelvisIdx, cands, lws, dumpMode: true, useColorParallel: useColorParallel, maxGpuParticles: maxGpuParticles);

        int numP = pack.NumP;
        int nDyn = pack.NDyn;
        int totalF = pack.TotalFrames;
        double gMaxRest = 0, gMaxFrame = 0, gSumFrame = 0, gMaxBulge = 0;
        long gCntFrame = 0;
        int gpuNan = gpu.NanCount;
        int cpuNan = cpuNanCache.Sum();
        var perCand = new List<object>(cands.Count);
        bool allPass = true;

        Console.WriteLine($"\n=== Parity Check [{modeLabel}] ({cands.Count} candidates x {totalF} frames x {numP} particles, lws={lws}, kernel={gpu.KernelMs:F1}ms) ===");
        for (int ci = 0; ci < cands.Count; ci++) {
            double cMaxRest = 0, cMaxFrame = 0, cSumFrame = 0, cMaxBulge = 0;
            int maxF = -1, maxP = -1;
            int rBase = ci * numP;
            for (int p = 0; p < numP; p++) {
                var gp = gpu.DumpRest[rBase + p];
                var cp = cpuRestCache[ci][p];
                double d = Math.Sqrt((gp.X - cp.X) * (gp.X - cp.X) + (gp.Y - cp.Y) * (gp.Y - cp.Y) + (gp.Z - cp.Z) * (gp.Z - cp.Z)) * 1000.0;
                if (d > cMaxRest) cMaxRest = d;
            }
            for (int k = 0; k < nDyn; k++) {
                double bd = Math.Abs(gpu.RestBulgeDyn[ci * nDyn + k] - cpuBulgeCache[ci][k]);
                if (bd > cMaxBulge) cMaxBulge = bd;
            }
            for (int f = 0; f < totalF; f++) {
                int fBase = (ci * totalF + f) * numP;
                var cf = cpuFrameCache[ci][f];
                for (int p = 0; p < numP; p++) {
                    var gp = gpu.DumpFrames[fBase + p];
                    var cp = cf[p];
                    double d = Math.Sqrt((gp.X - cp.X) * (gp.X - cp.X) + (gp.Y - cp.Y) * (gp.Y - cp.Y) + (gp.Z - cp.Z) * (gp.Z - cp.Z)) * 1000.0;
                    cSumFrame += d;
                    if (d > cMaxFrame) { cMaxFrame = d; maxF = f; maxP = p; }
                }
            }
            double cMeanFrame = totalF * numP > 0 ? cSumFrame / (totalF * numP) : 0;
            gSumFrame += cSumFrame;
            gCntFrame += (long)totalF * numP;
            if (cMaxRest > gMaxRest) gMaxRest = cMaxRest;
            if (cMaxFrame > gMaxFrame) gMaxFrame = cMaxFrame;
            if (cMaxBulge > gMaxBulge) gMaxBulge = cMaxBulge;

            bool pass = cMaxFrame <= passLimitMm && cMaxBulge <= 0.05 && gpu.Stats[ci].NanOrExplodeFrames == 0 && cpuNanCache[ci] == 0;
            if (!pass) allPass = false;
            int gt01 = 0, gt1 = 0, gt10 = 0;
            double cMaxNonZeroF = 0;
            int firstGt01F = -1, firstGt01P = -1;
            double firstGt01D = 0;
            for (int f = 0; f < totalF; f++) {
                int fBase = (ci * totalF + f) * numP;
                var cf = cpuFrameCache[ci][f];
                double fMax = 0;
                for (int p = 0; p < numP; p++) {
                    var gp = gpu.DumpFrames[fBase + p];
                    var cp = cf[p];
                    double d = Math.Sqrt((gp.X - cp.X) * (gp.X - cp.X) + (gp.Y - cp.Y) * (gp.Y - cp.Y) + (gp.Z - cp.Z) * (gp.Z - cp.Z)) * 1000.0;
                    if (d > fMax) fMax = d;
                    if (d > 0.1) { gt01++; if (firstGt01F < 0) { firstGt01F = f; firstGt01P = p; firstGt01D = d; } }
                    if (d > 1.0) gt1++;
                    if (d > 10.0) gt10++;
                }
                if (fMax > cMaxNonZeroF) cMaxNonZeroF = fMax;
            }
            double pctGt01 = totalF * numP > 0 ? (100.0 * gt01 / ((double)totalF * numP)) : 0;
            Console.WriteLine($"  [{ci:D2}] {cands[ci].Id,-20} restMax={cMaxRest:F6}mm  frameMean={cMeanFrame:F6}mm  frameMax={cMaxFrame:F4}mm (f={maxF},p={maxP})  bulgeDiff={cMaxBulge:F6}mm  >0.1mm:{pctGt01:F2}% >1mm:{gt1} >10mm:{gt10} first>0.1:(f={firstGt01F},p={firstGt01P},{firstGt01D:F3}mm)  {(pass ? "PASS" : "DIFF")}");
            perCand.Add(new {
                id = cands[ci].Id,
                rest_max_mm = Math.Round(cMaxRest, 6),
                frame_mean_mm = Math.Round(cMeanFrame, 6),
                frame_max_mm = Math.Round(cMaxFrame, 6),
                worst_frame = maxF,
                worst_particle = maxP,
                bulge_diff_mm = Math.Round(cMaxBulge, 6),
                pct_gt_01mm = Math.Round(pctGt01, 4),
                cnt_gt_1mm = gt1,
                cnt_gt_10mm = gt10,
                first_gt_01_frame = firstGt01F,
                first_gt_01_particle = firstGt01P,
                gpu_nan = gpu.Stats[ci].NanOrExplodeFrames,
                cpu_nan = cpuNanCache[ci],
                pass,
            });
        }
        double gMeanFrame = gCntFrame > 0 ? gSumFrame / gCntFrame : 0;
        Console.WriteLine($"[PARITY SUMMARY {modeLabel}] ALL_PASS={allPass}  globalMaxRest={gMaxRest:F6}mm  globalMeanFrame={gMeanFrame:F6}mm  globalMaxFrame={gMaxFrame:F4}mm  globalMaxBulgeDiff={gMaxBulge:F6}mm  gpuNaN={gpuNan}  cpuNaN={cpuNan}");
        return new {
            mode = modeLabel,
            all_pass = allPass,
            kernel_ms = Math.Round(gpu.KernelMs, 2),
            wall_ms = Math.Round(gpu.WallMs, 2),
            global_max_rest_mm = Math.Round(gMaxRest, 6),
            global_mean_frame_mm = Math.Round(gMeanFrame, 6),
            global_max_frame_mm = Math.Round(gMaxFrame, 6),
            global_max_bulge_diff_mm = Math.Round(gMaxBulge, 6),
            gpu_nan = gpuNan,
            cpu_nan = cpuNan,
            candidates = perCand,
        };
    }

    static ClothQaRunner.ClothSimRuntime AlsoSetRef(this ClothQaRunner.ClothSimRuntime rt, Matrix4x4[] refSkelW, float fricMinPenM = ParityFrictionMinPenM) {
        rt.SetRefSkeleton(refSkelW);
        rt.FrictionMinPenM = fricMinPenM;
        return rt;
    }

    static (double wallMs, double hostCpuPct, int done, int nanCnt) RunCpuPhysicsBatch(
        hclClothData targetCd, int targetMeshIdx, FLVER2.Mesh targetMesh,
        Matrix4x4[] dstRefW, List<ClothQaRunner.DecodedClip> clips, GpuHostPack pack,
        int pelvisIdx, List<BenchCandidate> cands, int maxThreads)
    {
        var proc = Process.GetCurrentProcess();
        var cpu0 = proc.TotalProcessorTime;
        var sw = Stopwatch.StartNew();
        int nanCnt = 0;
        var pOpts = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxThreads) };
        Parallel.For(
            0, cands.Count, pOpts,
            () => new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetMesh).AlsoSetRef(dstRefW),
            (ci, _, rt) => {
                rt.ResetAndApplyOverrides(cands[ci].Overrides, pelvisIdx);
                rt.ResetToPose(dstRefW);
                for (int s = 0; s < 30; s++) rt.Step(dstRefW, 1f / 60f, updateDisplay: false);
                int localNan = 0;
                foreach (var dc in clips) {
                    ClothQaRunner.RunClipWarmup(rt, dc); // [Antigravity]
                    for (int f = 0; f < dc.NumFrames; f++) {
                        rt.Step(dc.WorldPoses[f], 1f / 60f, updateDisplay: false);
                        for (int k = 0; k < pack.NDyn; k++) {
                            var p = rt.Pos[pack.DynIdx[k]];
                            if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z)) { localNan++; break; }
                        }
                    }
                }
                if (localNan > 0) System.Threading.Interlocked.Add(ref nanCnt, localNan);
                return rt;
            },
            _ => { }
        );
        sw.Stop();
        double wallMs = sw.Elapsed.TotalMilliseconds;
        double cpuDeltaMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
        double hostCpuPct = wallMs > 0.1 ? (cpuDeltaMs / (wallMs * Math.Max(1, Environment.ProcessorCount))) * 100.0 : 0.0;
        return (wallMs, hostCpuPct, cands.Count, nanCnt);
    }

    public static int RunBench(GpuBenchOptions opt) {
        int maxThreads = opt.MaxThreads > 0 ? opt.MaxThreads : Math.Max(1, Environment.ProcessorCount);
        int lws = SnapPowerOfTwo(opt.LocalWorkSize, 32, 256);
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
        var dstRefW = ClothQaRunner.ComputeRefWorldPoses(dstSkel);

        var allCloths = new List<(hclClothData cd, int meshIdx)>();
        for (int ci = 1; ci < cc.m_clothDatas.Count; ci++) {
            var cd = cc.m_clothDatas[ci];
            if (cd.m_bufferDefinitions.Count < 3) continue;
            string b2Name = cd.m_bufferDefinitions[2].m_name;
            int mi = -1;
            for (int m = 0; m < flv.Meshes.Count; m++) {
                if (flv.Meshes[m].Vertices.Count == cd.m_bufferDefinitions[2].m_numVertices &&
                    flv.Nodes[flv.Meshes[m].NodeIndex].Name.Equals(b2Name, StringComparison.OrdinalIgnoreCase)) { mi = m; break; }
            }
            if (mi >= 0) allCloths.Add((cd, mi));
        }
        int targetIdx = string.IsNullOrWhiteSpace(opt.TargetClothName)
            ? (allCloths.Count == 1 ? 0 : throw new Exception($"--cloth is required. Available: [{string.Join(", ", allCloths.Select(x => x.cd.m_name))}]"))
            : allCloths.FindIndex(x => x.cd.m_name.Equals(opt.TargetClothName.Trim(), StringComparison.OrdinalIgnoreCase));
        if (targetIdx < 0) throw new Exception($"Target cloth '{opt.TargetClothName}' not found.");
        var (targetCd, targetMeshIdx) = allCloths[targetIdx];
        var targetMesh = flv.Meshes[targetMeshIdx];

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
        ClothQaRunner.AttachWarmupBlendPoses(clips, dstSkel, dstRefW); // [Antigravity]

        using var dev = new OpenClDeviceContext(KernelSource, "cloth_batch_solve_wg");
        Console.WriteLine($"[GPU-BENCH v2-P1] OpenCL Device: {dev.DeviceName} ({dev.PlatformName} / {dev.PlatformVersion})");
        Console.WriteLine($"[GPU-BENCH v2-P1] ComputeUnits={dev.ComputeUnits} LocalMem={dev.LocalMemBytes / 1024}KB KernelStaticLMem={dev.KernelStaticLocalMemBytes}B GlobalMem={dev.GlobalMemBytes / (1024 * 1024)}MB KernelBuild={dev.BuildMs}ms BuildOpts='{dev.BuildOptsUsed}' FrictionMinPenM={ParityFrictionMinPenM:E1}");

        var probeRt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetMesh).AlsoSetRef(dstRefW);
        using var pack = BuildGpuPack(probeRt, dstRefW, clips, pelvisIdx);
        bool gpuEligible = CheckGpuEligibility(dev, pack, lws, opt.MaxGpuParticles, out ulong lmemBytes, out string fallbackReason);
        int tasksPerCand = pack.NClips + 1;
        Console.WriteLine($"[GPU-BENCH v2-P1] Cloth={targetCd.m_name} NumP={pack.NumP} (Dyn={pack.NDyn}, Fix={pack.NumFixed}) NCol={pack.NCol} Clips={pack.NClips} TasksPerCand={tasksPerCand} (cand_x_clip) SubSteps={probeRt.AuthoredSubSteps} Iters={pack.NumSolveIters} Adapt={pack.AdaptStiff != 0} LocalMemPerWG={lmemBytes}B ({lmemBytes / 1024.0:F1}KB) MaxGpuP={opt.MaxGpuParticles}");
        Console.WriteLine($"[GPU-BENCH v2-P1] Exec={string.Join(",", pack.ExecSteps.Select(s => s.Type == -1 ? $"Col(x{s.Count})" : $"T{s.Type}(c={s.ColorCount})"))}");
        foreach (var cs in pack.ColoringInfo) {
            Console.WriteLine($"  Coloring {cs.Name,-12}: items={cs.TotalItems,-5} colors={cs.NumColors,-3} maxBucket={cs.MaxBucket}");
        }

        if (!gpuEligible) {
            Console.WriteLine($"\n[GPU-GUARDRAIL FALLBACK] {fallbackReason}");
            Console.WriteLine($"[GPU-GUARDRAIL FALLBACK] Auto-falling back to CPU {maxThreads}T physics engine (zero crash, exact Havok order).");
            var fbRows = new List<object>();
            foreach (int bSz in opt.BenchBatchSizes) {
                var bCands = BuildTestCandidates(bSz, pack.NCol, forParity: false);
                var cpuR = RunCpuPhysicsBatch(targetCd, targetMeshIdx, targetMesh, dstRefW, clips, pack, pelvisIdx, bCands, maxThreads);
                Console.WriteLine($"  Batch={bSz} [CPU Fallback {maxThreads}T]: wall={cpuR.wallMs:F1}ms | {bSz / (cpuR.wallMs / 1000.0):F1} cand/s | HostCPU={cpuR.hostCpuPct:F1}% | NaN={cpuR.nanCnt}");
                fbRows.Add(new {
                    batch_size = bSz,
                    mode = "cpu_fallback",
                    cpu = new { threads = maxThreads, wall_ms = Math.Round(cpuR.wallMs, 2), cand_per_s = Math.Round(bSz / (cpuR.wallMs / 1000.0), 2), host_cpu_pct = Math.Round(cpuR.hostCpuPct, 2), nan = cpuR.nanCnt },
                });
            }
            if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
                string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                var report = new {
                    device = dev.DeviceName,
                    platform = $"{dev.PlatformName} / {dev.PlatformVersion}",
                    compute_units = dev.ComputeUnits,
                    local_mem_kb = dev.LocalMemBytes / 1024,
                    kernel_static_local_mem_bytes = dev.KernelStaticLocalMemBytes,
                    cloth = targetCd.m_name,
                    num_particles = pack.NumP,
                    num_dyn = pack.NDyn,
                    num_colliders = pack.NCol,
                    total_frames = pack.TotalFrames,
                    local_mem_per_wg_bytes = lmemBytes,
                    max_gpu_particles = opt.MaxGpuParticles,
                    gpu_fallback = true,
                    gpu_fallback_reason = fallbackReason,
                    benchmarks = fbRows,
                };
                File.WriteAllText(opt.OutJsonPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
                Console.WriteLine($"\nGPU_BENCH_JSON: {opt.OutJsonPath}");
            }
            return 0;
        }

        pack.UploadAll(dev);
        Console.WriteLine($"[GPU-BENCH v2-P1] SharedUpload={pack.UploadMs}ms ({pack.UploadMB:F2} MB)");

        // === [1/2] Parity Check (Compute CPU ground-truth ONCE, compare Strict & Graph-Colored!) ===
        int nParity = Math.Max(1, opt.ParityCount);
        var parityCands = BuildTestCandidates(nParity, pack.NCol, forParity: true);
        var cpuRest = new Vector3[nParity][];
        var cpuFrames = new Vector3[nParity][][];
        var cpuBulge = new float[nParity][];
        var cpuNan = new int[nParity];

        Parallel.For(0, nParity, pOpts, ci => {
            var rt = new ClothQaRunner.ClothSimRuntime(targetCd, targetMeshIdx, targetMesh).AlsoSetRef(dstRefW);
            rt.ResetAndApplyOverrides(parityCands[ci].Overrides, pelvisIdx);
            rt.ResetToPose(dstRefW);
            for (int s = 0; s < 30; s++) rt.Step(dstRefW, 1f / 60f, updateDisplay: false);
            var rArr = new Vector3[pack.NumP];
            Array.Copy(rt.Pos, rArr, pack.NumP);
            cpuRest[ci] = rArr;
            var bArr = new float[pack.NDyn];
            for (int k = 0; k < pack.NDyn; k++) {
                int pi = pack.DynIdx[k];
                var aP = new Vector3(pack.AuthoredRestPos[pi].X, pack.AuthoredRestPos[pi].Y, pack.AuthoredRestPos[pi].Z);
                var aN = new Vector3(pack.AuthoredRestNorm[pi].X, pack.AuthoredRestNorm[pi].Y, pack.AuthoredRestNorm[pi].Z);
                bArr[k] = MathF.Max(0f, Vector3.Dot(rArr[pi] - aP, aN)) * 1000f;
            }
            cpuBulge[ci] = bArr;

            var fArr = new Vector3[pack.TotalFrames][];
            int gf = 0;
            int lNan = 0;
            foreach (var dc in clips) {
                ClothQaRunner.RunClipWarmup(rt, dc); // v3.7 fix: align RunBench CPU parity loop with 30-step smooth warmup [Antigravity]
                for (int f = 0; f < dc.NumFrames; f++) {
                    rt.Step(dc.WorldPoses[f], 1f / 60f, updateDisplay: false);
                    var fp = new Vector3[pack.NumP];
                    Array.Copy(rt.Pos, fp, pack.NumP);
                    fArr[gf++] = fp;
                    for (int k = 0; k < pack.NDyn; k++) {
                        var p = fp[pack.DynIdx[k]];
                        if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z)) { lNan++; break; }
                    }
                }
            }
            cpuFrames[ci] = fArr;
            cpuNan[ci] = lNan;
        });

        var parityStrict = RunParityCheck(dev, pack, targetCd, targetMeshIdx, targetMesh, dstRefW, clips, pelvisIdx,
            parityCands, lws, useColorParallel: false, "Strict-Order", cpuRest, cpuFrames, cpuBulge, cpuNan, opt.MaxGpuParticles, 0.10);
        var parityColor = RunParityCheck(dev, pack, targetCd, targetMeshIdx, targetMesh, dstRefW, clips, pelvisIdx,
            parityCands, lws, useColorParallel: true, "Graph-Colored", cpuRest, cpuFrames, cpuBulge, cpuNan, opt.MaxGpuParticles, 0.10);

        // === [2/2] Speed & CPU Liberation Benchmark (Warmup + Strict + Graph-Colored + CPU 16T) ===
        var warmCands = BuildTestCandidates(16, pack.NCol, forParity: false);
        DispatchGpuBatch(dev, pack, probeRt, pelvisIdx, warmCands, lws, dumpMode: false, useColorParallel: true, maxGpuParticles: opt.MaxGpuParticles);
        DispatchGpuBatch(dev, pack, probeRt, pelvisIdx, warmCands, lws, dumpMode: false, useColorParallel: false, maxGpuParticles: opt.MaxGpuParticles);

        Console.WriteLine($"\n=== [2/2] Speed & CPU Liberation Benchmark [cand_x_clip] (lws={lws}, {tasksPerCand} WGs/cand, {pack.TotalFrames} frames/cand, OpenCL GPU vs CPU {maxThreads}T) ===");
        var benchRows = new List<object>();
        foreach (int bSz in opt.BenchBatchSizes) {
            var bCands = BuildTestCandidates(bSz, pack.NCol, forParity: false);
            var gpuS = DispatchGpuBatch(dev, pack, probeRt, pelvisIdx, bCands, lws, dumpMode: false, useColorParallel: false, maxGpuParticles: opt.MaxGpuParticles);
            var gpuC = DispatchGpuBatch(dev, pack, probeRt, pelvisIdx, bCands, lws, dumpMode: false, useColorParallel: true, maxGpuParticles: opt.MaxGpuParticles);
            var cpuR = RunCpuPhysicsBatch(targetCd, targetMeshIdx, targetMesh, dstRefW, clips, pack, pelvisIdx, bCands, maxThreads);

            double sSpeedup = gpuS.WallMs > 0.1 ? cpuR.wallMs / gpuS.WallMs : 0;
            double cSpeedup = gpuC.WallMs > 0.1 ? cpuR.wallMs / gpuC.WallMs : 0;
            int totalWgs = bSz * tasksPerCand;
            Console.WriteLine($"\n  Batch={bSz} (lws={lws}, WGs={totalWgs}):");
            Console.WriteLine($"    OpenCL GPU Strict  : wall={gpuS.WallMs:F1}ms (pack={gpuS.PackMs:F1}, wr={gpuS.WriteMs:F1}, kern={gpuS.KernelMs:F1}, rd={gpuS.ReadMs:F1}) | {bSz / (gpuS.WallMs / 1000.0):F1} cand/s | HostCPU={gpuS.HostCpuPct:F1}% | NaN={gpuS.NanCount} | Speedup={sSpeedup:F2}x");
            Console.WriteLine($"    OpenCL GPU Colored : wall={gpuC.WallMs:F1}ms (pack={gpuC.PackMs:F1}, wr={gpuC.WriteMs:F1}, kern={gpuC.KernelMs:F1}, rd={gpuC.ReadMs:F1}) | {bSz / (gpuC.WallMs / 1000.0):F1} cand/s | HostCPU={gpuC.HostCpuPct:F1}% | NaN={gpuC.NanCount} | Speedup={cSpeedup:F2}x");
            Console.WriteLine($"    CPU {maxThreads}T           : wall={cpuR.wallMs:F1}ms | {bSz / (cpuR.wallMs / 1000.0):F1} cand/s | HostCPU={cpuR.hostCpuPct:F1}% | NaN={cpuR.nanCnt}");

            benchRows.Add(new {
                batch_size = bSz,
                lws,
                total_wgs = totalWgs,
                gpu_strict = new { wall_ms = Math.Round(gpuS.WallMs, 2), pack_ms = Math.Round(gpuS.PackMs, 2), write_ms = Math.Round(gpuS.WriteMs, 2), kernel_ms = Math.Round(gpuS.KernelMs, 2), read_ms = Math.Round(gpuS.ReadMs, 2), cand_per_s = Math.Round(bSz / (gpuS.WallMs / 1000.0), 2), host_cpu_pct = Math.Round(gpuS.HostCpuPct, 2), nan = gpuS.NanCount, speedup_vs_cpu = Math.Round(sSpeedup, 3) },
                gpu_colored = new { wall_ms = Math.Round(gpuC.WallMs, 2), pack_ms = Math.Round(gpuC.PackMs, 2), write_ms = Math.Round(gpuC.WriteMs, 2), kernel_ms = Math.Round(gpuC.KernelMs, 2), read_ms = Math.Round(gpuC.ReadMs, 2), cand_per_s = Math.Round(bSz / (gpuC.WallMs / 1000.0), 2), host_cpu_pct = Math.Round(gpuC.HostCpuPct, 2), nan = gpuC.NanCount, speedup_vs_cpu = Math.Round(cSpeedup, 3) },
                cpu = new { threads = maxThreads, wall_ms = Math.Round(cpuR.wallMs, 2), cand_per_s = Math.Round(bSz / (cpuR.wallMs / 1000.0), 2), host_cpu_pct = Math.Round(cpuR.hostCpuPct, 2), nan = cpuR.nanCnt },
            });
        }

        if (!string.IsNullOrEmpty(opt.OutJsonPath)) {
            string dir = Path.GetDirectoryName(Path.GetFullPath(opt.OutJsonPath));
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var report = new {
                dispatch_mode = "cand_x_clip",
                tasks_per_cand = tasksPerCand,
                device = dev.DeviceName,
                platform = $"{dev.PlatformName} / {dev.PlatformVersion}",
                compute_units = dev.ComputeUnits,
                local_mem_kb = dev.LocalMemBytes / 1024,
                kernel_static_local_mem_bytes = dev.KernelStaticLocalMemBytes,
                global_mem_mb = dev.GlobalMemBytes / (1024 * 1024),
                kernel_build_ms = dev.BuildMs,
                cloth = targetCd.m_name,
                num_particles = pack.NumP,
                num_dyn = pack.NDyn,
                num_colliders = pack.NCol,
                total_frames = pack.TotalFrames,
                local_mem_per_wg_bytes = lmemBytes,
                max_gpu_particles = opt.MaxGpuParticles,
                gpu_fallback = false,
                upload_ms = pack.UploadMs,
                upload_mb = Math.Round(pack.UploadMB, 3),
                coloring = pack.ColoringInfo,
                parity_strict = parityStrict,
                parity_colored = parityColor,
                benchmarks = benchRows,
            };
            File.WriteAllText(opt.OutJsonPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"\nGPU_BENCH_JSON: {opt.OutJsonPath}");
        }
        return 0;
    }

    #endregion
}
// [Antigravity]
// [Gemini-Web]
