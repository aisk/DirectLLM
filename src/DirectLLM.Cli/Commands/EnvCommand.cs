using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Versioning;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Microsoft.Win32;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev env</c>: the hardware and software of this PC for a tuning pull request or hardware report
/// (.agents/skills/tune-for-my-hardware). Read-only. It prints no user name, host name, serial number or path: only
/// the drive letter of the model folder.</summary>
internal static partial class EnvCommand
{
    public static Command Create()
    {
        var json = new Option<bool>("--json") { Description = "Print JSON (env.json) instead of the Markdown table" };
        // The disk of the download folder (--models-dir) is reported, by drive letter.
        var cmd = new Command("env", "The hardware and software of this PC, for a tuning PR or hardware report") { json };
        cmd.SetAction(r =>
        {
            if (!OperatingSystem.IsWindows())
            {
                Console.Error.WriteLine("error: dllm dev env reads Windows only");
                return 1;
            }
            JsonObject env = Collect(CliOptions.Locations(r).Root);
            if (r.GetValue(json))
            {
                Console.WriteLine(env.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
            }
            else
            {
                foreach (string line in Markdown(env))
                {
                    Console.WriteLine(line);
                }
                Console.WriteLine();
                Console.WriteLine($"slug: {env["Slug"]}");
            }
            foreach (string warning in Warnings(env))
            {
                Console.Error.WriteLine($"warning: {warning}");
            }
            return 0;
        });
        return cmd;
    }

    private static double? GiB(double? bytes) => bytes is { } b ? Math.Round(b / (1L << 30), 1) : null;

    [SupportedOSPlatform("windows")]
    internal static JsonObject Collect(string modelDir)
    {
        var gpus = Gpus();
        JsonObject? calibration = Calibration(modelDir, out string? engineAdapter, out JsonObject? caps);
        return new JsonObject
        {
            ["Slug"] = Slug(gpus, engineAdapter),
            ["CollectedUtc"] = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture),
            ["Windows"] = Windows(),
            ["Cpu"] = Cpu(),
            ["Ram"] = Ram(),
            ["Gpus"] = new JsonArray(gpus.Select(g => (JsonNode?)g).ToArray()),
            ["Disk"] = Disk(modelDir),
            ["Power"] = Power(),
            ["Software"] = Software(),
            ["GpuCaps"] = caps,
            ["Calibration"] = calibration,
        };
    }

    // ------------------------------------------------------------------ Windows

    [SupportedOSPlatform("windows")]
    private static JsonObject Windows()
    {
        using RegistryKey? cv = Registry.LocalMachine.OpenSubKey(@"SOFTWARE\Microsoft\Windows NT\CurrentVersion");
        // Locale-independent: ProductName still says "Windows 10" on Windows 11.
        int build = int.TryParse(cv?.GetValue("CurrentBuildNumber") as string, out int b) ? b : Environment.OSVersion.Version.Build;
        return new JsonObject
        {
            ["Name"] = $"Windows {(build >= 22000 ? 11 : 10)} {cv?.GetValue("EditionID")}".TrimEnd(),
            ["Version"] = cv?.GetValue("DisplayVersion") as string,
            ["Build"] = $"{build}.{cv?.GetValue("UBR")}",
        };
    }

    // ------------------------------------------------------------------ CPU and RAM

    private static JsonObject Cpu()
    {
        (int Sockets, int Cores)? layout = CpuTopology.Layout();
        return new JsonObject
        {
            ["Name"] = Regex.Replace(CostCalibration.CpuName(), @"\s+", " ").Trim(),
            ["Sockets"] = layout?.Sockets,
            ["Cores"] = layout?.Cores,
            ["Threads"] = Environment.ProcessorCount,
            ["PerformanceCores"] = CpuTopology.PerformanceCoreCount(),
            ["Avx"] = Avx.IsSupported,
            ["Avx2"] = Avx2.IsSupported,
            ["Avx512F"] = Avx512F.IsSupported,
            ["Fma"] = Fma.IsSupported,
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length, MemoryLoad;
        public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtendedVirtual;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    private static partial uint GetSystemFirmwareTable(uint provider, uint id, byte[]? buffer, uint size);

    private static JsonObject Ram()
    {
        var status = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        bool ok = GlobalMemoryStatusEx(ref status);
        (int Modules, int? Speed) dimms = MemoryModules();
        return new JsonObject
        {
            ["TotalGiB"] = ok ? GiB(status.TotalPhys) : null,
            ["FreeGiB"] = ok ? GiB(status.AvailPhys) : null,
            ["Modules"] = dimms.Modules,
            ["SpeedMHz"] = dimms.Speed,
        };
    }

    /// <summary>Installed memory devices and their lowest configured speed, from the SMBIOS memory device structures
    /// (type 17), as Win32_PhysicalMemory reads them.</summary>
    private static (int Modules, int? Speed) MemoryModules()
    {
        const uint Rsmb = 0x52534D42; // 'RSMB'
        uint size = GetSystemFirmwareTable(Rsmb, 0, null, 0);
        if (size < 8)
        {
            return (0, null);
        }
        byte[] raw = new byte[size];
        if (GetSystemFirmwareTable(Rsmb, 0, raw, size) != size)
        {
            return (0, null);
        }
        // RawSMBIOSData: 4 bytes of version, a 4-byte table length, the table.
        int end = Math.Min(raw.Length, 8 + BitConverter.ToInt32(raw, 4));
        int modules = 0;
        int? speed = null;
        for (int at = 8; at + 4 <= end;)
        {
            byte type = raw[at], length = raw[at + 1];
            if (length < 4 || at + length > end)
            {
                break;
            }
            if (type == 17 && length >= 0x17)
            {
                int sizeField = BitConverter.ToUInt16(raw, at + 0x0C);
                if (sizeField is not 0 and not 0xFFFF)
                {
                    modules++;
                    int s = length >= 0x22 ? BitConverter.ToUInt16(raw, at + 0x20) : 0;
                    s = s is 0 or 0xFFFF ? BitConverter.ToUInt16(raw, at + 0x15) : s;
                    if (s is not 0 and not 0xFFFF)
                    {
                        speed = Math.Min(speed ?? int.MaxValue, s);
                    }
                }
            }
            if (type == 127)
            {
                break;
            }
            // Skip the formatted area, then the string set (ends with two zero bytes).
            int next = at + length;
            while (next + 1 < end && (raw[next] != 0 || raw[next + 1] != 0))
            {
                next++;
            }
            at = next + 2;
        }
        return (modules, speed);
    }

    // ------------------------------------------------------------------ GPUs

    private static readonly Dictionary<string, string> s_vendors = new(StringComparer.OrdinalIgnoreCase)
    {
        ["1002"] = "AMD", ["10DE"] = "NVIDIA", ["8086"] = "Intel", ["5143"] = "Qualcomm", ["1414"] = "Microsoft",
    };

    /// <summary>The display adapters of the display class registry keys (exact 64-bit VRAM), without software and
    /// remote adapters.</summary>
    [SupportedOSPlatform("windows")]
    private static List<JsonObject> Gpus()
    {
        const string Class = @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        var gpus = new List<JsonObject>();
        using RegistryKey? root = Registry.LocalMachine.OpenSubKey(Class);
        foreach (string sub in (root?.GetSubKeyNames() ?? []).Where(n => n.Length == 4 && n.All(char.IsAsciiDigit)).Order())
        {
            RegistryKey? key;
            try
            {
                key = root!.OpenSubKey(sub);
            }
            catch (Exception e) when (e is System.Security.SecurityException or UnauthorizedAccessException)
            {
                continue;
            }
            using (key)
            {
                if (key?.GetValue("DriverDesc") is not string desc ||
                    Regex.IsMatch(desc, "Basic (Render|Display)|Remote Display|Virtual|Parsec|Citrix"))
                {
                    continue;
                }
                string id = key.GetValue("MatchingDeviceId") as string ?? "";
                string? ven = Regex.Match(id, "VEN_([0-9A-Fa-f]{4})") is { Success: true } v ? v.Groups[1].Value.ToUpperInvariant() : null;
                string? dev = Regex.Match(id, "DEV_([0-9A-Fa-f]{4})") is { Success: true } d ? d.Groups[1].Value.ToUpperInvariant() : null;
                string vendor = ven is not null && s_vendors.TryGetValue(ven, out string? name) ? name
                    : id.Contains("QCOM", StringComparison.OrdinalIgnoreCase) ? "Qualcomm"
                    : key.GetValue("ProviderName") as string ?? "";
                object? vram = key.GetValue("HardwareInformation.qwMemorySize") ?? key.GetValue("HardwareInformation.MemorySize");
                double? bytes = vram switch
                {
                    long l => l,
                    int i => (uint)i,
                    byte[] { Length: >= 8 } a => BitConverter.ToUInt64(a),
                    byte[] { Length: >= 4 } a => BitConverter.ToUInt32(a),
                    _ => null,
                };
                string? date = key.GetValue("DriverDate") as string;
                if (DateTime.TryParseExact(date, "M-d-yyyy", CultureInfo.InvariantCulture, DateTimeStyles.None, out DateTime parsed))
                {
                    date = parsed.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture);
                }
                gpus.Add(new JsonObject
                {
                    ["Name"] = Regex.Replace(desc, @"\s+", " ").Trim(),
                    ["Vendor"] = vendor,
                    ["VendorId"] = ven,
                    ["DeviceId"] = dev,
                    ["HardwareId"] = id,
                    ["DriverVersion"] = key.GetValue("DriverVersion") as string,
                    ["DriverDate"] = date,
                    ["VramGiB"] = GiB(bytes),
                });
            }
        }
        return gpus;
    }

    /// <summary>docs/hardware/&lt;slug&gt;.md: the adapter the engine opens, else the one with the most VRAM;
    /// "cpu-only" without one.</summary>
    private static string Slug(List<JsonObject> gpus, string? engineAdapter)
    {
        JsonObject? main = gpus.FirstOrDefault(g => engineAdapter is not null &&
                                                    engineAdapter.StartsWith((string)g["Name"]!, StringComparison.OrdinalIgnoreCase))
                           ?? gpus.MaxBy(g => (double?)g["VramGiB"] ?? 0);
        if (main is null)
        {
            return "cpu-only";
        }
        string name = Regex.Replace((string)main["Name"]!, @"\((R|TM|C)\)", "");
        name = Regex.Replace(name, @"(?i)\b(graphics|series)\b", "");
        string vendor = (string?)main["Vendor"] ?? "";
        if (vendor.Length > 0 && !name.TrimStart().StartsWith(vendor, StringComparison.OrdinalIgnoreCase))
        {
            name = $"{vendor} {name}";
        }
        return Regex.Replace(name.ToLowerInvariant(), "[^a-z0-9]+", "-").Trim('-');
    }

    // ------------------------------------------------------------------ Disk

    [StructLayout(LayoutKind.Sequential)]
    private struct StoragePropertyQuery
    {
        public int PropertyId, QueryType;
        public int Additional;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateFileW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    private static partial SafeFileHandle CreateFile(string name, uint access, uint share, nint security, uint disposition,
        uint flags, nint template);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool DeviceIoControl(SafeFileHandle device, uint code, void* input, int inputSize,
        void* output, int outputSize, out int returned, nint overlapped);

    private const uint IoctlStorageQueryProperty = 0x2D1400, IoctlStorageGetDeviceNumber = 0x2D1080,
        IoctlDiskGetDriveGeometryEx = 0x700A0;

    private static readonly string[] s_busTypes =
    [
        "Unknown", "SCSI", "ATAPI", "ATA", "1394", "SSA", "Fibre Channel", "USB", "RAID", "iSCSI", "SAS", "SATA", "SD",
        "MMC", "Virtual", "File Backed Virtual", "Storage Spaces", "NVMe", "SCM", "UFS",
    ];

    /// <summary>The disk holding <paramref name="folder"/>: drive letter, model, SSD or HDD, bus, size and free space
    /// (storage queries need no administrator rights; the serial number is not read).</summary>
    private static unsafe JsonObject Disk(string folder)
    {
        var disk = new JsonObject { ["Drive"] = null };
        string? root = null;
        try
        {
            root = Path.GetPathRoot(Path.GetFullPath(folder));
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
        }
        if (root is not { Length: >= 2 } || root[1] != ':' || !char.IsAsciiLetter(root[0]))
        {
            return disk;
        }
        string letter = char.ToUpperInvariant(root[0]) + ":";
        disk["Drive"] = letter;
        using (SafeFileHandle volume = CreateFile($@"\\.\{letter}", 0, 3, 0, 3, 0, 0))
        {
            if (!volume.IsInvalid)
            {
                byte[] buffer = new byte[1024];
                fixed (byte* p = buffer)
                {
                    var query = new StoragePropertyQuery { PropertyId = 0 }; // StorageDeviceProperty
                    if (DeviceIoControl(volume, IoctlStorageQueryProperty, &query, sizeof(StoragePropertyQuery), p, buffer.Length, out int n, 0) && n >= 32)
                    {
                        string vendor = AnsiAt(buffer, *(int*)(p + 12)), product = AnsiAt(buffer, *(int*)(p + 16));
                        int bus = *(int*)(p + 28);
                        disk["Model"] = Regex.Replace($"{vendor} {product}", @"\s+", " ").Trim();
                        disk["Bus"] = bus >= 0 && bus < s_busTypes.Length ? s_busTypes[bus] : bus.ToString(CultureInfo.InvariantCulture);
                    }
                    query = new StoragePropertyQuery { PropertyId = 7 }; // StorageDeviceSeekPenaltyProperty
                    if (DeviceIoControl(volume, IoctlStorageQueryProperty, &query, sizeof(StoragePropertyQuery), p, buffer.Length, out n, 0) && n >= 9)
                    {
                        disk["Media"] = p[8] != 0 ? "HDD" : "SSD";
                    }
                    if (DeviceIoControl(volume, IoctlStorageGetDeviceNumber, null, 0, p, 12, out n, 0) && n >= 12)
                    {
                        disk["SizeGiB"] = PhysicalDiskSize(*(int*)(p + 4));
                    }
                }
            }
        }
        try
        {
            disk["FreeGiB"] = GiB(new DriveInfo(letter).AvailableFreeSpace);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
        }
        return disk;
    }

    private static unsafe double? PhysicalDiskSize(int number)
    {
        using SafeFileHandle drive = CreateFile($@"\\.\PhysicalDrive{number}", 0, 3, 0, 3, 0, 0);
        if (drive.IsInvalid)
        {
            return null;
        }
        byte* geometry = stackalloc byte[256];
        // DISK_GEOMETRY_EX: a 24-byte DISK_GEOMETRY, then the disk size.
        return DeviceIoControl(drive, IoctlDiskGetDriveGeometryEx, null, 0, geometry, 256, out int n, 0) && n >= 32
            ? GiB(*(long*)(geometry + 24))
            : null;
    }

    private static string AnsiAt(byte[] buffer, int offset)
    {
        if (offset <= 0 || offset >= buffer.Length)
        {
            return "";
        }
        int end = Array.IndexOf(buffer, (byte)0, offset);
        return System.Text.Encoding.ASCII.GetString(buffer, offset, (end < 0 ? buffer.Length : end) - offset).Trim();
    }

    // ------------------------------------------------------------------ Power

    [StructLayout(LayoutKind.Sequential)]
    private struct SystemPowerStatus
    {
        public byte AcLineStatus, BatteryFlag, BatteryLifePercent, SystemStatusFlag;
        public int BatteryLifeTime, BatteryFullLifeTime;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetSystemPowerStatus(out SystemPowerStatus status);

    [LibraryImport("powrprof.dll")]
    private static partial uint PowerGetActiveScheme(nint root, out nint scheme);

    [LibraryImport("kernel32.dll")]
    private static partial nint LocalFree(nint memory);

    private static readonly Dictionary<Guid, string> s_plans = new()
    {
        [new Guid("381b4222-f694-41f0-9685-ff5bb260df2e")] = "Balanced",
        [new Guid("8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c")] = "High performance",
        [new Guid("a1841308-3541-4fab-bc81-f71556f20b4a")] = "Power saver",
        [new Guid("e9a42b02-d5df-448d-aa00-03f14749eb61")] = "Ultimate performance",
    };

    /// <summary>Battery, mains and the active power plan (laptops on battery and power-saver plans throttle). The
    /// plan's name is translated, so the well-known GUIDs are named and any other GUID is kept as it is.</summary>
    private static JsonObject Power()
    {
        bool known = GetSystemPowerStatus(out SystemPowerStatus s);
        bool battery = known && s.BatteryFlag is not 128 and not 255;
        string? plan = null;
        try
        {
            if (PowerGetActiveScheme(0, out nint p) == 0 && p != 0)
            {
                Guid g = Marshal.PtrToStructure<Guid>(p);
                LocalFree(p);
                plan = s_plans.TryGetValue(g, out string? name) ? name : g.ToString();
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
        }
        return new JsonObject
        {
            ["Battery"] = battery,
            ["OnAc"] = !battery || s.AcLineStatus != 0,
            ["Plan"] = plan,
        };
    }

    // ------------------------------------------------------------------ Software and calibration

    private static string? Metadata(string key) => typeof(EnvCommand).Assembly
        .GetCustomAttributes<AssemblyMetadataAttribute>().FirstOrDefault(a => a.Key == key)?.Value is { Length: > 0 } v ? v : null;

    /// <summary>The Vortice package version the binary runs with (<c>3.9.0</c>), without the <c>+commit</c> build
    /// metadata.</summary>
    private static string? VorticeVersion() =>
        typeof(Vortice.DirectML.IDMLDevice).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
            .InformationalVersion.Split('+')[0];

    private static JsonObject Software()
    {
        string dml = Path.Combine(AppContext.BaseDirectory, "DirectML.dll");
        return new JsonObject
        {
            ["DotnetRuntime"] = Environment.Version.ToString(),
            ["DotnetSdk"] = DotnetSdk(),
            ["DirectLlmCommit"] = Metadata("DirectLlmCommit"),
            ["DirectLlmDirty"] = Metadata("DirectLlmDirty") == "true",
            ["VorticeVersion"] = VorticeVersion(),
            ["DirectMl"] = File.Exists(dml) ? FileVersionInfo.GetVersionInfo(dml).FileVersion : null,
        };
    }

    /// <summary><c>dotnet --version</c>, or null when it does not answer within ten seconds.</summary>
    private static string? DotnetSdk()
    {
        try
        {
            using var p = Process.Start(new ProcessStartInfo("dotnet", "--version")
            {
                RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true,
            });
            if (p is null)
            {
                return null;
            }
            Task<string> output = p.StandardOutput.ReadToEndAsync();
            if (!p.WaitForExit(10_000))
            {
                p.Kill();
                return null;
            }
            return p.ExitCode == 0 ? output.Result.Trim() : null;
        }
        catch (Exception e) when (e is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>The engine's own view: the cached calibration of the adapter it opens (the first hardware adapter)
    /// and the default thread count, with the SSD rates of the model folder's volume; null when there is none.</summary>
    private static JsonObject? Calibration(string modelDir, out string? adapter, out JsonObject? caps)
    {
        adapter = null;
        caps = null;
        GpuDevice? device = null;
        try
        {
            if (GpuDevice.IsHardwareAvailable())
            {
                try
                {
                    device = new GpuDevice(new GpuDeviceOptions { EnableDirectML = true, DirectMLOptional = true });
                    adapter = device.AdapterName;
                    caps = Caps(device);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    device = null;
                }
            }
            if (CostCalibration.TryLoad(device, CpuThreadPool.DefaultThreads) is not { } model)
            {
                return null;
            }
            model = CostCalibration.WithSsdOf(model, Path.Combine(modelDir, "x.gguf"));
            return new JsonObject
            {
                ["Key"] = model.Key,
                ["MeasuredUtc"] = model.MeasuredUtc.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture),
                ["VramBandwidth"] = model.VramBandwidth,
                ["CpuBandwidth"] = model.CpuBandwidth,
                ["UploadBandwidth"] = model.UploadBandwidth,
                ["CopyBandwidth"] = model.CopyBandwidth,
                ["GpuGemmFlops"] = model.GpuGemmFlops,
                ["CpuPrefillFlops"] = model.CpuPrefillFlops,
                ["CpuExpertFlops"] = model.CpuExpertFlops,
                ["SyncSeconds"] = model.SyncSeconds,
                ["DispatchSeconds"] = model.DispatchSeconds,
                ["SubmitSeconds"] = model.SubmitSeconds,
                ["TimestampError"] = model.TimestampError,
                ["SsdCalibrated"] = model.SsdCalibrated,
                ["SsdSequentialBandwidth"] = model.SsdCalibrated ? model.SsdSequentialBandwidth : null,
                ["SsdRandomBandwidth"] = model.SsdCalibrated ? model.SsdRandomBandwidth : null,
                ["SsdVolume"] = model.SsdCalibrated ? model.SsdVolume.TrimEnd('\\') : null,
            };
        }
        finally
        {
            device?.Dispose();
        }
    }

    /// <summary>The engine adapter's <see cref="DeviceCaps"/> and the driver's metacommands: what decides which
    /// kernel-path candidates it can run (wave sizes, shader model, UMA, DirectML).</summary>
    private static JsonObject Caps(GpuDevice device)
    {
        DeviceCaps c = device.Caps;
        return new JsonObject
        {
            ["Class"] = c.Class.ToString(),
            ["ShaderModel"] = DeviceCaps.ShaderModelText(c.ShaderModel),
            ["WaveOps"] = c.WaveOps,
            ["WaveLaneCountMin"] = c.WaveLaneCountMin,
            ["WaveLaneCountMax"] = c.WaveLaneCountMax,
            ["TotalLaneCount"] = c.TotalLaneCount,
            ["DerivedComputeUnits"] = c.DerivedComputeUnits,
            ["ComputeUnits"] = device.Defaults.ComputeUnits,
            ["ComputeUnitsSource"] = device.ComputeUnitsSource.ToString(),
            ["Native16BitShaderOps"] = c.Native16BitShaderOps,
            ["Int64ShaderOps"] = c.Int64ShaderOps,
            ["Uma"] = c.Uma,
            ["CacheCoherentUma"] = c.CacheCoherentUma,
            ["ResourceHeapTier"] = c.ResourceHeapTier,
            ["GpuUploadHeap"] = c.GpuUploadHeap,
            ["WaveMmaTier"] = c.WaveMmaTier,
            ["DirectMLVersion"] = c.DirectMLVersion,
            ["DirectMLFeatureLevel"] = c.DirectMLFeatureLevel,
            ["KernelPaths"] = KernelPaths(device),
            ["MetaCommands"] = new JsonArray(device.MetaCommands().Select(m => (JsonNode?)m).ToArray()),
        };
    }

    /// <summary>The kernel paths a default load would use (choice and source per selector) and the adapter's cached
    /// kernel calibration (every candidate's status and time), for the tune-for-my-hardware report.</summary>
    private static JsonObject KernelPaths(GpuDevice device)
    {
        KernelFile? cached = Runtime.Selection.KernelStore.Read(Runtime.Selection.KernelStore.KeyFor(device), null);
        var choices = new JsonObject();
        try
        {
            foreach (KernelChoice choice in KernelChoices.Resolve(device.Caps, device.AdapterName, device.AdapterId,
                         new DebugOptions(), cached, KernelSelectors.StampsOf(device)).Choices)
            {
                choices[choice.Selector] = new JsonObject { ["Candidate"] = choice.Candidate, ["Source"] = choice.SourceText };
            }
        }
        catch (ArgumentException e)
        {
            choices["Error"] = e.Message;
        }
        var ab = new JsonObject();
        if (cached is not null)
        {
            foreach ((string id, double with, double without, double speedup) in DmlGemmSelector.MetaCommandAB(cached))
            {
                ab[id] = new JsonObject
                {
                    ["WithMetaCommandsSeconds"] = with,
                    ["WithoutMetaCommandsSeconds"] = without,
                    ["Speedup"] = speedup,
                };
            }
        }
        return new JsonObject
        {
            ["Choices"] = choices,
            // The DirectML GEMMs timed with and without the driver's metacommands (dml against dml-nometa).
            ["MetaCommandAB"] = ab,
            ["Calibration"] = cached is null ? null : JsonNode.Parse(Runtime.Selection.KernelStore.ToJson(cached)),
        };
    }

    // ------------------------------------------------------------------ Output

    private static string Rate(double? bytesPerSecond) => bytesPerSecond is not > 0 ? "n/a"
        : bytesPerSecond < 1e9 ? string.Create(CultureInfo.InvariantCulture, $"{bytesPerSecond / 1e6:F0} MB/s")
        : string.Create(CultureInfo.InvariantCulture, $"{bytesPerSecond / 1e9:F1} GB/s");

    private static string Tflops(double? flops, int digits) =>
        (flops / 1e12 ?? 0).ToString("F" + digits, CultureInfo.InvariantCulture);

    private static string Num(JsonNode? n) => n is null ? "" : n.ToJsonString().Trim('"');

    /// <summary>The compact table of PR-TEMPLATE.md (env.md).</summary>
    internal static IEnumerable<string> Markdown(JsonObject env)
    {
        yield return "| | |";
        yield return "|---|---|";
        JsonArray gpus = env["Gpus"]!.AsArray();
        foreach (JsonNode? g in gpus)
        {
            yield return $"| GPU | {g!["Name"]}, {Num(g["VramGiB"])} GiB, `{g["VendorId"]}:{g["DeviceId"]}`, driver {g["DriverVersion"]} ({g["DriverDate"]}) |";
        }
        if (gpus.Count == 0)
        {
            yield return "| GPU | none |";
        }
        JsonNode cpu = env["Cpu"]!;
        var isa = new List<string>();
        if ((bool)cpu["Avx2"]!)
        {
            isa.Add("AVX2");
        }
        else if ((bool)cpu["Avx"]!)
        {
            isa.Add("AVX");
        }
        if ((bool)cpu["Fma"]!)
        {
            isa.Add("FMA");
        }
        if ((bool)cpu["Avx512F"]!)
        {
            isa.Add("AVX-512F");
        }
        if (isa.Count == 0)
        {
            isa.Add("no AVX");
        }
        yield return $"| CPU | {cpu["Name"]}, {Num(cpu["Cores"])} cores / {Num(cpu["Threads"])} threads, {string.Join(' ', isa)} |";
        JsonNode ram = env["Ram"]!;
        string speed = ram["SpeedMHz"] is { } mhz ? $", {Num(mhz)} MHz" : "";
        yield return $"| RAM | {Num(ram["TotalGiB"])} GiB{speed} |";
        JsonNode disk = env["Disk"]!;
        JsonNode? cal = env["Calibration"];
        string rate = cal is not null && (bool?)cal["SsdCalibrated"] == true
            ? $", {Rate((double?)cal["SsdSequentialBandwidth"])} sequential / {Rate((double?)cal["SsdRandomBandwidth"])} random (calibrated on {cal["SsdVolume"]})"
            : "";
        yield return $"| Disk | {disk["Model"]}, {disk["Bus"]} {disk["Media"]}{rate} |";
        JsonNode power = env["Power"]!;
        string powerText = (bool)power["Battery"]! ? (bool)power["OnAc"]! ? "laptop on AC" : "laptop ON BATTERY" : "desktop";
        JsonNode win = env["Windows"]!;
        yield return $"| OS | {win["Name"]} {win["Version"]} (build {win["Build"]}), {powerText}, power plan {power["Plan"]} |";
        JsonNode sw = env["Software"]!;
        string dirty = (bool?)sw["DirectLlmDirty"] == true ? " (dirty)" : "";
        yield return $"| Software | .NET {sw["DotnetRuntime"]} (SDK {sw["DotnetSdk"]}), DirectML {sw["DirectMl"]}, DirectLLM `{sw["DirectLlmCommit"]}`{dirty}, Vortice {sw["VorticeVersion"]} |";
        if (env["GpuCaps"] is { } caps)
        {
            int metas = caps["MetaCommands"]?.AsArray().Count ?? 0;
            string ab = caps["KernelPaths"]?["MetaCommandAB"] is JsonObject a && a.Count > 0
                ? " (A/B: " + string.Join(", ", a.Select(p => string.Create(CultureInfo.InvariantCulture,
                    $"{p.Key} {(double?)p.Value?["Speedup"] ?? double.NaN:F2}x"))) + ")"
                : "";
            yield return $"| GPU features | {caps["Class"]}, SM {caps["ShaderModel"]}, lanes {Num(caps["WaveLaneCountMin"])}..{Num(caps["WaveLaneCountMax"])} " +
                         $"({Num(caps["TotalLaneCount"])} in all), UMA {Num(caps["Uma"])}, GPU upload heap {Num(caps["GpuUploadHeap"])}, " +
                         $"DirectML feature level {Num(caps["DirectMLFeatureLevel"])}, {metas} metacommands{ab} |";
        }
        yield return cal is null
            ? "| Calibration | none yet: run `dllm calibrate -m <model>` and collect again |"
            : $"| Calibration | VRAM {Rate((double?)cal["VramBandwidth"])}, CPU {Rate((double?)cal["CpuBandwidth"])}, upload {Rate((double?)cal["UploadBandwidth"])}, " +
              $"GEMM {Tflops((double?)cal["GpuGemmFlops"], 1)} TFLOPS, CPU prefill {Tflops((double?)cal["CpuPrefillFlops"], 2)} TFLOPS, CPU experts {Tflops((double?)cal["CpuExpertFlops"], 2)} TFLOPS |";
    }

    private static IEnumerable<string> Warnings(JsonObject env)
    {
        if (!(bool)env["Cpu"]!["Avx2"]!)
        {
            yield return "This CPU has no AVX2: DirectLLM does not run on it.";
        }
        if ((bool)env["Power"]!["Battery"]! && !(bool)env["Power"]!["OnAc"]!)
        {
            yield return "On battery: plug in before benchmarking.";
        }
        if (env["Calibration"] is null)
        {
            yield return "No calibration found: run dllm calibrate -m <model>, then collect again.";
        }
    }
}
