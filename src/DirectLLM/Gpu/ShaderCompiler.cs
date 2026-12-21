using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Vortice.Dxc;

namespace DirectLLM.Gpu;

/// <summary>A kernel to compile: file, defines, profile and entry point (<see cref="ShaderCompiler.Precompile"/>).
/// Equal when every part is (the defines compared as a set). <paramref name="CompileCost"/> is its compile time
/// relative to a small kernel's (about 0.2-0.4 s on one thread), which orders the precompile; it is not part of
/// equality.</summary>
internal sealed record KernelSpec(string File, IReadOnlyDictionary<string, string>? Defines = null,
    string Profile = "cs_6_0", string EntryPoint = "main", double CompileCost = 1)
{
    public bool Equals(KernelSpec? other) => other is not null && File == other.File && Profile == other.Profile &&
        EntryPoint == other.EntryPoint && DefineText == other.DefineText;

    public override int GetHashCode() => HashCode.Combine(File, Profile, EntryPoint, DefineText);

    private string DefineText => Defines is null ? ""
        : string.Join(",", Defines.OrderBy(d => d.Key, StringComparer.Ordinal).Select(d => d.Key + "=" + d.Value));
}

/// <summary>DXIL bytecode plus the binding layout the kernel declares.</summary>
internal sealed record CompiledShader(string File, byte[] Bytecode, bool FromCache, string? CachePath,
    int ConstantCount, int SrvCount, int UavCount);

/// <summary>Compiles the embedded HLSL (resources named
/// <c>DirectLLM.Shaders.&lt;file&gt;</c>) to DXIL at runtime with Vortice.Dxc,
/// caching the bytecode on disk. The cache key is a SHA-256 over the fully
/// expanded source (includes inlined), the compiler arguments and the dxc
/// version (or, if dxc does not report one, the size and timestamp of the
/// loaded dxcompiler.dll), so editing a shader, a define or upgrading the
/// compiler all miss the cache. Cache entries are validated (DXIL container
/// header and size) on load; a bad entry is deleted and recompiled. Thread-safe, and parallel: each thread compiles
/// with a DXC compiler instance of its own (an instance is not safe to share between threads), and only compiles of
/// the same cache entry wait for each other (<see cref="Precompile"/> fills the cache on several threads).</summary>
internal sealed partial class ShaderCompiler
{
    private const string ResourcePrefix = "DirectLLM.Shaders.";

    /// <summary>One lock per cache entry (the cache path, or the key without a disk cache): two threads that want the
    /// same kernel compile it once; different kernels compile at the same time.</summary>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, object> EntryLocks = new();

    [ThreadStatic]
    private static IDxcCompiler3? t_compiler;

    [ThreadStatic]
    private static IDxcUtils? t_utils;

    /// <summary>This thread's DXC compiler (created on first use).</summary>
    private static IDxcCompiler3 ThreadCompiler => t_compiler ??= Dxc.CreateDxcCompiler<IDxcCompiler3>();

    private static IDxcResult DxcCompile(string source, string[] arguments)
    {
        IDxcUtils utils = t_utils ??= Dxc.CreateDxcUtils();
        IDxcIncludeHandler include = utils.CreateDefaultIncludeHandler();
        try
        {
            return ThreadCompiler.Compile(source, arguments, include);
        }
        finally
        {
            include.Dispose();
        }
    }

    private int _cacheHits, _cacheMisses;

    private readonly Dictionary<string, string> _sources = new();
    private readonly Assembly _assembly;

    /// <summary>The process's cache directory, used when none is given: %LOCALAPPDATA%\DirectLLM\shaders. Tests point
    /// it at a folder of their own, so a test run never leaves entries the installed app then reads.</summary>
    public static string DefaultCacheDirectory { get; set; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM", "shaders");

    /// <param name="cacheDirectory">Where compiled DXIL is cached; null for
    /// the default, empty string to disable the disk cache.</param>
    /// <param name="sourceDirectory">Optional directory whose .hlsl files
    /// override embedded ones (for iterating on shaders without rebuilding).</param>
    public ShaderCompiler(string? cacheDirectory = null, string? sourceDirectory = null)
    {
        CacheDirectory = cacheDirectory ?? DefaultCacheDirectory;
        SourceDirectory = sourceDirectory;
        _assembly = typeof(ShaderCompiler).Assembly;
        CompilerVersion = QueryCompilerVersion();
    }

    public string CacheDirectory { get; }

    public string? SourceDirectory { get; }

    /// <summary>dxcompiler version and commit, part of the cache key.</summary>
    public string CompilerVersion { get; }

    public int CacheHits => Volatile.Read(ref _cacheHits);

    public int CacheMisses => Volatile.Read(ref _cacheMisses);

    /// <summary>Compile <paramref name="file"/> (e.g. "matvec_q4_k.hlsl").</summary>
    public byte[] Compile(string file, string entryPoint = "main", string profile = "cs_6_0",
        IReadOnlyDictionary<string, string>? defines = null) =>
        CompileShader(file, entryPoint, profile, defines).Bytecode;

    /// <summary>Compile (or load from the disk cache) and describe the kernel's
    /// binding layout, parsed from the expanded source: the number of dwords in
    /// <c>cbuffer Constants : register(b0)</c> and the highest t/u registers.</summary>
    public CompiledShader CompileShader(string file, string entryPoint = "main", string profile = "cs_6_0",
        IReadOnlyDictionary<string, string>? defines = null, bool bypassCache = false)
    {
        string source = Expand(file, new HashSet<string>(StringComparer.OrdinalIgnoreCase));
        var arguments = new List<string>
        {
            "-E", entryPoint,
            "-T", profile,
            "-HV", "2021",
            "-O3",
            "-Qstrip_debug",
            "-Qstrip_reflect",
        };
        AddDefines(arguments, defines);

        (int constants, int srvs, int uavs) = ParseBindings(Preprocess(source, defines) ?? source);
        string key = HashKey(source, arguments);
        string? cachePath = string.IsNullOrEmpty(CacheDirectory) ? null : Path.Combine(CacheDirectory, key + ".dxil");
        lock (EntryLocks.GetOrAdd(cachePath ?? key, _ => new object()))
        {
            if (!bypassCache && cachePath is not null && File.Exists(cachePath))
            {
                byte[]? cached = null;
                try
                {
                    cached = File.ReadAllBytes(cachePath);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
                if (cached is not null && LooksLikeDxil(cached))
                {
                    Interlocked.Increment(ref _cacheHits);
                    return new CompiledShader(file, cached, true, cachePath, constants, srvs, uavs);
                }
                // Corrupt, truncated or unreadable: drop it and compile again.
                Invalidate(cachePath);
            }
            Interlocked.Increment(ref _cacheMisses);

            byte[] bytecode;
            using (IDxcResult result = DxcCompile(source, arguments.ToArray()))
            {
                if (result.GetStatus().Failure)
                {
                    throw new InvalidOperationException(
                        $"failed to compile {file} ({string.Join(' ', arguments)}):\n{result.GetErrors()}");
                }
                bytecode = result.GetObjectBytecodeArray();
            }
            if (!LooksLikeDxil(bytecode))
            {
                throw new InvalidOperationException($"dxc returned no DXIL container for {file}");
            }

            if (cachePath is not null)
            {
                string temporary = cachePath + "." + Guid.NewGuid().ToString("N") + ".tmp";
                try
                {
                    Directory.CreateDirectory(CacheDirectory);
                    File.WriteAllBytes(temporary, bytecode);
                    File.Move(temporary, cachePath, overwrite: true);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                    // A cache that cannot be written only costs a recompile next time.
                    try
                    {
                        File.Delete(temporary);
                    }
                    catch (Exception d) when (d is IOException or UnauthorizedAccessException)
                    {
                    }
                }
            }
            return new CompiledShader(file, bytecode, false, cachePath, constants, srvs, uavs);
        }
    }

    /// <summary>Compiles <paramref name="kernels"/> into the disk cache on up to <paramref name="threads"/> threads
    /// (default: every logical processor), so the device's later <see cref="GpuDevice.GetKernel"/> of each is a cache
    /// hit and only creates its pipeline. Without a disk cache this does nothing. A kernel that fails to compile is
    /// skipped here: the device's own compile reports the error where the kernel is used. Returns the kernels compiled
    /// (not found in the cache).
    ///
    /// The kernels are handed out one at a time, the most expensive first (<see cref="KernelSpec.CompileCost"/>): the
    /// calibration's 55 kernels take 23 s on one thread of a Ryzen 7 5700X, the five 128 x 128 GEMM tiles 1.5 s each,
    /// so a long one started last, or a chunk of them on one thread (Parallel.ForEach's default partitioning), sets the
    /// wall time. Measured there: 8.0-10.0 s on 4 threads with default partitioning, 3.3-4.0 s on 8-16 threads this
    /// way.</summary>
    public int Precompile(IEnumerable<KernelSpec> kernels, int threads = 0, CancellationToken ct = default)
    {
        if (string.IsNullOrEmpty(CacheDirectory))
        {
            return 0;
        }
        threads = threads > 0 ? threads : Environment.ProcessorCount;
        int before = CacheMisses;
        List<KernelSpec> order = kernels.Distinct().OrderByDescending(k => k.CompileCost).ToList();
        Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(order,
                System.Collections.Concurrent.EnumerablePartitionerOptions.NoBuffering),
            new ParallelOptions { MaxDegreeOfParallelism = threads, CancellationToken = ct },
            k =>
            {
                try
                {
                    CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    // Reported by the compile at first use (a dxc error, a missing or unparsable source).
                }
            });
        return CacheMisses - before;
    }

    /// <summary><paramref name="file"/> with its includes inlined, as it is compiled (for source stamps).</summary>
    public string ExpandedSource(string file) => Expand(file, new HashSet<string>(StringComparer.OrdinalIgnoreCase));

    /// <summary>Delete a cache entry (e.g. after the driver rejected it).</summary>
    public static void Invalidate(string? cachePath)
    {
        if (cachePath is null)
        {
            return;
        }
        try
        {
            File.Delete(cachePath);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    /// <summary>A DXIL container starts with "DXBC", a 16-byte digest, a version
    /// and the total size, which must match the file.</summary>
    private static bool LooksLikeDxil(byte[] bytes) =>
        bytes.Length >= 32 && bytes[0] == (byte)'D' && bytes[1] == (byte)'X' && bytes[2] == (byte)'B' &&
        bytes[3] == (byte)'C' && BitConverter.ToUInt32(bytes, 24) == (uint)bytes.Length;

    /// <summary>The define that also compiles with native 16-bit types (<c>-enable-16bit-types</c>: <c>half</c> and
    /// <c>uint16_t</c> are 16 bits, for <c>dot2add</c>); its value must be 1. The device must report
    /// <c>Native16BitShaderOps</c>.</summary>
    public const string Native16Define = "NATIVE16";

    private static void AddDefines(List<string> arguments, IReadOnlyDictionary<string, string>? defines,
        bool native16 = true)
    {
        if (defines is null)
        {
            return;
        }
        foreach ((string name, string value) in defines.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            arguments.Add("-D");
            arguments.Add($"{name}={value}");
        }
        if (native16 && defines.TryGetValue(Native16Define, out string? on) && on == "1")
        {
            arguments.Add("-enable-16bit-types");
        }
    }

    /// <summary>Runs the DXC preprocessor over <paramref name="source"/> with the kernel's defines, so the binding
    /// parser sees exactly the declarations the compiler sees (#if resolved, macros expanded, comments removed).
    /// Null if preprocessing fails; the compile itself then reports the error.</summary>
    internal static string? Preprocess(string source, IReadOnlyDictionary<string, string>? defines)
    {
        var arguments = new List<string> { "-P", "-HV", "2021" };
        // Without -enable-16bit-types: DXC takes it only with a profile of 6.2 or later, and the preprocessor does not
        // need it.
        AddDefines(arguments, defines, native16: false);
        try
        {
            using IDxcResult result = DxcCompile(source, arguments.ToArray());
            if (result.GetStatus().Failure || !result.HasOutput(DxcOutKind.Hlsl))
            {
                return null;
            }
            using IDxcBlob blob = result.GetOutput(DxcOutKind.Hlsl);
            string text = Encoding.UTF8.GetString(blob.AsSpan()).TrimEnd('\0');
            return text.Length > 0 ? text : null;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>The binding layout a kernel declares: dwords of <c>cbuffer Constants : register(b0)</c> laid out
    /// with HLSL constant-buffer packing (a vector never straddles a 16-byte register, array elements start on
    /// one), and the highest t and u registers + 1. Comments are ignored; pass preprocessed source for #if.</summary>
    internal static (int Constants, int Srvs, int Uavs) ParseBindings(string source)
    {
        string code = StripComments(source);
        int constants = 0;
        Match cb = ConstantsPattern().Match(code);
        if (cb.Success)
        {
            constants = ConstantDwords(cb.Groups[1].Value);
        }
        int srvs = 0, uavs = 0;
        foreach (Match m in RegisterPattern().Matches(code))
        {
            int index = int.Parse(m.Groups[2].Value) + 1;
            if (m.Groups[1].Value == "t")
            {
                srvs = Math.Max(srvs, index);
            }
            else
            {
                uavs = Math.Max(uavs, index);
            }
        }
        return (constants, srvs, uavs);
    }

    /// <summary>Removes // and /* */ comments (string literals do not occur in the kernels' declarations).</summary>
    internal static string StripComments(string source)
    {
        var b = new StringBuilder(source.Length);
        for (int i = 0; i < source.Length; i++)
        {
            if (source[i] == '/' && i + 1 < source.Length && source[i + 1] == '/')
            {
                while (i < source.Length && source[i] != '\n')
                {
                    i++;
                }
                b.Append('\n');
            }
            else if (source[i] == '/' && i + 1 < source.Length && source[i + 1] == '*')
            {
                int end = source.IndexOf("*/", i + 2, StringComparison.Ordinal);
                i = end < 0 ? source.Length : end + 1;
                b.Append(' ');
            }
            else
            {
                b.Append(source[i]);
            }
        }
        return b.ToString();
    }

    /// <summary>Dwords of a constant buffer body under HLSL packing rules.</summary>
    private static int ConstantDwords(string body)
    {
        int offset = 0;
        foreach (string raw in body.Split(';'))
        {
            string decl = raw.Trim();
            if (decl.Length == 0)
            {
                continue;
            }
            if (decl.Contains("packoffset", StringComparison.Ordinal))
            {
                throw new NotSupportedException($"packoffset in cbuffer Constants is not supported: {decl}");
            }
            Match m = MemberPattern().Match(decl);
            if (!m.Success)
            {
                throw new NotSupportedException($"cannot parse constant buffer member '{decl}'");
            }
            int width = m.Groups["n"].Success ? int.Parse(m.Groups["n"].Value) : 1;
            if (m.Groups["type"].Value is "double" or "uint64_t" or "int64_t")
            {
                width *= 2;
            }
            if (width > 4)
            {
                throw new NotSupportedException($"constant buffer member '{decl}' is wider than 16 bytes");
            }
            foreach (string item in m.Groups["names"].Value.Split(','))
            {
                Match a = ArrayPattern().Match(item.Trim());
                if (!a.Success)
                {
                    throw new NotSupportedException($"cannot parse constant buffer member '{decl}'");
                }
                if (a.Groups[2].Success)
                {
                    int count = int.Parse(a.Groups[2].Value);
                    offset = (offset + 3) & ~3; // every array element starts a register
                    offset += (count - 1) * 4 + width;
                }
                else
                {
                    if ((offset & 3) + width > 4)
                    {
                        offset = (offset + 3) & ~3; // a vector does not straddle a register
                    }
                    offset += width;
                }
            }
        }
        return offset;
    }

    [GeneratedRegex(@"cbuffer\s+Constants\s*:\s*register\s*\(\s*b0\s*\)\s*\{([^}]*)\}")]
    private static partial Regex ConstantsPattern();

    [GeneratedRegex(@"register\s*\(\s*([tu])(\d+)\s*\)")]
    private static partial Regex RegisterPattern();

    [GeneratedRegex(@"^(?:(?:static|const|uniform|row_major|column_major|precise|nointerpolation)\s+)*(?<type>uint|int|float|bool|dword|half|min16float|min16int|min16uint|uint32_t|int32_t|float32_t|double|uint64_t|int64_t)(?<n>[1-4])?\s+(?<names>[A-Za-z_][\w\s,\[\]]*)$")]
    private static partial Regex MemberPattern();

    [GeneratedRegex(@"^([A-Za-z_]\w*)\s*(?:\[\s*(\d+)\s*\])?$")]
    private static partial Regex ArrayPattern();

    private string HashKey(string source, List<string> arguments)
    {
        var builder = new StringBuilder();
        builder.Append(CompilerVersion).Append('\n');
        foreach (string argument in arguments)
        {
            builder.Append(argument).Append('\n');
        }
        builder.Append(source);
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(builder.ToString()));
        return Convert.ToHexString(hash, 0, 16).ToLowerInvariant();
    }

    /// <summary>Load a shader and inline its <c>#include "x.hlsl"</c> lines
    /// (each file once, like #pragma once), with <c>#line</c> directives so
    /// compile errors point at the right file and line.</summary>
    private string Expand(string file, HashSet<string> included)
    {
        if (!included.Add(file))
        {
            return "";
        }
        string[] lines = LoadSource(file).Split('\n');
        var builder = new StringBuilder();
        builder.Append("#line 1 \"").Append(file).Append("\"\n");
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i].TrimEnd('\r');
            Match match = IncludePattern().Match(line);
            if (match.Success)
            {
                builder.Append(Expand(match.Groups[1].Value, included));
                builder.Append("#line ").Append(i + 2).Append(" \"").Append(file).Append("\"\n");
            }
            else
            {
                builder.Append(line).Append('\n');
            }
        }
        return builder.ToString();
    }

    [GeneratedRegex("^[ \\t]*#[ \\t]*include[ \\t]+\"([^\"]+)\"[ \\t]*$")]
    private static partial Regex IncludePattern();

    private string LoadSource(string file)
    {
        lock (_sources)
        {
            if (_sources.TryGetValue(file, out string? cached))
            {
                return cached;
            }
            string? text = null;
            if (SourceDirectory is not null)
            {
                string path = Path.Combine(SourceDirectory, file);
                if (File.Exists(path))
                {
                    text = File.ReadAllText(path);
                }
            }
            if (text is null)
            {
                using Stream? stream = _assembly.GetManifestResourceStream(ResourcePrefix + file)
                    ?? throw new FileNotFoundException($"no embedded shader {ResourcePrefix}{file}");
                using var reader = new StreamReader(stream);
                text = reader.ReadToEnd();
            }
            _sources[file] = text;
            return text;
        }
    }

    /// <summary>Size and timestamp of the loaded dxcompiler.dll, so a cache keyed
    /// on an unknown version still misses after the compiler changes.</summary>
    private static string CompilerFileStamp()
    {
        try
        {
            foreach (System.Diagnostics.ProcessModule module in System.Diagnostics.Process.GetCurrentProcess().Modules)
            {
                if (string.Equals(module.ModuleName, "dxcompiler.dll", StringComparison.OrdinalIgnoreCase))
                {
                    var info = new FileInfo(module.FileName);
                    return $"{info.Length}:{info.LastWriteTimeUtc.Ticks}";
                }
            }
        }
        catch (Exception)
        {
        }
        return Guid.NewGuid().ToString("N"); // nothing to key on: never reuse the cache
    }

    private static string QueryCompilerVersion()
    {
        IDxcCompiler3 compiler = ThreadCompiler;
        using IDxcVersionInfo? info = compiler.QueryInterfaceOrNull<IDxcVersionInfo>();
        if (info is null)
        {
            return "unknown:" + CompilerFileStamp();
        }
        info.GetVersion(out uint major, out uint minor).CheckError();
        string version = $"{major}.{minor}";
        using IDxcVersionInfo2? info2 = compiler.QueryInterfaceOrNull<IDxcVersionInfo2>();
        if (info2 is not null && info2.GetCommitInfo(out uint commits, out string? hash).Success)
        {
            version += $"+{commits}.{hash}";
        }
        return version;
    }
}
