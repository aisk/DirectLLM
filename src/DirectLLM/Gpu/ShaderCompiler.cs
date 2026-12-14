using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Vortice.Dxc;

namespace DirectLLM.Gpu;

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
/// header and size) on load; a bad entry is deleted and recompiled. Thread-safe.</summary>
internal sealed partial class ShaderCompiler
{
    private const string ResourcePrefix = "DirectLLM.Shaders.";
    private static readonly object CompileLock = new();

    private readonly Dictionary<string, string> _sources = new();
    private readonly Assembly _assembly;

    /// <summary>Default cache directory: %LOCALAPPDATA%\DirectLLM\shaders.</summary>
    public static string DefaultCacheDirectory => Path.Combine(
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

    public int CacheHits { get; private set; }

    public int CacheMisses { get; private set; }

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
        if (defines is not null)
        {
            foreach ((string name, string value) in defines.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                arguments.Add("-D");
                arguments.Add($"{name}={value}");
            }
        }

        (int constants, int srvs, int uavs) = ParseBindings(Preprocess(source, defines) ?? source);
        string key = HashKey(source, arguments);
        string? cachePath = string.IsNullOrEmpty(CacheDirectory) ? null : Path.Combine(CacheDirectory, key + ".dxil");
        lock (CompileLock)
        {
            if (!bypassCache && cachePath is not null && File.Exists(cachePath))
            {
                byte[]? cached = null;
                try
                {
                    cached = File.ReadAllBytes(cachePath);
                }
                catch (IOException)
                {
                }
                if (cached is not null && LooksLikeDxil(cached))
                {
                    CacheHits++;
                    return new CompiledShader(file, cached, true, cachePath, constants, srvs, uavs);
                }
                // Corrupt, truncated or unreadable: drop it and compile again.
                Invalidate(cachePath);
            }
            CacheMisses++;

            byte[] bytecode;
            using (IDxcResult result = DxcCompiler.Compile(source, arguments.ToArray()))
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
                try
                {
                    Directory.CreateDirectory(CacheDirectory);
                    string temporary = cachePath + "." + Environment.ProcessId + ".tmp";
                    File.WriteAllBytes(temporary, bytecode);
                    File.Move(temporary, cachePath, overwrite: true);
                }
                catch (IOException)
                {
                    // A cache that cannot be written only costs a recompile next time.
                }
                catch (UnauthorizedAccessException)
                {
                }
            }
            return new CompiledShader(file, bytecode, false, cachePath, constants, srvs, uavs);
        }
    }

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

    /// <summary>Runs the DXC preprocessor over <paramref name="source"/> with the kernel's defines, so the binding
    /// parser sees exactly the declarations the compiler sees (#if resolved, macros expanded, comments removed).
    /// Null if preprocessing fails; the compile itself then reports the error.</summary>
    internal static string? Preprocess(string source, IReadOnlyDictionary<string, string>? defines)
    {
        var arguments = new List<string> { "-P", "-HV", "2021" };
        if (defines is not null)
        {
            foreach ((string name, string value) in defines.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                arguments.Add("-D");
                arguments.Add($"{name}={value}");
            }
        }
        try
        {
            lock (CompileLock)
            {
                using IDxcResult result = DxcCompiler.Compile(source, arguments.ToArray());
                if (result.GetStatus().Failure || !result.HasOutput(DxcOutKind.Hlsl))
                {
                    return null;
                }
                using IDxcBlob blob = result.GetOutput(DxcOutKind.Hlsl);
                string text = Encoding.UTF8.GetString(blob.AsSpan()).TrimEnd('\0');
                return text.Length > 0 ? text : null;
            }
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
        IDxcCompiler3 compiler = DxcCompiler.Compiler;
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
