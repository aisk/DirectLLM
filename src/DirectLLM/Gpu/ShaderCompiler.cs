using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Vortice.Dxc;

namespace DirectLLM.Gpu;

/// <summary>Compiles the embedded HLSL (resources named
/// <c>DirectLLM.Shaders.&lt;file&gt;</c>) to DXIL at runtime with Vortice.Dxc,
/// caching the bytecode on disk. The cache key is a SHA-256 over the fully
/// expanded source (includes inlined), the compiler arguments and the dxc
/// version, so editing a shader, a define or upgrading dxcompiler.dll all
/// miss the cache. Thread-safe.</summary>
public sealed partial class ShaderCompiler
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
        IReadOnlyDictionary<string, string>? defines = null)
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

        string key = HashKey(source, arguments);
        string? cachePath = string.IsNullOrEmpty(CacheDirectory) ? null : Path.Combine(CacheDirectory, key + ".dxil");
        lock (CompileLock)
        {
            if (cachePath is not null && File.Exists(cachePath))
            {
                CacheHits++;
                return File.ReadAllBytes(cachePath);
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
            return bytecode;
        }
    }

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
    /// (each file once, like #pragma once).</summary>
    private string Expand(string file, HashSet<string> included)
    {
        if (!included.Add(file))
        {
            return "";
        }
        string text = LoadSource(file);
        return IncludePattern().Replace(text, match => Expand(match.Groups[1].Value, included) + "\n");
    }

    [GeneratedRegex("^[ \\t]*#[ \\t]*include[ \\t]+\"([^\"]+)\"[ \\t]*\\r?$", RegexOptions.Multiline)]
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

    private static string QueryCompilerVersion()
    {
        IDxcCompiler3 compiler = DxcCompiler.Compiler;
        using IDxcVersionInfo? info = compiler.QueryInterfaceOrNull<IDxcVersionInfo>();
        if (info is null)
        {
            return "unknown";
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
