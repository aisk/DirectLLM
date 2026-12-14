using System.Reflection;

namespace DirectLLM;

/// <summary>The version of this build, from <c>Directory.Build.props</c> (every project shares it).</summary>
internal static class BuildInfo
{
    /// <summary>The version without build metadata, e.g. <c>0.1.0-dev</c> (a release build has no suffix).</summary>
    public static string Version { get; } =
        (typeof(BuildInfo).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
         ?? "0.0.0").Split('+')[0];

    /// <summary>The numeric part of <see cref="Version"/> (major.minor.patch), for comparisons.</summary>
    public static Version NumericVersion { get; } =
        System.Version.TryParse(Version.Split('-')[0], out Version? v) ? v : new Version(0, 0, 0);
}
