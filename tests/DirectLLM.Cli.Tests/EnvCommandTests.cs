using System.Text.Json.Nodes;
using DirectLLM.Cli.Commands;

namespace DirectLLM.Cli.Tests;

/// <summary><c>dllm dev env</c>: every section is there, nothing names the user, the host or a folder, and the table
/// renders a machine without GPU or calibration.</summary>
public class EnvCommandTests
{
    [Fact]
    public void TheEnvironmentNamesNoUserHostOrPath()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }
        string folder = Path.Combine(Path.GetTempPath(), "dllm-env-models");
        JsonObject env = EnvCommand.Collect(folder);
        foreach (string section in new[] { "Slug", "Windows", "Cpu", "Ram", "Gpus", "Disk", "Power", "Software" })
        {
            Assert.True(env.ContainsKey(section), section);
        }
        Assert.True((int)env["Cpu"]!["Threads"]! > 0);
        string text = env.ToJsonString();
        foreach (string secret in new[] { Environment.UserName, Environment.MachineName })
        {
            if (secret.Length >= 3)
            {
                Assert.DoesNotContain(secret, text, StringComparison.OrdinalIgnoreCase);
            }
        }
        Assert.DoesNotContain(@":\\", text); // no absolute path: drive letters appear as "D:" only
        Assert.Equal(Path.GetPathRoot(folder)![..2].ToUpperInvariant(), (string?)env["Disk"]!["Drive"]);
    }

    [Fact]
    public void TheTableRendersAMachineWithoutGpuOrCalibration()
    {
        var env = new JsonObject
        {
            ["Slug"] = "cpu-only",
            ["Windows"] = new JsonObject { ["Name"] = "Windows 11 Pro", ["Version"] = "24H2", ["Build"] = "26100.1" },
            ["Cpu"] = new JsonObject
            {
                ["Name"] = "Some CPU", ["Cores"] = 8, ["Threads"] = 16, ["Avx"] = true, ["Avx2"] = true, ["Avx512F"] = false, ["Fma"] = true,
            },
            ["Ram"] = new JsonObject { ["TotalGiB"] = 31.9, ["SpeedMHz"] = null },
            ["Gpus"] = new JsonArray(),
            ["Disk"] = new JsonObject { ["Drive"] = "C:", ["Model"] = "Disk", ["Bus"] = "NVMe", ["Media"] = "SSD" },
            ["Power"] = new JsonObject { ["Battery"] = true, ["OnAc"] = false, ["Plan"] = "Balanced" },
            ["Software"] = new JsonObject { ["DotnetRuntime"] = "10.0.0", ["DirectLlmCommit"] = "abc", ["DirectLlmDirty"] = false },
            ["Calibration"] = null,
        };
        string[] md = EnvCommand.Markdown(env).ToArray();
        Assert.Contains("| GPU | none |", md);
        Assert.Contains("| CPU | Some CPU, 8 cores / 16 threads, AVX2 FMA |", md);
        Assert.Contains("| RAM | 31.9 GiB |", md);
        Assert.Contains(md, l => l.StartsWith("| OS |", StringComparison.Ordinal) && l.Contains("laptop ON BATTERY"));
        Assert.Contains(md, l => l.StartsWith("| Calibration | none yet", StringComparison.Ordinal));
    }
}
