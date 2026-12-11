using System.CommandLine;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm inspect</c>: GGUF metadata and tensors.</summary>
internal static class InspectCommand
{
    public static Command Create()
    {
        var all = new Option<bool>("--all") { Description = "List every tensor" };
        var cmd = new Command("inspect", "Print GGUF metadata and tensors") { CliOptions.Model, all };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(CliOptions.Model)!);
            Console.WriteLine($"GGUF v{f.Version}, {f.Tensors.Count} tensors, {f.Metadata.Count} metadata keys, alignment {f.Alignment}, data at {f.DataOffset}");
            if (f.Shards.Count > 1)
            {
                Console.WriteLine($"split into {f.Shards.Count} files: {string.Join(", ", f.Shards.Select(s => System.IO.Path.GetFileName(s.Path)))}");
            }
            foreach (string k in f.MetadataKeys)
            {
                GgufValue v = f.Metadata[k];
                string s = v.Value is Array a ? $"[{v.ElementType} x {a.Length}]" : v.Value.ToString() ?? "";
                s = s.ReplaceLineEndings("\\n");
                if (s.Length > 120)
                {
                    s = s[..120] + "...";
                }
                Console.WriteLine($"  {k} = {s}");
            }
            try
            {
                ModelConfig c = ModelArchitectures.ReadConfig(f);
                Console.WriteLine($"Config: {c}");
            }
            catch (Exception e)
            {
                Console.WriteLine($"Config: not supported ({e.Message})");
            }
            long total = f.Tensors.Sum(t => t.ByteSize);
            Console.WriteLine($"Tensors: {f.Tensors.Count}, {Format.GiB(total, 2)}");
            foreach (var g in f.Tensors.GroupBy(t => r.GetValue(all) || !t.Name.StartsWith("blk.") ? t.Name : "blk.*." + string.Join('.', t.Name.Split('.').Skip(2))))
            {
                var types = g.GroupBy(t => t.Type).Select(x => $"{x.Key}x{x.Count()}");
                Console.WriteLine($"  {g.Key,-36} [{string.Join(", ", g.First().Dims),-20}] {string.Join(" ", types),-16} {g.Sum(t => t.ByteSize) / (1024.0 * 1024):F1} MiB");
            }
        });
        return cmd;
    }
}
