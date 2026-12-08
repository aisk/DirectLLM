using System.Text;

namespace GpuSpike;

/// <summary>Collects markdown sections; echoes everything to the console.</summary>
internal sealed class Report
{
    private readonly StringBuilder _text = new();

    public void Heading(string text)
    {
        Line();
        Line($"## {text}");
        Line();
    }

    public void Line(string text = "")
    {
        Console.WriteLine(text);
        _text.AppendLine(text);
    }

    public void Table(IReadOnlyList<string> header, IEnumerable<IReadOnlyList<string>> rows)
    {
        Line("| " + string.Join(" | ", header) + " |");
        Line("|" + string.Concat(header.Select(_ => "---|")));
        foreach (IReadOnlyList<string> row in rows)
        {
            Line("| " + string.Join(" | ", row) + " |");
        }
        Line();
    }

    public void Save(string path)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (directory is not null)
        {
            Directory.CreateDirectory(directory);
        }
        File.WriteAllText(path, _text.ToString());
    }
}
