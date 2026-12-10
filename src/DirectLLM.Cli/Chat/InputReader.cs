using System.Text;

namespace DirectLLM.Cli.Chat;

/// <summary>Reads the user's messages: one line after a "> " prompt, continued on the next line when it ends with a
/// backslash, or a block between <c>"""</c> lines (for pasting). <c>echo</c> repeats each line read, for scripted
/// input that the terminal does not show.</summary>
internal sealed class InputReader(TextReader input, TextWriter output, bool colour, bool echo = false)
{
    public const string Fence = "\"\"\"";

    /// <summary>The next message, or null at the end of the input. A line that ends the input inside a block or after
    /// a backslash ends the message there.</summary>
    public string? Read()
    {
        string? line = ReadLine("> ");
        if (line is null)
        {
            return null;
        }
        if (line.TrimStart().StartsWith(Fence, StringComparison.Ordinal))
        {
            return ReadBlock(line.TrimStart()[Fence.Length..]);
        }
        var message = new StringBuilder();
        while (line.EndsWith('\\'))
        {
            message.Append(line, 0, line.Length - 1).Append('\n');
            line = ReadLine(". ");
            if (line is null)
            {
                return message.ToString().TrimEnd('\n');
            }
        }
        return message.Append(line).ToString();
    }

    /// <summary>The lines up to the closing fence; <paramref name="first"/> is what followed the opening one.</summary>
    private string ReadBlock(string first)
    {
        var lines = new List<string>();
        string? line = first;
        while (line is not null)
        {
            int close = line.TrimEnd().EndsWith(Fence, StringComparison.Ordinal) ? line.TrimEnd().Length - Fence.Length : -1;
            if (close >= 0)
            {
                lines.Add(line[..close]);
                break;
            }
            lines.Add(line);
            line = ReadLine(". ");
        }
        // The opening fence's own line counts only if something followed the fence there.
        if (lines.Count > 1 && lines[0].Trim().Length == 0)
        {
            lines.RemoveAt(0);
        }
        if (lines.Count > 1 && lines[^1].Trim().Length == 0)
        {
            lines.RemoveAt(lines.Count - 1);
        }
        return string.Join('\n', lines);
    }

    private string? ReadLine(string prompt)
    {
        if (colour)
        {
            output.Write(Terminal.Bold + Terminal.Green + prompt + Terminal.Reset);
        }
        else
        {
            output.Write(prompt);
        }
        output.Flush();
        string? line = input.ReadLine();
        if (echo && line is not null)
        {
            output.Write(line + "\n");
        }
        return line;
    }
}
