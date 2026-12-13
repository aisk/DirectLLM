namespace DirectLLM.App;

/// <summary>The app's command line. None of it is for users; it serves the smoke test, the screenshots and
/// development.</summary>
public sealed record AppArguments
{
    /// <summary>Show the window, run one layout pass, then exit with 0 (or non-zero on an unhandled exception or a
    /// binding failure).</summary>
    public bool Smoke { get; init; }

    /// <summary>How long <see cref="Smoke"/> keeps the window open.</summary>
    public TimeSpan SmokeDuration { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>The app-data folder instead of <c>%LOCALAPPDATA%\DirectLLM</c> (tests and screenshots).</summary>
    public string? DataDir { get; init; }

    /// <summary>The models folder instead of the settings' one (tests and screenshots).</summary>
    public string? ModelsDir { get; init; }

    /// <summary>A GGUF to make the model in use at start (nothing is loaded).</summary>
    public string? Use { get; init; }

    /// <summary>Load the model in use at start (Load now).</summary>
    public bool Load { get; init; }

    /// <summary>A GGUF to open the plan dialog for at start, as "Open a GGUF" does (screenshots).</summary>
    public string? Plan { get; init; }

    /// <summary>A message to send in a new conversation once the window shows (screenshots).</summary>
    public string? Send { get; init; }

    /// <summary>An image to attach to <see cref="Send"/>'s message (screenshots).</summary>
    public string? Attach { get; init; }

    /// <summary>Start in the tray, without the window (the startup task passes it).</summary>
    public bool Tray { get; init; }

    /// <summary>Open the settings page once the window shows (screenshots).</summary>
    public bool Settings { get; init; }

    /// <summary>Open the settings page scrolled to About once the window shows (screenshots).</summary>
    public bool About { get; init; }

    /// <summary>Open the catalog browser once the landing screen has its survey (screenshots).</summary>
    public bool Catalog { get; init; }

    /// <summary>Open "Add from Hugging Face" with this text and list its files (screenshots).</summary>
    public string? AddModel { get; init; }

    /// <summary>The page shown at start (<c>--page server|agents|chat|models|settings</c>); the older flags select
    /// their page too. Null: the Server page.</summary>
    public ViewModels.AppPage? Page { get; init; }

    /// <summary>Fill the request log with a scripted set of requests (screenshots).</summary>
    public bool DemoRequests { get; init; }

    /// <summary>A fixed agent detection result instead of probing this PC (screenshots, the smoke run).</summary>
    public bool DemoAgents { get; init; }

    /// <summary>A demo for screenshots (<see cref="DemoRequests"/> or <see cref="DemoAgents"/>), outside the smoke run:
    /// the server starts, and the model in use loads with a 64K context unless the settings name one, so the pictures
    /// show one coherent state.</summary>
    public bool Demo => (DemoRequests || DemoAgents) && !Smoke;

    /// <summary>The UI language (<c>--lang en|zh-Hans|zh-Hant|ja</c>) instead of the settings' or the Windows display
    /// language (screenshots, tests).</summary>
    public string? Language { get; init; }

    /// <summary>Window size in device-independent pixels (screenshots).</summary>
    public (int Width, int Height)? Size { get; init; }

    public static AppArguments Parse(IReadOnlyList<string> args)
    {
        var a = new AppArguments();
        for (int i = 0; i < args.Count; i++)
        {
            string Next() => i + 1 < args.Count ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
            switch (args[i])
            {
                case "--smoke":
                    a = a with { Smoke = true };
                    if (i + 1 < args.Count && double.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                            System.Globalization.CultureInfo.InvariantCulture, out double seconds))
                    {
                        a = a with { SmokeDuration = TimeSpan.FromSeconds(seconds) };
                        i++;
                    }
                    break;
                case "--tray":
                    a = a with { Tray = true };
                    break;
                case "--data-dir":
                    a = a with { DataDir = Next() };
                    break;
                case "--models-dir":
                    a = a with { ModelsDir = Next() };
                    break;
                case "--use":
                    a = a with { Use = Next() };
                    break;
                case "--load":
                    a = a with { Load = true };
                    break;
                case "--plan":
                    a = a with { Plan = Next() };
                    break;
                case "--settings":
                    a = a with { Settings = true, Page = ViewModels.AppPage.Settings };
                    break;
                case "--about":
                    a = a with { Settings = true, About = true, Page = ViewModels.AppPage.Settings };
                    break;
                case "--catalog":
                    a = a with { Catalog = true, Page = ViewModels.AppPage.Models };
                    break;
                case "--add-model":
                    a = a with { AddModel = Next(), Page = ViewModels.AppPage.Models };
                    break;
                case "--page":
                    string name = Next();
                    a = a with
                    {
                        Page = Enum.TryParse(name, ignoreCase: true, out ViewModels.AppPage page) && !int.TryParse(name, out _)
                            ? page : throw new ArgumentException($"--page takes server, agents, chat, models or settings, not {name}"),
                    };
                    break;
                case "--demo-requests":
                    a = a with { DemoRequests = true };
                    break;
                case "--demo-agents":
                    a = a with { DemoAgents = true };
                    break;
                case var s when s.StartsWith("----AppNotificationActivated:", StringComparison.Ordinal):
                    break; // a click on a notification started the app (unpackaged): a normal start
                case "--attach":
                    a = a with { Attach = Next() };
                    break;
                case "--send":
                    a = a with { Send = Next(), Page = ViewModels.AppPage.Chat };
                    break;
                case "--lang":
                    string lang = Next();
                    a = a with
                    {
                        Language = Localization.AppLanguages.Normalize(lang) ??
                            throw new ArgumentException($"--lang takes en, zh-Hans, zh-Hant or ja, not {lang}"),
                    };
                    break;
                case "--size":
                    string[] parts = Next().Split('x');
                    if (parts.Length != 2 || !int.TryParse(parts[0], out int w) || !int.TryParse(parts[1], out int h) || w <= 0 || h <= 0)
                    {
                        throw new ArgumentException("--size takes WIDTHxHEIGHT");
                    }
                    a = a with { Size = (w, h) };
                    break;
                default:
                    throw new ArgumentException($"Unknown argument {args[i]}");
            }
        }
        return a;
    }
}
