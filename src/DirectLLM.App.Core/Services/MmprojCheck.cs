using DirectLLM.App.Localization;
using DirectLLM.Gguf;

namespace DirectLLM.App.Services;

/// <summary>Whether a file the user chose is a vision file (an mmproj GGUF) that fits a model, before the model is
/// loaded with it.</summary>
public static class MmprojCheck
{
    /// <summary>Why <paramref name="mmproj"/> does not fit <paramref name="model"/>, or null when it does.</summary>
    public static string? Problem(string model, string mmproj)
    {
        string name = Path.GetFileName(mmproj);
        try
        {
            int dim;
            using (GgufFile f = GgufFile.Open(mmproj))
            {
                if (f.GetStringOrDefault("general.architecture") != "clip")
                {
                    return Loc.Format("Models_MmprojNotVision", name);
                }
                dim = f.GetInt32OrDefault("clip.vision.projection_dim", 0);
            }
            using GgufFile m = GgufFile.Open(model);
            string? arch = m.GetStringOrDefault("general.architecture");
            int embd = arch is null ? 0 : m.GetInt32OrDefault(arch + ".embedding_length", 0);
            return embd > 0 && dim != embd
                ? Loc.Format("Models_MmprojOtherModel", name, dim, Path.GetFileName(model), embd)
                : null;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return Loc.Format("Models_MmprojCannotRead", name, e.Message);
        }
    }
}
