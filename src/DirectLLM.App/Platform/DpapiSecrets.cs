using System.Security.Cryptography;
using System.Text;
using DirectLLM.App.Services;

namespace DirectLLM.App.Platform;

/// <summary>Secrets encrypted with DPAPI for the current user (docs/research/gui-design.md 6.6): the settings file
/// holds only ciphertext, readable by this user on this machine.</summary>
public sealed class DpapiSecrets : ISecrets
{
    private static readonly byte[] Entropy = "DirectLLM settings"u8.ToArray();

    public string Protect(string secret) =>
        Convert.ToBase64String(ProtectedData.Protect(Encoding.UTF8.GetBytes(secret), Entropy, DataProtectionScope.CurrentUser));

    public string? Unprotect(string protectedText)
    {
        try
        {
            return Encoding.UTF8.GetString(ProtectedData.Unprotect(Convert.FromBase64String(protectedText), Entropy, DataProtectionScope.CurrentUser));
        }
        catch (Exception e) when (e is CryptographicException or FormatException)
        {
            return null;
        }
    }
}
