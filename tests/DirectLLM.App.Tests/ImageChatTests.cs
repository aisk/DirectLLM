using DirectLLM.Models;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;

namespace DirectLLM.App.Tests;

public class ImageChatTests
{
    /// <summary>A 1x1 PNG.</summary>
    private static readonly byte[] Png = Convert.FromBase64String(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");

    private static async Task<(ChatViewModel Chat, FakeEngineHost Host, ShellViewModel Shell, FakeDialogs Dialogs, ConversationStore Store, string Model)>
        Make(TempDir dir)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        string model = dir.File("Qwen3.5-0.8B-Q8_0.gguf");
        await shell.UseAsync(model);
        var store = new ConversationStore(Path.Combine(dir.Path, "conversations"));
        return (new ChatViewModel(new Conversation(), host, shell, store: store, dialogs: dialogs), host, shell, dialogs, store, model);
    }

    [Fact]
    public async Task AnImageIsStoredShownAndSent()
    {
        using var dir = new TempDir();
        var (chat, host, shell, _, store, model) = await Make(dir);
        shell.Settings.Mmproj[model] = @"D:\mmproj.gguf";
        Assert.False(chat.SendCommand.CanExecute(null));
        Assert.True(chat.AddImage(Png, ".PNG"));
        Assert.True(chat.HasAttachments);
        Assert.True(chat.SendCommand.CanExecute(null)); // an image alone can be sent
        ImageViewModel attached = Assert.Single(chat.Attachments);
        Assert.True(File.Exists(attached.Path));
        Assert.EndsWith(".png", attached.Name);

        host.Script = [("A dot.", false)];
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Empty(chat.Attachments);
        MessageViewModel user = chat.Messages[0];
        Assert.True(user.HasImages);
        Assert.False(user.HasUserText);
        Assert.Equal("Image", chat.Title);
        Assert.Equal([attached.Name], chat.Conversation.Messages[0].Images);
        var sent = Assert.Single(host.Turns).Messages[0];
        Assert.Equal(1, Assert.Single(sent.Images).Width);
        Assert.Equal("A dot.", chat.Messages[1].Text);

        // The next turn sends the image again, read from the store.
        chat.Input = "What color?";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Single(host.Turns[1].Messages[0].Images);
        Assert.Empty(host.Turns[1].Messages[2].Images);
    }

    [Fact]
    public async Task WhatIsNotAnImageIsRefused()
    {
        using var dir = new TempDir();
        var (chat, _, _, _, _, _) = await Make(dir);
        Assert.False(chat.AddImage("not an image"u8.ToArray(), ".png"));
        Assert.StartsWith("Not an image", chat.AttachError);
        Assert.Empty(chat.Attachments);
        for (int i = 0; i < ChatViewModel.MaxImages; i++)
        {
            Assert.True(chat.AddImage(Png, ".png"));
        }
        Assert.False(chat.AddImage(Png, ".png"));
        Assert.Contains("at most", chat.AttachError);
        chat.Attachments[0].RemoveCommand.Execute(null);
        Assert.Equal(ChatViewModel.MaxImages - 1, chat.Attachments.Count);
    }

    [Fact]
    public async Task AMissingMmprojOffersToChooseOne()
    {
        using var dir = new TempDir();
        var (chat, host, shell, dialogs, _, model) = await Make(dir);
        chat.AddImage(Png, ".png");
        chat.Input = "What is this?";
        await chat.SendCommand.ExecuteAsync(null);
        MessageViewModel failed = chat.Messages[^1];
        Assert.True(failed.CanChooseMmproj);
        Assert.Contains("mmproj", failed.Error);

        // A file that is not an mmproj is refused and nothing changes.
        dialogs.PickedFile = dir.File("mmproj-wrong.gguf", "not a gguf");
        await chat.ChooseMmprojCommand.ExecuteAsync(failed);
        Assert.Contains("mmproj-wrong.gguf", failed.Error);
        Assert.Empty(shell.Settings.Mmproj);
        Assert.Equal([".gguf"], dialogs.FilePicks[^1]);
        Assert.Single(host.Turns);
    }

    [Fact]
    public async Task AMissingMmprojIsDownloadedFromTheCatalog()
    {
        using var dir = new TempDir();
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        string model = dir.File("Qwen3.5-0.8B-Q8_0.gguf");
        await shell.UseAsync(model);
        var models = new FakeModelService(dir.Path)
        {
            Mmproj = new DownloadRequest("ggml-org/Qwen3.5-0.8B-GGUF", new string('a', 40),
                [new DownloadFile("mmproj-Qwen3.5-0.8B-Q8_0.gguf", 115923616, null)], dir.Path),
        };
        models.Release.SetResult();
        var chat = new ChatViewModel(new Conversation(), host, shell, store: new ConversationStore(Path.Combine(dir.Path, "c")),
            dialogs: dialogs, models: models);
        chat.AddImage(Png, ".png");
        host.Script = [("A dot.", false)];
        await chat.SendCommand.ExecuteAsync(null);
        MessageViewModel failed = chat.Messages[^1];
        Assert.True(failed.CanDownloadMmproj);
        Assert.Equal("Download it (111 MiB)", failed.MmprojDownloadText);
        Assert.Contains("Download it from the model's catalog repository", failed.Error);

        await chat.DownloadMmprojCommand.ExecuteAsync(failed);
        string mmproj = Path.Combine(dir.Path, "mmproj-Qwen3.5-0.8B-Q8_0.gguf");
        Assert.True(File.Exists(mmproj));
        Assert.Equal(mmproj, shell.Settings.Mmproj[model]);
        Assert.Equal(2, host.Turns.Count); // answered again, now with the mmproj
        Assert.Equal("A dot.", chat.Messages[^1].Text);
        Assert.Equal(2, chat.Messages.Count);
    }

    [Fact]
    public void TheCatalogNamesTheMmprojOfItsModels()
    {
        using var dir = new TempDir();
        var catalog = Models.Catalog.Load(Path.Combine(dir.Path, "catalog.json")); // the embedded one, not the user's override
        Models.CatalogEntry entry = catalog.Entries.Where(e => e.Mmproj is not null && e.Files.Count == 1).MinBy(e => e.Size)!;
        string path = Path.Combine(dir.Path, Path.GetFileName(entry.Files[0].Path));
        using (FileStream f = File.Create(path))
        {
            f.SetLength(entry.Files[0].Size);
        }
        DownloadRequest request = ModelService.MmprojRequest(catalog, path)!;
        Assert.Equal(entry.Mmproj!.Path, Assert.Single(request.Files).Path);
        Assert.Equal(dir.Path, request.Directory);
        File.WriteAllText(path, "other bytes");
        Assert.Null(ModelService.MmprojRequest(catalog, path)); // another size: not the catalog's file
    }

    [Fact]
    public void ImagesNoConversationUsesArePruned()
    {
        using var dir = new TempDir();
        var store = new ConversationStore(Path.Combine(dir.Path, "conversations"));
        string a = store.SaveImage(Png, ".png");
        Assert.Equal(a, store.SaveImage(Png, "png")); // the same image is stored once
        string b = store.SaveImage([.. Png, 0], ".png");
        store.PruneImages([b]);
        Assert.False(File.Exists(store.ImagePath(a)));
        Assert.True(File.Exists(store.ImagePath(b)));
        Assert.Empty(store.LoadAll()); // the images folder is not read as conversations
    }

    [Fact]
    public void MessagesWithoutImagesStoreNone()
    {
        string json = System.Text.Json.JsonSerializer.Serialize(new StoredMessage { Role = "user", Content = "hi" });
        Assert.DoesNotContain("images", json);
    }
}
