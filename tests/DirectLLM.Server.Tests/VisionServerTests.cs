using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>Image parts of the three chat APIs, read without a model.</summary>
public class ImagePartTests
{
    private static string HelloPath => TestModels.DataFile("vision_hello.png");
    private static string HelloDataUrl => "data:image/png;base64," + Convert.ToBase64String(File.ReadAllBytes(HelloPath));

    private static JsonElement Parse(object o) => JsonDocument.Parse(JsonSerializer.Serialize(o)).RootElement;

    private static ChatMessage OpenAi(object content, ImageInput? images = null) =>
        OpenAiRequest.ParseMessage(Parse(new { role = "user", content }), 0, images);

    [Fact]
    public void OpenAiImageUrlPartBecomesAnImage()
    {
        ChatMessage m = OpenAi(new object[]
        {
            new { type = "text", text = "What is " },
            new { type = "image_url", image_url = new { url = HelloDataUrl } },
            new { type = "text", text = "this?" },
        });
        Vision.ImageData image = Assert.Single(m.Images);
        Assert.Equal((480, 128), (image.Width, image.Height));
        Assert.Equal("What is " + ChatTemplate.ImageMarker(image) + "this?", m.Content);
    }

    [Fact]
    public void TextOnlyPartsStayPlainText()
    {
        ChatMessage m = OpenAi(new object[] { new { type = "text", text = "a" }, new { type = "text", text = "b" } });
        Assert.Equal("ab", m.Content);
        Assert.Empty(m.Images);
    }

    [Fact]
    public void FilesAndUrlsNeedTheServersConsent()
    {
        object File(string url) => new object[] { new { type = "image_url", image_url = url } };
        var none = new ImageInput(files: false, urls: false, maxBytes: 1 << 24);
        var files = new ImageInput(files: true, urls: false, maxBytes: 1 << 24);
        Assert.Contains("--image-files", Assert.Throws<ApiException>(() => OpenAi(File(HelloPath), none)).Message);
        Assert.Contains("--image-urls", Assert.Throws<ApiException>(() => OpenAi(File("https://example.com/a.png"), files)).Message);
        Assert.Single(OpenAi(File(HelloPath), files).Images);
        Assert.Single(OpenAi(File(new Uri(HelloPath).AbsoluteUri), files).Images);
        // Relative paths are never read.
        Assert.Equal(400, Assert.Throws<ApiException>(() => OpenAi(File("vision_hello.png"), files)).Status);
        // Only a loopback server reads files unless told otherwise.
        Assert.Single(OpenAi(File(HelloPath), ImageInput.For(new DirectLlmServerOptions())).Images);
        Assert.Throws<ApiException>(() => OpenAi(File(HelloPath), ImageInput.For(new DirectLlmServerOptions { Host = "0.0.0.0" })));
    }

    [Theory]
    [InlineData("data:image/png;base64,AAAA")]
    [InlineData("data:image/png,plain")]
    [InlineData("data:image/png;base64,***")]
    public void BadImagesAre400s(string url)
    {
        var e = Assert.Throws<ApiException>(() => OpenAi(new object[] { new { type = "image_url", image_url = new { url } } }));
        Assert.Equal(400, e.Status);
    }

    [Fact]
    public void SystemMessagesTakeNoImages()
    {
        var e = Assert.Throws<ApiException>(() => OpenAiRequest.ParseMessage(Parse(new
        {
            role = "system",
            content = new object[] { new { type = "image_url", image_url = new { url = HelloDataUrl } } },
        }), 0));
        Assert.Equal(400, e.Status);
    }

    [Fact]
    public void AnthropicImageBlocks()
    {
        ChatInput input = MessagesRequest.Parse(Parse(new
        {
            max_tokens = 8,
            messages = new object[]
            {
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "image", source = new { type = "base64", media_type = "image/png", data = Convert.ToBase64String(File.ReadAllBytes(HelloPath)) } },
                        new { type = "text", text = "Read it." },
                    },
                },
            },
        }));
        ChatMessage m = Assert.Single(input.Messages);
        Assert.EndsWith("Read it.", m.Content);
        Assert.Equal(ChatTemplate.ImageMarker(Assert.Single(m.Images)) + "Read it.", m.Content);
    }

    [Fact]
    public void ResponsesInputImage()
    {
        ResponsesRequest r = ResponsesRequest.Parse(Parse(new
        {
            input = new object[]
            {
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "input_text", text = "Read it." },
                        new { type = "input_image", image_url = HelloDataUrl },
                    },
                },
            },
        }), new ResponseStore(4));
        ChatMessage m = Assert.Single(r.Chat.Messages);
        Assert.Single(m.Images);
    }
}

/// <summary>A model without a vision encoder refuses images.</summary>
public class TextOnlyImageServerTests
{
    [Fact]
    public async Task ImagesAre400sWithoutAVisionEncoder()
    {
        await using Fakes.FakeServer fx = await Fakes.FakeServer.StartAsync();
        string url = "data:image/png;base64," + Convert.ToBase64String(File.ReadAllBytes(TestModels.DataFile("vision_hello.png")));
        (HttpStatusCode status, JsonNode body) = await Post(fx.Client, "/v1/chat/completions", new
        {
            max_tokens = 4,
            messages = new object[] { new { role = "user", content = new object[] { new { type = "image_url", image_url = new { url } } } } },
        });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("messages", (string?)body["error"]!["param"]);
        Assert.Contains("image", (string?)body["error"]!["message"]);
        Assert.Empty(fx.Generator.Calls);
    }
}

/// <summary>Qwen3.5-0.8B with its mmproj reads an image sent to each chat API (CPU).</summary>
[Trait("Category", "Model")]
public sealed class VisionServerTests : IAsyncLifetime
{
    private Engine? _engine;
    private DirectLlmServer? _server;
    private WebApplication? _app;
    private HttpClient? _client;

    private static readonly string HelloBase64 = Convert.ToBase64String(File.ReadAllBytes(TestModels.DataFile("vision_hello.png")));
    private const string Question = "What text is in the image? Answer with the text only.";

    public async Task InitializeAsync()
    {
        if (!File.Exists(TestModels.Qwen35_08B) || !File.Exists(TestModels.Qwen35_08BMmproj))
        {
            return;
        }
        _engine = Engine.Load(TestModels.Qwen35_08B, new EngineOptions
        {
            Context = 2048, Device = ComputeDevice.Cpu, Mmproj = TestModels.Qwen35_08BMmproj, Log = _ => { },
        });
        _server = new DirectLlmServer(_engine, new DirectLlmServerOptions { Log = null });
        _app = _server.Build(b => b.WebHost.UseTestServer());
        await _app.StartAsync();
        _client = _app.GetTestClient();
    }

    public async Task DisposeAsync()
    {
        if (_app != null)
        {
            await _app.DisposeAsync();
        }
        if (_server != null)
        {
            await _server.DisposeAsync();
        }
        _engine?.Dispose();
    }

    private HttpClient Client
    {
        get
        {
            TestModels.Require(TestModels.Qwen35_08B);
            TestModels.Require(TestModels.Qwen35_08BMmproj);
            return _client!;
        }
    }

    [SkippableFact]
    public async Task ReadsAnImageInEachApi()
    {
        JsonNode chat = await PostOk(Client, "/v1/chat/completions", new
        {
            max_tokens = 24, temperature = 0, enable_thinking = false,
            messages = new object[]
            {
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "image_url", image_url = new { url = "data:image/png;base64," + HelloBase64 } },
                        new { type = "text", text = Question },
                    },
                },
            },
        });
        Assert.Contains("HELLO 123", (string?)chat["choices"]![0]!["message"]!["content"]);
        Assert.True((int)chat["usage"]!["prompt_tokens"]! > 100);

        JsonNode messages = await PostOk(Client, "/v1/messages", new
        {
            max_tokens = 24, temperature = 0, thinking = new { type = "disabled" },
            messages = new object[]
            {
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "image", source = new { type = "base64", media_type = "image/png", data = HelloBase64 } },
                        new { type = "text", text = Question },
                    },
                },
            },
        });
        Assert.Contains("HELLO 123", messages["content"]!.ToJsonString());

        JsonNode responses = await PostOk(Client, "/v1/responses", new
        {
            max_output_tokens = 24, temperature = 0, reasoning = new { effort = "none" },
            input = new object[]
            {
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new { type = "input_image", image_url = TestModels.DataFile("vision_hello.png") },
                        new { type = "input_text", text = Question },
                    },
                },
            },
        });
        Assert.Contains("HELLO 123", responses["output"]!.ToJsonString());
    }
}
