namespace DirectLLM.App.Tests;

public class AppArgumentsTests
{
    [Fact]
    public void NoArgumentsIsANormalStart()
    {
        AppArguments a = AppArguments.Parse([]);
        Assert.False(a.Smoke);
        Assert.Null(a.DataDir);
        Assert.Null(a.Use);
    }

    [Fact]
    public void SmokeTakesAnOptionalDuration()
    {
        Assert.Equal(TimeSpan.FromSeconds(2), AppArguments.Parse(["--smoke"]).SmokeDuration);
        AppArguments a = AppArguments.Parse(["--smoke", "0.5", "--data-dir", @"C:\tmp\d"]);
        Assert.True(a.Smoke);
        Assert.Equal(TimeSpan.FromSeconds(0.5), a.SmokeDuration);
        Assert.Equal(@"C:\tmp\d", a.DataDir);
    }

    [Fact]
    public void SizeAndScriptArguments()
    {
        AppArguments a = AppArguments.Parse(["--size", "1200x800", "--use", "m.gguf", "--send", "你好"]);
        Assert.Equal((1200, 800), a.Size);
        Assert.Equal("m.gguf", a.Use);
        Assert.Equal("你好", a.Send);
    }

    [Theory]
    [InlineData("--size", "12x")]
    [InlineData("--bogus")]
    [InlineData("--use")]
    public void BadArgumentsThrow(params string[] args) =>
        Assert.Throws<ArgumentException>(() => AppArguments.Parse(args));
}
