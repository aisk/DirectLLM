# Regenerates tokenizer_qwen3.json: expected token ids from llama.cpp's llama-tokenize for a varied corpus.
# Usage: python gen_tokenizer_data.py <llama-tokenize.exe> <model.gguf>
import json, os, subprocess, sys, tempfile

CORPUS = [
    "The capital of France is",
    "Hello, world! I'm here, you're there, they'll come, WE'RE done, it's fine, I'VE seen, she'd go.",
    "你好，世界！今天天气很好。我们去公园散步吧。",
    "こんにちは、世界。カタカナとひらがな、漢字を混ぜた文章です。",
    "안녕하세요, 세계! 한국어 문장입니다.",
    "Привет, мир! Как дела?",
    "مرحبا بالعالم",
    "שלום עולם",
    "Hello 👋🏽 world 🎉🎉 family 👨‍👩‍👧‍👦 flags 🇫🇷🇯🇵",
    "def foo(x):\n    return x**2 + 1  # comment\n\nfor i in range(10):\n\tprint(f\"{i:03d}\")\n",
    "int main(void) {\n  printf(\"%d\n\", 42);\n  return 0;\n}\n",
    "a  b   c\n\n\n  d\t\t e \r\n f   ",
    "   leading spaces",
    "trailing spaces   ",
    "\n\n\nnewlines first",
    "1234567890 3.14159 1,000,000 2024-12-09 0x1F 1e-6",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>",
    "text<|endoftext|>more text<tool_call>{\"a\":1}</tool_call>",
    "Café naïve résumé Ångström ﬁnal",
    "e\u0301 a\u0308 combining marks",
    "\u00a0nbsp\u3000ideographic\u2009thin space",
    "https://github.com/ggml-org/llama.cpp/blob/master/README.md?x=1&y=2#anchor",
    "!!!??? ... --- *** ((( ))) [[]] {{}}",
    "<html><body class=\"x\">&amp; &lt;</body></html>",
    "Ünïcödé MIXED case Words and ALLCAPS and snake_case and camelCase",
    "数学：E=mc²，π≈3.14，∑∫∂√∞",
    "Tabs\tand\ttabs\t\tdouble",
    "'s 's 'S 'll 'LL 're don't won't y'all",
    "x" * 200,
    # Code points whose class differs between llama.cpp's unicode-data.cpp and .NET (newer Unicode versions)
    "abᲉcd Ᲊᲊ xᲉ Ᲊ1",
    "x\U000105c0y \U000105c0\U000105c1\U000105c2 1\U000105c0",
    "1\U00010d40\U00010d412 a\U00010d40b \U00010d40\U00010d41\U00010d42",
    "a \U00010d40 b \U00010d40\U00010d41, \U00010d42.",
    "x Ᲊ\n\n.Ᲊa Ᲊᲊ\r\n\U000105c0\n",
    "a" * 3000,
    "天地玄黄宇宙洪荒日月盈昃辰宿列张" * 64,
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
]

def main():
    exe, model = sys.argv[1], sys.argv[2]
    out = []
    for text in CORPUS:
        with tempfile.NamedTemporaryFile("wb", delete=False, suffix=".txt") as f:
            f.write(text.encode("utf-8"))
            path = f.name
        try:
            r = subprocess.run([exe, "-m", model, "-f", path, "--ids", "--no-escape", "--log-disable"],
                               capture_output=True, check=True)
        finally:
            os.unlink(path)
        line = [l for l in r.stdout.decode("utf-8").splitlines() if l.startswith("[")][-1]
        out.append({"text": text, "ids": json.loads(line)})
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tokenizer_qwen3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
