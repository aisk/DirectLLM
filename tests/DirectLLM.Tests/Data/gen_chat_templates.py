# Regenerates chat_templates.json: the GGUF chat templates (templates/*.jinja, tokenizer.chat_template of
# Qwen3-0.6B, Qwen3.5-35B-A3B, Qwen4-35B-A3B, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct and granite-4.2-3b)
# rendered with jinja2 the way transformers' apply_chat_template renders them (trim_blocks, lstrip_blocks,
# tojson = json.dumps(ensure_ascii=False), a no-op generation tag), for conversations with tools, tool calls and
# tool results. ChatTemplateGoldenTests renders the same cases in C#.
# Usage: python gen_chat_templates.py   (needs jinja2)
import json, os
import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))


class GenerationTag(Extension):
    """{% generation %}...{% endgeneration %} (transformers' assistant mask) renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


class TemplateError(Exception):
    pass


def raise_exception(message):
    raise TemplateError(message)


def render(name, messages, tools=None, **kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[GenerationTag, jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    with open(os.path.join(HERE, "templates", name + ".jinja"), encoding="utf-8") as f:
        template = env.from_string(f.read())
    return template.render(messages=messages, tools=tools, **kwargs)


WEATHER = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather in a city. Uses \"quotes\", a\nnewline and 中文.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "The city"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "days": {"type": "integer"},
    }, "required": ["city"]},
}}
SEARCH = {"type": "function", "function": {
    "name": "search",
    "description": "Search the web.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"},
        "filters": {"type": "object"},
        "exact": {"type": "boolean"},
    }, "required": ["query"]},
}}
TOOLS = [WEATHER, SEARCH]


def call(id, name, arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
ASK = {"role": "user", "content": "What is the weather in Paris and Tokyo?"}
CALLS = [call("call_1", "get_weather", {"city": "Paris", "unit": "celsius", "days": 2}),
         call("call_2", "search", {"query": "Tokyo weather", "filters": {"site": "jma.go.jp", "n": [1, 2]}, "exact": True})]


def assistant(content, calls=None, reasoning=None):
    m = {"role": "assistant", "content": content}
    if calls is not None:
        m["tool_calls"] = calls
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def tool(content, id):
    return {"role": "tool", "content": content, "tool_call_id": id}


# name, messages, tools, options
CASES = [
    ("plain", [SYSTEM, ASK], None, {}),
    ("plain_no_think", [SYSTEM, ASK], None, {"enable_thinking": False}),
    ("tools_with_system", [SYSTEM, ASK], TOOLS, {}),
    ("tools_without_system", [ASK], TOOLS, {"enable_thinking": False}),
    ("tool_round", [SYSTEM, ASK, assistant("", CALLS, "I should look both up."),
                    tool("{\"temp\": 18}", "call_1"), tool("Sunny, 25C", "call_2")], TOOLS, {}),
    ("tool_round_with_text", [ASK, assistant("Let me check.", CALLS[:1], "Paris first."),
                              tool("18C", "call_1"), assistant("It is 18C in Paris.", None, "Done."),
                              {"role": "user", "content": "Thanks!"}], TOOLS, {"enable_thinking": False}),
    ("tool_results_reversed", [ASK, assistant("", CALLS, "Both."), tool("Sunny", "call_2"), tool("18C", "call_1")],
     TOOLS, {}),
    ("null_and_multiline_arguments", [ASK, assistant("", [call("c", "get_weather", {"city": "New\nYork", "days": None})]),
                              tool("ok", "c")], TOOLS, {}),
]
QWEN4_CASES = [
    ("effort_low_tools", [ASK], TOOLS, {"reasoning_effort": "low"}),
    ("no_preserve_thinking", [ASK, assistant("Paris is mild.", None, "think 1"), {"role": "user", "content": "And Tokyo?"},
                              assistant("", CALLS[1:], "think 2"), tool("Sunny", "call_2")],
     TOOLS, {"preserve_thinking": False}),
    ("developer_and_effort_off", [{"role": "developer", "content": "Be terse."}, ASK], TOOLS, {"enable_thinking": False}),
]


LLAMA3_CASES = [
    ("single_call", [SYSTEM, ASK, assistant("", CALLS[:1]), tool("{\"temp\": 18}", "call_1")], TOOLS, {}),
    ("no_system_multi_turn", [ASK, assistant("  Sunny.  "), {"role": "user", "content": " And Tokyo? "}], None, {}),
    ("ipython_result", [SYSTEM, ASK, assistant("", CALLS[1:]), {"role": "ipython", "content": "Sunny, 25C"},
                        assistant("Sunny in Tokyo."), {"role": "user", "content": "Thanks!"}], TOOLS, {}),
]
GRANITE_CASES = [
    ("history_truncated", [SYSTEM, ASK, assistant("Paris is mild.", None, "think 1"), {"role": "user", "content": "And Tokyo?"},
                           assistant("Let me look.", CALLS[1:], "think 2"), tool("Sunny", "call_2")], TOOLS, {}),
    ("generated_think_in_content", [ASK, assistant("weighing it\n</think>\n\nMild."), {"role": "user", "content": "Ok"}],
     None, {"enable_thinking": False}),
]


def main():
    out = []
    for family in ["qwen3", "qwen35", "qwen4", "qwen25", "llama3", "granite"]:
        cases = CASES + {"qwen4": QWEN4_CASES, "llama3": LLAMA3_CASES, "granite": GRANITE_CASES}.get(family, [])
        for name, messages, tools, options in cases:
            kwargs = {"add_generation_prompt": True, "enable_thinking": True}
            if family == "llama3":
                # The template's strftime_now date, fixed (ChatTemplateOptions.Date).
                kwargs["date_string"] = "26 Jul 2024"
                kwargs["bos_token"] = "<|begin_of_text|>"
            kwargs.update(options)
            entry = {"family": family, "name": name, "messages": messages, "tools": tools, "options": kwargs}
            try:
                entry["expected"] = render(family, messages, tools, **kwargs)
            except TemplateError as e:
                entry["error"] = str(e)
            out.append(entry)
    with open(os.path.join(HERE, "chat_templates.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(out)} cases")


if __name__ == "__main__":
    main()
