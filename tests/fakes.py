"""A scripted LLM so the pipelines can be tested without a model server."""
from nl2sql.llm import LLMResponse, ToolCall


class ScriptedLLM:
    model = "scripted"

    def __init__(self, script):
        """script: list of str (text answer) or list[tuple[name, args]] (tool calls)."""
        self.script = list(script)
        self.requests = []

    def chat(self, messages, tools=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0)
        if isinstance(item, str):
            return LLMResponse(content=item, prompt_tokens=100, completion_tokens=10,
                               prompt_tokens_counted=120, latency=0.01,
                               message={"role": "assistant", "content": item})
        calls = [ToolCall(id=f"c{i}", name=n, arguments=a, raw_arguments=str(a))
                 for i, (n, a) in enumerate(item)]
        return LLMResponse(content="", tool_calls=calls, prompt_tokens=100, completion_tokens=10,
                           prompt_tokens_counted=120, latency=0.01,
                           message={"role": "assistant", "content": "", "tool_calls": [
                               {"function": {"name": n, "arguments": a}} for n, a in item]})

    def tool_message(self, call, content):
        return {"role": "tool", "content": content, "tool_name": call.name}
