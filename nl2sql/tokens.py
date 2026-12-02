"""Token counting independent of the server.

Why: Ollama reports `prompt_eval_count` only for tokens it actually evaluated; with prompt
caching (shared schema prefix, multi-turn agent history) that undercounts the prompt. For the
cost comparison we therefore also count prompt tokens ourselves with the model's tokenizer.
"""
from __future__ import annotations

import json


class TokenCounter:
    def __init__(self, hf_model: str | None = None):
        self.tok = None
        self.name = "chars/4"
        if hf_model:
            try:
                from transformers import AutoTokenizer

                self.tok = AutoTokenizer.from_pretrained(hf_model)
                self.name = hf_model
            except Exception as e:  # missing transformers, offline, ...
                print(f"[tokens] could not load {hf_model} tokenizer ({e}); using chars/4")

    def count_text(self, text: str) -> int:
        if self.tok is None:
            return max(1, len(text) // 4)
        return len(self.tok.encode(text, add_special_tokens=False))

    def count_messages(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        """Prompt tokens of a chat request, rendered with the model's chat template."""
        if self.tok is not None:
            try:
                text = self.tok.apply_chat_template(
                    _to_hf_messages(messages), tools=tools, add_generation_prompt=True,
                    tokenize=False, enable_thinking=False,
                )
                return len(self.tok.encode(text, add_special_tokens=False))
            except Exception:
                pass
        text = json.dumps(messages, ensure_ascii=False) + (json.dumps(tools) if tools else "")
        return self.count_text(text)


def _to_hf_messages(messages: list[dict]) -> list[dict]:
    """Normalise Ollama/OpenAI message dicts to what HF chat templates expect."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function", c))
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
                calls.append({"type": "function", "function": fn})
            m["tool_calls"] = calls
        m.pop("tool_name", None)
        m.pop("tool_call_id", None)
        out.append(m)
    return out
