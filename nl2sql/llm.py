"""Chat clients with one normalised interface for both serving options.

* OllamaClient  - local runs (MacBook). Uses Ollama's native /api/chat rather than its
  OpenAI-compatible endpoint, because only the native API lets us set `think: false`
  and `num_ctx` (Ollama's default context window would silently truncate long schemas).
* OpenAIClient  - remote fallback (vLLM or any OpenAI-compatible server). Thinking is turned
  off through `chat_template_kwargs={"enable_thinking": False}`.

Both return an LLMResponse with content, parsed tool calls, token counts and latency.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from . import config
from .tokens import TokenCounter

_THINK = re.compile(r"<think>(.*?)</think>", re.S)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None          # None if the arguments could not be parsed
    raw_arguments: str = ""
    parse_error: str | None = None
    from_text: bool = False         # recovered from the content instead of the native tool-call field


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0              # as reported by the server
    completion_tokens: int = 0
    prompt_tokens_counted: int | None = None  # counted locally (see tokens.py)
    latency: float = 0.0
    reasoning: str = ""                 # should stay empty: thinking is off
    finish_reason: str | None = None
    error: str | None = None            # server-side error (e.g. unparseable tool call)
    # Server-side timing (Ollama only; None elsewhere). Pure model compute, unlike `latency`,
    # which also includes HTTP and queueing. eval_s / completion_tokens gives decode speed,
    # a direct signal of whether the machine slowed down (heat, other processes).
    prompt_eval_s: float | None = None  # prefill of the prompt tokens Ollama actually evaluated
    eval_s: float | None = None         # decoding of the completion tokens
    load_s: float | None = None         # model (re)loading; non-zero means the model was evicted
    message: dict = field(default_factory=dict)  # assistant message to append to the history


def split_thinking(text: str) -> tuple[str, str]:
    """Remove any <think>...</think> block that leaks into the content."""
    reasoning = "\n".join(_THINK.findall(text or ""))
    content = _THINK.sub("", text or "")
    if "</think>" in content:  # opening tag consumed by the template
        reasoning_part, content = content.split("</think>", 1)
        reasoning = (reasoning + "\n" + reasoning_part).strip()
    return content.strip(), reasoning.strip()


def _parse_args(raw: Any) -> tuple[dict | None, str, str | None]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False), None
    if raw is None or raw == "":
        return {}, "", None
    try:
        val = json.loads(raw)
        if not isinstance(val, dict):
            return None, str(raw), f"arguments are {type(val).__name__}, not an object"
        return val, str(raw), None
    except json.JSONDecodeError as e:
        return None, str(raw), f"invalid JSON arguments: {e}"


def _ns(v) -> float | None:
    return v / 1e9 if v is not None else None


def server_timing(calls: list[LLMResponse]) -> dict:
    """Sum the server-side timings over the calls of one question (None if any call lacks them)."""
    out = {}
    for field_ in ("prompt_eval_s", "eval_s", "load_s"):
        vals = [getattr(c, field_) for c in calls]
        out[f"server_{field_}"] = None if not vals or any(v is None for v in vals) else sum(vals)
    return out


class _Base:
    def __init__(self, model: str, token_counter: TokenCounter | None = None,
                 temperature: float = config.TEMPERATURE, seed: int = config.SEED,
                 max_tokens: int = config.MAX_OUTPUT_TOKENS,
                 presence_penalty: float = config.PRESENCE_PENALTY, timeout: float = 600):
        self.model = model
        self.token_counter = token_counter
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.presence_penalty = presence_penalty
        self.timeout = timeout

    def _count(self, messages, tools) -> int | None:
        return self.token_counter.count_messages(messages, tools) if self.token_counter else None


class OllamaClient(_Base):
    def __init__(self, model: str, base_url: str = config.OLLAMA_URL,
                 num_ctx: int = config.NUM_CTX, **kw):
        super().__init__(model, **kw)
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.http = httpx.Client(timeout=self.timeout)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "60m",
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
                "presence_penalty": self.presence_penalty,
            },
        }
        if tools:
            payload["tools"] = tools
        counted = self._count(messages, tools)
        t0 = time.perf_counter()
        r = self.http.post(f"{self.base_url}/api/chat", json=payload)
        latency = time.perf_counter() - t0
        if r.status_code != 200:
            # Ollama answers 500 when it cannot parse a model's tool call: a model error, not a crash.
            return LLMResponse(content="", latency=latency, prompt_tokens_counted=counted,
                               error=f"HTTP {r.status_code}: {r.text[:500]}",
                               message={"role": "assistant", "content": ""})
        data = r.json()
        msg = data.get("message", {})
        content, leaked = split_thinking(msg.get("content", ""))
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args, raw, err = _parse_args(fn.get("arguments"))
            calls.append(ToolCall(id=c.get("id") or uuid.uuid4().hex[:8], name=fn.get("name", ""),
                                  arguments=args, raw_arguments=raw, parse_error=err))
        history_msg = {"role": "assistant", "content": content}
        if msg.get("tool_calls"):
            history_msg["tool_calls"] = msg["tool_calls"]
        return LLMResponse(
            content=content, tool_calls=calls,
            prompt_tokens=data.get("prompt_eval_count", 0) or 0,
            completion_tokens=data.get("eval_count", 0) or 0,
            prompt_tokens_counted=counted, latency=latency,
            reasoning=(msg.get("thinking") or "") + leaked,
            finish_reason=data.get("done_reason"), message=history_msg,
            prompt_eval_s=_ns(data.get("prompt_eval_duration")),
            eval_s=_ns(data.get("eval_duration")),
            load_s=_ns(data.get("load_duration")),
        )

    def tool_message(self, call: ToolCall, content: str) -> dict:
        return {"role": "tool", "content": content, "tool_name": call.name}

    def ping(self) -> list[str]:
        r = self.http.get(f"{self.base_url}/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]


class OpenAIClient(_Base):
    """vLLM / OpenAI-compatible server. Start vLLM with tool parsing enabled, e.g.
    vllm serve Qwen/Qwen3.5-9B --enable-auto-tool-choice --tool-call-parser qwen3_coder
    (use the parser named on the model card)."""

    def __init__(self, model: str, base_url: str = config.VLLM_URL, api_key: str = "EMPTY", **kw):
        super().__init__(model, **kw)
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=self.timeout)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        counted = self._count(messages, tools)
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature,
                      seed=self.seed, max_tokens=self.max_tokens,
                      presence_penalty=self.presence_penalty,
                      extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        if tools:
            kwargs["tools"] = tools
        t0 = time.perf_counter()
        from openai import BadRequestError, InternalServerError

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except (BadRequestError, InternalServerError) as e:  # e.g. unparseable tool call
            return LLMResponse(content="", latency=time.perf_counter() - t0, error=str(e)[:500],
                               prompt_tokens_counted=counted,
                               message={"role": "assistant", "content": ""})
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        msg = choice.message
        content, leaked = split_thinking(msg.content or "")
        calls, raw_calls = [], []
        for c in msg.tool_calls or []:
            args, raw, err = _parse_args(c.function.arguments)
            calls.append(ToolCall(id=c.id, name=c.function.name, arguments=args,
                                  raw_arguments=raw, parse_error=err))
            raw_calls.append({"id": c.id, "type": "function",
                              "function": {"name": c.function.name,
                                           "arguments": c.function.arguments}})
        history_msg = {"role": "assistant", "content": content}
        if raw_calls:
            history_msg["tool_calls"] = raw_calls
        usage = resp.usage
        return LLMResponse(
            content=content, tool_calls=calls,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            prompt_tokens_counted=counted, latency=latency,
            reasoning=(getattr(msg, "reasoning_content", None) or "") + leaked,
            finish_reason=choice.finish_reason, message=history_msg,
        )

    def tool_message(self, call: ToolCall, content: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": content}


def make_client(model_key: str, backend: str = "ollama", base_url: str | None = None,
                count_tokens: bool = True, **kw):
    """model_key: '9b' | '4b' (see config.MODELS) or a raw model name."""
    spec = config.MODELS.get(model_key, {"ollama": model_key, "hf": model_key})
    counter = TokenCounter(spec["hf"]) if count_tokens else None
    if backend == "ollama":
        return OllamaClient(spec["ollama"], base_url or config.OLLAMA_URL,
                            token_counter=counter, **kw)
    if backend in ("openai", "vllm"):
        return OpenAIClient(spec["hf"], base_url or config.VLLM_URL, token_counter=counter, **kw)
    raise ValueError(f"unknown backend {backend}")
