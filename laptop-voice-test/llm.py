"""The language model ("the brain"). Two kinds, same interface:

  OllamaLLM   a local model in Ollama (free, private). Ollama can run on this machine or on
              another one on the LAN, e.g. the GPU laptop: --llm-url http://192.168.0.X:11434
  CloudLLM    any OpenAI-compatible API. Default is Google Gemini, which speaks good Nepali.
              Set GEMINI_API_KEY in .env. (Other providers: set LLM_API_URL, LLM_API_KEY, --model.)

Both stream the reply, so the agent can start speaking after the first sentence,
and both run tools (search, save details, ...) until the model gives a spoken answer.
"""
import json
import os
import re
import time

import requests

KEEP_ALIVE = "30m"  # keep the Ollama model in VRAM between calls
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Sentence ends: . ! ? and the Devanagari danda । (Nepali full stop)
SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


def strip_thinking(text: str) -> str:
    """Remove qwen3-style reasoning so only the spoken reply is left."""
    text = THINK_BLOCK.sub("", text or "")
    if "</think>" in text.lower():  # opening tag missing: drop everything up to the close
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    if "<think>" in text.lower():   # reply cut off mid-thought: drop the unfinished part
        text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    return text.strip()


class BaseLLM:
    """Shared logic: stream, speak sentences as they finish, run tools, repeat."""

    def __init__(self, tools: list, run_tool):
        self.tools, self.run_tool = tools, run_tool

    def _stream(self, messages: list):
        """Yield (text_piece, finished_tool_calls) as the reply streams in."""
        raise NotImplementedError

    def chat(self, messages: list, on_sentence=None) -> tuple[str, bool]:
        """Run the conversation until the model answers. Returns (full reply, ended).

        messages use one simple format: {"role", "content"} plus, for tool use,
        assistant {"tool_calls": [{"function": {"name", "arguments": dict}}]} and
        {"role": "tool", "tool_name", "content"}."""
        ended = False
        for _ in range(5):
            content, calls, spoken = "", [], 0
            for piece, new_calls in self._stream(messages):
                content += piece
                calls += new_calls
                if on_sentence:
                    visible = strip_thinking(content)
                    parts = SENTENCE_END.split(visible[spoken:])
                    for sentence in parts[:-1]:  # the last part may still be growing
                        if sentence.strip():
                            on_sentence(sentence.strip())
                    spoken = len(visible) - len(parts[-1])
            visible = strip_thinking(content)
            if on_sentence and visible[spoken:].strip():
                on_sentence(visible[spoken:].strip())
            messages.append({"role": "assistant", "content": visible, **({"tool_calls": calls} if calls else {})})
            if not calls:
                return visible, ended
            for call in calls:
                fn = call["function"]
                result = self.run_tool(fn["name"], fn["arguments"])
                print(f"   [tool] {fn['name']}({fn['arguments']}) -> {json.dumps(result, ensure_ascii=False)[:200]}")
                ended = ended or fn["name"] == "end_call"
                messages.append({"role": "tool", "tool_name": fn["name"],
                                 "content": json.dumps(result, ensure_ascii=False)})
            if ended:
                return visible, ended
        return "", ended


class OllamaLLM(BaseLLM):
    def __init__(self, tools, run_tool, model: str, url: str, ctx: int):
        super().__init__(tools, run_tool)
        self.model, self.url = model, url.rstrip("/")
        self.options = {"temperature": 0.4, "num_ctx": ctx}

    def warm_up(self) -> None:
        """Load the model into VRAM now (not on the first reply) and report how much of it is on the GPU."""
        t0 = time.time()
        r = requests.post(f"{self.url}/api/generate", json={
            "model": self.model, "prompt": "", "keep_alive": KEEP_ALIVE, "options": self.options}, timeout=300)
        r.raise_for_status()
        print(f"Ollama ({self.url}) loaded {self.model} in {time.time() - t0:.1f}s.")
        try:
            for m in requests.get(f"{self.url}/api/ps", timeout=10).json().get("models", []):
                if m.get("name", "").startswith(self.model.split(":")[0]):
                    size, vram = m.get("size", 0), m.get("size_vram", 0)
                    pct = 100 * vram / size if size else 0
                    print(f"  {m['name']}: {size / 1e9:.1f} GB, {pct:.0f}% on the GPU.")
                    if pct < 99:
                        print("  WARNING: part of the model is on the CPU, so replies will be slow. "
                              "Close other GPU apps, or try --ctx 4096, --whisper base or --model qwen3:1.7b.")
        except requests.RequestException:
            pass

    def _stream(self, messages):
        r = requests.post(f"{self.url}/api/chat", json={
            "model": self.model, "messages": messages, "tools": self.tools, "stream": True,
            "think": False, "keep_alive": KEEP_ALIVE, "options": self.options,
        }, timeout=120, stream=True)
        r.raise_for_status()
        for line in r.iter_lines():
            if line:
                msg = json.loads(line).get("message", {})
                calls = []
                for c in msg.get("tool_calls") or []:
                    args = c["function"].get("arguments") or {}
                    calls.append({"function": {"name": c["function"]["name"],
                                               "arguments": json.loads(args) if isinstance(args, str) else args}})
                yield msg.get("content", ""), calls


class CloudLLM(BaseLLM):
    """OpenAI-compatible chat completions (Gemini by default)."""

    def __init__(self, tools, run_tool, model: str, url: str, key: str, reasoning: str = "low"):
        super().__init__(tools, run_tool)
        if not key:
            raise SystemExit("No API key for the cloud LLM. Put GEMINI_API_KEY=... in laptop-voice-test/.env")
        self.model, self.url, self.key, self.reasoning = model, url.rstrip("/"), key, reasoning

    def warm_up(self) -> None:
        print(f"Using cloud LLM {self.model} ({self.url}).")

    @staticmethod
    def _to_openai(messages: list) -> list:
        """Our simple format -> OpenAI format (tool calls need ids that tool results point back to)."""
        out, pending = [], []
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and m.get("tool_calls"):
                ids = [c.get("id") or f"call_{i}_{j}" for j, c in enumerate(m["tool_calls"])]
                pending = list(ids)
                calls = []
                for cid, c in zip(ids, m["tool_calls"]):
                    call = {"id": cid, "type": "function", "function": {
                        "name": c["function"]["name"],
                        "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                    if c.get("extra_content"):  # Gemini 3 "thought signature": must be sent back unchanged
                        call["extra_content"] = c["extra_content"]
                    calls.append(call)
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else "call_x",
                            "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _stream(self, messages):
        body = {"model": self.model, "messages": self._to_openai(messages), "tools": self.tools,
                "stream": True, "temperature": 0.5}
        if self.reasoning:
            body["reasoning_effort"] = self.reasoning
        r = requests.post(f"{self.url}/chat/completions", json=body, timeout=60, stream=True,
                          headers={"Authorization": f"Bearer {self.key}"})
        if r.status_code >= 400:
            raise RuntimeError(f"LLM API error {r.status_code}: {r.text[:300]}")
        partial = {}  # tool calls arrive in pieces: index -> {"name", "args"}
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            choice = (json.loads(data).get("choices") or [{}])[0]
            delta = choice.get("delta", {})
            for tc in delta.get("tool_calls") or []:
                slot = partial.setdefault(tc.get("index", len(partial)), {"name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("extra_content"):
                    slot["extra_content"] = tc["extra_content"]
                fn = tc.get("function", {})
                slot["name"] += fn.get("name") or ""
                slot["args"] += fn.get("arguments") or ""
            yield delta.get("content") or "", []
        calls = [{"function": {"name": s["name"], "arguments": json.loads(s["args"] or "{}")},
                  **{k: s[k] for k in ("id", "extra_content") if k in s}}
                 for _, s in sorted(partial.items())]
        if calls:
            yield "", calls


def make_llm(kind: str, tools, run_tool, model: str, url: str, ctx: int):
    if kind == "ollama":
        return OllamaLLM(tools, run_tool, model or "qwen3:4b", url or "http://localhost:11434", ctx)
    if kind == "gemini":
        return CloudLLM(tools, run_tool, model or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash"),
                        url or GEMINI_URL, os.environ.get("GEMINI_API_KEY", ""))
    if kind == "openai":  # any other OpenAI-compatible provider
        return CloudLLM(tools, run_tool, model, url or os.environ.get("LLM_API_URL", ""),
                        os.environ.get("LLM_API_KEY", ""), reasoning="")
    raise SystemExit(f"unknown --llm {kind}")
