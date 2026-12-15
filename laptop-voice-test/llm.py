"""The language model ("the brain").

  RouterLLM   the default (--llm auto): Gemini first, the laptop's Ollama as backup, switching
              by itself when one fails. Use make_router() from other programs too (website widget),
              so every channel fails over the same way.

The single brains it is built from, all with the same interface:

  OllamaLLM   a local model in Ollama (free, private). Ollama can run on this machine or on
              another one on the LAN, e.g. the GPU laptop: --llm-url http://192.168.0.X:11434
  GeminiLLM   Google Gemini through its own API, which speaks good Nepali. Set GEMINI_API_KEY in .env.
              Works with both key styles: the new "AQ." keys and the older "AIza" keys.
  CloudLLM    any other OpenAI-compatible API (set LLM_API_URL, LLM_API_KEY, --model).

Both stream the reply, so the agent can start speaking after the first sentence,
and both run tools (search, save details, ...) until the model gives a spoken answer.
"""
import json
import os
import re
import time

import requests

KEEP_ALIVE = "30m"  # keep the Ollama model in VRAM between calls
GEMINI_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")


class KeptConnection:
    """One HTTPS connection kept open between requests. Opening a new one to Google from Nepal
    costs a TLS handshake (several round trips, ~0.3 to 1 s) on every turn. Replaced after
    max_idle seconds of quiet, because servers drop idle connections and a dropped one fails."""

    def __init__(self, max_idle: float = 50):
        self.max_idle, self.s, self.last = max_idle, None, 0.0

    def session(self) -> requests.Session:
        if self.s is None or time.time() - self.last > self.max_idle:
            if self.s is not None:
                self.s.close()
            self.s = requests.Session()
        self.last = time.time()
        return self.s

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

    def prewarm(self) -> None:
        """Called when a call starts: open connections now, so the first reply isn't slower."""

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
        self.max_tokens = 800  # longest reply, same meaning as GeminiLLM.max_tokens
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}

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

    @staticmethod
    def _clean(messages: list) -> list:
        """Only the fields Ollama knows (drops Gemini's call ids and thought signatures)."""
        out = []
        for m in messages:
            m2 = {k: m[k] for k in ("role", "content", "tool_name") if k in m}
            if m.get("tool_calls"):
                m2["tool_calls"] = [{"function": c["function"]} for c in m["tool_calls"]]
            out.append(m2)
        return out

    def _stream(self, messages):
        r = requests.post(f"{self.url}/api/chat", json={
            "model": self.model, "messages": self._clean(messages), "tools": self.tools, "stream": True,
            "think": False, "keep_alive": KEEP_ALIVE, "options": {**self.options, "num_predict": self.max_tokens},
        }, timeout=(3, 60), stream=True)
        r.raise_for_status()
        self.usage["requests"] += 1
        for line in r.iter_lines():
            if line:
                data = json.loads(line)
                if data.get("done"):  # the last line carries the token counts
                    self.usage["input_tokens"] += data.get("prompt_eval_count", 0)
                    self.usage["output_tokens"] += data.get("eval_count", 0)
                msg = data.get("message", {})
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


class GeminiLLM(BaseLLM):
    """Gemini's native streamGenerateContent API.

    Why not Gemini's OpenAI-compatible endpoint? New AI Studio keys start with "AQ." and that
    endpoint rejects them ("Please pass a valid API key"). The native API accepts both key styles
    as the ?key= parameter.

    Gemini's message format differs from ours, so _to_gemini() translates:
      system message     -> systemInstruction
      user / assistant   -> {"role": "user" / "model", "parts": [{"text": ...}]}
      tool call          -> model part {"functionCall": {...}, "thoughtSignature": ...}
      tool result        -> user part {"functionResponse": {"name", "response"}}
    The thoughtSignature is an opaque token Gemini 3 attaches to its tool calls; it must be sent
    back unchanged on the next request or Gemini answers with error 400.
    """

    RETRY_CODES = (429, 500, 502, 503, 504)  # busy / rate-limited / temporary server trouble

    def __init__(self, tools, run_tool, model: str, key: str, thinking: str = "low", fallbacks: list | None = None):
        super().__init__(tools, run_tool)
        if not key:
            raise SystemExit("No GEMINI_API_KEY. Put GEMINI_API_KEY=... in laptop-voice-test/.env")
        self.model, self.key, self.thinking = model, key.strip(), thinking
        # When a model is busy (error 503) we try it again, then the next model in this list.
        self.models = [model] + [m for m in (fallbacks or []) if m and m != model]
        self.no_thinking = set()  # models that refused our thinking setting
        self.on_wait = None  # set by the agent: says "one moment" so the caller isn't left in silence
        # Most seconds to spend trying Gemini models for one reply. The router lowers this when
        # the laptop is there as a backup: a quick switch beats a long silence on a call.
        self.budget = float(os.environ.get("GEMINI_BUDGET", "40"))
        self.max_tokens = 800  # longest reply Gemini may write in one go
        # Tokens used so far by this object (the website support widget bills per session from this).
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        self.declarations = [{"name": t["function"]["name"], "description": t["function"]["description"],
                              "parametersJsonSchema": t["function"]["parameters"]} for t in tools]
        self._conns = {}  # model -> KeptConnection
        # If the main model hasn't started answering after this many seconds, also ask the next
        # model and use whichever starts first (0 = off). Cuts the occasional 5 to 6 s wait.
        self.hedge_after = float(os.environ.get("GEMINI_HEDGE", "2.5"))

    def _http(self, model: str) -> requests.Session:
        return self._conns.setdefault(model, KeptConnection()).session()

    def prewarm(self) -> None:
        import threading

        def go(model):
            try:
                self._http(model).get(f"{GEMINI_URL}/models/{model}", params={"key": self.key}, timeout=5)
            except requests.RequestException:
                pass
        for m in self.models[:2]:
            threading.Thread(target=go, args=(m,), daemon=True).start()

    def warm_up(self) -> None:
        print(f"Using Gemini {self.model} (if busy: {', '.join(self.models[1:]) or 'no fallback'}).")

    @staticmethod
    def _to_gemini(messages: list, skip_signatures: bool = False) -> tuple[dict | None, list]:
        system, contents = None, []

        def add(role, part):
            if contents and contents[-1]["role"] == role:  # Gemini wants user/model turns to alternate
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": role, "parts": [part]})

        for m in messages:
            if m["role"] == "system":
                system = {"parts": [{"text": m["content"]}]}
            elif m["role"] == "assistant":
                if m.get("content"):
                    add("model", {"text": m["content"]})
                calls = m.get("tool_calls") or []
                # Tool calls the laptop model made have no Gemini signature. Gemini 3 refuses a step
                # whose first call lacks one, unless it carries this documented "skip" value.
                unsigned = calls and not any(c.get("thought_signature") for c in calls)
                for i, c in enumerate(calls):
                    call = {"name": c["function"]["name"], "args": c["function"]["arguments"]}
                    if c.get("id"):
                        call["id"] = c["id"]
                    part = {"functionCall": call}
                    if c.get("thought_signature") and not skip_signatures:
                        part["thoughtSignature"] = c["thought_signature"]
                    elif skip_signatures and i == 0:
                        part["thoughtSignature"] = "skip_thought_signature_validator"
                    elif unsigned and i == 0:
                        part["thoughtSignature"] = "skip_thought_signature_validator"
                    add("model", part)
            elif m["role"] == "tool":
                try:
                    result = json.loads(m["content"])
                except ValueError:
                    result = {"result": m["content"]}
                if not isinstance(result, dict):
                    result = {"result": result}
                add("user", {"functionResponse": {"name": m["tool_name"], "response": result}})
            else:
                add("user", {"text": m["content"]})
        if contents and contents[0]["role"] == "model":  # Pujan spoke first (inbound greeting)
            contents.insert(0, {"role": "user", "parts": [{"text": "(The call has connected.)"}]})
        return system, contents

    # Seconds to wait for the connection, and for Gemini's first words. On a live call a long
    # silence is worse than switching model, so these are short.
    CONNECT_TIMEOUT, FIRST_WORDS_TIMEOUT = 5, 12

    def _thinking_config(self, model: str) -> dict | None:
        """As little thinking as the model allows: thinking makes Gemini slow to start talking."""
        if not self.thinking or model in self.no_thinking:
            return None
        if "2.5" in model:  # Gemini 2.5 uses a token budget; 0 = off (Flash and Flash-Lite)
            return {"thinkingBudget": 0}
        return {"thinkingLevel": self.thinking.upper()}

    def _open(self, model: str, body: dict):
        """Send the request and wait for the first chunk. Returns (status, lines, first_line, error_text)."""
        cfg = self._thinking_config(model)
        gen = dict(body["generationConfig"])
        gen.pop("thinkingConfig", None)
        if cfg:
            gen["thinkingConfig"] = cfg
        # The key goes in ?key=, the same way as the models-list check that works with AQ. keys.
        r = self._http(model).post(f"{GEMINI_URL}/models/{model}:streamGenerateContent",
                          params={"alt": "sse", "key": self.key}, json={**body, "generationConfig": gen},
                          timeout=(self.CONNECT_TIMEOUT, self.FIRST_WORDS_TIMEOUT), stream=True)
        if r.status_code >= 400:
            return r.status_code, None, None, r.text
        r.encoding = "utf-8"
        lines = r.iter_lines(decode_unicode=True)
        first = next((l for l in lines if l and l.startswith("data:")), None)  # may time out
        return r.status_code, lines, first, ""

    def _race(self, body: dict):
        """Ask the main model. If it hasn't started answering within hedge_after seconds, say
        "one moment", also ask the next model, and use whichever starts first. Returns
        (model, status, lines, first_line, error) or None if neither worked (then the normal
        retry path below takes over)."""
        import queue
        import threading
        q, models = queue.Queue(), self.models[:2]

        def go(m):
            try:
                q.put((m,) + self._open(m, body))
            except Exception as e:  # noqa: BLE001  timeouts etc.: the other one may still win
                q.put((m, 0, None, None, str(e)))

        threading.Thread(target=go, args=(models[0],), daemon=True).start()
        running, hedged = 1, False
        end = time.time() + self.CONNECT_TIMEOUT + self.FIRST_WORDS_TIMEOUT + 1
        while running and time.time() < end:
            try:
                m, status, lines, first, err = q.get(timeout=self.hedge_after if not hedged else max(0.05, end - time.time()))
            except queue.Empty:
                if not hedged:
                    hedged, running = True, running + 1
                    print(f"  [{models[0]} slow to start, also asking {models[1]}]")
                    if self.on_wait:
                        self.on_wait()
                    threading.Thread(target=go, args=(models[1],), daemon=True).start()
                continue
            running -= 1
            if status and status < 400 and first:
                if m != models[0]:
                    print(f"  [{m} answered first]")
                return m, status, lines, first, err
        return None

    def _body(self, messages, skip_signatures=False) -> dict:
        system, contents = self._to_gemini(messages, skip_signatures)
        body = {"contents": contents, "tools": [{"functionDeclarations": self.declarations}],
                "generationConfig": {"temperature": 0.5, "maxOutputTokens": self.max_tokens}}
        if system:
            body["systemInstruction"] = system
        return body

    def _stream(self, messages):
        body = self._body(messages)

        waited, problems, opened, status, err = False, [], None, 0, ""
        start, offline, problem = time.time(), False, None
        raced = self._race(body) if self.hedge_after > 0 and len(self.models) > 1 else None
        if raced:
            opened, status, lines, first, err = raced
            waited = True
        for model in ([] if raced else list(self.models)):
            if time.time() - start > self.budget or offline:
                problems.append("gave up (time budget)" if not offline else "no internet?")
                break
            for attempt in range(2):  # each model: try, wait a moment, try once more
                try:
                    status, lines, first, err = self._open(model, body)
                    if status == 400 and "thinking" in err.lower() and model not in self.no_thinking:
                        print(f"  [{model} doesn't accept that thinking setting, retrying without it]")
                        self.no_thinking.add(model)
                        status, lines, first, err = self._open(model, body)
                    if status == 400 and "signature" in err.lower():
                        # a tool call signed by another Gemini model (after a switch): resend unsigned
                        print("  [Gemini refused an earlier tool-call signature, resending without]")
                        body = self._body(messages, skip_signatures=True)
                        status, lines, first, err = self._open(model, body)
                    problem = f"busy ({status})" if status in self.RETRY_CODES else None
                    if status == 404:  # model retired or not offered to this key: skip it for good
                        problem = "not available (404)"
                        self.models.remove(model)
                except (requests.Timeout, requests.ConnectionError) as e:
                    status, problem = 0, "too slow" if isinstance(e, requests.Timeout) or "timed out" in str(e) \
                        else "connection failed"
                    if problem == "connection failed" and attempt == 1:
                        offline = True  # twice can't connect at all: the internet is down, not one model
                if not problem:
                    break
                if status == 404 or problem == "too slow":
                    attempt = 1  # don't wait on the same model again: go straight to the next one
                problems.append(f"{model} {problem}")
                print(f"  [Gemini {model} {problem}, {'retrying' if attempt == 0 else 'trying next model'}]")
                if not waited and self.on_wait and status != 404:
                    self.on_wait()
                    waited = True
                if attempt == 0 and time.time() - start < self.budget:
                    time.sleep(1.0)
                else:
                    break
            if not problem:
                opened = model
                break
        if not opened and status == 404:
            raise RuntimeError(f"Gemini error 404: none of the models are available to this key ({'; '.join(problems)}). "
                               "Set GEMINI_MODEL in .env to one from:  python agent.py --check-keys")
        if not opened:
            raise RuntimeError(f"Gemini didn't answer ({'; '.join(problems)}). Check the internet connection, "
                               f"or set GEMINI_MODEL / GEMINI_FALLBACK_MODELS in .env.")
        if opened != self.model and not raced:  # a one-off race winner doesn't change the main model
            print(f"  [switched to {opened} for the rest of this call]")
            self.model = opened
            self.models.remove(opened)
            self.models.insert(0, opened)
        if status >= 400:
            hint = ""
            if status in (400, 401, 403) and "key" in err.lower():
                hint = "\nCheck GEMINI_API_KEY in .env: one line, the whole key from AI Studio."
            elif status == 404:
                hint = f"\nModel '{opened}' not found for this key. Set GEMINI_MODEL in .env (see README)."
            raise RuntimeError(f"Gemini error {status}: {err[:300]}{hint}")

        def all_lines():
            if first:
                yield first
            try:
                yield from lines
            except (requests.Timeout, requests.ConnectionError):
                raise RuntimeError("Gemini stopped in the middle of a reply (connection too slow).")

        used = {}
        for line in all_lines():
            if not line or not line.startswith("data:"):
                continue
            chunk = json.loads(line[5:])
            used = chunk.get("usageMetadata") or used  # running totals; the last chunk has the final count
            cand = (chunk.get("candidates") or [{}])[0]
            for part in (cand.get("content") or {}).get("parts", []):
                if part.get("thought"):          # a thinking summary, never spoken
                    continue
                if "functionCall" in part:
                    fc = part["functionCall"]
                    call = {"function": {"name": fc["name"], "arguments": fc.get("args") or {}}}
                    if fc.get("id"):
                        call["id"] = fc["id"]
                    if part.get("thoughtSignature"):
                        call["thought_signature"] = part["thoughtSignature"]
                    yield "", [call]
                elif part.get("text"):
                    yield part["text"], []
        self.usage["requests"] += 1
        self.usage["input_tokens"] += used.get("promptTokenCount", 0)
        self.usage["output_tokens"] += used.get("candidatesTokenCount", 0) + used.get("thoughtsTokenCount", 0)


class Backend:
    """One brain the router can use, with a simple "circuit breaker".

    After a failure the backend is skipped for `cooldown` seconds, so the next turns go
    straight to the backup instead of waiting for the broken one to time out again.
    When the cooldown is over it gets one fresh try."""

    def __init__(self, name: str, llm: BaseLLM, probe=None, cooldown: float = 30):
        self.name, self.llm, self.probe, self.cooldown = name, llm, probe, cooldown
        self.down_until, self.last_error, self.fails = 0.0, "", 0
        self.last_ok, self.last_latency = 0.0, None

    def available(self) -> bool:
        if time.time() < self.down_until:
            return False
        return self.probe() if self.probe else True

    def failed(self, error: str):
        self.fails += 1
        self.last_error = error
        # back off longer while it keeps failing: 30 s, 60 s, 120 s ... at most 5 minutes
        self.down_until = time.time() + min(self.cooldown * 2 ** (self.fails - 1), 300)

    def worked(self, latency: float):
        self.fails, self.down_until, self.last_error = 0, 0.0, ""
        self.last_ok, self.last_latency = time.time(), latency

    def status(self) -> dict:
        now = time.time()
        reachable = self.probe() if self.probe else True  # cached, so this is cheap
        return {"name": self.name, "up": now >= self.down_until and reachable,
                "retry_in_s": max(0, round(self.down_until - now)),
                "last_error": self.last_error or ("" if reachable else self.probe.reason),
                "first_words_s": round(self.last_latency, 2) if self.last_latency else None}


class OllamaProbe:
    """Is the laptop's Ollama reachable and does it have the model? Asked at most every 15 s.

    It only reads /api/tags (the list of installed models), which is instant and does not
    load anything into the GPU. A sleeping or switched-off laptop answers nothing within
    1.5 s, and that counts as down."""

    def __init__(self, url: str, model: str, every: float = 15):
        self.url, self.model, self.every = url.rstrip("/"), model, every
        self.checked, self.ok, self.reason = 0.0, False, "not checked yet"

    def __call__(self) -> bool:
        if time.time() - self.checked < self.every:
            return self.ok
        self.checked = time.time()
        try:
            names = [m.get("name", "") for m in
                     requests.get(f"{self.url}/api/tags", timeout=1.5).json().get("models", [])]
            want = self.model if ":" in self.model else self.model + ":latest"
            self.ok = want in names
            self.reason = "" if self.ok else f"model {self.model} not installed (ollama pull {self.model})"
        except (requests.RequestException, ValueError):
            self.ok, self.reason = False, "not reachable (laptop off or asleep, Ollama closed, or firewall)"
        return self.ok


class RouterLLM(BaseLLM):
    """Uses the best brain that is up right now, and switches by itself when one fails.

    Order (LLM_ORDER in .env, default "gemini,laptop"):
      gemini   Google Gemini with its own list of fallback models. Best Nepali, fastest.
      laptop   Ollama on the GPU laptop (OLLAMA_URL). Free and private, but a 4B model:
               weaker Nepali and simpler answers. Meant as a backup: a plain answer beats a dropped call.

    Per reply: try the first backend that is up. If it fails BEFORE saying anything, go to the
    next one at once, in the same turn, so the caller only hears "one moment". If it fails after
    it has started speaking, we can't take those words back, so the error goes to the agent,
    which asks the caller to repeat. A failed backend is skipped for a while (see Backend).
    """

    def __init__(self, tools, run_tool, backends: list[Backend]):
        super().__init__(tools, run_tool)
        self.backends = backends
        self.current = None
        self.max_tokens = 800
        self._on_wait, self._waited = None, False

    @property
    def on_wait(self):
        return self._on_wait

    @on_wait.setter
    def on_wait(self, fn):  # the "one moment" filler: pass it on to every backend that uses it
        self._on_wait = fn
        for b in self.backends:
            if hasattr(b.llm, "on_wait"):
                b.llm.on_wait = self._wait_once

    def _wait_once(self):
        """Say "one moment" at most once per reply, however many backends stumble."""
        if self._on_wait and not self._waited:
            self._waited = True
            self._on_wait()

    @property
    def usage(self) -> dict:
        """Tokens used, summed over every backend that served a request (laptop tokens cost nothing)."""
        total = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        for b in self.backends:
            for k in total:
                total[k] += getattr(b.llm, "usage", {}).get(k, 0)
        return total

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @max_tokens.setter
    def max_tokens(self, n: int):
        self._max_tokens = n
        for b in self.backends:
            b.llm.max_tokens = n

    def prewarm(self) -> None:
        for b in self.backends:
            b.llm.prewarm()

    def warm_up(self) -> None:
        for b in self.backends:
            up = b.available()
            extra = "" if up or not b.probe else f": {b.probe.reason}"
            print(f"  brain '{b.name}': {'ready' if up else 'DOWN'}{extra}")
            if up and isinstance(b.llm, GeminiLLM):
                b.llm.warm_up()
        print(f"Brain order: {' > '.join(b.name for b in self.backends)} (switches by itself if one fails).")

    def status(self) -> list[dict]:
        return [b.status() for b in self.backends]

    def _warm_in_background(self, b: Backend):
        """Load the laptop model into the GPU now, so it is ready if we need it in a moment."""
        import threading
        if isinstance(b.llm, OllamaLLM) and not getattr(b, "warming", False):
            b.warming = True
            threading.Thread(target=lambda: _quiet(b.llm.warm_up), daemon=True).start()

    def _stream(self, messages):
        candidates = [b for b in self.backends if b.available()]
        if not candidates:  # everything looks down: try them all anyway, best first
            candidates = list(self.backends)
        errors = []
        for i, b in enumerate(candidates):
            t0, said_something = time.time(), False
            if i + 1 < len(candidates):
                self._warm_in_background(candidates[i + 1])  # get the backup ready while we try this one
            try:
                gen = b.llm._stream(messages)
                for piece, calls in gen:
                    if not said_something and (piece or calls):
                        said_something = True
                        b.worked(time.time() - t0)
                        if self.current is not b:
                            if self.current is not None:
                                print(f"  [brain switched: {self.current.name} -> {b.name}]")
                            self.current = b
                    yield piece, calls
                if not said_something:
                    b.worked(time.time() - t0)
                return
            except Exception as e:  # noqa: BLE001  any failure: note it and move on
                b.failed(f"{e.__class__.__name__}: {str(e)[:200]}")
                print(f"  [brain '{b.name}' failed: {str(e)[:160]}]")
                if said_something:
                    raise RuntimeError(f"{b.name} stopped in the middle of a reply: {e}") from e
                errors.append(f"{b.name}: {str(e)[:120]}")
                if i + 1 < len(candidates):
                    self._wait_once()
        raise RuntimeError("No brain answered (" + "; ".join(errors) + ")")

    def chat(self, messages, on_sentence=None):
        self._waited = False
        return super().chat(messages, on_sentence)


def _quiet(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        print(f"  [laptop warm-up failed: {e}]")


def make_router(tools, run_tool, ctx: int = 6144, ollama_url: str = "", ollama_model: str = "") -> RouterLLM:
    """The brain the agent (and the website widget) should use: Gemini first, the laptop as backup."""
    order = [x.strip() for x in os.environ.get("LLM_ORDER", "gemini,laptop").split(",") if x.strip()]
    url = ollama_url or os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = ollama_model or os.environ.get("OLLAMA_MODEL", "qwen3:4b")
    backends = []
    for name in order:
        if name == "gemini":
            if not os.environ.get("GEMINI_API_KEY"):
                print("  (no GEMINI_API_KEY: Gemini left out of the router)")
                continue
            g = make_llm("gemini", tools, run_tool, "", "", ctx)
            if len(order) > 1:  # there's a backup, so don't spend long on Gemini's own retries:
                # on a call, 3.5 s of silence is already long; the laptop answers instead
                g.budget = float(os.environ.get("GEMINI_BUDGET", "3.5"))
            backends.append(Backend("gemini", g))
        elif name in ("laptop", "ollama"):
            probe = OllamaProbe(url, model)
            backends.append(Backend("laptop", OllamaLLM(tools, run_tool, model, url, ctx), probe))
        else:
            raise SystemExit(f"Unknown name '{name}' in LLM_ORDER (use gemini, laptop)")
    if not backends:
        raise SystemExit("No brain configured: set GEMINI_API_KEY and/or OLLAMA_URL in .env")
    return RouterLLM(tools, run_tool, backends)


def make_llm(kind: str, tools, run_tool, model: str, url: str, ctx: int):
    if kind == "auto":
        return make_router(tools, run_tool, ctx, url, model if model and "gemini" not in model else "")
    if kind == "ollama":
        return OllamaLLM(tools, run_tool, model or "qwen3:4b", url or "http://localhost:11434", ctx)
    if kind == "gemini":
        fallbacks = os.environ.get("GEMINI_FALLBACK_MODELS", "gemini-flash-latest,gemini-3.8-flash,gemini-3.5-flash")
        return GeminiLLM(tools, run_tool, model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                         os.environ.get("GEMINI_API_KEY", ""), os.environ.get("GEMINI_THINKING", "minimal"),
                         [m.strip() for m in fallbacks.split(",")])
    if kind == "openai":  # any other OpenAI-compatible provider
        return CloudLLM(tools, run_tool, model, url or os.environ.get("LLM_API_URL", ""),
                        os.environ.get("LLM_API_KEY", ""), reasoning="")
    raise SystemExit(f"unknown --llm {kind}")
