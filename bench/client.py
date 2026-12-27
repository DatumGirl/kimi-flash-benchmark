"""Minimal OpenRouter client (standard library only)."""
import json
import os
import time
import urllib.error
import urllib.request

BASE = "https://openrouter.ai/api/v1"
RETRY = {408, 409, 429, 500, 502, 503, 504, 529}


class APIError(Exception):
    """The request failed. Not a wrong answer: reported apart from accuracy."""


class OpenRouter:
    def __init__(self, effort="high", max_tokens=32000, timeout=900, tries=5):
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise SystemExit("Set OPENROUTER_API_KEY first (see README).")
        self.effort, self.max_tokens = effort, max_tokens
        self.timeout, self.tries = timeout, tries

    def _http(self, path, body=None):
        req = urllib.request.Request(
            BASE + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def catalog(self):
        return {m["id"]: m for m in self._http("/models")["data"]}

    def chat(self, model, messages, tools=None):
        """One completion. Temperature is never sent: Kimi K3.2 Flash fixes its sampling."""
        body = {"model": model["id"], "messages": messages, "max_tokens": self.max_tokens}
        if self.effort != "default":
            body["reasoning"] = {"effort": self.effort}
        if tools:
            body["tools"] = tools
        last = "unknown error"
        for attempt in range(self.tries):
            wait = min(60, 2 ** (attempt + 1))
            start = time.monotonic()
            try:
                data = self._http("/chat/completions", body)
                # OpenRouter can return an upstream failure inside an HTTP 200.
                choice = (data.get("choices") or [{}])[0]
                err = data.get("error") or choice.get("error")
                if not err and choice.get("message"):
                    return self._parse(model, data, choice, time.monotonic() - start)
                last = f"error in body: {err or 'no choices'}"
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
                if e.code not in RETRY:
                    raise APIError(last) from None
                after = e.headers.get("Retry-After") or ""
                if after.isdigit():
                    wait = min(120, int(after))
            except (OSError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            if attempt + 1 < self.tries:
                time.sleep(wait)
        raise APIError(last)

    @staticmethod
    def _parse(model, data, choice, seconds):
        u = data.get("usage") or {}
        tin, tout = u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
        cost = u.get("cost")
        if cost is None:
            cost = (tin * model["usd_in"] + tout * model["usd_out"]) / 1e6
        return {"message": choice["message"], "finish": choice.get("finish_reason"),
                "tokens_in": tin, "tokens_out": tout, "cost": float(cost),
                "seconds": seconds, "provider": data.get("provider")}


class Mock:
    """Offline stand-in that returns each task's known answer. Tests plumbing, not models."""

    def chat(self, model, messages, tools=None, task=None):
        msg = {"role": "assistant", "content": task.oracle}
        if tools and messages[-1]["role"] != "tool":
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function",
                 "function": {"name": n, "arguments": json.dumps(a)}}
                for i, (n, a) in enumerate(task.script)]}
            if not task.script:
                msg = {"role": "assistant", "content": "No action is allowed by policy."}
        return {"message": msg, "finish": "stop", "tokens_in": 100, "tokens_out": 100,
                "cost": 0.0, "seconds": 1.0, "provider": "mock"}
