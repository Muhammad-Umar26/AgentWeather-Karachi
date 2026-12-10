"""LLM access with fallbacks. Every attempt is recorded (the agent call log; non-"ok" rows are the
failure log). Chain: each Groq model with retries, then a fixed template that cannot fail."""
import os
import time
import uuid
import pandas as pd
import requests
from agentweather.config import GROQ_MODELS

URL = "https://api.groq.com/openai/v1/chat/completions"
ATTEMPTS = 3          # per model
TIMEOUT_S = 40


class LLMError(Exception):
    def __init__(self, message, retryable=True, wait=None):
        super().__init__(message)
        self.retryable, self.wait = retryable, wait


class LLM:
    def __init__(self, run_id, api_key=None, models=GROQ_MODELS, post=requests.post, sleep=time.sleep):
        self.run_id, self.models, self.post, self.sleep = run_id, models, post, sleep
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        self.calls = []

    def _log(self, agent, provider, model, prompt, response, started, status, error=""):
        self.calls.append({
            "call_id": uuid.uuid4().hex, "run_id": self.run_id,
            "timestamp": pd.Timestamp.now(tz="UTC"), "agent": agent, "provider": provider, "model": model,
            "prompt": prompt, "response_text": response, "status": status, "error": error,
            "latency_ms": float((time.monotonic() - started) * 1000)})

    def _request(self, model, system, user, as_json):
        body = {"model": model, "temperature": 0.4, "max_completion_tokens": 3000,
                "reasoning_effort": "low",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if as_json:
            body["response_format"] = {"type": "json_object"}
        try:
            r = self.post(URL, json=body, timeout=TIMEOUT_S,
                          headers={"Authorization": f"Bearer {self.api_key}"})
        except requests.RequestException as e:
            raise LLMError(type(e).__name__) from None
        if r.status_code != 200:
            retry_after = r.headers.get("retry-after")
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}",
                           retryable=r.status_code == 429 or r.status_code >= 500,
                           wait=float(retry_after) if retry_after else None)
        try:
            return r.json()["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError) as e:
            raise LLMError(f"unexpected response: {type(e).__name__}") from None

    def complete(self, agent, system, user, template, parse=str.strip, as_json=False):
        """Returns (parse(response), generated_by). `parse` raises ValueError to reject an answer;
        `template` is the ready-made result used when every model fails."""
        prompt = f"{system}\n\n{user}"
        if not self.api_key:
            self._log(agent, "groq", "", prompt, "", time.monotonic(), "error", "GROQ_API_KEY is not set")
        else:
            for model in self.models:
                for attempt in range(1, ATTEMPTS + 1):
                    started, text = time.monotonic(), ""
                    try:
                        text = self._request(model, system, user, as_json)
                        result = parse(text)
                        if not result:
                            raise ValueError("empty answer")
                        self._log(agent, "groq", model, prompt, text, started, "ok")
                        return result, model
                    except (LLMError, ValueError) as e:
                        self._log(agent, "groq", model, prompt, text, started, "error", str(e)[:300])
                        if not getattr(e, "retryable", True):
                            break
                        if attempt < ATTEMPTS:
                            self.sleep(min(getattr(e, "wait", None) or 2 ** attempt, 30))
        self._log(agent, "template", "template", prompt, str(template), time.monotonic(), "fallback",
                  "all LLM attempts failed")
        return template, "template"
