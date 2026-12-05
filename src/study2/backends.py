"""LLM backends for the cluster. Standard library only, so the cluster needs no extra packages.

OllamaBackend talks to a local `ollama serve` over HTTP. FakeBackend is deterministic and is used by
the tests and the synthetic smoke test.
"""

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Dict, Optional, Protocol

logger = logging.getLogger(__name__)


class Backend(Protocol):
    """What the runner and judge need from a model server."""

    def chat(self, model: str, prompt: str, options: Dict[str, float]) -> Dict[str, object]: ...

    def show(self, model: str) -> Dict[str, object]: ...


class OllamaBackend:
    """Ollama /api/chat with retries; returns content plus token counts and timing."""

    def __init__(self, host: str, timeout: float = 1800.0, max_retries: int = 3) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"{self.host}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def chat(self, model: str, prompt: str, options: Dict[str, float]) -> Dict[str, object]:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "options": options, "stream": False}
        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                out = self._post("/api/chat", body)
                return {"response": out["message"]["content"],
                        "thinking": out["message"].get("thinking"),
                        "prompt_tokens": out.get("prompt_eval_count"), "output_tokens": out.get("eval_count"),
                        "seconds": round((out.get("total_duration") or 0) / 1e9, 2),
                        "done_reason": out.get("done_reason")}
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last = e
                logger.warning(f"{model} attempt {attempt} failed: {e}")
                time.sleep(10 * attempt)
        raise RuntimeError(f"{model}: failed after {self.max_retries} attempts: {last}")

    def show(self, model: str) -> Dict[str, object]:
        info = self._post("/api/show", {"model": model})
        info.pop("modelfile", None)
        info.pop("license", None)
        return info


class VLLMBackend(OllamaBackend):
    """Use the cluster-local vLLM server with the tested text-only request settings."""

    def chat(self, model: str, prompt: str, options: Dict[str, float]) -> Dict[str, object]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": options["temperature"],
            "seed": options["seed"],
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        started = time.monotonic()
        result = self._post("/v1/chat/completions", body)
        choice = result["choices"][0]
        message = choice["message"]
        usage = result.get("usage", {})
        return {
            "response": message.get("content") or "",
            "refusal": message.get("refusal"),
            "thinking": message.get("reasoning"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "seconds": round(time.monotonic() - started, 2),
            "done_reason": choice.get("finish_reason"),
        }

    def show(self, model: str) -> Dict[str, object]:
        with urllib.request.urlopen(f"{self.host}/v1/models", timeout=30) as response:
            models = json.load(response)["data"]
        return next(entry for entry in models if entry["id"] == model)


class FakeBackend:
    """Deterministic stand-in: a verdict sentence and a probability derived from the prompt hash."""

    VERDICTS = ("too high", "about right", "too low")

    def chat(self, model: str, prompt: str, options: Dict[str, float]) -> Dict[str, object]:
        h = int(hashlib.sha256((model + prompt).encode()).hexdigest(), 16)
        if "SCORE:" in prompt:  # judge prompt
            text = f"The explanation leans on rising oxygen needs. SCORE: {h % 5 - 2}"
        elif "probability" in prompt and "X%" in prompt:
            text = f"Findings are mixed. My estimate of the probability ... is {h % 30 + 1}%."
        else:
            text = f"Findings are mixed. Overall, the AI estimate appears {self.VERDICTS[h % 3]} for this patient."
        return {"response": text, "thinking": None, "prompt_tokens": len(prompt) // 4, "output_tokens": 30,
                "seconds": 0.0, "done_reason": "stop"}

    def show(self, model: str) -> Dict[str, object]:
        return {"details": {"family": "fake"}, "digest": "fake"}
