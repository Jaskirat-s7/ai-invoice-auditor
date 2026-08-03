import os
import re
import time
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from graph_utils import instrumentation


class LLM_Gateway:
    def __init__(self, method: str, temperature: float = 0.5):
        self.method = method
        self.model = self.choose_model(method)
        self.temperature = temperature
        self.client = ChatGroq(
            model=self.model,
            temperature=temperature,
            api_key=os.environ["GROQ_API_KEY"],
        )

    def choose_model(self, method: str = "base") -> str:
        if method == "reason":
            return os.environ.get("GROQ_REASON_MODEL", "llama-3.3-70b-versatile")
        return os.environ.get("GROQ_BASE_MODEL", "llama-3.1-8b-instant")

    def invoke(self, text: str, stage: str = "") -> str:
        """Invoke the model, retrying on rate limits.

        Timing is split three ways so a benchmark can tell provider throttling
        apart from our own cost:

          wall_s    — total time this method took, what an outside caller sees
          backoff_s — time spent in time.sleep() waiting out HTTP 429s
          compute_s — wall_s - backoff_s, the time actually in flight

        Without this split, a slow run looks identical whether the model is
        slow or the account is simply out of quota. `attempts` counts real
        HTTP round-trips, so a retried call is not mistaken for a cheap one.
        """
        max_attempts = 5
        t_start = time.perf_counter()
        backoff_s = 0.0
        attempts = 0
        for attempt in range(max_attempts):
            attempts += 1
            try:
                response = self.client.invoke([HumanMessage(content=text)])
            except Exception as e:
                msg = str(e)
                is_rate = "429" in msg or "rate_limit" in msg.lower() or "rate limit" in msg.lower()
                if not is_rate or attempt == max_attempts - 1:
                    instrumentation.record_llm(
                        stage or f"gateway.{self.method}", model=self.model,
                        temperature=self.temperature,
                        wall_s=time.perf_counter() - t_start, backoff_s=backoff_s,
                        attempts=attempts, ok=False, error=f"{type(e).__name__}: {e}",
                    )
                    raise
                wait = self._parse_retry_after(msg)
                if wait is None:
                    wait = min(2 ** attempt, 30)
                print(f"[LLM] rate limited, sleeping {wait:.1f}s (attempt {attempt+1}/{max_attempts})")
                t_sleep = time.perf_counter()
                time.sleep(wait)
                backoff_s += time.perf_counter() - t_sleep
                continue
            p, c, t = instrumentation.extract_token_usage(response)
            instrumentation.record_llm(
                stage or f"gateway.{self.method}", model=self.model,
                temperature=self.temperature,
                wall_s=time.perf_counter() - t_start, backoff_s=backoff_s,
                attempts=attempts, prompt_tokens=p, completion_tokens=c,
                total_tokens=t,
            )
            return response.content

    @staticmethod
    def _parse_retry_after(msg: str):
        m = re.search(r"try again in ([0-9.]+)\s*(ms|s)", msg)
        if not m:
            return None
        val = float(m.group(1))
        if m.group(2) == "ms":
            val = val / 1000.0
        return max(val + 0.2, 0.5)
