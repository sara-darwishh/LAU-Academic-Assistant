"""Count and limit the requests that are really sent to the LLM provider.

Our own code and LangChain count differently, and a framework can retry a request without
telling us. So this counts one level lower, where every request leaves the program. It reads
the provider's own token numbers, and refuses to send anything after the limit.
"""
import importlib
from urllib.parse import urlsplit


class RunStopped(BaseException):
    """Not an Exception on purpose: retry code catches those, and would try again."""


def tokens_in(body):
    """(input, output) from either of Gemini's two formats. Output includes thinking tokens."""
    if not isinstance(body, dict):
        return 0, 0
    openai, google = body.get("usage") or {}, body.get("usageMetadata") or {}
    sent = openai.get("prompt_tokens") or google.get("promptTokenCount") or 0
    written = openai.get("completion_tokens") or google.get("candidatesTokenCount") or 0
    total = openai.get("total_tokens") or google.get("totalTokenCount") or 0
    return sent, max(written, total - sent)


class RequestMeter:
    """with RequestMeter(url, limit) as meter: ...   Only requests to that host count."""

    def __init__(self, base_url, limit):
        if limit < 1:
            raise ValueError("The limit must be at least 1.")
        self.host, self.limit = urlsplit(base_url).hostname, limit
        self.log, self.originals = [], []

    def __enter__(self):
        for name in ("httpx", "httpx2"):  # the libraries that OpenAI's and Google's clients use
            try:
                client = importlib.import_module(name).Client
            except ImportError:
                continue
            self.originals.append((client, client.send))
            client.send = self._counted(client.send)
        return self

    def __exit__(self, *error):
        for client, send in self.originals:
            client.send = send
        self.originals = []

    def _counted(self, original):
        def send(client, request, **options):
            if request.url.host != self.host:
                return original(client, request, **options)
            if len(self.log) >= self.limit:
                raise RunStopped(f"the limit of {self.limit} requests was reached")
            # The address may contain the key, so only its last part is kept.
            entry = {"call": request.url.path.rsplit("/", 1)[-1], "status": "no reply",
                     "input_tokens": 0, "output_tokens": 0}
            self.log.append(entry)
            response = original(client, request, **options)
            entry["status"] = response.status_code
            try:
                response.read()
                entry["input_tokens"], entry["output_tokens"] = tokens_in(response.json())
            except ValueError:
                pass  # an error page without numbers
            return response
        return send

    def report(self):
        sent, written = (sum(e[k] for e in self.log) for k in ("input_tokens", "output_tokens"))
        return {"requests": len(self.log), "limit": self.limit,
                "failed_requests": sum(e["status"] != 200 for e in self.log),
                "input_tokens": sent, "output_tokens": written, "total_tokens": sent + written,
                "log": self.log}
