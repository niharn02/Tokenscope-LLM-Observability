"""
Optional offline layer in front of a model call. Nothing here is automatic:
your app calls guard.ask(). Cached answers stay in memory only.
"""
import json
import math
import re
import urllib.request

from tokenscope import compact

GREETING = re.compile(
    r"\s*(hi|hii+|hello|hey|good (morning|afternoon|evening))( there)?[\s!.,]*",
    re.I)
NEGATIONS = {"not", "no", "never", "without", "except"}


def ollama_embed(text, model="nomic-embed-text"):
    """Embedding from a local Ollama server."""
    request = urllib.request.Request(
        "http://localhost:11434/api/embed",
        json.dumps({"model": model, "input": text}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["embeddings"][0]


def _similarity(a, b):
    size = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


def _words(text):
    return re.findall(r"\w+", text.lower())


def _must_match(words):
    """Numbers and negations change the answer even in similar wording."""
    return ({w for w in words if any(c.isdigit() for c in w)},
            NEGATIONS.intersection(words))


class Guard:
    def __init__(self, llm, domain_examples=(), embed=None, max_words=120,
                 answer_format="short bullet points",
                 greeting="Hello! How can I help?",
                 similar=0.92, in_domain=0.55, semantic_cache=False,
                 reject_out_of_domain=False, model=""):
        """llm(prompt, max_tokens) -> answer text."""
        self.llm, self.embed = llm, embed
        self.max_words, self.answer_format = max_words, answer_format
        self.greeting, self.similar, self.in_domain = greeting, similar, in_domain
        self.semantic_cache, self.model = semantic_cache, model
        self.domain = ([embed(d) for d in domain_examples]
                       if embed and reject_out_of_domain else [])
        self.cache = []  # (key, words, vector, answer)
        self.stats = {"greeting": 0, "cache": 0, "out_of_domain": 0, "llm": 0}
        self._published = dict(self.stats)

    def publish(self, server_url, api_key):
        """Send new route counts (numbers only) to the tracker."""
        current = dict(self.stats)
        new = {k: current[k] - self._published[k] for k in current}
        request = urllib.request.Request(
            server_url.rstrip("/") + "/v1/guard/stats",
            json.dumps(new).encode(),
            {"Content-Type": "application/json",
             "Authorization": f"Bearer {api_key}"})
        urllib.request.urlopen(request, timeout=5).close()
        self._published = current

    def _done(self, source, answer, note=None):
        self.stats[source] += 1
        return {"answer": answer, "source": source, "note": note}

    def ask(self, question, context="", *, scope):
        """scope: who may share answers, such as a tenant and session id."""
        if not scope:
            raise ValueError("scope is required")
        if GREETING.fullmatch(question):
            return self._done("greeting", self.greeting)

        if not isinstance(context, str):
            context = compact(context)
        words = _words(question)
        vector = None
        if self.embed and (self.semantic_cache or self.domain):
            try:
                vector = self.embed(question)
            except Exception:
                pass  # embedder unavailable: fall through to the model
        key = (scope, context, self.model, self.max_words, self.answer_format)

        for old_key, old_words, old_vector, answer in self.cache:
            if old_key != key:
                continue
            if words == old_words or (
                    self.semantic_cache and vector and old_vector and _must_match(words) == _must_match(old_words)
                    and _similarity(vector, old_vector) >= self.similar):
                return self._done("cache", answer,
                                  "Repeated question: served from cache.")

        # Without an embedder we cannot judge the domain, so we never reject.
        if self.domain and vector and max(
                _similarity(vector, d) for d in self.domain) < self.in_domain:
            return self._done("out_of_domain",
                              "Sorry, that question is out of domain.")

        prompt = (f"Answer as {self.answer_format}, at most "
                  f"{self.max_words} words.\n"
                  + (f"Context:\n{context}\n" if context else "")
                  + f"Question: {question}")
        # Generous cap: the word limit shapes the answer, this stops runaways.
        answer = self.llm(prompt, self.max_words * 3)
        self.cache.append((key, words, vector, answer))
        del self.cache[:-500]
        return self._done("llm", answer)
