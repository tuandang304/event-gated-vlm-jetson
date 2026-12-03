"""Pluggable local VLM backends. A backend turns JPEG bytes + prompt into raw model text.
All talk to localhost only. Add a backend = subclass Backend and register in BACKENDS."""
import base64
import hashlib
import json
import re
import time
import urllib.request

import cv2
import numpy as np


def _post(url, body, timeout, retries=2):
    """POST JSON; retries transient failures (timeouts, resets, 5xx) twice, then raises."""
    import http.client
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            if k == retries:
                raise
            print(f"VLM request failed ({e!r}); retry {k + 1}", flush=True)
            time.sleep(5 * (k + 1))


class Backend:
    def __init__(self, c):
        self.c = c

    def generate(self, jpegs, prompt):
        raise NotImplementedError


SCHEMA = {"type": "object", "required": ["objects", "action", "description", "confidence"], "properties": {
    "objects": {"type": "array", "maxItems": 5, "items": {"type": "string"}}, "action": {"type": "string", "maxLength": 30},
    "description": {"type": "string", "maxLength": 160}, "confidence": {"type": "number"}}}


class LlamaCpp(Backend):
    """llama.cpp `llama-server -m model.gguf --mmproj mmproj.gguf` (OpenAI-compatible route)."""

    def generate(self, jpegs, prompt):
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(j).decode()}}
                   for j in jpegs] + [{"type": "text", "text": prompt}]
        r = _post(self.c["url"] + "/v1/chat/completions",
                  {"messages": [{"role": "user", "content": content}], "max_tokens": self.c["max_tokens"],
                   "temperature": self.c["temperature"],
                   # grammar-constrained decoding: small VLMs otherwise ignore the JSON instruction
                   "response_format": {"type": "json_schema", "json_schema": {"name": "event", "schema": SCHEMA}}},
                  self.c["timeout_s"])
        return r["choices"][0]["message"]["content"]


class Ollama(Backend):
    def generate(self, jpegs, prompt):
        r = _post(self.c["url"] + "/api/chat",
                  {"model": self.c["model"], "stream": False,
                   "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(j).decode() for j in jpegs]}],
                   "options": {"temperature": self.c["temperature"], "num_predict": self.c["max_tokens"]}},
                  self.c["timeout_s"])
        return r["message"]["content"]


class Mock(Backend):
    """Pipeline-test stand-in, NOT a VLM: reports 'moving object' if saturated-colour pixels
    are present (the synthetic videos draw coloured boxes on grey)."""

    def generate(self, jpegs, prompt):
        time.sleep(self.c["mock_latency_s"])
        hsv = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpegs[0], np.uint8), 1), cv2.COLOR_BGR2HSV)
        on = (hsv[..., 1] > 120).mean() > 0.002
        return json.dumps({"objects": ["box"] if on else [], "action": "moving" if on else "none",
                           "description": "a box moves" if on else "static scene", "confidence": 0.9})


BACKENDS = {"llamacpp": LlamaCpp, "ollama": Ollama, "mock": Mock, "none": Backend}  # none: detector-only, never called


def parse_record(text):
    """First {...} in the text -> validated dict, or None. Caller records parse failures."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        return {"objects": [str(o) for o in d.get("objects", [])], "action": str(d["action"]),
                "description": str(d.get("description", "")), "confidence": float(d["confidence"])}
    except (AttributeError, KeyError, ValueError, TypeError):
        return None


class VLM:
    """describe(frames, t) -> (record, latency_s). Optional on-disk cache (sweeps only: it
    replays the original latency, so energy/latency from cached runs are not measurements)."""

    def __init__(self, c, cache_path=None):
        self.c, self.b = c, BACKENDS[c["backend"]](c)
        self.cache_path, self.cache = cache_path, {}
        if cache_path:
            try:
                for line in open(cache_path):
                    try:
                        k, v = json.loads(line)
                    except ValueError:  # a line cut by a crash: ignore it, the call is simply repeated
                        continue
                    self.cache[k] = v
            except FileNotFoundError:
                pass

    def _jpeg(self, frame):
        w = self.c["image_width"]
        if frame.shape[1] > w:
            frame = cv2.resize(frame, (w, round(frame.shape[0] * w / frame.shape[1])))
        return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.c["jpeg_quality"]])[1].tobytes()

    def describe(self, frames, t):
        jpegs = [self._jpeg(f) for f in frames]
        key = hashlib.sha1(b"".join(jpegs) + self.c["prompt"].encode() + self.c["backend"].encode()).hexdigest()
        if key in self.cache:
            text, lat = self.cache[key]
        else:
            t0 = time.perf_counter()
            text = self.b.generate(jpegs, self.c["prompt"])
            lat = time.perf_counter() - t0
            if self.cache_path:
                self.cache[key] = [text, lat]
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps([key, [text, lat]]) + "\n")
        rec = parse_record(text)
        if rec is None:  # unparsable output counts as "no event" and is flagged, never dropped
            rec = {"objects": [], "action": "none", "description": text[:200], "confidence": 0.0, "parse_error": True}
        rec["timestamp"] = t
        return rec, lat
