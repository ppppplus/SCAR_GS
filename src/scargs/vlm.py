"""Gemini visual verification. Credentials never enter configs, request URLs, logs, or checkpoints."""

import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import time
import urllib.request
import urllib.error
from PIL import Image
import numpy as np

PROMPT = (
    "The first image is a reconstructed BEFORE state rendered at exactly the same camera as "
    "the second observed AFTER image. Identify articulated parts that changed state (doors, "
    "drawers, lids). Ignore rendering holes, exposure, texture and static walls. "
    'Return JSON only: {"changes": [{"description": "short English noun phrase naming the moving part", '
    '"motion": "rotate or translate or uncertain", "confidence": 0.0}]}. '
    "Return an empty changes list when no physical motion is supported. Do not invent objects."
)


OBJECT_PROMPT = (
    "Compare the reconstructed BEFORE image and observed AFTER image at the same camera. "
    "Name the physical OBJECTS whose articulated state changed, for example refrigerator, oven or cabinet. "
    "Describe the affected whole object with distinguishing appearance/location when needed. "
    "Ignore reconstruction blur, holes, exposure changes, static walls and previously hidden surfaces. "
    "Your role is only to verify which object changed state. Do not segment moving surfaces, "
    "do not infer joint types, axes, angles or displacement. Do not list individual panels/handles "
    "of one object as separate objects. Return JSON only: "
    '{"changes": [{"description": "short English object description", "confidence": 0.0}]}. '
    "If no object state change is supported, return an empty changes list."
)


def read_api_key():
    names = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "Gemini_API")
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    # Read only the authorized literal export; never execute/source an arbitrary shell profile.
    path = Path(os.environ.get("SCARGS_GEMINI_ENV_FILE", str(Path.home() / ".bashrc"))).expanduser()
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            match = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
            if match and match.group(1) in names:
                value = line.split("=", 1)[1].strip()
                try:
                    tokens = shlex.split(value, comments=True)
                except ValueError:
                    continue
                if len(tokens) == 1 and tokens[0] and "$" not in tokens[0] and "`" not in tokens[0]:
                    return tokens[0]
    raise RuntimeError("Gemini credential missing: export GOOGLE_API_KEY (never put a key in YAML).")


def image_bytes(image):
    if isinstance(image, np.ndarray):
        image = (
            Image.fromarray(np.uint8(np.clip(image, 0, 1) * 255))
            if image.dtype != np.uint8
            else Image.fromarray(image)
        )
    image = image.convert("RGB").copy()
    image.thumbnail((1024, 1024))
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=90)
    return stream.getvalue()


class GeminiVerifier:
    def __init__(self, model="gemini-2.5-flash", cache_dir=None):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
            raise ValueError("Invalid Gemini model ID")
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def verify(self, before, after):
        return self._verify([before, after], PROMPT)

    def verify_objects(self, before, after):
        result = self._verify([before, after], OBJECT_PROMPT)
        return {"changes": [{"description": c["description"], "confidence": c["confidence"]}
                            for c in result["changes"]]}

    def verify_regions(self, before, after, ids0, ids1):
        from .region_visuals import REGION_PROMPT, numbered_regions

        marked0, allowed0 = numbered_regions(before, ids0)
        marked1, allowed1 = numbered_regions(after, ids1)
        prompt = REGION_PROMPT + f" BEFORE IDs: {allowed0}. AFTER IDs: {allowed1}."
        return self._verify([before, after, marked0, marked1], prompt, (allowed0, allowed1))

    def _verify(self, images, prompt, allowed_ids=None):
        blobs = [image_bytes(im) for im in images]
        fingerprint = hashlib.sha256(self.model.encode() + prompt.encode() + b"".join(blobs)).hexdigest()
        path = self.cache_dir / f"{fingerprint}.json" if self.cache_dir else None
        if path and path.exists():
            return json.loads(path.read_text())["result"]
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                    + [
                        {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}}
                        for b in blobs
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        key = read_api_key()
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            method="POST",
        )
        response = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=45) as handle:
                    response = json.load(handle)
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                if status not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise RuntimeError(
                        f"Gemini verification failed (HTTP {status}); credentials and response body withheld."
                    ) from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise RuntimeError(
                        "Gemini request timed out or network unavailable; no semantic fallback used."
                    ) from None
            time.sleep(2**attempt)
        validation_stage = "response envelope"
        try:
            text = "".join(p.get("text", "") for p in response["candidates"][0]["content"]["parts"])
            text = text.replace(key, "[REDACTED]")
            validation_stage = "JSON parsing"
            result = json.loads(text)
            if not isinstance(result.get("changes"), list):
                raise ValueError()
            validation_stage = "change fields"
            clean = []
            for change in result["changes"]:
                clean.append(
                    {
                        "description": str(change["description"])[:300],
                        "motion": str(change.get("motion", "uncertain"))[:30],
                        "confidence": float(np.clip(float(change["confidence"]), 0, 1)),
                    }
                )
            rejected = []
            if allowed_ids is not None:
                accepted = []
                for original, change in zip(result["changes"], clean):
                    reason = None
                    for field, allowed in zip(("before_ids", "after_ids"), allowed_ids):
                        values = original.get(field)
                        if not isinstance(values, list) or not values:
                            reason = f"{field}: missing or empty ID list"
                            break
                        if any(type(v) is not int for v in values):
                            reason = f"{field}: non-integer IDs"
                            break
                        if any(v not in allowed for v in values):
                            reason = f"{field}: IDs absent from provided regions"
                            break
                        change[field] = sorted(set(values))
                    if change["motion"] not in {"rotate", "translate", "uncertain"}:
                        reason = "invalid motion type"
                    if reason is not None:
                        rejected.append({"description": change["description"], "reason": reason})
                    else:
                        accepted.append(change)
                clean = accepted
            result = {"changes": clean}
            if rejected:
                # Invalid objects are explicit abstentions; never map guessed IDs to geometry.
                result["rejected_changes"] = rejected
        except (KeyError, ValueError, TypeError, IndexError):
            raise RuntimeError(
                f"Gemini returned an invalid structured response ({validation_stage}); verification was not accepted."
            ) from None
        if path:
            # Only an allowlist is persisted; no headers, credentials or request objects.
            record = {"model": self.model, "prompt": prompt, "input_sha256": fingerprint, "result": result}
            path.write_text(json.dumps(record, indent=2))
            for i, b in enumerate(blobs):
                path.with_name(f"{fingerprint}_{i}.jpg").write_bytes(b)
        return result
