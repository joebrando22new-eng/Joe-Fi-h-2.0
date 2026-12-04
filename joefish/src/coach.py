"""Periodic visual montage coach with bounded patches and automatic performance reversion."""
import base64
import json
import os
import time
import cv2
import httpx
import numpy as np

SYSTEM = """Review an operator on Golden Toad Jackpot. JSON only:
{"verdict":"ok|drifting|wasting|stalled","issues":[{"severity":1-3,"observation":str,
 "action":str}],"patch":{"hysteresis":float?,"still_px":int?,"reaction_ms":int?,
 "drop":[str]?,"priority":{str:float}?},"note":str}
Patch sparingly; omit uncertain keys."""

CLAMP = {"hysteresis": (0.05, 0.45), "still_px": (2, 20), "reaction_ms": (40, 220)}


class Coach:
    def __init__(self, cfg, values, path="./notes.jsonl"):
        self.cfg, self.values, self.path = cfg["coach"], values, path
        self.last_run, self.pending = 0.0, None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.notes = [
                    json.loads(l)["note"] for l in f if l.strip()
                ][-10:]
        else:
            self.notes = []

    def due(self, now):
        return now - self.last_run >= self.cfg["every_s"]

    def _metric(self, m):
        return (m["balance_delta"] / max(m["shots"], 1)) * 1000

    def settle(self, m, params=None):
        if not self.pending:
            return
        if self._metric(m) < self.pending["before"] * 0.98:
            reverted = self._apply(self.pending["revert"])
            if params is not None:
                params.update(reverted)
            self._write({"note": f"reverted {list(self.pending['patch'])}"})
        self.pending = None

    def _apply(self, patch):
        return {
            k: type(lo)(max(lo, min(hi, patch[k])))
            for k, (lo, hi) in CLAMP.items()
            if patch.get(k) is not None
        }

    def _write(self, rec):
        rec["t"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if rec.get("note"):
            self.notes = (self.notes + [rec["note"]])[-10:]

    @staticmethod
    def montage(frames):
        cells = [cv2.resize(f, (320, 180)) for _, f in frames] or [
            np.zeros((180, 320, 3), np.uint8)
        ]
        while len(cells) < 8:
            cells.append(np.zeros_like(cells[0]))
        return np.vstack([np.hstack(cells[i : i + 4]) for i in (0, 4)])

    async def review(self, frames, metrics, params):
        now = time.monotonic()
        if not self.due(now) or not frames:
            return params
        self.last_run = now
        self.settle(metrics, params)
        if not (os.environ.get("VENICE_API_KEY") and os.environ.get("VENICE_MODEL")):
            return params
        _, buf = cv2.imencode(".jpg", self.montage(frames), [cv2.IMWRITE_JPEG_QUALITY, 78])
        msgs = [{"role": "system", "content": SYSTEM}]
        if self.notes:
            msgs.append({"role": "user", "content": "Prior:\n" + "\n".join(self.notes)})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Metrics: {json.dumps(metrics)}"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(buf).decode()
                        },
                    },
                ],
            }
        )
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.post(
                    "https://api.venice.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {os.environ['VENICE_API_KEY']}"},
                    json={
                        "model": os.environ["VENICE_MODEL"],
                        "messages": msgs,
                        "temperature": 0.15,
                    },
                )
                r.raise_for_status()
            body = r.json()["choices"][0]["message"]["content"]
            d = json.loads(body[body.find("{") : body.rfind("}") + 1])
        except Exception as e:
            print("coach:", e)
            return params
        patch = self._apply(d.get("patch", {}))
        self.pending = {
            "patch": patch,
            "revert": {k: params[k] for k in patch},
            "before": self._metric(metrics),
        }
        params.update(patch)
        for c in d.get("patch", {}).get("drop", []):
            if c in params["allow"] and len(params["allow"]) > 1:
                params["allow"].remove(c)
        params["priority"].update(d.get("patch", {}).get("priority", {}))
        self._write({"note": d.get("note", ""), "patch": patch, "verdict": d.get("verdict")})
        return params
