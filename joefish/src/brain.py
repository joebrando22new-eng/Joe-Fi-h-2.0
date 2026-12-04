"""Optional vision-LLM tactical advisor via Venice AI (gracefully skipped if unconfigured)."""
import json
import os
import re
import httpx

SYSTEM = """You operate Golden Toad Jackpot. Four seats, ours is bottom-left. JSON only:
{"wager_level":int,"risk":"low|normal|aggressive","allow":[str],"priority":{str:float},
 "halt":bool,"note":str}
Fish print their value above them; trust printed values over class names.
Keep a 30-shot refill under 8% of balance. Drop a level after 3 flat minutes.
Raise only on a kill run. Near-zero priority when shots_est exceeds 6x value.
Ignore small_fish when a Vortex or Giant Point fish is on screen."""


def parse(t):
    m = re.search(r"\{.*\}", t or "", re.S)
    return json.loads(m.group(0)) if m else {}


class Brain:
    def __init__(self, cfg, notes="./notes.jsonl"):
        self.cfg = cfg
        if os.path.exists(notes):
            with open(notes, encoding="utf-8") as f:
                self.prior = [
                    json.loads(l)["note"] for l in f if l.strip()
                ][-12:]
        else:
            self.prior = []

    @staticmethod
    def configured():
        return bool(os.environ.get("VENICE_API_KEY") and os.environ.get("VENICE_MODEL"))

    async def decide(self, jpeg_b64, metrics, values):
        if not self.configured():
            return {}
        msgs = [{"role": "system", "content": SYSTEM}]
        if self.prior:
            msgs.append(
                {
                    "role": "user",
                    "content": "Notes:\n" + "\n".join(f"- {n}" for n in self.prior),
                }
            )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"State: {json.dumps(metrics)}\nValues: {json.dumps(values)}",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"},
                    },
                ],
            }
        )
        async with httpx.AsyncClient(timeout=12) as c:
            r = await c.post(
                "https://api.venice.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['VENICE_API_KEY']}"},
                json={
                    "model": os.environ["VENICE_MODEL"],
                    "messages": msgs,
                    "temperature": 0.2,
                },
            )
            r.raise_for_status()
        return parse(r.json()["choices"][0]["message"]["content"])
