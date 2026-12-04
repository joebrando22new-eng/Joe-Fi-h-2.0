"""Synthetic input controller wrapping an Adapter with tremor and pacing."""
import asyncio

KEYS = {
    **{
        str(d): {"key": str(d), "code": f"Digit{d}", "windowsVirtualKeyCode": 48 + d}
        for d in range(1, 10)
    },
    "+": {"key": "+", "code": "Equal", "windowsVirtualKeyCode": 187},
    "-": {"key": "-", "code": "Minus", "windowsVirtualKeyCode": 189},
}


class Controls:
    def __init__(self, adapter, cfg, tremor):
        self.a, self.cfg, self.tremor = adapter, cfg, tremor
        self.firing, self.last = False, (0.0, 0.0)

    async def aim(self, x, y, still_px=None):
        thresh = self.cfg["still_px"] if still_px is None else still_px
        if abs(x - self.last[0]) < thresh and abs(y - self.last[1]) < thresh:
            return
        ox, oy = self.tremor.offset()
        self.last = (x, y)
        await self.a.move(x + ox, y + oy, held=self.firing)

    async def fire_on(self):
        if not self.firing:
            await self.a.press(*self.last)
            self.firing = True

    async def fire_off(self):
        if self.firing:
            await self.a.release(*self.last)
            self.firing = False

    async def tap(self, key):
        await self.a.tap(key)

    async def click(self, x, y):
        await self.a.click(x, y)

    async def pace(self, book, rng):
        if rng.random() < book.get("hold_frac"):
            await asyncio.sleep(rng.uniform(0.3, 0.8))
        await asyncio.sleep(max(0.0, 1.0 / max(0.6, book.get("cadence_hz")) - 0.04))
