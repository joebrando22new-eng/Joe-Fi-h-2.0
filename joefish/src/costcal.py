"""Measure real cost per wager level from the balance delta. Levels are abstract."""
import asyncio
import time


async def _read_balance(adapter, hud, reads=4):
    """Obtain a validated balance reading from HudReader (or dict-like hud)."""
    if not hasattr(hud, "update"):
        return hud.get("balance")
    last_ts = 0.0
    bal = None
    for _ in range(reads):
        fr = await adapter.frame(after=last_ts, timeout=0.25)
        if fr.image is not None:
            last_ts = fr.ts
            state = hud.update(fr.image, time.monotonic())
            if state.get("balance") is not None:
                bal = state["balance"]
        await asyncio.sleep(0.03)
    return bal if bal is not None else hud.get("balance")


async def measure(adapter, ctl, hud, cannon, samples=4, levels=(1, 2, 3)):
    """Measure per-level shot cost from validated balance deltas.

    Returns dict mapping int level -> measured cost per shot.
    """
    costs = {}
    for level in levels:
        for _ in range(level - 1):
            await ctl.tap("+")
            await asyncio.sleep(0.12)
        deltas = []
        for _ in range(samples):
            before = await _read_balance(adapter, hud)
            await ctl.aim(*cannon)
            await ctl.fire_on()
            await asyncio.sleep(0.16)
            await ctl.fire_off()
            await asyncio.sleep(0.30)
            after = await _read_balance(adapter, hud)
            if before is not None and after is not None and after < before:
                deltas.append(before - after)
        if deltas:
            deltas.sort()
            costs[int(level)] = round(deltas[len(deltas) // 2], 4)
        for _ in range(level - 1):
            await ctl.tap("-")
            await asyncio.sleep(0.12)
    return costs
