"""Wager level and measured per-level credit cost budget manager."""


class Budget:
    def __init__(self, cfg, start, profile):
        self.cfg, self.start = cfg["budget"], start
        self.ladder = [float(v) for v in (profile.get("wager_ladder") or [])] or list(
            range(1, self.cfg["max_level"] + 1)
        )
        self.cost = dict(profile.get("cost_per_level") or {})
        self.level = self._clamp(profile.get("wager_default_level", 1))

    def _clamp(self, n):
        return max(1, min(int(n), len(self.ladder)))

    def _lookup_cost(self, level_idx):
        """Look up measured credit cost for 1-based level index (supports int or str keys)."""
        if level_idx in self.cost:
            return float(self.cost[level_idx])
        if str(level_idx) in self.cost:
            return float(self.cost[str(level_idx)])
        # If lower levels are measured, linearly extrapolate from level 1 unit cost
        if self.cost:
            measured = sorted(
                (int(k), float(v)) for k, v in self.cost.items() if float(v) > 0
            )
            if measured:
                base_lvl, base_cost = measured[0]
                return round((base_cost / max(base_lvl, 1)) * level_idx, 4)
        return float(self.ladder[level_idx - 1])

    def set_costs(self, costs):
        self.cost = {int(k): float(v) for k, v in (costs or {}).items()}

    def wager(self):
        return self._lookup_cost(self.level)

    def _cost(self, n):
        return self._lookup_cost(n) * self.cfg["refill_shots"]

    def resize(self, want, balance):
        n = self._clamp(want)
        if balance:
            cap = balance * 0.08
            while n > 1 and self._cost(n) > cap:
                n -= 1
        self.level = n
        return n

    def ladder_values(self):
        return [self._lookup_cost(i) for i in range(1, len(self.ladder) + 1)]

    def index_for_wager(self, v):
        lad = self.ladder_values()
        return min(range(1, len(lad) + 1), key=lambda n: abs(lad[n - 1] - v))
