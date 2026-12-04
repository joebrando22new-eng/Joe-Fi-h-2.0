"""Stake ladder selection (largest <= wager, never below minimum) and arming check."""


class Budget:
    def __init__(self, cfg, start, profile):
        self.cfg = cfg["budget"]
        self.start = float(start)
        self.balance = float(start)
        self.fraction = float(cfg.get("goal", {}).get("fraction", 0.01))
        self.cost = dict(profile.get("cost_per_level") or {})

        raw_ladder = profile.get("stake_ladder")
        if not raw_ladder and self.cost:
            raw_ladder = [float(v) for v in self.cost.values()]
        if not raw_ladder:
            raw_ladder = profile.get("wager_ladder") or list(
                range(1, self.cfg["max_level"] + 1)
            )
        self.ladder = sorted(float(v) for v in raw_ladder)
        if not self.ladder or any(v <= 0 for v in self.ladder):
            raise ValueError("invalid stake ladder")

        self.current_wager = self.balance * self.fraction
        self.level = self.index_for_wager(self.current_wager)

    def _clamp(self, n):
        return max(1, min(int(n), len(self.ladder)))

    def can_arm(self, balance=None):
        b = self.balance if balance is None else balance
        if b is None or float(b) < self.ladder[0] - 1e-9:
            return False, "below minimum stake"
        return True, "ok"

    def stake_for(self, raw_wager):
        w = float(raw_wager)
        eligible = [s for s in self.ladder if s <= w + 1e-9]
        return eligible[-1] if eligible else self.ladder[0]

    def set_wager(self, raw_wager):
        self.current_wager = float(raw_wager)
        self.level = self.index_for_wager(self.current_wager)
        return self.wager()

    def set_balance(self, balance, fraction=None):
        if balance is None:
            return self.wager()
        self.balance = float(balance)
        frac = self.fraction if fraction is None else float(fraction)
        return self.set_wager(self.balance * frac)

    def set_costs(self, costs):
        self.cost = {int(k): float(v) for k, v in (costs or {}).items()}
        if self.cost:
            vals = sorted(float(v) for v in self.cost.values() if float(v) > 0)
            if vals:
                self.ladder = vals
                self.level = self.index_for_wager(self.current_wager)

    def wager(self, raw_wager=None):
        target = self.current_wager if raw_wager is None else float(raw_wager)
        return self.stake_for(target)

    def _cost(self, n):
        return self.ladder[self._clamp(n) - 1] * self.cfg["refill_shots"]

    def resize(self, want, balance):
        n = self._clamp(want)
        if balance:
            self.balance = float(balance)
            cap = float(balance) * 0.08
            while n > 1 and self._cost(n) > cap:
                n -= 1
        self.level = n
        self.current_wager = self.ladder[n - 1]
        return n

    def ladder_values(self):
        return list(self.ladder)

    def index_for_wager(self, v):
        stake = self.stake_for(v)
        return self.ladder.index(stake) + 1
