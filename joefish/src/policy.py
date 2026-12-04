"""Bankroll target policy with proportional sizing and peak ratchet floor."""


class TargetPolicy:
    def __init__(self, cfg, budget):
        g = cfg["goal"]
        self.target = g["target"]
        self.frac = g["fraction"]
        self.ratchet = g["ratchet"]
        self.budget = budget
        self.peak = 0.0

    def note(self, bal):
        if bal:
            self.peak = max(self.peak, bal)

    def choose_level(self, bal):
        if not bal:
            return self.budget.level
        want = self.budget.index_for_wager(bal * self.frac)
        floor = (
            self.budget.index_for_wager(self.peak * self.ratchet * self.frac)
            if self.peak
            else 1
        )
        return max(want, floor)

    def halt(self, bal):
        return bal >= self.target
