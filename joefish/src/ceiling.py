"""Rolling 24h redemption cap with slot granularity and optional session reset."""


class Ceiling:
    """Rolling 24h cap with slot granularity and optional session reset."""

    def __init__(self, per_24h, slots=1, session_reset=None):
        self.cap, self.slots, self.reset = per_24h, slots, session_reset
        self.window = []

    def can_redeem(self, amount, now):
        self.window = [w for w in self.window if now - w[0] <= 86_400]
        used = sum(w[1] for w in self.window)
        if self.reset is not None and amount + used >= self.reset:
            return False, "session reset"
        if len(self.window) >= self.slots:
            return False, "slots used"
        if used + amount > self.cap:
            return False, f"ceiling {used:.2f}/{self.cap:.2f}"
        return True, "ok"

    def record(self, amount, now):
        self.window.append((now, amount))
