import random
from engine.rules_engine import DMG_CUT, Fish, Flash
from engine.rules_spec import CLASSES as _RULE_CLASSES

# Odds/RTP single-sourced from shared/rules-spec.json (via rules_spec);
# weights below are simulation-only spawn frequencies.
_SIM_WEIGHTS = {"min": 46, "mid": 30, "big": 17, "dragon": 5, "toad": 2}
CLASSES = {
    c: (lo, hi, rtp, _SIM_WEIGHTS[c]) for c, ((lo, hi), rtp) in _RULE_CLASSES.items()
}
DMG = DMG_CUT
TANK_MIN, TANK_MAX = 6, 14


class SimDetector:
    """Six-seat shared-tank simulation: 1 bot seat plus `seats - 1` active rivals."""

    def __init__(self, chips=200, seats=6, seed=1):
        self.rng = random.Random(seed)
        self.chips_ = float(chips)
        self.seats = max(1, seats)
        self.tank = []
        self._fid = 0
        self.kills = 0
        self._spawn(8)

    def _spawn(self, n):
        for _ in range(n):
            if len(self.tank) >= TANK_MAX:
                return
            names = [
                c
                for c in CLASSES
                if c not in ("toad", "dragon") or not any(f.cls == c for f in self.tank)
            ]
            w = [CLASSES[c][3] for c in names]
            c = self.rng.choices(names, w)[0]
            lo, hi, rtp, _ = CLASSES[c]
            odds = lo + self.rng.random() * (hi - lo)
            # Section 3: fish HP = odds x DMG_CUT / classRTP.
            hp = odds * DMG_CUT / rtp
            self.tank.append(
                Fish(
                    self._fid,
                    c,
                    odds,
                    self.rng.randint(60, 900),
                    self.rng.randint(120, 520),
                    hp=hp,
                )
            )
            self._fid += 1

    def _refill(self):
        if len(self.tank) < TANK_MIN:
            self._spawn(TANK_MIN + 2 - len(self.tank))

    def sample(self, tick):
        flashes = []
        dmg_seen = {}
        kills = 0
        # Rival seats fire into the shared tank and pay their own damage costs.
        for s in range(1, self.seats):
            if not self.tank or self.rng.random() > 0.65:
                continue
            target = self.rng.choice(self.tank)
            fx = target.x + self.rng.randint(-20, 20)
            fy = target.y + self.rng.randint(-20, 20)
            flashes.append(Flash(tick, s, fx, fy))
            if target in self.tank:
                target.hp -= DMG
                dmg_seen[target.fid] = dmg_seen.get(target.fid, 0.0) + DMG
                if target.hp <= 0:
                    self.tank.remove(target)
                    kills += 1
        self.kills += kills
        self._refill()

        # Feed the HP posterior from damage observed on surviving fish this tick.
        for f in list(self.tank):
            d = dmg_seen.get(f.fid, 0.0)
            if d > 0:
                obs = max(0.0, self.rng.gauss(d, 0.18))
                f.observe(obs, tick, 0.18)

        # Mild drift so positions are not permanently static.
        for f in self.tank:
            f.x = max(60, min(900, f.x + self.rng.randint(-8, 8)))
            f.y = max(120, min(520, f.y + self.rng.randint(-8, 8)))

        return self.tank, {}, flashes, kills

    def fire(self, shot):
        mult = shot.mult or 1.0
        n_t = shot.targets or 1
        cost = shot.cost if shot.cost else max(1, int(round(shot.bet * mult * n_t)))
        if cost > self.chips_ or not self.tank:
            return 0
        primary = next((x for x in self.tank if x.fid == shot.target_id), None)
        if primary is None:
            return 0

        self.chips_ -= cost
        others = sorted(
            (f for f in self.tank if f.fid != primary.fid),
            key=lambda f: (f.x - primary.x) ** 2 + (f.y - primary.y) ** 2,
        )
        volley_targets = [primary] + others[: max(0, n_t - 1)]
        dmg = DMG * mult
        killed = 0
        for f in list(volley_targets):
            if f not in self.tank:
                continue
            f.hp -= dmg
            if f.hp <= 0:
                # Payout on base bet only, never on inflated weapon cost.
                self.chips_ += shot.bet * f.odds
                self.tank.remove(f)
                killed += 1
        self.kills += killed
        self._refill()
        return killed

    def chips(self):
        return max(0, int(self.chips_))
