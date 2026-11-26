"""Evidence-based vulture signal combining rival-seat fire, hit-flash spikes, and soften timers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VultureSignal:
    """Assessment of whether a high-HP target has been sufficiently weakened for vulture sniping."""

    is_softened: bool
    confidence: float
    external_damage_score: float
    reason: str


class VultureEvaluator:
    """Combines opponent damage evidence with archetype soften-time priors (zero sibling imports)."""

    def __init__(
        self,
        *,
        damage_threshold: float = 3.0,
        high_confidence_damage: float = 6.0,
    ) -> None:
        self.damage_threshold: float = max(0.5, float(damage_threshold))
        self.high_confidence_damage: float = max(self.damage_threshold, float(high_confidence_damage))

    def evaluate(
        self,
        *,
        seconds_alive: float,
        soften_seconds: float,
        external_damage_score: float = 0.0,
    ) -> VultureSignal:
        """Determine if a boss/feature target is ready for vulture bet escalation."""
        dmg = max(0.0, float(external_damage_score))
        alive = max(0.0, float(seconds_alive))
        req_s = max(0.0, float(soften_seconds))

        if dmg >= self.damage_threshold:
            conf = min(1.0, 0.65 + 0.35 * (dmg / max(self.high_confidence_damage, 1e-6)))
            return VultureSignal(
                is_softened=True,
                confidence=round(conf, 3),
                external_damage_score=round(dmg, 3),
                reason="RIVAL_DAMAGE_CONFIRMED",
            )

        if req_s <= 0.0 or alive >= req_s:
            # Time-based fallback; boosted slightly if any rival damage was seen.
            conf = min(0.85, 0.55 + 0.10 * dmg)
            return VultureSignal(
                is_softened=True,
                confidence=round(conf, 3),
                external_damage_score=round(dmg, 3),
                reason="SOFTEN_TIMER_ELAPSED",
            )

        progress = (alive / req_s) if req_s > 0.0 else 0.0
        return VultureSignal(
            is_softened=False,
            confidence=round(min(0.49, 0.3 * progress + 0.1 * dmg), 3),
            external_damage_score=round(dmg, 3),
            reason="SOFTENING_IN_PROGRESS",
        )
