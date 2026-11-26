"""Atomic JSON persistence for calibrated screen ROIs and turret coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping


Rect = tuple[int, int, int, int]
Point = tuple[int, int]


def _validate_seat_index(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (1, 2, 3, 4):
        raise ValueError(f"seat_index must be an integer in 1..4, got {value!r}")
    return value


def _validate_rect(name: str, value: Any) -> Rect | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be a 4-tuple/list (x1, y1, x2, y2), got {value!r}")
    coords: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} contains non-numeric coordinate: {item!r}")
        coords.append(int(round(item)))
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"{name} must satisfy x2 > x1 and y2 > y1, got {(x1, y1, x2, y2)!r}")
    return (x1, y1, x2, y2)


def _validate_point(name: str, value: Any) -> Point | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-tuple/list (x, y), got {value!r}")
    coords: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} contains non-numeric coordinate: {item!r}")
        coords.append(int(round(item)))
    return (coords[0], coords[1])


def _validate_forbidden_zones(value: Any) -> tuple[Rect, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"forbidden_zones must be a list/tuple of rects, got {value!r}")
    out: list[Rect] = []
    for idx, item in enumerate(value):
        rect = _validate_rect(f"forbidden_zones[{idx}]", item)
        if rect is not None:
            out.append(rect)
    return tuple(out)


@dataclass
class SavedBoxes:
    """Persisted screen-space ROI boxes, turret coordinates, and no-click forbidden zones."""

    seat_index: int = 1
    balance_roi: Rect | None = None
    jackpot_roi: Rect | None = None
    turret_origin: Point | None = None
    playfield_roi: Rect | None = None
    bet_up_origin: Point | None = None
    bet_down_origin: Point | None = None
    bet_badge_roi: Rect | None = None
    lock_on_origin: Point | None = None
    forbidden_zones: tuple[Rect, ...] = ()

    def __post_init__(self) -> None:
        self.seat_index = _validate_seat_index(self.seat_index)
        self.balance_roi = _validate_rect("balance_roi", self.balance_roi)
        self.jackpot_roi = _validate_rect("jackpot_roi", self.jackpot_roi)
        self.turret_origin = _validate_point("turret_origin", self.turret_origin)
        self.playfield_roi = _validate_rect("playfield_roi", self.playfield_roi)
        self.bet_up_origin = _validate_point("bet_up_origin", self.bet_up_origin)
        self.bet_down_origin = _validate_point("bet_down_origin", self.bet_down_origin)
        self.bet_badge_roi = _validate_rect("bet_badge_roi", self.bet_badge_roi)
        self.lock_on_origin = _validate_point("lock_on_origin", self.lock_on_origin)
        self.forbidden_zones = _validate_forbidden_zones(self.forbidden_zones)

    def to_dict(self) -> dict[str, Any]:
        """Serialize boxes into a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "seat_index": self.seat_index,
            "balance_roi": list(self.balance_roi) if self.balance_roi is not None else None,
            "jackpot_roi": list(self.jackpot_roi) if self.jackpot_roi is not None else None,
            "turret_origin": list(self.turret_origin) if self.turret_origin is not None else None,
            "playfield_roi": list(self.playfield_roi) if self.playfield_roi is not None else None,
        }
        if self.bet_up_origin is not None:
            data["bet_up_origin"] = list(self.bet_up_origin)
        if self.bet_down_origin is not None:
            data["bet_down_origin"] = list(self.bet_down_origin)
        if self.bet_badge_roi is not None:
            data["bet_badge_roi"] = list(self.bet_badge_roi)
        if self.lock_on_origin is not None:
            data["lock_on_origin"] = list(self.lock_on_origin)
        if self.forbidden_zones:
            data["forbidden_zones"] = [list(r) for r in self.forbidden_zones]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SavedBoxes:
        """Deserialize and validate a SavedBoxes record from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for SavedBoxes, got {type(data).__name__}")
        return cls(
            seat_index=data.get("seat_index", 1),
            balance_roi=data.get("balance_roi"),
            jackpot_roi=data.get("jackpot_roi"),
            turret_origin=data.get("turret_origin"),
            playfield_roi=data.get("playfield_roi"),
            bet_up_origin=data.get("bet_up_origin"),
            bet_down_origin=data.get("bet_down_origin"),
            bet_badge_roi=data.get("bet_badge_roi"),
            lock_on_origin=data.get("lock_on_origin"),
            forbidden_zones=data.get("forbidden_zones") or (),
        )


def _resolve_read_path(path: Path) -> Path:
    """Resolve an existing file directly or via PyInstaller sys._MEIPASS fallback."""
    if path.exists() or path.is_absolute():
        return path
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / path
        if bundled.exists():
            return bundled
    return path


class PersistedBoxStore:
    """Atomic JSON store for ``SavedBoxes`` using sibling ``.tmp`` + ``os.fsync`` + ``os.replace``."""

    def __init__(self, path: str | Path = "config/boxes.json") -> None:
        self.path: Path = Path(path)
        self._io_lock: threading.Lock = threading.Lock()

    def exists(self) -> bool:
        """Return True if the persisted boxes file currently exists."""
        return _resolve_read_path(self.path).is_file()

    def _read_raw_payload(self) -> dict[str, Any] | None:
        resolved = _resolve_read_path(self.path)
        if not resolved.is_file():
            return None
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read boxes file {resolved}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in {resolved}, got {type(raw).__name__}")
        return raw

    def load(self, key: str | None = None) -> SavedBoxes:
        """Load SavedBoxes (optionally scoped by table key), defaulting to SavedBoxes() if missing."""
        payload = self._read_raw_payload()
        if payload is None:
            return SavedBoxes()

        if key is not None:
            tables = payload.get("tables")
            if isinstance(tables, Mapping) and key in tables:
                return SavedBoxes.from_dict(tables[key])
            return SavedBoxes()

        return SavedBoxes.from_dict(payload)

    def save(self, boxes: SavedBoxes, key: str | None = None) -> Path:
        """Atomically persist SavedBoxes via unique sibling .tmp + os.fsync() + retryable os.replace()."""
        if not isinstance(boxes, SavedBoxes):
            raise TypeError(f"Expected SavedBoxes instance, got {type(boxes).__name__}")

        # Re-validate via round-trip before writing.
        validated = SavedBoxes.from_dict(boxes.to_dict())

        with self._io_lock:
            existing: dict[str, Any] = {}
            if self.path.is_file():
                try:
                    loaded = self._read_raw_payload()
                    if loaded is not None:
                        existing = loaded
                except ValueError:
                    existing = {}

            if key is None:
                payload = validated.to_dict()
                if isinstance(existing.get("tables"), dict) and existing["tables"]:
                    payload["tables"] = existing["tables"]
            else:
                payload = dict(existing) if existing else SavedBoxes().to_dict()
                tables = dict(payload.get("tables", {})) if isinstance(payload.get("tables"), dict) else {}
                tables[key] = validated.to_dict()
                payload["tables"] = tables

            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_name(
                f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"

            try:
                with open(tmp_path, "w", encoding="utf-8") as handle:
                    handle.write(serialized)
                    handle.flush()
                    os.fsync(handle.fileno())
                last_err: PermissionError | None = None
                for attempt in range(3):
                    try:
                        os.replace(tmp_path, self.path)
                        last_err = None
                        break
                    except PermissionError as exc:
                        last_err = exc
                        if attempt < 2:
                            time.sleep(0.015 * (attempt + 1))
                if last_err is not None:
                    raise last_err
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise

        return self.path
