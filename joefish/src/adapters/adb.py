"""Android ADB pixel capture and synthetic input adapter."""
import asyncio
import subprocess
import cv2
import numpy as np

from .base import Adapter, Frame


class AdbAdapter(Adapter):
    name = "adb"

    async def open(self, spec):
        self.serial = spec["serial"]
        self.rect = list(spec["rect"]) if spec.get("rect") else None
        size = subprocess.run(
            ["adb", "-s", self.serial, "shell", "wm", "size"],
            capture_output=True,
            text=True,
        ).stdout
        self.w, self.h = (int(v) for v in size.strip().split(":")[-1].split("x"))
        self.img, self.ts, self._stop = None, 0.0, False
        self._task = asyncio.create_task(self._pump())

    def _sh(self, *a):
        subprocess.run(["adb", "-s", self.serial, "shell", *a], capture_output=True)

    async def _pump(self):
        while not self._stop:
            raw = subprocess.run(
                ["adb", "-s", self.serial, "exec-out", "screencap", "-p"],
                capture_output=True,
            ).stdout
            if raw:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    if self.rect:
                        rx, ry, rw, rh = self.rect
                        crop = img[ry : ry + rh, rx : rx + rw]
                        img = crop if crop.size else img
                    self.img = img
                    self.ts = asyncio.get_running_loop().time()
            await asyncio.sleep(1 / 12)

    async def frame(self, after=0.0, timeout=0.4):
        end = asyncio.get_running_loop().time() + timeout
        while self.ts <= after and asyncio.get_running_loop().time() < end:
            await asyncio.sleep(0.01)
        return Frame(self.img, self.ts)

    def bounds(self):
        return tuple(self.rect) if self.rect else (0, 0, self.w, self.h)

    def _tr(self, x, y):
        ox, oy = (self.rect[0], self.rect[1]) if self.rect else (0, 0)
        return str(int(x + ox)), str(int(y + oy))

    async def move(self, x, y, held=False):
        pass

    async def press(self, x, y):
        self._sh("input", "motionevent", "DOWN", *self._tr(x, y))

    async def release(self, x, y):
        self._sh("input", "motionevent", "UP", *self._tr(x, y))

    async def tap(self, k):
        self._sh(
            "input",
            "keyevent",
            {"+": "KEYCODE_PLUS", "-": "KEYCODE_MINUS"}.get(k, k),
        )

    async def click(self, x, y):
        self._sh("input", "tap", *self._tr(x, y))

    @staticmethod
    def devices():
        out = subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout
        return [l.split()[0] for l in out.splitlines()[1:] if l.strip().endswith("device")]

    async def screenshot(self):
        return subprocess.run(
            ["adb", "-s", self.serial, "exec-out", "screencap", "-p"],
            capture_output=True,
        ).stdout

    async def close(self):
        self._stop = True
