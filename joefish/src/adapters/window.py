"""Desktop window adapter using PrintWindow/mss capture and Win32/pynput synthetic input."""
import asyncio
import ctypes
import sys
import cv2
import numpy as np

from .base import Adapter, Frame

PW = 3


class WindowAdapter(Adapter):
    name = "window"

    async def open(self, spec):
        self.title = spec["window_title"]
        self.rect = list(spec["rect"]) if spec.get("rect") else None
        self.hwnd = spec.get("hwnd") or self._find(self.title)
        if not self.hwnd and sys.platform != "win32":
            raise RuntimeError(f"window not found: {self.title}")
        self.img, self.ts, self._stop = None, 0.0, False
        self._task = asyncio.create_task(self._pump(spec.get("fps", 30)))

    @staticmethod
    def list_windows():
        out = []
        if sys.platform == "win32":
            import win32gui

            def cb(h, _):
                if win32gui.IsWindowVisible(h) and win32gui.GetWindowText(h):
                    out.append({"hwnd": h, "title": win32gui.GetWindowText(h)})

            win32gui.EnumWindows(cb, None)
        else:
            try:
                import pygetwindow as gw

                out = [
                    {"hwnd": None, "title": w.title}
                    for w in gw.getAllWindows()
                    if w.title
                ]
            except Exception:
                pass
        return out

    def _find(self, title):
        for w in self.list_windows():
            if title.lower() in w["title"].lower():
                return w["hwnd"]
        return None

    def _window_bounds(self):
        if sys.platform == "win32" and self.hwnd:
            import win32gui

            l, t, r, b = win32gui.GetClientRect(self.hwnd)
            ox, oy = win32gui.ClientToScreen(self.hwnd, (0, 0))
            return (ox, oy, r - l, b - t)
        try:
            import pygetwindow as gw

            w = gw.getWindowsWithTitle(self.title)[0]
            return (w.left, w.top, w.width, w.height)
        except Exception:
            return (0, 0, 0, 0)

    def bounds(self):
        wx, wy, ww, wh = self._window_bounds()
        if self.rect:
            return (wx + self.rect[0], wy + self.rect[1], self.rect[2], self.rect[3])
        return (wx, wy, ww, wh)

    def focused(self):
        try:
            if sys.platform == "win32" and self.hwnd:
                import win32gui

                return win32gui.GetForegroundWindow() == self.hwnd
            import pygetwindow as gw

            return gw.getWindowsWithTitle(self.title)[0].isActive
        except Exception:
            return True

    def _grab(self):
        x, y, w, h = self._window_bounds()
        if not w or not h:
            return None
        if sys.platform == "win32" and self.hwnd:
            import win32gui
            import win32ui

            hdc = win32gui.GetDC(self.hwnd)
            dc = win32ui.CreateDCFromHandle(hdc)
            mem = dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(dc, w, h)
            mem.SelectObject(bmp)
            ctypes.windll.user32.PrintWindow(self.hwnd, mem.GetSafeHdc(), PW)
            arr = np.frombuffer(bmp.GetBitmapBits(True), np.uint8).reshape(h, w, 4)
            win32gui.DeleteObject(bmp.GetHandle())
            mem.DeleteDC()
            dc.DeleteDC()
            win32gui.ReleaseDC(self.hwnd, hdc)
            img = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        else:
            import mss

            with mss.mss() as s:
                raw = np.array(s.grab({"left": x, "top": y, "width": w, "height": h}))
            img = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        if self.rect:
            rx, ry, rw, rh = self.rect
            crop = img[ry : ry + rh, rx : rx + rw]
            return crop if crop.size else img
        return img

    async def _pump(self, fps):
        while not self._stop:
            img = self._grab()
            if img is not None:
                self.img = img
                self.ts = asyncio.get_running_loop().time()
            await asyncio.sleep(1 / fps)

    async def frame(self, after=0.0, timeout=0.25):
        end = asyncio.get_running_loop().time() + timeout
        while self.ts <= after and asyncio.get_running_loop().time() < end:
            await asyncio.sleep(0.004)
        return Frame(self.img, self.ts)

    async def move(self, x, y, held=False):
        ax, ay, _, _ = self.bounds()
        if sys.platform == "win32":
            import win32api

            win32api.SetCursorPos((int(ax + x), int(ay + y)))
        else:
            import pynput

            pynput.mouse.Controller().position = (ax + x, ay + y)

    async def press(self, x, y):
        await self.move(x, y)
        if sys.platform == "win32":
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
        else:
            import pynput

            pynput.mouse.Controller().press(pynput.mouse.Button.left)

    async def release(self, x, y):
        if sys.platform == "win32":
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
        else:
            import pynput

            pynput.mouse.Controller().release(pynput.mouse.Button.left)

    async def tap(self, key):
        if sys.platform == "win32":
            import win32api
            import win32con

            code = {"+": 0xBB, "-": 0xBD}.get(key) or (0x30 + int(key))
            win32api.keybd_event(code, 0, 0, 0)
            await asyncio.sleep(0.03)
            win32api.keybd_event(code, 0, win32con.KEYEVENTF_KEYUP, 0)
        else:
            import pynput

            pynput.keyboard.Controller().tap(key)

    async def click(self, x, y):
        await self.move(x, y)
        await self.press(x, y)
        await asyncio.sleep(0.04)
        await self.release(x, y)

    async def screenshot(self):
        img = self._grab()
        return cv2.imencode(".png", img)[1].tobytes() if img is not None else b""

    async def close(self):
        self._stop = True
