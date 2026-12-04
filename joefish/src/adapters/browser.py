"""Browser adapter using CDP screencast frames and synthetic CDP input only (zero DOM reads)."""
import asyncio
import base64
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from playwright.async_api import async_playwright

from .base import Adapter, Frame
from controls import KEYS
from paths import configure_playwright_browsers, install_playwright_chromium


class BrowserAdapter(Adapter):
    name = "browser"
    vw = 0
    vh = 0
    css_w = 0.0
    css_h = 0.0

    async def open(self, spec):
        vp = spec.get("viewport") or [1366, 768]
        self.vw, self.vh = int(vp[0]), int(vp[1])
        self.css_w, self.css_h = float(self.vw), float(self.vh)
        headless = bool(spec.get("headless", False))
        fixed_viewport = bool(spec.get("fixed_viewport", False))
        args = [
            "--disable-blink-features=AutomationControlled",
        ]
        if not headless and not fixed_viewport:
            args.append("--start-maximized")
        else:
            args.append("--window-position=0,0")
        if sys.platform == "win32":
            args.extend(["--use-gl=angle", "--use-angle=d3d11"])

        browsers_dir = configure_playwright_browsers()
        profile_dir = spec.get("profile_dir", "./chrome-profile")
        launch_kwargs = {
            "headless": headless,
            "args": args,
        }
        if headless or fixed_viewport:
            launch_kwargs["viewport"] = {"width": self.vw, "height": self.vh}
        else:
            launch_kwargs["no_viewport"] = True
        if spec.get("executable_path"):
            launch_kwargs["executable_path"] = spec["executable_path"]
        if spec.get("channel"):
            launch_kwargs["channel"] = spec["channel"]

        self.pw = await async_playwright().start()
        self.ctx = await self._launch_context(
            profile_dir,
            launch_kwargs,
            browsers_dir=browsers_dir,
            log_fn=spec.get("on_log"),
        )
        self.page = self.ctx.pages[0] if self.ctx.pages else await self.ctx.new_page()
        self.dpr = 1.0
        self.cdp = await self.ctx.new_cdp_session(self.page)
        if not headless and not fixed_viewport:
            await self._maximize_window()
        await self.page.goto(spec["url"], wait_until="domcontentloaded")
        await self._sync_viewport_metrics()
        self.rect = self._resolve(spec.get("rect"))
        self.img, self.ts = None, 0.0
        self.cdp.on("Page.screencastFrame", self._on_frame)
        await self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 85, "everyNthFrame": 1},
        )

    async def _maximize_window(self):
        """Best-effort CDP maximize so saved profile bounds never clip the page."""
        try:
            win = await self.cdp.send("Browser.getWindowForTarget")
            wid = (win or {}).get("windowId")
            if wid is not None:
                await self.cdp.send(
                    "Browser.setWindowBounds",
                    {"windowId": wid, "bounds": {"windowState": "maximized"}},
                )
        except Exception:
            pass

    async def _sync_viewport_metrics(self):
        """Read live CSS viewport dimensions via CDP (zero DOM reads)."""
        try:
            metrics = await self.cdp.send("Page.getLayoutMetrics")
            vp = (
                (metrics or {}).get("cssVisualViewport")
                or (metrics or {}).get("cssLayoutViewport")
                or (metrics or {}).get("layoutViewport")
                or {}
            )
            cw = float(vp.get("clientWidth") or 0)
            ch = float(vp.get("clientHeight") or 0)
            if cw > 0 and ch > 0:
                self.css_w, self.css_h = cw, ch
        except Exception:
            pass

    async def _launch_context(self, profile_dir, launch_kwargs, browsers_dir="", log_fn=None):
        """Launch persistent Chromium context, auto-installing Chromium or falling back to Chrome/Edge."""
        if "executable_path" in launch_kwargs or "channel" in launch_kwargs:
            return await self.pw.chromium.launch_persistent_context(profile_dir, **launch_kwargs)

        exe = self.pw.chromium.executable_path
        if exe and Path(exe).is_file():
            return await self.pw.chromium.launch_persistent_context(profile_dir, **launch_kwargs)

        msg = f"Playwright Chromium not found in {browsers_dir}; installing browser (first run)..."
        print(msg, flush=True)
        if callable(log_fn):
            log_fn(msg)

        await self.pw.stop()
        ok, install_msg = await asyncio.to_thread(install_playwright_chromium)
        self.pw = await async_playwright().start()

        exe = self.pw.chromium.executable_path
        if ok and exe and Path(exe).is_file():
            return await self.pw.chromium.launch_persistent_context(profile_dir, **launch_kwargs)

        last_err = None
        for channel in ("chrome", "msedge"):
            try:
                if callable(log_fn):
                    log_fn(f"Falling back to system browser channel: {channel}")
                return await self.pw.chromium.launch_persistent_context(
                    profile_dir, **launch_kwargs, channel=channel
                )
            except Exception as exc:
                last_err = exc

        await self.pw.stop()
        cache_dir = browsers_dir or os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "")
        detail = install_msg or (str(last_err) if last_err else "Chromium executable missing")
        raise RuntimeError(
            f"Chromium browser not found in {cache_dir} and auto-install failed. "
            f"Run 'JoeFish-Agent.exe --install-browsers' (or 'playwright install chromium') "
            f"with internet access, or install Google Chrome / Microsoft Edge. Details: {detail}"
        )

    def _resolve(self, fixed):
        """Resolve playfield region purely from profile geometry or viewport; never reads the DOM."""
        if fixed and len(fixed) == 4:
            return [int(v) for v in fixed]
        return [0, 0, self.vw, self.vh]

    async def _on_frame(self, ev):
        try:
            raw = cv2.imdecode(
                np.frombuffer(base64.b64decode(ev["data"]), np.uint8),
                cv2.IMREAD_COLOR,
            )
            if raw is not None and raw.size:
                raw_h, raw_w = raw.shape[:2]
                meta = ev.get("metadata") or {}
                mw = float(meta.get("deviceWidth") or 0)
                mh = float(meta.get("deviceHeight") or 0)
                if mw > 0 and mh > 0:
                    self.css_w, self.css_h = mw, mh
                css_w = float(getattr(self, "css_w", self.vw) or self.vw)
                if css_w > 0:
                    self.dpr = raw_w / css_w
                elif self.vw > 0:
                    self.dpr = raw_w / float(self.vw)
                sx = (raw_w / float(self.vw)) if self.vw > 0 else self.dpr
                sy = (raw_h / float(self.vh)) if self.vh > 0 else sx
                x = int(round(self.rect[0] * sx))
                y = int(round(self.rect[1] * sy))
                w = max(1, int(round(self.rect[2] * sx)))
                h = max(1, int(round(self.rect[3] * sy)))
                x = max(0, min(x, raw_w - 1))
                y = max(0, min(y, raw_h - 1))
                crop = raw[y : y + h, x : x + w]
                if crop.size:
                    self.img = cv2.resize(
                        crop, (self.rect[2], self.rect[3]), interpolation=cv2.INTER_AREA
                    )
                    self.ts = asyncio.get_running_loop().time()
        except Exception:
            pass
        finally:
            try:
                await self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            except Exception:
                pass

    async def frame(self, after=0.0, timeout=0.25):
        end = asyncio.get_running_loop().time() + timeout
        while self.ts <= after and asyncio.get_running_loop().time() < end:
            await asyncio.sleep(0.004)
        return Frame(self.img, self.ts, self.dpr)

    async def _mouse(self, kind, x, y, held=False):
        ox, oy = self.rect[0], self.rect[1]
        lx = float(x) + float(ox)
        ly = float(y) + float(oy)
        css_w = float(getattr(self, "css_w", self.vw) or self.vw)
        css_h = float(getattr(self, "css_h", self.vh) or self.vh)
        mx = (lx * css_w / float(self.vw)) if self.vw > 0 else lx
        my = (ly * css_h / float(self.vh)) if self.vh > 0 else ly
        await self.cdp.send(
            "Input.dispatchMouseEvent",
            {
                "type": kind,
                "x": mx,
                "y": my,
                "button": "left",
                "buttons": 1 if (held or kind != "mouseMoved") else 0,
                "clickCount": 1,
            },
        )

    async def move(self, x, y, held=False):
        await self._mouse("mouseMoved", x, y, held)

    async def press(self, x, y):
        await self._mouse("mousePressed", x, y)

    async def release(self, x, y):
        await self._mouse("mouseReleased", x, y)

    async def tap(self, key):
        d = KEYS.get(key, {"key": key, "code": key, "windowsVirtualKeyCode": 0})
        for t in ("keyDown", "keyUp"):
            await self.cdp.send("Input.dispatchKeyEvent", {"type": t, **d})
            await asyncio.sleep(0.03)

    def bounds(self):
        return tuple(self.rect)

    async def screenshot(self):
        raw_png = await self.page.screenshot(scale="css")
        vw = int(getattr(self, "vw", 0) or 0)
        vh = int(getattr(self, "vh", 0) or 0)
        if not raw_png or vw <= 0 or vh <= 0:
            return raw_png
        arr = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_COLOR)
        if arr is None or not arr.size:
            return raw_png
        if arr.shape[1] == vw and arr.shape[0] == vh:
            return raw_png
        resized = cv2.resize(arr, (vw, vh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", resized)
        return buf.tobytes() if ok else raw_png

    async def click(self, x, y):
        await self.move(x, y)
        await self.press(x, y)
        await asyncio.sleep(0.04)
        await self.release(x, y)

    async def close(self):
        for fn in (
            lambda: self.cdp.send("Page.stopScreencast"),
            self.ctx.close,
            self.pw.stop,
        ):
            try:
                await fn()
            except Exception:
                pass
