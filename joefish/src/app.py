"""Launch JoeFi$h web control panel on a free localhost port."""
import os
import socket
import sys
import threading
import webbrowser
import uvicorn

from paths import (
    configure_playwright_browsers,
    configure_tesseract,
    install_playwright_chromium,
)
import panel


def free_port(host="127.0.0.1"):
    s = socket.socket()
    s.bind((host, 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _resolve_bind():
    host = os.environ.get("JOEFISH_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.environ.get("JOEFISH_PORT", "").strip()
    port = int(raw_port) if raw_port and int(raw_port) > 0 else free_port(host)
    return host, port


if __name__ == "__main__":
    configure_tesseract()
    configure_playwright_browsers()
    if "--install-browsers" in sys.argv[1:]:
        ok, msg = install_playwright_chromium(stream_output=True)
        if not ok and msg:
            print(msg, file=sys.stderr, flush=True)
        raise SystemExit(0 if ok else 1)
    host, port = _resolve_bind()
    browse_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{browse_host}:{port}/"
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"JoeFi$h -> {url}", flush=True)
    uvicorn.run(panel.app, host=host, port=port, log_level="warning")
