"""Launch JoeFi$h web control panel on a free localhost port."""
import socket
import threading
import webbrowser
import uvicorn

from paths import configure_tesseract
import panel


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


if __name__ == "__main__":
    configure_tesseract()
    port = free_port()
    threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()
    print(f"JoeFi$h -> http://127.0.0.1:{port}/", flush=True)
    uvicorn.run(panel.app, host="127.0.0.1", port=port, log_level="warning")
