from .browser import BrowserAdapter
from .window import WindowAdapter
from .adb import AdbAdapter


def make(kind):
    return {"browser": BrowserAdapter, "window": WindowAdapter, "adb": AdbAdapter}[kind]()
