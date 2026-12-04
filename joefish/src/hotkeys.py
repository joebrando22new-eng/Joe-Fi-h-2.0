"""Global hotkeys: F8 panic (releases mouse before stopping), F9 pause, F10 dry toggle."""


def install(engine):
    def panic():
        if hasattr(engine, "panic"):
            engine.panic()
        else:
            engine.stop()
        engine.log("PANIC")

    def pause():
        engine.paused = not engine.paused
        engine.log("paused" if engine.paused else "resumed")

    def dry():
        engine.dry = not engine.dry
        engine.log(f"dry {'on' if engine.dry else 'off'}")

    try:
        from pynput import keyboard

        listener = keyboard.GlobalHotKeys({"<f8>": panic, "<f9>": pause, "<f10>": dry})
        listener.daemon = True
        listener.start()
        return listener
    except Exception as e:
        engine.log(f"hotkeys unavailable: {e}")
        return None
