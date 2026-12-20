# -*- coding: utf-8 -*-
"""
launcher.py – Entry point for the packaged .exe
Starts Flask on a free port, opens the browser, then blocks until closed.
"""

import sys
import os
import socket
import threading
import webbrowser
import time

# ── When running as a frozen exe, sys._MEIPASS is the temp extraction dir.
# Add it to the path so "from semantic_engine import ..." still works.
if getattr(sys, "frozen", False):
    base_dir = sys._MEIPASS
    sys.path.insert(0, base_dir)

# ── Suppress Flask's reloader (it doesn't work inside a frozen exe)
os.environ.setdefault("FLASK_ENV", "production")
os.environ.setdefault("WERKZEUG_RUN_MAIN", "true")


def find_free_port(start: int = 5000) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


def open_browser(port: int) -> None:
    # Give Flask a moment to start before opening the browser
    time.sleep(1.5)
    webbrowser.open(f"http://127.0.0.1:{port}")


def main() -> None:
    from app import app  # Flask application object

    port = find_free_port(5000)

    print(f"[Mini Semantic Analyzer] Starting on http://127.0.0.1:{port}")
    print("[Mini Semantic Analyzer] Press Ctrl+C to quit.\n")

    # Open browser in a background thread so Flask starts first
    t = threading.Thread(target=open_browser, args=(port,), daemon=True)
    t.start()

    # Run Flask (single-threaded, no reloader — required for frozen exes)
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
