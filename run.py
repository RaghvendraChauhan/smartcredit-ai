"""
Start SmartCredit AI.

Click the Run button in VS Code (or: python run.py). The first run creates a
private .venv folder and installs the packages in requirements.txt, which takes
a few minutes. Later runs start in seconds. Press Ctrl+C here to stop the app.
"""
import hashlib
import os
import socket
import subprocess
import sys
import threading
import time
import venv
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQS = HERE / "requirements.txt"
STAMP = VENV / ".installed"
HOST, PORT = "127.0.0.1", 8010
URL = f"http://{HOST}:{PORT}"


def prepare():
    want = hashlib.sha256(REQS.read_bytes()).hexdigest()
    if PY.exists() and STAMP.exists() and STAMP.read_text(encoding="utf-8") == want:
        return
    if not PY.exists():
        print("Creating a private Python environment (.venv)...", flush=True)
        venv.create(VENV, with_pip=True)
    print("Installing packages. The first time takes a few minutes...", flush=True)
    done = subprocess.run([str(PY), "-m", "pip", "install", "--prefer-binary",
                           "--disable-pip-version-check", "-r", str(REQS)])
    if done.returncode:
        sys.exit("\nInstalling failed. Check your internet connection and run this again.")
    STAMP.write_text(want, encoding="utf-8")


def port_open():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def open_when_ready():
    for _ in range(180):
        if port_open():
            print(f"\nSmartCredit AI is running at {URL}", flush=True)
            webbrowser.open(URL)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    if port_open():
        sys.exit(f"Port {PORT} is already in use. If the app is already running, open {URL}")
    prepare()
    print("Starting SmartCredit AI...", flush=True)
    threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        subprocess.run([str(PY), "-m", "uvicorn", "app:app", "--host", HOST,
                        "--port", str(PORT), "--log-level", "warning"], cwd=HERE)
    except KeyboardInterrupt:
        print("\nStopped.")
