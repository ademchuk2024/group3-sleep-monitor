"""Take a screenshot of the web page with the made-up sample night loaded.

Used for the picture in the README. It only ever loads the sample night,
which is made up by a script, so no real recording ends up in the picture.

How it works, in plain words:
1. Start Google Chrome in the background (no window), with a "remote control" port.
2. Open the app, click "Try the sample night", and wait for the results.
3. Make the invisible window as tall as the page, so nothing is cut off.
4. Save two PNGs: the top of the page (for the README) and the whole page
   (same name with _full).

Why this way: Chrome and the `websockets` package (which Streamlit already
installs) are all it needs. Nothing extra to download, and it is free.

Usage (start the app first, in another Terminal tab, with `streamlit run app.py`):

    python scripts/take_screenshot.py
    python scripts/take_screenshot.py --out docs/figures/app_screenshot.png --width 1280
"""

import argparse
import asyncio
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request

import websockets

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 9333  # Chrome's remote-control port. Any free port works.


def start_chrome(width, height):
    """Start a hidden Chrome with its own empty profile (so it never touches your own)."""
    profile = tempfile.mkdtemp(prefix="sleepmon-chrome-")
    proc = subprocess.Popen(
        [CHROME, "--headless=new", f"--remote-debugging-port={PORT}",
         f"--user-data-dir={profile}", f"--window-size={width},{height}",
         "--hide-scrollbars", "--no-first-run", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wait until Chrome answers, then find the address of its open tab.
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list") as r:
                tabs = [t for t in json.load(r) if t["type"] == "page"]
            if tabs:
                return proc, tabs[0]["webSocketDebuggerUrl"]
        except OSError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise SystemExit("Chrome did not start. Is Google Chrome installed?")


class Tab:
    """Sends commands to the Chrome tab and waits for each answer."""

    def __init__(self, ws):
        self.ws, self.next_id = ws, 0

    async def send(self, method, **params):
        self.next_id += 1
        await self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        while True:  # skip Chrome's event messages until our answer arrives
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def js(self, code):
        """Run JavaScript in the page and return its answer."""
        res = await self.send("Runtime.evaluate", expression=code, returnByValue=True, awaitPromise=True)
        return res.get("result", {}).get("value")

    async def wait_for(self, code, what, timeout=60):
        """Check `code` every half second until it is true."""
        end = time.time() + timeout
        while time.time() < end:
            if await self.js(code):
                return
            await asyncio.sleep(0.5)
        raise SystemExit(f"Timed out waiting for {what}. Is the app running at the URL given?")


async def take(url, out, width, top_height):
    proc, ws_url = start_chrome(width, 900)
    try:
        async with websockets.connect(ws_url, max_size=None) as ws:
            tab = Tab(ws)
            await tab.send("Page.enable")
            await tab.send("Page.navigate", url=url)

            # Click the sample button once the page has drawn it.
            find_button = ("[...document.querySelectorAll('button')]"
                           ".find(b => b.innerText.includes('Try the sample night'))")
            await tab.wait_for(f"!!{find_button}", "the sample button")
            await tab.js(f"{find_button}.click()")

            # Results are ready when the screening section shows and Streamlit stops running.
            await tab.wait_for("document.body.innerText.includes('Screening result')", "the results")
            await tab.wait_for("!document.querySelector('[data-testid=\"stStatusWidget\"]')",
                               "the app to finish", timeout=90)
            await asyncio.sleep(2)  # let the charts finish drawing

            # Streamlit scrolls inside its own box, so measure that box, not the window.
            height = await tab.js(
                "Math.max(document.body.scrollHeight,"
                " ...[...document.querySelectorAll('[data-testid=\"stMain\"], section')]"
                ".map(e => e.scrollHeight))")
            await tab.send("Emulation.setDeviceMetricsOverride", width=width, height=int(height) + 40,
                           deviceScaleFactor=1, mobile=False)
            await asyncio.sleep(1.5)

            # Two pictures: the whole page, and just the top (results and timeline)
            # for the README, where the whole page would be too long to scroll past.
            full_out = out.replace(".png", "_full.png")
            full_h = int(height) + 40
            top_h = min(top_height, full_h)
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            for path, h in ((full_out, full_h), (out, top_h)):
                shot = await tab.send("Page.captureScreenshot", format="png", captureBeyondViewport=True,
                                      clip={"x": 0, "y": 0, "width": width, "height": h, "scale": 1})
                with open(path, "wb") as f:
                    f.write(base64.b64decode(shot["data"]))
                print(f"Saved {path} ({width} x {h} pixels)")
    finally:
        proc.kill()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", default="http://localhost:8501")
    p.add_argument("--out", default="docs/figures/app_screenshot.png")
    p.add_argument("--width", type=int, default=1280, help="page width in pixels")
    p.add_argument("--top-height", type=int, default=1800,
                   help="height of the short picture (top of the page) in pixels")
    args = p.parse_args()
    asyncio.run(take(args.url, args.out, args.width, args.top_height))


if __name__ == "__main__":
    main()
