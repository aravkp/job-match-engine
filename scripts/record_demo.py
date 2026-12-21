"""Record the README demo GIF with Playwright against a running instance (for the author, on real data).

    uv sync --group demo
    uv run --group demo python scripts/record_demo.py --base-url https://<your-domain> --out docs/demo.gif

The flow follows the README note: sign up, type a search, show one job's reasons, dismiss one, ask the assistant to
narrow it down, and show the cited jobs. It uses the installed Google Chrome (`--channel chrome`), so no browser
download is needed. The sign-up page shows the new account's key once; no frame is taken there, so the key never
reaches the GIF. The account is deleted at the end. If the instance shows the made-up data notice, the
script says so: such a GIF is not the README demo.
On your machine, only the GIF is written.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from playwright.sync_api import Page

MADE_UP_NOTICE = "Made-up data notice"


@dataclass
class Recorder:
    """Collects screenshots with how long each one stays on screen."""

    width: int
    frames: list[Image.Image] = field(default_factory=list)
    durations_ms: list[int] = field(default_factory=list)

    def shot(self, page: Page, hold_ms: int) -> None:
        image = Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")
        if image.width != self.width:
            image = image.resize((self.width, round(image.height * self.width / image.width)), Image.Resampling.LANCZOS)
        self.frames.append(image)
        self.durations_ms.append(hold_ms)


def frames_to_gif(frames: Sequence[Image.Image], durations_ms: Sequence[int], out: Path, colors: int = 128) -> Path:
    """Write the frames as a looping GIF. Each frame keeps its own duration."""
    if not frames or len(frames) != len(durations_ms):
        raise ValueError("need one duration per frame, and at least one frame")
    palette = [frame.convert("RGB").quantize(colors=colors) for frame in frames]
    out.parent.mkdir(parents=True, exist_ok=True)
    palette[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=palette[1:],
        duration=list(durations_ms),
        loop=0,
        optimize=True,
    )
    return out


def _type_slowly(page: Page, selector: str, text: str, rec: Recorder, chunk: int = 6) -> None:
    box = page.locator(selector)
    box.click()
    for start in range(0, len(text), chunk):
        box.press_sequentially(text[start : start + chunk], delay=30)
        rec.shot(page, 120)


def record(args: argparse.Namespace) -> Path:
    from playwright.sync_api import sync_playwright  # the `demo` dependency group

    base = args.base_url.rstrip("/")
    rec = Recorder(width=args.gif_width)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel or None, headless=not args.headed)
        context = browser.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
        page = context.new_page()
        page.set_default_timeout(args.timeout_ms)

        # Sign up. The next page shows the key once: no screenshot there.
        page.goto(f"{base}/signup")
        page.locator("#is_adult").check()
        page.locator("#consent").check()
        page.get_by_role("button", name="Create account").click()
        page.wait_for_load_state()

        page.goto(f"{base}/")
        made_up = page.get_by_text(MADE_UP_NOTICE).count() > 0
        rec.shot(page, 900)
        _type_slowly(page, "#query", args.query, rec)
        page.get_by_role("button", name="Search").click()
        page.locator(".reasons-list").first.wait_for()
        rec.shot(page, 2000)

        reasons = page.locator(".reasons-list").first
        reasons.scroll_into_view_if_needed()
        reasons.evaluate("el => el.style.outline = '3px solid #f2b705'")
        rec.shot(page, 2200)
        reasons.evaluate("el => el.style.outline = ''")

        dismiss = page.get_by_role("button", name="Dismiss")
        if dismiss.count() > 1:
            dismiss.nth(1).scroll_into_view_if_needed()
            rec.shot(page, 900)
            dismiss.nth(1).click()
            page.wait_for_load_state()
            page.wait_for_timeout(600)
            rec.shot(page, 1600)

        page.goto(f"{base}/chat")
        if page.locator("#optin-adult").count():
            page.locator("#optin-adult").check()
            page.locator("#optin-region").check()
            page.locator("#optin-accept").check()
            page.get_by_role("button", name="Enable assistant").click()
            page.wait_for_load_state()
        rec.shot(page, 900)
        _type_slowly(page, "#chat-message", args.chat_message, rec)
        page.get_by_role("button", name="Send").click()
        page.wait_for_load_state()
        page.wait_for_timeout(args.chat_wait_ms)
        rec.shot(page, 3500)

        # The account only existed for the recording: delete it (no screenshot).
        if not args.keep_account:
            page.goto(f"{base}/profile")
            page.locator("#confirm-delete").fill("delete")
            page.get_by_role("button", name="Delete my account").click()
            page.wait_for_load_state()
        context.close()
        browser.close()

    out = frames_to_gif(rec.frames, rec.durations_ms, Path(args.out))
    total = sum(rec.durations_ms) / 1000
    print(f"Wrote {out} ({len(rec.frames)} frames, {total:.1f} s, {out.stat().st_size / 1e6:.1f} MB)")
    if made_up:
        print("This instance shows the made-up data notice: do not use this GIF as the README demo.", file=sys.stderr)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8010", help="the running instance")
    parser.add_argument("--out", required=True, help="where to write the GIF, for example docs/demo.gif")
    parser.add_argument("--query", default="python backend engineer, remote")
    parser.add_argument("--chat-message", default="Only show the remote ones that pay at least 30 lakh, please")
    parser.add_argument("--channel", default="chrome", help="browser channel; empty for Playwright's own Chromium")
    parser.add_argument("--gif-width", type=int, default=960)
    parser.add_argument("--chat-wait-ms", type=int, default=1500, help="extra wait for the assistant's answer")
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--headed", action="store_true", help="show the browser while recording")
    parser.add_argument("--keep-account", action="store_true", help="do not delete the account made for the recording")
    return parser.parse_args(argv)


if __name__ == "__main__":
    record(parse_args())
