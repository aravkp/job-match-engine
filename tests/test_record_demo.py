"""scripts/record_demo.py: the GIF writer and the arguments (the browser run itself is for the author)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageSequence

from scripts.record_demo import frames_to_gif, parse_args

ROOT = Path(__file__).resolve().parent.parent


def test_frames_become_a_looping_gif_with_per_frame_durations(tmp_path: Path) -> None:
    frames = [Image.new("RGB", (64, 40), color) for color in ("white", "navy", "gold")]
    out = frames_to_gif(frames, [500, 1200, 3000], tmp_path / "nested" / "demo.gif")
    with Image.open(out) as gif:
        assert gif.format == "GIF" and gif.info.get("loop") == 0
        durations = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
    assert durations == [500, 1200, 3000]


def test_frames_and_durations_must_match() -> None:
    with pytest.raises(ValueError, match="one duration per frame"):
        frames_to_gif([Image.new("RGB", (4, 4))], [100, 200], Path("unused.gif"))
    with pytest.raises(ValueError):
        frames_to_gif([], [], Path("unused.gif"))


def test_the_output_path_is_required_so_a_preview_run_never_lands_in_docs(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args([])
    args = parse_args(["--out", str(tmp_path / "x.gif")])
    assert args.base_url == "http://localhost:8010" and args.channel == "chrome"


def test_importing_the_script_does_not_need_playwright() -> None:
    """CI does not install the demo group: the script must import with playwright missing."""
    code = "import sys; sys.modules['playwright'] = None; import scripts.record_demo; print('ok')"
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
