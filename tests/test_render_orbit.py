import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageChops

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_orbit.py"


def test_capture_refuses_to_overwrite_frames(tmp_path: Path) -> None:
    original = tmp_path / "frame_000000.png"
    original.write_bytes(b"previous capture")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode != 0
    assert "Output directory must be new or empty" in result.stderr
    assert original.read_bytes() == b"previous capture"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Orbit capture requires CUDA")
def test_capture_renders_distinct_pngs_and_looping_gif(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output-dir",
            str(tmp_path),
            "--width",
            "160",
            "--height",
            "90",
            "--fps",
            "12",
            "--duration",
            "0.5",
            "--video",
            "gif",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    frames = sorted(tmp_path.glob("frame_*.png"))
    assert [frame.name for frame in frames] == [f"frame_{i:06d}.png" for i in range(6)]
    with Image.open(frames[0]) as first, Image.open(frames[-1]) as last:
        assert first.size == (160, 90)
        assert first.mode == "RGB"
        assert ImageChops.difference(first, Image.new("RGB", first.size, "white")).getbbox()
        assert ImageChops.difference(first, last).getbbox()
    with Image.open(tmp_path / "orbit.gif") as gif:
        assert gif.n_frames == len(frames)
        assert gif.info["loop"] == 0
        total_duration = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            total_duration += gif.info["duration"]
        assert total_duration == 500
