"""Render one camera orbit around a 3DGS PLY without opening a viewer window."""

import argparse
import math
import shutil
import subprocess
from pathlib import Path

import torch
from PIL import Image

from warpgs.model import GaussianModel
from warpgs.ply import load_ply
from warpgs.renderers import WarpRenderer

DEFAULT_PLY = Path(__file__).resolve().parents[1] / "assets" / "models" / "final.ply"


def camera_matrix(target: torch.Tensor, radius: float, azimuth: float, elevation: float, up_axis: str) -> torch.Tensor:
    up = target.new_tensor([0, 0, 1] if up_axis == "z" else [0, 1, 0])
    start = target.new_tensor([1, 0, 0])
    tangent = torch.linalg.cross(up, start)
    outward = math.cos(elevation) * (math.cos(azimuth) * start + math.sin(azimuth) * tangent) + math.sin(elevation) * up
    eye = target + radius * outward

    # The rasterizer expects OpenCV camera axes: right, down, forward.
    forward = -outward
    right = torch.linalg.cross(forward, up)
    right /= torch.linalg.vector_norm(right)
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack((right, down, forward))
    w2c = torch.eye(4, dtype=target.dtype, device=target.device)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = -(rotation @ eye)
    return w2c


@torch.no_grad()
def render_frames(args: argparse.Namespace, frame_count: int) -> None:
    scene = load_ply(args.ply)
    means = scene["means"]
    if len(means) == 0 or not torch.isfinite(means).all():
        raise ValueError("The PLY must contain nonempty, finite Gaussian positions.")

    focal = (args.height / 2) / math.tan(math.radians(40.0) / 2)
    # Use visible splats to frame the orbit; the bundled model has faint, distant outliers.
    visible = means[scene["opacities"] >= 0.01]
    framing_points = visible if len(visible) else means
    target = torch.tensor(args.center, dtype=means.dtype) if args.center else framing_points.quantile(0.5, dim=0)
    if args.radius is None:
        extent = torch.linalg.vector_norm(framing_points - target, dim=1).quantile(0.99).item()
        half_fov = math.atan(min(args.width, args.height) / (2 * focal))
        radius = max(0.1, 1.05 * extent / math.sin(half_fov))
    else:
        radius = args.radius

    # load_ply returns physical values; GaussianModel stores log scales and logits.
    model = (
        GaussianModel(
            means=means,
            quats=scene["quats"],
            scales=scene["scales"].log(),
            opacities=scene["opacities"].logit(eps=1e-7),
            colors=scene["colors"].logit(eps=1e-7),
        )
        .requires_grad_(False)
        .to("cuda")
    )
    intrinsics = torch.tensor([[focal, 0, args.width / 2], [0, focal, args.height / 2], [0, 0, 1]], dtype=torch.float32)
    background = torch.ones(3, dtype=torch.float32)
    renderer = WarpRenderer()
    azimuth = math.radians(args.azimuth)
    elevation = math.radians(args.elevation)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Rendering {frame_count} frames at {args.width}x{args.height}, orbit radius {radius:.2f}", flush=True)
    for index in range(frame_count):
        # Exclude the 360-degree endpoint so the loop has no repeated frame.
        angle = azimuth + math.tau * index / frame_count
        view = camera_matrix(target, radius, angle, elevation, args.up_axis).to("cuda")
        image = renderer.render(model, view, intrinsics, args.height, args.width, background).image
        rgb = (image.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        Image.fromarray(rgb).save(args.output_dir / f"frame_{index:06d}.png")
        if index == 0 or (index + 1) % args.fps == 0 or index + 1 == frame_count:
            print(f"  {index + 1}/{frame_count} frames", flush=True)


def write_gif(output_dir: Path, frame_count: int, fps: int) -> None:
    def load_frame(index: int) -> Image.Image:
        with Image.open(output_dir / f"frame_{index:06d}.png") as image:
            return image.quantize()

    # GIF stores centiseconds. Round timestamps rather than each delay to prevent drift.
    timestamps = [round(100 * index / fps) for index in range(frame_count + 1)]
    durations = [10 * (end - start) for start, end in zip(timestamps[:-1], timestamps[1:], strict=True)]
    load_frame(0).save(
        output_dir / "orbit.gif",
        save_all=True,
        append_images=(load_frame(index) for index in range(1, frame_count)),
        duration=durations if frame_count > 1 else durations[0],
        loop=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ply", type=Path, default=DEFAULT_PLY, help="Trained 3DGS model")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/orbit-demo"), help="New or empty output directory")
    parser.add_argument("--width", type=int, default=1280, help="Frame width in pixels")
    parser.add_argument("--height", type=int, default=720, help="Frame height in pixels")
    parser.add_argument("--fps", type=int, default=30, help="Playback frames per second")
    parser.add_argument("--duration", type=float, default=12, help="Seconds per orbit")
    parser.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Look-at point (auto if omitted)")
    parser.add_argument("--radius", type=float, help="Distance from the look-at point (auto if omitted)")
    parser.add_argument("--azimuth", type=float, default=45, help="Starting azimuth in degrees, measured from +X")
    parser.add_argument("--elevation", type=float, default=25, help="Camera elevation in degrees")
    parser.add_argument("--up-axis", choices=("z", "y"), default="z", help="World up axis (Z for NeRF Synthetic)")
    parser.add_argument("--video", choices=("gif", "mp4"), help="Also encode an animation from the PNG frames")
    args = parser.parse_args()

    if min(args.width, args.height, args.fps) <= 0:
        parser.error("--width, --height and --fps must be positive")
    frame_total = args.fps * args.duration
    if not math.isfinite(frame_total) or round(frame_total) < 1:
        parser.error("--duration must be finite and long enough for at least one frame")
    if not (-90 < args.elevation < 90) or not math.isfinite(args.azimuth):
        parser.error("--elevation must be between -90 and 90; --azimuth must be finite")
    if args.radius is not None and (not math.isfinite(args.radius) or args.radius <= 0):
        parser.error("--radius must be finite and positive")
    if args.center and not all(map(math.isfinite, args.center)):
        parser.error("--center must contain finite coordinates")
    if not args.ply.is_file():
        parser.error(f"PLY file not found: {args.ply}")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error(f"Output directory must be new or empty: {args.output_dir}")
    if args.video == "gif" and args.fps > 50:
        parser.error("--video gif supports up to 50 fps; use a lower --fps")
    ffmpeg = None
    if args.video == "mp4":
        if args.width % 2 or args.height % 2:
            parser.error("--video mp4 requires even width and height (yuv420p)")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            parser.error("--video mp4 requires FFmpeg on PATH; omit --video for PNG or use --video gif")
    if not torch.cuda.is_available():
        parser.error("An NVIDIA GPU with CUDA-enabled PyTorch is needed to render the orbit")

    frame_count = round(frame_total)
    try:
        render_frames(args, frame_count)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not render orbit: {error}\n")
    print(f"PNG frames: {args.output_dir}", flush=True)
    if args.video == "gif":
        write_gif(args.output_dir, frame_count, args.fps)
        print(f"GIF: {args.output_dir / 'orbit.gif'}")
    elif ffmpeg is not None:
        try:
            # fmt: off
            subprocess.run(
                [str(Path(ffmpeg).resolve()), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                 "-framerate", str(args.fps), "-start_number", "0", "-i", "frame_%06d.png", "-c:v", "libx264",
                 "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "orbit.mp4"],
                cwd=args.output_dir, check=True,
            )
            # fmt: on
        except (OSError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"Could not encode MP4; PNG frames remain in {args.output_dir}: {error}\n")
        print(f"MP4: {args.output_dir / 'orbit.mp4'}")


if __name__ == "__main__":
    main()
