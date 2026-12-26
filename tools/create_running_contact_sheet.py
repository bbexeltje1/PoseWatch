#!/usr/bin/env python3
"""Create a multi-frame visual review sheet from a running-only GIF."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTURES = Path("captures")
PATTERN = re.compile(r"running-cycle-v(\d+(?:\.\d+)*)\.gif$")


def version_key(path: Path):
    match = PATTERN.search(path.name)
    return tuple(int(part) for part in match.group(1).split(".")) if match else (0,)


def load_samples(source: Path):
    with Image.open(source) as gif:
        frame_count = getattr(gif, "n_frames", 1)
        sample_count = min(8, frame_count)
        indices = sorted({
            round(i * (frame_count - 1) / max(1, sample_count - 1))
            for i in range(sample_count)
        })
        frames = []
        for index in indices:
            gif.seek(index)
            frame = gif.convert("RGB")
            frame.thumbnail((540, 520), Image.Resampling.LANCZOS)
            frames.append((index, frame.copy()))
    return frames, frame_count


def create_sheet(source: Path, output: Path, title: str):
    frames, frame_count = load_samples(source)
    if not frames:
        raise SystemExit(f"No frames found in {source}")

    cell_w = max(frame.width for _, frame in frames)
    cell_h = max(frame.height for _, frame in frames) + 32
    sheet = Image.new("RGB", (cell_w * 2, cell_h * 4), (13, 18, 27))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()

    for i, (frame_index, frame) in enumerate(frames):
        x = (i % 2) * cell_w
        y = (i // 2) * cell_h
        sheet.paste(frame, (x, y + 32))
        draw.text(
            (x + 12, y + 8),
            f"{title}  |  frame {frame_index + 1}/{frame_count}",
            fill=(235, 240, 248),
            font=font,
        )
    sheet.save(output, optimize=True)
    print(f"Created {output} from {source}: {len(frames)} sampled frames.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Create a contact sheet from the latest 30-frame diagnostic preview.",
    )
    args = parser.parse_args()
    CAPTURES.mkdir(parents=True, exist_ok=True)

    if args.fast:
        source = CAPTURES / "running-cycle-fast-preview.gif"
        if not source.exists():
            raise SystemExit(f"Fast preview GIF not found: {source}")
        create_sheet(
            source,
            CAPTURES / "running-cycle-fast-contact-sheet.png",
            "RUN FAST",
        )
        return

    gifs = sorted(CAPTURES.glob("running-cycle-v*.gif"), key=version_key)
    if not gifs:
        raise SystemExit("No versioned running-cycle GIF found in captures/.")
    source = gifs[-1]
    match = PATTERN.search(source.name)
    version = match.group(1) if match else "latest"
    output = CAPTURES / f"running-cycle-contact-sheet-v{version}.png"
    create_sheet(source, output, "RUN")
    (CAPTURES / "running-cycle-contact-sheet.png").write_bytes(output.read_bytes())


if __name__ == "__main__":
    main()
