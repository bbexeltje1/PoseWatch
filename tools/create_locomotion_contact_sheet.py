from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTURES = Path("captures")
GIF_PATTERN = re.compile(r"four-gait-comparison-v(\d+(?:\.\d+)*)\.gif$")


def version_key(path: Path) -> tuple[int, ...]:
    match = GIF_PATTERN.search(path.name)
    return tuple(int(part) for part in match.group(1).split(".")) if match else (0,)


def main() -> None:
    gifs = sorted(CAPTURES.glob("four-gait-comparison-v*.gif"), key=version_key)
    if not gifs:
        raise SystemExit("No versioned four-gait comparison GIF found in captures/.")
    source = gifs[-1]
    match = GIF_PATTERN.search(source.name)
    version = match.group(1) if match else "latest"

    with Image.open(source) as gif:
        frame_count = getattr(gif, "n_frames", 1)
        sample_count = min(8, frame_count)
        indices = sorted({round(i * (frame_count - 1) / max(1, sample_count - 1)) for i in range(sample_count)})
        frames = []
        for index in indices:
            gif.seek(index)
            frame = gif.convert("RGB")
            frame.thumbnail((768, 512), Image.Resampling.LANCZOS)
            frames.append((index, frame.copy()))

    cell_w = max(frame.width for _, frame in frames)
    cell_h = max(frame.height for _, frame in frames) + 34
    sheet = Image.new("RGB", (cell_w * 2, cell_h * 4), (13, 18, 27))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (frame_index, frame) in enumerate(frames):
        x = (i % 2) * cell_w
        y = (i // 2) * cell_h
        sheet.paste(frame, (x, y + 34))
        draw.text((x + 12, y + 8), f"{source.name}  |  frame {frame_index + 1}/{frame_count}", fill=(235, 240, 248), font=font)

    versioned = CAPTURES / f"four-gait-contact-sheet-v{version}.png"
    stable = CAPTURES / "four-gait-contact-sheet.png"
    sheet.save(versioned, optimize=True)
    sheet.save(stable, optimize=True)
    print(f"Created visual review sheets from {source}: {versioned} ({len(indices)} samples)")


if __name__ == "__main__":
    main()
