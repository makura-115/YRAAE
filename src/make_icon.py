"""Generate a crisp multi-resolution terminal/spectrum icon (assets/yraae.ico & assets/yraae.png)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def draw_icon(size: int = 512) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Outer obsidian rounded square with crisp terminal cyan/green border
    pad = int(size * 0.05)
    rad = int(size * 0.18)
    d.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=rad,
        fill=(9, 12, 17, 255),
        outline=(54, 75, 104, 255),
        width=max(2, int(size * 0.024)),
    )

    # Subtle inner frame
    in_pad = int(size * 0.11)
    d.rounded_rectangle(
        [in_pad, in_pad, size - in_pad, size - in_pad],
        radius=int(rad * 0.65),
        fill=(14, 19, 28, 255),
        outline=(35, 48, 68, 255),
        width=max(1, int(size * 0.01)),
    )

    # Subtle horizontal grid lines
    for frac in (0.35, 0.55, 0.75):
        y = int(size * frac)
        d.line(
            [(int(size * 0.15), y), (int(size * 0.85), y)],
            fill=(26, 38, 56, 255),
            width=max(1, int(size * 0.006)),
        )

    # Dashed cyan crossover vertical line
    cx = int(size * 0.56)
    dash = max(4, int(size * 0.035))
    for y in range(int(size * 0.18), int(size * 0.82), dash * 2):
        d.line(
            [(cx, y), (cx, min(y + dash, int(size * 0.82)))],
            fill=(56, 189, 248, 220),
            width=max(2, int(size * 0.012)),
        )

    # Terminal segmented spectrum bars (left: amber DRY base, right: glowing phosphor green AI highs!)
    bar_heights = [0.28, 0.44, 0.58, 0.40, 0.50, 0.66, 0.54, 0.42, 0.30]
    n_bars = len(bar_heights)
    x0 = int(size * 0.17)
    x1 = int(size * 0.83)
    total_w = x1 - x0
    gap = max(2, int(total_w * 0.032))
    bar_w = int((total_w - gap * (n_bars - 1)) / n_bars)
    y_bot = int(size * 0.80)
    max_h = int(size * 0.56)

    for idx, h_frac in enumerate(bar_heights):
        bx0 = x0 + idx * (bar_w + gap)
        bx1 = bx0 + bar_w
        bh = int(max_h * h_frac)
        by0 = y_bot - bh

        if idx < 5:
            # Original low/mid bars (warm amber)
            col = (255, 176, 32, 235)
            d.rounded_rectangle([bx0, by0, bx1, y_bot], radius=max(2, bar_w // 6), fill=col)
        else:
            # AI-restored high-band bars (phosphor green with cyan top cap!)
            col = (57, 255, 136, 255)
            d.rounded_rectangle([bx0, by0, bx1, y_bot], radius=max(2, bar_w // 6), fill=col)
            cap_h = max(4, int(bh * 0.18))
            d.rounded_rectangle(
                [bx0, by0, bx1, min(y_bot, by0 + cap_h)],
                radius=max(2, bar_w // 6),
                fill=(56, 189, 248, 255),
            )

    # Top-left phosphor status dot
    dot_r = max(4, int(size * 0.032))
    dx = int(size * 0.21)
    dy = int(size * 0.21)
    d.ellipse([dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r], fill=(57, 255, 136, 255))

    return img


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img512 = draw_icon(512)
    png_path = ASSETS_DIR / "yraae.png"
    ico_path = ASSETS_DIR / "yraae.ico"
    img512.save(str(png_path))
    img512.save(
        str(ico_path),
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    print(f"Saved icon: {ico_path} ({ico_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
