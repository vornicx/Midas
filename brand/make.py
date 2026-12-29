"""Makes every piece of Midas's image: the hands of Michelangelo's "The Creation of Adam", drawn with characters.

    uv run --no-project --with pillow --with numpy --with fonttools --with brotli brand/make.py

`hands.png` is the detail of the fresco (about 1511, public domain), cut out and in greys. The hand on the right is
the one of Midas, so it is gold, and what it is about to touch is turning into gold too.
"""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "midas/web"
BLACK, CREAM, GOLD = (11, 11, 12), (240, 235, 224), (255, 184, 34)
CHARS = " .:-;=+xcsoeaXZOwqdbkAH8B#M&%@"
HANDS = Image.open(ROOT / "brand/hands.png").convert("LA")
GAP = (861, 277)  # between both fingers
TOUCHED = (810, 225, 857, 311)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    face = TTFont(ROOT / name)
    face.flavor = None
    data = io.BytesIO()
    face.save(data)
    data.seek(0)
    return ImageFont.truetype(data, size)


def mono(size: int) -> ImageFont.FreeTypeFont:
    return font("brand/mono.woff2", size)


def display(size: int) -> ImageFont.FreeTypeFont:
    return font("midas/web/display.woff2", size)


def view(size: tuple[int, int], box: tuple[int, int, int, int], turn: float = 0) -> tuple[np.ndarray, ...]:
    """Light, presence and gold (0 to 1) of a piece of the scene. The arms go on beyond the edges of the fresco."""
    pad = 700
    grey, there = (np.asarray(c, float) for c in HANDS.split())
    grey = np.pad(grey * there / 255, ((pad, pad), (pad, pad)))
    there = np.pad(there, ((pad, pad), (pad, pad)))
    for a in (grey, there):
        a[:, :pad], a[:, -pad:] = a[:, pad:pad + 1], a[:, -pad - 1:-pad]
    gold = Image.new("L", grey.shape[::-1])
    draw = ImageDraw.Draw(gold)
    draw.rectangle((pad + GAP[0], 0, *gold.size), fill=255)
    draw.ellipse([v + pad for v in TOUCHED], fill=255)
    out = []
    for layer in (Image.fromarray(grey.astype("uint8")), Image.fromarray(there.astype("uint8")), gold):
        layer = layer.rotate(turn, Image.BICUBIC, center=(pad + GAP[0], pad + GAP[1])).crop([v + pad for v in box])
        out.append(np.asarray(layer.resize(size, Image.BOX if size[0] < layer.width else Image.LANCZOS), float) / 255)
    light, there, gold = out
    return np.clip(light / np.maximum(there, .02), 0, 1), there, gold


def text(columns: int, box: tuple[int, int, int, int], turn: float = 0, line: float = 1.62) -> list[list[tuple[str, float, bool]]]:
    """The scene as rows of (character, light, is it gold). The ink of each character follows the light."""
    rows = round(columns * (box[3] - box[1]) / (box[2] - box[0]) / line)
    light, there, gold = view((columns, rows), box, turn)
    face = mono(50)
    ink = []
    for c in CHARS:
        cell = Image.new("L", (30, 60))
        ImageDraw.Draw(cell).text((0, 46), c, font=face, fill=255, anchor="ls")
        ink.append(np.asarray(cell, float).mean())
    order = np.argsort(ink)
    ink = np.array(ink)[order] / max(ink)
    chars = "".join(CHARS[i] for i in order)
    chance = np.random.default_rng(4)
    out = []
    for y in range(rows):
        row = []
        for x in range(columns):
            if there[y, x] < .5:
                row.append((" ", 0.0, False))
                continue
            v = (.18 + .82 * light[y, x] ** .85) * min(1, there[y, x] * 1.2)
            i = int(np.abs(ink - .1 - .9 * v).argmin()) + int(chance.integers(-1, 2))
            row.append((chars[min(max(i, 1), len(chars) - 1)], v, bool(gold[y, x] > .5)))
        out.append(row)
    return out


def smooth(size: int, box: tuple[int, int, int, int], turn: float, dark: float = .42) -> Image.Image:
    """The same scene without characters, for sizes where they would only be a stain."""
    light, there, gold = (a[..., None] for a in view((size, size), box, turn))
    colour = (np.array(CREAM) * (1 - gold) + np.array(GOLD) * gold) * (dark + (1 - dark) * light ** .75)
    return Image.fromarray((colour * there + np.array(BLACK) * (1 - there)).clip(0, 255).astype("uint8"))


def art(width: int, columns: int, box: tuple[int, int, int, int], turn: float = 0, dim: float = .4, line: float = 1.62) -> Image.Image:
    rows = text(columns, box, turn, line)
    face = mono(32)
    w = face.getlength("M")
    out = Image.new("RGB", (round(w * columns), round(w * line * len(rows))), BLACK)
    draw = ImageDraw.Draw(out)
    for y, row in enumerate(rows):
        for x, (c, v, gold) in enumerate(row):
            if c != " ":
                v = dim + (1 - dim) * v
                colour = tuple(round(a * v + b * (1 - v)) for a, b in zip(GOLD if gold else CREAM, BLACK))
                draw.text((x * w, y * w * line + w * (line / 2 + .55)), c, font=face, fill=colour, anchor="ls")
    return out.resize((width, round(width * (box[3] - box[1]) / (box[2] - box[0]))), Image.LANCZOS)


# ---- the icon ------------------------------------------------------------------------------------

def square(half: int, down: int = 0, right: int = 0) -> tuple[int, int, int, int]:
    x, y = GAP[0] + right, GAP[1] + down
    return x - half, y - half, x + half, y + half


def icon(size: int, margin: float = 0) -> Image.Image:
    """Characters over a faint glow of the hands, or the hands alone when it is small. macOS wants air around."""
    side = round(size * (1 - 2 * margin))
    if side > 100:
        box = square(244, 16)
        glow = np.array(BLACK) + (np.asarray(smooth(1024, box, 17, .25), float) - np.array(BLACK)) * .34
        picture = Image.fromarray(np.maximum(np.asarray(art(1024, 66, box, 17, .45), float), glow).astype("uint8"))
        picture = picture.resize((side, side), Image.LANCZOS)
    else:
        picture = smooth(side, square(210, 16), 17)
    mask = Image.new("L", (side * 4, side * 4))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, side * 4 - 1, side * 4 - 1), radius=side * .9, fill=255)
    out = Image.new("RGBA", (size, size))
    out.paste(picture, ((size - side) // 2,) * 2, mask.resize((side, side), Image.LANCZOS))
    return out


def png(image: Image.Image) -> bytes:
    data = io.BytesIO()
    image.save(data, "PNG", optimize=True)
    return data.getvalue()


def ico() -> bytes:
    """Windows icon: small sizes as bitmaps, that every program reads, and 256 (written as 0) as a PNG."""
    parts = []
    for size in (16, 20, 24, 32, 40, 48, 64):
        pixels = np.asarray(icon(size))[::-1, :, [2, 1, 0, 3]].tobytes()
        mask = bytes((size + 31) // 32 * 4 * size)
        parts.append((size, struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, len(pixels), 0, 0, 0, 0) + pixels + mask))
    parts.append((0, png(icon(256))))
    out, at = struct.pack("<HHH", 0, 1, len(parts)), 6 + 16 * len(parts)
    for size, data in parts:
        out += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(data), at)
        at += len(data)
    return out + b"".join(data for _, data in parts)


def icns() -> bytes:
    """macOS icon: a table of PNGs, each with the name of its size."""
    parts = b""
    for name, size in ((b"icp4", 16), (b"ic11", 32), (b"icp5", 32), (b"ic12", 64), (b"ic07", 128), (b"ic08", 256), (b"ic13", 256), (b"ic09", 512)):
        data = png(icon(size, .0977))
        parts += name + struct.pack(">I", len(data) + 8) + data
    return b"icns" + struct.pack(">I", len(parts) + 8) + parts


# ---- pictures ------------------------------------------------------------------------------------

SCENE = (0, 46, 1518, 500)


def rounded(image: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", (image.width * 2, image.height * 2))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, mask.width - 1, mask.height - 1), radius=radius * 2, fill=255)
    out = image.convert("RGBA")
    out.putalpha(mask.resize(image.size, Image.LANCZOS))
    return out


def banner() -> Image.Image:
    out = art(2000, 250, SCENE)
    draw = ImageDraw.Draw(out)
    draw.text((985, 560), "Midas", font=display(176), fill=CREAM, anchor="ms")
    return out


def social() -> Image.Image:
    """For the link previews of GitHub and social networks."""
    out = Image.new("RGB", (1280, 640), BLACK)
    out.paste(art(1280, 170, SCENE), (0, 0))
    draw = ImageDraw.Draw(out)
    draw.text((64, 548), "Midas", font=display(150), fill=CREAM, anchor="ls")
    draw.text((400, 503), "Memory and protection for your AI agents", font=display(46), fill=GOLD, anchor="ls")
    draw.text((400, 547), "On your computer. No LLM, no cost per message.", font=display(34), fill=(172, 167, 156), anchor="ls")
    return out


def terminal() -> str:
    """For the terminal: `<` starts the gold and `>` ends it (the characters above do not use them)."""
    out = []
    for row in text(76, (300, 90, 1380, 480), line=2.05):
        said, gold = "", False
        for c, _, is_gold in row:
            if c != " " and is_gold != gold:
                said, gold = said + ("<" if is_gold else ">"), is_gold
            said += c
        out.append((said + (">" if gold else "")).rstrip())
    return "\n".join(out).strip("\n") + "\n"


def write(name: str, data: bytes | str | Image.Image, **options: object) -> None:
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, Image.Image):
        data.save(path, **options)
    else:
        path.write_bytes(data.encode() if isinstance(data, str) else data)
    print(f"{path.stat().st_size / 1000:7.1f} kB  {name}")


def main() -> None:
    for size in (64, 256, 512):
        write(f"midas/web/icon-{size}.png", png(icon(size)))
    write("mcpb/icon.png", png(icon(512)))
    write("midas/web/midas.ico", ico())
    write("midas/web/midas.icns", icns())
    write("midas/web/hands.webp", art(1720, 215, SCENE), quality=82, method=6)
    write("midas/web/hands.txt", terminal())
    write("docs/brand/banner.png", rounded(banner(), 36).quantize(128, Image.Quantize.FASTOCTREE), optimize=True)
    write("docs/brand/social.png", social(), optimize=True)
    for n in (1, 2):  # normal and high density
        side = art(164 * n, 40, (GAP[0] - 190, GAP[1] - 300, GAP[0] + 190, GAP[1] + 428), 74).crop((0, 0, 164 * n, 314 * n))
        ImageDraw.Draw(side).text((82 * n, 292 * n), "Midas", font=display(40 * n), fill=CREAM, anchor="ms")
        write(f"installers/windows/side-{n}.bmp", side)
        corner = Image.new("RGB", (55 * n, 55 * n), "white")
        small = icon(55 * n)
        corner.paste(small, (0, 0), small)
        write(f"installers/windows/corner-{n}.bmp", corner)


if __name__ == "__main__":
    main()
