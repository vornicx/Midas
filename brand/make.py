"""Makes every piece of Midas's image: the hand of Midas, in gold, drawn with characters.

    uv run --no-project --with pillow --with numpy --with fonttools --with brotli brand/make.py

`hands.png` is a detail of "The Creation of Adam" (about 1511), cut out and in greys. The hand on the right is the one of
Midas, so it is gold, and what it is about to touch is turning into gold too. The other hands (see
GESTURES) keep the light in red, the gold in green and the outline in alpha. All the works are in the public domain.
"""
from __future__ import annotations

import io
import json
import struct
from functools import cache
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "midas/web"
BLACK, CREAM, GOLD = (11, 11, 12), (240, 235, 224), (255, 184, 34)
CHARS = " .:-;=+xcsoeaXZOwqdbkAH8B#M&%@"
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
    return font("midas/web/mono.woff2", size)


def display(size: int) -> ImageFont.FreeTypeFont:
    return font("midas/web/display.woff2", size)


Box = tuple[int, int, int, int]


def view(size: tuple[int, int], box: Box, turn: float = 0) -> tuple[np.ndarray, ...]:
    """Light, presence and gold (0 to 1) of a piece of the scene of the hands."""
    pad = 700  # the arms go on beyond the edges of the fresco
    light, there = (np.asarray(c, float) for c in Image.open(ROOT / "brand/hands.png").convert("LA").split())
    data = np.pad(np.dstack([light * there / 255, there]), ((pad, pad), (pad, pad), (0, 0)))
    data[:, :pad], data[:, -pad:] = data[:, pad:pad + 1], data[:, -pad - 1:-pad]
    gold = Image.new("L", data.shape[1::-1])
    draw = ImageDraw.Draw(gold)
    draw.rectangle((pad + GAP[0], 0, *gold.size), fill=255)
    draw.ellipse([v + pad for v in TOUCHED], fill=255)
    out = []
    for layer in (Image.fromarray(data[..., 0].astype("uint8")), Image.fromarray(data[..., 1].astype("uint8")), gold):
        if turn:
            layer = layer.rotate(turn, Image.BICUBIC, center=(pad + GAP[0], pad + GAP[1]))
        layer = layer.crop([v + pad for v in box])
        out.append(np.asarray(layer.resize(size, Image.BOX if size[0] < layer.width else Image.LANCZOS), float) / 255)
    light, there, golden = out
    return np.clip(light / np.maximum(there, .02), 0, 1), there, golden


@cache
def ramp() -> tuple[str, np.ndarray]:
    """The characters from the one with less ink to the one with more, and how much each has (0 to 1)."""
    face, ink = mono(50), []
    for c in CHARS:
        cell = Image.new("L", (30, 60))
        ImageDraw.Draw(cell).text((0, 46), c, font=face, fill=255, anchor="ls")
        ink.append(np.asarray(cell, float).mean())
    order = np.argsort(ink)
    return "".join(CHARS[i] for i in order), np.array(ink)[order] / max(ink)


Rows = list[list[tuple[str, float, bool]]]


def ink(light: np.ndarray, there: np.ndarray, gold: np.ndarray) -> Rows:
    """Rows of (character, light, is it gold). The ink of each character follows the light."""
    chars, weight = ramp()
    chance = np.random.default_rng(4)
    out = []
    for y in range(light.shape[0]):
        row = []
        for x in range(light.shape[1]):
            if not there[y, x]:
                row.append((" ", 0.0, False))
                continue
            i = int(np.abs(weight - .1 - .9 * light[y, x]).argmin()) + int(chance.integers(-1, 2))
            row.append((chars[min(max(i, 1), len(chars) - 1)], float(light[y, x]), bool(gold[y, x] > .5)))
        out.append(row)
    return out


def text(columns: int, box: Box, turn: float = 0, line: float = 1.62) -> Rows:
    rows = round(columns * (box[3] - box[1]) / (box[2] - box[0]) / line)
    light, there, gold = view((columns, rows), box, turn)
    return ink((.18 + .82 * light ** .85) * np.minimum(1, there * 1.2), there >= .5, gold)


def gesture(name: str, rows: int, line: float = 1.36) -> Rows:
    """One of the other hands. The lines between the fingers win over the light beside them, and stay empty."""
    picture = Image.open(ROOT / f"brand/{name}.webp").convert("RGBA")
    light, gold, _, there = (np.asarray(c, float) / 255 for c in picture.split())
    cell = picture.height / rows / line
    size = (round(picture.width / cell), rows)
    side = max(3, int(cell * .45) | 1)
    thin = np.asarray(Image.fromarray((light * 255).astype("uint8")).filter(ImageFilter.MinFilter(side)), float) / 255

    def small(a: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(a.astype("float32")).resize(size, Image.BOX), float)

    area = small(there)
    light = small((.45 * light + .55 * thin) * there) / np.maximum(area, .02)
    low, high = np.percentile(light[area > .5], [6, 96])
    light = np.clip((light - low) / (high - low), 0, 1)
    light = .6 * light * light * (3 - 2 * light) + .4 * light
    return ink(light, (area >= .45) & (light >= .045), small(gold * there) / np.maximum(area, .02))


def smooth(size: int | tuple[int, int], box: Box, turn: float, dark: float = .42) -> Image.Image:
    """The same scene without characters, for sizes where they would only be a stain."""
    light, there, gold = (a[..., None] for a in view(size if isinstance(size, tuple) else (size, size), box, turn))
    colour = (np.array(CREAM) * (1 - gold) + np.array(GOLD) * gold) * (dark + (1 - dark) * light ** .75)
    return Image.fromarray((colour * there + np.array(BLACK) * (1 - there)).clip(0, 255).astype("uint8"))


def paint(rows: Rows, size: tuple[int, int] | int, dim: float = .4, line: float = 1.62) -> Image.Image:
    face = mono(32)
    w = face.getlength("M")
    out = Image.new("RGB", (round(w * len(rows[0])), round(w * line * len(rows))), BLACK)
    draw = ImageDraw.Draw(out)
    for y, row in enumerate(rows):
        for x, (c, v, gold) in enumerate(row):
            if c != " ":
                v = dim + (1 - dim) * v
                colour = tuple(round(a * v + b * (1 - v)) for a, b in zip(GOLD if gold else CREAM, BLACK))
                draw.text((x * w, y * w * line + w * (line / 2 + .55)), c, font=face, fill=colour, anchor="ls")
    return out.resize((size, round(size * out.height / out.width)) if isinstance(size, int) else size, Image.LANCZOS)


def art(width: int, columns: int, box: Box, turn: float = 0, dim: float = .4) -> Image.Image:
    return paint(text(columns, box, turn), (width, round(width * (box[3] - box[1]) / (box[2] - box[0]))), dim)


# ---- the icon ------------------------------------------------------------------------------------

def square(half: int, down: int = 0, right: int = 0) -> Box:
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
# The hand of Midas, in gold, in other drawings. The rows of characters each one has in the app.
GESTURES = {
    "book": 46,  # keeps what was written. Dürer, "Hands with Bible" (1506)
    "finger": 46,  # wait. Leonardo, "Saint John the Baptist (Bacchus)" (about 1513)
    "apple": 48,  # gives back. Dürer, "Arm of Eve" (1507)
    "ring": 42,  # adjusts. Dürer, "Hands of the Christ child" (1506)
    "rest": 34,  # nothing to do. Leonardo, "Mona Lisa" (about 1503)
    "open": 30,  # empty. Leonardo, "Study of hands" (about 1474)
}


def marked(rows: Rows) -> str:
    """As text: `<` starts the gold and `>` ends it (the characters above do not use them)."""
    out = []
    for row in rows:
        said, gold = "", False
        for c, _, is_gold in row:
            if c != " " and is_gold != gold:
                said, gold = said + ("<" if is_gold else ">"), is_gold
            said += c
        out.append((said + (">" if gold else "")).rstrip())
    return "\n".join(out)


def script() -> str:
    """The drawings for the app, that paints them with real characters."""
    drawings = {"hands": (1.62, text(215, SCENE))} | {name: (1.36, gesture(name, rows)) for name, rows in GESTURES.items()}
    data = {name: {"line": line, "columns": len(rows[0]), "rows": marked(rows).split("\n")} for name, (line, rows) in drawings.items()}
    return ("// Made by brand/make.py. In the rows, `<` starts the gold and `>` ends it.\n"
            f"const RAMP = {json.dumps(ramp()[0])};\nconst DRAWINGS = {json.dumps(data, indent=0)};\n")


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


def three() -> Image.Image:
    """What Midas does, for the README."""
    whole = Image.new("RGBA", (2000, 640))
    for n, (name, rows, width, at, title, said) in enumerate((
            ("book", 48, 640, (10, 74), "Remember", "what matters, word for word"),
            ("finger", 88, 330, (170, 40), "Protect", "wait, before something is lost"),
            ("apple", 80, 425, (130, 34), "Recover", "what a command deleted"))):
        card = Image.new("RGB", (650, 640), BLACK)
        picture = paint(gesture(name, rows), width, .3, 1.36)
        card.paste(picture, at)
        shade = np.asarray(card, float)
        shade[380:500] = BLACK + (shade[380:500] - BLACK) * np.linspace(1, 0, 120)[:, None, None]
        shade[500:] = BLACK
        card = Image.fromarray(shade.astype("uint8"))
        draw = ImageDraw.Draw(card)
        draw.text((36, 572), title, font=display(84), fill=CREAM, anchor="ls")
        draw.text((38, 614), said, font=display(34), fill=GOLD, anchor="ls")
        whole.paste(rounded(card, 32), (n * 675, 0))
    return whole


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
    write("midas/web/art.js", script())
    write("midas/web/hands.txt", marked(text(76, (300, 90, 1380, 480), line=2.05)).strip("\n") + "\n")
    write("docs/brand/banner.png", rounded(banner(), 36).quantize(128, Image.Quantize.FASTOCTREE), optimize=True)
    write("docs/brand/three.png", three().quantize(200, Image.Quantize.FASTOCTREE), optimize=True)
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
