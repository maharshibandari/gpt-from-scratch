"""Draw the loss curve as a PNG, using only the standard library.

matplotlib would be one line, but it is a heavy dependency for a single chart and
this repo's point is that nothing is hidden. A PNG is a few chunks of bytes around a
zlib-compressed raster, and a 5x7 bitmap font is enough for axis labels.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from typing import Dict, List, Sequence, Tuple

RGB = Tuple[int, int, int]

# 5x7 glyphs, one string per row, '1' is ink. Uppercase only: labels are upper-cased.
FONT: Dict[str, Sequence[str]] = {
    " ": ("00000",) * 7,
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "10001", "11001", "10101", "10011", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "01100", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "/": ("00001", "00001", "00010", "00100", "01000", "10000", "10000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
}


class Canvas:
    """A tiny RGB raster with just the drawing primitives this chart needs."""

    def __init__(self, width: int, height: int, background: RGB = (255, 255, 255)) -> None:
        self.width, self.height = width, height
        self.pixels = bytearray(bytes(background) * (width * height))

    def set(self, x: int, y: int, color: RGB) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 3
            self.pixels[i : i + 3] = bytes(color)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: RGB) -> None:
        for y in range(max(0, y0), min(self.height, y1)):
            for x in range(max(0, x0), min(self.width, x1)):
                self.set(x, y, color)

    def line(self, x0: int, y0: int, x1: int, y1: int, color: RGB, width: int = 1) -> None:
        """Bresenham, thickened by stamping a small square at every step."""
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        half = width // 2
        while True:
            if width <= 1:
                self.set(x0, y0, color)
            else:
                self.fill_rect(x0 - half, y0 - half, x0 - half + width, y0 - half + width, color)
            if x0 == x1 and y0 == y1:
                break
            err2 = 2 * err
            if err2 >= dy:
                err += dy
                x0 += sx
            if err2 <= dx:
                err += dx
                y0 += sy

    def text(self, x: int, y: int, text: str, color: RGB, scale: int = 1) -> None:
        cursor = x
        for char in text.upper():
            glyph = FONT.get(char, FONT[" "])
            for row, bits in enumerate(glyph):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        self.fill_rect(cursor + col * scale, y + row * scale,
                                       cursor + col * scale + scale,
                                       y + row * scale + scale, color)
            cursor += 6 * scale

    def save(self, path: str) -> None:
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)                                  # PNG filter type 0
            raw += self.pixels[y * stride : (y + 1) * stride]

        def chunk(tag: bytes, payload: bytes) -> bytes:
            return (struct.pack(">I", len(payload)) + tag + payload
                    + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(data)


INK = (32, 32, 38)
GRID = (226, 226, 232)
TRAIN_COLOR = (48, 104, 214)
VAL_COLOR = (222, 116, 32)


def plot_loss(records: List[dict], out_path: str, title: str = "",
              width: int = 960, height: int = 560) -> None:
    steps = [r["step"] for r in records]
    train = [r["train_loss"] for r in records]
    val = [r["val_loss"] for r in records]
    lo = math.floor(min(train + val) * 5) / 5
    hi = math.ceil(max(train + val) * 5) / 5
    if hi <= lo:
        hi = lo + 1.0
    max_step = max(steps) or 1

    left, right, top, bottom = 100, 40, 64, 76
    plot_w, plot_h = width - left - right, height - top - bottom

    canvas = Canvas(width, height)
    canvas.text(left, 24, title, INK, scale=2)

    for i in range(6):
        value = lo + (hi - lo) * i / 5
        y = int(top + plot_h - plot_h * (value - lo) / (hi - lo))
        canvas.line(left, y, left + plot_w, y, GRID, width=1)
        label = f"{value:.1f}"
        canvas.text(left - 12 - 6 * len(label), y - 3, label, INK)
    for i in range(6):
        step = int(max_step * i / 5)
        x = int(left + plot_w * i / 5)
        canvas.line(x, top, x, top + plot_h, GRID, width=1)
        label = str(step)
        canvas.text(x - 3 * len(label), top + plot_h + 10, label, INK)

    canvas.text(left + plot_w // 2 - 12, height - 34, "STEP", INK)
    canvas.text(16, top - 28, "LOSS", INK)

    def to_xy(step: float, loss: float) -> Tuple[int, int]:
        x = int(left + plot_w * step / max_step)
        y = int(top + plot_h - plot_h * (loss - lo) / (hi - lo))
        return x, y

    for i in range(1, len(records)):
        canvas.line(*to_xy(steps[i - 1], train[i - 1]), *to_xy(steps[i], train[i]),
                    TRAIN_COLOR, width=3)
        canvas.line(*to_xy(steps[i - 1], val[i - 1]), *to_xy(steps[i], val[i]),
                    VAL_COLOR, width=3)

    legend_x, legend_y = left + plot_w - 230, top + 16
    canvas.line(legend_x, legend_y + 3, legend_x + 24, legend_y + 3, TRAIN_COLOR, width=3)
    canvas.text(legend_x + 32, legend_y - 1, "TRAIN", INK)
    canvas.line(legend_x, legend_y + 23, legend_x + 24, legend_y + 23, VAL_COLOR, width=3)
    canvas.text(legend_x + 32, legend_y + 19, "VALIDATION", INK)

    canvas.save(out_path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Plot the loss curve from metrics.json")
    parser.add_argument("--metrics", default="runs/main/metrics.json")
    parser.add_argument("--out", default="docs/loss_curve.png")
    parser.add_argument("--title", default="TINY SHAKESPEARE, 3 LAYERS, 96 WIDE, 1500 STEPS")
    args = parser.parse_args(argv)
    with open(args.metrics, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    plot_loss(payload["records"], args.out, title=args.title)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
