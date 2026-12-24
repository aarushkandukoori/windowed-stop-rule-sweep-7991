"""Tiny standard-library PNG plotting helpers.

Used by run_demo.py only when matplotlib is not installed, so the demo
still writes results/figure.png with nothing but the Python standard
library. Grayscale canvas, 5x7 bitmap font (rendered upper case), solid
and dashed lines, and simple open or filled markers.
"""

import math
import struct
import zlib

_GLYPHS = {
    "A": "01110,10001,10001,11111,10001,10001,10001",
    "B": "11110,10001,10001,11110,10001,10001,11110",
    "C": "01110,10001,10000,10000,10000,10001,01110",
    "D": "11110,10001,10001,10001,10001,10001,11110",
    "E": "11111,10000,10000,11110,10000,10000,11111",
    "F": "11111,10000,10000,11110,10000,10000,10000",
    "G": "01110,10001,10000,10111,10001,10001,01111",
    "H": "10001,10001,10001,11111,10001,10001,10001",
    "I": "01110,00100,00100,00100,00100,00100,01110",
    "J": "00111,00010,00010,00010,00010,10010,01100",
    "K": "10001,10010,10100,11000,10100,10010,10001",
    "L": "10000,10000,10000,10000,10000,10000,11111",
    "M": "10001,11011,10101,10101,10001,10001,10001",
    "N": "10001,10001,11001,10101,10011,10001,10001",
    "O": "01110,10001,10001,10001,10001,10001,01110",
    "P": "11110,10001,10001,11110,10000,10000,10000",
    "Q": "01110,10001,10001,10001,10101,10010,01101",
    "R": "11110,10001,10001,11110,10100,10010,10001",
    "S": "01111,10000,10000,01110,00001,00001,11110",
    "T": "11111,00100,00100,00100,00100,00100,00100",
    "U": "10001,10001,10001,10001,10001,10001,01110",
    "V": "10001,10001,10001,10001,10001,01010,00100",
    "W": "10001,10001,10001,10101,10101,10101,01010",
    "X": "10001,10001,01010,00100,01010,10001,10001",
    "Y": "10001,10001,01010,00100,00100,00100,00100",
    "Z": "11111,00001,00010,00100,01000,10000,11111",
    "0": "01110,10001,10011,10101,11001,10001,01110",
    "1": "00100,01100,00100,00100,00100,00100,01110",
    "2": "01110,10001,00001,00010,00100,01000,11111",
    "3": "11111,00010,00100,00010,00001,10001,01110",
    "4": "00010,00110,01010,10010,11111,00010,00010",
    "5": "11111,10000,11110,00001,00001,10001,01110",
    "6": "00110,01000,10000,11110,10001,10001,01110",
    "7": "11111,00001,00010,00100,01000,01000,01000",
    "8": "01110,10001,10001,01110,10001,10001,01110",
    "9": "01110,10001,10001,01111,00001,00010,01100",
    " ": "00000,00000,00000,00000,00000,00000,00000",
    ".": "00000,00000,00000,00000,00000,01100,01100",
    ",": "00000,00000,00000,00000,01100,00100,01000",
    "-": "00000,00000,00000,11111,00000,00000,00000",
    "(": "00010,00100,01000,01000,01000,00100,00010",
    ")": "01000,00100,00010,00010,00010,00100,01000",
    "<": "00010,00100,01000,10000,01000,00100,00010",
    ">": "01000,00100,00010,00001,00010,00100,01000",
    ":": "00000,01100,01100,00000,01100,01100,00000",
    "/": "00001,00001,00010,00100,01000,10000,10000",
    "=": "00000,00000,11111,00000,11111,00000,00000",
    "+": "00000,00100,00100,11111,00100,00100,00000",
    "?": "01110,10001,00001,00010,00100,00000,00100",
}
FONT = {ch: spec.split(",") for ch, spec in _GLYPHS.items()}


def text_width(s, scale=2):
    """Pixel width of a string in the 5x7 font (1 column gap between glyphs)."""
    return max(0, (6 * len(s) - 1) * scale)


def nice_step(span, target=5):
    """A 1/2/5 x 10^k tick step giving about `target` intervals over `span`."""
    raw = span / target
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * mag >= raw - 1e-12:
            return m * mag
    return 10.0 * mag


def ticks_and_labels(lo, hi, step):
    """Tick positions in [lo, hi] at multiples of step, with formatted labels."""
    k0 = math.ceil(lo / step - 1e-9)
    k1 = math.floor(hi / step + 1e-9)
    ticks = [k * step for k in range(k0, k1 + 1)]
    dec = max(0, -int(math.floor(math.log10(step) + 1e-12)))
    return ticks, [f"{t:.{dec}f}" for t in ticks]


def _dash_on(pos, pattern):
    m = pos % sum(pattern)
    for k, seg in enumerate(pattern):
        if m < seg:
            return k % 2 == 0
        m -= seg
    return False


def _inside(shape, dx, dy, r):
    if r <= 0:
        return False
    if shape == "o":
        return dx * dx + dy * dy <= r * r
    if shape == "s":
        return max(abs(dx), abs(dy)) <= 0.85 * r
    if shape == "d":
        return abs(dx) / 0.7 + abs(dy) <= 1.1 * r
    if shape == "^":
        return -r <= dy <= 0.75 * r and abs(dx) <= 0.6 * (dy + r)
    raise ValueError(f"unknown marker {shape!r}")


class Canvas:
    """8-bit grayscale raster, white background (255), black ink (0)."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray([255]) * (width * height)

    def set(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def _stamp(self, x, y, width, v):
        ix = int(round(x - (width - 1) / 2.0))
        iy = int(round(y - (width - 1) / 2.0))
        for yy in range(iy, iy + width):
            for xx in range(ix, ix + width):
                self.set(xx, yy, v)

    def polyline(self, pts, v=0, width=2, dash=None):
        """Connected line through pts; dash is an on/off pixel pattern or None."""
        dist = 0.0
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            seg = math.hypot(xb - xa, yb - ya)
            n = max(1, int(seg * 2))
            for i in range(n + 1):
                f = i / n
                if dash is None or _dash_on(dist + seg * f, dash):
                    self._stamp(xa + (xb - xa) * f, ya + (yb - ya) * f, width, v)
            dist += seg

    def marker(self, x, y, shape, r=6, filled=True, v=0):
        cx, cy = int(round(x)), int(round(y))
        for dy in range(-r - 1, r + 2):
            for dx in range(-r - 1, r + 2):
                if _inside(shape, dx, dy, r):
                    edge = filled or not _inside(shape, dx, dy, r - 2)
                    self.set(cx + dx, cy + dy, v if edge else 255)

    def text(self, x, y, s, scale=2, v=0, rotate=False):
        """Draw text with its top-left at (x, y).

        With rotate=True the text runs bottom to top (90 degrees counter
        clockwise) starting at (x, y), which is then the bottom-left corner.
        """
        x, y = int(round(x)), int(round(y))
        for k, ch in enumerate(s.upper()):
            glyph = FONT.get(ch, FONT["?"])
            for row, bits in enumerate(glyph):
                for col, bit in enumerate(bits):
                    if bit != "1":
                        continue
                    gx = (6 * k + col) * scale
                    gy = row * scale
                    for sy in range(scale):
                        for sx in range(scale):
                            if rotate:
                                self.set(x + gy + sy, y - gx - sx, v)
                            else:
                                self.set(x + gx + sx, y + gy + sy, v)

    def text_centered(self, cx, y, s, scale=2, v=0):
        self.text(cx - text_width(s, scale) / 2.0, y, s, scale, v)

    def save(self, path):
        """Write the canvas as a grayscale PNG file."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                        for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
               + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


class Axes:
    """A rectangular plot area on a Canvas with linear data coordinates."""

    def __init__(self, canvas, box, xlim, ylim):
        self.cv = canvas
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim

    def to_px(self, x, y):
        fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return (self.x0 + fx * (self.x1 - self.x0),
                self.y1 - fy * (self.y1 - self.y0))

    def frame(self):
        x0, y0, x1, y1 = self.x0, self.y0, self.x1, self.y1
        self.cv.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], width=1)

    def xticks(self, ticks, labels):
        for t, lab in zip(ticks, labels):
            px, _ = self.to_px(t, self.ylim[0])
            self.cv.polyline([(px, self.y1), (px, self.y1 + 6)], width=1)
            self.cv.text_centered(px, self.y1 + 12, lab, 2)

    def yticks(self, ticks, labels):
        for t, lab in zip(ticks, labels):
            _, py = self.to_px(self.xlim[0], t)
            self.cv.polyline([(self.x0 - 6, py), (self.x0, py)], width=1)
            self.cv.text(self.x0 - 10 - text_width(lab, 2), py - 7, lab, 2)

    def plot(self, xs, ys, dash=None, marker=None, filled=True, v=0, width=2):
        pts = [self.to_px(x, y) for x, y in zip(xs, ys)]
        self.cv.polyline(pts, v, width, dash)
        if marker:
            for px, py in pts:
                self.cv.marker(px, py, marker, 6, filled, v)

    def hline(self, y, v=0, width=1, dash=None):
        _, py = self.to_px(self.xlim[0], y)
        self.cv.polyline([(self.x0, py), (self.x1, py)], v, width, dash)

    def set_title(self, s):
        self.cv.text_centered((self.x0 + self.x1) / 2.0, self.y0 - 30, s, 2)

    def set_xlabel(self, s):
        self.cv.text_centered((self.x0 + self.x1) / 2.0, self.y1 + 40, s, 2)

    def set_ylabel(self, s, offset=95):
        mid = (self.y0 + self.y1) / 2.0
        self.cv.text(self.x0 - offset, mid + text_width(s, 2) / 2.0, s, 2, rotate=True)
