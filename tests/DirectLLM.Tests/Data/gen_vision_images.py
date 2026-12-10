"""Generates the vision test images (standard library only, so the pixels are exactly reproducible):

  vision_hello.png   480 x 128: "HELLO 123" in black block letters on white
  vision_shapes.png  320 x 224: a red disc on the left, a blue square on the right, on white
  vision_stripes.png 200 x 300: eight horizontal colour bands with a green diagonal (an odd size that resizes)

Run from the repository root: python tests/DirectLLM.Tests/Data/gen_vision_images.py
"""
import os
import struct
import zlib

# 5 x 7 glyphs, one string per row, '#' = ink.
FONT = {
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
}


def write_png(path, width, height, pixel):
    """pixel(x, y) -> (r, g, b); writes an 8-bit RGB PNG."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter: none
        for x in range(width):
            rows.extend(pixel(x, y))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def hello(x, y):
    text, scale, gap = "HELLO 123", 8, 8
    left, top = 24, 36
    cell = 5 * scale + gap
    cx, cy = x - left, y - top
    if cx < 0 or cy < 0 or cy >= 7 * scale:
        return (255, 255, 255)
    i, gx = divmod(cx, cell)
    if i >= len(text) or gx >= 5 * scale:
        return (255, 255, 255)
    return (0, 0, 0) if FONT[text[i]][cy // scale][gx // scale] == "#" else (255, 255, 255)


def shapes(x, y):
    if (x - 85) ** 2 + (y - 112) ** 2 <= 60 ** 2:
        return (220, 30, 30)
    if 180 <= x < 290 and 57 <= y < 167:
        return (30, 60, 220)
    return (255, 255, 255)


BANDS = [(255, 0, 0), (255, 128, 0), (255, 255, 0), (0, 160, 0), (0, 200, 255), (0, 0, 255), (128, 0, 160), (40, 40, 40)]


def stripes(x, y):
    if abs(x * 300 - y * 200) < 1500:
        return (0, 255, 0)
    return BANDS[y * len(BANDS) // 300]


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    write_png(os.path.join(here, "vision_hello.png"), 480, 128, hello)
    write_png(os.path.join(here, "vision_shapes.png"), 320, 224, shapes)
    write_png(os.path.join(here, "vision_stripes.png"), 200, 300, stripes)
