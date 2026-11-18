"""The Feynt icon: a feint - a ghost chevron moves ahead of a solid one.

The draft proposes a move, the target model confirms it. Drawn on a macOS-style rounded
square, one colour plus a translucent copy.
"""
from pathlib import Path
import sys

from PIL import Image, ImageDraw

S = 1024
BG_TOP = (24, 26, 34)
BG_BOTTOM = (13, 14, 19)
ACCENT = (108, 168, 255)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
grad = Image.new("RGBA", (S, S))
gd = ImageDraw.Draw(grad)
for y in range(S):
    t = y / (S - 1)
    gd.line([(0, y), (S, y)], fill=tuple(
        int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM)) + (255,))

# Rounded-square mask in macOS Big Sur proportions: a radius of about 22% of the side.
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.225), fill=255)
img.paste(grad, (0, 0), mask)

def chevron(draw, cx, cy, half_w, half_h, thickness, colour):
    """A ">" chevron as two thick lines with rounded joints."""
    draw.line([(cx - half_w, cy - half_h), (cx + half_w, cy)],
              fill=colour, width=thickness, joint="curve")
    draw.line([(cx + half_w, cy), (cx - half_w, cy + half_h)],
              fill=colour, width=thickness, joint="curve")
    for point in ((cx - half_w, cy - half_h), (cx + half_w, cy), (cx - half_w, cy + half_h)):
        r = thickness // 2
        draw.ellipse([point[0] - r, point[1] - r, point[0] + r, point[1] + r], fill=colour)

layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(layer)
half_w, half_h, thick = int(S * 0.115), int(S * 0.175), int(S * 0.075)
# The ghost chevron in front: the proposed move, not yet confirmed.
chevron(d, int(S * 0.60), S // 2, half_w, half_h, thick, ACCENT + (140,))
# The solid one behind: what the target model confirmed.
chevron(d, int(S * 0.42), S // 2, half_w, half_h, thick, ACCENT + (255,))
img.alpha_composite(layer)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/feynt-icon/icon_1024.png")
img.save(out)
print("wrote", out)
