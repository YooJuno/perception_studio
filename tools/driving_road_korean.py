"""Observations of horizontal signal heads in Korean footage. No traffic movement inference."""
from functools import lru_cache
import re

import cv2
import numpy as np

if __package__:
    from .driving_road_text import recognize_row
else:
    from driving_road_text import recognize_row


def horizontal_lamp(rgb):
    """Return the color of a single lit position, plus evidence, never a turn instruction.

    The inputs are tight D-FINE crops. A green light near 5/8 can occupy the third
    position of a four-section housing. Its shape and direction remain unresolved.
    """
    h, w = rgb.shape[:2]
    if h < 12 or w < 32:
        return "unknown", "small"
    if not 1.95 <= w/h <= 4.7:
        return "unknown", "shape"
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    if np.mean(val < 110) < .32:
        return "unknown", "pixels"
    bright = (sat >= 60) & (val >= 132)
    colors = (("red", (hue <= 11) | (hue >= 169)),
              ("yellow", (hue >= 14) & (hue <= 35)),
              ("green", (hue >= 40) & (hue <= 101)))
    lit = []
    for color, match in colors:
        mask = (bright & match).astype(np.uint8)
        # Bridge small gaps between LEDs but keep adjacent lamps separate.
        d = 2 * (h//28) + 1
        merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((d, d), np.uint8))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(merged)
        for k in range(1, len(stats)):
            x, y, dx, dy, area = stats[k]
            if area < max(8, .018*w*h) or min(dx, dy) < .18*h:
                continue
            cx, cy = (centers[k] + .5)/(w, h)
            if not .25 < cy < .77:
                continue
            if (dx > .41*w or not .45 < dx/dy < 1.95 or
                    np.count_nonzero(mask[labels == k]) < .015*w*h):
                return "unknown", "pixels"
            if color == "green" and .53 <= cx <= .69:
                lit.append("third")
            elif ((color == "red" and .065 <= cx <= .26) or
                  (color == "yellow" and .305 <= cx <= .545) or
                  (color == "green" and .71 <= cx <= .94)):
                lit.append(color)
            else:
                return "unknown", "pixels"
    if "third" in lit:
        return "unknown", "third_green" if len(lit) == 1 else "compound"
    if len(lit) != 1:
        return "unknown", "compound" if lit else "pixels"
    return lit[0], "horizontal"


@lru_cache(maxsize=1)
def u_turn_templates():
    """White loop and downward arrowhead in a blue disc. Negatives include straight and combined arrows."""
    glyph = np.zeros((72, 72), np.uint8)
    cv2.ellipse(glyph, (36, 27), (14, 15), 0, 180, 360, 1, 8)
    cv2.line(glyph, (22, 27), (22, 40), 1, 8)
    cv2.line(glyph, (50, 27), (50, 60), 1, 8)
    cv2.fillConvexPoly(glyph, np.array([[10, 39], [34, 39], [22, 60]]), 1)
    return [np.float32(cv2.resize(glyph, (d, d))) for d in (63, 68, 73, 78)]


def sign_symbol(rgb, bounds, reader, alphabet):
    """Inspect the visible symbol, without assigning the sign to a lane or current vehicle."""
    x, y, a, b = np.rint(bounds).astype(int)
    if min(a-x, b-y) < 25 or not .73 <= (a-x)/(b-y) <= 1.35:
        return None
    patch = cv2.resize(rgb[y:b, x:a], (72, 72))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    hue, sat, _ = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    v, u = np.indices(gray.shape) - 35.5
    radius = np.hypot(u, v)/36.
    red = ((hue <= 13) | (hue >= 147)) & (sat > 38)
    blue = (hue >= 88) & (hue <= 133) & (sat > 92)
    if np.mean(blue[radius < .85]) > .50 and np.mean(red) < .06:
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        white = (gray > threshold) & (radius < .90)
        if .22 < white[radius < .90].mean() < .47:
            field = np.pad(np.float32(white), 8)
            def similarity(image):
                return max(float(cv2.matchTemplate(image, t, cv2.TM_CCORR_NORMED).max()) for t in u_turn_templates())

            score = similarity(field)
            if score >= .74 and score - similarity(field[:, ::-1]) > .02:
                return "uturn"
        return None
    # Require a ring in most sectors and a light centre with contrasting strokes.
    middle = radius < .57
    light = np.percentile(gray[middle], 80)
    dark = gray < .68*light
    if light < 84 or not .12 < np.mean(dark[middle]) < .59:
        return None
    rim = (.68 < radius) & (radius < .98)
    sector = np.floor((np.arctan2(v, u)/np.pi+1)*6).astype(int)[rim]
    counts = np.bincount(sector)

    def sectors(mask, minimum):
        return int(np.count_nonzero(np.bincount(sector, weights=mask[rim]) > minimum*counts))

    if sectors(dark | red, .28) < 8:
        return None
    # Two margins of the same crop must agree before counting even one observation.
    numbers = []
    for top, left in ((17, 11), (14, 9)):
        word, score = recognize_row(patch[top:72-top, left:72-left, ::-1], reader, alphabet)
        if not re.fullmatch(r"[1-9][0-9]{1,2}", word) or score < .90:
            return None
        numbers.append(word)
    if numbers[0] != numbers[1]:
        return None
    value = int(numbers[0])
    # An underline may indicate a minimum. Glare and strong colour casts can hide the rim.
    underline = np.any(np.mean(dark[46:56, 19:53], axis=1) > .86)
    if not underline and sectors(red, .19) >= 8 and value <= 130 and value % 10 == 0:
        return f"speed:{value}"
    return f"number:{value}"
