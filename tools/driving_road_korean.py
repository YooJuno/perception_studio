"""Observations of horizontal signal heads in Korean footage. No traffic movement inference."""
import cv2
import numpy as np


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
