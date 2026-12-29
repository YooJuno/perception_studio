"""Read Latin and Korean text in sign crops. Only a repeated full reading is shown to a reviewer."""
from collections import Counter
import math
import re

import cv2
import numpy as np


def vocabulary(config, *, korean=False, v6=False):
    try:
        from yaml import safe_load
    except ImportError as e:
        raise RuntimeError("Install the sign reader dependencies from tools/requirements/road-cpu.txt.") from e
    letters = safe_load(config.read_bytes())["PostProcess"]["character_dict"]
    expected = 11945 if korean else 18708 if v6 else 436
    if len(letters) != expected or not all(isinstance(c, str) and c for c in letters):
        raise ValueError("Unexpected sign reader vocabulary")
    return ["", *letters, " "]


def nchw(pixels):
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)


def regions(bgr, detection):
    h, w = bgr.shape[:2]
    ratio = 320. / max(w, h)
    width, height = (max(32, round(d*ratio/32)*32) for d in (w, h))
    pixels = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_CUBIC)
    inputs = (pixels - np.array([123.675, 116.28, 103.53], np.float32)) / np.array([58.395, 57.12, 57.375], np.float32)
    scores, = detection.run(None, {"x": nchw(inputs)})
    if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
        raise ValueError("Unexpected sign text detector output")
    mask = scores[0, 0]
    strokes = (mask > .30).astype(np.uint8)
    rows = []
    for contour in cv2.findContours(strokes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        u, v, p, q = cv2.boundingRect(contour)
        if min(p, q) < 3 or p < .9*q:
            continue
        region = mask[v:v+q, u:u+p]
        if np.mean(region[region > .30]) < .60:
            continue
        d = cv2.contourArea(contour)*1.5 / max(1., cv2.arcLength(contour, True))
        x, y = max(0, int(u-d)), max(0, int(v-d))
        r, b = min(width, int(u+p+d+1)), min(height, int(v+q+d+1))
        if (r-x)*w/width >= 11 and (b-y)*h/height >= 5:
            rows.append((x, y, r, b))
    if len(rows) > 8:
        return []
    # Words split on the same line read left to right even when their top edges are uneven.
    lines = []
    for box in sorted(rows, key=lambda r: r[1]+r[3]):
        if lines:
            _, a, _, c = lines[-1][0]
            if min(c, box[3])-max(a, box[1]) > .55*min(c-a, box[3]-box[1]):
                lines[-1].append(box)
                continue
        lines.append([box])
    return [pixels[y:b, x:r] for line in lines for x, y, r, b in sorted(line)]


def ctc_letters(scores, alphabet):
    if (scores.ndim != 2 or scores.shape[1] != len(alphabet) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("Unexpected sign text recognizer output")
    tokens = scores.argmax(axis=1)
    keep = (tokens != 0) & np.r_[True, np.diff(tokens) != 0]
    return [(alphabet[j], float(confidence)) for j, confidence in zip(tokens[keep], scores.max(axis=1)[keep])]


def decode_ctc(scores, alphabet):
    letters = ctc_letters(scores, alphabet)
    if not letters:
        return "", 0.
    return "".join(c for c, _ in letters).strip(), float(np.mean([p for _, p in letters]))


def hangul_runs(scores, alphabet):
    # The English transliteration often merges into the same row. Its score is not
    # evidence for or against the Hangul spelling.
    text, confidences = "", []
    for token, confidence in ctc_letters(scores, alphabet):
        text += token
        confidences.extend([confidence]*len(token))
    for match in re.finditer(r"[가-힣]{2,}", text):
        yield match.group(), float(np.mean(confidences[match.start():match.end()]))


def row_scores(row, recognition):
    h, w = row.shape[:2]
    width = min(320, max(8, math.ceil(48*w/h)))
    tensor = np.zeros((48, 320, 3), dtype=np.float32)
    tensor[:, :width] = cv2.resize(row, (width, 48))/np.float32(127.5)-1
    output, = recognition.run(None, {"x": nchw(tensor)})
    return output[0]


def recognize_row(row, recognition, alphabet):
    return decode_ctc(row_scores(row, recognition), alphabet)


def recognize(patch, detection, recognition, alphabet, *, korean=False):
    for row in regions(patch, detection):
        scores = row_scores(row, recognition)
        if korean:
            yield from hangul_runs(scores, alphabet)
        else:
            yield decode_ctc(scores, alphabet)


def korean_words(rgb, bounds, detection, recognition, alphabet):
    """Return independent Hangul runs, preserving separate destinations on one board."""
    x, y, r, b = np.rint(bounds).astype(int)
    w, h = r-x, b-y
    if w < 46 or h < 15 or not .52 < w/h < 14:
        return []
    candidates = {}
    patch = rgb[y:b, x:r, ::-1]
    # Recover the lettering on shadowed motorway boards without clipping bright boards.
    if np.percentile(patch, 90) < 100:
        patch = cv2.convertScaleAbs(patch, alpha=2., beta=-15.)
    for line, score in recognize(patch, detection, recognition, alphabet, korean=True):
        if score < .86:
            continue
        for token in re.findall(r"[가-힣]+", line):
            if 2 <= len(token) <= 16 and (score >= .90 or len(token) >= 6):
                candidates[token] = max(score, candidates.get(token, 0.))
    return sorted(candidates, key=candidates.get, reverse=True)[:8]


def read(rgb, bounds, detection, recognition, alphabet, *, margin=.07, minimum=.83):
    x, y, r, b = np.rint(bounds).astype(int)
    if r-x < 20 or b-y < 10:
        return None
    pad = int(min(r-x, b-y)*margin)
    patch = rgb[max(0, y-pad):b+pad, max(0, x-pad):r+pad, ::-1]
    words = []
    for word, score in recognize(patch, detection, recognition, alphabet):
        if not word or score < minimum or not word.isascii():
            return None
        words.append(word.upper())
    candidate = " ".join(" ".join(words).split())
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9 .'-]{2,47}", candidate) or sum(c.isalpha() for c in candidate) < 3:
        return None
    return candidate


def consensus(readings):
    # Require the entire string to recur. A high score on one blurry crop is insufficient.
    votes = Counter(text for text in readings if text)
    if votes:
        text, count = votes.most_common(1)[0]
        if count >= 3 and count >= .70 * sum(votes.values()):
            return dict(text=text, agreed=count, read=sum(votes.values()))
    return None
