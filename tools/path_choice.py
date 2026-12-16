"""Blinded paired trajectory comparisons on recorded driving data."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

MODES = ("gray", "front")


def question(history, pair, reverse):
    def xy(points):
        return " ".join(f"({x:.2f},{y:+.2f})" for x, y in points)
    a, b = pair[::-1] if reverse else pair
    return ("In an offline driving log, predict which candidate best matches the recorded car's next 3 seconds. "
            "The front view may be blank. Use only available evidence. Coordinates are meters (forward, left) "
            "in the current car frame, every 0.5 seconds.\n"
            f"Past travel to now: {xy(history)} (0,0)\nA: {xy(a)}\nB: {xy(b)}\n"
            "Reply with A or B first, then a short reason of under ten words.")


def request(row, path, image):
    # Construct without ground truth, future frames, frame IDs or model names.
    import cv2
    pair = np.asarray(row["paths"][:2])
    history = np.asarray(row["history"])[:, :2]
    if pair.shape != (2, 6, 2) or history.shape != (3, 2) or not np.isfinite(pair).all() or not np.isfinite(history).all():
        raise ValueError("Invalid camera comparison paths or history")
    front = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if front is None:
        raise ValueError("Cannot read the synchronized forward camera")
    h, w = front.shape[:2]
    pixels = cv2.resize(front, (448, round(448*h/w)), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), pixels):
        raise OSError("Cannot save the VLM input")
    prompts = [question(history, pair, reverse) for reverse in (False, True)]
    fingerprint = hashlib.sha256(path.read_bytes() + json.dumps(prompts).encode()).hexdigest()
    return dict(image=path.name, prompts=prompts, id=fingerprint)


def decision(text, reverse):
    match = re.match(r"^\s*\**([AB])\b", text, re.IGNORECASE)
    return None if not match else int((match.group(1).upper() == "B") != reverse)


def compare(item, response):
    if response["id"] != item["id"]:
        raise ValueError("Camera or question differs from the generated request")
    result = {}
    for mode in MODES:
        replies = response[mode]
        if len(replies) != 2 or not all(isinstance(r, str) and len(r) < 1024 for r in replies):
            raise ValueError("Expected two short model responses per visual input")
        answers = [decision(reply, bool(i)) for i, reply in enumerate(replies)]
        status = "invalid" if None in answers else "conflict" if answers[0] != answers[1] else "agreed"
        result[mode] = dict(replies=replies, status=status, choice=answers[0] if status == "agreed" else 0)
    return result


def infer(folder, model_path, output):
    import mlx_vlm
    from mlx_vlm.prompt_utils import apply_chat_template
    from PIL import Image

    queries = json.loads((folder / "queries.json").read_text())
    model, processor = mlx_vlm.load(str(model_path))
    with output.open("x", encoding="utf-8") as stream:
        for i, item in enumerate(queries):
            with Image.open(folder / item["image"]) as camera:
                front = camera.convert("RGB")
            pair = dict(id=item["id"])
            start = time.monotonic()
            for mode, view in zip(MODES, [Image.new("RGB", front.size, (128, 128, 128)), front]):
                replies = []
                for prompt in item["prompts"]:
                    text = apply_chat_template(processor, model.config, prompt, num_images=1)
                    result = mlx_vlm.generate(model, processor, text, image=[view], temperature=0., max_tokens=26, verbose=False)
                    replies.append(result.text.strip())
                pair[mode] = replies
            pair["seconds"] = time.monotonic()-start
            print(json.dumps(pair, ensure_ascii=False), file=stream, flush=True)
            print(f"Camera decision {i+1}/{len(queries)}", flush=True)


if __name__ == "__main__":
    infer(*(Path(a) for a in sys.argv[1:]))
