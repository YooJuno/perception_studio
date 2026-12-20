"""Review short Korean dashcam clips locally. No metric geometry or driving decisions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import signal
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import driving_road_models as models
    from . import driving_road_korean as korean
else:
    import driving_road_models as models
    import driving_road_korean as korean


def outlines(masks):
    """Image-space paint candidates touching the estimated road. No lane assignment."""
    road, line = masks
    h, w = road.shape
    mask = line & cv2.dilate(road, np.ones((13, 13), np.uint8))
    mask[:round(h*.39)] = 0
    shapes = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:32]:
        x, y, width, height = cv2.boundingRect(contour)
        if cv2.contourArea(contour) < 12 or height < 5 or width > 6*height:
            continue
        points = cv2.approxPolyDP(contour, .85, True).reshape(-1, 2)
        if 3 <= len(points) <= 256:
            shapes.append(((points + .5)/(w, h)).round(5).tolist())
    return shapes


def center_size(obj):
    x, y, a, b = obj["bounds"]
    return np.array([.5*(x+a), .5*(y+b)]), np.array([a-x, b-y])


def cost(track, time, hit):
    then, last = track[-1]
    if hit["kind"] != last["kind"] or not 0 < time-then <= 1.05:
        return 10.
    center, size = center_size(last)
    target, extent = center_size(hit)
    scale = np.max(np.abs(np.log(extent/size)))
    if scale > .68:
        return 10.
    reference = np.maximum(.5*(size+extent), [.02, .027])
    # An overhead sign moves rapidly toward the edge as its apparent size grows.
    # Require the same independently read symbol and outward flow. Never use this
    # relaxation for nearby lights, text-only boards or a contradicting number.
    last_tag, new_tag = last.get("symbol", ""), hit.get("symbol", "")
    same = new_tag and last_tag and new_tag.split(":")[-1] == last_tag.split(":")[-1]
    if new_tag and last_tag and not same:
        return 10.
    radial = False
    if same and time-then <= .55:
        direction = center - [.5, .55]
        shift = target-center
        norm = np.linalg.norm(direction)*np.linalg.norm(shift)
        radial = (norm > .0002 and direction@shift > .89*norm and np.linalg.norm(shift) < .23
                  and np.all(extent > .96*size) and extent.prod() > 1.12*size.prod())
    if len(track) > 1:
        prev, old = track[-2]
        move = (center-center_size(old)[0])*min(2., (time-then)/(then-prev))
        center += np.clip(move, -reference, reference)*.8
    delta = np.linalg.norm((center-target)/reference)
    overlap = set(last.get("words", ())).intersection(hit.get("words", ()))
    if radial and delta < 4.5:
        # For a stationary sign approached head-on, image scale and distance
        # from the focus of expansion grow in the same proportion.
        growth = np.sqrt(extent.prod()/size.prod())
        residual = np.linalg.norm((shift - (growth-1.)*direction)/reference)
        if residual < 1.8:
            return float(.13 + .16*residual + .10*delta + .20*scale)
    if delta > (1.2 if overlap else .78):
        return 10.
    return float(delta + .48*scale + .12*(time-then) - .30*bool(overlap))


def link(frames):
    """One sighting per track per sample. Never carry a color or unseen text into a frame."""
    tracks = []
    active = []
    for frame in frames:
        time, hits = frame["time"], frame["objects"]
        active = [k for k in active if time-tracks[k][-1][0] <= 1.05]
        matched = set()
        if active and hits:
            scores = np.array([[cost(tracks[k], time, hit) for hit in hits] for k in active])
            for i, j in zip(*linear_sum_assignment(scores)):
                if scores[i, j] < 1.:
                    tracks[active[i]].append((time, hits[j]))
                    matched.add(j)
        for j, hit in enumerate(hits):
            if j not in matched:
                active.append(len(tracks))
                tracks.append([(time, hit)])
    for key, history in enumerate(tracks, 1):
        votes = Counter(word for _, hit in history for word in set(hit.get("words", ())))
        symbols = Counter(hit["symbol"] for _, hit in history if hit.get("symbol"))
        values = Counter()
        for tag, count in symbols.items():
            values[tag.split(":")[-1]] += count
        for _, hit in history:
            hit["id"] = key
            hit["views"] = len(history)
            words = hit.pop("words", ())
            hit.pop("reading", None)
            if hit["kind"] == "sign":
                symbol = hit.pop("symbol", None)
                if symbol:
                    value = symbol.split(":")[-1]
                    if values[value] >= 2 and values[value] >= .65*sum(values.values()):
                        # A colour cast may hide the rim in some samples. Never propagate a speed interpretation.
                        if symbol == "uturn" or (symbol.startswith("speed:") and symbols[symbol] >= 2):
                            hit.update(symbol=symbol, agreed=symbols[symbol])
                        else:
                            hit.update(symbol=f"number:{value}", agreed=values[value])
                hit["text"] = [dict(word=w, views=votes[w]) for w in dict.fromkeys(words) if votes[w] >= 2]
    return tracks


def samples(source, fps, start, seconds, hz):
    begin = round(fps*start)
    if begin and not source.set(cv2.CAP_PROP_POS_FRAMES, begin):
        raise ValueError("시작 지점으로 이동하지 못했습니다.")
    cursor = begin
    for k in range(seconds*hz):
        index = begin + round(k*fps/hz)
        while cursor <= index:
            if not source.grab():
                return
            cursor += 1
        ok, pixels = source.retrieve()
        if not ok or pixels is None:
            raise ValueError(f"프레임 {index}을 읽을 수 없습니다.")
        yield index, pixels


def analyze(source, folder, net, fps, start, seconds, hz):
    frames = []
    dimensions = None
    for index, bgr in samples(source, fps, start, seconds, hz):
        h, w = bgr.shape[:2]
        if dimensions is None:
            dimensions = [w, h]
        if dimensions != [w, h] or min(h, w) < 64 or max(h, w) > 8192:
            raise ValueError("영상 해상도가 범위를 벗어나거나 도중에 변경되었습니다.")
        hits, masks = net.infer(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        for obj in hits:
            obj["bounds"] = (np.array(obj["bounds"])/(w, h, w, h)).round(6).tolist()
        scale = min(1., 1600/max(w, h))
        preview = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        ok, data = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise ValueError("미리보기 이미지를 만들 수 없습니다.")
        (folder / f"{index}.jpg").write_bytes(data.tobytes())
        frames.append(dict(index=index, time=index/fps, objects=hits, paint=outlines(masks)))
        print(f"분석 중  {len(frames)} / {seconds*hz}  ·  {index/fps:.1f}초", flush=True)
    if not frames:
        raise ValueError("분석 구간에 영상이 없습니다. 시작 시각을 확인하세요.")
    link(frames)
    return dict(frames=frames, size=dimensions, preview=list(preview.shape[1::-1]))


def source_key(path, start, seconds, hz, weights):
    stat = path.stat()
    key = sha256(json.dumps([str(path), stat.st_size, stat.st_mtime_ns, start, seconds, hz, weights, cv2.__version__],
                            sort_keys=True).encode("utf8"))
    for script in (__file__, models.__file__, models.sign_text.__file__, korean.__file__):
        key.update(Path(script).read_bytes())
    return key.hexdigest()[:32]


def run(args):
    cv2.setNumThreads(1)
    path = args.video.expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in (".mp4", ".mov", ".mkv", ".avi", ".m4v"):
        raise ValueError("로컬 동영상 파일을 선택하세요.")
    if not 0 <= args.start <= 86400 or not 1 <= args.seconds <= 60 or not 1 <= args.hz <= 5:
        raise ValueError("분석 길이는 1~60초, 초당 표본은 1~5개까지 가능합니다.")
    weights = {k: m.digest for k, m in (models.MODELS | models.KOREAN_MODELS).items()}
    key = source_key(path, args.start, args.seconds, args.hz, weights)
    folder = args.library / key
    report = folder / "report.json"
    if not report.is_file():
        source = cv2.VideoCapture(str(path))
        try:
            fps = source.get(cv2.CAP_PROP_FPS)
            if not source.isOpened() or not args.hz <= fps <= 240:
                raise ValueError("동영상 형식이나 프레임 속도를 확인하세요.")
            net = models.RoadNetworks(args.models, download=args.download_models, read_text=True, korean=True)
            args.library.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".working-", dir=args.library) as scratch:
                work = Path(scratch)
                result = analyze(source, work, net, fps, args.start, args.seconds, args.hz)
                if source_key(path, args.start, args.seconds, args.hz, weights) != key:
                    raise ValueError("분석 도중 원본 파일이 변경되었습니다.")
                result.update(type="KoreanDashcamReview", schema_version=1, key=key, file=path.name, fps=fps,
                              hz=args.hz, start=args.start, seconds=args.seconds, weights=weights)
                (work/"report.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,
                                                            separators=(",", ":")), encoding="utf8")
                work.rename(folder)
        finally:
            source.release()
    print(f"review {key}", flush=True)


def cancel(_sig, _frame):
    # A normal stop from TrainingJob should also remove the unpublished JPEG previews.
    raise SystemExit(130)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--hz", type=int, default=3)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, cv2.error) as err:
        print(f"분석 실패 · {err}", file=sys.stderr, flush=True)
        sys.exit(1)
