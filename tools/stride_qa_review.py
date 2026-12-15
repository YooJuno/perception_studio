"""Compare spatial reasoning with one image and four images on STRIDE-QA."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote
import venv

if __package__:
    from .nuscenes_download import install_lock
    from .processing_queue import digest, read_json, write_json
else:
    from nuscenes_download import install_lock
    from processing_queue import digest, read_json, write_json

DATA_REVISION = "8ac9abe8ccaadb3bf403b9db26f3a93c3fdaf681"
SOURCE_REVISION = "f0bcd7b5f63dd17822406ec6b943c8043445075a"
MLX_CHECKPOINT = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
MLX_REVISION = "9c4f5209e57b31f4b9dfba735de3fb983739c9cc"
MLX_SHA256 = "4750d95a2162829e127a94e83ac350d498d02070aab216c4687da48804a06ffb"
MLX_FILES = ("added_tokens.json", "chat_template.jinja", "chat_template.json", "config.json", "generation_config.json",
             "merges.txt", "model.safetensors", "model.safetensors.index.json", "preprocessor_config.json",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json")
DATA_URL = f"https://huggingface.co/datasets/turing-motors/STRIDE-QA-Bench/resolve/{DATA_REVISION}/"
MODES = ("current", "history")
TARGET_CLASSES = ("car", "large_vehicle", "pedestrian", "bicycle", "bus", "motorcycle")


def retrieve(root, relative):
    destination = root / relative
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "20",
                    DATA_URL + quote(relative), "-o", str(partial)], check=True)
    partial.replace(destination)
    return destination


def annotation_files(root):
    return [root / "annotation_files" / f"strideqa_bench_t{i}.json" for i in range(4)]


def questions(root):
    result = defaultdict(list)
    for timing, file in enumerate(annotation_files(root)):
        for row in read_json(file):
            result[row["group_id"]].append({**row, "time": timing})
    return result


def select(groups, count):
    eligible = defaultdict(list)
    for key, items in groups.items():
        row = items[0]
        if len(items) != 13 or len({item["question_id"] for item in items}) != len(items):
            raise ValueError(f"Incomplete or repeated STRIDE benchmark group {key}")
        eligible[row["object_class"]].append((key, row["token_info"]["scene_token"]))
    chosen, seen = [], set()
    for target in TARGET_CLASSES[:count]:
        available = next(((key, scene) for key, scene in eligible[target] if scene not in seen), None)
        if available is None:
            raise ValueError(f"No separate STRIDE scene with class {target}")
        key, scene = available
        chosen.append(key)
        seen.add(scene)
    return chosen


def image_paths(row):
    files = row["images"]
    if len(files) != 4 or len(set(files)) != 4 or any(
            not re.fullmatch(r"images/CAM_FRONT/CAM_FRONT__[0-9a-f]{32}\.jpg", item) for item in files):
        raise ValueError(f"Invalid front camera history in {row['group_id']}")
    return files


def download(root, count):
    from concurrent.futures import ThreadPoolExecutor

    for path in [*annotation_files(root), root / "annotation_files/annotation_sheet.csv"]:
        retrieve(root, path.relative_to(root).as_posix())
    groups = questions(root)
    chosen = select(groups, count)
    files = {path for name in chosen for path in image_paths(groups[name][0])}
    print(f"Downloading {len(files)} real front-camera frames for {len(chosen)} distinct scenes", flush=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda path: retrieve(root, path), sorted(files)))
    write_json(root / "audit-selection.json", chosen)


def require_original(source):
    git = ["git", "-C", str(source)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    bench = Path("benchmarks/STRIDE-QA-Bench")
    status = subprocess.run([*git, "diff", "HEAD", "--quiet", "--", bench], check=False).returncode
    if head != SOURCE_REVISION or status:
        raise ValueError(f"Use the unchanged STRIDE-QA source at {SOURCE_REVISION}")
    sys.path.insert(0, str(source / bench / "src"))
    return source / bench


def prepare(cache):
    from concurrent.futures import ThreadPoolExecutor

    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".stride-install.lock"):
        manifest = cache / "runtime.json"
        if manifest.is_file():
            existing = read_json(manifest)
            if (existing.get("revision") == SOURCE_REVISION and (cache / existing["python"]).is_file()
                    and (cache / existing["source"]).is_dir()):
                return
        stage = Path(tempfile.mkdtemp(dir=cache, prefix="stride-"))
        try:
            source = stage / "upstream"
            print("Downloading original STRIDE-QA code", flush=True)
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "fetch", "-q", "--depth=1",
                            "https://github.com/turingmotors/STRIDE-QA-Dataset.git", SOURCE_REVISION], check=True)
            subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
            environment = stage / "python"
            print("Installing the isolated STRIDE evaluation runtime", flush=True)
            venv.EnvBuilder(with_pip=True).create(environment)
            python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
            mlx = sys.platform == "darwin" and platform.machine() == "arm64"
            dependencies = ["pycocotools==2.0.11", "opencv-python-headless>=4.10,<6", "pandas>=2.2,<4",
                            "PyYAML>=6,<7", "matplotlib>=3.9,<4", "seaborn==0.13.2", "tabulate==0.10.0",
                            "python-dotenv==1.2.2"]
            if mlx:
                dependencies.append("mlx-vlm==0.8.4")
            subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
            subprocess.run([str(python), "-m", "pip", "install", *dependencies], check=True)
            model = None
            if mlx:
                model = cache / "checkpoints" / MLX_REVISION / MLX_CHECKPOINT.split("/")[1]
                model.mkdir(parents=True, exist_ok=True)
                print("Downloading the pinned Qwen3-VL 4-bit MLX checkpoint", flush=True)

                def model_file(name):
                    destination = model / name
                    if destination.is_file():
                        return
                    partial = destination.with_suffix(destination.suffix + ".part")
                    subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "20", "--continue-at", "-",
                                    f"https://huggingface.co/{MLX_CHECKPOINT}/resolve/{MLX_REVISION}/{name}",
                                    "-o", str(partial)], check=True)
                    if name == "model.safetensors" and digest(partial) != MLX_SHA256:
                        partial.unlink()
                        raise ValueError("The pinned Qwen3-VL checkpoint checksum does not match")
                    partial.replace(destination)

                with ThreadPoolExecutor(max_workers=4) as workers:
                    list(workers.map(model_file, MLX_FILES))
                if digest(model / "model.safetensors") != MLX_SHA256:
                    raise ValueError("The pinned Qwen3-VL checkpoint checksum does not match")
            write_json(manifest, {"type": "StrideQaRuntime", "schema_version": 1, "revision": SOURCE_REVISION,
                                  "python": python.relative_to(cache).as_posix(), "source": source.relative_to(cache).as_posix(),
                                  "model": model.relative_to(cache).as_posix() if model else None})
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise


def marked_frames(root, row, output):
    import numpy as np
    from PIL import Image, ImageDraw
    from pycocotools import mask

    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (relative, bucket) in enumerate(zip(image_paths(row), ("prev_3", "prev_2", "prev_1", "current"))):
        with Image.open(root / relative) as raw:
            image = raw.convert("RGB")
        rle = row["rle"][bucket]
        if rle["size"] != [image.height, image.width]:
            raise ValueError(f"STRIDE image dimensions differ from the target mask in {row['group_id']}")
        stencil = mask.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
        image.thumbnail((784, 504), Image.Resampling.LANCZOS)
        marked = Image.fromarray(stencil * np.uint8(52)).resize(image.size, Image.Resampling.NEAREST)
        box = marked.getbbox()
        if box:
            image.paste((255, 211, 76), (0, 0, image.width, image.height), marked)
            x, y = box[:2]
            draw = ImageDraw.Draw(image)
            draw.rectangle(box, outline=(255, 211, 76), width=2)
            y = max(0, y - 22)
            draw.rectangle((x, y, x + 21, y + 20), fill=(255, 211, 76))
            draw.text((x + 7, y + 3), str(row["region_id"]), fill=(19, 20, 24))
        saved = output / f"{index}.jpg"
        image.save(saved, quality=94)
        paths.append(saved)
    return paths


def selected_questions(root, subset):
    groups = questions(root)
    chosen = read_json(subset)
    if not chosen or len(set(chosen)) != len(chosen) or any(group not in groups for group in chosen):
        raise ValueError("Choose unique, existing STRIDE benchmark groups")
    # Keep the benchmark's distance-and-bearing pair at time zero, plus all forecast horizons.
    items = [row for group in chosen for row in groups[group]
             if row["qa_category"] == "target_bearing_angle_data" or row["qa_category"].startswith("ego_distance_data")]
    if len(items) != len(chosen) * 5:
        raise ValueError("The STRIDE selection does not contain all localization questions")
    return items


def infer_mlx(root, subset, model_path, output):
    import mlx_vlm
    from mlx_vlm.prompt_utils import apply_chat_template

    items = selected_questions(root, subset)
    output.mkdir(parents=True, exist_ok=True)
    model, processor = mlx_vlm.load(str(model_path))
    checkpoint_sha256 = digest(model_path / "model.safetensors")
    name = MLX_CHECKPOINT if checkpoint_sha256 == MLX_SHA256 else model_path.name
    frames, responses = {}, {mode: [] for mode in MODES}
    options = {"temperature": 0., "max_tokens": 80, "verbose": False}
    for row in items:
        group = row["group_id"]
        if group not in frames:
            frames[group] = marked_frames(root, row, output / "inputs" / group)
        prompt = ("The last camera image shows the current time. Other images, if present, show earlier times in order. "
                  "The yellow label marks the referenced region. Estimate every requested quantity directly from the image input. "
                  "Answer in one sentence with the requested numbers and units only.\n" + row["question"])
        for mode in MODES:
            images = frames[group] if mode == "history" else frames[group][-1:]
            text = apply_chat_template(processor, model.config, prompt, num_images=len(images))
            start = time.monotonic()
            result = mlx_vlm.generate(model, processor, text, image=[str(path) for path in images], **options)
            responses[mode].append({"id": row["question_id"], "text": result.text.strip(),
                                    "image_count": len(images), "prompt_tokens": result.prompt_tokens,
                                    "generation_tokens": result.generation_tokens,
                                    "seconds": round(time.monotonic() - start, 3)})
        print(f"Evaluated inputs for {row['question_id']} ({len(responses['current'])}/{len(items)})", flush=True)
        write_json(output / "responses.json", {"model": name, "engine": f"mlx-vlm {version('mlx-vlm')}",
                   "checkpoint_sha256": checkpoint_sha256, "responses": responses})


def evaluate(root, source, subset, predictions, output):
    import yaml

    bench = require_original(source)
    from strideqa_bench.benchmark import load_annotation_data, run_evaluation

    items = selected_questions(root, subset)
    raw = read_json(predictions)
    config = yaml.safe_load((bench / "config/tolerance.yaml").read_text())
    annotations = load_annotation_data(root / "annotation_files/annotation_sheet.csv")
    scores, scenes, responses_by_mode = {}, {}, {}
    expected = {row["question_id"] for row in items}
    for mode in MODES:
        rows = raw["responses"][mode]
        results = {row["id"]: row for row in rows}
        if len(results) != len(rows) or set(results) != expected or any(
                not isinstance(row["text"], str) for row in results.values()):
            raise ValueError(f"Prediction IDs do not match the selected STRIDE questions for {mode}")
        responses_by_mode[mode] = results
        scored = run_evaluation([{**item, "pred": results[item["question_id"]]["text"]} for item in items], config, annotations)
        metrics = defaultdict(list)
        for metric in scored:
            details = {key: metric.get(key) for key in ("qa_type", "gt_value", "pred_value", "gt_unit", "pred_unit")}
            details["success"] = bool(metric["success"])
            group = metric["group_id"]
            task = metric["qa_type"]
            metrics[(metric["time"], task)].append(details["success"])
            if task in ("distance", "direction"):
                scenes.setdefault(group, {}).setdefault(mode, {}).setdefault(metric["question_id"], []).append(details)
        scores[mode] = [{"horizon_s": t, "metric": task, "correct": sum(passed), "evaluated": len(passed)}
                        for (t, task), passed in sorted(metrics.items())]

    cases = defaultdict(list)
    output.mkdir(parents=True, exist_ok=True)
    for row in items:
        group, qid = row["group_id"], row["question_id"]
        responses = {mode: responses_by_mode[mode][qid] for mode in MODES}
        cases[group].append({"id": qid, "horizon_s": row["time"], "object": row["object_class"], "question": row["question"],
                             "reference": row["gt"], "responses": {mode: {**responses[mode],
                             "metrics": scenes[group][mode][qid]} for mode in MODES}})
    groups = []
    for group, rows in cases.items():
        frames = predictions.parent / "inputs" / group
        pictures = [frames / f"{i}.jpg" for i in range(4)]
        if not all(picture.is_file() for picture in pictures):
            pictures = marked_frames(root, next(item for item in items if item["group_id"] == group), output / "images" / group)
        out_frames = []
        for i, picture in enumerate(pictures):
            path = output / "images" / group / f"{i}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            if picture.resolve() != path.resolve():
                shutil.copy2(picture, path)
            out_frames.append(path.relative_to(output).as_posix())
        groups.append({"id": group, "images": out_frames, "questions": rows})
    write_json(output / "stride-qa.json", {"type": "StrideQaReview", "schema_version": 1,
               "benchmark_revision": SOURCE_REVISION, "dataset_revision": DATA_REVISION,
               "models": {name: raw[name] for name in ("model", "engine", "checkpoint_sha256") if name in raw},
               "annotations": {f.name: digest(f) for f in annotation_files(root)}, "metrics": scores, "groups": groups})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    data = command.add_parser("download")
    data.add_argument("--cache", required=True, type=Path)
    data.add_argument("--scenes", type=int, choices=range(1, 7), default=4)
    setup = command.add_parser("prepare")
    setup.add_argument("--cache", required=True, type=Path)
    inference = command.add_parser("infer-mlx")
    score = command.add_parser("score")
    study = command.add_parser("run-mlx")
    for sub in (inference, score, study):
        sub.add_argument("--data", required=True, type=Path)
        sub.add_argument("--selection", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
    inference.add_argument("--model", required=True, type=Path)
    score.add_argument("--predictions", required=True, type=Path)
    score.add_argument("--upstream", required=True, type=Path)
    study.add_argument("--upstream", required=True, type=Path)
    study.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.command == "download":
            download(args.cache, args.scenes)
        elif args.command == "prepare":
            prepare(args.cache.resolve())
        elif args.command == "run-mlx":
            out = args.output.resolve()
            infer_mlx(args.data.resolve(), args.selection, args.model.resolve(), out)
            evaluate(args.data.resolve(), args.upstream.resolve(), args.selection, out / "responses.json", out)
        elif args.command == "infer-mlx":
            infer_mlx(args.data.resolve(), args.selection, args.model.resolve(), args.output.resolve())
        else:
            evaluate(args.data.resolve(), args.upstream.resolve(), args.selection, args.predictions.resolve(), args.output.resolve())
    except KeyboardInterrupt:
        parser.exit(130, "STRIDE-QA job stopped.\n")
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"STRIDE-QA: {error}\n")


if __name__ == "__main__":
    main()
