"""Export a new result folder with previews, geometry and saved case reports."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from study_data import read_json
from study_analysis import case_key, read_pinned_json, require_case_identity
from study_progress import checkpoint, configure, watch_owner, write_worker_reply


def export_results(report, parent):
    study = report["dataset_study"]
    source, parent = Path(study["output"]).resolve(strict=True), Path(parent).resolve(strict=True)
    if not source.is_dir() or not parent.is_dir() or parent.is_relative_to(source):
        raise ValueError("Choose an export folder outside the current study output")
    label = re.sub(r"[^a-zA-Z0-9_-]", "-", study["operation"])
    for index in range(1, 100000):
        target = parent / f"dataset-study-{label}-{index}"
        pending = target.with_name(target.name + ".partial")
        if target.exists(): continue
        try: pending.mkdir()
        except FileExistsError: continue
        break
    else:
        raise ValueError("Choose a new result export folder")
    files, total = 0, 0
    render_paths = {}
    render_directory = None
    render_target = None
    render_assets = None
    frozen_json = set()

    def account_file(name, size):
        nonlocal files, total
        files += 1; total += size
        if files > 2048 or total > 2_000_000_000:
            raise ValueError("Result export exceeds 2 GB or 2,048 files")
        checkpoint(f"Exporting result file {files}: {name}")

    def copy_file(path, destination, expected=None, changed="A saved render changed after evaluation"):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Result exports support regular files only")
        account_file(path.name, path.stat().st_size)
        destination.parent.mkdir(parents=True, exist_ok=True)
        checksum = hashlib.sha256() if expected else None
        with path.open("rb") as incoming, destination.open("xb") as outgoing:
            while block := incoming.read(1_000_000):
                checkpoint(); outgoing.write(block)
                if checksum is not None: checksum.update(block)
        if checksum is not None and checksum.hexdigest() != expected:
            raise ValueError(changed)

    def relocate(value, key=None):
        if isinstance(value, dict): return {key: relocate(item, key) for key, item in value.items()}
        if isinstance(value, list): return [relocate(item, key) for item in value]
        if isinstance(value, str):
            prefix = str(source)
            for prefix in (prefix, study.get("bundle_previous_output", prefix)):
                if value == prefix or value.startswith(prefix + "/") or value.startswith(prefix + "\\"):
                    return str(target) + value[len(prefix):]
            if value in render_paths: return render_paths[value]
            if key == "render_directory" and value == render_directory: return render_target
        return value

    try:
        for path in sorted(source.rglob("*")):
            if path.is_symlink(): raise ValueError("Result exports do not follow symbolic links")
            if path.is_dir():
                (pending / path.relative_to(source)).mkdir(parents=True, exist_ok=True)
                continue
            if path.name in ("report.json", "bundle-index.json", "cancel.request", "progress.json", "progress.pending"):
                continue
            copy_file(path, pending / path.relative_to(source))
        metrics = study["metrics"]
        evaluation = metrics.get("evaluation", metrics)
        if "render_directory" in evaluation and "views" in evaluation:
            external = Path(evaluation["render_directory"]).resolve()
            if not external.is_relative_to(source):
                name = "rendered-views"
                for index in range(1, 2049):
                    relative = Path(name if index == 1 else f"{name}-{index}")
                    if not (pending / relative).exists(): break
                else: raise ValueError("Choose a new result export folder")
                (pending / relative).mkdir()
                render_directory, render_target = str(external), str(target / relative)
                render_assets = {"source_render_directory": str(external), "copied": 0, "missing": [],
                    "scope": "evaluated RGB/depth and available opacity images; original reference inputs remain external"}
                selected = set()
                for row in evaluation["views"]:
                    filename = Path(row["file"])
                    if filename.name != row["file"]:
                        raise ValueError("Expected saved render filenames inside their output folder")
                    for suffix, expected, required in (("", row.get("render_sha256"), True),
                        ("-depth.npy", row.get("depth_sha256"), bool(row.get("depth_sha256") or "depth_pixels" in row)),
                        ("-opacity.png", None, False)):
                        file = filename.name if not suffix else filename.stem + suffix
                        if file in selected: continue
                        selected.add(file)
                        original = external / file
                        resolved = original.resolve()
                        if not resolved.is_relative_to(external): raise ValueError("Saved render escapes its output folder")
                        if not original.is_file():
                            if required: render_assets["missing"].append(file)
                            continue
                        copy_file(original, pending / relative / file, expected)
                        render_paths[str(original)] = str(target / relative / file)
                        render_assets["copied"] += 1
        exported = relocate(report)
        exported_study = exported["dataset_study"]
        exported_metrics = exported_study["metrics"]
        if render_assets is not None: exported_study["render_assets"] = render_assets
        benchmark = study["operation"] == "analyze_perception"
        archived_cases = {}
        # Case reports may live in the original benchmark folder, outside this run.
        for number, row in enumerate(exported_metrics.get("cases", [])):
            if not row.get("report"): continue
            source_row = metrics["cases"][number]
            original = Path(source_row["report"])
            relative = original.relative_to(source) if original.is_relative_to(source) else None
            name = relative if relative is not None and (pending / relative).is_file() else Path(f"saved-cases/{number:06}.json")
            staged = pending / name
            expected = source_row.get("report_sha256")
            if not staged.is_file():
                copy_file(original, staged, expected,
                          "Saved pose report changed after analysis. Restore the original file or analyze the benchmark again.")
            _, case, checksum = read_pinned_json(staged, expected, "Saved pose report")
            if benchmark:
                require_case_identity(case, source_row)
                archived_cases[case_key(source_row)] = (name.as_posix(), checksum)
            frozen_json.add(staged)
            row.update(report=str(target / name), report_sha256=checksum)

        summary = metrics.get("benchmark_summary")
        if benchmark and summary and Path(summary).is_file():
            _, content, checksum = read_pinned_json(summary, metrics.get("benchmark_sha256"), "Benchmark summary")
            for row in content["cases"]:
                archived = archived_cases.get(case_key(row))
                if archived is not None:
                    row["report"], row["report_sha256"] = archived
                elif row.get("report"):
                    row.update(report="")
                    row.pop("report_sha256", None)
            name = Path("benchmark-summary.json")
            data = (json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
            staged = pending / name
            if not staged.is_file():
                account_file(name.name, len(data))
            staged.write_bytes(data)
            frozen_json.add(staged)
            exported_metrics.update(benchmark_summary=str(target / name),
                                    benchmark_sha256=hashlib.sha256(data).hexdigest(),
                                    benchmark_source_sha256=metrics.get("benchmark_source_sha256", checksum))
            for key in ("inputs", "options"):
                if "benchmark_summary" in exported_study.get(key, {}):
                    exported_study[key]["benchmark_summary"] = str(target / name)

        exported_study.update(output=str(target), result_bundle=True,
            bundle_origin=study.get("bundle_origin", str(source)))
        exported_study.pop("bundle_previous_output", None)
        for path in pending.rglob("*.json"):
            if path in frozen_json:
                continue
            # Relative camera and neural manifests retain their exact file hashes.
            original = read_json(path)
            content = relocate(original)
            if content != original:
                path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (pending / "report.json").write_text(json.dumps(exported, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        hashes = {}
        for path in sorted(pending.rglob("*")):
            if path.is_file():
                checkpoint()
                with path.open("rb") as stream: hashes[path.relative_to(pending).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
        index = {"schema_version": 1, "files_sha256": hashes,
                 "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "scope": "saved results and previews; original datasets and model runtimes remain external"}
        (pending / "bundle-index.json").write_text(json.dumps(index, indent=2) + "\n")
        checkpoint("Result export completed", 1.)
        pending.rename(target)
        return target / "report.json"
    except BaseException:
        shutil.rmtree(pending)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    configure(args.output)
    if args.worker: watch_owner(args.output)
    try:
        job = read_json(args.job)
        payload = {"report": str(export_results(read_json(job["source_report"]), job["parent"]))}
    except Exception as error:
        payload = {"error": str(error)}
    finally:
        configure(None)
    if args.worker:
        write_worker_reply(payload)
    else:
        print(json.dumps(payload, allow_nan=False))
    return int("error" in payload)


if __name__ == "__main__":
    raise SystemExit(main())
