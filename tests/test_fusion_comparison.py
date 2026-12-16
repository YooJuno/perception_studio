import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from tools.fusion_comparison import (LCF3D_REPOSITORY, LCF3D_REVISION, attach_official_evaluation, compare,
                                     predictions, read_existing_comparison, read_lcf3d_run, read_recording_submission,
                                     read_recording_submissions, retain_official_evaluation, sha256, summarize_report,
                                     write_json)


def scored_comparison(mode):
    pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    frame = {"frame": "scan", "sample_token": "sample", "scene": "scene-0103", "timestamp_ns": 123,
             "timestamp_domain": "nuscenes_unix", "world_from_lidar": pose}
    source = {"sha256": "1" * 64, "meta": {"use_lidar": mode != "camera", "use_camera": mode != "lidar"}}
    official = {"release": "v1.0-mini", "split": "mini_val", "samples": 1,
                "prepared_manifest_sha256": "recording-digest", "detectors": {mode: {
                    "mean_ap": .25, "nd_score": .32, "submission": deepcopy(source), "metrics_sha256": "2" * 64,
                    "evaluator": {"package": "nuscenes-devkit", "version": "1.2.0", "config": "detection_cvpr_2019"}}}}
    report = {"type": "CameraLidarDetectionComparison", "schema_version": 1, "dataset": "nuscenes",
              "release": "v1.0-mini", "coordinates": "lidar_flu", "units": "meters", "summary": {"frames": 1},
              "sources": {mode: mode}, "frames": {"scan": {**frame, mode: {}}},
              "provenance": {"submission": source, "official_evaluation": official}}
    plan = {"release": "v1.0-mini", "samples": [{"sample_token": "sample"}], "prepared_sha256": "recording-digest"}
    return report, [frame], plan


class FusionComparisonTests(unittest.TestCase):
    def test_same_camera_checkpoint_comparison_retains_the_reference_official_score(self):
        report, frames, plan = scored_comparison("camera")
        reference = deepcopy(report["provenance"]["submission"])
        candidate = {**deepcopy(reference), "sha256": "3" * 64}
        provenance = {"submissions": {"camera": reference, "candidate": candidate}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            write_json(path, report)
            retain_official_evaluation(path, frames, plan, ("camera", "candidate"), provenance)
        scores = provenance["official_evaluation"]["detectors"]
        self.assertEqual(set(scores), {"camera"})
        self.assertEqual(scores["camera"]["submission"], reference)
        self.assertEqual(scores["camera"]["mean_ap"], .25)

    def test_adding_another_sensor_retains_only_verified_existing_scores(self):
        for previous_mode, added_mode in (("camera", "lidar"), ("lidar", "fusion"), ("fusion", "camera")):
            with self.subTest(previous=previous_mode, added=added_mode), tempfile.TemporaryDirectory() as temp:
                report, frames, plan = scored_comparison(previous_mode)
                path = Path(temp) / "report.json"
                write_json(path, report)
                original = path.read_bytes()
                origins = {previous_mode: deepcopy(report["provenance"]["submission"]), added_mode: {
                    "sha256": "3" * 64, "meta": {"use_lidar": added_mode != "camera", "use_camera": added_mode != "lidar"}}}
                current = {"submissions": origins}
                retain_official_evaluation(path, frames, plan, (added_mode, previous_mode), current)
                self.assertEqual(current["official_evaluation"], report["provenance"]["official_evaluation"])
                self.assertNotIn(added_mode, current["official_evaluation"]["detectors"])
                self.assertEqual(current["submissions"], origins)
                self.assertEqual(path.read_bytes(), original)

    def test_retained_scores_reject_changed_prediction_frame_or_evaluation(self):
        report, frames, plan = scored_comparison("camera")
        origins = {"camera": report["provenance"]["submission"],
                   "lidar": {"sha256": "3" * 64, "meta": {"use_lidar": True, "use_camera": False}}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            changes = (
                ("prediction", "same prediction files"), ("modality", "same prediction files"),
                ("time", "does not match the recording"), ("pose", "does not match the recording"),
                ("scope", "Earlier official scores do not match"), ("split", "Earlier official scores do not match"),
                ("score", "earlier official score is invalid"), ("association", "does not match its imported"),
                ("missing_source", "provenance of each imported prediction"),
            )
            for change, reason in changes:
                with self.subTest(change=change):
                    path = Path(temp) / f"{change}.json"
                    previous, current = deepcopy(report), {"submissions": deepcopy(origins)}
                    evaluation = previous["provenance"]["official_evaluation"]
                    score = evaluation["detectors"]["camera"]
                    if change == "prediction": current["submissions"]["camera"]["sha256"] = "4" * 64
                    if change == "modality": current["submissions"]["camera"]["meta"]["use_external"] = True
                    if change == "time": previous["frames"]["scan"]["timestamp_ns"] = 124
                    if change == "pose": previous["frames"]["scan"]["world_from_lidar"][3] = 1
                    if change == "scope": evaluation["prepared_manifest_sha256"] = "different-recording"
                    if change == "split": evaluation["split"] = "val"
                    if change == "score": score["mean_ap"] = 1.1
                    if change == "association": score["submission"]["sha256"] = "5" * 64
                    if change == "missing_source": previous["provenance"].pop("submission")
                    write_json(path, previous)
                    with self.assertRaisesRegex(ValueError, reason):
                        retain_official_evaluation(path, frames, plan, ("camera", "lidar"), current)
                    self.assertNotIn("official_evaluation", current)

    def test_legacy_score_binding_uses_the_previous_source_before_retaining(self):
        report, frames, plan = scored_comparison("camera")
        evaluation = report["provenance"]["official_evaluation"]
        evaluation.pop("release")
        evaluation.pop("prepared_manifest_sha256")
        evaluation["detectors"]["camera"].pop("submission")
        origins = {"camera": deepcopy(report["provenance"]["submission"]),
                   "lidar": {"sha256": "3" * 64, "meta": {"use_lidar": True, "use_camera": False}}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.json"
            write_json(path, report)
            current = {"submissions": deepcopy(origins)}
            retain_official_evaluation(path, frames, plan, ("camera", "lidar"), current)
            self.assertEqual(current["official_evaluation"]["detectors"]["camera"]["submission"], origins["camera"])
            current = {"submissions": deepcopy(origins)}
            current["submissions"]["camera"]["sha256"] = "4" * 64
            with self.assertRaisesRegex(ValueError, "same prediction files"):
                retain_official_evaluation(path, frames, plan, ("camera", "lidar"), current)
            report["provenance"].pop("official_evaluation")
            path = Path(temp) / "unscored.json"
            write_json(path, report)
            retain_official_evaluation(path, frames, plan, ("camera", "lidar"), current)
            self.assertNotIn("official_evaluation", current)

    def test_official_scores_require_the_same_recording_submission_and_artifact_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scores = {"mean_ap": .49, "nd_score": .54}
            metrics = root / "metrics_summary.json"
            write_json(metrics, scores)
            source = {"sha256": "prediction-digest", "meta": {"use_lidar": True, "use_camera": False}}
            dataset = {"version": "v1.0-mini", "split": "mini_val", "samples": 81,
                       "prepared_manifest_sha256": "recording-digest"}
            evaluator = {"package": "nuscenes-devkit", "version": "1.2.0", "config": "detection_cvpr_2019"}
            write_json(root / "provenance.json", {"type": "NuScenesOfficialDetectionMetrics", "schema_version": 1,
                       "submission": source, "dataset": dataset, "evaluator": evaluator,
                       "artifacts": {metrics.name: sha256(metrics)}})
            plan = {"release": "v1.0-mini", "samples": [None] * 81, "prepared_sha256": "recording-digest"}
            provenance = {"submission": source}
            attach_official_evaluation([root], ("lidar",), provenance, plan)
            self.assertEqual(provenance["official_evaluation"]["detectors"]["lidar"]["mean_ap"], .49)
            with self.assertRaisesRegex(ValueError, "full recording"):
                attach_official_evaluation([root], ("lidar",), provenance, {**plan, "samples": [None] * 40})
            with self.assertRaisesRegex(ValueError, "does not match a prediction source"):
                attach_official_evaluation([root], ("lidar",), {"submission": {**source, "sha256": "another"}}, plan)
            metrics.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "recorded hash"):
                attach_official_evaluation([root], ("lidar",), provenance, plan)

    def test_second_official_evaluation_retains_and_binds_existing_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evaluator = {"package": "nuscenes-devkit", "version": "1.2.0", "config": "detection_cvpr_2019"}
            dataset = {"version": "v1.0-mini", "split": "mini_val", "samples": 81,
                       "prepared_manifest_sha256": "recording-digest"}
            plan = {"release": "v1.0-mini", "samples": [None] * 81, "prepared_sha256": "recording-digest"}
            modes = ("lidar", "fusion")
            origins = {}
            for mode, mean_ap in zip(modes, (.4, .6)):
                directory = root / mode
                directory.mkdir()
                metrics = directory / "metrics_summary.json"
                write_json(metrics, {"mean_ap": mean_ap, "nd_score": .55})
                source = {"sha256": f"{mode}-digest", "meta": {"use_lidar": True, "use_camera": mode == "fusion"}}
                origins[mode] = source
                write_json(directory / "provenance.json", {"type": "NuScenesOfficialDetectionMetrics", "schema_version": 1,
                           "submission": source, "dataset": dataset, "evaluator": evaluator,
                           "artifacts": {metrics.name: sha256(metrics)}})
            provenance = {"submissions": origins}
            attach_official_evaluation([root / "lidar"], modes, provenance, plan)
            prior = provenance["official_evaluation"]
            # Reports produced before source/scope fields were added still have verified legacy scores.
            prior.pop("release")
            prior.pop("prepared_manifest_sha256")
            prior["detectors"]["lidar"].pop("submission")
            attach_official_evaluation([root / "fusion"], modes, provenance, plan)
            attached = provenance["official_evaluation"]
            self.assertEqual(attached["prepared_manifest_sha256"], plan["prepared_sha256"])
            self.assertEqual({mode: score["mean_ap"] for mode, score in attached["detectors"].items()},
                             {"lidar": .4, "fusion": .6})
            self.assertEqual(attached["detectors"]["lidar"]["submission"], origins["lidar"])
            with self.assertRaisesRegex(ValueError, "one official evaluation per imported prediction source"):
                attach_official_evaluation([root / "fusion"] * 2, modes, provenance, plan)
            attached["prepared_manifest_sha256"] = "other-recording"
            with self.assertRaisesRegex(ValueError, "Earlier official scores do not match this recording"):
                attach_official_evaluation([root / "fusion"], modes, provenance, plan)
            attached["prepared_manifest_sha256"] = plan["prepared_sha256"]
            attached["detectors"]["lidar"]["submission"] = origins["fusion"]
            with self.assertRaisesRegex(ValueError, "earlier official score does not match"):
                attach_official_evaluation([root / "fusion"], modes, provenance, plan)

    def test_existing_report_must_match_all_recorded_frame_identities(self):
        pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        frame = {"frame": "lidar-scan", "sample_token": "keyframe", "scene": "scene-0103", "timestamp_ns": 123,
                 "timestamp_domain": "nuscenes_unix", "world_from_lidar": pose}
        row = {**frame, "world_from_lidar": sum(pose, []), "lidar": {}}
        report = {"type": "CameraLidarDetectionComparison", "schema_version": 1, "dataset": "nuscenes",
                  "release": "v1.0-mini", "coordinates": "lidar_flu", "units": "meters",
                  "frames": {"lidar-scan": row}, "summary": {"frames": 1}, "sources": {"lidar": "Detector"}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            known = root / "report.json"
            write_json(known, report)
            self.assertEqual(read_existing_comparison(known, [frame], "v1.0-mini"), (report, ("lidar",)))
            with self.assertRaisesRegex(ValueError, "every selected recording frame"):
                read_existing_comparison(known, [frame, {**frame, "frame": "next-scan"}], "v1.0-mini")
            with self.assertRaisesRegex(ValueError, "this dataset release"):
                read_existing_comparison(known, [frame], "v1.0-trainval")
            for key, value in (("sample_token", "other"), ("scene", "scene-0916"), ("timestamp_ns", 124),
                               ("timestamp_domain", "other-clock"), ("world_from_lidar", [0] * 16)):
                with self.subTest(key=key):
                    modified = deepcopy(report)
                    modified["frames"]["lidar-scan"][key] = value
                    path = root / f"wrong-{key}.json"
                    write_json(path, modified)
                    with self.assertRaisesRegex(ValueError, "does not match the recording"):
                        read_existing_comparison(path, [frame], "v1.0-mini")

    def test_two_standard_submissions_record_both_sources_and_reject_identical_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lidar, fusion, duplicate = (root / name for name in ("LiDAR.json", "Fusion.json", "Other LiDAR.json"))
            for path, camera in ((lidar, False), (fusion, True), (duplicate, False)):
                write_json(path, {"meta": {"use_lidar": True, "use_camera": camera}, "results": {"sample": []}})
            submissions, sources, provenance = read_recording_submissions([fusion, lidar], {"sample"})
            self.assertEqual(set(submissions), {"lidar", "fusion"})
            self.assertEqual(sources, {"lidar": "LiDAR", "fusion": "Fusion"})
            self.assertEqual(provenance["submissions"]["fusion"]["sha256"], sha256(fusion))
            self.assertEqual(provenance["submissions"]["lidar"]["sha256"], sha256(lidar))
            with self.assertRaisesRegex(ValueError, "different nuScenes prediction contents"):
                read_recording_submissions([lidar, duplicate], {"sample"})
            with self.assertRaisesRegex(ValueError, "two different"):
                read_recording_submissions([lidar, lidar], {"sample"})

    def test_same_sensor_models_keep_separate_predictions_names_and_official_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / name / "results_nusc.json" for name in ("original", "trained")]
            meta = {"use_camera": True, "use_lidar": False}
            for index, path in enumerate(paths):
                path.parent.mkdir()
                write_json(path, {"meta": meta, "results": {"sample": [], "unselected": [{}] * index}})
            results, names, provenance = read_recording_submissions(paths, {"sample"})
            self.assertEqual(set(results), {"camera", "candidate"})
            self.assertEqual(names, {"camera": "original", "candidate": "trained"})
            plan = {"release": "v1.0-mini", "samples": [None], "prepared_sha256": "recording"}
            evaluations = []
            for mode, path, ap in zip(("camera", "candidate"), paths, (.26, .25)):
                directory = root / (mode + "-evaluation")
                directory.mkdir()
                metrics = directory / "metrics_summary.json"
                write_json(metrics, {"mean_ap": ap, "nd_score": .32})
                write_json(directory / "provenance.json", {"type": "NuScenesOfficialDetectionMetrics", "schema_version": 1,
                    "submission": provenance["submissions"][mode], "dataset": {"version": "v1.0-mini", "split": "mini_val",
                    "samples": 1, "prepared_manifest_sha256": "recording"},
                    "evaluator": {"package": "nuscenes-devkit", "version": "1.2.0", "config": "detection_cvpr_2019"},
                    "artifacts": {metrics.name: sha256(metrics)}})
                evaluations.append(directory)
            # The association follows each raw prediction hash, not the attachment order or shared sensor mode.
            attach_official_evaluation(list(reversed(evaluations)), ("camera", "candidate"), provenance, plan)
            scores = provenance["official_evaluation"]["detectors"]
            self.assertEqual(scores["camera"]["mean_ap"], .26)
            self.assertEqual(scores["candidate"]["mean_ap"], .25)
            provenance["submissions"]["candidate"]["meta"] = {"use_camera": True, "use_lidar": True}
            with self.assertRaisesRegex(ValueError, "same sensor mode"):
                attach_official_evaluation([], ("camera", "candidate"), provenance, plan)

    def test_camera_only_submission_and_each_sensor_pair_keep_source_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for mode, lidar, camera in (("camera", False, True), ("lidar", True, False), ("fusion", True, True)):
                path = paths[mode] = root / f"{mode}.json"
                meta = {"use_lidar": lidar, "use_camera": camera, "use_external": True}
                write_json(path, {"meta": meta, "results": {"sample": [], "extra": []}})
                detected, result, origin = read_recording_submission(path, {"sample"})
                self.assertEqual(detected, mode)
                self.assertEqual(result["results"], {"sample": []})
                self.assertEqual(origin["submission"]["meta"], meta)
                self.assertEqual(origin["submission"]["sha256"], sha256(path))
            for pair in (("camera", "lidar"), ("camera", "fusion"), ("lidar", "fusion")):
                with self.subTest(pair=pair):
                    results, sources, origin = read_recording_submissions([paths[mode] for mode in pair], {"sample"})
                    self.assertEqual(set(results), set(pair))
                    self.assertEqual(sources, {mode: mode for mode in pair})
                    self.assertEqual(set(origin["submissions"]), set(pair))

    def test_camera_official_evaluation_requires_the_camera_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metrics = root / "metrics_summary.json"
            write_json(metrics, {"mean_ap": .2656, "nd_score": .3279})
            source = {"sha256": "camera-predictions", "meta": {"use_lidar": False, "use_camera": True}}
            plan = {"release": "v1.0-mini", "samples": [None] * 81, "prepared_sha256": "recording-digest"}
            write_json(root / "provenance.json", {"type": "NuScenesOfficialDetectionMetrics", "schema_version": 1,
                "submission": source, "dataset": {"version": "v1.0-mini", "split": "mini_val", "samples": 81,
                "prepared_manifest_sha256": plan["prepared_sha256"]},
                "evaluator": {"package": "nuscenes-devkit", "version": "1.2.0", "config": "detection_cvpr_2019"},
                "artifacts": {metrics.name: sha256(metrics)}})
            provenance = {"submission": source}
            attach_official_evaluation([root], ("camera",), provenance, plan)
            self.assertEqual(provenance["official_evaluation"]["detectors"]["camera"]["mean_ap"], .2656)
            with self.assertRaisesRegex(ValueError, "modalities do not match"):
                attach_official_evaluation([root], ("fusion",), {"submission": source}, plan)

    def test_camera_report_can_be_reopened_without_fusion_recovery_counts(self):
        pose = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        frame = {"frame": "scan", "sample_token": "sample", "scene": "scene-0103", "timestamp_ns": 123,
                 "timestamp_domain": "nuscenes_unix", "world_from_lidar": pose}
        label = {"id": "car", "class_name": "car"}
        for modes in (("camera",), ("camera", "lidar"), ("camera", "candidate")):
            rows = {"scan": {**frame, "dataset": [label], "camera": {"boxes": [], "missed_ids": ["car"]}}}
            if "lidar" in modes:
                rows["scan"]["lidar"] = {"boxes": [], "missed_ids": []}
            if "candidate" in modes:
                rows["scan"]["candidate"] = {"boxes": [], "missed_ids": []}
            summary = summarize_report(rows, modes)
            self.assertEqual(summary["detection_counts"]["camera"], {"matched": 0, "false_positives": 0, "missed": 1})
            self.assertNotIn("paired_changes", summary)
            self.assertNotIn("paired_changes", summary["by_class"][0])
            report = {"type": "CameraLidarDetectionComparison", "schema_version": 1, "dataset": "nuscenes",
                      "release": "v1.0-mini", "coordinates": "lidar_flu", "units": "meters", "frames": rows,
                      "summary": summary, "sources": {mode: mode for mode in modes}}
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "report.json"
                write_json(path, report)
                actual, detected = read_existing_comparison(path, [frame], "v1.0-mini")
                self.assertEqual(actual, report)
                self.assertEqual(set(detected), set(modes))

    def test_standard_submission_selects_recorded_samples_and_keeps_exact_source_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results_nusc.json"
            box = {"sample_token": "sample", "translation": [8, 21, 3], "size": [2, 4, 1.5],
                   "rotation": [2**-.5, 0, 0, 2**-.5], "detection_name": "car", "detection_score": .8}
            meta = {"use_lidar": True, "use_camera": True, "use_external": True}
            write_json(path, {"results": {"extra": [], "sample": [box], "empty": []}, "meta": meta})
            path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
            mode, submission, origin = read_recording_submission(path, {"sample", "empty"})
            self.assertEqual(mode, "fusion")
            self.assertEqual(submission["results"], {"sample": [box], "empty": []})
            self.assertEqual(origin["submission"]["sha256"], sha256(path))
            self.assertEqual(origin["submission"]["meta"], meta)
            pose = [[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 0], [0, 0, 0, 1]]
            frame = {"frame": "recorded-lidar", "dataset": "nuscenes", "timestamp_ns": 1,
                     "timestamp_domain": "unix_epoch", "sample_token": "sample", "world_from_lidar": pose}
            converted, = predictions(frame, submission, path.stem)
            self.assertEqual(converted["center"], [1.0, 2.0, 3.0])
            self.assertEqual(converted["size"], [4, 2, 1.5])

    def test_standard_submission_rejects_missing_samples_and_wrong_modalities(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results_nusc.json"
            for text, reason in (
                ('{"meta":{"use_lidar":true,"use_camera":false},"results":{"other":[]}}', "missing 1 recorded"),
                ('{"meta":{"use_lidar":true,"use_camera":false},"results":{"sample":{}}}', "prediction array"),
                ('{"meta":{"use_lidar":true,"use_camera":false},"results":{"sample":[],"sample":[]}}', "prediction array"),
                ('{"meta":{"use_lidar":false,"use_camera":false},"results":{"sample":[]}}', "use camera"),
                ('{"meta":{"use_lidar":1,"use_camera":true},"results":{"sample":[]}}', "use camera"),
                ('{"meta":{"use_lidar":true,"use_camera":0},"results":{"sample":[]}}', "use camera"),
                ('{"meta":{"use_camera":true},"results":{"sample":[]}}', "use camera"),
                ('{"meta":{"use_lidar":false,"use_camera":true,"use_map":true},"results":{"sample":[]}}', "use camera"),
                ('{"meta":{"use_lidar":true,"use_camera":false,"use_radar":true},"results":{"sample":[]}}', "use camera"),
            ):
                with self.subTest(reason=reason, text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, reason):
                        read_recording_submission(path, {"sample"})

    def test_paired_summary_tracks_labels_per_frame_and_keeps_false_positive_only_classes(self):
        car = {"id": "car-track", "class_name": "car"}
        pedestrian = {"id": "person-track", "class_name": "pedestrian"}
        rows = {
            "first": {"scene": "scene-0103", "dataset": [car, pedestrian],
                      "lidar": {"missed_ids": [pedestrian["id"]], "boxes": []},
                      "fusion": {"missed_ids": [car["id"]], "boxes": [{"class_name": "truck", "false_positive": True}]}},
            "second": {"scene": "scene-0103", "dataset": [car],
                       "lidar": {"missed_ids": [car["id"]], "boxes": []},
                       "fusion": {"missed_ids": [], "boxes": []}},
            "third": {"scene": "scene-0916", "dataset": [pedestrian],
                      "lidar": {"missed_ids": [], "boxes": []},
                      "fusion": {"missed_ids": [], "boxes": []}},
        }
        summary = summarize_report(rows, ("lidar", "fusion"))
        classes = {row["label"]: row for row in summary["by_class"]}
        self.assertEqual(summary["frames_by_scene"], {"scene-0103": 2, "scene-0916": 1})
        self.assertEqual(summary["paired_changes"], {"recovered": 2, "newly_missed": 1})
        self.assertEqual(classes["car"]["paired_changes"], {"recovered": 1, "newly_missed": 1})
        self.assertEqual(classes["truck"]["detection_counts"]["fusion"],
                         {"matched": 0, "false_positives": 1, "missed": 0})
        baseline = summarize_report(rows, ("lidar",))
        self.assertNotIn("paired_changes", baseline)
        self.assertNotIn("fusion", baseline["detection_counts"])

    def test_matching_is_same_class_confidence_ordered_and_one_to_one(self):
        pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        frame = {"world_from_lidar": pose, "world_from_ego": pose}
        annotations = [{"id": "car", "class_name": "car", "center": [0, 0, 0]},
                       {"id": "bicycle", "class_name": "bicycle", "center": [5, 0, 0]}]
        predictions = [
            {"id": "duplicate", "class_name": "car", "center": [0, 0, 0], "confidence": .5},
            {"id": "high-confidence", "class_name": "car", "center": [1, 0, 0], "confidence": .9},
            {"id": "wrong-class", "class_name": "truck", "center": [5, 0, 0], "confidence": .8},
            {"id": "outside-range", "class_name": "car", "center": [55, 0, 0], "confidence": .99},
        ]
        result = compare(frame, predictions, annotations, .1)
        self.assertEqual([(box["id"], box["false_positive"]) for box in result["boxes"]],
                         [("high-confidence", False), ("wrong-class", True), ("duplicate", True)])
        self.assertEqual(result["missed_ids"], ["bicycle"])
        match = result["boxes"][0]
        self.assertEqual(match["matched_label_id"], "car")
        self.assertEqual(match["center_error_m"], 1.0)
        rechecked = compare(frame, [match], [], .1)["boxes"][0]
        self.assertTrue(rechecked["false_positive"])
        self.assertNotIn("matched_label_id", rechecked)
        self.assertNotIn("center_error_m", rechecked)

    def test_paired_original_results_must_match_their_recorded_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for mode in ("lidar", "fusion"):
                write_json(root / f"{mode}.json", {"meta": {"use_lidar": True, "use_camera": mode == "fusion"},
                                                   "results": {"keyframe": []}})
            for name in ("metrics.json", "lidar_metrics.json"):
                write_json(root / name, {"mean_ap": 0})
            write_json(root / "provenance.json", {"schema_version": 1, "upstream_repository": LCF3D_REPOSITORY,
                "upstream_revision": LCF3D_REVISION, "dataset": {"version": "v1.0-mini", "split": "mini_val", "samples": 1},
                "artifacts": {path.name: sha256(path) for path in root.iterdir()}})
            results, _ = read_lcf3d_run(root, "v1.0-mini")
            self.assertEqual(results["fusion"]["results"], {"keyframe": []})
            (root / "lidar.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lidar.json differs"):
                read_lcf3d_run(root, "v1.0-mini")
