"""Attribute the official two-stage EPDMS to individual follow-up scenes."""

from hashlib import sha256
import json
from math import fsum, hypot, isclose, isfinite
from pathlib import Path
import sys


DETAILS = "branches.json"
SCORE_COLUMNS = ("token", "weight", "score", "start_point_x", "start_point_y", "endpoint_x", "endpoint_y")


def run_official_score(trace_path):
    from navsim.planning.script import run_pdm_score_from_submission as official

    finalize = official.compute_final_scores
    snapshot = None

    def observe(rows):
        nonlocal snapshot
        result = finalize(rows)
        snapshot = result.copy(deep=True)
        return result

    official.compute_final_scores = observe
    try:
        official.main()
    finally:
        official.compute_final_scores = finalize
    if snapshot is None:
        raise RuntimeError("NAVSIM did not produce valid pseudo closed-loop scores")
    # The pinned scorer retains Stage 2 endpoints as well, but only Stage 1 endpoints are used for weighting.
    rows = snapshot.loc[:, list(SCORE_COLUMNS)].to_dict("records")
    trace_path.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def require_close(estimated, official, label):
    if not isclose(estimated, official, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"NAVSIM branch details do not match {label}: {estimated} vs {official}")


def attribute(rows, groups, scores, summary_keys):
    trace = {row["token"]: row for row in rows}
    parents = {parent: [pair[index] for pair in pairs]
               for current, previous, pairs in groups for index, parent in enumerate((current, previous))}
    expected = set(parents) | {token for children in parents.values() for token in children}
    if len(trace) != len(rows) or trace.keys() != expected:
        raise ValueError("NAVSIM branch details must cover each official token once")
    for token, row in trace.items():
        require_close(float(row["score"]), scores[token], f"score for {token}")

    details = {}
    stages = []
    for parent, children in parents.items():
        parent_score = scores[parent]
        origin = trace[parent]
        weights = [float(trace[token]["weight"]) for token in children]
        if not all(0 <= weight <= 1 for weight in weights):
            raise ValueError(f"NAVSIM returned invalid branch weights for {parent}")
        total = fsum(weights)
        require_close(total, 1., f"weight sum for {parent}")
        stage = fsum(weight * scores[token] for token, weight in zip(children, weights)) / total
        stages.append(stage)
        for token, weight in zip(children, weights):
            row = trace[token]
            distance = hypot(float(row["start_point_x"]) - float(origin["endpoint_x"]),
                             float(row["start_point_y"]) - float(origin["endpoint_y"]))
            if not isfinite(distance):
                raise ValueError(f"NAVSIM returned a non-finite endpoint distance for {token}")
            score = scores[token]
            factor = parent_score * weight / (len(parents) * total)
            details[token] = {"parent": parent, "weight": weight, "distance_m": distance, "score": score,
                              "parent_score": parent_score, "epdms_contribution": factor * score,
                              "epdms_loss": factor * (1. - score)}

    require_close(fsum(scores[parent] for parent in parents) / len(parents), scores[summary_keys[0]], "Stage 1")
    require_close(fsum(stages) / len(parents), scores[summary_keys[1]], "Stage 2")
    require_close(fsum(row["epdms_contribution"] for row in details.values()), scores[summary_keys[2]], "EPDMS")
    return details


def write_details(csv_file, details):
    report = {"schema_version": 1, "scores_sha256": sha256(csv_file.read_bytes()).hexdigest(), "branches": details}
    with csv_file.with_name(DETAILS).open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


def read_details(csv_file, stages):
    source = csv_file.with_name(DETAILS)
    if not source.is_file():
        return None
    report = json.loads(source.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1 or report.get("scores_sha256") != sha256(csv_file.read_bytes()).hexdigest():
        raise ValueError(f"{source} does not match the supplied score CSV")
    branches = report["branches"]
    if branches.keys() != stages[1] or {row["parent"] for row in branches.values()} != stages[0]:
        raise ValueError(f"{source} does not match the official scenario scope")
    return branches


def compare_details(reference, candidate):
    rows = []
    for token, new in candidate.items():
        old = reference[token]
        if old["parent"] != new["parent"]:
            raise ValueError(f"Different Stage 1 parents for {token}")
        rows.append({"token": token, "reference": old, "candidate": new,
                     "contribution_delta": new["epdms_contribution"] - old["epdms_contribution"]})
    return {
        "largest_contribution_drops": sorted((row for row in rows if row["contribution_delta"] < -1e-9),
                                             key=lambda row: (row["contribution_delta"], row["token"]))[:5],
        "largest_candidate_losses": sorted((row for row in rows if row["candidate"]["epdms_loss"] > 1e-9),
                                          key=lambda row: (-row["candidate"]["epdms_loss"], row["token"]))[:5],
    }


if __name__ == "__main__":
    run_official_score(Path(sys.argv.pop(1)))
