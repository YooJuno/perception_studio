"""Public BOP YCB-Video submissions used by the desktop pose reviewer."""

from fetch_examples import Budget, cache_lock, fetch_file, json_file

_BASE = "https://bop.felk.cvut.cz"
_SUBMISSIONS = {
    "3PTv2": (44629, "3ptv2_ycbv-test_7f44650d-9ede-4df4-980c-0156ff979e1d.csv",
              "d8bb39508c0fdf34a4a96f609c52fee35132249c72c05fe3a177c10de17d2203"),
    "CIPE-6D++": (55975, "cipe-6d-multi-2d-detections_ycbv-test_5f52bda0-f9f0-4236-982d-9269bb20ba3a.csv",
                  "0458ed628a056b43d6cf176dfb7b167ebba2c8fd824f2003119bd6dcad638142"),
    "FoundationPose-SRTP": (55081, "srtp-foundationpose-unseen_ycbv-test_89b1844a-26c3-4a4c-9918-19cae842f3a4.csv",
                           "ce01b17bb5793264ff31835b2bdccfe0fe28117ff40cf6fcb51d75c1b8904af6"),
    "WAPR-v2.1": (36523, "waprv21f3dt2d_ycbv-test_133a533e-91ca-4f6d-827d-87937a41dcd3.csv",
                  "d0cae38db4857d422ba5b5ac85f613b2180e46d87688dd39faeaedb8387d0af2"),
}


def fetch_published_bop(cache, progress, cancel, max_bytes):
    dataset = "bop-ycbv-poses"
    output = cache / dataset
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache):
        output.mkdir(parents=True, exist_ok=True)
        budget = Budget(output / "download-ledger.json", max_bytes, dataset_id=dataset,
                        progress=progress, cancel=cancel)
        files = []
        for model, (submission, filename, digest) in _SUBMISSIONS.items():
            url = f"{_BASE}/media/subs/{filename}"
            record = fetch_file(url, output, f"{model}.csv", budget, expected=digest)
            files.append({**record, "method": model, "submission": f"{_BASE}/sub_info/{submission}/"})
        result = {"complete": True, "dataset": dataset, "path": str(output), "submissions": files,
                  "downloaded_bytes": budget.bytes_done}
        json_file(output, "SOURCE.json", result, replace=True)
    return result
