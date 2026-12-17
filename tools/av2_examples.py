"""Public AV2 Sensor validation recordings offered by Perception Studio."""

import json
from pathlib import Path
from uuid import UUID


_file = Path(__file__).resolve().parents[1] / "config/av2_driving_examples.json"
_data = json.loads(_file.read_text(encoding="utf-8"))
if _data["schema_version"] != 1:
    raise ValueError("Unsupported Argoverse 2 example catalogue.")

SCENES = {key: entry["id"] for key, entry in _data["scenes"].items()}


def log_id(value):
    if value in SCENES:
        return SCENES[value]
    if str(UUID(value)) == value:
        return value
    raise ValueError("Use a known Argoverse 2 example or a canonical validation log UUID.")
