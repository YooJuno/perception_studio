"""Five supported object classes in the driving perception workbench."""

import json
from pathlib import Path


# This is the native CenterPoint worker's wire order.
CLASSES = ("car", "truck", "bus", "bicycle", "pedestrian")
_file = Path(__file__).resolve().parents[1] / "config/driving_classes.json"
_taxonomy = json.loads(_file.read_text(encoding="utf-8"))
if _taxonomy["schema_version"] != 1 or tuple(_taxonomy["classes"]) != CLASSES:
    raise ValueError("The driving dataset taxonomy and detector output classes differ.")


def reference_class(dataset, name):
    taxonomy = _taxonomy["reference"].get(dataset)
    if taxonomy is not None:
        return taxonomy.get(name)
    return name if name in CLASSES else None
