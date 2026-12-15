"""Use an existing torch runtime or bootstrap a separate environment for optional models."""

from importlib.metadata import PackageNotFoundError, version
import argparse
from pathlib import Path
import subprocess
import sys

if __package__:
    from .research_torch import cpu_environment
else:
    from research_torch import cpu_environment


def launch():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["parking", "semantics", "sequence"])
    options, arguments = parser.parse_known_args()
    task = options.task
    script = {
        "sequence": "parking_sequence.py",
        "parking": "parking_vision.py",
        "semantics": "surround_semantics.py",
    }[task]
    home = Path(arguments[0])
    if script == "parking_vision.py":
        home = home.parent
    try:
        required = ["torchvision", "shapely", "scipy", "transformers"]
        ready = (
            tuple(map(int, version("torch").split(".")[:2])) >= (2, 6)
            and all(version(name) for name in required)
            and version("transformers").startswith("4.")
        )
    except PackageNotFoundError:
        ready = False
    python = (
        sys.executable
        if ready
        else cpu_environment(
            home / "surround-runtime",
            "surround-v1",
            [
                "transformers==4.57.6",
                "opencv-python-headless>=4.10,<4.12",
                "numpy>=1.26,<2.3",
                "scipy>=1.13,<1.16",
                "shapely>=2,<3",
                "ijson",
                "certifi",
                "PyYAML",
                "Pillow",
            ],
            "from transformers import SegformerForSemanticSegmentation; import shapely, cv2, torchvision, scipy",
        )
    )
    return subprocess.call([str(python), "-Bu", str(Path(__file__).with_name(script)), *arguments])


if __name__ == "__main__":
    sys.exit(launch())
