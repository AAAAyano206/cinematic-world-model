"""Run the installed CLI with the inertial or verified learned example."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def reproduce(output, checkpoint):
    examples = Path(__file__).parent
    with TemporaryDirectory() as folder:
        if checkpoint is None:
            source = examples / "input.json"
        else:
            data = json.loads((examples / "checkpoint-observed.json").read_text())
            data["checkpoint"] = str(checkpoint)
            source = Path(folder) / "input.json"
            source.write_text(json.dumps(data), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cinematic_world_model",
                str(source),
                "--out",
                str(output),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="published factor32.pt for CPU inference"
    )
    args = parser.parse_args()
    reproduce(args.out, args.checkpoint)
