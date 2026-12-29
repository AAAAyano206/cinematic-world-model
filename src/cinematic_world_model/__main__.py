import argparse
import json
from pathlib import Path

from . import __version__
from .api import run


def main():
    parser = argparse.ArgumentParser(description=__package__.replace("_", " "))
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        args.out.mkdir(parents=True, exist_ok=True)
        result = run(data, args.out)
        temporary = args.out / ".result.json.tmp"
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(args.out / "result.json")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
