"""Join archived Forge branch metrics with the independent visual gate record."""
import argparse
import json
from pathlib import Path


def compare(data):
    visual = json.loads((data / "rebar-visual.json").read_text())
    branches = {
        name: {
            **review,
            "boundary_coverage": json.loads((data / f"{name}.json").read_text())[
                "visible_boundary_edge_coverage_mean"
            ],
        } for name, review in visual.items()
    }
    highest = max(branches, key=lambda name: branches[name]["boundary_coverage"])
    valid = [name for name, review in branches.items() if review["metric_depth_valid"]]
    valid_highest = max(valid, key=lambda name: branches[name]["boundary_coverage"])
    return {
        "branches": branches,
        "highest_coverage": highest,
        "highest_coverage_valid_depth": valid_highest,
        "qualified_branches": [name for name in valid if branches[name]["qualified_seconds"] > 0],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(compare(parser.parse_args().data), ensure_ascii=False, indent=2))
