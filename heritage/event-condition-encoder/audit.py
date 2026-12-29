"""Replay physical-input, tensor intervention and decoded-prefix evidence."""
import argparse
from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def by_seed(path):
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["seed"]].append(row)
    return groups


def read_json(path):
    return json.loads(path.read_text())


def force_audit(data):
    """Recompute immediate G3 squared L2 attribution and zero-effect gates."""
    rows = by_seed(data / "g3-registered-cells.csv")
    norms = by_seed(data / "g3-step-norms.csv")
    report = {}
    for seed, assigned in sorted(rows.items()):
        steps = norms[seed]
        original_energy = fsum(float(step["replayed_l2"]) ** 2 for step in steps)
        corners = {}
        for corner in range(4):
            component = [row for row in assigned if int(row["corner"]) == corner]
            energy = fsum(float(step[f"c{corner}_l2"]) ** 2 for step in steps)
            corners[str(corner)] = {
                "assigned_rows": len(component),
                "nearest_rows": sum(row["placement"] == "nearest_same_token" for row in component),
                "removed_squared_energy": energy,
                "energy_share_pct": 100 * energy / original_energy if original_energy else None,
            }
        report[seed] = {
            "active_rows": len(assigned),
            "steps": len(steps),
            "total_squared_energy": original_energy,
            "corners": corners,
            "max_abs_l2_error_vs_runtime": max(
                abs(float(step["replayed_l2"]) - float(step["runtime_l2"])) for step in steps
            ),
            "ungated_changed_rows": sum(float(row["amp"]) != float(row["ungated_amp"])
                                        for row in assigned),
            "protected_overlap_rows": sum(int(row["protected"]) for row in assigned),
        }
    return report


def prefix_audit(data):
    """Replay thresholded output changes without merging the three evidence clocks."""
    g1 = {}
    for seed, frames in sorted(by_seed(data / "g1-frame-diffs.csv").items()):
        changed = sorted(int(row["frame"]) for row in frames if int(row["max_abs_channel_max"]) > 0)
        g1[seed] = {
            "first_decoded_difference_frame": changed[0] if changed else None,
            "changed_frames_before_f39": sum(frame < 39 for frame in changed),
        }
    g3 = {}
    for seed, row in sorted(read_json(data / "g3-output-timeline.json").items()):
        first = row["first_frame_mean_abs_gt_0.1"]
        g3[seed] = {
            "first_mean_abs_gt_0_1_frame": first,
            "direct_support_start_frame": 43,
            "lead_frames": 43 - first if first is not None and first < 43 else 0,
        }
    diagnostic = read_json(data / "g52-pair-diagnostic.json")
    ticks = defaultdict(list)
    for row in read_csv(data / "g52-physical-ticks.csv"):
        if float(row["rebound_max_m"]) > 0:
            ticks[row["arm"]].append(int(row["tick"]))
    return {
        "g53_g1": g1,
        "g53_g3": g3,
        "g52": {
            "physical_first_positive_tick_by_arm": {
                arm: min(ticks[arm], default=None) for arm in ("rebound", "norebound")
            },
            "reference_first_decoded_difference_frame": diagnostic["source_first_decode_difference_frame"],
            "reference_changed_pixels_f0_36": diagnostic["source_pixels_changed_f0_36"],
            "generated_prefix_mean_pixels_gt24": {
                seed: row["px_gt24"] for seed, row in diagnostic["generated_prefix"].items()
            },
        },
    }


def g4_audit(data):
    """Join historical tensor ablations to the corresponding runtime receipts."""
    offline = read_json(data / "g4-offline-ablation.json")
    runtime = read_json(data / "g4-runtime.json")
    results = {}
    for name, take in runtime.items():
        seed_index = name[-1]
        ablation = offline[seed_index]
        results[name] = {
            "formal": take["formal"],
            "paired_runtime_seed": take["seed"] == take["base_trace_seed"],
            "packed_target_bounds": [take["packed_target_idx_min"], take["packed_target_idx_max"]],
            "changed_rows_match_offline": all(count == ablation["rows_nonzero"]
                                              for count in take["force_rows_by_step"]),
            "force_l2_max_abs_error": max(abs(norm - ablation["l2_total"])
                                          for norm in take["force_l2_by_step"]),
            "c3_ablation_rows": ablation["per_corner_ablation"]["c3"]["rows_l2_change_when_removed"],
            "contact_event_cut_remaining_rows": ablation["contact_event_cut_remaining_rows"],
            "signed_force_flip_residual_l2": ablation["physical_force_sign_flip_residual_l2"],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    print(json.dumps({
        "g53_g3_tensor_attribution": force_audit(args.data),
        "decoded_prefix_audit": prefix_audit(args.data),
        "g53_g4_offline_vs_runtime": g4_audit(args.data),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
