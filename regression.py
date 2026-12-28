"""Offline replay of project G46 search/guard and G53 run classification."""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")
DEV_SEEDS = [9652971, 9652972, 9652973]
REPLAY_SEEDS = DEV_SEEDS + [9653171, 9653172, 9653173]
PHASES = ("roll", "wheel", "contact", "slide")
DEFAULT = dict(metal=.985, projection=.68, innovation=.09, skin=1., near=0.,
               temporal=0., stretch=1., orthogonal=1., detail=0., contact=0.,
               lamp=0., history=0.)


def read(name):
    return json.loads((DATA / name).read_text())


def features(stage):
    vectors = []
    for anchor, shape, score in zip(stage["anchors"][:3], stage["projection"][:3],
                                    stage["scores"][:3], strict=True):
        metrics = score["metrics"]
        tracking = [
            anchor[key]["p95_of_p95"]
            if anchor[key]["usable"] >= 3 and anchor[key]["p95_of_p95"] is not None
            else 50.0
            for key in PHASES
        ]
        vectors.append([shape["projection"], *tracking, metrics["roll"],
                        metrics["impact"], metrics["slide"], metrics["unsupported_total"],
                        np.mean(list(score["material"].values())), metrics["flicker_proxy"]])
    return np.asarray(vectors, dtype=float)


def search(stages, tag):
    source = {"tune": "finish", "refine": "tune"}[tag]
    direct = features(stages["direct"])
    baseline = features(stages["split"])
    photo = features(stages["finish"])
    current = features(stages[source])
    parent = stages[source]["config"]
    reasons = Counter(reason for row in stages[source]["gate"][:3] for reason in row["veto"])
    before = np.median(current, axis=0)
    retained = float(np.min(current[:, 0] / direct[:, 0]))
    risk = np.max(current[:, 1:5] / np.maximum(.15, direct[:, 1:5]), axis=0)
    response = np.median(photo - baseline, axis=0)
    bridge = np.median(direct - baseline, axis=0)
    base = np.median(baseline, axis=0)
    scale = np.maximum(np.median(direct, axis=0), 1e-5)

    recipe = []
    for condition, op in [
        (retained < 1 or before[0] < np.median(direct[:, 0]), "gain"),
        (reasons["roll-registration"] or max(risk[:2]) > .7, "temporal"),
        (reasons["slide"] or risk[3] > .65, "hold-slide"),
        (reasons["impact"] or risk[2] > .55, "roof-buffer"),
        (response[9] > 0 or response[10] > .03, "lambert"),
    ]:
        if condition:
            recipe.append(op)
    if tag == "refine":
        if retained < .98:
            recipe.extend(("tangent", "core"))
        elif risk[0] > .50:
            recipe.append("cut-halo")
        else:
            recipe.append("recenter")
        if risk[3] > .6:
            recipe.append("metals-only")
        if before[9] > np.median(photo[:, 9]):
            recipe.append("lambert")

    grid = list(product(
        (0., .17, .36, .57, .78, .98), (.06, .36, .70, 1., 1.35),
        (.16, .52, .84, 1.), (0., .035, .09), (0., .24, .55),
    ))
    candidates, losses = [], []
    for projection, skin, trim, innovation, near in grid:
        if (retained < .95 and projection > .57
                or retained < .88 and trim < .52
                or risk[3] > .8 and skin > 1.
                or reasons["roll-repaint"] and innovation > .04
                or response[9] < 0 and skin < .30
                or tag == "refine" and abs(projection - parent["projection"]) < .06):
            continue
        config = DEFAULT | dict(
            projection=projection, skin=skin, temporal=trim, innovation=innovation,
            near=near, history=.02 if risk[3] > .6 else .23, metal=.998,
            stretch=1.85 if retained < .96 else 1.14, lamp=.6, detail=.23,
            contact=.23 if retained < .90 else .08,
        )
        estimate = base + bridge * ((.68 - projection) / .68) + response * skin
        if tag == "refine":
            prev_prediction = base + bridge * ((.68 - parent["projection"]) / .68) + response * parent["skin"]
            proximity = np.exp(-2 * abs(projection - parent["projection"]) - abs(skin - parent["skin"]))
            estimate += .72 * proximity * (before - prev_prediction)

        ratio = estimate[0] / scale[0] * (.94 + .06 * trim)
        candidates.append(config)
        losses.append([
            max(0., 1.01 - ratio) + .025 * abs(near - .24),
            np.max(estimate[1:5] / scale[1:5]) + .18 * trim + .9 * innovation + .06 * near,
            np.max(estimate[5:8] / scale[5:8]) + .04 * trim + .30 * innovation,
            estimate[9] / scale[9] + .005 * abs(skin - 1.) + .002 * abs(near - .24),
            estimate[8] / scale[8] + .035 * skin + .15 * innovation + .03 * near,
        ])

    values = np.asarray(losses)
    frontier = [
        i for i, row in enumerate(values)
        if not ((values <= row).all(1) & (values < row).any(1)).any()
    ]
    normalized = (values - values.min(0)) / np.maximum(1e-8, np.ptp(values, axis=0))
    weighted = normalized * [1.85 if retained < .98 else 1.15, 1., 1., .76, .68]
    best = min(frontier, key=lambda i: (max(weighted[i]), sum(weighted[i]), i))
    if tag == "refine" and retained < .95:
        recipe.append("core")
    return dict(source=source, development=DEV_SEEDS, reasons=dict(reasons),
                config=candidates[best], operators=list(dict.fromkeys(recipe)),
                enumerated=len(grid), remaining=len(values), frontier=len(frontier),
                index=best, objectives=values[best].tolist())


def indexed(rows, seeds=REPLAY_SEEDS):
    if [row["seed"] for row in rows] != seeds:
        raise ValueError("Unexpected seed order or incomplete sample set")
    return {row["seed"]: row for row in rows}


def guard(stages, historical, tag):
    prior_order = ("adapt", "retain", "direct", "bridge", "parts", "revise", "split", "finish", "tune")
    if tag == "tune":
        prior_order = prior_order[:-1]
    prior = {name: indexed(stages[name]["scores"] if name in stages else historical[name])
             for name in prior_order}
    reference = indexed(historical["reference"])
    stage = stages[tag]
    target = indexed(stages["direct"]["projection"])
    shape = indexed(stage["projection"])
    gate = indexed(stage["gate"])
    margins = {"metrics": dict(roll=.5, impact=.5, slide=.5, unsupported_peak=24, unsupported_total=40),
               "material": dict(black=.5, white=.5, glass=.5, tyre=.5)}
    rows = []
    scores = indexed(stage["scores"])
    for (seed, score), anchor in zip(scores.items(), stage["anchors"], strict=True):
        reasons = list(gate[seed]["veto"])
        if gate[seed]["gain"] is not True and seed not in DEV_SEEDS:
            reasons.append("no-landing-win")
        ratio = shape[seed]["projection"] / target[seed]["projection"]
        if ratio < .95:
            reasons.append("structure-loss")
        for key, frames, limit in (("roll", 8, .50), ("contact", 6, .85),
                                   ("slide", 40, .5), ("wheel", 6, .75)):
            evidence = anchor[key]
            if (evidence["usable"] < frames or evidence["coverage"] < .8
                    or evidence["p95_of_p95"] is None):
                reasons.append("weak-" + key)
            elif evidence["p95_of_p95"] > limit:
                reasons.append("motion-" + key)
        if anchor["wheel_count"] < 8 or (anchor["wheel_center_proxy"] or 0) > .5:
            reasons.append("wheel-centre")
        lost = []
        for group, fields in margins.items():
            for field, tolerance in fields.items():
                best = min(prior, key=lambda name: prior[name][seed][group][field])
                best_value = prior[best][seed][group][field]
                current = score[group][field]
                if best_value + tolerance < reference[seed][group][field] and current > best_value + tolerance:
                    lost.append([field, best, best_value, current])
        rows.append(dict(seed=seed, transfer_ratio=ratio, forgone=lost, veto=reasons,
                         admissible=not reasons and not lost))
    return dict(tag=tag, eligible=all(row["admissible"] for row in rows), rows=rows,
                visual_review_required=True)


def g53(receipts):
    formal = {name for name in receipts["formal_takes"] if name.startswith("g4-")}
    runs = receipts["runs"]
    if len(formal) != 3 or not formal <= runs.keys():
        raise ValueError("Incomplete formal G53 runs")
    if sorted(runs[name]["seed"] for name in formal) != REPLAY_SEEDS[3:]:
        raise ValueError("Formal G53 seeds do not match the registered cohort")
    executed, excluded = [], []
    for name, row in runs.items():
        if name not in formal:
            excluded.append(name)
            continue
        if not (
            row["ok"] is True
            and row["seed"] == row["base_trace_seed"]
            and row["packed_target_idx_numel"] == row["packed_target_idx_unique"] == 32256
            and (row["packed_target_idx_min"], row["packed_target_idx_max"]) == (36678, 68933)
            and row["packed_target_idx_is_identity"] is False
            and row["forward_steps"] == row["lock_steps"] == 14
            and len(row["force_l2_by_step"]) == len(row["force_rows_by_step"]) == 14
            and all(math.isfinite(n) and n > 0 for n in row["force_l2_by_step"])
            and math.isclose(sum(row["force_l2_by_step"]), row["jflux_force_l2_sum"], rel_tol=1e-6)
            and all(n == row["jflux_rows"] > 0 for n in row["force_rows_by_step"])
            and row["lock_unselected_maxabs_all_zero"] is True
            and row["lock_native_preserved_all"] is True
            and row["public_audio_streams"] == 0
        ):
            raise ValueError(f"Inconsistent archived run: {name}")
        executed.append(name)
    review = receipts["review"]
    if review["reviewer"] != "independent_director_model" or review["pairs_reviewed"] != len(executed):
        raise ValueError("Incomplete visual review")
    return dict(formal_executed=executed, excluded_wrong_conditions=excluded,
                visual_review=review, advance=review["verdict"] == "pass"
                and review["pairs_improved"] == len(executed))


def replay():
    data = read("g46-input.json")
    stages, historical = data["stages"], data["historical"]
    g46 = {}
    for name in ("tune", "refine"):
        measured = stages[name]["rgb"]
        if sorted(r["name"] for r in measured) != [f"{name}-{i}" for i in range(6)]:
            raise ValueError("Incomplete six-seed RGB manifest")
        if not all(len(r["sha256"]) == 96 and all(
                len(s) == 64 and all(c in "0123456789abcdef" for c in s)
                for s in r["sha256"]) for r in measured):
            raise ValueError("Invalid RGB frame hashes")
        g46[name] = dict(proxy_search=search(stages, name),
                         archived_measured_configurations=1,
                         archived_video_runs=len(measured),
                         measured_guard=guard(stages, historical, name))
    return {"g46": g46, "g53_g4": g53(read("g53-g4.json"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="omit per-seed veto details")
    args = parser.parse_args()
    result = replay()
    if args.summary:
        for generation in result["g46"].values():
            generation["measured_guard"].pop("rows")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
