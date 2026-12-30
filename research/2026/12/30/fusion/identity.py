"""Export an identity-filtered H3 field using contact-gated local damage memory."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from runpy import run_path
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
CONTACT = HERE.parent / "2026-12-30-contact"
COUPLED = HERE.parent / "2026-12-29-coupled"
GRID_WIDTH, GRID_HEIGHT = 42, 24
X, Y = np.meshgrid(np.arange(1, GRID_WIDTH - 1), np.arange(1, GRID_HEIGHT - 1))
WORKER_CELLS = np.column_stack((X.ravel(), Y.ravel()))
OTHER_BODY = np.array([[x, y, z] for x in (-2.20, 2.20) for y in (-0.93, 0.93) for z in (-0.60, 0.90)])


def damage_memory(observed, loaded):
    """Latch new record-high increments only on completion of their own loaded interval."""
    high = np.maximum.accumulate(np.maximum(observed, 0.), axis=0)
    increases = np.diff(high, axis=0)
    accepted = np.where(loaded[:-1], increases, 0.)
    history = np.concatenate((high[:1], high[:1] + np.cumsum(accepted, axis=0)))
    rejected = int(np.count_nonzero((increases > 0) & ~loaded[:-1]))
    return history, rejected


def intervals(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2).tolist()


def identify(event, phase):
    kind = event["kind"]
    if kind == "wheel":
        component = f"A/{('front-left', 'front-right')[event['wheel']]}-tire"
        anchor = component + "/curb-patch"
    elif kind == "door":
        component = "A/left-door"
        anchor = f"{component}/point-{event['node']}"
    else:
        component = "A/roof-frame"
        anchor = f"{component}/node-{event['node']:02d}"
    return dict(event, vehicle="A", component=component, anchor=anchor, phase=phase)


def worker_footprint(event):
    """Spatial contributors and write cells before the worker mixes the vectors."""
    dist = np.sum((WORKER_CELLS - event["xy"]) ** 2, axis=1)
    supported = dist < 3.24
    writes = supported & (np.exp(-0.5 * dist / .72**2) * event["weight"] > .045)
    return supported, writes


def other_vehicle_boxes(teacher, rotation, cameras):
    """Conservative B-car grid bounds, inclusive of its four wheels."""
    rotation_b = rotation(teacher[:, 13:16].astype(float))
    body = OTHER_BODY @ rotation_b.swapaxes(-1, -2) + teacher[:, None, 10:13] + [0., 0., .56]
    bounds = []
    for geometry, (_, view, intrinsics) in zip(body, cameras):
        positions = geometry @ view[:3, :3].T + view[:3, 3]
        if np.all(positions[:, 2] <= 0):
            bounds.append(None)
        elif np.any(positions[:, 2] <= 0):
            bounds.append((np.zeros(2), np.array([GRID_WIDTH - 1, GRID_HEIGHT - 1])))
        else:
            screen = positions @ intrinsics.T
            cells = screen[:, :2] / screen[:, 2, None] * [GRID_WIDTH / 1536, GRID_HEIGHT / 864] - .5
            bounds.append((cells.min(axis=0), cells.max(axis=0)))
    return bounds


def protect_identities(events, boxes):
    ranked = sorted(events, key=lambda e: (e["token"], e["phase"] != "contact", e["sample_frame"], e["anchor"]))
    by_token = defaultdict(list)
    selected, rejected = [], []
    for event in ranked:
        supported, writes = worker_footprint(event)
        a, b = event["window"]
        # Parts are visible at different instants within one token. Reserve B's
        # swept bounds for that whole interval plus the worker's 1-cell reads.
        cells = WORKER_CELLS[writes]
        b_boxes = (box for box in boxes[5 * a:5 * b] if box is not None)
        if any(np.any(np.all((cells >= low - 1) & (cells <= high + 1), axis=1)) for low, high in b_boxes):
            rejected.append((event, "other-vehicle"))
            continue
        previous = by_token[event["token"]]
        if any(event["component"] != component and np.any((supported & other_writes) | (other & writes))
               for component, other, other_writes in previous):
            rejected.append((event, "mixed-component-kernel"))
            continue
        previous.append((event["component"], supported, writes))
        selected.append(event)
    return selected, rejected


def roof_candidates(parts, token, window, frames, permanent, transient, impulse,
                    first_load, nodes, centers, rotation, cameras):
    actual = np.where(transient > 0, permanent + transient, 0.)
    candidates = {}
    for phase, displacement in (("permanent", permanent), ("contact", actual)):
        for event in parts["roof_events"](token, window, frames, displacement, permanent, impulse,
                                          first_load, nodes, centers, rotation, cameras):
            node, frame = event["node"], event["sample_frame"]
            event = identify(event, phase)
            event["permanent_m"] = float(permanent[frame, node])
            event["elastic_m"] = float(transient[frame, node]) if phase == "contact" else 0.
            previous = candidates.get(node)
            if previous is None or frame <= previous["sample_frame"]:
                candidates[node] = event
    return candidates.values()


def generate(motion, name):
    parts = run_path(str(CONTACT / "parts.py"))
    reference = parts["generate"](motion, name)
    data = parts["motion_arrays"](motion)
    geometry = run_path(str(COUPLED / "witness" / "witness.py"))
    cameras, nodes, windows = parts["camera_support"]()
    settings = motion.with_name("solve.json")
    params = json.loads(settings.read_text()) if settings.is_file() else {}

    state = data["teacher"]
    loads = data.get("loads", state[:, [26, 27, 25, 25]])
    tire_loaded, roof_loaded, pair_loaded = (loads[:, i] > 0 for i in (0, 1, 3))
    registration = parts["door_registration"](state, params, loads[:, 3])
    door, rejected_door = damage_memory(state[:, 20], pair_loaded)
    cap = data["cap"][:, 0]
    roof = data.get("roof")
    impulse = np.maximum(0., roof[:, 0, :, 1]) if roof is not None else np.zeros_like(cap)
    node_load = (impulse > 0) & roof_loaded[:, None] if roof is not None else np.broadcast_to(roof_loaded[:, None], cap.shape)
    permanent, rejected_roof = damage_memory(cap, node_load)
    if "surface" in data:
        surface = data["surface"][:, 0]
    elif roof is not None:
        surface = np.concatenate((np.zeros_like(cap[:1]), roof[:-1, 0, :, 5]))
    else:
        surface = cap
    # Read the physical elastic component relative to the solver cap. Stripped
    # permanent increments must never return through the transient route.
    previous_load = np.concatenate((np.zeros_like(node_load[:1]), node_load[:-1]))
    elastic = np.maximum(surface - cap, 0.)
    transient = np.where(previous_load & (elastic >= parts["ROOF_MIN"]), elastic, 0.)

    rotation = geometry["rotation"](state[:, 3:6].astype(float))
    centers = state[:, :3] + [0., 0., .56]
    nodes = nodes - [0., 0., .56]
    hits = np.flatnonzero(roof_loaded)
    first_roof = int(hits[0]) if len(hits) else None
    # Tire pulses retain the parent's per-wheel geometric witness and load gate.
    events = [identify(event, "contact") for event in reference["events"] if event["kind"] == "wheel"]
    for token in range(1, parts["TOKEN_LIMIT"]):
        window = windows[token]
        frames = np.arange(5 * window[0], 5 * window[1])
        events.extend(roof_candidates(parts, token, window, frames, permanent, transient, impulse,
                                      first_roof, nodes, centers, rotation, cameras))
        events.extend(identify(event, "frozen") for event in parts["door_events"](
            token, window, frames, door, loads[:, 3], registration, centers, rotation, cameras))

    boxes = other_vehicle_boxes(state, geometry["rotation"], cameras)
    selected, rejected = protect_identities(events, boxes)
    rejected_counts = dict(Counter(reason for _, reason in rejected))
    audit = dict(
        contact_windows_physics=dict(curb=intervals(tire_loaded), roof=intervals(roof_loaded), pair=intervals(pair_loaded)),
        unsupported_increments=dict(left_door=rejected_door, roof_nodes=rejected_roof),
        source_config_events=len(reference["events"]), projected_candidates=len(events),
        rejected=rejected_counts,
        rejected_anchors=[dict(anchor=e["anchor"], token=e["token"], reason=reason) for e, reason in rejected],
    )
    return dict(reference, events=selected, mode="load" if selected else "empty", identity=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    staged = None
    try:
        if args.motion.resolve() == args.output.resolve() or (
                args.output.exists() and args.motion.samefile(args.output)):
            raise ValueError("output must not overwrite the input motion archive")
        config = generate(args.motion, args.output.stem)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as file:
            staged = Path(file.name)
            json.dump(config, file, indent=2, allow_nan=False)
            file.write("\n")
        staged.replace(args.output)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    print(dict(Counter(event["phase"] for event in config["events"])))


if __name__ == "__main__":
    main()
