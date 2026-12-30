"""Export component transport fields on the frozen Cushion main camera."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from runpy import run_path
from tempfile import NamedTemporaryFile

import numpy as np


COUPLED = Path(__file__).resolve().parents[1] / "2026-12-29-coupled"
FRAMES = 480
PHYSICS_PER_VIDEO = 5
TOKEN_LIMIT = 28
GRID = np.array([42, 24])
IMAGE = np.array([1536, 864])
MIN_VECTOR = 0.003
ROOF_MIN = 0.006
DOOR_EPS = 1e-6
DOOR_HALF_SPACING = 0.24


def motion_arrays(path):
    layout = {"teacher": (FRAMES, 28), "mounts": (FRAMES, 4, 3), "cap": (FRAMES, 2, 16),
              "surface": (FRAMES, 2, 16), "roof": (FRAMES, 2, 16, 16), "loads": (FRAMES, 20)}
    with np.load(path, allow_pickle=False) as data:
        fields = {key: np.asarray(data[key], dtype=None if key == "teacher" else float)
                  for key in layout if key in data}
    for key in ("teacher", "mounts", "cap"):
        if key not in fields:
            raise ValueError(f"missing motion array {key}")
    for key, values in fields.items():
        if values.shape != layout[key] or not np.isfinite(values).all():
            raise ValueError(f"{key} must have shape {layout[key]} and contain finite values")
    return fields


def camera_support():
    camera = run_path(str(COUPLED / "code" / "camera.py"))["project"]
    with np.load(COUPLED / "inputs" / "camera.npz", allow_pickle=False) as data:
        track = data["path"]
    nodes = np.array(json.loads((COUPLED / "scan.json").read_text())["nodes"])[:, :3]
    windows = json.loads((COUPLED / "ablation" / "offline.json").read_text())["nominal_token_frames_half_open"]
    if (track.shape != (FRAMES, 2) or nodes.shape != (16, 3) or len(windows) < TOKEN_LIMIT
            or not np.isfinite(track).all() or not np.isfinite(nodes).all()):
        raise ValueError("invalid Cushion camera or H3 layout")
    return [camera(frame, track) for frame in range(FRAMES)], nodes, windows


def curb_planes(params, geometry):
    height = geometry["HEIGHT"] + float(params.get("height", 0))
    facets = int(params.get("facets", 1))
    if not 0 < height < geometry["DEPTH"] / geometry["BEVEL"] or not 1 <= facets <= 128:
        raise ValueError("invalid short-curb geometry in solve.json")
    normals, bounds, vertices = geometry["curb"](height)
    if facets > 1:
        pairs = ((0, 4), (1, 4), (2, 4), (3, 4), (0, 2), (0, 3), (1, 2), (1, 3))
        extra = [normals[i] * k + normals[j] * (facets - k)
                 for i, j in pairs for k in range(1, facets)]
        normals = np.vstack((normals, extra))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        bounds = (vertices @ normals.T).max(axis=0)
    return normals, bounds


def project_event(kind, token, window, sample, source, target, camera, weight, **part):
    _, view, intrinsics = camera
    points = np.stack((source, target)) @ view[:3, :3].T + view[:3, 3]
    if np.any(points[:, 2] <= 0):
        return None
    screen = points @ intrinsics.T
    cells = screen[:, :2] / screen[:, 2, None] * (GRID / IMAGE) - 0.5
    if np.any(cells < 0) or np.any(cells > GRID - 1):
        return None
    origin, destination = cells
    vector = destination - origin
    distance = np.linalg.norm(vector)
    if distance < MIN_VECTOR:
        return None
    # The worker only interpolates from immediate neighbors of interior cells.
    nearest = np.clip(np.rint(destination), 1, GRID - 2)
    dist2 = float(np.sum((nearest - destination) ** 2))
    if dist2 >= 3.24 or np.exp(-0.5 * dist2 / 0.72**2) * weight <= 0.045:
        return None
    return dict(kind=kind, token=token, frame=PHYSICS_PER_VIDEO * window[0], window=window,
                sample_frame=int(sample), xy=destination.tolist(),
                vector=(vector * min(1, 0.8 / distance)).tolist(), weight=float(weight), **part)


def wheel_events(token, window, indices, loads, tires, normals, bounds, cameras):
    active = indices[loads[indices, 0] > 0]
    if not len(active):
        return
    # Use the same max-of-minima supporting-face test as the coupled solver.
    signed = tires[active] @ normals.T - bounds
    face_gap = signed.min(axis=2)
    for wheel in range(2):
        gaps = face_gap[:, wheel].max(axis=-1)
        for j in np.argsort(gaps, kind="stable"):
            gap = gaps[j]
            if gap >= -0.001:
                break
            f = active[j]
            face = int(face_gap[j, wheel].argmax())
            tread_point = int(signed[j, wheel, :, face].argmin())
            raw = tires[f, wheel, tread_point]
            normal = normals[face]
            moved = raw - gap * normal
            # Alternating projection also enforces road clearance at the patch.
            for _ in range(4):
                moved[2] = max(moved[2], 0.)
                moved += max(0., bounds[face] - moved @ normal) * normal
            if moved[2] < -1e-6 or np.linalg.norm(moved - raw) > 0.117:
                continue
            event = project_event("wheel", token, window, f, raw, moved, cameras[f], 1.,
                                  wheel=wheel, signed_gap_m=float(gap), curb_face=face)
            if event is not None:
                yield event
                break


def roof_events(token, window, indices, surface, cap, impulse, first_load, nodes, centers, rotation, cameras):
    if first_load is None:
        return
    for node, loc in enumerate(nodes):
        row, col = divmod(node, 4)
        edge = np.array([int(row == 3) - int(row == 0), int(col == 3) - int(col == 0), 0.])
        for f in indices:
            deformation = surface[f, node]
            if f <= first_load or deformation < ROOF_MIN:
                continue
            matrix = rotation[f]
            raw = centers[f] + matrix @ loc
            moved = raw - matrix[:, 2] * deformation
            ray = (cameras[f][0] - moved) @ matrix
            if moved[2] < 0 or (ray[2] <= 0 and ray @ edge <= 0):
                continue
            past = impulse[max(0, f - 20):f].sum(axis=0)
            weight = 0.32 + 0.68 * past[node] / max(past.max(), 1e-8)
            event = project_event("roof", token, window, f, raw, moved, cameras[f], weight,
                                  node=node, total_m=float(deformation), set_m=float(cap[f, node]),
                                  impulse=float(past[node]))
            if event is not None:
                yield event
                break


def door_registration(teacher, params, side_load):
    growth = np.flatnonzero(np.diff(teacher[:, 20]) > 0)
    if "witness" not in params or not len(growth) or side_load[growth[0]] <= 0:
        return None
    frame = int(growth[0])
    witness = run_path(str(Path(__file__).with_name("door.py")))["frame_start_witness"]
    point = np.asarray(witness(teacher[frame], float(params["witness"]))["a_local_point_m"])
    if not np.isfinite(point).all() or point[1] <= .45:
        return None
    # Match register.py. Point height is CG-relative, panel geometry is road-relative.
    x, _, z = point
    return frame, np.array([x, .84, z + .56])


def door_events(token, window, indices, damage, side_load, registration, centers, rotation, cameras):
    if registration is None:
        return
    witness_frame, center = registration
    f = indices[0]
    amplitude = damage[f]
    # No further growth or new pair load inside a window carrying the old dent.
    if amplitude <= DOOR_EPS or np.any(side_load[indices] > 0) or np.ptp(damage[indices]) > DOOR_EPS:
        return
    if abs(amplitude - damage[max(0, f - 1)]) > DOOR_EPS:
        return
    matrix = rotation[f]
    for node, offset in enumerate((-DOOR_HALF_SPACING, 0., DOOR_HALF_SPACING)):
        point = center + [offset, 0., 0.]
        raw = centers[f] + matrix @ (point - [0, 0, 0.56])
        if (cameras[f][0] - raw) @ matrix[:, 1] <= 0:
            continue
        envelope = 1. if node == 1 else .65
        moved = raw - matrix[:, 1] * (amplitude * envelope)
        if moved[2] < 0:
            continue
        event = project_event("door", token, window, f, raw, moved, cameras[f], .65,
                              node=node, side="left", frozen_m=float(amplitude),
                              witness_frame=witness_frame, panel_center_m=center.tolist(),
                              panel_point_m=point.tolist())
        if event is not None:
            yield event


def generate(path, name):
    fields = motion_arrays(path)
    geometry = run_path(str(COUPLED / "witness" / "witness.py"))
    cameras, nodes, windows = camera_support()
    settings = path.with_name("solve.json")
    params = json.loads(settings.read_text()) if settings.is_file() else {}
    normals, bounds = curb_planes(params, geometry)
    teacher = fields["teacher"]
    # Legacy packs still carry the A-car load peaks in teacher columns 25–27.
    loads = fields.get("loads", teacher[:, [26, 27, 25, 25]])
    cap = fields["cap"][:, 0]
    surface = fields.get("surface")
    roof = fields.get("roof")
    impulse = np.maximum(0., roof[:, 0, :, 1]) if roof is not None else np.zeros_like(cap)
    if surface is None and roof is not None:
        surface = np.concatenate((np.zeros((1, 2, 16)), roof[:-1, :, :, 5]))
    if surface is not None and np.any(surface[:, 0] < cap - 1e-9):
        raise ValueError("frame-start roof surface cannot be smaller than its permanent deformation")
    surface = surface[:, 0] if surface is not None else cap
    hits = np.flatnonzero(loads[:, 1] > 0)
    first_load = int(hits[0]) if len(hits) else None
    physical_dent = np.maximum(0., teacher[:, 20])
    impacted = np.r_[True, loads[:-1, 3] > 0]
    damage = np.maximum.accumulate(np.where(impacted, physical_dent, 0.))
    registration = door_registration(teacher, params, loads[:, 3])

    rotation = geometry["rotation"](teacher[:, 3:6].astype(float))
    centers = teacher[:, :3] + [0., 0., 0.56]
    local = geometry["HUB"][:2][None, :, :] + fields["mounts"][:, :2, :]
    hubs = local @ rotation.swapaxes(-1, -2) + centers[:, None, :]
    tires = geometry["tread"]() @ rotation.swapaxes(-1, -2)
    tires = tires[:, None, :, :] + hubs[:, :, None, :]
    nodes = nodes - [0., 0., 0.56]

    events = []
    for token in range(1, TOKEN_LIMIT):
        window = windows[token]
        a, b = window
        if not 0 <= a < b <= FRAMES // PHYSICS_PER_VIDEO:
            raise ValueError(f"token {token} leaves the four-second delivery interval")
        indices = np.arange(PHYSICS_PER_VIDEO * a, PHYSICS_PER_VIDEO * b)
        events.extend(wheel_events(token, window, indices, loads, tires, normals, bounds, cameras))
        events.extend(roof_events(token, window, indices, surface, cap, impulse, first_load, nodes,
                                  centers, rotation, cameras))
        events.extend(door_events(token, window, indices, damage, loads[:, 3], registration,
                                  centers, rotation, cameras))
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return dict(name=name, mode="load" if events else "empty", algorithm="field", delay=0,
                steps=list(range(6, 13)), bound=.22, strength=.85, trajectory=digest, events=events)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("motion", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    temporary = None
    try:
        if args.output.resolve() == args.motion.resolve() or (args.output.exists() and args.motion.samefile(args.output)):
            raise ValueError("output must not overwrite the input motion archive")
        config = generate(args.motion, args.output.stem)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(config, out, indent=2, allow_nan=False)
            out.write("\n")
        temporary.replace(args.output)
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{cli.prog}: {error}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(dict(Counter(event["kind"] for event in config["events"])))


if __name__ == "__main__":
    main()
