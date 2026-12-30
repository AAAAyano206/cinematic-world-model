"""Read-only Cushion door-state, contact-witness and render-mask audit."""

import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


RESEARCH = Path(__file__).resolve().parents[1]
COUPLED = RESEARCH / '2026-12-29-coupled'
SCAN_CODE = RESEARCH / '2026-12-29-world' / 'scan' / 'code'
FPS = 120

# Use the archived projection math without importing the GPU renderer.
sys.dont_write_bytecode = True
sys.path.insert(0, str(COUPLED / 'code'))
from project import rot
from camera import project


def audit_motion(tag):
    case = COUPLED / tag
    solve = json.loads((case / 'solve.json').read_text())
    with np.load(case / 'motion.npz', allow_pickle=False) as q:
        pose, loads, duty, duty_b = (q[k] for k in ('teacher', 'loads', 'duty', 'duty_b'))
    for data, shape in ((pose, (480, 28)), (loads, (480, 20)), (duty, (480, 3)), (duty_b, (480, 3))):
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f'{tag}: expected finite array of shape {shape}')
    door = pose[:, 20].astype(float)
    change = np.diff(door)
    growth = np.flatnonzero(change > 0) + 1
    freeze = int(np.flatnonzero(door == door[-1])[0])
    pair = loads[:, 3]
    intervals = np.flatnonzero(np.diff(np.r_[False, pair > 0, False])).reshape(-1, 2)
    before_growth = growth - 1
    return {
        'hz': solve['hz'],
        'first_frozen_frame': freeze,
        'frozen_frame_count': int(np.count_nonzero(door[freeze:] == door[-1])),
        'frozen_range_mm': float(np.ptp(door[freeze:]) * 1000),
        'range_from_frame_177_mm': float(np.ptp(door[177:]) * 1000),
        'final_mm': float(door[-1] * 1000),
        'shrink_frames': (np.flatnonzero(change < 0) + 1).tolist(),
        'growth_without_preceding_pair_peak_and_impulse': growth[(pair[before_growth] <= 0) | (duty[before_growth, 2] <= 0)].tolist(),
        'pair_windows_half_open': intervals.tolist(),
        'same_pair_peak_a_b': bool(np.array_equal(pair, loads[:, 13])),
        'teacher_pair_peak_is_float32_copy': bool(np.array_equal(pose[:, 25], pair.astype(pose.dtype))),
        'same_pair_impulse_a_b': bool(np.array_equal(duty[:, 2], duty_b[:, 2])),
        'normal_impulse_ns': float(duty[:, 2].sum()),
        'growth': [
            {'frame': int(f), 'damage_mm': float(door[f] * 1000),
             'previous_pair_peak_n': float(pair[f - 1]), 'previous_pair_impulse_ns': float(duty[f - 1, 2])}
            for f in growth
        ],
    }, pose, float(solve['witness'])


def frame_start_witness(row, mixing):
    """Recreate collision() geometry from a saved pose, without substep telemetry."""
    a, b = rot(*row[3:6]), rot(*row[13:16])
    delta = (row[:3] - row[10:13]).astype(float)
    axes = [axis for basis_a in a.T for axis in (basis_a, *np.cross(basis_a, b.T))] + list(b.T)
    axes = np.array([axis / np.linalg.norm(axis) for axis in axes if np.linalg.norm(axis) >= 1e-6])
    half = np.array([2.125, .84, .365])
    radius = (np.abs(np.einsum('ij,jk->ik', axes, a)) + np.abs(np.einsum('ij,jk->ik', axes, b))) * half
    penetration = radius.sum(axis=1) + .188 - np.abs(np.einsum('ij,j->i', axes, delta))
    axis = axes[penetration.argmin()]
    axis *= -1 if delta @ axis < 0 else 1

    def support(basis, normal):
        return basis @ (half * np.tanh(basis.T @ normal / .038)) + .094 * normal

    blend = .5 + .5 * np.tanh(25 * (abs(b[:, 0] @ axis) - abs(a[:, 0] @ axis)))
    witness_a = (1 - blend) * support(a, -axis) + blend * (support(b, axis) - delta)
    arm_a = -.5 * delta * (1 - mixing) + witness_a * mixing
    return {
        'a_local_point_m': (a.T @ arm_a).tolist(),
        'b_local_point_m': (b.T @ (arm_a + delta)).tolist(),
        'normal_on_a_in_a_coordinates': (a.T @ axis).tolist(),
        'normal_on_b_in_b_coordinates': (b.T @ -axis).tolist(),
    }


def render_mask(pose, contact):
    # Load only the analytic displacement function, without its GPU imports.
    parts = SCAN_CODE / 'parts.py'
    orbit = SCAN_CODE / 'orbit.py'
    namespace = {'X': np.asarray}
    exec(compile(parts.read_text(), str(parts), 'exec'), namespace)
    definitions = ast.parse(orbit.read_text())
    displacement = next(node for node in definitions.body if isinstance(node, ast.FunctionDef) and node.name == 'displacements')
    exec(compile(ast.Module(body=[displacement], type_ignores=[]), str(orbit), 'exec'), namespace)

    # Analytic samples on one side panel, not points recovered from the BA46 asset.
    to_car = np.array([[.13637, 0, .99066], [.99066, 0, -.13637], [0, 1, 0]])
    scan_origin = np.array([.086, -.085, .22])
    x = np.array([.09, -.95] + [entry['a_local_point_m'][0] for entry in contact])
    local_panel = np.column_stack((x, np.full(x.size, .84), np.full(x.size, .63 - .56)))
    scan_panel = np.linalg.solve(to_car, local_panel.T).T + scan_origin
    vectors, _, part = namespace['displacements'](scan_panel)
    local_vectors = vectors @ to_car.T
    peak = local_panel[0]
    with np.load(COUPLED / 'inputs/camera.npz', allow_pickle=False) as q:
        path = q['path']
    sight = []
    for frame in (109, 114, 177, 182, 339, 479):
        row = pose[frame].astype(float)
        basis = rot(*row[3:6])
        center = row[:3] + [0, 0, .56]
        eye, view, intrinsics = project(frame, path)
        local_eye = basis.T @ (eye - center)
        world = (np.array([peak, peak + local_vectors[0] * row[20]]) @ basis.T) + center
        projected = (world @ view[:3, :3].T + view[:3, 3]) @ intrinsics.T
        pixel = projected[:, :2] / projected[:, 2:]
        sight.append({'frame': frame, 'camera_local_y_m': float(local_eye[1]),
                      'side_panel_projected_offset_px_without_occlusion': float(np.linalg.norm(pixel[1] - pixel[0]))})
    return {'panel_sample_x_m': x.tolist(), 'panel_sample_labels': part.tolist(),
            'body_displacement_per_unit_damage': local_vectors.tolist(), 'camera': sight}


def main():
    metrics, pose, mixing = audit_motion('cushion')
    contact = [dict(frame=growth['frame'] - 1, **frame_start_witness(pose[growth['frame'] - 1], mixing))
               for growth in metrics['growth']]
    render = json.loads((COUPLED / 'cushion' / 'render.json').read_text())
    source_hashes = {'trajectory': COUPLED / 'cushion' / 'motion.npz', 'renderer': COUPLED / 'code' / 'render.py'}
    receipt = {key: hashlib.sha256(path.read_bytes()).hexdigest() == render[key] for key, path in source_hashes.items()}
    variants = {'cushion': metrics}
    variants.update({tag: audit_motion(tag)[0] for tag in ('cushionx2', 'cushionx4', 'cushionx8')})
    print(json.dumps({'cases': variants, 'render_receipt_matches': receipt,
                      'frame_start_proxy': contact, 'archived_render_mask_probe': render_mask(pose, contact)},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
