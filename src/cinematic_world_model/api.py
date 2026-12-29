"""Causal inference and observed-window adapters for the released two-car rollout."""

from hashlib import sha256
from pathlib import Path

import numpy as np

CLOCK_HZ = 120
OBSERVED = 8
HORIZON = 472
EVENT_THRESHOLDS_N = np.array([250, 1000, 500])
PROJECT_CHECKPOINTS = {"flat", "graph", "memory", "factor", "split"}


def pack_solver_history(result, config):
    """Read only F0–7 and known controls from a CVD Result."""
    cars = [
        rows[: OBSERVED * 10 : 10, [1, 2, 14, 3, 12, 13, 8, 9, 10, 11]]
        for rows in (result.a, result.b)
    ]
    damage = result.damage[: OBSERVED * 10 : 10, [5, 12, 13, 14, 15]]
    history = np.column_stack((*cars, damage)).astype(np.float32)
    parameters = [
        config.steering_gain,
        config.roof_mu,
        config.roof_yield_n,
        config.roof_damping,
        int(config.curb),
    ]
    return history, np.asarray(parameters, dtype=np.float32)


def _inputs(history, parameters):
    obs = np.asarray(history, dtype=np.float32)
    controls = np.asarray(parameters, dtype=np.float32)
    if obs.shape != (OBSERVED, 25) or controls.shape != (5,):
        raise ValueError("history must have shape (8, 25) and parameters shape (5,)")
    if not np.isfinite(obs).all() or not np.isfinite(controls).all():
        raise ValueError("model inputs must be finite")
    if controls[4] not in (0, 1):
        raise ValueError("curb must be 0 or 1")
    return obs, controls


def inertial(history, parameters, horizon=HORIZON):
    """Explicit constant-velocity baseline. There are no learned predictions here."""
    obs, _ = _inputs(history, parameters)
    if (
        not isinstance(horizon, int)
        or isinstance(horizon, bool)
        or not 1 <= horizon <= HORIZON
    ):
        raise ValueError("horizon must be 1–472 condition frames")
    velocity = (obs[-1, :20] - obs[0, :20]) / (OBSERVED - 1)
    future = np.repeat(obs[-1:], horizon, axis=0)
    future[:, :20] += np.arange(1, horizon + 1)[:, None] * velocity
    return future, np.zeros((horizon, 3), dtype=np.float32)


def predict(history, parameters, checkpoint, expected_sha256):
    """Run a published checkpoint against an eight-frame observation on CPU."""
    obs, controls = _inputs(history, parameters)
    checkpoint = Path(checkpoint)
    observed_hash = sha256(checkpoint.read_bytes()).hexdigest()
    if observed_hash != expected_sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch for {checkpoint.name}")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "install cinematic-world-model[torch] to run learned prediction"
        ) from exc

    from .network import Net

    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    mode = record.get("mode")
    if mode not in PROJECT_CHECKPOINTS:
        raise ValueError(f"unsupported checkpoint mode {mode!r}")
    model = Net(mode)
    model.load_state_dict(record["net"])
    model.eval()
    with torch.inference_mode():
        prediction, logits = model(
            torch.from_numpy(obs[None]), torch.from_numpy(controls[None])
        )
    future = prediction[0].numpy()
    probabilities = logits[0].sigmoid().numpy()
    if not np.isfinite(future).all() or not np.isfinite(probabilities).all():
        raise ValueError("checkpoint produced nonfinite output")
    return future, probabilities


def run(data, out):
    method = data.get("method", "inertial")
    if method == "inertial":
        future, events = inertial(
            data["history"], data["parameters"], data.get("horizon", HORIZON)
        )
    elif method == "checkpoint":
        future, events = predict(
            data["history"],
            data["parameters"],
            data["checkpoint"],
            data["checkpoint_sha256"],
        )
    else:
        raise ValueError("method must be inertial or checkpoint")
    return {
        "method": method,
        "first_frame": OBSERVED,
        "condition_hz": CLOCK_HZ,
        "future": future.tolist(),
        "event_probabilities": events.tolist(),
    }
