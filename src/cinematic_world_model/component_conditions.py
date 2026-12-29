"""Portable numerical kernels from the G53 component-condition experiments."""

import numpy as np


def donor_force(base, driver, amplitude, gain=3.0):
    """G3 local forcing for a saved baseline and donor with [..., channels] shape."""
    base = np.asarray(base, dtype=np.float32)
    driver = np.asarray(driver, dtype=np.float32)
    amplitude = np.asarray(amplitude, dtype=np.float32)
    if (
        base.shape != driver.shape
        or base.ndim < 2
        or amplitude.shape != base.shape[:-1]
    ):
        raise ValueError(
            "base/driver must align and amplitude must omit only the channel axis"
        )
    return gain * amplitude[..., None] * (driver - base)


def token_start_frames(tokens):
    """Five temporal tokens per 17 video frames, with offsets 0, 1, 5, 9, 13."""
    index = np.arange(tokens)
    offsets = np.array([0, 1, 5, 9, 13])
    return (index // 5) * 17 + offsets[index % 5]


def signed_coefficients(
    force, prediction_mm, history, amplitude_scale=56.18137741088867
):
    """G4 coefficient per token and corner, using only completed force intervals.

    Force and predicted crown displacement are sampled at 120 Hz. History
    indicates whether the corner has contacted by each 24 fps token start.
    """
    force = np.asarray(force, dtype=np.float64)
    prediction_mm = np.asarray(prediction_mm, dtype=np.float64)
    history = np.asarray(history, dtype=bool)
    if (
        force.ndim != 2
        or len(force) == 0
        or prediction_mm.shape != force.shape
        or history.ndim != 2
        or history.shape[1] != force.shape[1]
        or amplitude_scale <= 0
    ):
        raise ValueError(
            "force/prediction must align by tick and history by token and component"
        )
    starts = 5 * token_start_frames(len(history))
    increments = np.diff(force, axis=0, prepend=force[0:1])
    coefficients = np.zeros(history.shape, dtype=np.float32)
    components = np.arange(force.shape[1])
    for token in range(1, len(starts)):
        tick = starts[token]
        if tick >= len(force):
            break
        interval = increments[starts[token - 1] + 1 : tick + 1]
        dominant = interval[np.abs(interval).argmax(axis=0), components]
        coefficients[token] = (
            np.clip(dominant / 50000.0, -2.5, 2.5)
            * np.clip(prediction_mm[tick] / amplitude_scale, -1, 2)
            * history[token]
        )
    return coefficients
