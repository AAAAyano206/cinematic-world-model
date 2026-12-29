"""Portable numerical kernels from the G53 component-condition experiments."""
import numpy as np


def donor_force(base, driver, amplitude, gain=3.0):
    """G3 local forcing for a saved baseline and donor with [..., channels] shape."""
    base = np.asarray(base, dtype=np.float32)
    driver = np.asarray(driver, dtype=np.float32)
    amplitude = np.asarray(amplitude, dtype=np.float32)
    if base.shape != driver.shape or base.ndim < 2 or amplitude.shape != base.shape[:-1]:
        raise ValueError("base/driver must align and amplitude must omit only the channel axis")
    return gain * amplitude[..., None] * (driver - base)


def token_start_frames(tokens):
    """Five temporal tokens per 17 video frames, with offsets 0, 1, 5, 9, 13."""
    index = np.arange(tokens)
    offsets = np.array([0, 1, 5, 9, 13])
    return (index // 5) * 17 + offsets[index % 5]


def signed_coefficients(force, prediction_mm, history, amplitude_scale=56.18137741088867):
    """G4 coefficient per token and corner, using only completed force intervals.

    Force and predicted crown displacement are sampled at 120 Hz. History
    indicates whether the corner has contacted by each 24 fps token start.
    """
    force = np.asarray(force, dtype=np.float64)
    prediction_mm = np.asarray(prediction_mm, dtype=np.float64)
    history = np.asarray(history, dtype=bool)
    if (force.ndim != 2 or len(force) == 0 or prediction_mm.shape != force.shape
            or history.ndim != 2 or history.shape[1] != force.shape[1]
            or amplitude_scale <= 0):
        raise ValueError("force/prediction must align by tick and history by token and component")
    starts = 5 * token_start_frames(len(history))
    increments = np.diff(force, axis=0, prepend=force[0:1])
    coefficients = np.zeros(history.shape, dtype=np.float32)
    components = np.arange(force.shape[1])
    for token in range(1, len(starts)):
        tick = starts[token]
        if tick >= len(force):
            break
        interval = increments[starts[token - 1] + 1:tick + 1]
        dominant = interval[np.abs(interval).argmax(axis=0), components]
        coefficients[token] = (np.clip(dominant / 50000., -2.5, 2.5)
                               * np.clip(prediction_mm[tick] / amplitude_scale, -1, 2)
                               * history[token])
    return coefficients


def registered_flux(features, coefficients, projected, registered, protected, allowed):
    """Apply G4 upward spatial derivative over real overlapping corner coverage.

    features: [time, row, column, channel]; projected: [corner, time, row, column].
    registered/protected: [time, row, column]; allowed: [time]. Returns the
    summed displacement and each corner's contribution for ablation.
    """
    features = np.asarray(features, dtype=np.float32)
    coefficients = np.asarray(coefficients, dtype=np.float32)
    projected = np.asarray(projected, dtype=bool)
    registered = np.asarray(registered, dtype=bool)
    protected = np.asarray(protected, dtype=bool)
    allowed = np.asarray(allowed, dtype=bool)
    if features.ndim != 4 or projected.ndim != 4 or features.shape[-1] < 1:
        raise ValueError("features and projected supports must each have four axes")
    shape = features.shape[:-1]
    if (projected.shape[1:] != shape or registered.shape != shape or protected.shape != shape
            or coefficients.shape != (shape[0], projected.shape[0]) or allowed.shape != (shape[0],)):
        raise ValueError("feature, coefficient, support and temporal domains must match")

    derivative = np.zeros_like(features)
    derivative[:, 1:-1] = .5 * (features[:, :-2] - features[:, 2:])
    derivative -= derivative.mean(axis=-1, keepdims=True)
    coverage = projected & registered[None]
    count = np.maximum(coverage.sum(axis=0), 1).astype(np.float32)
    valid = ~protected & allowed[:, None, None]
    shares = (coverage & valid[None]) / count[None]
    by_corner = (coefficients.T[:, :, None, None, None] * shares[..., None]) * derivative[None]
    return by_corner.sum(axis=0), by_corner


def packed_targets(packed, target_indices, local_rows):
    """Translate selected local video rows to actual packed rows."""
    packed = np.asarray(packed)
    target_indices = np.asarray(target_indices)
    local_rows = np.asarray(local_rows)
    if packed.ndim != 2 or target_indices.ndim != 1 or local_rows.ndim != 1:
        raise ValueError("expected [packed rows, channels] and two index vectors")
    for indices, length in ((target_indices, len(packed)), (local_rows, len(target_indices))):
        if (not np.issubdtype(indices.dtype, np.integer)
                or np.any((indices < 0) | (indices >= length))
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("index rows must be distinct and in bounds")
    return target_indices[local_rows]


def inject_packed(packed, target_indices, local_rows, displacement):
    """Add G4 displacement at selected packed rows, keeping the input immutable."""
    packed = np.asarray(packed, dtype=np.float32)
    rows = packed_targets(packed, target_indices, local_rows)
    displacement = np.asarray(displacement, dtype=np.float32)
    if displacement.shape != packed[rows].shape:
        raise ValueError("one displacement vector is required per selected row")
    shifted = packed.copy()
    shifted[rows] += displacement
    return shifted


def lock_packed(baseline, native_update, target_indices, local_rows):
    """Keep the native update on selected rows and restore baseline elsewhere."""
    baseline = np.asarray(baseline)
    native_update = np.asarray(native_update)
    if baseline.shape != native_update.shape or baseline.dtype != native_update.dtype:
        raise ValueError("baseline and native update must have the same shape and dtype")
    rows = packed_targets(baseline, target_indices, local_rows)
    locked = baseline.copy()
    locked[rows] = native_update[rows]
    return locked
