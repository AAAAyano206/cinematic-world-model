import numpy as np
import pytest
from cinematic_world_model import api
from cinematic_world_model.component_conditions import (
    signed_coefficients,
    token_start_frames,
)


def test_baseline_is_causal_and_holds_damage_fixed():
    observations = np.zeros((8, 25))
    observations[:, 0] = np.arange(8) * 2
    observations[:, 20] = np.arange(8) / 100
    output, probs = api.inertial(observations, [0.39, 0.2, 27500, 15000, 1], horizon=3)
    np.testing.assert_array_equal(output[:, 0], [16, 18, 20])
    np.testing.assert_allclose(output[:, 20], 0.07)
    assert probs.shape == (3, 3) and not probs.any()


def test_checkpoint_rejects_mismatch_before_deserializing(tmp_path):
    unrelated = tmp_path / "unrelated.pt"
    unrelated.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        api.predict(
            np.zeros((8, 25)), [0.39, 0.2, 27500, 15000, 1], unrelated, "a" * 64
        )
    with pytest.raises(ValueError, match="shape"):
        api.inertial(np.zeros((9, 25)), np.zeros(5))


def test_component_encoder_ignores_unobserved_force():
    np.testing.assert_array_equal(token_start_frames(6), [0, 1, 5, 9, 13, 17])
    force = np.zeros((7, 1))
    force[6, 0] = 50000
    result = signed_coefficients(force, np.ones((7, 1)), np.ones((2, 1), dtype=bool))
    assert not result.any()
