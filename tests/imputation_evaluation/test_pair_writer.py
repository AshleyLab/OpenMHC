"""Regression tests for PairWriter float16 clipping and finiteness checks."""

from __future__ import annotations

import warnings

import numpy as np
import pyarrow.parquet as pq
import pytest

from imputation_evaluation.evaluation.pair_aggregator import aggregate_pairs
from imputation_evaluation.evaluation.pair_writer import (
    PairWriter,
    _cast_float16_finite,
    write_sample_manifest,
)

N_CHANNELS = 19
_F16_MAX = float(np.finfo(np.float16).max)


class TestPairWriterFloat16Bounds:
    """Predictions and GT outside float16 range must clip cleanly instead of minting inf."""

    def test_write_batch_clips_extreme_predictions_and_preserves_users(self, tmp_path):
        """Finite float32 values with |v| > 65504 stay finite in parquet and downstream."""
        write_sample_manifest(tmp_path, [0, 1], "test", ["u0", "u1"], ["2024-01-01", "2024-01-02"])
        pdir = tmp_path / "random_noise" / "test"

        gt = np.zeros((2, N_CHANNELS, 4), dtype=np.float32)
        gt[0, 0, 1] = 80000.0
        gt[:, 7, :] = [0.0, 1.0, 0.0, 1.0]

        pred = np.full((2, N_CHANNELS, 4), 0.5, dtype=np.float32)
        pred[0, 0, 0] = 70000.0
        pred[0, 0, 2] = -70000.0
        # Binary channel logits/scores outside float16 range for u0.
        pred[0, 7, 0] = -70000.0
        pred[0, 7, 1] = 70000.0

        mask = np.zeros((2, N_CHANNELS, 4), dtype=np.float32)
        mask[:, 0, :] = 1.0
        mask[:, 7, :] = 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with PairWriter(pdir) as pw:
                pw.write_batch(gt, pred, mask, [0, 1])

        t0 = pq.read_table(pdir / "pairs_ch00.parquet")
        ch0_gt = t0.column("gt").to_numpy()
        ch0_pred = t0.column("pred").to_numpy()
        assert np.all(np.isfinite(ch0_gt))
        assert np.all(np.isfinite(ch0_pred))
        assert ch0_gt[1] == pytest.approx(_F16_MAX)
        assert ch0_pred[0] == pytest.approx(_F16_MAX)
        assert ch0_pred[2] == pytest.approx(-_F16_MAX)

        t7 = pq.read_table(pdir / "pairs_ch07.parquet")
        ch7_pred = t7.column("pred").to_numpy()
        assert np.all(np.isfinite(ch7_pred))
        assert ch7_pred[0] == pytest.approx(-_F16_MAX)
        assert ch7_pred[1] == pytest.approx(_F16_MAX)

        metrics = aggregate_pairs(pdir, np.ones(N_CHANNELS, dtype=np.float32), return_per_user=True)
        assert np.isfinite(metrics["per_channel"]["ch_0"]["mae"])
        assert metrics["continuous"]["n_channels"] == 1
        assert sorted(metrics["per_user"]["ch_0"]) == ["u0", "u1"]
        assert np.isfinite(metrics["per_channel"]["ch_7"]["roc_auc"])
        assert sorted(metrics["per_user"]["ch_7"]) == ["u0", "u1"]

    def test_write_extracted_pairs_clips_extreme_values_and_filters_nonfinite(self, tmp_path):
        """Parallel-worker write_extracted_pairs clips |v| > 65504 and drops NaN/inf."""
        pdir = tmp_path / "random_noise" / "test"

        sample_idx = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        channel = np.array([0, 0, 0, 7, 7, 7], dtype=np.int8)
        timestep = np.array([0, 1, 2, 0, 1, 2], dtype=np.int16)
        gt = np.array([80000.0, 1.0, 2.0, 0.0, 1.0, 0.0], dtype=np.float32)
        pred = np.array([70000.0, -70000.0, np.nan, 70000.0, -70000.0, np.inf], dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with PairWriter(pdir) as pw:
                pw.write_extracted_pairs(sample_idx, channel, timestep, gt, pred)

        t0 = pq.read_table(pdir / "pairs_ch00.parquet")
        assert t0.num_rows == 2
        ch0_gt = t0.column("gt").to_numpy()
        ch0_pred = t0.column("pred").to_numpy()
        assert np.all(np.isfinite(ch0_gt))
        assert np.all(np.isfinite(ch0_pred))
        np.testing.assert_allclose(ch0_gt, [_F16_MAX, 1.0])
        np.testing.assert_allclose(ch0_pred, [_F16_MAX, -_F16_MAX])

        t7 = pq.read_table(pdir / "pairs_ch07.parquet")
        assert t7.num_rows == 2
        ch7_pred = t7.column("pred").to_numpy()
        assert np.all(np.isfinite(ch7_pred))
        np.testing.assert_allclose(ch7_pred, [_F16_MAX, -_F16_MAX])

    def test_cast_float16_finite_rejects_nan(self):
        """Post-cast finiteness guard raises if a non-finite value reaches it."""
        with pytest.raises(ValueError, match="Non-finite"):
            _cast_float16_finite(np.array([1.0, np.nan], dtype=np.float32))
