"""Tests for winsorised moment-matched normalisation, VoxelMorph-Lite 3D, and neural baseline CLIs."""

from __future__ import annotations

import numpy as np
import pytest

from baselines.run_t3_registration_suite import _run_voxelmorph_lite_3d
from multimodal_benchmark.metrics.transport import moment_match_normalize


def test_moment_match_normalize_positive_affine_invariance() -> None:
    """`moment_match_normalize` must be invariant to `x -> a*x + b` (`a > 0`) and avoid OLS shrinkage."""
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=3.0, size=(16, 16, 16)).astype(np.float32)
    pred = rng.normal(loc=10.0, scale=3.0, size=(16, 16, 16)).astype(np.float32)  # uncorrelated, r ~ 0

    norm_raw = moment_match_normalize(pred, ref)
    norm_aff = moment_match_normalize(2.75 * pred - 14.2, ref)

    np.testing.assert_allclose(norm_raw, norm_aff, rtol=1e-4, atol=1e-4)
    # Unlike OLS (which collapses std to ~0 when r ~ 0), winsorised std stays matched to ref
    assert abs(float(np.std(norm_raw)) - float(np.std(ref))) < 0.5


def test_voxelmorph_lite_3d_synthetic(tmp_path) -> None:
    """`_run_voxelmorph_lite_3d` returns diffeomorphic warped volume, mapped landmarks, and valid scale."""
    pytest.importorskip("torch")
    zz, yy, xx = np.mgrid[0:20, 0:20, 0:20].astype(np.float32)
    fixed = np.exp(-((zz - 10.0) ** 2 + (yy - 10.0) ** 2 + (xx - 10.0) ** 2) / 18.0).astype(np.float32)
    moving = np.exp(-((zz - 11.0) ** 2 + (yy - 9.5) ** 2 + (xx - 10.5) ** 2) / 18.0).astype(np.float32)
    mask = (fixed > 0.05).astype(np.uint8)
    pts = np.array([[20.0, 20.0, 20.0], [25.0, 25.0, 25.0]], dtype=np.float64)
    oct_pts = np.array([[18.0, 18.0, 18.0], [22.0, 22.0, 22.0]], dtype=np.float64)
    w_pt = tmp_path / "vm.pt"

    warped, mapped_pts, mapped_oct, jac_scale = _run_voxelmorph_lite_3d(
        fixed_zyx=fixed,
        moving_zyx=moving,
        pellet_mask_zyx=mask,
        spacing_zyx_um=(2.0, 2.0, 2.0),
        points_xyz_um=pts,
        octant_points_xyz_um=oct_pts,
        seed=42,
        num_steps=4,
        weights_out=w_pt,
    )
    assert warped.shape == fixed.shape
    assert mapped_pts.shape == pts.shape
    assert mapped_oct.shape == oct_pts.shape
    assert 0.5 < jac_scale < 1.5
    assert w_pt.is_file()


@pytest.mark.parametrize(
    "mod_name",
    [
        "baselines.run_t1_neural_and_noisefloor",
        "baselines.run_xrdct_neural_suite",
        "baselines.run_t3_registration_suite",
    ],
)
def test_neural_baseline_clis_help(mod_name: str) -> None:
    """All three neural baseline runner CLIs expose a working `--help` entrypoint."""
    pytest.importorskip("torch")
    import importlib

    mod = importlib.import_module(mod_name)
    with pytest.raises(SystemExit) as exc:
        mod.main(["--help"])
    assert exc.value.code == 0


def test_porosity_matched_and_signed_transport_metrics() -> None:
    """`compute_transport_discrepancy` supports `fixed`, `porosity_matched`, and `per_volume_otsu` with signed errors."""
    from multimodal_benchmark.metrics.transport import compute_transport_discrepancy

    rng = np.random.default_rng(137)
    zz, yy, xx = np.mgrid[0:16, 0:16, 0:16].astype(np.float32)
    # Percolating periodic pore channels (low grayscale = pore, high grayscale = solid)
    base_field = (np.sin(zz * 0.45) + np.sin(yy * 0.45) + np.sin(xx * 0.45)).astype(np.float32)
    ref_gray = base_field + rng.normal(0.0, 0.05, size=base_field.shape).astype(np.float32)
    # Shifted skewness/distribution so fixed threshold produces a non-zero porosity offset
    pred_gray = np.tanh(1.8 * base_field - 0.55).astype(np.float32)

    m_fix = compute_transport_discrepancy(pred_gray, ref_gray, inputs_are_grayscale=True, threshold_mode="fixed")
    m_pm = compute_transport_discrepancy(pred_gray, ref_gray, inputs_are_grayscale=True, threshold_mode="porosity_matched")
    m_ot = compute_transport_discrepancy(pred_gray, ref_gray, inputs_are_grayscale=True, threshold_mode="per_volume_otsu")

    assert m_fix["porosity_abs_err"] > 0.02
    assert np.isclose(abs(m_fix["porosity_signed_err"]), m_fix["porosity_abs_err"])
    assert np.isclose(abs(m_fix["d_eff_signed_rel_err"]), m_fix["d_eff_rel_err"])
    assert np.isclose(abs(m_fix["ssa_signed_rel_err"]), m_fix["ssa_rel_err"])
    # Quantile matching sets predicted porosity within 1 voxel of reference porosity
    assert m_pm["porosity_abs_err"] <= (2.0 / float(ref_gray.size))
    assert "percolates_any_axis_pred" in m_ot


def test_openlsrx_swinir25d_orthogonal_fusion_and_cli_threshold_mode(tmp_path) -> None:
    """`SwinIR-2.5D` from `openlsrx` produces shape- and moment-preserving 3D predictions and scores via CLI."""
    pytest.importorskip("openlsrx")
    from evaluate import main as evaluate_cli_main
    from scripts.run_stage1_t1_ablations import _build_swinir25d_model, _predict_swinir25d_orthogonal_3d

    rng = np.random.default_rng(2026)
    vol = rng.normal(loc=5.0, scale=1.5, size=(16, 16, 16)).astype(np.float32)
    model = _build_swinir25d_model()
    assert sum(p.numel() for p in model.parameters()) == 285_361
    pred = _predict_swinir25d_orthogonal_3d(model, vol)
    assert pred.shape == vol.shape
    assert pred.dtype == np.float32
    assert np.all(np.isfinite(pred))

    p_f = tmp_path / "swin_pred.npz"
    r_f = tmp_path / "swin_ref.npz"
    out_j = tmp_path / "swin_pm.json"
    np.savez(p_f, pred=pred)
    np.savez(r_f, pred=vol)
    rc = evaluate_cli_main(
        [
            "--task", "t1",
            "--prediction", str(p_f),
            "--reference", str(r_f),
            "--threshold-mode", "porosity_matched",
            "--no-transport",
            "--bootstrap-samples", "0",
            "--out-json", str(out_j),
        ]
    )
    assert rc == 0
    assert out_j.is_file()

