"""Generate publication-quality vector PDF figures for the Zn-13X-Bench NeurIPS D&B manuscript."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig1_metrology_and_ladder(out_pdf: Path, cache_dir: Path, transforms_json: Path) -> None:
    """Figure 1: I13-2 4-rung XCT ladder, ruby-sphere scale metrology, and within-visit slip & loop audit."""
    meta = json.loads(transforms_json.read_text(encoding="utf-8"))
    cal = meta["calibrated_voxel_sizes_um"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel a: Mid-slice from 32-bit float32 Rung 2 (169066)
    p66_32 = cache_dir.parent / "zenodo_streamed" / "t1_fullres_test10" / "169066_test10_256cube_float32.h5"
    p66 = cache_dir / "169066_8bit_cropped.h5"
    if p66_32.exists():
        with h5py.File(p66_32, "r") as fh:
            vol = fh["volume"]
            sl = np.asarray(vol[vol.shape[0] // 2, :, :], dtype=np.float32)
        vmin, vmax = np.percentile(sl, [1.0, 99.0])
        axes[0].imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
        axes[0].set_title("a) I13-2 4× Reference Slice (0.80 µm/vox)\n32-bit reconstruction (100 µm scintillator)", fontsize=9.2)
        axes[0].set_xticks([])
        axes[0].set_yticks([])
    elif p66.exists():
        with h5py.File(p66, "r") as fh:
            ds_key = list(fh.keys())[0]
            vol = fh[ds_key]
            sl = np.asarray(vol[vol.shape[0] // 2, :, :], dtype=np.float32)
        axes[0].imshow(sl, cmap="gray", origin="lower")
        axes[0].set_title("a) I13-2 4× Reference Slice (0.80 µm/vox)\n100 µm scintillator", fontsize=9.5)
        axes[0].set_xticks([])
        axes[0].set_yticks([])
    else:
        axes[0].text(0.5, 0.5, "4× Mid-Slice", ha="center", va="center")

    # Panel b: Nominal vs Ruby-Calibrated Scale Error (%) across all 4 I13-2 scans
    scans_lbl = [
        "1.25× Scan\n2.59 µm\n(500 µm)",
        "2× Scan\n1.62 µm\n(500 µm)",
        "4× Scan\n0.80 µm\n(100 µm)",
        "10× Scan\n0.32 µm\n(25 µm)",
    ]
    scan_ids = ["169068_1p25x", "169067_2x", "169066_4x", "169065_10x"]
    errs_pct = [
        100.0 * (cal[s]["ruby_calibrated_um"] - cal[s]["nominal_um"]) / cal[s]["nominal_um"]
        for s in scan_ids
    ]
    colors = ["#2b5c8f", "#2b5c8f", "#c0392b", "#d35400"]
    xb = np.arange(len(scans_lbl))
    bars = axes[1].bar(xb, errs_pct, color=colors, width=0.56, edgecolor="black", linewidth=0.7)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(scans_lbl, fontsize=8.1)
    axes[1].axhline(0.0, color="black", lw=0.8, ls="--")
    axes[1].set_ylabel("Voxel Scale Deviation vs Nominal (%)")
    axes[1].set_title("b) Scintillator Focus Scale Shift\n500 µm Ruby Sphere Metrology", fontsize=9.5)
    axes[1].set_ylim(-1.9, 0.4)
    axes[1].grid(axis="y", alpha=0.3)
    for b, v in zip(bars, errs_pct):
        axes[1].text(b.get_x() + b.get_width() / 2, v - 0.16, f"{v:.2f}%", ha="center", va="top", fontsize=8.5, fontweight="bold")

    # Panel c: Within-visit slip (<1 working voxel) vs 4-rung loop closure (3.64 um = 1.4x coarse 2.59 um voxel)
    labels = [
        "Stage Encoders\n(Max Δ over 2.3 h)",
        "Rung 1 Slip\n(Fid. vs Pellet)",
        "Rung 2 Slip\n(Fid. vs Pellet)",
        "4-Rung Loop\nClosure (1.4× vox)",
    ]
    vals_um = [0.40, 3.04, 1.88, 3.64]
    vox_floor = [2.59, 6.50, 3.24, 2.59]
    x = np.arange(len(labels))
    b_meas = axes[2].bar(x - 0.17, vals_um, width=0.34, color="#1f77b4", label="Measured Offset (µm)", edgecolor="black", linewidth=0.7)
    axes[2].bar(x + 0.17, vox_floor, width=0.34, color="#bdc3c7", label="1 Comparison Voxel (µm)", edgecolor="black", linewidth=0.7)
    for b, v in zip(b_meas, vals_um):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.8)
    axes[2].set_ylim(0, 7.6)
    axes[2].set_ylabel("Physical Displacement (µm)")
    axes[2].set_title("c) Within-Visit Slip & Loop Closure\nSlip < 1 Working Vox.; Loop = 1.4 Coarse Vox.", fontsize=9.1)
    axes[2].legend(fontsize=7.8, frameon=True, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def generate_fig2_xrdct_alignment_and_profile(out_pdf: Path, bundles_dir: Path) -> None:
    """Figure 2: Calibrated 25 um Zn-13X and Na-13X axial series with a shared colour scale per row."""
    pairs = [
        (43324, 43345, 9, "z = 9* (99% Zn)", "z = 9* (1% Na)"),
        (43322, 43395, 14, "z = 14 (62% Zn)", "z = 14 (38% Na)"),
        (43323, 43398, 17, "z = 17 (25% Zn)", "z = 17 (75% Na)"),
        (43325, 43399, 18, "z = 18 (10% Zn)", "z = 18 (90% Na)"),
    ]
    zns, nas = [], []
    for s25, s50, z_idx, _, _ in pairs:
        npz = bundles_dir / f"pair_25um_{s25}_50um_{s50}_z{z_idx:02d}.npz"
        with np.load(npz) as d:
            zns.append(np.clip(d["zn_25um"], 0.0, None))
            nas.append(np.clip(d["na_25um"], 0.0, None))

    vmax_zn = max(float(np.percentile(np.stack(zns, axis=0), 99.5)), 1e-4)
    vmax_na = max(float(np.percentile(np.stack(nas, axis=0), 99.5)), 1e-4)

    fig, axes = plt.subplots(2, 4, figsize=(12.6, 5.6), constrained_layout=True)
    im_z = None
    im_n = None
    for col, (zn, na, (_, _, _, lbl_z, lbl_n)) in enumerate(zip(zns, nas, pairs)):
        im_z = axes[0, col].imshow(zn, cmap="magma", vmin=0.0, vmax=vmax_zn, origin="lower")
        axes[0, col].set_title(f"Zn-13X: {lbl_z}", fontsize=9.2)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        im_n = axes[1, col].imshow(na, cmap="cividis", vmin=0.0, vmax=vmax_na, origin="lower")
        axes[1, col].set_title(f"Na-13X: {lbl_n}", fontsize=9.2)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    assert im_z is not None and im_n is not None
    fig.colorbar(im_z, ax=axes[0, :].tolist(), shrink=0.88, pad=0.015, label="Zn-13X Abundance (a.u.)")
    fig.colorbar(im_n, ax=axes[1, :].tolist(), shrink=0.88, pad=0.015, label="Na-13X Abundance (a.u.)")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def generate_fig3_frc_and_cupping_audit(out_pdf: Path) -> None:
    """Figure 3: Nyquist-bounded 25 vs 50 um XRD-CT FRC resolution limits and radial cupping-vs-chemistry audit."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), constrained_layout=True)

    criteria = ["Raw Odd/Even\nFRC(0.5)", "Spearman–Brown\nFull FRC(0.5)", "van Heel\n1/2-Bit Threshold"]
    res_25_struct = [64.5, 61.3, 60.6]
    res_50_bound = [120.1, 104.9, 111.5]
    x = np.arange(len(criteria))
    axes[0].bar(x - 0.17, res_25_struct, width=0.34, color="#1f77b4", label="25 µm Structured (n=3)", edgecolor="black", lw=0.7)
    axes[0].bar(x + 0.17, res_50_bound, width=0.34, color="#ff7f0e", label="50 µm Input (≤100 µm Nyq.)", edgecolor="black", lw=0.7)
    axes[0].axhline(100.0, color="#d35400", ls=":", lw=1.1, label="50 µm Nyquist (100 µm)")
    axes[0].axhline(50.0, color="#1f77b4", ls="--", lw=1.0, label="25 µm Nyquist (50 µm)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(criteria, fontsize=8.3)
    axes[0].set_ylabel("Effective Spatial Resolution (µm, ↓ sharper)")
    axes[0].set_title("a) XRD-CT Spatial Resolution & Nyquist Bounds\n(Structured 25 µm: 61 µm vs ≤100–115 µm)", fontsize=9.2)
    axes[0].legend(fontsize=7.2, frameon=True, loc="upper right")
    axes[0].set_ylim(0, 165)
    axes[0].grid(axis="y", alpha=0.3)

    scans = ["z = 9*\n(99% Zn)", "z = 14\n(62% Zn)", "z = 17\n(25% Zn)", "z = 18\n(10% Zn)"]
    r_cupping = [0.062, 0.281, 0.589, 0.144]
    r_dering = [0.014, -0.021, 0.026, -0.011]
    x2 = np.arange(len(scans))
    axes[1].bar(x2 - 0.17, r_cupping, width=0.34, color="#c0392b", label="Rejected 7-Term Cupping Field", edgecolor="black", lw=0.7)
    axes[1].bar(x2 + 0.17, r_dering, width=0.34, color="#27ae60", label="Retained Polar De-Ringing Field", edgecolor="black", lw=0.7)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(scans, fontsize=8.3)
    axes[1].set_ylabel("Pearson r with 25 µm Zn-13X Map")
    axes[1].set_title("b) Why Cupping Detrending Was Rejected\nAbsorbs Real Zn/Na Core–Shell Chemistry", fontsize=9.5)
    axes[1].set_ylim(-0.06, 0.72)
    axes[1].legend(fontsize=7.8, frameon=True, loc="upper left")
    axes[1].grid(axis="y", alpha=0.3)

    metrics = ["True Pore-Edge\nRetention (%)", "Radial Zn/Na Slope\nRetention (%)", "Ring Variance\nSuppression (%)"]
    dering_vals = [98.95, 94.6, 76.4]
    cup_vals = [98.40, -44.9, 77.1]
    x3 = np.arange(len(metrics))
    axes[2].bar(x3 - 0.17, dering_vals, width=0.34, color="#27ae60", label="Polar De-Ringing (Retained)", edgecolor="black", lw=0.7)
    axes[2].bar(x3 + 0.17, cup_vals, width=0.34, color="#c0392b", label="Polar + Cupping (Rejected)", edgecolor="black", lw=0.7)
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(metrics, fontsize=8.3)
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_title("c) Known-Ground-Truth Phantom Audit\nCupping Inverts True Radial Chemistry Slope", fontsize=9.5)
    axes[2].set_ylim(-56, 122)
    axes[2].legend(fontsize=7.8, frameon=True, loc="upper right")
    axes[2].grid(axis="y", alpha=0.3)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def generate_fig4_t2_multimodal_comparison(
    out_pdf: Path,
    xrdct_cache_dir: Path,
    diad_xct_h5: Path,
    weights_dir: Path,
) -> None:
    """Figure 4: Task T2 predictions and signed difference maps on median structured fold z=14 (43322).

    Top row shows predicted and reference 25 um Zn-13X maps on a shared colour scale; bottom row shows the
    50 um input alongside signed difference maps (Pred - Ref) on a shared diverging scale so the capillary-wall
    ring copied by unmasked Guided Filter and removed by wall masking is directly visible.
    """
    import torch

    from baselines.classical import guided_filter_chemical_upsample
    from baselines.run_xrdct_classical_suite import (
        reconstruct_calibrated_slice,
        resample_50um_to_25um_physical_fov,
    )
    from baselines.run_xrdct_neural_suite import (
        _CrossModalFusionNet,
        _extract_interior_zeolite_support_from_xct_and_50um,
        _prepare_xct_features_25um,
    )
    from multimodal_benchmark.io import load_ascii_xrd
    from registration.diad_correlative import (
        _warp_2d_similarity,
        align_xrdct_slice_to_diad_xct,
        blur_xct_to_xrdct_grid,
        read_savu_or_zyx_slab,
    )

    na_spec = load_ascii_xrd(xrdct_cache_dir / "13Xhighres_2-Theta_Omega.asc")
    zn_spec = load_ascii_xrd(xrdct_cache_dir / "Zn13Xhighres_2-Theta_Omega.asc")
    cap_spec = load_ascii_xrd(xrdct_cache_dir / "empty_cap_2-Theta_Omega.asc")

    r25 = reconstruct_calibrated_slice(
        xrdct_cache_dir / "k11-43322-diffraction-DiffInt_Mask_Azz_Txt.nxs", 43322, na_spec, zn_spec, cap_spec, theta_offset_deg=0.0
    )
    r50 = reconstruct_calibrated_slice(
        xrdct_cache_dir / "k11-43395-diffraction-DiffInt_Mask_Azz_Txt_50um.nxs", 43395, na_spec, zn_spec, cap_spec, theta_offset_deg=47.5
    )

    pre_stride, pre_y0, pre_x0 = 1, 0, 0
    with h5py.File(diad_xct_h5, "r") as xfh:
        if "provenance_json" in xfh.attrs:
            prov = json.loads(str(xfh.attrs["provenance_json"]))
            pre_stride = int(prov.get("stride", 1))
            pre_y0 = int(prov.get("y_range", [0, 0])[0])
            pre_x0 = int(prov.get("x_range", [0, 0])[0])
    read_st = 1 if pre_stride > 1 else 4
    xct_sub, full_zyx, _ = read_savu_or_zyx_slab(diad_xct_h5, z_stride=read_st, yx_stride=read_st)
    eff_um = 0.54 * pre_stride * read_st
    fov_c = (
        0.5 * (xct_sub.shape[1] - 1)
        if abs((full_zyx[1] * pre_stride) / 2560.0 - 1.0) > 0.1
        else ((1280.5 - pre_y0) / (pre_stride * read_st)),
        0.5 * (xct_sub.shape[2] - 1)
        if abs((full_zyx[2] * pre_stride) / 2560.0 - 1.0) > 0.1
        else ((1280.5 - pre_x0) / (pre_stride * read_st)),
    )
    blurred_xct = blur_xct_to_xrdct_grid(
        xct_sub, xct_voxel_um=eff_um, xrd_pixel_um=25.0, beam_thickness_um=25.0, target_yx_shape=(40, 40), fov_center_yx_vox=fov_c
    )
    z_exp_vox = (965.0 - 50.0 * 14) / eff_um
    z_rng = (max(0, int(z_exp_vox - 22)), min(blurred_xct.shape[0], int(z_exp_vox + 22)))
    tot50_up = resample_50um_to_25um_physical_fov(np.clip(r50["zn"], 0.0, None) + np.clip(r50["na"], 0.0, None), order=1)
    aln = align_xrdct_slice_to_diad_xct(
        tot50_up, blurred_xct, xct_voxel_um=eff_um, xrd_pixel_um=25.0, z_search_range=z_rng, test_both_chiralities=True
    )
    iz_g = int(np.clip(round(aln.best_z_center_vox), 0, blurred_xct.shape[0] - 1))
    sl_g = np.fliplr(blurred_xct[iz_g]) if aln.flip_x else blurred_xct[iz_g]
    guide_25 = _warp_2d_similarity(sl_g, aln.shift_yx_xrd_px[0], aln.shift_yx_xrd_px[1], aln.rotation_deg, aln.scale)

    ckpt = torch.load(weights_dir / "t2_XFUSE_Lite_Gated_fold1_43322_seed42.pt", map_location="cpu", weights_only=False)
    alpha_fold = float(ckpt["alpha_fold"])

    c50_zn = np.clip(r50["zn"], 0.0, None)
    c50_na = np.clip(r50["na"], 0.0, None)
    zn50_raw = c50_zn * alpha_fold
    bic_zn = np.clip(resample_50um_to_25um_physical_fov(c50_zn, order=3) * alpha_fold, 0.0, None)
    bic_na = np.clip(resample_50um_to_25um_physical_fov(c50_na, order=3) * alpha_fold, 0.0, None)
    gf_unmasked_zn = guided_filter_chemical_upsample(c50_zn, guide_25) * alpha_fold

    # Wall-masked Guided Filter (masks amorphous glass capillary wall out of XCT guide)
    wall_gate_2d = _extract_interior_zeolite_support_from_xct_and_50um(guide_25, tot50_up)
    bg_air = float(np.percentile(guide_25, 10.0))
    guide_clean = wall_gate_2d * guide_25 + (1.0 - wall_gate_2d) * bg_air
    gf_wallmasked_zn = (guided_filter_chemical_upsample(c50_zn, guide_clean) * wall_gate_2d) * alpha_fold

    # X-FUSE-Lite (average across 3 seeds for representative display)
    xf = _prepare_xct_features_25um(guide_25)
    wg = _extract_interior_zeolite_support_from_xct_and_50um(guide_25, bic_zn + bic_na)[None]
    xfuse_preds = []
    for sd in (42, 137, 2026):
        ck_s = torch.load(weights_dir / f"t2_XFUSE_Lite_Gated_fold1_43322_seed{sd}.pt", map_location="cpu", weights_only=False)
        net = _CrossModalFusionNet(use_wall_gate=True, hidden=24)
        net.load_state_dict(ck_s["state_dict"])
        net.eval()
        with torch.no_grad():
            p_s = net(
                torch.from_numpy(np.stack([bic_zn, bic_na], axis=0).astype(np.float32))[None],
                torch.from_numpy(xf.astype(np.float32))[None],
                torch.from_numpy(wg.astype(np.float32))[None],
            )[0, 0].cpu().numpy()
        xfuse_preds.append(p_s)
    xfuse_zn = np.mean(np.stack(xfuse_preds, axis=0), axis=0)

    ref_zn = np.clip(r25["zn"], 0.0, None)
    vmax = float(np.percentile(np.concatenate([ref_zn.ravel(), gf_unmasked_zn.ravel()]), 99.2))
    diffs = [bic_zn - ref_zn, gf_unmasked_zn - ref_zn, gf_wallmasked_zn - ref_zn, xfuse_zn - ref_zn]
    dmax = float(np.percentile(np.abs(np.stack(diffs, axis=0)), 99.0))

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.5), constrained_layout=True)
    top_panels = [
        (bic_zn, "a) Unguided Bicubic"),
        (gf_unmasked_zn, "b) Unmasked Guided Filter"),
        (gf_wallmasked_zn, "c) Wall-Masked Guided Filter"),
        (xfuse_zn, "d) X-FUSE-Lite (3-seed mean)"),
        (ref_zn, "e) 25 µm Reference (z = 14)"),
    ]
    im_top = None
    for col, (arr, title) in enumerate(top_panels):
        im_top = axes[0, col].imshow(arr, cmap="viridis", vmin=0.0, vmax=vmax, origin="lower")
        axes[0, col].set_title(title, fontsize=8.8)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

    axes[1, 0].imshow(zn50_raw, cmap="viridis", vmin=0.0, vmax=vmax, origin="lower")
    axes[1, 0].set_title("f) 50 µm Input (+47.5° aligned)", fontsize=8.8)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    diff_panels = [
        (diffs[0], "g) Bicubic − Ref."),
        (diffs[1], "h) Unmasked GF − Ref.\n(capillary-wall ring)"),
        (diffs[2], "i) Wall-Masked GF − Ref.\n(wall ring removed)"),
        (diffs[3], "j) X-FUSE-Lite − Ref."),
    ]
    im_diff = None
    for col, (darr, title) in enumerate(diff_panels, start=1):
        im_diff = axes[1, col].imshow(darr, cmap="RdBu_r", vmin=-dmax, vmax=dmax, origin="lower")
        axes[1, col].set_title(title, fontsize=8.6)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    assert im_top is not None and im_diff is not None
    fig.colorbar(im_top, ax=axes[0, :].tolist(), shrink=0.88, pad=0.015, label="Zn-13X Abundance (a.u.)")
    fig.colorbar(im_diff, ax=axes[1, :].tolist(), shrink=0.88, pad=0.015, label="Signed Residual Pred − Ref")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def generate_fig_si_t4_sparse_view(
    out_pdf: Path,
    xrdct_cache_dir: Path,
    classical_json: Path,
    neural_json: Path,
    weights_dir: Path,
) -> None:
    """Appendix Figure: Optional Task T4 sparse-view XRD-CT reconstruction (FBP vs SIRT vs ResUNet2D-Lite)."""
    import torch

    from baselines.run_xrdct_classical_suite import (
        fbp_sparse_reconstruct_2d,
        reconstruct_calibrated_slice,
        sirt_reconstruct_2d,
    )
    from baselines.run_xrdct_neural_suite import _SparseViewResUNet2DLite
    from multimodal_benchmark.io import load_ascii_xrd

    c_data = json.loads(classical_json.read_text(encoding="utf-8"))["t4_sparse_view_baselines"]
    n_data = json.loads(neural_json.read_text(encoding="utf-8"))["t4_sparse_view_neural_baselines"]

    na_spec = load_ascii_xrd(xrdct_cache_dir / "13Xhighres_2-Theta_Omega.asc")
    zn_spec = load_ascii_xrd(xrdct_cache_dir / "Zn13Xhighres_2-Theta_Omega.asc")
    cap_spec = load_ascii_xrd(xrdct_cache_dir / "empty_cap_2-Theta_Omega.asc")
    r22 = reconstruct_calibrated_slice(
        xrdct_cache_dir / "k11-43322-diffraction-DiffInt_Mask_Azz_Txt.nxs", 43322, na_spec, zn_spec, cap_spec, theta_offset_deg=0.0
    )
    cor = r22["cor_px"]
    sub_ang = r22["angles_unique_deg"][::4]
    sino_20 = r22["zn_sinogram_unique"][::4]
    fbp_20 = np.clip(fbp_sparse_reconstruct_2d(sino_20, sub_ang, center_px=cor), 0.0, None).astype(np.float32)
    sirt_20 = sirt_reconstruct_2d(sino_20, sub_ang, center_px=cor, n_iter=60, relaxation=0.85).astype(np.float32)
    ref_22 = np.clip(r22["zn"], 0.0, None).astype(np.float32)

    ckpt_t4 = torch.load(weights_dir / "t4_ResUNet2DLite_20_views_4x_fold1_43322_seed42.pt", map_location="cpu", weights_only=False)
    net_t4 = _SparseViewResUNet2DLite(hidden=20)
    net_t4.load_state_dict(ckpt_t4["state_dict"])
    net_t4.eval()
    sc = max(float(np.percentile(sirt_20, 99.0)), 0.1)
    with torch.no_grad():
        unet_20 = (
            net_t4(torch.from_numpy(np.stack([fbp_20 / sc, sirt_20 / sc], axis=0).astype(np.float32))[None])[0, 0].cpu().numpy() * sc
        )

    vmax = float(np.percentile(ref_22, 99.5))
    fig, axes = plt.subplots(1, 5, figsize=(14.4, 3.2), constrained_layout=True)
    imgs = [
        (fbp_20, "a) FBP (20/79 views)\nStreak artefacts"),
        (sirt_20, "b) Non-Neg SIRT (20/79)\nSuppresses streaks"),
        (unet_20, "c) ResUNet2D-Lite (20/79)\nLOSO Fold 1 (seed 42)"),
        (ref_22, "d) 79-View Reference\n(z = 14, Zn-13X)"),
    ]
    im = None
    for ax, (arr, title) in zip(axes[:4], imgs):
        im = ax.imshow(arr, cmap="viridis", vmin=0.0, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=8.8)
        ax.set_xticks([])
        ax.set_yticks([])
    assert im is not None
    plt.colorbar(im, ax=axes[3], fraction=0.046, label="Zn-13X Abundance (a.u.)")
    fig.get_layout_engine().set(w_pad=0.12, wspace=0.06)

    cfgs = ["10_views_8x", "20_views_4x", "40_views_2x"]
    vx = [c_data[k]["approx_views"] for k in cfgs]
    fbp_m = [c_data[k]["FBP_mean"]["rmse"] for k in cfgs]
    sirt_m = [c_data[k]["SIRT_mean"]["rmse"] for k in cfgs]
    unet_m = [n_data[k]["mean"]["rmse"] for k in cfgs]
    axes[4].plot(vx, fbp_m, "o--", color="#c0392b", lw=1.8, label="FBP (Hann)")
    axes[4].plot(vx, sirt_m, "s-", color="#1f77b4", lw=1.8, label="Non-Neg SIRT")
    axes[4].plot(vx, unet_m, "^-", color="#27ae60", lw=2.0, label="ResUNet2D-Lite (3 seeds)")
    axes[4].set_xlabel("Projections (of 79)")
    axes[4].set_ylabel("RMSE vs 79-view ref.")
    axes[4].set_title("e) Sparse-View RMSE Curve\n(4 scans × 2 phases)", fontsize=8.8)
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(frameon=True, fontsize=7.6)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    fdir = root / "paper" / "figures"
    generate_fig1_metrology_and_ladder(
        fdir / "fig1_metrology_and_ladder.pdf",
        root / "data" / "cache" / "zenodo",
        root / "configs" / "i13_benchmark_transforms.json",
    )
    generate_fig2_xrdct_alignment_and_profile(
        fdir / "fig2_xrdct_calibration_and_alignment.pdf",
        root / "data" / "cache" / "derived_xrdct",
    )
    generate_fig3_frc_and_cupping_audit(fdir / "fig3_frc_and_cupping_audit.pdf")
    xrdct_cache = root / "data" / "cache" / "zenodo_streamed" / "xrdct"
    diad_h5 = root / "data" / "cache" / "zenodo_streamed" / "k11-43334_stride6_float32.h5"
    wdir = root / "outputs" / "xrdct_neural_baselines" / "weights"
    if xrdct_cache.is_dir() and diad_h5.is_file() and wdir.is_dir():
        generate_fig4_t2_multimodal_comparison(
            fdir / "fig4_t2_multimodal_comparison.pdf", xrdct_cache, diad_h5, wdir
        )
        generate_fig_si_t4_sparse_view(
            fdir / "fig_si_t4_sparse_view.pdf",
            xrdct_cache,
            root / "paper" / "executed_xrdct_t2_t4_results.json",
            root / "paper" / "executed_xrdct_neural_t2_t4_results.json",
            wdir,
        )
    print("Generated vector PDF figures in", fdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
