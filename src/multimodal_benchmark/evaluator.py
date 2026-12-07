"""Unified Zn-13X-Bench submission evaluator and leaderboard formatter (Tasks T1, T2, T3, and optional T4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import h5py
import numpy as np
from basecoat import read_ome_zarr, read_volume

from .metrics import (
    compute_image_sr_metrics,
    compute_mechanics_discrepancy,
    compute_noise_normalized_chi2,
    compute_segmentation_metrics,
    compute_t2_fusion_metrics,
    compute_t3_registration_metrics,
    compute_transport_discrepancy,
)
from registration.xrdct_reference import compute_2d_frc
from tasks.definitions import validate_submission_arrays


def load_bundle(path: Path | str) -> Dict[str, Any]:
    """Load a submission/reference bundle from `.ome.zarr`/`.zarr`, `.tif`/`.tiff`/`.npy`/`.raw`, `.npz`, or `.h5`/`.nxs`."""
    p = Path(path)
    if p.is_dir() or p.name.lower().endswith((".ome.zarr", ".zarr")):
        vset = read_ome_zarr(p, as_set=True)
        img = vset.image
        bundle: Dict[str, Any] = {}
        if img.is_calibrated:
            bundle["_calibrated_voxel_size_um"] = float(img.spacing_in("um")[0])
        prov_bench = img.provenance.get("zn13x_bench")
        if isinstance(prov_bench, Mapping) and "reference_track" in prov_bench:
            bundle["track"] = str(prov_bench["reference_track"])

        if img.axis_names and img.axis_names[0] == "c" and img.shape[0] >= 2:
            bundle["zn"] = np.asarray(img.data[0])
            bundle["na"] = np.asarray(img.data[1])
            if img.shape[0] >= 4:
                bundle["zn_sigma2"] = np.asarray(img.data[2])
                bundle["na_sigma2"] = np.asarray(img.data[3])
        elif np.issubdtype(img.dtype, np.integer):
            bundle["labels"] = np.asarray(img.data)
        else:
            bundle["pred"] = np.asarray(img.data)
            bundle["recon"] = np.asarray(img.data)

        for lbl_key, lbl_vol in vset.labels.items():
            bundle[lbl_key] = np.asarray(lbl_vol.data)
            if lbl_key not in ("mask", "phase_lower", "phase_upper") and "labels" not in bundle:
                bundle["labels"] = np.asarray(lbl_vol.data)

        for unc_key, unc_vol in vset.uncertainties.items():
            bundle[unc_key] = np.asarray(unc_vol.data)
        return bundle

    if p.suffix.lower() in (".tif", ".tiff", ".npy", ".raw"):
        vol = read_volume(p)
        vol_bundle: Dict[str, Any] = {}
        if vol.is_calibrated:
            vol_bundle["_calibrated_voxel_size_um"] = float(vol.spacing_in("um")[0])
        if np.issubdtype(vol.dtype, np.integer):
            vol_bundle["labels"] = np.asarray(vol.data)
        else:
            vol_bundle["pred"] = np.asarray(vol.data)
            vol_bundle["recon"] = np.asarray(vol.data)
        return vol_bundle

    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}
    out: Dict[str, Any] = {}
    with h5py.File(p, "r") as h5f:

        def _collect(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                out[name] = np.asarray(obj[:])

        h5f.visititems(_collect)
    return out


def bootstrap_ci_95(values: Sequence[float], n_boot: int = 500, seed: int = 42) -> Dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    if arr.size == 1 or n_boot <= 0:
        val = float(arr[0])
        return {"mean": val, "ci95_low": val, "ci95_high": val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def evaluate_bundles(
    task_id: str,
    pred_bundle: Mapping[str, Any],
    ref_bundle: Mapping[str, Any],
    method_name: str = "candidate",
    voxel_size_um: Optional[float] = None,
    with_transport: bool = True,
    with_mechanics: bool = False,
    report_threshold_sensitivity: bool = True,
    bootstrap_samples: int = 200,
    threshold_mode: str = "fixed",
    t2_cutoff_cyc_per_px: float = 0.43,
) -> Dict[str, Any]:
    """Validate and score a candidate prediction bundle against a reference bundle for T1, T2, T3, or T4."""
    spec = validate_submission_arrays(task_id, pred_bundle, ref_bundle)

    mask = ref_bundle.get("mask")
    metrics: Dict[str, float] = {}
    ci95: Dict[str, Dict[str, float]] = {}
    inferred_vox = (
        voxel_size_um
        if voxel_size_um is not None
        else ref_bundle.get("_calibrated_voxel_size_um", pred_bundle.get("_calibrated_voxel_size_um"))
    )

    if spec.task_id == "t1":
        vox = float(inferred_vox) if inferred_vox is not None else 0.8006
        pred = pred_bundle["pred"]
        ref = ref_bundle["pred"]
        metrics.update(compute_image_sr_metrics(pred, ref, mask=mask, voxel_size_um=vox))
        if with_transport and ref.ndim == 3:
            metrics.update(
                compute_transport_discrepancy(
                    pred,
                    ref,
                    inputs_are_grayscale=True,
                    voxel_size_um=vox,
                    mask=mask,
                    report_threshold_sensitivity=report_threshold_sensitivity,
                    threshold_mode=threshold_mode,
                )
            )
        if with_mechanics and ref.ndim == 3:
            metrics.update(
                compute_mechanics_discrepancy(
                    pred,
                    ref,
                    inputs_are_grayscale=True,
                    voxel_size_um=vox,
                    mask=mask,
                )
            )
        if bootstrap_samples > 0 and ref.ndim == 3 and ref.shape[0] >= 4:
            slice_psnr = [
                compute_image_sr_metrics(pred[z], ref[z], mask=mask[z] if mask is not None else None)["psnr_db"]
                for z in range(ref.shape[0])
            ]
            ci95["psnr_db"] = bootstrap_ci_95(slice_psnr, n_boot=bootstrap_samples)

    elif spec.task_id == "t2":
        metrics.update(
            compute_t2_fusion_metrics(
                pred_zn_25um=pred_bundle["zn"],
                pred_na_25um=pred_bundle["na"],
                ref_zn_25um=ref_bundle["zn"],
                ref_na_25um=ref_bundle["na"],
                ref_zn_sigma2=ref_bundle.get("zn_sigma2"),
                ref_na_sigma2=ref_bundle.get("na_sigma2"),
                hr_pred_zn=pred_bundle.get("hr_zn"),
                hr_pred_na=pred_bundle.get("hr_na"),
                hr_pore_mask=ref_bundle.get("hr_pore_mask"),
                hr_solid_mask=ref_bundle.get("hr_solid_mask"),
                cutoff_cyc_per_px=float(t2_cutoff_cyc_per_px),
            )
        )
        if bootstrap_samples > 0 and ref_bundle["zn"].ndim == 3 and ref_bundle["zn"].shape[0] >= 2:
            per_slice_rmse = [
                compute_t2_fusion_metrics(
                    pred_bundle["zn"][i],
                    pred_bundle["na"][i],
                    ref_bundle["zn"][i],
                    ref_bundle["na"][i],
                    cutoff_cyc_per_px=float(t2_cutoff_cyc_per_px),
                )["mean_bandlimited_rmse"]
                for i in range(ref_bundle["zn"].shape[0])
            ]
            ci95["mean_bandlimited_rmse"] = bootstrap_ci_95(per_slice_rmse, n_boot=bootstrap_samples)

    elif spec.task_id == "t3":
        src_pts = ref_bundle.get("fiducial_points_xyz_um", ref_bundle["mapped_fiducials_xyz_um"])
        metrics.update(
            compute_t3_registration_metrics(
                fiducial_points_xyz_um=src_pts,
                ref_mapped_fiducials_xyz_um=ref_bundle["mapped_fiducials_xyz_um"],
                pred_mapped_fiducials_xyz_um=pred_bundle["mapped_fiducials_xyz_um"],
                ref_scale=float(ref_bundle["scale"]) if "scale" in ref_bundle else None,
                pred_scale=float(pred_bundle["scale"]) if "scale" in pred_bundle else None,
                pellet_octant_centers_xyz_um=ref_bundle.get("pellet_octants_xyz_um"),
                ref_mapped_octants_xyz_um=ref_bundle.get("mapped_octants_xyz_um"),
                pred_mapped_octants_xyz_um=pred_bundle.get("mapped_octants_xyz_um"),
            )
        )
        if "pred" in pred_bundle and "pred" in ref_bundle and np.asarray(ref_bundle["pred"]).ndim == 3:
            from .metrics.transport import calibrate_frozen_pore_threshold

            vox_t3 = float(inferred_vox) if inferred_vox is not None else 0.54
            ref_crop = np.asarray(ref_bundle["pred"], dtype=np.float32)
            pred_crop = np.asarray(pred_bundle["pred"], dtype=np.float32)
            r_iqr = float(np.percentile(ref_crop, 85.0) - np.percentile(ref_crop, 15.0)) + 1e-12
            p_iqr = float(np.percentile(pred_crop, 85.0) - np.percentile(pred_crop, 15.0)) + 1e-12
            # Only rescale if submission was saved in raw uncalibrated units (>8x scale mismatch, e.g. uint8/HU vs linear mu)
            if (p_iqr / r_iqr > 8.0 or r_iqr / p_iqr > 8.0) and p_iqr > 1e-9:
                p_med = float(np.median(pred_crop))
                r_med = float(np.median(ref_crop))
                pred_crop = ((pred_crop - p_med) * (r_iqr / p_iqr) + r_med).astype(np.float32)

            tau_t3 = calibrate_frozen_pore_threshold(ref_crop, mask=mask)
            ref_pore_bin = (ref_crop < tau_t3).astype(np.uint8)
            pred_pore_bin = (pred_crop < tau_t3).astype(np.uint8)
            if with_transport:
                t3_trans = compute_transport_discrepancy(
                    pred_pore_bin,
                    ref_pore_bin,
                    inputs_are_grayscale=False,
                    voxel_size_um=vox_t3,
                )
                t3_trans["frozen_threshold_value"] = float(tau_t3)
                metrics.update(t3_trans)
            if with_mechanics:
                metrics.update(
                    compute_mechanics_discrepancy(
                        (1 - pred_pore_bin).astype(np.uint8),
                        (1 - ref_pore_bin).astype(np.uint8),
                        inputs_are_grayscale=False,
                        voxel_size_um=vox_t3,
                    )
                )

    elif spec.task_id == "t4":
        pred_rec = np.asarray(pred_bundle["recon"], dtype=np.float64)
        ref_rec = np.asarray(ref_bundle["recon"], dtype=np.float64)
        p2 = pred_rec[None, ...] if pred_rec.ndim == 2 else pred_rec
        r2 = ref_rec[None, ...] if ref_rec.ndim == 2 else ref_rec
        sig2 = ref_bundle.get("sigma2")
        if sig2 is not None and sig2.ndim == 2:
            sig2 = sig2[None, ...]

        rmses, frc05s, sb05s, chi2s = [], [], [], []
        for i in range(r2.shape[0]):
            rmses.append(float(np.sqrt(np.mean((p2[i] - r2[i]) ** 2))))
            frc = compute_2d_frc(p2[i], r2[i])
            frc05s.append(frc.cutoff_0p5_cyc_per_px)
            sb05s.append(frc.cutoff_full_sb_0p5_cyc_per_px)
            if sig2 is not None:
                chi2s.append(compute_noise_normalized_chi2(p2[i], r2[i], sig2[i]))
        metrics["rmse"] = float(np.mean(rmses))
        metrics["frc_0p5_cyc_per_px"] = float(np.mean(frc05s))
        metrics["frc_full_sb_0p5_cyc_per_px"] = float(np.mean(sb05s))
        if chi2s:
            metrics["reduced_chi2"] = float(np.mean(chi2s))

    elif spec.task_id == "t4a":
        vox = float(inferred_vox) if inferred_vox is not None else 0.54
        pred_lbl = pred_bundle["labels"]
        ref_lbl = ref_bundle["labels"]
        metrics.update(compute_segmentation_metrics(pred_lbl, ref_lbl, class_names=spec.classes, mask=mask))
        if with_transport and ref_lbl.ndim == 3:
            metrics.update(
                compute_transport_discrepancy(
                    (pred_lbl == 0).astype(np.uint8),
                    (ref_lbl == 0).astype(np.uint8),
                    inputs_are_grayscale=False,
                    voxel_size_um=vox,
                )
            )
        if with_mechanics and ref_lbl.ndim == 3:
            p_lo = pred_bundle.get("phase_lower")
            p_hi = pred_bundle.get("phase_upper")
            solid_lo = (np.asarray(p_lo) > 0).astype(np.uint8) if p_lo is not None else None
            solid_hi = (np.asarray(p_hi) > 0).astype(np.uint8) if p_hi is not None else None
            metrics.update(
                compute_mechanics_discrepancy(
                    (pred_lbl > 0).astype(np.uint8),
                    (ref_lbl > 0).astype(np.uint8),
                    inputs_are_grayscale=False,
                    voxel_size_um=vox,
                    pred_solid_lower=solid_lo,
                    pred_solid_upper=solid_hi,
                )
            )

    return {
        "task": spec.task_id,
        "task_name": spec.name,
        "reference_track": str(ref_bundle.get("track", spec.primary_reference_track)),
        "method": method_name,
        "primary_metrics": list(spec.primary_metrics),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "bootstrap_ci95": ci95,
    }


def format_markdown_leaderboard_row(result: Mapping[str, Any]) -> str:
    """Format an evaluation result dictionary as a two-line Markdown header + leaderboard row."""
    p_keys: List[str] = [k for k in result["primary_metrics"] if k in result["metrics"]]
    if not p_keys:
        p_keys = list(result["metrics"].keys())[:5]
    headers = ["Method", "Task"] + p_keys
    sep = ["---"] * len(headers)
    vals = [str(result["method"]), str(result["task"]).upper()]
    for k in p_keys:
        v = result["metrics"][k]
        vals.append(f"{v:.4f}" if np.isfinite(v) else str(v))
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(sep) + " |\n| " + " | ".join(vals) + " |"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score a Zn-13X-Bench submission (T1, T2, T3, or optional T4).")
    parser.add_argument("--task", required=True, help="Task ID: t1, t2, t3, or t4")
    parser.add_argument("--prediction", type=Path, required=True, help="Path to prediction .ome.zarr, .npz, or .h5")
    parser.add_argument("--reference", type=Path, required=True, help="Path to reference .ome.zarr, .npz, or .h5")
    parser.add_argument("--method", default="candidate", help="Method name for leaderboard row")
    parser.add_argument("--voxel-size-um", type=float, default=None, help="Physical voxel size in um")
    parser.add_argument("--no-transport", action="store_true", help="Skip OpenImpala PDE transport metrics")
    mech_grp = parser.add_mutually_exclusive_group()
    mech_grp.add_argument(
        "--with-mechanics",
        action="store_true",
        dest="with_mechanics",
        help="Also compute SMS finite-volume linear elasticity effective modulus metrics",
    )
    mech_grp.add_argument(
        "--no-mechanics",
        action="store_false",
        dest="with_mechanics",
        help="Skip SMS mechanics metrics (default)",
    )
    parser.set_defaults(with_mechanics=False)
    parser.add_argument("--threshold-sensitivity", action="store_true", help="Report +/-5%% OpenImpala threshold sensitivity")
    parser.add_argument(
        "--threshold-mode",
        choices=["fixed", "porosity_matched", "per_volume_otsu"],
        default="fixed",
        help="Segmentation protocol for Task T1 OpenImpala transport evaluation (default: fixed)",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=200, help="Bootstrap resamples for 95%% CIs")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown leaderboard table")
    args = parser.parse_args(argv)

    pred_b = load_bundle(args.prediction)
    ref_b = load_bundle(args.reference)
    result = evaluate_bundles(
        task_id=args.task,
        pred_bundle=pred_b,
        ref_bundle=ref_b,
        method_name=args.method,
        voxel_size_um=args.voxel_size_um,
        with_transport=not args.no_transport,
        with_mechanics=bool(args.with_mechanics),
        report_threshold_sensitivity=args.threshold_sensitivity,
        bootstrap_samples=args.bootstrap_samples,
        threshold_mode=args.threshold_mode,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

    if args.markdown:
        print(format_markdown_leaderboard_row(result))
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
