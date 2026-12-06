"""Stage 1 comprehensive statistical & physical re-evaluation suite for Zn-13X-Bench (Items 1-4a, 6-10).

Modularised with `--section {t2_t3, t1_preds, t1_proto, assemble}` and `outputs/stage1_fast_ckpts/`
checkpoints so every stage finishes well under 4 minutes on 2 CPU cores and is 100% reproducible.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from skimage.filters import threshold_otsu

from baselines.classical import (
    guided_filter_chemical_upsample,
    lanczos_upsample_3d,
    tv_deconv_upsample_3d,
)
from baselines.integrations.openlsrx_adapter import synthesize_degraded_lr_from_hr
from baselines.run_t1_neural_and_noisefloor import (
    CAL_VOX_66_UM,
    DEFAULT_SEEDS,
    NOM_VOX_66_UM,
    NOM_VOX_67_UM,
    TRUE_RATIO_2P026X,
    ResNet3DSRLite,
    _load_streamed_vol_and_origin_um,
    _predict_resnet3d_sr,
    _resample_lr_to_hr_global,
)
from baselines.run_xrdct_classical_suite import (
    PAIRED_25_TO_50,
    reconstruct_calibrated_slice,
    resample_50um_to_25um_physical_fov,
)
from baselines.run_xrdct_neural_suite import (
    _CrossModalFusionNet,
    _extract_interior_zeolite_support_from_xct_and_50um,
    _prepare_xct_features_25um,
)
from multimodal_benchmark.evaluator import evaluate_bundles
from multimodal_benchmark.io import load_ascii_xrd
from multimodal_benchmark.metrics.image import compute_image_sr_metrics
from multimodal_benchmark.metrics.transport import (
    calibrate_frozen_pore_threshold,
    compute_transport_discrepancy,
)
from registration.cross_beamline_audit import match_histograms_masked
from registration.diad_correlative import (
    _warp_2d_similarity,
    align_xrdct_slice_to_diad_xct,
    blur_xct_to_xrdct_grid,
    read_savu_or_zyx_slab,
)
from registration.i13_ladder import SimilarityTransform3D, numpy_zyx_to_sitk

REGIMES: Tuple[str, ...] = ("synthetic_clean", "synthetic_noisy", "synthetic_jittered", "real_paired")
DET_METHODS: Tuple[str, ...] = (
    "AdjacentSlice_Ceiling",
    "SyntheticOracle_Ceiling",
    "Tricubic-3D",
    "Lanczos-3D",
    "TV-Deconv-3D",
)
IMG_KEYS: Tuple[str, ...] = (
    "psnr_db",
    "fringe_masked_psnr_db",
    "bandlimited_psnr_db",
    "ssim",
    "fsc_0p5_cyc_per_vox",
    "fsc_auc",
)
PHYS_KEYS: Tuple[str, ...] = (
    "pore_iou",
    "porosity_abs_err",
    "porosity_signed_err",
    "d_eff_rel_err",
    "d_eff_signed_rel_err",
    "tortuosity_rel_err",
    "tortuosity_signed_rel_err",
    "ssa_rel_err",
    "ssa_signed_rel_err",
    "percolates_all_axes_pred",
    "percolates_any_axis_pred",
)


def exact_binomial_sign_test_two_sided(diffs: Sequence[float], eps: float = 1e-12) -> Dict[str, Any]:
    """Exact two-sided binomial sign test on paired differences (ignoring exact ties |d| <= eps)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n_pos = int(np.sum(arr > eps))
    n_neg = int(np.sum(arr < -eps))
    n_tie = int(arr.size - n_pos - n_neg)
    n_eff = n_pos + n_neg
    if n_eff == 0:
        return {"n_pos": 0, "n_neg": 0, "n_tie": n_tie, "p_two_sided": 1.0}
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n_eff, i) for i in range(k + 1)) / float(2**n_eff)
    p_val = min(1.0, 2.0 * tail)
    return {"n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie, "p_two_sided": round(float(p_val), 6)}


def paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10000, seed: int = 2026) -> Dict[str, float]:
    """Deterministic paired bootstrap 95% CI on block-level differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    return {
        "mean_diff": round(float(np.mean(arr)), 5),
        "std_diff": round(float(np.std(arr)), 5),
        "median_diff": round(float(np.median(arr)), 5),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 5),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 5),
    }


def summarize_array(vals: Sequence[float]) -> Dict[str, Any]:
    """Return mean, std, median, IQR [Q25, Q75], and non-finite count."""
    raw = np.asarray(vals, dtype=np.float64)
    fin = raw[np.isfinite(raw)]
    if fin.size == 0:
        return {"mean": None, "std": None, "median": None, "q25": None, "q75": None, "n_nonfinite": int(raw.size)}
    q25, q50, q75 = np.percentile(fin, [25.0, 50.0, 75.0])
    return {
        "mean": round(float(np.mean(fin)), 5),
        "std": round(float(np.std(fin)), 5),
        "median": round(float(q50), 5),
        "q25": round(float(q25), 5),
        "q75": round(float(q75), 5),
        "iqr": round(float(q75 - q25), 5),
        "n_total": int(raw.size),
        "n_nonfinite": int(raw.size - fin.size),
    }


def build_and_cache_t1_predictions(
    cache_dir: Path,
    t1_out_dir: Path,
    ckpt_dir: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> None:
    """Compute and cache all T1 test-block grayscale predictions, image metrics, and contrast metadata."""
    print("[Stage 1 T1 Preds] Caching grayscale predictions, image metrics & block contrast metadata ...", flush=True)
    sdir = cache_dir / "t1_multiblock_float32"
    tx_d = json.loads((t1_out_dir / "t1_frozen_train_7dof.json").read_text(encoding="utf-8"))
    global_tx = SimilarityTransform3D(
        matrix_3x3=tuple(tuple(float(v) for v in row) for row in tx_d["matrix_3x3"]),  # type: ignore[arg-type]
        translation_xyz_um=tuple(float(v) for v in tx_d["translation_xyz_um"]),  # type: ignore[arg-type]
        center_xyz_um=tuple(float(v) for v in tx_d["center_xyz_um"]),  # type: ignore[arg-type]
        scale=float(tx_d["scale"]),
        versor_xyzw=tuple(float(v) for v in tx_d["versor_xyzw"]) if tx_d.get("versor_xyzw") is not None else None,  # type: ignore[arg-type]
    )

    loaded_named: Dict[str, Dict[str, Any]] = {}
    for bname, zr in [
        ("train_z1_core", (960, 1088)),
        ("val_core", (1431, 1559)),
        ("test_06_c", (1819, 1883)),
        ("test_09_c", (1819, 1883)),
        ("test_13_c", (1819, 1883)),
    ]:
        hr, ho = _load_streamed_vol_and_origin_um(sdir / f"{bname}_169066_hr.h5", NOM_VOX_66_UM)
        lr, lo = _load_streamed_vol_and_origin_um(sdir / f"{bname}_169067_lr.h5", NOM_VOX_67_UM)
        tri = _resample_lr_to_hr_global(lr, lo, hr.shape, ho, global_tx, interp="tricubic")
        lin = _resample_lr_to_hr_global(lr, lo, hr.shape, ho, global_tx, interp="linear")
        loaded_named[bname] = {"hr": hr, "tri": tri, "lin": lin, "z_range": zr}

    t10_hr, t10_ho = _load_streamed_vol_and_origin_um(
        cache_dir / "t1_fullres_test10" / "169066_test10_256cube_float32.h5", NOM_VOX_66_UM
    )
    t10_lr, t10_lo = _load_streamed_vol_and_origin_um(
        cache_dir / "t1_fullres_test10" / "169067_test10_160cube_float32.h5", NOM_VOX_67_UM
    )
    t10_tri = _resample_lr_to_hr_global(t10_lr, t10_lo, t10_hr.shape, t10_ho, global_tx, interp="tricubic")
    t10_lin = _resample_lr_to_hr_global(t10_lr, t10_lo, t10_hr.shape, t10_ho, global_tx, interp="linear")

    test_blocks: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]] = []
    for qi, (z0, y0, x0) in enumerate([(32, 32, 32), (32, 160, 160), (160, 32, 160), (160, 160, 32), (32, 32, 160)]):
        test_blocks.append(
            (
                f"test_10_q{qi}",
                t10_hr[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                t10_tri[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                t10_lin[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                (1723 + z0, 1723 + z0 + 64),
            )
        )
    for bname in ("test_06_c", "test_09_c", "test_13_c"):
        bd = loaded_named[bname]
        test_blocks.append((bname, bd["hr"], bd["tri"], bd["lin"], bd["z_range"]))

    def _contrast_stats(arr: np.ndarray, z_rng: Tuple[int, int]) -> Dict[str, float]:
        tau = calibrate_frozen_pore_threshold(arr)
        solid = arr[arr >= tau]
        pore = arr[arr < tau]
        z_mid = 0.5 * (z_rng[0] + z_rng[1])
        return {
            "z_mid_vox_169066": round(float(z_mid), 1),
            "z_above_pellet_base_um": round(float((z_mid - 640.0) * CAL_VOX_66_UM), 1),
            "otsu_threshold": round(float(tau), 7),
            "mean_attenuation": round(float(np.mean(arr)), 7),
            "solid_mean_attenuation": round(float(np.mean(solid)), 7),
            "pore_mean_attenuation": round(float(np.mean(pore)), 7),
            "modal_separation": round(float(np.mean(solid) - np.mean(pore)), 7),
            "porosity_otsu": round(float(np.mean(arr < tau)), 5),
        }

    block_meta: Dict[str, Dict[str, float]] = {
        "train_z1_lower": _contrast_stats(loaded_named["train_z1_core"]["hr"][:64], (960, 1024)),
        "train_z1_upper": _contrast_stats(loaded_named["train_z1_core"]["hr"][64:], (1024, 1088)),
        "val_core": _contrast_stats(loaded_named["val_core"]["hr"], (1431, 1559)),
    }
    for bid, hr_b, _, _, z_rng in test_blocks:
        block_meta[bid] = _contrast_stats(hr_b, z_rng)

    arrays_to_save: Dict[str, np.ndarray] = {}
    img_metrics: Dict[str, Any] = {"deterministic": {}, "neural": {}}

    for bid, hr_b, tri_b, lin_b, _ in test_blocks:
        arrays_to_save[f"ref__{bid}"] = hr_b
        adj = 0.5 * (np.roll(hr_b, 1, axis=0) + np.roll(hr_b, -1, axis=0))
        adj[0], adj[-1] = hr_b[1], hr_b[-2]
        syn = synthesize_degraded_lr_from_hr(
            hr_b, true_scale_ratio=TRUE_RATIO_2P026X, with_noise=False, registration_jitter_hr_vox=0.0, seed=42, return_on_hr_grid=True
        )
        lr_nat = lin_b[::2, ::2, ::2]
        lan = lanczos_upsample_3d(lr_nat, target_shape_zyx=hr_b.shape)
        tv = tv_deconv_upsample_3d(lr_nat, target_shape_zyx=hr_b.shape, n_iter=12)
        for mname, arr in [
            ("AdjacentSlice_Ceiling", adj.astype(np.float32)),
            ("SyntheticOracle_Ceiling", syn),
            ("Tricubic-3D", tri_b),
            ("Lanczos-3D", lan),
            ("TV-Deconv-3D", tv),
        ]:
            arrays_to_save[f"det__{mname}__{bid}"] = arr
            img_metrics["deterministic"].setdefault(mname, {})[bid] = compute_image_sr_metrics(
                arr, hr_b, voxel_size_um=CAL_VOX_66_UM
            )

    wdir = t1_out_dir / "weights"
    for reg in REGIMES:
        img_metrics["neural"][reg] = {}
        for sd in seeds:
            ckpt = torch.load(wdir / f"t1_resnet3d_sr_{reg}_seed{int(sd)}.pt", map_location="cpu", weights_only=False)
            model = ResNet3DSRLite(channels=16, num_blocks=4)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            img_metrics["neural"][reg][str(sd)] = {}
            for bid, hr_b, tri_b, _, _ in test_blocks:
                pb = _predict_resnet3d_sr(model, tri_b)
                arrays_to_save[f"neu__{reg}__{int(sd)}__{bid}"] = pb
                img_metrics["neural"][reg][str(sd)][bid] = compute_image_sr_metrics(
                    pb, hr_b, voxel_size_um=CAL_VOX_66_UM
                )

    np.savez(ckpt_dir / "t1_all_preds.npz", **arrays_to_save)
    (ckpt_dir / "t1_meta_and_img.json").write_text(
        json.dumps(
            {
                "block_ids": [b[0] for b in test_blocks],
                "block_meta": block_meta,
                "img_metrics": img_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[Stage 1 T1 Preds] Saved t1_all_preds.npz and t1_meta_and_img.json", flush=True)


def preload_ref_transport_cache(ref_by_bid: Dict[str, np.ndarray], ckpt_dir: Path) -> None:
    """Populate `_REF_TRANSPORT_CACHE` for all reference blocks once in parent before forking workers."""
    import hashlib

    from multimodal_benchmark.metrics.transport import (
        _REF_TRANSPORT_CACHE,
        calibrate_frozen_pore_threshold,
        compute_openimpala_transport_metrics,
    )

    cache_p = ckpt_dir / "ref_openimpala_8blocks.json"
    saved: Dict[str, Dict[str, float]] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
    vox_m = float(CAL_VOX_66_UM) * 1e-6
    dirty = False
    for bid, r_arr in ref_by_bid.items():
        tau = calibrate_frozen_pore_threshold(r_arr)
        r_bin = (np.asarray(r_arr, dtype=np.float32) < tau).astype(np.uint8)
        h = hashlib.blake2b(r_bin.tobytes(), digest_size=8).hexdigest()
        r_key = (r_bin.shape, round(vox_m, 12), h)
        if h not in saved:
            saved[h] = compute_openimpala_transport_metrics(r_bin, voxel_size_m=vox_m, pore_phase_id=1)
            dirty = True
        _REF_TRANSPORT_CACHE[r_key] = saved[h]
    if dirty:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(saved, indent=2), encoding="utf-8")


def _worker_transport_eval(job: Tuple[str, np.ndarray, np.ndarray, str]) -> Tuple[str, Dict[str, float]]:
    tag, pred_arr, ref_arr, proto = job
    tm = compute_transport_discrepancy(
        pred_arr,
        ref_arr,
        inputs_are_grayscale=True,
        voxel_size_um=CAL_VOX_66_UM,
        threshold_mode=proto,
    )
    return tag, tm


def eval_t1_protocol(
    ckpt_dir: Path,
    proto: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    only_methods: Optional[Sequence[str]] = None,
) -> None:
    """Evaluate OpenImpala transport for one thresholding protocol with 2-worker parallelism & per-method checkpoints."""
    from concurrent.futures import ProcessPoolExecutor

    out_p = ckpt_dir / f"t1_proto_{proto}.json"
    if out_p.is_file() and not only_methods:
        print(f"[Stage 1 T1 Proto] {out_p} already exists; skipping.", flush=True)
        return
    meta = json.loads((ckpt_dir / "t1_meta_and_img.json").read_text(encoding="utf-8"))
    block_ids: List[str] = meta["block_ids"]
    img_m = meta["img_metrics"]
    preds = {k: np.asarray(v) for k, v in np.load(ckpt_dir / "t1_all_preds.npz").items()}
    preload_ref_transport_cache({bid: preds[f"ref__{bid}"] for bid in block_ids}, ckpt_dir)
    allowed = set(only_methods) if only_methods else None

    print(f"[Stage 1 T1 Proto] Evaluating OpenImpala under protocol={proto!r} across {len(block_ids)} blocks (2 workers) ...", flush=True)
    proto_out: Dict[str, Any] = {}
    blk_unit: Dict[str, Dict[str, Dict[str, float]]] = {}

    with ProcessPoolExecutor(max_workers=2) as pool:
        for mname in DET_METHODS:
            if allowed is not None and mname not in allowed:
                continue
            m_ckpt = ckpt_dir / f"t1_proto_{proto}__{mname}.json"
            if m_ckpt.is_file():
                cached_m = json.loads(m_ckpt.read_text(encoding="utf-8"))
                proto_out[mname] = cached_m["summary"]
                blk_unit[mname] = cached_m["blk_unit"]
                print(f"  [{proto}] reused {mname}", flush=True)
                continue
            blk_unit[mname] = {}
            jobs = [(bid, preds[f"det__{mname}__{bid}"], preds[f"ref__{bid}"], proto) for bid in block_ids]
            for bid, tm in pool.map(_worker_transport_eval, jobs):
                blk_unit[mname][bid] = {**img_m["deterministic"][mname][bid], **tm}
            proto_out[mname] = {
                "summary_8_blocks": {
                    k: summarize_array([blk_unit[mname][b][k] for b in block_ids]) for k in (*IMG_KEYS, *PHYS_KEYS)
                },
                "percolation_failures_all_axes": int(
                    sum(1 for b in block_ids if blk_unit[mname][b]["percolates_all_axes_pred"] < 0.5)
                ),
                "per_block": {b: {k: round(float(blk_unit[mname][b][k]), 5) for k in (*IMG_KEYS, *PHYS_KEYS)} for b in block_ids},
            }
            m_ckpt.write_text(json.dumps({"summary": proto_out[mname], "blk_unit": blk_unit[mname]}, indent=2), encoding="utf-8")
            print(f"  [{proto}] saved {mname}", flush=True)

        for reg in REGIMES:
            if allowed is not None and reg not in allowed:
                continue
            m_ckpt = ckpt_dir / f"t1_proto_{proto}__{reg}.json"
            if m_ckpt.is_file():
                cached_m = json.loads(m_ckpt.read_text(encoding="utf-8"))
                proto_out[reg] = cached_m["summary"]
                blk_unit[reg] = cached_m["blk_unit"]
                print(f"  [{proto}] reused {reg}", flush=True)
                continue
            blk_unit[reg] = {}
            pooled_records: List[Dict[str, float]] = []
            per_seed_means: Dict[str, List[float]] = {k: [] for k in (*IMG_KEYS, *PHYS_KEYS)}
            perc_fail_all = 0
            perc_fail_any = 0
            tau_outlier_gt1 = 0
            tau_outliers: List[Dict[str, Any]] = []

            jobs_reg = [
                (f"{bid}__{int(sd)}", preds[f"neu__{reg}__{int(sd)}__{bid}"], preds[f"ref__{bid}"], proto)
                for bid in block_ids
                for sd in seeds
            ]
            tm_by_tag = dict(pool.map(_worker_transport_eval, jobs_reg))

            for bid in block_ids:
                sd_list = []
                for sd in seeds:
                    tm = tm_by_tag[f"{bid}__{int(sd)}"]
                    merged = {**img_m["neural"][reg][str(sd)][bid], **tm}
                    sd_list.append(merged)
                    pooled_records.append(merged)
                    if tm["percolates_all_axes_pred"] < 0.5:
                        perc_fail_all += 1
                    if tm["percolates_any_axis_pred"] < 0.5:
                        perc_fail_any += 1
                    if tm["tortuosity_rel_err"] > 1.0:
                        tau_outlier_gt1 += 1
                        tau_outliers.append(
                            {
                                "block": bid,
                                "seed": int(sd),
                                "porosity_pred": round(tm["porosity_pred"], 4),
                                "tortuosity_pred": round(tm["tortuosity_mean_pred"], 3)
                                if np.isfinite(tm["tortuosity_mean_pred"])
                                else "inf",
                                "tortuosity_ref": round(tm["tortuosity_mean_ref"], 3),
                                "tortuosity_rel_err": round(tm["tortuosity_rel_err"], 4),
                                "percolates_all_axes": bool(tm["percolates_all_axes_pred"] > 0.5),
                            }
                        )
                blk_unit[reg][bid] = {
                    k: float(np.mean([r[k] for r in sd_list if np.isfinite(r[k])]))
                    if any(np.isfinite(r[k]) for r in sd_list)
                    else float("nan")
                    for k in (*IMG_KEYS, *PHYS_KEYS)
                }

            for sd_idx in range(len(seeds)):
                sd_recs = pooled_records[sd_idx :: len(seeds)]
                for k in (*IMG_KEYS, *PHYS_KEYS):
                    fvals = [r[k] for r in sd_recs if np.isfinite(r[k])]
                    if fvals:
                        per_seed_means[k].append(float(np.mean(fvals)))

            proto_out[reg] = {
                "summary_pooled_24_evals": {k: summarize_array([r[k] for r in pooled_records]) for k in (*IMG_KEYS, *PHYS_KEYS)},
                "summary_block_unit_8_blocks": {
                    k: summarize_array([blk_unit[reg][b][k] for b in block_ids]) for k in (*IMG_KEYS, *PHYS_KEYS)
                },
                "seed_mean_std": {k: round(float(np.std(v)), 5) for k, v in per_seed_means.items() if len(v) > 1},
                "percolation_failures_all_axes_of_24": perc_fail_all,
                "percolation_failures_any_axis_of_24": perc_fail_any,
                "tortuosity_rel_err_gt_100pct_count_of_24": tau_outlier_gt1,
                "tortuosity_outliers": tau_outliers,
                "per_block_seed_avg": {
                    b: {k: round(float(blk_unit[reg][b][k]), 5) for k in (*IMG_KEYS, *PHYS_KEYS)} for b in block_ids
                },
            }
            m_ckpt.write_text(json.dumps({"summary": proto_out[reg], "blk_unit": blk_unit[reg]}, indent=2), encoding="utf-8")
            print(f"  [{proto}] saved {reg}", flush=True)

    if allowed is None:
        out_p.write_text(json.dumps({"summary": proto_out, "blk_unit": blk_unit}, indent=2), encoding="utf-8")
        print(f"[Stage 1 T1 Proto] Wrote {out_p}", flush=True)



def run_t2_leakage_wallmask_and_cutoff_audit(
    xrdct_dir: Path,
    diad_xct_h5: Path,
    neural_weights_dir: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    """Execute Stage 1 Items 7 & 8 on Task T2."""
    print("[Stage 1 T2] Running 0.54 um pore-leakage reference, wall-masked Guided Filter & cutoff sweep ...", flush=True)
    na_spec = load_ascii_xrd(xrdct_dir / "13Xhighres_2-Theta_Omega.asc")
    zn_spec = load_ascii_xrd(xrdct_dir / "Zn13Xhighres_2-Theta_Omega.asc")
    cap_spec = load_ascii_xrd(xrdct_dir / "empty_cap_2-Theta_Omega.asc")

    recs_25 = {
        s25: reconstruct_calibrated_slice(
            xrdct_dir / f"k11-{s25}-diffraction-DiffInt_Mask_Azz_Txt.nxs", s25, na_spec, zn_spec, cap_spec, 0.0
        )
        for s25, _, _ in PAIRED_25_TO_50
    }
    recs_50 = {
        s50: reconstruct_calibrated_slice(
            xrdct_dir / f"k11-{s50}-diffraction-DiffInt_Mask_Azz_Txt_50um.nxs", s50, na_spec, zn_spec, cap_spec, 47.5
        )
        for _, s50, _ in PAIRED_25_TO_50
    }
    per_slice_frc_sb = {s25: float(recs_25[s25]["zn_frc_sb0p5"]) for s25, _, _ in PAIRED_25_TO_50}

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

    guides_25: Dict[int, np.ndarray] = {}
    hr_xct_slices: Dict[int, np.ndarray] = {}
    for s25, s50, z_idx in PAIRED_25_TO_50:
        z_exp_vox = (965.0 - 50.0 * z_idx) / eff_um
        z_rng = (max(0, int(z_exp_vox - 22)), min(blurred_xct.shape[0], int(z_exp_vox + 22)))
        tot50_up = resample_50um_to_25um_physical_fov(
            np.clip(recs_50[s50]["zn"], 0.0, None) + np.clip(recs_50[s50]["na"], 0.0, None), order=1
        )
        aln = align_xrdct_slice_to_diad_xct(
            tot50_up, blurred_xct, xct_voxel_um=eff_um, xrd_pixel_um=25.0, z_search_range=z_rng, test_both_chiralities=True
        )
        iz_g = int(np.clip(round(aln.best_z_center_vox), 0, blurred_xct.shape[0] - 1))
        sl_g = np.fliplr(blurred_xct[iz_g]) if aln.flip_x else blurred_xct[iz_g]
        guides_25[s25] = _warp_2d_similarity(
            sl_g, aln.shift_yx_xrd_px[0], aln.shift_yx_xrd_px[1], aln.rotation_deg, aln.scale
        )
        hr_xct_slices[s25] = np.fliplr(xct_sub[iz_g]) if aln.flip_x else xct_sub[iz_g]

    def _guided_filter_fov_aligned(
        c50_zn: np.ndarray, c50_na: np.ndarray, g25: np.ndarray, mask_wall: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.ndimage import uniform_filter

        p_zn = resample_50um_to_25um_physical_fov(c50_zn, order=1).astype(np.float64)
        p_na = resample_50um_to_25um_physical_fov(c50_na, order=1).astype(np.float64)
        if mask_wall:
            gate = _extract_interior_zeolite_support_from_xct_and_50um(g25, (p_zn + p_na).astype(np.float32)).astype(np.float64)
            bg_air = float(np.percentile(g25, 10.0))
            guide = gate * g25.astype(np.float64) + (1.0 - gate) * bg_air
        else:
            gate = np.ones_like(p_zn, dtype=np.float64)
            guide = g25.astype(np.float64)

        win = 5
        eps = (0.02 * max(float(np.ptp(guide)), 1e-6)) ** 2 + 1e-10
        mean_i = uniform_filter(guide, size=win, mode="reflect")
        var_i = np.maximum(uniform_filter(guide * guide, size=win, mode="reflect") - mean_i * mean_i, 0.0)
        outs = []
        for p in (p_zn, p_na):
            mean_p = uniform_filter(p, size=win, mode="reflect")
            cov_ip = uniform_filter(guide * p, size=win, mode="reflect") - mean_i * mean_p
            a = cov_ip / (var_i + eps)
            b = mean_p - a * mean_i
            out = np.clip(uniform_filter(a, size=win, mode="reflect") * guide + uniform_filter(b, size=win, mode="reflect"), 0.0, None) * gate
            outs.append(out.astype(np.float32))
        return outs[0], outs[1]

    def _wall_masked_guided_filter(c50_zn: np.ndarray, c50_na: np.ndarray, g25: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tot50 = resample_50um_to_25um_physical_fov(c50_zn + c50_na, order=1)
        gate = _extract_interior_zeolite_support_from_xct_and_50um(g25, tot50)
        bg_air = float(np.percentile(g25, 10.0))
        g_clean = gate * g25 + (1.0 - gate) * bg_air
        uz = guided_filter_chemical_upsample(c50_zn, g_clean) * gate
        un = guided_filter_chemical_upsample(c50_na, g_clean) * gate
        return uz.astype(np.float32), un.astype(np.float32)

    def _score_25_and_hr(p_zn: np.ndarray, p_na: np.ndarray, s25: int, apply_hr_solid_gate: bool = False) -> Dict[str, float]:
        hr_sl = hr_xct_slices[s25]
        tau_hr = float(threshold_otsu(hr_sl.ravel()))
        hr_pore = (hr_sl < tau_hr).astype(np.uint8)
        hr_solid = (hr_sl >= tau_hr).astype(np.uint8)
        up_hr = lambda m25: F.interpolate(
            torch.from_numpy(m25[None, None].astype(np.float32)), size=hr_sl.shape, mode="bilinear", align_corners=False
        )[0, 0].numpy()
        hz_ungated = up_hr(p_zn)
        hn_ungated = up_hr(p_na)
        hz = hz_ungated * hr_solid.astype(np.float32) if apply_hr_solid_gate else hz_ungated
        hn = hn_ungated * hr_solid.astype(np.float32) if apply_hr_solid_gate else hn_ungated

        ref_b = {
            "zn": np.clip(recs_25[s25]["zn"], 0.0, None),
            "na": np.clip(recs_25[s25]["na"], 0.0, None),
            "zn_sigma2": recs_25[s25]["zn_sigma2"],
            "na_sigma2": recs_25[s25]["na_sigma2"],
            "hr_pore_mask": hr_pore,
            "hr_solid_mask": hr_solid,
        }
        pred_b = {"zn": p_zn, "na": p_na, "hr_zn": hz, "hr_na": hn}
        m043 = evaluate_bundles("t2", pred_b, ref_b, t2_cutoff_cyc_per_px=0.43, bootstrap_samples=0)["metrics"]
        m041 = evaluate_bundles("t2", pred_b, ref_b, t2_cutoff_cyc_per_px=0.41, bootstrap_samples=0)["metrics"]
        m_ps = evaluate_bundles("t2", pred_b, ref_b, t2_cutoff_cyc_per_px=per_slice_frc_sb[s25], bootstrap_samples=0)["metrics"]
        m_ungated = evaluate_bundles(
            "t2", {"zn": p_zn, "na": p_na, "hr_zn": hz_ungated, "hr_na": hn_ungated}, ref_b, t2_cutoff_cyc_per_px=0.43, bootstrap_samples=0
        )["metrics"]

        return {
            "rmse_k0p43": float(m043["mean_bandlimited_rmse"]),
            "rmse_k0p41": float(m041["mean_bandlimited_rmse"]),
            "rmse_per_slice_frc": float(m_ps["mean_bandlimited_rmse"]),
            "rmse_unfiltered": float(m043["mean_rmse"]),
            "chi2_k0p43": float(m043["mean_bandlimited_reduced_chi2"]),
            "chi2_k0p41": float(m041["mean_bandlimited_reduced_chi2"]),
            "reaction_front_err_um": float(m043["reaction_front_pos_err_um"]),
            "na_zn_corr_abs_err": float(m043["in_pellet_na_zn_corr_abs_err"]),
            "pore_leakage_25um_upsampled": float(m_ungated["pore_leakage_rel"]),
            "pore_leakage_hr_evaluated": float(m043["pore_leakage_rel"]),
        }

    confirmed_ids = [43322, 43323, 43325]
    all_ids = [43324, 43322, 43323, 43325]
    t2_methods_out: Dict[str, Any] = {}

    for mname, kind, order in [
        ("Nearest", "interp", 0),
        ("Bilinear", "interp", 1),
        ("Bicubic", "interp", 3),
        ("GuidedFilter_Unmasked", "gf_unmasked", -1),
        ("GuidedFilter_WallMasked", "gf_wallmasked", -1),
        ("GuidedFilter_FOVAligned_Unmasked", "gf_fov_unmasked", -1),
        ("GuidedFilter_FOVAligned_WallMasked", "gf_fov_wallmasked", -1),
    ]:
        per_fold: Dict[str, Dict[str, float]] = {}
        for test_s25, test_s50, _ in PAIRED_25_TO_50:
            num_f, den_f = 0.0, 0.0
            for tr_s25, tr_s50, _ in PAIRED_25_TO_50:
                if tr_s25 == test_s25:
                    continue
                z50 = np.clip(recs_50[tr_s50]["zn"], 0.0, None)
                n50 = np.clip(recs_50[tr_s50]["na"], 0.0, None)
                if kind == "interp":
                    uz = resample_50um_to_25um_physical_fov(z50, order=order)
                    un = resample_50um_to_25um_physical_fov(n50, order=order)
                elif kind == "gf_unmasked":
                    uz = guided_filter_chemical_upsample(z50, guides_25[tr_s25])
                    un = guided_filter_chemical_upsample(n50, guides_25[tr_s25])
                elif kind == "gf_wallmasked":
                    uz, un = _wall_masked_guided_filter(z50, n50, guides_25[tr_s25])
                elif kind == "gf_fov_unmasked":
                    uz, un = _guided_filter_fov_aligned(z50, n50, guides_25[tr_s25], mask_wall=False)
                else:
                    uz, un = _guided_filter_fov_aligned(z50, n50, guides_25[tr_s25], mask_wall=True)
                tot_25 = np.clip(recs_25[tr_s25]["zn"], 0.0, None) + np.clip(recs_25[tr_s25]["na"], 0.0, None)
                tot_50 = uz + un
                num_f += float(np.sum(tot_25 * tot_50))
                den_f += float(np.sum(tot_50 * tot_50))
            alpha = num_f / max(den_f, 1e-12)
            tz50 = np.clip(recs_50[test_s50]["zn"], 0.0, None)
            tn50 = np.clip(recs_50[test_s50]["na"], 0.0, None)
            if kind == "interp":
                pz = resample_50um_to_25um_physical_fov(tz50, order=order) * alpha
                pn = resample_50um_to_25um_physical_fov(tn50, order=order) * alpha
            elif kind == "gf_unmasked":
                pz = guided_filter_chemical_upsample(tz50, guides_25[test_s25]) * alpha
                pn = guided_filter_chemical_upsample(tn50, guides_25[test_s25]) * alpha
            elif kind == "gf_wallmasked":
                uz, un = _wall_masked_guided_filter(tz50, tn50, guides_25[test_s25])
                pz, pn = uz * alpha, un * alpha
            elif kind == "gf_fov_unmasked":
                uz, un = _guided_filter_fov_aligned(tz50, tn50, guides_25[test_s25], mask_wall=False)
                pz, pn = uz * alpha, un * alpha
            else:
                uz, un = _guided_filter_fov_aligned(tz50, tn50, guides_25[test_s25], mask_wall=True)
                pz, pn = uz * alpha, un * alpha
            per_fold[str(test_s25)] = _score_25_and_hr(pz, pn, test_s25, apply_hr_solid_gate=False)

        mkeys = list(next(iter(per_fold.values())).keys())
        t2_methods_out[mname] = {
            "per_fold": {k: {mk: round(mv, 5) for mk, mv in v.items()} for k, v in per_fold.items()},
            "mean_3_struct": {mk: round(float(np.mean([per_fold[str(s)][mk] for s in confirmed_ids])), 4) for mk in mkeys},
            "std_3_struct": {mk: round(float(np.std([per_fold[str(s)][mk] for s in confirmed_ids])), 4) for mk in mkeys},
            "mean_all_4": {mk: round(float(np.mean([per_fold[str(s)][mk] for s in all_ids])), 4) for mk in mkeys},
            "std_all_4": {mk: round(float(np.std([per_fold[str(s)][mk] for s in all_ids])), 4) for mk in mkeys},
        }

    for model_name, use_gate in (("CrossModalCNN_Unmasked", False), ("XFUSE_Lite_Gated", True)):
        per_seed_fold: Dict[str, Dict[str, Dict[str, float]]] = {}
        for sd in seeds:
            per_seed_fold[str(sd)] = {}
            for fold_idx, (test_s25, test_s50, _) in enumerate(PAIRED_25_TO_50):
                ckpt = torch.load(
                    neural_weights_dir / f"t2_{model_name}_fold{fold_idx}_{test_s25}_seed{int(sd)}.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                alpha = float(ckpt["alpha_fold"])
                net = _CrossModalFusionNet(use_wall_gate=use_gate, hidden=24)
                net.load_state_dict(ckpt["state_dict"])
                net.eval()

                tb_zn = np.clip(resample_50um_to_25um_physical_fov(np.clip(recs_50[test_s50]["zn"], 0.0, None), order=3) * alpha, 0.0, None)
                tb_na = np.clip(resample_50um_to_25um_physical_fov(np.clip(recs_50[test_s50]["na"], 0.0, None), order=3) * alpha, 0.0, None)
                txf = _prepare_xct_features_25um(guides_25[test_s25])
                twg = _extract_interior_zeolite_support_from_xct_and_50um(guides_25[test_s25], tb_zn + tb_na)[None]
                with torch.no_grad():
                    pred_te = net(
                        torch.from_numpy(np.stack([tb_zn, tb_na], axis=0).astype(np.float32))[None],
                        torch.from_numpy(txf.astype(np.float32))[None],
                        torch.from_numpy(twg.astype(np.float32))[None] if use_gate else None,
                    )[0].cpu().numpy()
                per_seed_fold[str(sd)][str(test_s25)] = _score_25_and_hr(
                    pred_te[0], pred_te[1], test_s25, apply_hr_solid_gate=use_gate
                )

        mkeys = list(next(iter(per_seed_fold[str(seeds[0])].values())).keys())
        fold_seed_avg = {
            str(s): {mk: float(np.mean([per_seed_fold[str(sd)][str(s)][mk] for sd in seeds])) for mk in mkeys}
            for s in all_ids
        }
        pooled_3 = {mk: [per_seed_fold[str(sd)][str(s)][mk] for sd in seeds for s in confirmed_ids] for mk in mkeys}
        pooled_4 = {mk: [per_seed_fold[str(sd)][str(s)][mk] for sd in seeds for s in all_ids] for mk in mkeys}
        t2_methods_out[model_name] = {
            "per_fold_seed_avg": {k: {mk: round(mv, 5) for mk, mv in v.items()} for k, v in fold_seed_avg.items()},
            "mean_3_struct": {mk: round(float(np.mean(pooled_3[mk])), 4) for mk in mkeys},
            "std_3_struct": {mk: round(float(np.std(pooled_3[mk])), 4) for mk in mkeys},
            "mean_all_4": {mk: round(float(np.mean(pooled_4[mk])), 4) for mk in mkeys},
            "std_all_4": {mk: round(float(np.std(pooled_4[mk])), 4) for mk in mkeys},
        }

    bic_3_sorted = sorted(confirmed_ids, key=lambda s: t2_methods_out["Bicubic"]["per_fold"][str(s)]["rmse_k0p41"])
    return {
        "per_slice_frc_sb0p5_cyc_per_px": per_slice_frc_sb,
        "median_structured_fold_by_bicubic_rmse": int(bic_3_sorted[len(bic_3_sorted) // 2]),
        "structured_folds_sorted_by_bicubic_rmse": bic_3_sorted,
        "methods": t2_methods_out,
    }


def run_t3_dof_and_threshold_audit(
    t3_out_dir: Path,
    i13_h5: Path,
    diad_h5: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> Dict[str, Any]:
    """Execute Stage 1 Item 9: verify 6-DOF Euler3DTransform, run true 3-DOF translation-only, and check porosity-matched transport."""
    import SimpleITK as sitk

    from baselines.run_t3_registration_suite import (
        _calibrate_linear_beer_lambert,
        _compute_pellet_transport_bbox,
    )
    from registration.cross_beamline_audit import auto_segment_fiducial_and_pellet_masks
    from registration.i13_ladder import resample_moving_to_fixed_zyx

    print("[Stage 1 T3] Verifying 6-DOF rigid code, running true 3-DOF translation baseline & porosity-matched check ...", flush=True)
    ref_npz = dict(np.load(t3_out_dir / "t3_stage0c_reference.npz"))
    ref_crop = np.asarray(ref_npz["pred"], dtype=np.float32)
    vox_t3 = float(ref_npz["_calibrated_voxel_size_um"])

    diad_zyx, _, _ = read_savu_or_zyx_slab(diad_h5, z_stride=1, yx_stride=1)
    i13_zyx, _, _ = read_savu_or_zyx_slab(i13_h5, z_stride=1, yx_stride=1)
    diad_sp, i13_sp = (3.24, 3.24, 3.24), (3.25, 3.25, 3.25)

    _, pellet_mask = auto_segment_fiducial_and_pellet_masks(diad_zyx, voxel_um=diad_sp[0])
    transport_slices = _compute_pellet_transport_bbox(diad_zyx.shape, pellet_mask, max_side=ref_crop.shape[0])
    mov_matched = _calibrate_linear_beer_lambert(i13_zyx, diad_zyx)

    fix_img = numpy_zyx_to_sitk(diad_zyx, diad_sp, (0.0, 0.0, 0.0))
    mov_img = numpy_zyx_to_sitk(mov_matched, i13_sp, (0.0, 0.0, 0.0))
    mask_u8 = sitk.Cast(numpy_zyx_to_sitk(pellet_mask.astype(np.float32), diad_sp, (0.0, 0.0, 0.0)) > 0.5, sitk.sitkUInt8)

    trans_3dof_runs = []
    fid_pts = np.asarray(ref_npz["fiducial_points_xyz_um"], dtype=np.float64)
    oct_pts = np.asarray(ref_npz["pellet_octants_xyz_um"], dtype=np.float64)

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        init_c = sitk.CenteredTransformInitializer(
            fix_img, mov_img, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
        )
        p0 = np.array(init_c.TransformPoint((0.0, 0.0, 0.0)))
        jitter = rng.normal(0.0, 12.0, size=3)
        t3_tx = sitk.TranslationTransform(3, [float(p0[0] + jitter[0]), float(p0[1] + jitter[1]), float(p0[2] + jitter[2])])

        reg_m = sitk.ImageRegistrationMethod()
        reg_m.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        reg_m.SetMetricFixedMask(mask_u8)
        reg_m.SetMetricSamplingStrategy(reg_m.RANDOM)
        reg_m.SetMetricSamplingPercentage(0.20, int(sd))
        reg_m.SetInterpolator(sitk.sitkLinear)
        reg_m.SetOptimizerAsRegularStepGradientDescent(learningRate=8.0, minStep=0.05, numberOfIterations=90)
        reg_m.SetShrinkFactorsPerLevel([2, 1])
        reg_m.SetSmoothingSigmasPerLevel([1.0, 0.0])
        reg_m.SetInitialTransform(t3_tx, inPlace=True)
        reg_m.Execute(fix_img, mov_img)

        off_xyz = np.array(t3_tx.GetOffset(), dtype=np.float64)
        sim_tx = SimilarityTransform3D(
            matrix_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_xyz_um=(float(off_xyz[0]), float(off_xyz[1]), float(off_xyz[2])),
            center_xyz_um=(0.0, 0.0, 0.0),
            scale=1.0,
            versor_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        aligned = resample_moving_to_fixed_zyx(mov_matched, i13_sp, diad_zyx.shape, diad_sp, sim_tx)
        pred_crop = np.asarray(aligned[transport_slices], dtype=np.float32).copy()
        pred_b = {
            "mapped_fiducials_xyz_um": sim_tx.transform_points_xyz_um(fid_pts),
            "mapped_octants_xyz_um": sim_tx.transform_points_xyz_um(oct_pts),
            "scale": 1.0,
            "pred": pred_crop,
        }
        ev_fix = evaluate_bundles("t3", pred_b, ref_npz, voxel_size_um=vox_t3, bootstrap_samples=0)["metrics"]
        tm_pm = compute_transport_discrepancy(
            pred_crop, ref_crop, inputs_are_grayscale=True, voxel_size_um=vox_t3, threshold_mode="porosity_matched"
        )
        trans_3dof_runs.append(
            {
                **{k: float(ev_fix[k]) for k in ("fiducial_tre_mean_um", "octant_residual_drift_mean_um", "scale_rel_err_pct", "pore_iou", "porosity_abs_err", "d_eff_rel_err", "tortuosity_rel_err", "ssa_rel_err")},
                "pm_pore_iou": float(tm_pm["pore_iou"]),
                "pm_d_eff_rel_err": float(tm_pm["d_eff_rel_err"]),
                "pm_tortuosity_rel_err": float(tm_pm["tortuosity_rel_err"]),
                "pm_ssa_rel_err": float(tm_pm["ssa_rel_err"]),
            }
        )

    dir_prefix = {
        "nominal_header": ("t3_nominal_header", ["single"]),
        "6dof_rigid_nmi_was_labelled_3dof": ("t3_3dof_rigid_nmi", ["seed42", "seed137", "seed2026"]),
        "7dof_similarity_nmi": ("t3_7dof_similarity_nmi", ["seed42", "seed137", "seed2026"]),
        "demons_deformable": ("t3_demons_deformable", ["seed42", "seed137", "seed2026"]),
        "voxelmorph_lite": ("t3_voxelmorph_lite", ["seed42", "seed137", "seed2026"]),
    }
    methods_summary: Dict[str, Any] = {
        "3dof_translation_only_nmi": {
            "dof": 3,
            "transform_type": "sitk.TranslationTransform(3) (no rotation, fails 208.9 deg mount rotation)",
            "mean": {k: round(float(np.mean([r[k] for r in trans_3dof_runs])), 4) for k in trans_3dof_runs[0]},
            "std": {k: round(float(np.std([r[k] for r in trans_3dof_runs])), 4) for k in trans_3dof_runs[0]},
        }
    }
    for mkey, (pref, rtags) in dir_prefix.items():
        runs_m = []
        for rt in rtags:
            sub_npz = dict(np.load(t3_out_dir / f"{pref}_{rt}" / "pred_t3.npz"))
            p_crop = np.asarray(sub_npz["pred"], dtype=np.float32)
            ev_fix = evaluate_bundles("t3", sub_npz, ref_npz, voxel_size_um=vox_t3, bootstrap_samples=0)["metrics"]
            tm_pm = compute_transport_discrepancy(
                p_crop, ref_crop, inputs_are_grayscale=True, voxel_size_um=vox_t3, threshold_mode="porosity_matched"
            )
            runs_m.append(
                {
                    **{k: float(ev_fix[k]) for k in ("fiducial_tre_mean_um", "octant_residual_drift_mean_um", "scale_rel_err_pct", "pore_iou", "porosity_abs_err", "d_eff_rel_err", "tortuosity_rel_err", "ssa_rel_err")},
                    "pm_pore_iou": float(tm_pm["pore_iou"]),
                    "pm_d_eff_rel_err": float(tm_pm["d_eff_rel_err"]),
                    "pm_tortuosity_rel_err": float(tm_pm["tortuosity_rel_err"]),
                    "pm_ssa_rel_err": float(tm_pm["ssa_rel_err"]),
                }
            )
        methods_summary[mkey] = {
            "num_runs": len(runs_m),
            "mean": {k: round(float(np.mean([r[k] for r in runs_m])), 4) for k in runs_m[0]},
            "std": {k: round(float(np.std([r[k] for r in runs_m])), 4) for k in runs_m[0]},
        }

    return {
        "code_audit_finding": (
            "`3dof_rigid_nmi` in `baselines/run_t3_registration_suite.py:552` calls `register_3d_similarity(..., allow_scale=False)`, "
            "which instantiates `sitk.Euler3DTransform()` (`registration/i13_ladder.py:309`) with 3 Euler rotation angles + 3 translations = 6-DOF rigid. "
            "Relabelled to `6-DOF Rigid (NMI)`; true `3-DOF Translation-Only` (`sitk.TranslationTransform(3)`) also executed above."
        ),
        "reference_bias_note": (
            "OpenImpala physical metrics in T3 compare against the Stage 0C 7-DOF similarity pellet-aligned I13-2 volume, "
            "which is itself a rigid/similarity transformation of I13-2. Consequently, lower transport differences for "
            "6-DOF/7-DOF vs. non-rigid warps reflect both throat preservation and structural proximity to the 7-DOF reference."
        ),
        "methods": methods_summary,
    }


def assemble_all_stage1_fast(ckpt_dir: Path, out_json: Path) -> None:
    """Assemble cached T1 protocols + paired stats + contrast correlations + T2 + T3 into `out_json`."""
    meta = json.loads((ckpt_dir / "t1_meta_and_img.json").read_text(encoding="utf-8"))
    block_ids: List[str] = meta["block_ids"]
    block_meta = meta["block_meta"]

    protocol_summaries: Dict[str, Any] = {}
    per_block_seed_avg_by_proto: Dict[str, Any] = {}
    for proto in ("fixed", "porosity_matched", "per_volume_otsu"):
        d_p = json.loads((ckpt_dir / f"t1_proto_{proto}.json").read_text(encoding="utf-8"))
        protocol_summaries[proto] = d_p["summary"]
        per_block_seed_avg_by_proto[proto] = d_p["blk_unit"]

    paired_metrics = (
        "ssim",
        "pore_iou",
        "d_eff_rel_err",
        "d_eff_signed_rel_err",
        "ssa_rel_err",
        "ssa_signed_rel_err",
        "porosity_abs_err",
        "porosity_signed_err",
    )
    comparison_pairs = [
        ("real_paired", "synthetic_clean"),
        ("real_paired", "synthetic_noisy"),
        ("real_paired", "synthetic_jittered"),
        ("synthetic_noisy", "synthetic_clean"),
        ("synthetic_jittered", "synthetic_noisy"),
        ("synthetic_jittered", "synthetic_clean"),
        ("synthetic_clean", "Tricubic-3D"),
        ("synthetic_noisy", "Tricubic-3D"),
        ("synthetic_jittered", "Tricubic-3D"),
        ("real_paired", "Tricubic-3D"),
    ]
    paired_stats: Dict[str, Any] = {}
    for proto in ("fixed", "porosity_matched", "per_volume_otsu"):
        paired_stats[proto] = {}
        b_unit = per_block_seed_avg_by_proto[proto]
        for m_a, m_b in comparison_pairs:
            pkey = f"{m_a}_minus_{m_b}"
            paired_stats[proto][pkey] = {}
            for mk in paired_metrics:
                diffs = [b_unit[m_a][bid][mk] - b_unit[m_b][bid][mk] for bid in block_ids]
                paired_stats[proto][pkey][mk] = {
                    **paired_bootstrap_ci(diffs, n_boot=10000, seed=2026),
                    **exact_binomial_sign_test_two_sided(diffs),
                }

    train_solid_mu = 0.5 * (
        block_meta["train_z1_lower"]["solid_mean_attenuation"] + block_meta["train_z1_upper"]["solid_mean_attenuation"]
    )
    train_whole_mu = 0.5 * (
        block_meta["train_z1_lower"]["mean_attenuation"] + block_meta["train_z1_upper"]["mean_attenuation"]
    )
    solid_shifts = [block_meta[b]["solid_mean_attenuation"] - train_solid_mu for b in block_ids]
    whole_mus = [block_meta[b]["mean_attenuation"] for b in block_ids]

    contrast_correlations: Dict[str, Any] = {
        "train_mean_attenuation": round(float(train_whole_mu), 7),
        "train_solid_mean_attenuation": round(float(train_solid_mu), 7),
        "val_solid_mean_attenuation": block_meta["val_core"]["solid_mean_attenuation"],
        "test_blocks_solid_mean_range": [
            round(float(min(block_meta[b]["solid_mean_attenuation"] for b in block_ids)), 7),
            round(float(max(block_meta[b]["solid_mean_attenuation"] for b in block_ids)), 7),
        ],
        "per_regime_correlations_vs_solid_attenuation_shift": {},
    }
    for reg in ("Tricubic-3D", *REGIMES):
        contrast_correlations["per_regime_correlations_vs_solid_attenuation_shift"][reg] = {}
        for mk in ("porosity_signed_err", "porosity_abs_err", "d_eff_rel_err", "ssim"):
            ys = [per_block_seed_avg_by_proto["fixed"][reg][b][mk] for b in block_ids]
            pr, pp = pearsonr(solid_shifts, ys)
            sr, sp = spearmanr(solid_shifts, ys)
            pr_w, _ = pearsonr(whole_mus, ys)
            contrast_correlations["per_regime_correlations_vs_solid_attenuation_shift"][reg][mk] = {
                "pearson_r_solid_shift": round(float(pr), 4),
                "pearson_p": round(float(pp), 4),
                "spearman_rho_solid_shift": round(float(sr), 4),
                "spearman_p": round(float(sp), 4),
                "pearson_r_whole_mean": round(float(pr_w), 4),
            }

    t2_d = json.loads((ckpt_dir / "t2_audit.json").read_text(encoding="utf-8"))
    t3_d = json.loads((ckpt_dir / "t3_audit.json").read_text(encoding="utf-8"))
    hw_audit = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": int(torch.multiprocessing.cpu_count()),
        "openlsrx_installed": importlib.util.find_spec("openlsrx") is not None,
        "item6_stronger_backbone_note": (
            "No GPU is present on this 2-vCPU VM (`torch.cuda.is_available() == False`) and `openlsrx` (`swinir_25d_l1`) "
            "is not installed/mounted; full 36-run SwinIR/OpenLSR-X training remains GPU-only via `scripts/slurm/02_t1_headline_array.sh`."
        ),
    }

    payload = {
        "hardware_and_item6_audit": hw_audit,
        "t1_segmentation_signed_paired_and_contrast": {
            "block_contrast_metadata": block_meta,
            "contrast_shift_correlations": contrast_correlations,
            "segmentation_protocols": protocol_summaries,
            "paired_block_statistics_N8": paired_stats,
        },
        "t2_leakage_wallmask_and_cutoffs": t2_d,
        "t3_dof_and_porosity_matched": t3_d,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Stage 1 Assemble] Wrote {out_json}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 modular audits.")
    parser.add_argument("--section", choices=["t2_t3", "t1_preds", "t1_proto", "assemble"], required=True)
    parser.add_argument("--proto", choices=["fixed", "porosity_matched", "per_volume_otsu"], default="fixed")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/zenodo_streamed"))
    parser.add_argument("--t1-dir", type=Path, default=Path("outputs/t1_neural_baselines"))
    parser.add_argument("--t2-weights-dir", type=Path, default=Path("outputs/xrdct_neural_baselines/weights"))
    parser.add_argument("--t3-dir", type=Path, default=Path("outputs/t3_registration_baselines"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("outputs/stage1_fast_ckpts"))
    parser.add_argument("--out-json", type=Path, default=Path("paper/stage1_fast_audits_results.json"))
    args = parser.parse_args(argv)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.section == "t2_t3":
        t2_res = run_t2_leakage_wallmask_and_cutoff_audit(
            args.cache_dir / "xrdct", args.cache_dir / "k11-43334_stride6_float32.h5", args.t2_weights_dir
        )
        (args.ckpt_dir / "t2_audit.json").write_text(json.dumps(t2_res, indent=2), encoding="utf-8")
        t3_res = run_t3_dof_and_threshold_audit(
            args.t3_dir, args.cache_dir / "169067_stride2_capillary_float32.h5", args.cache_dir / "k11-43334_stride6_float32.h5"
        )
        (args.ckpt_dir / "t3_audit.json").write_text(json.dumps(t3_res, indent=2), encoding="utf-8")
    elif args.section == "t1_preds":
        build_and_cache_t1_predictions(args.cache_dir, args.t1_dir, args.ckpt_dir)
    elif args.section == "t1_proto":
        eval_t1_protocol(args.ckpt_dir, args.proto)
    elif args.section == "assemble":
        assemble_all_stage1_fast(args.ckpt_dir, args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
