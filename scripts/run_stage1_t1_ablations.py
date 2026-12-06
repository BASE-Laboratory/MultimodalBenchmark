"""Stage 1 Task T1 neural ablations: (Item 5) training-length convergence & (Item 4b) stratified axial split.

Matches `baselines/run_t1_neural_and_noisefloor.py` (`patch_size=32`, `batch_size=2`, identical Smooth-L1 +
3D log-FFT amplitude + mean-mass loss and central 64^3 validation L1 selection) so each ablation varies strictly
one factor (training horizon `90 / 300 / 600` steps in `--mode length`, or interleaved `base + mid + top` slabs
at `90` steps in `--mode stratified`). Saves checkpoints under `outputs/t1_stage1_ablations/` and writes the
assembled JSON to `paper/stage1_t1_ablations_results.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baselines.run_t1_neural_and_noisefloor import (
    CAL_VOX_66_UM,
    DEFAULT_SEEDS,
    NOM_VOX_66_UM,
    NOM_VOX_67_UM,
    ResNet3DSRLite,
    _build_training_pair_for_regime,
    _load_streamed_vol_and_origin_um,
    _normalize_pair_stats,
    _predict_resnet3d_sr,
    _resample_lr_to_hr_global,
)
from multimodal_benchmark.metrics.image import compute_image_sr_metrics
from multimodal_benchmark.metrics.transport import compute_transport_discrepancy
from registration.i13_ladder import SimilarityTransform3D
from scripts.run_stage1_fast_audits import (
    exact_binomial_sign_test_two_sided,
    paired_bootstrap_ci,
    preload_ref_transport_cache,
    summarize_array,
)

ALL_REGIMES: Tuple[str, ...] = ("synthetic_clean", "synthetic_noisy", "synthetic_jittered", "real_paired")


def _load_t1_volumes(cache_dir: Path, t1_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, np.ndarray, np.ndarray]]]:
    fast_npz = Path("outputs/t1_stage1_ablations/t1_vols_cache.npz")
    bnames_5 = ("train_z1_core", "val_core", "test_06_c", "test_09_c", "test_13_c")
    t_ids = ("test_10_q0", "test_10_q1", "test_10_q2", "test_10_q3", "test_10_q4", "test_06_c", "test_09_c", "test_13_c")
    if fast_npz.is_file():
        z = np.load(fast_npz)
        loaded = {b: {"hr": np.asarray(z[f"ld_hr_{b}"]), "tri": np.asarray(z[f"ld_tri_{b}"])} for b in bnames_5}
        test_blocks = [(bid, np.asarray(z[f"tb_hr_{bid}"]), np.asarray(z[f"tb_tri_{bid}"])) for bid in t_ids]
        return loaded, test_blocks

    sdir = cache_dir / "t1_multiblock_float32"
    tx_d = json.loads((t1_dir / "t1_frozen_train_7dof.json").read_text(encoding="utf-8"))
    global_tx = SimilarityTransform3D(
        matrix_3x3=tuple(tuple(float(v) for v in row) for row in tx_d["matrix_3x3"]),  # type: ignore[arg-type]
        translation_xyz_um=tuple(float(v) for v in tx_d["translation_xyz_um"]),  # type: ignore[arg-type]
        center_xyz_um=tuple(float(v) for v in tx_d["center_xyz_um"]),  # type: ignore[arg-type]
        scale=float(tx_d["scale"]),
        versor_xyzw=tuple(float(v) for v in tx_d["versor_xyzw"]) if tx_d.get("versor_xyzw") is not None else None,  # type: ignore[arg-type]
    )

    loaded = {}
    for bname in bnames_5:
        hr, ho = _load_streamed_vol_and_origin_um(sdir / f"{bname}_169066_hr.h5", NOM_VOX_66_UM)
        lr, lo = _load_streamed_vol_and_origin_um(sdir / f"{bname}_169067_lr.h5", NOM_VOX_67_UM)
        tri = _resample_lr_to_hr_global(lr, lo, hr.shape, ho, global_tx, interp="tricubic")
        loaded[bname] = {"hr": hr, "tri": tri}

    t10_hr, t10_ho = _load_streamed_vol_and_origin_um(
        cache_dir / "t1_fullres_test10" / "169066_test10_256cube_float32.h5", NOM_VOX_66_UM
    )
    t10_lr, t10_lo = _load_streamed_vol_and_origin_um(
        cache_dir / "t1_fullres_test10" / "169067_test10_160cube_float32.h5", NOM_VOX_67_UM
    )
    t10_tri = _resample_lr_to_hr_global(t10_lr, t10_lo, t10_hr.shape, t10_ho, global_tx, interp="tricubic")

    test_blocks = []
    for qi, (z0, y0, x0) in enumerate([(32, 32, 32), (32, 160, 160), (160, 32, 160), (160, 160, 32), (32, 32, 160)]):
        test_blocks.append(
            (
                f"test_10_q{qi}",
                t10_hr[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                t10_tri[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
            )
        )
    for bname in ("test_06_c", "test_09_c", "test_13_c"):
        test_blocks.append((bname, loaded[bname]["hr"], loaded[bname]["tri"]))

    fast_npz.parent.mkdir(parents=True, exist_ok=True)
    save_d = {}
    for b in bnames_5:
        save_d[f"ld_hr_{b}"] = loaded[b]["hr"]
        save_d[f"ld_tri_{b}"] = loaded[b]["tri"]
    for bid, hb, tb in test_blocks:
        save_d[f"tb_hr_{bid}"] = hb
        save_d[f"tb_tri_{bid}"] = tb
    np.savez(fast_npz, **save_d)
    return loaded, test_blocks


def _train_trajectory_with_milestones(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    val_pair: Tuple[np.ndarray, np.ndarray],
    seed: int,
    milestones: Sequence[int] = (300, 600),
    patch_size: int = 32,
    batch_size: int = 2,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], List[Dict[str, float]]]:
    """Train `ResNet3DSRLite` with exact baseline loss/hyperparameters up to `max(milestones)`."""
    import os

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    max_steps = int(max(milestones))
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    norm_train = []
    for x_in, y_tg in train_pairs:
        xn, yn, _, _ = _normalize_pair_stats(x_in, y_tg)
        assert yn is not None
        norm_train.append((xn, yn))

    vx_n, vy_n, _, _ = _normalize_pair_stats(val_pair[0], val_pair[1])
    assert vy_n is not None
    csz = min(64, vx_n.shape[0], vx_n.shape[1], vx_n.shape[2])
    vz0, vy0, vx0 = (vx_n.shape[0] - csz) // 2, (vx_n.shape[1] - csz) // 2, (vx_n.shape[2] - csz) // 2
    val_x_t = torch.from_numpy(vx_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz])[None, None]
    val_y_t = torch.from_numpy(vy_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz])[None, None]

    model = ResNet3DSRLite(channels=16, num_blocks=4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=2e-4)

    best_val_l1 = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    milestone_states: Dict[int, Dict[str, torch.Tensor]] = {}
    val_curve: List[Dict[str, float]] = []

    ps = int(patch_size)
    ms_set = set(int(m) for m in milestones)
    val_every = 30 if max_steps <= 120 else 60
    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        bx, by = [], []
        for _ in range(int(batch_size)):
            p_idx = int(rng.integers(0, len(norm_train)))
            xv, yv = norm_train[p_idx]
            z0 = int(rng.integers(0, xv.shape[0] - ps + 1))
            y0 = int(rng.integers(0, xv.shape[1] - ps + 1))
            x0 = int(rng.integers(0, xv.shape[2] - ps + 1))
            xp = xv[z0 : z0 + ps, y0 : y0 + ps, x0 : x0 + ps].copy()
            yp = yv[z0 : z0 + ps, y0 : y0 + ps, x0 : x0 + ps].copy()
            for ax in (0, 1, 2):
                if rng.random() < 0.5:
                    xp = np.flip(xp, axis=ax).copy()
                    yp = np.flip(yp, axis=ax).copy()
            bx.append(xp[None])
            by.append(yp[None])

        tx = torch.from_numpy(np.stack(bx, axis=0))
        ty = torch.from_numpy(np.stack(by, axis=0))
        pred = model(tx)
        l_pix = F.smooth_l1_loss(pred, ty, beta=0.1)
        f_pred = torch.fft.rfftn(pred, dim=(-3, -2, -1)).abs()
        f_tgt = torch.fft.rfftn(ty, dim=(-3, -2, -1)).abs()
        l_fft = F.l1_loss(torch.log1p(f_pred), torch.log1p(f_tgt))
        l_mass = (pred.mean(dim=(-3, -2, -1)) - ty.mean(dim=(-3, -2, -1))).abs().mean()
        loss = l_pix + 0.05 * l_fft + 0.20 * l_mass
        loss.backward()
        opt.step()
        sched.step()

        if step % val_every == 0 or step in ms_set:
            model.eval()
            with torch.no_grad():
                vp = model(val_x_t)
                vl1 = float(F.l1_loss(vp, val_y_t).item())
                vmse = float(F.mse_loss(vp, val_y_t).item())
                vpsnr = float(10.0 * np.log10(16.0 / max(vmse, 1e-10)))
            val_curve.append({"step": int(step), "val_l1": round(vl1, 5), "val_psnr_norm_db": round(vpsnr, 3)})
            if vl1 < best_val_l1:
                best_val_l1 = vl1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if step in ms_set:
                milestone_states[int(step)] = {k: v.clone() for k, v in best_state.items()}

    return milestone_states, val_curve


def _ablation_block_worker(job: Tuple[str, np.ndarray, np.ndarray]) -> Tuple[str, Dict[str, float], Dict[str, float]]:
    torch.set_num_threads(1)
    bid, pb, hr_b = job
    keep_img = ("psnr_db", "bandlimited_psnr_db", "ssim", "fsc_0p5_cyc_per_vox", "fsc_auc")
    keep_phys = (
        "pore_iou",
        "porosity_abs_err",
        "porosity_signed_err",
        "d_eff_rel_err",
        "d_eff_signed_rel_err",
        "tortuosity_rel_err",
        "ssa_rel_err",
        "ssa_signed_rel_err",
        "percolates_all_axes_pred",
    )
    im = compute_image_sr_metrics(pb, hr_b, voxel_size_um=CAL_VOX_66_UM)
    im_sub = {k: float(im[k]) for k in keep_img}
    tm_fix = compute_transport_discrepancy(pb, hr_b, inputs_are_grayscale=True, voxel_size_um=CAL_VOX_66_UM, threshold_mode="fixed")
    tm_pm = compute_transport_discrepancy(
        pb, hr_b, inputs_are_grayscale=True, voxel_size_um=CAL_VOX_66_UM, threshold_mode="porosity_matched"
    )
    return bid, {**im_sub, **{k: float(tm_fix[k]) for k in keep_phys}}, {**im_sub, **{k: float(tm_pm[k]) for k in keep_phys}}


def _eval_state_on_blocks(
    state_dict: Dict[str, torch.Tensor],
    blocks: Sequence[Tuple[str, np.ndarray, np.ndarray]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate a `ResNet3DSRLite` state_dict on `blocks` under both `fixed` and `porosity_matched` thresholding."""
    from concurrent.futures import ProcessPoolExecutor

    torch.set_num_threads(2)
    preload_ref_transport_cache({bid: hr_b for bid, hr_b, _ in blocks}, Path("outputs/stage1_fast_ckpts"))
    model = ResNet3DSRLite(channels=16, num_blocks=4)
    model.load_state_dict(state_dict)
    model.eval()
    jobs = [(bid, _predict_resnet3d_sr(model, tri_b), hr_b) for bid, hr_b, tri_b in blocks]
    out: Dict[str, Dict[str, Dict[str, float]]] = {"fixed": {}, "porosity_matched": {}}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for bid, d_fix, d_pm in pool.map(_ablation_block_worker, jobs):
            out["fixed"][bid] = d_fix
            out["porosity_matched"][bid] = d_pm
    return out


def _aggregate_regime_seed_dict(
    seed_to_proto_blk: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    block_ids: Sequence[str],
) -> Dict[str, Any]:
    seeds_str = sorted(seed_to_proto_blk.keys(), key=int)
    metrics_all = list(next(iter(seed_to_proto_blk[seeds_str[0]]["fixed"].values())).keys())
    agg: Dict[str, Any] = {}
    for proto in ("fixed", "porosity_matched"):
        blk_avg: Dict[str, Dict[str, float]] = {}
        for bid in block_ids:
            blk_avg[bid] = {
                mk: float(np.mean([seed_to_proto_blk[s][proto][bid][mk] for s in seeds_str if np.isfinite(seed_to_proto_blk[s][proto][bid][mk])]))
                for mk in metrics_all
            }
        agg[proto] = {
            "summary_block_unit": {mk: summarize_array([blk_avg[b][mk] for b in block_ids]) for mk in metrics_all},
            "per_block_seed_avg": {b: {mk: round(blk_avg[b][mk], 5) for mk in metrics_all} for b in block_ids},
        }
    return agg


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 T1 training-length & stratified-split ablations.")
    parser.add_argument("--mode", choices=["length", "stratified", "assemble"], required=True)
    parser.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--regimes", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/zenodo_streamed"))
    parser.add_argument("--t1-dir", type=Path, default=Path("outputs/t1_neural_baselines"))
    parser.add_argument("--ablation-dir", type=Path, default=Path("outputs/t1_stage1_ablations"))
    parser.add_argument("--stage1-fast-json", type=Path, default=Path("paper/stage1_fast_audits_results.json"))
    parser.add_argument("--out-json", type=Path, default=Path("paper/stage1_t1_ablations_results.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    args.ablation_dir.mkdir(parents=True, exist_ok=True)
    regs = tuple(args.regimes) if args.regimes else ALL_REGIMES
    run_seeds = tuple(args.seeds) if args.seeds else DEFAULT_SEEDS
    loaded, all_test_blocks = _load_t1_volumes(args.cache_dir, args.t1_dir)

    if args.mode == "length":
        for reg in regs:
            for sd in run_seeds:
                ckpt_f = args.ablation_dir / f"length_{reg}_seed{int(sd)}.json"
                w_pt = args.ablation_dir / f"weights_length_{reg}_seed{int(sd)}.pt"

                if args.phase in ("train", "both"):
                    if args.resume and w_pt.is_file():
                        print(f"[Length Train] Reusing {w_pt.name}", flush=True)
                    else:
                        print(f"[Length Train] Training {reg} seed={sd} for 300 & 600 steps (exact baseline loss, patch=32) ...", flush=True)
                        tr0 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][:64], loaded["train_z1_core"]["tri"][:64], reg, int(sd))
                        tr1 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][64:], loaded["train_z1_core"]["tri"][64:], reg, int(sd) + 1000)
                        val_p = _build_training_pair_for_regime(loaded["val_core"]["hr"], loaded["val_core"]["tri"], reg, int(sd) + 2000)
                        ms_states, v_curve = _train_trajectory_with_milestones(
                            [tr0, tr1], val_p, seed=int(sd), milestones=(300, 600), patch_size=32, batch_size=2
                        )
                        torch.save({"ms_states": ms_states, "val_curve": v_curve}, w_pt)
                        print(f"[Length Train] Saved {w_pt.name}", flush=True)

                if args.phase in ("eval", "both"):
                    if args.resume and ckpt_f.is_file():
                        print(f"[Length Eval] Reusing {ckpt_f.name}", flush=True)
                        continue
                    saved_w = torch.load(w_pt, map_location="cpu", weights_only=False)
                    ms_states, v_curve = saved_w["ms_states"], saved_w["val_curve"]

                    s300_f = args.ablation_dir / f"length_{reg}_seed{int(sd)}_s300.json"
                    if args.resume and s300_f.is_file():
                        ev_300 = json.loads(s300_f.read_text(encoding="utf-8"))
                    else:
                        ev_300 = _eval_state_on_blocks(ms_states[300], all_test_blocks)
                        s300_f.write_text(json.dumps(ev_300, indent=2), encoding="utf-8")
                        print(f"[Length Eval] Evaluated step=300 for {reg} seed={sd}", flush=True)

                    same_300_600 = all(torch.equal(ms_states[300][k], ms_states[600][k]) for k in ms_states[300])
                    if same_300_600:
                        print(f"[Length Eval] Validation best already converged by step 300 for {reg} seed={sd}; reusing eval", flush=True)
                        ev_600 = ev_300
                    else:
                        ev_600 = _eval_state_on_blocks(ms_states[600], all_test_blocks)
                        print(f"[Length Eval] Evaluated step=600 for {reg} seed={sd}", flush=True)

                    ckpt_f.write_text(
                        json.dumps({"val_curve": v_curve, "converged_by_300": same_300_600, "step_300": ev_300, "step_600": ev_600}, indent=2),
                        encoding="utf-8",
                    )
                    print(f"[Length Eval] Saved {ckpt_f.name}", flush=True)

    elif args.mode == "stratified":
        strat_test_blocks = [b for b in all_test_blocks if b[0] != "test_13_c"]
        for reg in regs:
            for sd in run_seeds:
                ckpt_f = args.ablation_dir / f"stratified_{reg}_seed{int(sd)}.json"
                w_pt = args.ablation_dir / f"weights_stratified_{reg}_seed{int(sd)}.pt"

                if args.phase in ("train", "both"):
                    if args.resume and w_pt.is_file():
                        print(f"[Stratified Train] Reusing {w_pt.name}", flush=True)
                    else:
                        print(f"[Stratified Train] Training {reg} seed={sd} (base + mid + top slabs, 90 steps, patch=32) ...", flush=True)
                        tr_base = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][:64], loaded["train_z1_core"]["tri"][:64], reg, int(sd))
                        tr_mid = _build_training_pair_for_regime(loaded["val_core"]["hr"][:64, :64, :64], loaded["val_core"]["tri"][:64, :64, :64], reg, int(sd) + 500)
                        tr_top = _build_training_pair_for_regime(loaded["test_13_c"]["hr"], loaded["test_13_c"]["tri"], reg, int(sd) + 1000)
                        val_s = _build_training_pair_for_regime(loaded["val_core"]["hr"][64:, 64:, 64:], loaded["val_core"]["tri"][64:, 64:, 64:], reg, int(sd) + 2000)
                        ms_states, v_curve = _train_trajectory_with_milestones(
                            [tr_base, tr_mid, tr_top], val_s, seed=int(sd), milestones=(90,), patch_size=32, batch_size=2
                        )
                        torch.save({"ms_states": ms_states, "val_curve": v_curve}, w_pt)
                        print(f"[Stratified Train] Saved {w_pt.name}", flush=True)

                if args.phase in ("eval", "both"):
                    if args.resume and ckpt_f.is_file():
                        print(f"[Stratified Eval] Reusing {ckpt_f.name}", flush=True)
                        continue
                    saved_w = torch.load(w_pt, map_location="cpu", weights_only=False)
                    ms_states, v_curve = saved_w["ms_states"], saved_w["val_curve"]
                    ev_strat = _eval_state_on_blocks(ms_states[90], strat_test_blocks)
                    ckpt_f.write_text(json.dumps({"val_curve": v_curve, "eval": ev_strat}, indent=2), encoding="utf-8")
                    print(f"[Stratified Eval] Saved {ckpt_f.name}", flush=True)

    elif args.mode == "assemble":
        fast_d = json.loads(args.stage1_fast_json.read_text(encoding="utf-8"))
        b_ids_8 = [b[0] for b in all_test_blocks]
        b_ids_7 = [b[0] for b in all_test_blocks if b[0] != "test_13_c"]

        length_summary: Dict[str, Any] = {"step_90": {}, "step_300": {}, "step_600": {}, "val_curves": {}, "converged_by_300": {}}
        for reg in ALL_REGIMES:
            length_summary["step_90"][reg] = {
                proto: {
                    "summary_block_unit": fast_d["t1_segmentation_signed_paired_and_contrast"]["segmentation_protocols"][proto][reg]["summary_block_unit_8_blocks"],
                    "per_block_seed_avg": fast_d["t1_segmentation_signed_paired_and_contrast"]["segmentation_protocols"][proto][reg]["per_block_seed_avg"],
                }
                for proto in ("fixed", "porosity_matched")
            }
            s300, s600, vcurves, conv_flags = {}, {}, {}, {}
            for sd in DEFAULT_SEEDS:
                d_sd = json.loads((args.ablation_dir / f"length_{reg}_seed{int(sd)}.json").read_text(encoding="utf-8"))
                s300[str(sd)] = d_sd["step_300"]
                s600[str(sd)] = d_sd["step_600"]
                vcurves[str(sd)] = d_sd["val_curve"]
                conv_flags[str(sd)] = bool(d_sd.get("converged_by_300", False))
            length_summary["step_300"][reg] = _aggregate_regime_seed_dict(s300, b_ids_8)
            length_summary["step_600"][reg] = _aggregate_regime_seed_dict(s600, b_ids_8)
            length_summary["val_curves"][reg] = vcurves
            length_summary["converged_by_300"][reg] = conv_flags

        for st_key in ("step_300", "step_600"):
            length_summary[f"{st_key}_paired_real_minus_noisy"] = {}
            for proto in ("fixed", "porosity_matched"):
                length_summary[f"{st_key}_paired_real_minus_noisy"][proto] = {}
                for mk in ("ssim", "pore_iou", "d_eff_rel_err", "ssa_rel_err", "porosity_abs_err", "porosity_signed_err"):
                    diffs = [
                        length_summary[st_key]["real_paired"][proto]["per_block_seed_avg"][b][mk]
                        - length_summary[st_key]["synthetic_noisy"][proto]["per_block_seed_avg"][b][mk]
                        for b in b_ids_8
                    ]
                    length_summary[f"{st_key}_paired_real_minus_noisy"][proto][mk] = {
                        **paired_bootstrap_ci(diffs),
                        **exact_binomial_sign_test_two_sided(diffs),
                    }

        # Stratified split assembly (+ canonical base-only 90-step restricted to the exact same N=7 blocks!)
        strat_summary: Dict[str, Any] = {
            "split_design": {
                "train_blocks": [
                    "train_z1_core[:64] (z=960..1024, base)",
                    "val_core[:64,:64,:64] (z=1431..1495, middle)",
                    "test_13_c (z=1819..1883, top; >=167.9 um lateral guard band from all 7 test blocks)",
                ],
                "val_block": "val_core[64:,64:,64:] (z=1495..1559, middle)",
                "test_blocks_N7": b_ids_7,
                "min_separation_train_to_test_um": 140.9,
            },
            "canonical_base_only_on_same_N7": {},
            "regimes": {},
        }
        for reg in ALL_REGIMES:
            strat_summary["canonical_base_only_on_same_N7"][reg] = {
                proto: {
                    "summary_block_unit": {
                        mk: summarize_array([
                            fast_d["t1_segmentation_signed_paired_and_contrast"]["segmentation_protocols"][proto][reg]["per_block_seed_avg"][b][mk]
                            for b in b_ids_7
                        ])
                        for mk in ("psnr_db", "ssim", "pore_iou", "porosity_abs_err", "porosity_signed_err", "d_eff_rel_err", "ssa_rel_err", "ssa_signed_rel_err")
                    }
                }
                for proto in ("fixed", "porosity_matched")
            }
            s_sd = {}
            for sd in DEFAULT_SEEDS:
                d_sd = json.loads((args.ablation_dir / f"stratified_{reg}_seed{int(sd)}.json").read_text(encoding="utf-8"))
                s_sd[str(sd)] = d_sd["eval"]
            strat_summary["regimes"][reg] = _aggregate_regime_seed_dict(s_sd, b_ids_7)

        strat_summary["paired_real_minus_noisy_N7"] = {}
        for proto in ("fixed", "porosity_matched"):
            strat_summary["paired_real_minus_noisy_N7"][proto] = {}
            for mk in ("ssim", "pore_iou", "d_eff_rel_err", "ssa_rel_err", "porosity_abs_err", "porosity_signed_err"):
                diffs = [
                    strat_summary["regimes"]["real_paired"][proto]["per_block_seed_avg"][b][mk]
                    - strat_summary["regimes"]["synthetic_noisy"][proto]["per_block_seed_avg"][b][mk]
                    for b in b_ids_7
                ]
                strat_summary["paired_real_minus_noisy_N7"][proto][mk] = {
                    **paired_bootstrap_ci(diffs),
                    **exact_binomial_sign_test_two_sided(diffs),
                }

        payload = {
            "item5_training_length_ablation": length_summary,
            "item4b_stratified_interleaved_split": strat_summary,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Stage 1 Ablations] Wrote {args.out_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
