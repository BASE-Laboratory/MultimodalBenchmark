"""Stage 1 Task T1 neural ablations & SwinIR-2.5D execution with resumable 300-step checkpointing:
  - (Items 3 & 5) ResNet3D-SR-Lite training-length convergence (`90 / 300 / 600 / 1200` steps, auto-extending to `1800`
    if validation minimum hits `1200`),
  - (Item 4) Interleaved `base + mid + top` stratified axial split at matched converged horizon (`1200` steps),
  - (Item 7) Official `BASE-Laboratory/OpenLSR-X` `SwinIRGenerator` (`SwinIR-2.5D`, 48 channels, 4 RSTBs / 8 shifted-window
    attention layers, 3-axis orthogonal volumetric fusion) across all 4 regimes x 3 seeds to validation convergence,
  - Unified `summary_block_unit` (`N=8` / `N=7` spatial blocks after averaging 3 seeds per block) + `between_seed_mean_std`.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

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
ALL_PROTOS: Tuple[str, ...] = ("fixed", "porosity_matched", "per_volume_otsu")


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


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


def _train_resnet_resumable(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    val_pair: Tuple[np.ndarray, np.ndarray],
    seed: int,
    prog_pt: Path,
    final_pt: Path,
    milestones: Sequence[int] = (300, 600, 1200),
    chunk_steps: int = 600,
    patch_size: int = 32,
    batch_size: int = 2,
    auto_extend_to_1800: bool = True,
) -> bool:
    """Train `ResNet3DSRLite` in resumable chunks, saving every 300 steps. Returns True when complete."""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    base_max = int(max(milestones))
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
    val_x_t = torch.from_numpy(vx_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz])[None, None].to(
        memory_format=torch.channels_last_3d
    )
    val_y_t = torch.from_numpy(vy_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz])[None, None]

    model = ResNet3DSRLite(channels=16, num_blocks=4).to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base_max, eta_min=2e-4)

    cur_step = 0
    target_max = base_max
    best_val_l1 = float("inf")
    best_step = 0
    best_state = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    milestone_states: Dict[int, Dict[str, torch.Tensor]] = {}
    val_curve: List[Dict[str, float]] = []

    if prog_pt.is_file():
        ck = torch.load(prog_pt, map_location="cpu", weights_only=False)
        cur_step = int(ck["cur_step"])
        target_max = int(ck["target_max"])
        model.load_state_dict(ck["model_state"])
        model = model.to(memory_format=torch.channels_last_3d)
        opt.load_state_dict(ck["opt_state"])
        sched.load_state_dict(ck["sched_state"])
        best_val_l1 = float(ck["best_val_l1"])
        best_step = int(ck["best_step"])
        best_state = ck["best_state"]
        milestone_states = ck["milestone_states"]
        val_curve = ck["val_curve"]
        rng.bit_generator.state = ck["np_rng_state"]
        torch.set_rng_state(ck["torch_rng_state"])

    ps = int(patch_size)
    ms_set = set(int(m) for m in milestones) | {target_max}
    steps_run = 0

    while cur_step < target_max and steps_run < int(chunk_steps):
        end_this_chunk = min(target_max, cur_step + (int(chunk_steps) - steps_run))
        for step in range(cur_step + 1, end_this_chunk + 1):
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

            tx = torch.from_numpy(np.stack(bx, axis=0)).to(memory_format=torch.channels_last_3d)
            ty = torch.from_numpy(np.stack(by, axis=0))
            pred = model(tx).contiguous()
            l_pix = F.smooth_l1_loss(pred, ty, beta=0.1)
            f_pred = torch.fft.rfftn(pred, dim=(-3, -2, -1)).abs()
            f_tgt = torch.fft.rfftn(ty, dim=(-3, -2, -1)).abs()
            l_fft = F.l1_loss(torch.log1p(f_pred), torch.log1p(f_tgt))
            l_mass = (pred.mean(dim=(-3, -2, -1)) - ty.mean(dim=(-3, -2, -1))).abs().mean()
            loss = l_pix + 0.05 * l_fft + 0.20 * l_mass
            loss.backward()
            opt.step()
            if step <= base_max:
                sched.step()

            if step % 60 == 0 or step in ms_set:
                model.eval()
                with torch.no_grad():
                    vp = model(val_x_t).contiguous()
                    vl1 = float(F.l1_loss(vp, val_y_t).item())
                    vmse = float(F.mse_loss(vp, val_y_t).item())
                    vpsnr = float(10.0 * np.log10(16.0 / max(vmse, 1e-10)))
                val_curve.append({"step": int(step), "val_l1": round(vl1, 5), "val_psnr_norm_db": round(vpsnr, 3)})
                if vl1 < best_val_l1:
                    best_val_l1 = vl1
                    best_step = int(step)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if step in ms_set:
                    milestone_states[int(step)] = {k: v.clone() for k, v in best_state.items()}

            if step == base_max and auto_extend_to_1800 and base_max == 1200 and best_step == 1200:
                target_max = 1800
                ms_set.add(1800)
                print(f"  [Auto-Extend] best_step hit 1200 (seed={seed}); extending target_max to 1800 ...", flush=True)

            if step % 300 == 0 or step == end_this_chunk:
                _atomic_torch_save(
                    {
                        "cur_step": int(step),
                        "target_max": int(target_max),
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "best_val_l1": best_val_l1,
                        "best_step": best_step,
                        "best_state": best_state,
                        "milestone_states": milestone_states,
                        "val_curve": val_curve,
                        "np_rng_state": rng.bit_generator.state,
                        "torch_rng_state": torch.get_rng_state(),
                    },
                    prog_pt,
                )
        steps_run += end_this_chunk - cur_step
        cur_step = end_this_chunk

    if cur_step >= target_max:
        _atomic_torch_save(
            {"ms_states": milestone_states, "val_curve": val_curve, "best_step": best_step, "final_horizon": target_max},
            final_pt,
        )
        if prog_pt.is_file():
            prog_pt.unlink()
        print(f"  [DONE] Saved {final_pt.name} (best_step={best_step}/{target_max})", flush=True)
    else:
        print(f"  [PARTIAL] Saved {prog_pt.name} at step {cur_step}/{target_max} (best_step={best_step})", flush=True)
    return steps_run


def _build_swinir25d_model():
    """Instantiate official OpenLSR-X v0.2.2 `SwinIRGenerator` (48-ch, 4 RSTB / 8 shifted-window layers, 3-slice 2.5D)."""
    from openlsrx.models.swinir import SwinIRGenerator

    return SwinIRGenerator(
        in_channels=3,
        out_channels=48,
        num_blocks=4,
        depth_per_block=2,
        num_heads=4,
        window_size=8,
        mlp_ratio=2.0,
        super_res_factor=1.0,
        output_activation="identity",
        out_img_channels=1,
    )


def _extract_orthogonal_val_stacks(vx_cube: np.ndarray, vy_cube: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    s_indices = [int(round(f * (vx_cube.shape[0] - 1))) for f in (0.2, 0.4, 0.6, 0.8)]
    for ax in (0, 1, 2):
        xp = np.moveaxis(vx_cube, ax, 0)
        yp = np.moveaxis(vy_cube, ax, 0)
        xp_pad = np.pad(xp, ((1, 1), (0, 0), (0, 0)), mode="edge")
        for si in s_indices:
            si_c = max(0, min(xp.shape[0] - 1, si))
            xs.append(xp_pad[si_c : si_c + 3].copy())
            ys.append(yp[si_c : si_c + 1].copy())
    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ys, axis=0))


def _train_swinir25d_resumable(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    val_pair: Tuple[np.ndarray, np.ndarray],
    seed: int,
    prog_pt: Path,
    final_pt: Path,
    max_steps: int = 1200,
    chunk_steps: int = 600,
    patch_size: int = 32,
    batch_size: int = 2,
    auto_extend_to_1800: bool = True,
) -> bool:
    """Train OpenLSR-X `SwinIR-2.5D` in resumable chunks, saving every 300 steps. Returns True when complete."""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    base_max = int(max_steps)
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
    val_x_t, val_y_t = _extract_orthogonal_val_stacks(
        vx_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz],
        vy_n[vz0 : vz0 + csz, vy0 : vy0 + csz, vx0 : vx0 + csz],
    )

    model = _build_swinir25d_model()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base_max, eta_min=4e-5)

    cur_step = 0
    target_max = base_max
    best_val_l1 = float("inf")
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_curve: List[Dict[str, float]] = []

    if prog_pt.is_file():
        ck = torch.load(prog_pt, map_location="cpu", weights_only=False)
        cur_step = int(ck["cur_step"])
        target_max = int(ck["target_max"])
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["opt_state"])
        sched.load_state_dict(ck["sched_state"])
        best_val_l1 = float(ck["best_val_l1"])
        best_step = int(ck["best_step"])
        best_state = ck["best_state"]
        val_curve = ck["val_curve"]
        rng.bit_generator.state = ck["np_rng_state"]
        torch.set_rng_state(ck["torch_rng_state"])

    ps = int(patch_size)
    steps_run = 0

    while cur_step < target_max and steps_run < int(chunk_steps):
        end_this_chunk = min(target_max, cur_step + (int(chunk_steps) - steps_run))
        for step in range(cur_step + 1, end_this_chunk + 1):
            model.train()
            opt.zero_grad()
            bx, by = [], []
            for _ in range(int(batch_size)):
                p_idx = int(rng.integers(0, len(norm_train)))
                xv, yv = norm_train[p_idx]
                plane_ax = int(rng.integers(0, 3))
                xp_vol = np.moveaxis(xv, plane_ax, 0)
                yp_vol = np.moveaxis(yv, plane_ax, 0)
                s_len, h_len, w_len = xp_vol.shape
                sc = int(rng.integers(0, s_len))
                r0 = int(rng.integers(0, h_len - ps + 1))
                c0 = int(rng.integers(0, w_len - ps + 1))
                s_idx = [max(0, sc - 1), sc, min(s_len - 1, sc + 1)]
                x_patch = xp_vol[s_idx, r0 : r0 + ps, c0 : c0 + ps].copy()
                y_patch = yp_vol[sc : sc + 1, r0 : r0 + ps, c0 : c0 + ps].copy()
                if rng.random() < 0.5:
                    x_patch = x_patch[::-1].copy()
                if rng.random() < 0.5:
                    x_patch = np.flip(x_patch, axis=1).copy()
                    y_patch = np.flip(y_patch, axis=1).copy()
                if rng.random() < 0.5:
                    x_patch = np.flip(x_patch, axis=2).copy()
                    y_patch = np.flip(y_patch, axis=2).copy()
                k_rot = int(rng.integers(0, 4))
                if k_rot > 0:
                    x_patch = np.rot90(x_patch, k=k_rot, axes=(1, 2)).copy()
                    y_patch = np.rot90(y_patch, k=k_rot, axes=(1, 2)).copy()
                bx.append(x_patch)
                by.append(y_patch)

            tx = torch.from_numpy(np.stack(bx, axis=0))
            ty = torch.from_numpy(np.stack(by, axis=0))
            pred = model(tx)
            l_pix = F.smooth_l1_loss(pred, ty, beta=0.1)
            f_pred = torch.fft.rfft2(pred, dim=(-2, -1)).abs()
            f_tgt = torch.fft.rfft2(ty, dim=(-2, -1)).abs()
            l_fft = F.l1_loss(torch.log1p(f_pred), torch.log1p(f_tgt))
            l_mass = (pred.mean(dim=(-2, -1)) - ty.mean(dim=(-2, -1))).abs().mean()
            loss = l_pix + 0.05 * l_fft + 0.20 * l_mass
            loss.backward()
            opt.step()
            if step <= base_max:
                sched.step()

            if step % 60 == 0 or step == target_max:
                model.eval()
                with torch.no_grad():
                    vp = model(val_x_t)
                    vl1 = float(F.l1_loss(vp, val_y_t).item())
                    vmse = float(F.mse_loss(vp, val_y_t).item())
                    vpsnr = float(10.0 * np.log10(16.0 / max(vmse, 1e-10)))
                val_curve.append({"step": int(step), "val_l1": round(vl1, 5), "val_psnr_norm_db": round(vpsnr, 3)})
                if vl1 < best_val_l1:
                    best_val_l1 = vl1
                    best_step = int(step)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if step == base_max and auto_extend_to_1800 and base_max == 1200 and best_step == 1200:
                target_max = 1800
                print(f"  [SwinIR Auto-Extend] best_step hit 1200 (seed={seed}); extending target_max to 1800 ...", flush=True)

            if step % 300 == 0 or step == end_this_chunk:
                _atomic_torch_save(
                    {
                        "cur_step": int(step),
                        "target_max": int(target_max),
                        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "best_val_l1": best_val_l1,
                        "best_step": best_step,
                        "best_state": best_state,
                        "val_curve": val_curve,
                        "np_rng_state": rng.bit_generator.state,
                        "torch_rng_state": torch.get_rng_state(),
                    },
                    prog_pt,
                )
        steps_run += end_this_chunk - cur_step
        cur_step = end_this_chunk

    if cur_step >= target_max:
        _atomic_torch_save(
            {"best_state": best_state, "val_curve": val_curve, "best_step": best_step, "final_horizon": target_max},
            final_pt,
        )
        if prog_pt.is_file():
            prog_pt.unlink()
        print(f"  [DONE] Saved {final_pt.name} (best_step={best_step}/{target_max})", flush=True)
    else:
        print(f"  [PARTIAL] Saved {prog_pt.name} at step {cur_step}/{target_max} (best_step={best_step})", flush=True)
    return steps_run


def _predict_swinir25d_orthogonal_3d(model: torch.nn.Module, inp_3d: np.ndarray) -> np.ndarray:
    inp_n, _, mu, sd = _normalize_pair_stats(inp_3d, None)
    model.eval()
    acc = np.zeros_like(inp_n, dtype=np.float32)
    with torch.inference_mode():
        for ax in (0, 1, 2):
            vol_p = np.moveaxis(inp_n, ax, 0)
            pad_p = np.pad(vol_p, ((1, 1), (0, 0), (0, 0)), mode="edge")
            stacks = np.stack([pad_p[i : i + 3] for i in range(vol_p.shape[0])], axis=0)
            outs = [model(torch.from_numpy(stacks[i0 : i0 + 8]))[:, 0].cpu().numpy() for i0 in range(0, stacks.shape[0], 8)]
            pred_p = np.concatenate(outs, axis=0)
            acc += np.moveaxis(pred_p, 0, ax)
    return ((acc / 3.0) * sd + mu).astype(np.float32)


def _ablation_block_worker(
    job: Tuple[str, np.ndarray, np.ndarray, bool]
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    torch.set_num_threads(1)
    bid, pb, hr_b, include_otsu = job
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
    protos = ("fixed", "porosity_matched", "per_volume_otsu") if include_otsu else ("fixed", "porosity_matched")
    res: Dict[str, Dict[str, float]] = {}
    for proto in protos:
        tm = compute_transport_discrepancy(pb, hr_b, inputs_are_grayscale=True, voxel_size_um=CAL_VOX_66_UM, threshold_mode=proto)
        res[proto] = {**im_sub, **{k: float(tm[k]) for k in keep_phys}}
    return bid, res


def _eval_preds_on_blocks(
    preds_and_blocks: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    include_otsu: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    preload_ref_transport_cache({bid: hr_b for bid, _, hr_b in preds_and_blocks}, Path("outputs/stage1_fast_ckpts"))
    protos = ("fixed", "porosity_matched", "per_volume_otsu") if include_otsu else ("fixed", "porosity_matched")
    out: Dict[str, Dict[str, Dict[str, float]]] = {p: {} for p in protos}
    jobs = [(bid, pb, hr_b, include_otsu) for bid, pb, hr_b in preds_and_blocks]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for bid, res_d in pool.map(_ablation_block_worker, jobs):
            for p in protos:
                out[p][bid] = res_d[p]
    return out


def _eval_resnet_state_on_blocks(
    state_dict: Dict[str, torch.Tensor],
    blocks: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    include_otsu: bool = True,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model = ResNet3DSRLite(channels=16, num_blocks=4)
    model.load_state_dict(state_dict)
    model.eval()
    p_list = [(bid, _predict_resnet3d_sr(model, tri_b), hr_b) for bid, hr_b, tri_b in blocks]
    return _eval_preds_on_blocks(p_list, include_otsu=include_otsu)


def _eval_swinir_state_on_blocks(
    state_dict: Dict[str, torch.Tensor],
    blocks: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    include_otsu: bool = True,
    pred_cache_npz: Optional[Path] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if pred_cache_npz is not None and pred_cache_npz.is_file():
        zc = np.load(pred_cache_npz)
        p_list = [(bid, np.asarray(zc[bid]), hr_b) for bid, hr_b, _ in blocks]
    else:
        model = _build_swinir25d_model()
        model.load_state_dict(state_dict)
        model.eval()
        p_list = [(bid, _predict_swinir25d_orthogonal_3d(model, tri_b), hr_b) for bid, hr_b, tri_b in blocks]
        if pred_cache_npz is not None:
            tmp_npz = pred_cache_npz.with_name(pred_cache_npz.stem + "_tmp.npz")
            np.savez(tmp_npz, **{bid: pb for bid, pb, _ in p_list})
            tmp_npz.replace(pred_cache_npz)
    return _eval_preds_on_blocks(p_list, include_otsu=include_otsu)


def _aggregate_regime_seed_dict(
    seed_to_proto_blk: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    block_ids: Sequence[str],
    protocols: Sequence[str] = ("fixed", "porosity_matched"),
) -> Dict[str, Any]:
    seeds_str = sorted(seed_to_proto_blk.keys(), key=int)
    metrics_all = list(next(iter(seed_to_proto_blk[seeds_str[0]]["fixed"].values())).keys())
    agg: Dict[str, Any] = {}
    for proto in protocols:
        if proto not in seed_to_proto_blk[seeds_str[0]]:
            continue
        blk_avg: Dict[str, Dict[str, float]] = {}
        for bid in block_ids:
            blk_avg[bid] = {
                mk: float(
                    np.mean([seed_to_proto_blk[s][proto][bid][mk] for s in seeds_str if np.isfinite(seed_to_proto_blk[s][proto][bid][mk])])
                )
                for mk in metrics_all
            }
        seed_means: Dict[str, float] = {}
        for mk in metrics_all:
            per_seed_m = [float(np.mean([seed_to_proto_blk[s][proto][b][mk] for b in block_ids])) for s in seeds_str]
            seed_means[mk] = round(float(np.std(per_seed_m, ddof=0)), 5)

        pooled_vals = {
            mk: summarize_array([seed_to_proto_blk[s][proto][b][mk] for s in seeds_str for b in block_ids]) for mk in metrics_all
        }
        perc_fail = sum(
            1 for s in seeds_str for b in block_ids if seed_to_proto_blk[s][proto][b].get("percolates_all_axes_pred", 1.0) < 0.5
        )
        tau_gt100 = sum(
            1 for s in seeds_str for b in block_ids if seed_to_proto_blk[s][proto][b].get("tortuosity_rel_err", 0.0) > 1.0
        )
        agg[proto] = {
            "summary_block_unit": {mk: summarize_array([blk_avg[b][mk] for b in block_ids]) for mk in metrics_all},
            "between_seed_mean_std": seed_means,
            "summary_pooled_evals": pooled_vals,
            "percolation_failures_all_axes": int(perc_fail),
            "tortuosity_rel_err_gt_100pct_count": int(tau_gt100),
            "per_block_seed_avg": {b: {mk: round(blk_avg[b][mk], 5) for mk in metrics_all} for b in block_ids},
        }
    return agg


def _compute_paired_table(
    blk_avg_by_proto: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    block_ids: Sequence[str],
) -> Dict[str, Any]:
    pairs = [
        ("real_paired", "synthetic_clean", ["fixed", "porosity_matched"]),
        ("real_paired", "synthetic_noisy", ["fixed", "porosity_matched"]),
        ("real_paired", "synthetic_jittered", ["fixed", "porosity_matched"]),
        ("synthetic_jittered", "synthetic_noisy", ["porosity_matched"]),
        ("synthetic_noisy", "synthetic_clean", ["porosity_matched"]),
        ("synthetic_clean", "Tricubic-3D", ["porosity_matched"]),
        ("synthetic_noisy", "Tricubic-3D", ["porosity_matched"]),
        ("synthetic_jittered", "Tricubic-3D", ["porosity_matched"]),
        ("real_paired", "Tricubic-3D", ["fixed", "porosity_matched"]),
    ]
    out: Dict[str, Any] = {}
    for a, b, protos in pairs:
        key = f"{a}__minus__{b}"
        out[key] = {}
        for proto in protos:
            out[key][proto] = {}
            for mk in ("psnr_db", "ssim", "pore_iou", "d_eff_rel_err", "ssa_rel_err", "porosity_abs_err", "porosity_signed_err"):
                if mk not in blk_avg_by_proto[proto][a][block_ids[0]] or mk not in blk_avg_by_proto[proto][b][block_ids[0]]:
                    continue
                diffs = [blk_avg_by_proto[proto][a][bid][mk] - blk_avg_by_proto[proto][b][bid][mk] for bid in block_ids]
                out[key][proto][mk] = {
                    **paired_bootstrap_ci(diffs),
                    **exact_binomial_sign_test_two_sided(diffs),
                }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 T1 1200-step convergence, matched stratified split & SwinIR-2.5D.")
    parser.add_argument("--mode", choices=["length1200", "stratified1200", "swinir25d", "assemble"], required=True)
    parser.add_argument("--phase", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--regimes", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--chunk-steps", type=int, default=600)
    parser.add_argument("--max-chunks-per-call", type=int, default=1)
    parser.add_argument("--step-budget", type=int, default=0)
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
    chunks_done = 0
    total_steps_done = 0

    if args.mode == "length1200":
        for reg in regs:
            for sd in run_seeds:
                ckpt_f = args.ablation_dir / f"length1200_{reg}_seed{int(sd)}.json"
                w_pt = args.ablation_dir / f"weights_length1200_{reg}_seed{int(sd)}.pt"
                prog_pt = args.ablation_dir / f"prog_length1200_{reg}_seed{int(sd)}.pt"

                if args.phase in ("train", "both"):
                    if args.resume and w_pt.is_file():
                        print(f"[Length1200 Train] Reusing {w_pt.name}", flush=True)
                    else:
                        if int(args.step_budget) > 0:
                            rem_steps = int(args.step_budget) - total_steps_done
                            if rem_steps <= 0:
                                continue
                        else:
                            if chunks_done >= int(args.max_chunks_per_call):
                                continue
                            rem_steps = int(args.chunk_steps)
                        tr0 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][:64], loaded["train_z1_core"]["tri"][:64], reg, int(sd))
                        tr1 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][64:], loaded["train_z1_core"]["tri"][64:], reg, int(sd) + 1000)
                        val_p = _build_training_pair_for_regime(loaded["val_core"]["hr"], loaded["val_core"]["tri"], reg, int(sd) + 2000)
                        total_steps_done += _train_resnet_resumable(
                            [tr0, tr1],
                            val_p,
                            seed=int(sd),
                            prog_pt=prog_pt,
                            final_pt=w_pt,
                            milestones=(300, 600, 1200),
                            chunk_steps=rem_steps,
                        )
                        chunks_done += 1

                if args.phase in ("eval", "both") and w_pt.is_file():
                    if args.resume and ckpt_f.is_file():
                        print(f"[Length1200 Eval] Reusing {ckpt_f.name}", flush=True)
                        continue
                    saved_w = torch.load(w_pt, map_location="cpu", weights_only=False)
                    ms_states = saved_w["ms_states"]
                    v_curve = saved_w["val_curve"]
                    best_step = int(saved_w["best_step"])
                    final_h = int(saved_w["final_horizon"])
                    ev_conv = _eval_resnet_state_on_blocks(ms_states[final_h], all_test_blocks, include_otsu=True)
                    ev_300 = (
                        ev_conv
                        if all(torch.equal(ms_states[300][k], ms_states[final_h][k]) for k in ms_states[300])
                        else _eval_resnet_state_on_blocks(ms_states[300], all_test_blocks, include_otsu=False)
                    )
                    ev_600 = (
                        ev_conv
                        if all(torch.equal(ms_states[600][k], ms_states[final_h][k]) for k in ms_states[600])
                        else (
                            ev_300
                            if all(torch.equal(ms_states[600][k], ms_states[300][k]) for k in ms_states[600])
                            else _eval_resnet_state_on_blocks(ms_states[600], all_test_blocks, include_otsu=False)
                        )
                    )
                    ckpt_f.write_text(
                        json.dumps(
                            {
                                "val_curve": v_curve,
                                "best_step": best_step,
                                "final_horizon": final_h,
                                "step_300": ev_300,
                                "step_600": ev_600,
                                "step_converged": ev_conv,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"[Length1200 Eval] Saved {ckpt_f.name} (best_step={best_step}/{final_h})", flush=True)

    elif args.mode == "stratified1200":
        strat_test_blocks = [b for b in all_test_blocks if b[0] != "test_13_c"]
        for reg in regs:
            for sd in run_seeds:
                ckpt_f = args.ablation_dir / f"stratified1200_{reg}_seed{int(sd)}.json"
                w_pt = args.ablation_dir / f"weights_stratified1200_{reg}_seed{int(sd)}.pt"
                prog_pt = args.ablation_dir / f"prog_stratified1200_{reg}_seed{int(sd)}.pt"

                if args.phase in ("train", "both"):
                    if args.resume and w_pt.is_file():
                        print(f"[Stratified1200 Train] Reusing {w_pt.name}", flush=True)
                    else:
                        if int(args.step_budget) > 0:
                            rem_steps = int(args.step_budget) - total_steps_done
                            if rem_steps <= 0:
                                continue
                        else:
                            if chunks_done >= int(args.max_chunks_per_call):
                                continue
                            rem_steps = int(args.chunk_steps)
                        tr_base = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][:64], loaded["train_z1_core"]["tri"][:64], reg, int(sd))
                        tr_mid = _build_training_pair_for_regime(loaded["val_core"]["hr"][:64, :64, :64], loaded["val_core"]["tri"][:64, :64, :64], reg, int(sd) + 500)
                        tr_top = _build_training_pair_for_regime(loaded["test_13_c"]["hr"], loaded["test_13_c"]["tri"], reg, int(sd) + 1000)
                        val_s = _build_training_pair_for_regime(loaded["val_core"]["hr"][64:, 64:, 64:], loaded["val_core"]["tri"][64:, 64:, 64:], reg, int(sd) + 2000)
                        total_steps_done += _train_resnet_resumable(
                            [tr_base, tr_mid, tr_top],
                            val_s,
                            seed=int(sd),
                            prog_pt=prog_pt,
                            final_pt=w_pt,
                            milestones=(1200,),
                            chunk_steps=rem_steps,
                        )
                        chunks_done += 1

                if args.phase in ("eval", "both") and w_pt.is_file():
                    if args.resume and ckpt_f.is_file():
                        print(f"[Stratified1200 Eval] Reusing {ckpt_f.name}", flush=True)
                        continue
                    saved_w = torch.load(w_pt, map_location="cpu", weights_only=False)
                    final_h = int(saved_w["final_horizon"])
                    ev_strat = _eval_resnet_state_on_blocks(saved_w["ms_states"][final_h], strat_test_blocks, include_otsu=False)
                    ckpt_f.write_text(
                        json.dumps(
                            {
                                "val_curve": saved_w["val_curve"],
                                "best_step": int(saved_w["best_step"]),
                                "final_horizon": final_h,
                                "eval": ev_strat,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"[Stratified1200 Eval] Saved {ckpt_f.name}", flush=True)

    elif args.mode == "swinir25d":
        for reg in regs:
            for sd in run_seeds:
                ckpt_f = args.ablation_dir / f"swinir25d_{reg}_seed{int(sd)}.json"
                w_pt = args.ablation_dir / f"weights_swinir25d_{reg}_seed{int(sd)}.pt"
                prog_pt = args.ablation_dir / f"prog_swinir25d_{reg}_seed{int(sd)}.pt"

                if args.phase in ("train", "both"):
                    if args.resume and w_pt.is_file():
                        print(f"[SwinIR-2.5D Train] Reusing {w_pt.name}", flush=True)
                    else:
                        if int(args.step_budget) > 0:
                            rem_steps = int(args.step_budget) - total_steps_done
                            if rem_steps <= 0:
                                continue
                        else:
                            if chunks_done >= int(args.max_chunks_per_call):
                                continue
                            rem_steps = int(args.chunk_steps)
                        tr0 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][:64], loaded["train_z1_core"]["tri"][:64], reg, int(sd))
                        tr1 = _build_training_pair_for_regime(loaded["train_z1_core"]["hr"][64:], loaded["train_z1_core"]["tri"][64:], reg, int(sd) + 1000)
                        val_p = _build_training_pair_for_regime(loaded["val_core"]["hr"], loaded["val_core"]["tri"], reg, int(sd) + 2000)
                        total_steps_done += _train_swinir25d_resumable(
                            [tr0, tr1],
                            val_p,
                            seed=int(sd),
                            prog_pt=prog_pt,
                            final_pt=w_pt,
                            max_steps=1200,
                            chunk_steps=rem_steps,
                        )
                        chunks_done += 1

                if args.phase in ("eval", "both") and w_pt.is_file():
                    if args.resume and ckpt_f.is_file():
                        print(f"[SwinIR-2.5D Eval] Reusing {ckpt_f.name}", flush=True)
                        continue
                    if args.phase == "eval" and chunks_done >= int(args.max_chunks_per_call):
                        continue
                    saved_w = torch.load(w_pt, map_location="cpu", weights_only=False)
                    ev_swin = _eval_swinir_state_on_blocks(
                        saved_w["best_state"],
                        all_test_blocks,
                        include_otsu=True,
                        pred_cache_npz=args.ablation_dir / f"preds_swinir25d_{reg}_seed{int(sd)}.npz",
                    )
                    ckpt_f.write_text(
                        json.dumps(
                            {
                                "val_curve": saved_w["val_curve"],
                                "best_step": int(saved_w["best_step"]),
                                "final_horizon": int(saved_w["final_horizon"]),
                                "eval": ev_swin,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"[SwinIR-2.5D Eval] Saved {ckpt_f.name}", flush=True)
                    if args.phase == "eval":
                        chunks_done += 1

    elif args.mode == "assemble":
        fast_d = json.loads(args.stage1_fast_json.read_text(encoding="utf-8"))
        b_ids_8 = [b[0] for b in all_test_blocks]
        b_ids_7 = [b[0] for b in all_test_blocks if b[0] != "test_13_c"]
        meta = fast_d["t1_segmentation_signed_paired_and_contrast"]["block_contrast_metadata"]
        solid_att = [meta[b]["solid_mean_attenuation"] for b in b_ids_8]

        tri_blk: Dict[str, Any] = {}
        tri_sum: Dict[str, Any] = {}
        for proto in ALL_PROTOS:
            tf = json.loads(Path(f"outputs/stage1_fast_ckpts/t1_proto_{proto}__Tricubic-3D.json").read_text(encoding="utf-8"))
            tri_blk[proto] = tf["blk_unit"]
            tri_sum[proto] = tf["summary"]

        resnet_length: Dict[str, Any] = {
            "step_90": {},
            "step_300": {},
            "step_600": {},
            "step_converged_1200": {},
            "best_val_steps": {},
            "final_horizons": {},
            "val_curves": {},
        }
        s1200_seed_raw: Dict[str, Dict[str, Any]] = {}
        for reg in ALL_REGIMES:
            resnet_length["step_90"][reg] = {}
            for proto in ALL_PROTOS:
                sp_e = fast_d["t1_segmentation_signed_paired_and_contrast"]["segmentation_protocols"][proto][reg]
                resnet_length["step_90"][reg][proto] = {
                    "summary_block_unit": sp_e["summary_block_unit_8_blocks"],
                    "between_seed_mean_std": sp_e.get("seed_mean_std", {}),
                    "summary_pooled_evals": sp_e["summary_pooled_24_evals"],
                    "per_block_seed_avg": sp_e["per_block_seed_avg"],
                }
            s300_d, s600_d, sconv_d, bsteps, fhoriz, vcurves = {}, {}, {}, {}, {}, {}
            for sd in DEFAULT_SEEDS:
                d_sd = json.loads((args.ablation_dir / f"length1200_{reg}_seed{int(sd)}.json").read_text(encoding="utf-8"))
                s300_d[str(sd)] = d_sd["step_300"]
                s600_d[str(sd)] = d_sd["step_600"]
                sconv_d[str(sd)] = d_sd["step_converged"]
                bsteps[str(sd)] = int(d_sd["best_step"])
                fhoriz[str(sd)] = int(d_sd["final_horizon"])
                vcurves[str(sd)] = d_sd["val_curve"]
            s1200_seed_raw[reg] = sconv_d
            resnet_length["step_300"][reg] = _aggregate_regime_seed_dict(s300_d, b_ids_8, protocols=("fixed", "porosity_matched"))
            resnet_length["step_600"][reg] = _aggregate_regime_seed_dict(s600_d, b_ids_8, protocols=("fixed", "porosity_matched"))
            resnet_length["step_converged_1200"][reg] = _aggregate_regime_seed_dict(sconv_d, b_ids_8, protocols=ALL_PROTOS)
            resnet_length["best_val_steps"][reg] = bsteps
            resnet_length["final_horizons"][reg] = fhoriz
            resnet_length["val_curves"][reg] = vcurves

        resnet_blk_for_paired = {
            proto: {
                "Tricubic-3D": tri_blk[proto],
                **{r: resnet_length["step_converged_1200"][r][proto]["per_block_seed_avg"] for r in ALL_REGIMES},
            }
            for proto in ("fixed", "porosity_matched")
        }
        resnet_paired = _compute_paired_table(resnet_blk_for_paired, b_ids_8)
        resnet_contrast = {}
        for r in ALL_REGIMES:
            ye = [resnet_blk_for_paired["fixed"][r][b]["porosity_signed_err"] for b in b_ids_8]
            yd = [resnet_blk_for_paired["fixed"][r][b]["d_eff_rel_err"] for b in b_ids_8]
            re_v, pe_v = pearsonr(solid_att, ye)
            rd_v, pd_v = pearsonr(solid_att, yd)
            resnet_contrast[r] = {
                "pearson_r_signed_eps_vs_solid_attenuation": round(float(re_v), 4),
                "p_value_signed_eps": round(float(pe_v), 4),
                "pearson_r_deff_err_vs_solid_attenuation": round(float(rd_v), 4),
                "p_value_deff_err": round(float(pd_v), 4),
            }

        strat1200_summary: Dict[str, Any] = {
            "split_design": {
                "train_blocks": [
                    "train_z1_core[:64] (z=960..1024, base)",
                    "val_core[:64,:64,:64] (z=1431..1495, middle)",
                    "test_13_c (z=1819..1883, top; >=167.9 um lateral guard band from all 7 test blocks)",
                ],
                "val_block": "val_core[64:,64:,64:] (z=1495..1559, middle)",
                "test_blocks_N7": b_ids_7,
                "min_separation_train_to_test_um": 140.9,
                "matched_step_horizon": 1200,
            },
            "canonical_base_only_1200_on_same_N7": {},
            "stratified_interleaved_1200_on_N7": {},
            "best_val_steps": {},
        }
        for reg in ALL_REGIMES:
            strat1200_summary["canonical_base_only_1200_on_same_N7"][reg] = _aggregate_regime_seed_dict(
                s1200_seed_raw[reg], b_ids_7, protocols=("fixed", "porosity_matched")
            )
            st_sd, st_bsteps = {}, {}
            for sd in DEFAULT_SEEDS:
                d_sd = json.loads((args.ablation_dir / f"stratified1200_{reg}_seed{int(sd)}.json").read_text(encoding="utf-8"))
                st_sd[str(sd)] = d_sd["eval"]
                st_bsteps[str(sd)] = int(d_sd["best_step"])
            strat1200_summary["stratified_interleaved_1200_on_N7"][reg] = _aggregate_regime_seed_dict(
                st_sd, b_ids_7, protocols=("fixed", "porosity_matched")
            )
            strat1200_summary["best_val_steps"][reg] = st_bsteps

        strat1200_summary["paired_real_minus_noisy_N7"] = {}
        for proto in ("fixed", "porosity_matched"):
            strat1200_summary["paired_real_minus_noisy_N7"][proto] = {}
            for mk in ("ssim", "pore_iou", "d_eff_rel_err", "ssa_rel_err", "porosity_abs_err", "porosity_signed_err"):
                diffs = [
                    strat1200_summary["stratified_interleaved_1200_on_N7"]["real_paired"][proto]["per_block_seed_avg"][b][mk]
                    - strat1200_summary["stratified_interleaved_1200_on_N7"]["synthetic_noisy"][proto]["per_block_seed_avg"][b][mk]
                    for b in b_ids_7
                ]
                strat1200_summary["paired_real_minus_noisy_N7"][proto][mk] = {
                    **paired_bootstrap_ci(diffs),
                    **exact_binomial_sign_test_two_sided(diffs),
                }

        swin_model = _build_swinir25d_model()
        swin_summary: Dict[str, Any] = {
            "architecture": {
                "source_package": "openlsrx.models.swinir.SwinIRGenerator (v0.2.2)",
                "in_channels_context_slices": 3,
                "out_channels": 48,
                "num_blocks_rstb": 4,
                "depth_per_block": 2,
                "num_heads": 4,
                "window_size": 8,
                "num_parameters": int(sum(p.numel() for p in swin_model.parameters())),
                "inference_3d_fusion": "equal-weight orthogonal 3-plane average (xy + xz + yz) / 3",
            },
            "regimes": {},
            "best_val_steps": {},
            "final_horizons": {},
            "val_curves": {},
        }
        for reg in ALL_REGIMES:
            sw_sd, sw_bsteps, sw_fhoriz, sw_vcurves = {}, {}, {}, {}
            for sd in DEFAULT_SEEDS:
                d_sd = json.loads((args.ablation_dir / f"swinir25d_{reg}_seed{int(sd)}.json").read_text(encoding="utf-8"))
                sw_sd[str(sd)] = d_sd["eval"]
                sw_bsteps[str(sd)] = int(d_sd["best_step"])
                sw_fhoriz[str(sd)] = int(d_sd["final_horizon"])
                sw_vcurves[str(sd)] = d_sd["val_curve"]
            swin_summary["regimes"][reg] = _aggregate_regime_seed_dict(sw_sd, b_ids_8, protocols=ALL_PROTOS)
            swin_summary["best_val_steps"][reg] = sw_bsteps
            swin_summary["final_horizons"][reg] = sw_fhoriz
            swin_summary["val_curves"][reg] = sw_vcurves

        swin_blk_for_paired = {
            proto: {
                "Tricubic-3D": tri_blk[proto],
                **{r: swin_summary["regimes"][r][proto]["per_block_seed_avg"] for r in ALL_REGIMES},
            }
            for proto in ("fixed", "porosity_matched")
        }
        swin_summary["paired_block_statistics_N8"] = _compute_paired_table(swin_blk_for_paired, b_ids_8)
        swin_contrast = {}
        for r in ALL_REGIMES:
            ye = [swin_blk_for_paired["fixed"][r][b]["porosity_signed_err"] for b in b_ids_8]
            yd = [swin_blk_for_paired["fixed"][r][b]["d_eff_rel_err"] for b in b_ids_8]
            re_v, pe_v = pearsonr(solid_att, ye)
            rd_v, pd_v = pearsonr(solid_att, yd)
            swin_contrast[r] = {
                "pearson_r_signed_eps_vs_solid_attenuation": round(float(re_v), 4),
                "p_value_signed_eps": round(float(pe_v), 4),
                "pearson_r_deff_err_vs_solid_attenuation": round(float(rd_v), 4),
                "p_value_deff_err": round(float(pd_v), 4),
            }
        swin_summary["contrast_correlations_N8"] = swin_contrast

        swin_minus_resnet: Dict[str, Any] = {}
        for r in ALL_REGIMES:
            swin_minus_resnet[r] = {}
            for proto in ("fixed", "porosity_matched"):
                swin_minus_resnet[r][proto] = {}
                for mk in ("psnr_db", "ssim", "pore_iou", "d_eff_rel_err", "ssa_rel_err", "porosity_abs_err", "porosity_signed_err"):
                    diffs = [
                        swin_blk_for_paired[proto][r][b][mk] - resnet_blk_for_paired[proto][r][b][mk]
                        for b in b_ids_8
                    ]
                    swin_minus_resnet[r][proto][mk] = {
                        **paired_bootstrap_ci(diffs),
                        **exact_binomial_sign_test_two_sided(diffs),
                    }

        payload = {
            "std_convention": (
                "All primary tables report summary_block_unit: mean +- std across N=8 (or N=7) disjoint spatial "
                "test blocks after averaging the 3 seeds {42, 137, 2026} within each block, matching the N=8 "
                "statistical unit of paired tests and classical upsamplers. Between-seed variation of the dataset "
                "mean is reported separately in between_seed_mean_std."
            ),
            "tricubic_reference_block_unit_N8": tri_sum,
            "resnet3d_convergence_and_headline": {
                **resnet_length,
                "paired_block_statistics_N8": resnet_paired,
                "contrast_correlations_N8": resnet_contrast,
            },
            "stratified_interleaved_1200_ablation": strat1200_summary,
            "swinir_25d_openlsrx_headline": swin_summary,
            "swinir_25d_minus_resnet3d_paired_N8": swin_minus_resnet,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Assemble] Wrote complete unified results to {args.out_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
