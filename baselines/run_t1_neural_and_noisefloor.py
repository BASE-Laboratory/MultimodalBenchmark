"""Multi-block 32-bit Task T1 neural baseline suite, attainable target ceilings, and OpenImpala noise-floor audit.

Streams disjoint 32-bit `float32` Savu sub-volumes from Zenodo across `train`, `val`, and `N = 8` held-out
`test` blocks on the headline `2p026x` (`169067 -> 169066`) rung, freezes one global 7-DOF registration
calibrated strictly on training data, quantifies the OpenImpala physical-metric noise floor and attainable
PSNR/SSIM/FSC ceilings across all 8 test blocks, and trains a compact 3D residual super-resolution network
(`ResNet3D-SR`) across all four training regimes (`synthetic_clean`, `synthetic_noisy`, `synthetic_jittered`,
`real_paired`) x three random seeds `{42, 137, 2026}`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from basecoat import remove_rings_polar_conservative
from scipy.ndimage import gaussian_filter, laplace, zoom

from baselines.integrations.openlsrx_adapter import synthesize_degraded_lr_from_hr
from baselines.classical import lanczos_upsample_3d, tv_deconv_upsample_3d
from multimodal_benchmark.evaluator import bootstrap_ci_95, evaluate_bundles
from registration._zenodo_savu_stream import stream_zenodo_savu_subvolume_to_h5
from registration.i13_ladder import (
    SimilarityTransform3D,
    register_3d_similarity,
    resample_moving_to_fixed_zyx,
)

DEFAULT_SEEDS: Tuple[int, ...] = (42, 137, 2026)

ZENODO_169066_URL = "https://zenodo.org/records/13327682/files/tomo_p4_tomopy_recon.h5?download=1"
ZENODO_169067_URL = "https://zenodo.org/records/13327651/files/tomo_p4_tomopy_recon.h5?download=1"
SAVU_TOMO_DS = "4-TomopyRecon-tomo/data"

FULL_SHAPE_169066 = (2110, 2510, 2510)
FULL_SHAPE_169067 = (2110, 2510, 2510)
NOM_VOX_66_UM = 0.8125
NOM_VOX_67_UM = 1.6250
CAL_VOX_66_UM = 0.8006
TRUE_RATIO_2P026X = 2.02702


def _hr_box_to_lr_box_169067(
    z_hr: Tuple[int, int],
    y_hr: Tuple[int, int],
    x_hr: Tuple[int, int],
    pad_lr_vox: int = 16,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Map a full-resolution `169066` `(Z, Y, X)` box to a padded `169067` `(Z, Y, X)` box via Stage 0B scale/offset."""
    # Stage 0B 32-bit 2p026x parameters: scale_lr_over_hr_nom = 0.986672 -> index ratio = 0.986672 * (0.8125 / 1.625) = 0.493336
    idx_ratio = 0.493336
    dz_lr_vox = -64.2705 / NOM_VOX_67_UM  # -39.55 LR voxels
    dy_lr_vox = +0.4323 / NOM_VOX_67_UM
    dx_lr_vox = -0.0421 / NOM_VOX_67_UM

    zc_hr, yc_hr, xc_hr = 0.5 * (z_hr[0] + z_hr[1]), 0.5 * (y_hr[0] + y_hr[1]), 0.5 * (x_hr[0] + x_hr[1])
    hz = int(np.ceil(0.5 * (z_hr[1] - z_hr[0]) * idx_ratio)) + int(pad_lr_vox)
    hy = int(np.ceil(0.5 * (y_hr[1] - y_hr[0]) * idx_ratio)) + int(pad_lr_vox)
    hx = int(np.ceil(0.5 * (x_hr[1] - x_hr[0]) * idx_ratio)) + int(pad_lr_vox)

    zc_lr = int(round(1054.5 + (zc_hr - 1054.5) * idx_ratio + dz_lr_vox))
    yc_lr = int(round(1254.5 + (yc_hr - 1254.5) * idx_ratio + dy_lr_vox))
    xc_lr = int(round(1254.5 + (xc_hr - 1254.5) * idx_ratio + dx_lr_vox))

    zr = (max(0, zc_lr - hz), min(FULL_SHAPE_169067[0], zc_lr + hz))
    yr = (max(0, yc_lr - hy), min(FULL_SHAPE_169067[1], yc_lr + hy))
    xr = (max(0, xc_lr - hx), min(FULL_SHAPE_169067[2], xc_lr + hx))
    return zr, yr, xr


def _load_streamed_vol_and_origin_um(h5_path: Path, nom_vox_um: float) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Read streamed Savu sub-volume `(Z, Y, X)` and its physical origin `(z0_um, y0_um, x0_um)` relative to scan centre."""
    with h5py.File(h5_path, "r") as fh:
        arr = np.asarray(fh["volume"][:], dtype=np.float32)
        prov = json.loads(str(fh.attrs["provenance_json"]))
    fshape = prov["full_shape_zyx"]
    zr, yr, xr = prov["z_range"], prov["y_range"], prov["x_range"]
    orig_zyx_um = (
        (float(zr[0]) - 0.5 * (float(fshape[0]) - 1.0)) * nom_vox_um,
        (float(yr[0]) - 0.5 * (float(fshape[1]) - 1.0)) * nom_vox_um,
        (float(xr[0]) - 0.5 * (float(fshape[2]) - 1.0)) * nom_vox_um,
    )
    return arr, orig_zyx_um


def _resample_lr_to_hr_global(
    lr_zyx: np.ndarray,
    lr_orig_zyx_um: Tuple[float, float, float],
    hr_shape_zyx: Tuple[int, int, int],
    hr_orig_zyx_um: Tuple[float, float, float],
    global_tx_hr_to_lr: SimilarityTransform3D,
    interp: str = "tricubic",
) -> np.ndarray:
    """Resample `lr_zyx` onto `hr_shape_zyx` using a single frozen global physical-space 7-DOF transform.

    Maps local HR indices -> global physical `(x, y, z)` um -> global physical LR `(x', y', z')` um -> local LR indices,
    using `scipy.ndimage.affine_transform` with cubic (`order=3`) or linear (`order=1`) interpolation.
    """
    from scipy.ndimage import affine_transform

    # Global physical coordinates: X_hr_um = hr_orig_xyz + idx_hr_xyz * NOM_VOX_66_UM
    # global_tx maps X_hr_um -> X_lr_um = R * (X_hr_um - c) + t + c
    # Local LR index: idx_lr_xyz = (X_lr_um - lr_orig_xyz) / NOM_VOX_67_UM
    r_xyz = np.asarray(global_tx_hr_to_lr.matrix_3x3, dtype=np.float64)  # includes scale
    c_xyz = np.asarray(global_tx_hr_to_lr.center_xyz_um, dtype=np.float64)
    t_xyz = np.asarray(global_tx_hr_to_lr.translation_xyz_um, dtype=np.float64)

    hr_o_xyz = np.array([hr_orig_zyx_um[2], hr_orig_zyx_um[1], hr_orig_zyx_um[0]], dtype=np.float64)
    lr_o_xyz = np.array([lr_orig_zyx_um[2], lr_orig_zyx_um[1], lr_orig_zyx_um[0]], dtype=np.float64)

    # Convert (x, y, z) matrix to (z, y, x) index order for scipy.ndimage.affine_transform
    perm = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
    a_xyz = r_xyz * (NOM_VOX_66_UM / NOM_VOX_67_UM)
    b_xyz = (r_xyz @ (hr_o_xyz - c_xyz) + c_xyz + t_xyz - lr_o_xyz) / NOM_VOX_67_UM

    m_zyx = perm @ a_xyz @ perm
    off_zyx = perm @ b_xyz
    order = 3 if interp == "tricubic" else 1
    return affine_transform(
        np.asarray(lr_zyx, dtype=np.float32),
        matrix=m_zyx,
        offset=off_zyx,
        output_shape=hr_shape_zyx,
        order=order,
        mode="nearest",
    ).astype(np.float32)


def _fit_global_train_7dof(
    hr_train: np.ndarray,
    hr_orig_zyx_um: Tuple[float, float, float],
    lr_train: np.ndarray,
    lr_orig_zyx_um: Tuple[float, float, float],
    cache_dir: Optional[Path] = None,
) -> SimilarityTransform3D:
    """Fit one frozen global 7-DOF transform strictly on training data (`z_full < 1380` + `train_z1_core`).

    Fitting unconstrained 7-DOF on a small `128^3` internal crop alone allows multi-degree tilt drift that
    extrapolates poorly across `800 um` of axial height. Instead we fit rotation + scale on the full-capillary
    training slab (`z < 1380`, strictly below validation `z >= 1431` and test `z >= 1723`), then refine the
    3-DOF sub-voxel bore-sight translation at full resolution on `train_z1_core` via 3D phase correlation.
    """
    from registration.cross_beamline_audit import _locate_best_3d_overlap_and_chirality
    from registration.i13_ladder import radial_non_cupping_mask

    ladder_dir = (cache_dir / "i13_ladder_float32") if cache_dir is not None else Path("data/cache/zenodo_streamed/i13_ladder_float32")
    p66 = ladder_dir / "169066_tomo_p4_tomopy_recon.h5"
    p67 = ladder_dir / "169067_tomo_p4_tomopy_recon.h5"

    if p66.is_file() and p67.is_file():
        v66, o66 = _load_streamed_vol_and_origin_um(p66, NOM_VOX_66_UM)
        v67, o67 = _load_streamed_vol_and_origin_um(p67, NOM_VOX_67_UM)
        # Restrict strictly to training slab z_full < 1380 (v66 z0=680 stride=4 -> :175; v67 z0=480 stride=2 -> :450)
        hr_tr = v66[:175]
        lr_tr = v67[:450]
        sp = (3.25, 3.25, 3.25)
        tmpl = hr_tr[:, 32:-32, 32:-32]
        _, lr_c, _ = _locate_best_3d_overlap_and_chirality(tmpl, lr_tr, test_flip_x=False)
        cz, cy, cx = (int(lr_c[0]), int(lr_c[1]), int(lr_c[2]))
        hz = min(105, cz, lr_tr.shape[0] - cz)
        hy = min(195, cy, lr_tr.shape[1] - cy)
        hx = min(195, cx, lr_tr.shape[2] - cx)
        mov_sub = lr_tr[cz - hz : cz + hz, cy - hy : cy + hy, cx - hx : cx + hx].copy()
        mov_orig = (o67[0] + (cz - hz) * 3.25, o67[1] + (cy - hy) * 3.25, o67[2] + (cx - hx) * 3.25)
        tx0 = register_3d_similarity(
            fixed_zyx=hr_tr,
            moving_zyx=mov_sub,
            fixed_spacing_zyx_um=sp,
            moving_spacing_zyx_um=sp,
            fixed_mask_zyx=radial_non_cupping_mask(hr_tr.shape, 0.82).astype(np.uint8),
            moving_mask_zyx=radial_non_cupping_mask(mov_sub.shape, 0.95).astype(np.uint8),
            fixed_origin_zyx_um=o66,
            moving_origin_zyx_um=mov_orig,
            max_iterations=140,
            allow_scale=True,
        ).transform
    else:
        import yaml

        cert = yaml.safe_load(Path("configs/i13_certified_regions.yaml").read_text(encoding="utf-8"))
        d0 = cert["float32_savu_refit"]["tracks"]["2p026x"]["similarity_transform_hr_to_lr"]
        tx0 = SimilarityTransform3D(
            matrix_3x3=tuple(tuple(float(v) for v in r) for r in d0["matrix_3x3"]),  # type: ignore[arg-type]
            translation_xyz_um=tuple(float(v) for v in d0["translation_xyz_um"]),  # type: ignore[arg-type]
            center_xyz_um=tuple(float(v) for v in d0["center_xyz_um"]),  # type: ignore[arg-type]
            scale=float(d0["scale"]),
            versor_xyzw=tuple(float(v) for v in d0["versor_xyzw"]),  # type: ignore[arg-type]
        )

    # Sub-voxel full-resolution translation calibration strictly on the training block `hr_train`
    tri0 = _resample_lr_to_hr_global(lr_train, lr_orig_zyx_um, hr_train.shape, hr_orig_zyx_um, tx0, interp="tricubic")
    f1 = np.fft.rfftn((hr_train - float(np.mean(hr_train))) / (float(np.std(hr_train)) + 1e-8), axes=(0, 1, 2))
    f2 = np.fft.rfftn((tri0 - float(np.mean(tri0))) / (float(np.std(tri0)) + 1e-8), axes=(0, 1, 2))
    cc = np.fft.irfftn(f1 * np.conj(f2), s=hr_train.shape, axes=(0, 1, 2)) / float(hr_train.size)
    iz, iy, ix = [int(v) for v in np.unravel_index(np.argmax(cc), cc.shape)]

    def _subpeak(line: np.ndarray, idx: int) -> float:
        n = int(line.shape[0])
        ym, y0, yp = float(line[(idx - 1) % n]), float(line[idx]), float(line[(idx + 1) % n])
        denom = ym - 2.0 * y0 + yp
        delta = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
        val = float(idx) + delta
        return val if val < 0.5 * n else val - float(n)

    dz = _subpeak(cc[:, iy, ix], iz)
    dy = _subpeak(cc[iz, :, ix], iy)
    dx = _subpeak(cc[iz, iy, :], ix)
    t_new = (
        float(tx0.translation_xyz_um[0] - dx * NOM_VOX_66_UM * tx0.scale),
        float(tx0.translation_xyz_um[1] - dy * NOM_VOX_66_UM * tx0.scale),
        float(tx0.translation_xyz_um[2] - dz * NOM_VOX_66_UM * tx0.scale),
    )
    return SimilarityTransform3D(
        matrix_3x3=tx0.matrix_3x3,
        translation_xyz_um=t_new,
        center_xyz_um=tx0.center_xyz_um,
        scale=float(tx0.scale),
        versor_xyzw=tx0.versor_xyzw,
    )



class _ResBlock3D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * self.conv2(self.act(self.conv1(x)))


class ResNet3DSRLite(nn.Module):
    """Compact 3D residual super-resolution network predicting high-frequency residual over 3D tricubic input."""

    def __init__(self, channels: int = 16, num_blocks: int = 4) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Conv3d(1, channels, kernel_size=3, padding=1), nn.LeakyReLU(0.1, inplace=True))
        self.body = nn.Sequential(*[_ResBlock3D(channels) for _ in range(num_blocks)])
        self.tail = nn.Conv3d(channels, 1, kernel_size=3, padding=1)
        nn.init.normal_(self.tail.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x_tricubic_norm: torch.Tensor) -> torch.Tensor:
        return x_tricubic_norm + self.tail(self.body(self.head(x_tricubic_norm)))


def _normalize_pair_stats(inp: np.ndarray, tgt: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray], float, float]:
    """Z-score normalise `inp` (and `tgt` when provided) using `inp`'s robust [P2, P98] statistics."""
    lo, hi = np.percentile(inp, [2.0, 98.0])
    sub = np.clip(inp, lo, hi)
    mu = float(np.mean(sub))
    sd = max(float(np.std(sub)), 1e-8)
    inp_n = ((inp.astype(np.float32) - mu) / sd).astype(np.float32)
    tgt_n = ((tgt.astype(np.float32) - mu) / sd).astype(np.float32) if tgt is not None else None
    return inp_n, tgt_n, mu, sd


def _build_training_pair_for_regime(
    hr_vol: np.ndarray,
    real_lr_on_hr: np.ndarray,
    regime: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate `(lr_upsampled_on_hr_grid, hr_target)` for one of the 4 Task T1 training regimes."""
    if regime == "synthetic_clean":
        lr_up = synthesize_degraded_lr_from_hr(
            hr_vol,
            true_scale_ratio=TRUE_RATIO_2P026X,
            with_noise=False,
            registration_jitter_hr_vox=0.0,
            seed=seed,
            return_on_hr_grid=True,
        )
        return lr_up, hr_vol
    if regime == "synthetic_noisy":
        lr_up = synthesize_degraded_lr_from_hr(
            hr_vol,
            true_scale_ratio=TRUE_RATIO_2P026X,
            with_noise=True,
            noise_sigma_rel=0.035,
            registration_jitter_hr_vox=0.0,
            seed=seed,
            return_on_hr_grid=True,
        )
        return lr_up, hr_vol
    if regime == "synthetic_jittered":
        lr_up = synthesize_degraded_lr_from_hr(
            hr_vol,
            true_scale_ratio=TRUE_RATIO_2P026X,
            with_noise=True,
            noise_sigma_rel=0.035,
            registration_jitter_hr_vox=2.5,
            seed=seed,
            return_on_hr_grid=True,
        )
        return lr_up, hr_vol
    if regime == "real_paired":
        # Match first two moments of real_lr_on_hr to hr_vol on the training slab so L1 loss trains structure, not turret gain offset
        lo_l, hi_l = np.percentile(real_lr_on_hr, [2.0, 98.0])
        lo_h, hi_h = np.percentile(hr_vol, [2.0, 98.0])
        mu_l, sd_l = float(np.mean(np.clip(real_lr_on_hr, lo_l, hi_l))), max(float(np.std(np.clip(real_lr_on_hr, lo_l, hi_l))), 1e-8)
        mu_h, sd_h = float(np.mean(np.clip(hr_vol, lo_h, hi_h))), max(float(np.std(np.clip(hr_vol, lo_h, hi_h))), 1e-8)
        lr_cal = ((real_lr_on_hr - mu_l) * (sd_h / sd_l) + mu_h).astype(np.float32)
        return lr_cal, hr_vol
    raise ValueError(f"Unknown T1 regime: {regime}")


def _train_resnet3d_sr(
    train_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    val_pair: Tuple[np.ndarray, np.ndarray],
    seed: int,
    steps: int = 120,
    patch_size: int = 32,
    batch_size: int = 2,
    weights_path: Optional[Path] = None,
) -> ResNet3DSRLite:
    """Train a `ResNet3DSRLite` 3D CNN with L1 + 3D-FFT amplitude loss and validation checkpoint selection."""
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    norm_train = []
    for x_in, y_tg in train_pairs:
        xn, yn, _, _ = _normalize_pair_stats(x_in, y_tg)
        assert yn is not None
        norm_train.append((xn, yn))

    vx_n, vy_n, _, _ = _normalize_pair_stats(val_pair[0], val_pair[1])
    assert vy_n is not None
    # Central 64^3 validation crop for fast checkpoint selection
    vz0 = (vx_n.shape[0] - 64) // 2
    vy0 = (vx_n.shape[1] - 64) // 2
    vx0 = (vx_n.shape[2] - 64) // 2
    val_x_t = torch.from_numpy(vx_n[vz0 : vz0 + 64, vy0 : vy0 + 64, vx0 : vx0 + 64])[None, None]
    val_y_t = torch.from_numpy(vy_n[vz0 : vz0 + 64, vy0 : vy0 + 64, vx0 : vx0 + 64])[None, None]

    model = ResNet3DSRLite(channels=16, num_blocks=4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=2e-4)

    best_val_l1 = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ps = int(patch_size)
    for step in range(1, int(steps) + 1):
        model.train()
        opt.zero_grad()
        bx, by = [], []
        for _ in range(int(batch_size)):
            xn, yn = norm_train[int(rng.integers(0, len(norm_train)))]
            z0 = int(rng.integers(0, xn.shape[0] - ps + 1))
            y0 = int(rng.integers(0, xn.shape[1] - ps + 1))
            x0 = int(rng.integers(0, xn.shape[2] - ps + 1))
            px = xn[z0 : z0 + ps, y0 : y0 + ps, x0 : x0 + ps].copy()
            py = yn[z0 : z0 + ps, y0 : y0 + ps, x0 : x0 + ps].copy()
            # Random 3D flip augmentation
            for ax in (0, 1, 2):
                if bool(rng.integers(0, 2)):
                    px = np.flip(px, axis=ax).copy()
                    py = np.flip(py, axis=ax).copy()
            bx.append(px[None])
            by.append(py[None])

        tx = torch.from_numpy(np.stack(bx, axis=0))
        ty = torch.from_numpy(np.stack(by, axis=0))
        pred = model(tx)
        l_pix = F.smooth_l1_loss(pred, ty, beta=0.1)
        # 3D focal/spectral amplitude consistency + mean mass conservation
        f_pred = torch.fft.rfftn(pred, dim=(-3, -2, -1)).abs()
        f_tgt = torch.fft.rfftn(ty, dim=(-3, -2, -1)).abs()
        l_fft = F.l1_loss(torch.log1p(f_pred), torch.log1p(f_tgt))
        l_mass = (pred.mean(dim=(-3, -2, -1)) - ty.mean(dim=(-3, -2, -1))).abs().mean()
        loss = l_pix + 0.05 * l_fft + 0.20 * l_mass
        loss.backward()
        opt.step()
        sched.step()

        if step % 30 == 0 or step == int(steps):
            model.eval()
            with torch.no_grad():
                vp = model(val_x_t)
                vl = float(F.l1_loss(vp, val_y_t).item())
                if vl < best_val_l1:
                    best_val_l1 = vl
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    if weights_path is not None:
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "seed": int(seed), "best_val_l1": best_val_l1}, weights_path)
    return model


def _predict_resnet3d_sr(model: ResNet3DSRLite, lr_tricubic_on_hr: np.ndarray) -> np.ndarray:
    xn, _, mu, sd = _normalize_pair_stats(lr_tricubic_on_hr, None)
    with torch.no_grad():
        out_n = model(torch.from_numpy(xn)[None, None])[0, 0].cpu().numpy()
    return (out_n * sd + mu).astype(np.float32)


def run_t1_suite(
    cache_dir: Path,
    out_dir: Path,
    results_json: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    train_steps: int = 90,
    min_interval_sec: float = 0.45,
    stages: Sequence[str] = ("all",),
    regimes_filter: Optional[Sequence[str]] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """Stream split blocks, calibrate frozen train 7-DOF, audit noise floors/ceilings, and run T1 baselines."""
    sdir = cache_dir / "t1_multiblock_float32"
    sdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    wdir = out_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    audit_ckpt = out_dir / "t1_audit_and_classical_ckpt.json"

    do_stream = "all" in stages or "stream" in stages
    do_audit = "all" in stages or "audit" in stages
    do_neural = "all" in stages or "neural" in stages

    split_specs = [
        ("train_z1_core", (960, 1088), (900, 1028), (1140, 1268)),
        ("val_core", (1431, 1559), (1140, 1268), (1140, 1268)),
        ("test_06_c", (1819, 1883), (932, 996), (1188, 1252)),
        ("test_09_c", (1819, 1883), (1188, 1252), (932, 996)),
        ("test_13_c", (1819, 1883), (1478, 1542), (932, 996)),
    ]

    blocks_loaded: Dict[str, Dict[str, Any]] = {}
    for bname, zr, yr, xr in split_specs:
        hr_h5 = sdir / f"{bname}_169066_hr.h5"
        lr_h5 = sdir / f"{bname}_169067_lr.h5"
        if do_stream or not hr_h5.is_file() or not lr_h5.is_file():
            print(f"[Stream T1] {bname}: HR z={zr} y={yr} x={xr} ...", flush=True)
            stream_zenodo_savu_subvolume_to_h5(
                ZENODO_169066_URL,
                SAVU_TOMO_DS,
                hr_h5,
                z_range=zr,
                y_range=yr,
                x_range=xr,
                stride=1,
                nominal_voxel_um=NOM_VOX_66_UM,
                min_interval_sec=min_interval_sec,
            )
            lzr, lyr, lxr = _hr_box_to_lr_box_169067(zr, yr, xr, pad_lr_vox=14)
            stream_zenodo_savu_subvolume_to_h5(
                ZENODO_169067_URL,
                SAVU_TOMO_DS,
                lr_h5,
                z_range=lzr,
                y_range=lyr,
                x_range=lxr,
                stride=1,
                nominal_voxel_um=NOM_VOX_67_UM,
                min_interval_sec=min_interval_sec,
            )
        hr_arr, hr_orig = _load_streamed_vol_and_origin_um(hr_h5, NOM_VOX_66_UM)
        lr_arr, lr_orig = _load_streamed_vol_and_origin_um(lr_h5, NOM_VOX_67_UM)
        blocks_loaded[bname] = {"hr": hr_arr, "hr_orig": hr_orig, "lr": lr_arr, "lr_orig": lr_orig}

    t10_hr_h5 = cache_dir / "t1_fullres_test10" / "169066_test10_256cube_float32.h5"
    t10_lr_h5 = cache_dir / "t1_fullres_test10" / "169067_test10_160cube_float32.h5"
    if not t10_hr_h5.is_file() or not t10_lr_h5.is_file():
        stream_zenodo_savu_subvolume_to_h5(
            ZENODO_169066_URL, SAVU_TOMO_DS, t10_hr_h5, z_range=(1723, 1979), y_range=(1140, 1396), x_range=(1140, 1396), stride=1, nominal_voxel_um=NOM_VOX_66_UM, min_interval_sec=min_interval_sec
        )
        stream_zenodo_savu_subvolume_to_h5(
            ZENODO_169067_URL, SAVU_TOMO_DS, t10_lr_h5, z_range=(1330, 1490), y_range=(1182, 1342), x_range=(1182, 1342), stride=1, nominal_voxel_um=NOM_VOX_66_UM * 2.0, min_interval_sec=min_interval_sec
        )
    t10_hr, t10_hr_orig = _load_streamed_vol_and_origin_um(t10_hr_h5, NOM_VOX_66_UM)
    t10_lr, t10_lr_orig = _load_streamed_vol_and_origin_um(t10_lr_h5, NOM_VOX_67_UM)

    if tuple(stages) == ("stream",):
        return {"status": "stream_complete", "num_streamed_blocks": len(blocks_loaded) + 1}

    tx_ckpt = out_dir / "t1_frozen_train_7dof.json"
    if tx_ckpt.is_file():
        tx_d = json.loads(tx_ckpt.read_text(encoding="utf-8"))
        global_tx = SimilarityTransform3D(
            matrix_3x3=tuple(tuple(float(v) for v in row) for row in tx_d["matrix_3x3"]),  # type: ignore[arg-type]
            translation_xyz_um=tuple(float(v) for v in tx_d["translation_xyz_um"]),  # type: ignore[arg-type]
            center_xyz_um=tuple(float(v) for v in tx_d["center_xyz_um"]),  # type: ignore[arg-type]
            scale=float(tx_d["scale"]),
            versor_xyzw=tuple(float(v) for v in tx_d["versor_xyzw"]) if tx_d.get("versor_xyzw") is not None else None,  # type: ignore[arg-type]
        )
    else:
        print("[Register T1] Fitting single frozen global 7-DOF transform strictly on training slab + train_z1_core ...", flush=True)
        global_tx = _fit_global_train_7dof(
            blocks_loaded["train_z1_core"]["hr"],
            blocks_loaded["train_z1_core"]["hr_orig"],
            blocks_loaded["train_z1_core"]["lr"],
            blocks_loaded["train_z1_core"]["lr_orig"],
            cache_dir=cache_dir,
        )
        tx_ckpt.write_text(
            json.dumps(
                {
                    "matrix_3x3": [list(r) for r in global_tx.matrix_3x3],
                    "translation_xyz_um": list(global_tx.translation_xyz_um),
                    "center_xyz_um": list(global_tx.center_xyz_um),
                    "scale": float(global_tx.scale),
                    "versor_xyzw": list(global_tx.versor_xyzw) if global_tx.versor_xyzw is not None else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    for bname, bd in blocks_loaded.items():
        bd["lr_tricubic"] = _resample_lr_to_hr_global(
            bd["lr"], bd["lr_orig"], bd["hr"].shape, bd["hr_orig"], global_tx, interp="tricubic"
        )
        bd["lr_linear"] = _resample_lr_to_hr_global(
            bd["lr"], bd["lr_orig"], bd["hr"].shape, bd["hr_orig"], global_tx, interp="linear"
        )

    t10_lr_tricubic = _resample_lr_to_hr_global(
        t10_lr, t10_lr_orig, t10_hr.shape, t10_hr_orig, global_tx, interp="tricubic"
    )
    t10_lr_linear = _resample_lr_to_hr_global(
        t10_lr, t10_lr_orig, t10_hr.shape, t10_hr_orig, global_tx, interp="linear"
    )

    test_blocks: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]] = []
    for q_idx, (z0, y0, x0) in enumerate(
        [(32, 32, 32), (32, 160, 160), (160, 32, 160), (160, 160, 32), (32, 32, 160)]
    ):
        test_blocks.append(
            (
                f"test_10_q{q_idx}",
                t10_hr[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                t10_lr_tricubic[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                t10_lr_linear[z0 : z0 + 64, y0 : y0 + 64, x0 : x0 + 64].copy(),
                (1254.5 - float(1140 + y0), 1254.5 - float(1140 + x0)),
            )
        )
    test_yx_starts = {"test_06_c": (932, 1188), "test_09_c": (1188, 932), "test_13_c": (1478, 932)}
    for bname in ("test_06_c", "test_09_c", "test_13_c"):
        bd = blocks_loaded[bname]
        ys0, xs0 = test_yx_starts[bname]
        test_blocks.append((bname, bd["hr"], bd["lr_tricubic"], bd["lr_linear"], (1254.5 - float(ys0), 1254.5 - float(xs0))))

    metric_keys = (
        "psnr_db",
        "fringe_masked_psnr_db",
        "bandlimited_psnr_db",
        "ssim",
        "fsc_0p5_cyc_per_vox",
        "fsc_auc",
        "pore_iou",
        "porosity_abs_err",
        "d_eff_rel_err",
        "tortuosity_rel_err",
        "ssa_rel_err",
        "threshold_sens_d_eff_rel_err_span",
        "threshold_sens_porosity_abs_err_span",
    )

    def _agg_block_metrics(per_blk: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        vals = {k: [m[k] for m in per_blk.values() if k in m and np.isfinite(m[k])] for k in metric_keys}
        return {
            "num_blocks": len(per_blk),
            "mean": {k: round(float(np.mean(v)), 4) for k, v in vals.items() if v},
            "std": {k: round(float(np.std(v)), 4) for k, v in vals.items() if v},
            "bootstrap_ci95": {
                k: {kk: round(vv, 4) for kk, vv in bootstrap_ci_95(v, n_boot=1000).items()}
                for k, v in vals.items()
                if v
            },
            "per_block": {bk: {mk: round(float(mv), 5) for mk, mv in bm.items()} for bk, bm in per_blk.items()},
        }

    if do_audit or not audit_ckpt.is_file():
        print("[Audit T1] Computing attainable ceilings, noise floors, cleanup & classical baselines across N=8 test blocks ...", flush=True)
        ceil_adj_slice: Dict[str, Dict[str, float]] = {}
        ceil_syn_oracle: Dict[str, Dict[str, float]] = {}
        cleanup_dering: Dict[str, Dict[str, float]] = {}
        cleanup_fringe_guard: Dict[str, Dict[str, float]] = {}
        ref_transport_across_blocks: List[Dict[str, float]] = []
        tricubic_per_block: Dict[str, Dict[str, float]] = {}
        lanczos_per_block: Dict[str, Dict[str, float]] = {}
        tv_per_block: Dict[str, Dict[str, float]] = {}

        blk_ckpt_path = out_dir / "t1_audit_per_block_ckpt.json"
        blk_ckpt: Dict[str, Dict[str, Any]] = (
            json.loads(blk_ckpt_path.read_text(encoding="utf-8")) if blk_ckpt_path.is_file() else {}
        )

        for b_id, hr_b, tri_b, lin_b, ring_c_yx in test_blocks:
            rec = blk_ckpt.get(b_id, {})
            if all(k in rec for k in ("adj", "syn", "dering", "fg", "tri", "lan", "tv")):
                print(f"  [Audit/Classical] block={b_id} (checkpoint reused)", flush=True)
                ceil_adj_slice[b_id] = rec["adj"]
                ceil_syn_oracle[b_id] = rec["syn"]
                cleanup_dering[b_id] = rec["dering"]
                cleanup_fringe_guard[b_id] = rec["fg"]
                tricubic_per_block[b_id] = rec["tri"]
                lanczos_per_block[b_id] = rec["lan"]
                tv_per_block[b_id] = rec["tv"]
                ref_transport_across_blocks.append(
                    {k: rec["adj"][k] for k in ("porosity_ref", "d_eff_mean_ref", "tortuosity_mean_ref", "ssa_inv_m_ref")}
                )
                continue

            if all(k in rec for k in ("adj", "syn", "dering", "fg")):
                print(f"  [Audit/Classical] block={b_id} (reusing HR ceilings/cleanup, computing classical) ...", flush=True)
                ceil_adj_slice[b_id] = rec["adj"]
                ceil_syn_oracle[b_id] = rec["syn"]
                cleanup_dering[b_id] = rec["dering"]
                cleanup_fringe_guard[b_id] = rec["fg"]
                ref_transport_across_blocks.append(
                    {k: rec["adj"][k] for k in ("porosity_ref", "d_eff_mean_ref", "tortuosity_mean_ref", "ssa_inv_m_ref")}
                )
            else:
                print(f"  [Audit/Classical] block={b_id} ...", flush=True)
                adj = 0.5 * (np.roll(hr_b, 1, axis=0) + np.roll(hr_b, -1, axis=0))
                adj[0], adj[-1] = hr_b[1], hr_b[-2]
                m_adj = evaluate_bundles(
                    "t1", {"pred": adj}, {"pred": hr_b}, method_name="Ceiling_AdjacentSlice", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
                )["metrics"]
                ceil_adj_slice[b_id] = m_adj
                ref_transport_across_blocks.append(
                    {
                        "porosity_ref": m_adj["porosity_ref"],
                        "d_eff_mean_ref": m_adj["d_eff_mean_ref"],
                        "tortuosity_mean_ref": m_adj["tortuosity_mean_ref"],
                        "ssa_inv_m_ref": m_adj["ssa_inv_m_ref"],
                    }
                )

                syn_oracle = synthesize_degraded_lr_from_hr(
                    hr_b, true_scale_ratio=TRUE_RATIO_2P026X, with_noise=False, registration_jitter_hr_vox=0.0, seed=42, return_on_hr_grid=True
                )
                ceil_syn_oracle[b_id] = evaluate_bundles(
                    "t1", {"pred": syn_oracle}, {"pred": hr_b}, method_name="Ceiling_SyntheticOracle", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
                )["metrics"]

                hr_dering_raw, _ = remove_rings_polar_conservative(hr_b, center_yx=ring_c_yx)
                hr_dering = np.asarray(hr_dering_raw, dtype=np.float32)
                cleanup_dering[b_id] = evaluate_bundles(
                    "t1", {"pred": hr_dering}, {"pred": hr_b}, method_name="PolarDeRing", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
                )["metrics"]
                lap_abs = np.abs(laplace(gaussian_filter(hr_dering, sigma=0.8)))
                fg = hr_dering + 0.5 * lap_abs.astype(np.float32)
                cleanup_fringe_guard[b_id] = evaluate_bundles(
                    "t1", {"pred": fg}, {"pred": hr_b}, method_name="DeRing_FringeGuard", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
                )["metrics"]

            tricubic_per_block[b_id] = evaluate_bundles(
                "t1", {"pred": tri_b}, {"pred": hr_b}, method_name="Tricubic-3D", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=True, bootstrap_samples=0
            )["metrics"]
            lr_native = lin_b[::2, ::2, ::2]
            lan_b = lanczos_upsample_3d(lr_native, target_shape_zyx=hr_b.shape)
            lanczos_per_block[b_id] = evaluate_bundles(
                "t1", {"pred": lan_b}, {"pred": hr_b}, method_name="Lanczos-3D", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
            )["metrics"]
            tv_b = tv_deconv_upsample_3d(lr_native, target_shape_zyx=hr_b.shape, n_iter=12)
            tv_per_block[b_id] = evaluate_bundles(
                "t1", {"pred": tv_b}, {"pred": hr_b}, method_name="TV-Deconv-3D", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=True, bootstrap_samples=0
            )["metrics"]

            blk_ckpt[b_id] = {
                "adj": {k: float(v) for k, v in ceil_adj_slice[b_id].items()},
                "syn": {k: float(v) for k, v in ceil_syn_oracle[b_id].items()},
                "dering": {k: float(v) for k, v in cleanup_dering[b_id].items()},
                "fg": {k: float(v) for k, v in cleanup_fringe_guard[b_id].items()},
                "tri": {k: float(v) for k, v in tricubic_per_block[b_id].items()},
                "lan": {k: float(v) for k, v in lanczos_per_block[b_id].items()},
                "tv": {k: float(v) for k, v in tv_per_block[b_id].items()},
            }
            blk_ckpt_path.write_text(json.dumps(blk_ckpt, indent=1), encoding="utf-8")

        ref_summary = {
            k: {
                "mean": round(float(np.mean([r[k] for r in ref_transport_across_blocks])), 4),
                "std": round(float(np.std([r[k] for r in ref_transport_across_blocks])), 4),
            }
            for k in ("porosity_ref", "d_eff_mean_ref", "tortuosity_mean_ref", "ssa_inv_m_ref")
        }
        audit_data = {
            "reference_transport_across_8_test_blocks": ref_summary,
            "attainable_ceilings_and_noise_floors": {
                "adjacent_slice_noise_and_fringe_floor": _agg_block_metrics(ceil_adj_slice),
                "zero_shift_synthetic_2p026x_oracle": _agg_block_metrics(ceil_syn_oracle),
            },
            "cleanup_sensitivity_32bit_8blocks": {
                "conservative_polar_dering": _agg_block_metrics(cleanup_dering),
                "dering_plus_aggressive_fringe_guard": _agg_block_metrics(cleanup_fringe_guard),
            },
            "classical_baselines_8blocks": {
                "Tricubic-3D": _agg_block_metrics(tricubic_per_block),
                "Lanczos-3D": _agg_block_metrics(lanczos_per_block),
                "TV-Deconv-3D": _agg_block_metrics(tv_per_block),
            },
        }
        audit_ckpt.write_text(json.dumps(audit_data, indent=2), encoding="utf-8")
        if not do_neural:
            return audit_data
    else:
        audit_data = json.loads(audit_ckpt.read_text(encoding="utf-8"))
        # Warm _REF_TRANSPORT_CACHE on the 8 reference test blocks so neural evaluation solves only pred_b!
        for b_id, hr_b, _, _, _ in test_blocks:
            _ = evaluate_bundles(
                "t1", {"pred": hr_b}, {"pred": hr_b}, method_name="WarmCache", voxel_size_um=CAL_VOX_66_UM, report_threshold_sensitivity=False, bootstrap_samples=0
            )

    all_regimes = ("synthetic_clean", "synthetic_noisy", "synthetic_jittered", "real_paired")
    neural_results: Dict[str, Any] = {}

    for regime in all_regimes:
        reg_ckpt = out_dir / f"t1_neural_{regime}_ckpt.json"
        if reg_ckpt.is_file() and (regimes_filter is not None and regime not in regimes_filter):
            neural_results[regime] = json.loads(reg_ckpt.read_text(encoding="utf-8"))
            continue
        if regimes_filter is not None and regime not in regimes_filter:
            continue
        if resume and reg_ckpt.is_file():
            print(f"[Neural T1] Reusing checkpoint {reg_ckpt.name}", flush=True)
            neural_results[regime] = json.loads(reg_ckpt.read_text(encoding="utf-8"))
            continue

        print(f"[Neural T1] Training ResNet3D-SR ({regime}) across seeds {list(seeds)} ...", flush=True)
        per_seed_agg: Dict[str, Any] = {}
        pooled_vals: Dict[str, List[float]] = {k: [] for k in metric_keys}
        seed_means: Dict[str, List[float]] = {k: [] for k in metric_keys}

        for seed in seeds:
            tr0 = _build_training_pair_for_regime(
                blocks_loaded["train_z1_core"]["hr"][:64], blocks_loaded["train_z1_core"]["lr_tricubic"][:64], regime, int(seed)
            )
            tr1 = _build_training_pair_for_regime(
                blocks_loaded["train_z1_core"]["hr"][64:], blocks_loaded["train_z1_core"]["lr_tricubic"][64:], regime, int(seed) + 1000
            )
            val_p = _build_training_pair_for_regime(
                blocks_loaded["val_core"]["hr"], blocks_loaded["val_core"]["lr_tricubic"], regime, int(seed) + 2000
            )
            w_pt = wdir / f"t1_resnet3d_sr_{regime}_seed{int(seed)}.pt"
            model = _train_resnet3d_sr(
                [tr0, tr1], val_p, seed=int(seed), steps=train_steps, patch_size=32, batch_size=2, weights_path=w_pt
            )

            seed_blk_metrics: Dict[str, Dict[str, float]] = {}
            for b_id, hr_b, tri_b, _, _ in test_blocks:
                pred_b = _predict_resnet3d_sr(model, tri_b)
                ev_m = evaluate_bundles(
                    "t1",
                    {"pred": pred_b},
                    {"pred": hr_b},
                    method_name=f"ResNet3D-SR_{regime}_seed{int(seed)}",
                    voxel_size_um=CAL_VOX_66_UM,
                    report_threshold_sensitivity=False,
                    bootstrap_samples=0,
                )["metrics"]
                seed_blk_metrics[b_id] = ev_m
                for k in metric_keys:
                    if k in ev_m and np.isfinite(ev_m[k]):
                        pooled_vals[k].append(float(ev_m[k]))

            s_agg = _agg_block_metrics(seed_blk_metrics)
            per_seed_agg[str(seed)] = s_agg
            for k in metric_keys:
                if k in s_agg["mean"]:
                    seed_means[k].append(float(s_agg["mean"][k]))

        reg_summary = {
            "num_seeds": len(seeds),
            "num_test_blocks": len(test_blocks),
            "mean": {k: round(float(np.mean(v)), 4) for k, v in pooled_vals.items() if v},
            "std_pooled_blocks_and_seeds": {k: round(float(np.std(v)), 4) for k, v in pooled_vals.items() if v},
            "std_across_seeds": {k: round(float(np.std(v)), 4) for k, v in seed_means.items() if v},
            "bootstrap_ci95": {
                k: {kk: round(vv, 4) for kk, vv in bootstrap_ci_95(v, n_boot=1000).items()}
                for k, v in pooled_vals.items()
                if v
            },
            "per_seed": per_seed_agg,
        }
        reg_ckpt.write_text(json.dumps(reg_summary, indent=2), encoding="utf-8")
        neural_results[regime] = reg_summary

    for regime in all_regimes:
        reg_ckpt = out_dir / f"t1_neural_{regime}_ckpt.json"
        if regime not in neural_results and reg_ckpt.is_file():
            neural_results[regime] = json.loads(reg_ckpt.read_text(encoding="utf-8"))

    payload = {
        "execution_status": "EXECUTED_MULTIBLOCK_32BIT_FLOAT32_WITH_4REGIME_3SEED_NEURAL_BASELINES",
        "track": "2p026x",
        "hr_scan": "169066",
        "lr_scan": "169067",
        "calibrated_hr_voxel_um": CAL_VOX_66_UM,
        "frozen_train_7dof_scale_factor": round(float(global_tx.scale), 6),
        "frozen_train_7dof_true_ratio": round(2.0 / float(global_tx.scale), 5),
        "num_test_blocks": len(test_blocks),
        "test_block_ids": [b[0] for b in test_blocks],
        **audit_data,
        "neural_resnet3d_sr_4regimes_3seeds": neural_results,
    }
    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-block 32-bit T1 ceilings, noise floors, and 4-regime neural baselines.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/zenodo_streamed"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/t1_neural_baselines"))
    parser.add_argument("--results-json", type=Path, default=Path("paper/executed_t1_neural_and_noisefloor_results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--steps", type=int, default=90)
    parser.add_argument("--stage", type=str, nargs="+", default=["all"], choices=["stream", "audit", "neural", "all"])
    parser.add_argument(
        "--regimes",
        type=str,
        nargs="+",
        default=None,
        choices=["synthetic_clean", "synthetic_noisy", "synthetic_jittered", "real_paired"],
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    rep = run_t1_suite(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        results_json=args.results_json,
        seeds=args.seeds,
        train_steps=args.steps,
        stages=args.stage,
        regimes_filter=args.regimes,
        resume=bool(args.resume),
    )
    print(json.dumps({"status": rep.get("execution_status", rep.get("status", "ok"))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
