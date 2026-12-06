"""Task T3 cross-beamline registration baseline suite (I13-2 169067 <-> DIAD k11-43334, gated on Stage 0C).

Executes and scores the Task T3 registration baselines in increasing complexity order:
  1. Nominal Header (`nominal_header`, single run): zero-optimisation nominal voxel-size identity baseline.
  2. 3-DOF Rigid (`3dof_rigid_nmi`, multi-seed): histogram-matched Mattes mutual information rigid registration.
  3. 7-DOF NMI (`7dof_similarity_nmi`, multi-seed): histogram-matched Mattes mutual information similarity registration
     without exterior fiducial masking (testing intensity-only similarity against Stage 0C fiducial verification).
  4. Deformable registration: built-in 3D Diffeomorphic Demons (`demons_deformable`, single run) plus an optional
     external `VoxelMorph` CLI displacement-field adapter (`--voxelmorph-cmd`) when installed.

Every baseline is evaluated via `multimodal_benchmark.evaluator.evaluate_bundles("t3", ...)` on:
  - Geometric metrics: held-out fiducial Target Registration Error (TRE mean, median, P95 in um), isotropic voxel-scale
    error (%), and 2x2x2 pellet octant residual drift (um).
  - Physical metrics (`OpenImpala`): porosity error, tortuosity factor relative error, and effective diffusivity
    relative error on the overlapping registered sub-volume crop.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

from multimodal_benchmark.evaluator import evaluate_bundles
from registration.cross_beamline_audit import match_histograms_masked
from registration.diad_correlative import read_savu_or_zyx_slab
from registration.i13_ladder import (
    SimilarityTransform3D,
    register_3d_similarity,
    resample_moving_to_fixed_zyx,
)

DEFAULT_SEEDS: Tuple[int, ...] = (42, 137, 2026)


def _dict_to_similarity_transform(d: Mapping[str, Any]) -> SimilarityTransform3D:
    from basecoat import SimilarityTransform3D as BasecoatSimilarityTransform3D

    if "matrix_3x3" in d:
        return SimilarityTransform3D(
            matrix_3x3=tuple(tuple(float(x) for x in row) for row in d["matrix_3x3"]),  # type: ignore[arg-type]
            translation_xyz_um=tuple(float(v) for v in d["translation_xyz_um"]),  # type: ignore[arg-type]
            center_xyz_um=tuple(float(v) for v in d["center_xyz_um"]),  # type: ignore[arg-type]
            scale=float(d["scale"]),
            versor_xyzw=tuple(float(v) for v in d.get("versor_xyzw", (0.0, 0.0, 0.0, 1.0))),  # type: ignore[arg-type]
        )
    bc = BasecoatSimilarityTransform3D.from_euler_xyz(
        euler_xyz_rad=[float(v) for v in d.get("euler_xyz_rad", (0.0, 0.0, 0.0))],
        scale=float(d.get("scale", 1.0)),
        translation_xyz=[float(v) for v in d.get("translation_xyz_um", (0.0, 0.0, 0.0))],
        center_xyz=[float(v) for v in d.get("center_xyz_um", (0.0, 0.0, 0.0))],
        from_space="diad_xct",
        to_space="i13_xct",
        unit="um",
    )
    return SimilarityTransform3D.from_basecoat(bc)


def build_t3_reference_bundle_from_stage0c(
    stage0c_yaml: Path | str,
    fixed_diad_zyx: np.ndarray,
    diad_spacing_zyx_um: Tuple[float, float, float] = (0.54, 0.54, 0.54),
    fiducial_mask_zyx: Optional[np.ndarray] = None,
    max_fiducial_points: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Construct a Task T3 reference bundle from Stage 0C `stage0c_cross_beamline_regions.yaml`."""
    doc = yaml.safe_load(Path(stage0c_yaml).read_text(encoding="utf-8"))
    fid_tx = _dict_to_similarity_transform(doc["fiducial_transform"])
    pel_tx = _dict_to_similarity_transform(doc.get("global_pellet_transform", doc["fiducial_transform"]))

    sz, sy, sx = [float(v) for v in diad_spacing_zyx_um]
    nz, ny, nx = fixed_diad_zyx.shape

    if fiducial_mask_zyx is not None and np.any(fiducial_mask_zyx > 0):
        zz, yy, xx = np.where(fiducial_mask_zyx > 0)
        rng = np.random.default_rng(seed)
        if zz.size > max_fiducial_points:
            sel = rng.choice(zz.size, size=max_fiducial_points, replace=False)
            zz, yy, xx = zz[sel], yy[sel], xx[sel]
        fid_pts_xyz = np.column_stack([xx * sx, yy * sy, zz * sz]).astype(np.float64)
    else:
        # Deterministic cylindrical exterior ring landmarks when an explicit fiducial mask is omitted
        angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        z_levels = np.linspace(0.15 * (nz - 1) * sz, 0.85 * (nz - 1) * sz, 8)
        cx_um, cy_um = 0.5 * (nx - 1) * sx, 0.5 * (ny - 1) * sy
        rad_um = 0.42 * min(nx * sx, ny * sy)
        pts_list = [[cx_um + rad_um * np.cos(a), cy_um + rad_um * np.sin(a), zl] for zl in z_levels for a in angles]
        fid_pts_xyz = np.asarray(pts_list[:max_fiducial_points], dtype=np.float64)

    ref_mapped_fid = fid_tx.transform_points_xyz_um(fid_pts_xyz)

    # 2x2x2 pellet octant centres from certified + rejected octant bboxes (or regular 2x2x2 grid fallback)
    oct_entries = list(doc.get("certified_octants", [])) + list(doc.get("rejected_octants", []))
    if oct_entries:
        oct_pts = []
        for entry in oct_entries:
            z0, z1, y0, y1, x0, x1 = [float(v) for v in entry["bbox_zyx"]]
            oct_pts.append([0.5 * (x0 + x1) * sx, 0.5 * (y0 + y1) * sy, 0.5 * (z0 + z1) * sz])
        oct_centers_xyz = np.asarray(oct_pts, dtype=np.float64)
    else:
        oct_centers_xyz = np.asarray(
            [
                [(0.25 + 0.5 * ix) * (nx - 1) * sx, (0.25 + 0.5 * iy) * (ny - 1) * sy, (0.25 + 0.5 * iz) * (nz - 1) * sz]
                for iz in (0, 1)
                for iy in (0, 1)
                for ix in (0, 1)
            ],
            dtype=np.float64,
        )
    ref_mapped_oct = pel_tx.transform_points_xyz_um(oct_centers_xyz)

    return {
        "fiducial_points_xyz_um": fid_pts_xyz,
        "mapped_fiducials_xyz_um": ref_mapped_fid,
        "scale": np.float64(fid_tx.scale),
        "pellet_octants_xyz_um": oct_centers_xyz,
        "mapped_octants_xyz_um": ref_mapped_oct,
        "pred": np.asarray(fixed_diad_zyx, dtype=np.float32),
        "_calibrated_voxel_size_um": np.float64(diad_spacing_zyx_um[0]),
    }


def _run_diffeomorphic_demons_3d(
    fixed_zyx: np.ndarray,
    moving_zyx: np.ndarray,
    spacing_zyx_um: Tuple[float, float, float],
    points_xyz_um: np.ndarray,
    octant_points_xyz_um: np.ndarray,
    num_iterations: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 3D Diffeomorphic Demons displacement field on top of 7-DOF similarity alignment via SimpleITK."""
    import SimpleITK as sitk

    sz, sy, sx = [float(v) for v in spacing_zyx_um]
    # Normalise synchrotron linear attenuation (~1e-4) onto [0, 100] so SimpleITK's default
    # IntensityDifferenceThreshold (0.001) does not zero out optical-flow forces.
    p2, p98 = np.percentile(fixed_zyx, [2.0, 98.0])
    span = max(float(p98 - p2), 1e-12)
    fix_scaled = np.clip((np.asarray(fixed_zyx, dtype=np.float32) - float(p2)) * (100.0 / span), -20.0, 120.0)
    mov_scaled = np.clip((np.asarray(moving_zyx, dtype=np.float32) - float(p2)) * (100.0 / span), -20.0, 120.0)

    fix_sc_img = sitk.GetImageFromArray(fix_scaled)
    mov_sc_img = sitk.GetImageFromArray(mov_scaled)
    fix_sc_img.SetSpacing((sx, sy, sz))
    mov_sc_img.SetSpacing((sx, sy, sz))

    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(128)
    matcher.SetNumberOfMatchPoints(16)
    matcher.ThresholdAtMeanIntensityOn()
    mov_matched_sc = matcher.Execute(mov_sc_img, fix_sc_img)

    # Smooth Diffeomorphic Demons displacement field at ~10-12 um scale upsampled to full grid
    sh = max(1, min(fixed_zyx.shape) // 96)
    if sh > 1:
        f_coarse = sitk.Shrink(sitk.DiscreteGaussian(fix_sc_img, sx * sh), [sh, sh, sh])
        m_coarse = sitk.Shrink(sitk.DiscreteGaussian(mov_matched_sc, sx * sh), [sh, sh, sh])
        dem_c = sitk.DiffeomorphicDemonsRegistrationFilter()
        dem_c.SetNumberOfIterations(int(num_iterations))
        dem_c.SetStandardDeviations(1.5)
        disp_c = dem_c.Execute(f_coarse, m_coarse)
        disp_field = sitk.Resample(disp_c, fix_sc_img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64)
    else:
        demons = sitk.DiffeomorphicDemonsRegistrationFilter()
        demons.SetNumberOfIterations(int(num_iterations))
        demons.SetStandardDeviations(1.5)
        disp_field = demons.Execute(fix_sc_img, mov_matched_sc)

    disp_tx = sitk.DisplacementFieldTransform(disp_field)

    raw_mov_img = sitk.GetImageFromArray(np.asarray(moving_zyx, dtype=np.float32))
    raw_fix_img = sitk.GetImageFromArray(np.asarray(fixed_zyx, dtype=np.float32))
    raw_mov_img.SetSpacing((sx, sy, sz))
    raw_fix_img.SetSpacing((sx, sy, sz))

    warped_img = sitk.Resample(
        raw_mov_img,
        raw_fix_img,
        disp_tx,
        sitk.sitkLinear,
        float(np.percentile(moving_zyx, 5.0)),
        sitk.sitkFloat32,
    )
    warped_zyx = sitk.GetArrayFromImage(warped_img).astype(np.float32)

    mapped_fid = np.asarray(
        [disp_tx.TransformPoint((float(p[0]), float(p[1]), float(p[2]))) for p in points_xyz_um],
        dtype=np.float64,
    )
    mapped_oct = np.asarray(
        [disp_tx.TransformPoint((float(p[0]), float(p[1]), float(p[2]))) for p in octant_points_xyz_um],
        dtype=np.float64,
    )
    return warped_zyx, mapped_fid, mapped_oct


def _compute_pellet_transport_bbox(
    shape_zyx: Tuple[int, int, int],
    pellet_mask_zyx: Optional[np.ndarray],
    max_side: int = 56,
) -> Tuple[slice, slice, slice]:
    """Select an interior porous-pellet sub-cube away from exterior capillary air and solid fiducial spheres."""
    nz, ny, nx = [int(v) for v in shape_zyx]
    if nz <= max_side and ny <= max_side and nx <= max_side:
        return (slice(0, nz), slice(0, ny), slice(0, nx))

    if pellet_mask_zyx is not None and np.any(pellet_mask_zyx > 0):
        zz, yy, xx = np.nonzero(pellet_mask_zyx > 0)
        cz, cy, cx = int(np.median(zz)), int(np.median(yy)), int(np.median(xx))
    else:
        cz, cy, cx = nz // 2, ny // 2, nx // 2

    sz = min(nz, int(max_side))
    sy = min(ny, int(max_side))
    sx = min(nx, int(max_side))
    z0 = int(np.clip(cz - sz // 2, 0, nz - sz))
    y0 = int(np.clip(cy - sy // 2, 0, ny - sy))
    x0 = int(np.clip(cx - sx // 2, 0, nx - sx))
    return (slice(z0, z0 + sz), slice(y0, y0 + sy), slice(x0, x0 + sx))


def _calibrate_linear_beer_lambert(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Two-parameter linear Beer-Lambert gain/offset calibration mapping (P25_air, P92_solid) across beamlines."""
    src = np.asarray(source, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    s_air, s_sol = [float(v) for v in np.percentile(src, [25.0, 92.0])]
    r_air, r_sol = [float(v) for v in np.percentile(ref, [25.0, 92.0])]
    gain = (r_sol - r_air) / max(abs(s_sol - s_air), 1e-12)
    return ((src - s_air) * gain + r_air).astype(np.float32)


def _run_voxelmorph_lite_3d(
    fixed_zyx: np.ndarray,
    moving_zyx: np.ndarray,
    pellet_mask_zyx: Optional[np.ndarray],
    spacing_zyx_um: Tuple[float, float, float],
    points_xyz_um: np.ndarray,
    octant_points_xyz_um: np.ndarray,
    seed: int = 42,
    num_steps: int = 45,
    reg_weight: float = 0.35,
    weights_out: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Train a compact 3D unsupervised diffeomorphic VoxelMorph-Lite SVF network per pair/seed.

    Optimises masked multiscale local normalised cross-correlation plus a first-order diffusion
    bending-energy regulariser `reg_weight * ||grad v||_2^2` on a coarse `~12 um` grid, integrates
    the stationary velocity field via 5 scaling-and-squaring steps to guarantee diffeomorphic topology,
    and warps the full-grid `moving_zyx` volume and landmark coordinates.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.ndimage import map_coordinates

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    sz, sy, sx = [float(v) for v in spacing_zyx_um]
    nz, ny, nx = fixed_zyx.shape
    ds = max(1, int(round(max(nz, ny, nx) / 44.0)))

    def _norm(v: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(v, [2.0, 98.0])
        return np.clip((v.astype(np.float32) - float(lo)) / max(float(hi - lo), 1e-8), 0.0, 1.0)

    fix_t = torch.from_numpy(_norm(fixed_zyx))[None, None]
    mov_t = torch.from_numpy(_norm(moving_zyx))[None, None]
    if pellet_mask_zyx is not None and np.any(pellet_mask_zyx > 0):
        msk_t = torch.from_numpy((pellet_mask_zyx > 0).astype(np.float32))[None, None]
    else:
        msk_t = torch.ones_like(fix_t)

    if ds > 1:
        c_shape = (max(16, nz // ds), max(16, ny // ds), max(16, nx // ds))
        fix_c = F.interpolate(fix_t, size=c_shape, mode="trilinear", align_corners=True)
        mov_c = F.interpolate(mov_t, size=c_shape, mode="trilinear", align_corners=True)
        msk_c = (F.interpolate(msk_t, size=c_shape, mode="trilinear", align_corners=True) > 0.25).float()
    else:
        c_shape = (nz, ny, nx)
        fix_c, mov_c, msk_c = fix_t, mov_t, msk_t

    cz, cy, cx = c_shape
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, cz),
        torch.linspace(-1.0, 1.0, cy),
        torch.linspace(-1.0, 1.0, cx),
        indexing="ij",
    )
    id_grid = torch.stack([xx, yy, zz], dim=-1)[None]  # (1, Z, Y, X, 3) in (x, y, z) normalized [-1, 1]

    class _MiniSVFNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(nn.Conv3d(2, 12, 3, padding=1), nn.LeakyReLU(0.2, inplace=True))
            self.enc2 = nn.Sequential(nn.Conv3d(12, 20, 3, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True))
            self.mid = nn.Sequential(nn.Conv3d(20, 20, 3, padding=1), nn.LeakyReLU(0.2, inplace=True))
            self.dec1 = nn.Sequential(nn.Conv3d(32, 12, 3, padding=1), nn.LeakyReLU(0.2, inplace=True))
            self.flow = nn.Conv3d(12, 3, 3, padding=1)
            nn.init.normal_(self.flow.weight, mean=0.0, std=1e-4)
            nn.init.zeros_(self.flow.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.enc1(x)
            e2 = self.mid(self.enc2(e1))
            u2 = F.interpolate(e2, size=e1.shape[2:], mode="trilinear", align_corners=True)
            v = 0.12 * torch.tanh(self.flow(self.dec1(torch.cat([u2, e1], dim=1))))
            return v  # (1, 3, Z, Y, X) in normalized [-1, 1] displacement units (dx, dy, dz)

    def _integrate_svf(v_xyz: torch.Tensor, steps: int = 5) -> torch.Tensor:
        disp = v_xyz / (2**steps)
        for _ in range(steps):
            g = id_grid + disp.permute(0, 2, 3, 4, 1)
            disp = disp + F.grid_sample(disp, g, mode="bilinear", padding_mode="border", align_corners=True)
        return disp

    net = _MiniSVFNet()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    inp_c = torch.cat([fix_c, mov_c], dim=1)

    for _ in range(int(num_steps)):
        opt.zero_grad()
        v = net(inp_c)
        disp = _integrate_svf(v, steps=5)
        warped_c = F.grid_sample(mov_c, id_grid + disp.permute(0, 2, 3, 4, 1), mode="bilinear", padding_mode="border", align_corners=True)
        # Masked local NCC (window 7^3) + smooth diffusion regularizer
        f_m = (fix_c - (fix_c * msk_c).sum() / msk_c.sum().clamp_min(1.0)) * msk_c
        w_m = (warped_c - (warped_c * msk_c).sum() / msk_c.sum().clamp_min(1.0)) * msk_c
        f_loc = F.avg_pool3d(fix_c, 5, stride=1, padding=2)
        w_loc = F.avg_pool3d(warped_c, 5, stride=1, padding=2)
        df = fix_c - f_loc
        dw = warped_c - w_loc
        cov = F.avg_pool3d(df * dw, 5, stride=1, padding=2)
        vf = F.avg_pool3d(df * df, 5, stride=1, padding=2) + 1e-5
        vw = F.avg_pool3d(dw * dw, 5, stride=1, padding=2) + 1e-5
        lncc = ((cov * cov) / (vf * vw) * msk_c).sum() / msk_c.sum().clamp_min(1.0)
        glob_corr = (f_m * w_m).sum() / torch.sqrt((f_m * f_m).sum() * (w_m * w_m).sum() + 1e-8)
        dz = v[:, :, 1:, :, :] - v[:, :, :-1, :, :]
        dy = v[:, :, :, 1:, :] - v[:, :, :, :-1, :]
        dx = v[:, :, :, :, 1:] - v[:, :, :, :, :-1]
        reg = (dz.pow(2).mean() + dy.pow(2).mean() + dx.pow(2).mean()) * 100.0
        loss = -0.7 * lncc - 0.3 * glob_corr + float(reg_weight) * reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        disp_c = _integrate_svf(net(inp_c), steps=5)  # (1, 3, cz, cy, cx) in [-1, 1] units for (x, y, z)
        disp_full = F.interpolate(disp_c, size=(nz, ny, nx), mode="trilinear", align_corners=True)
        # Estimate mean Jacobian determinant^(1/3) inside pellet as effective isotropic scale factor
        ux = disp_c[0, 0] * 0.5 * (cx - 1)
        uy = disp_c[0, 1] * 0.5 * (cy - 1)
        uz = disp_c[0, 2] * 0.5 * (cz - 1)
        dux_dx = ux[:, :, 1:] - ux[:, :, :-1]
        duy_dy = uy[:, 1:, :] - uy[:, :-1, :]
        duz_dz = uz[1:, :, :] - uz[:-1, :, :]
        m_sub = msk_c[0, 0, :-1, :-1, :-1] > 0.5
        jac_trace = 1.0 + (dux_dx[:-1, :-1, :] + duy_dy[:-1, :, :-1] + duz_dz[:, :-1, :-1]) / 3.0
        jac_scale = float(jac_trace[m_sub].mean().item()) if bool(m_sub.any()) else 1.0

        zz_f, yy_f, xx_f = torch.meshgrid(
            torch.linspace(-1.0, 1.0, nz),
            torch.linspace(-1.0, 1.0, ny),
            torch.linspace(-1.0, 1.0, nx),
            indexing="ij",
        )
        grid_f = torch.stack([xx_f, yy_f, zz_f], dim=-1)[None] + disp_full.permute(0, 2, 3, 4, 1)
        raw_mov_t = torch.from_numpy(np.asarray(moving_zyx, dtype=np.float32))[None, None]
        warped_zyx = (
            F.grid_sample(raw_mov_t, grid_f, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        disp_np = disp_full[0].cpu().numpy()  # (3, nz, ny, nx) for (dx_norm, dy_norm, dz_norm)

    if weights_out is not None:
        weights_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "seed": int(seed), "coarse_shape": c_shape}, weights_out)

    def _map_pts(pts_xyz: np.ndarray) -> np.ndarray:
        if pts_xyz.size == 0:
            return pts_xyz.copy()
        ix = pts_xyz[:, 0] / max(sx, 1e-12)
        iy = pts_xyz[:, 1] / max(sy, 1e-12)
        iz = pts_xyz[:, 2] / max(sz, 1e-12)
        coords_zyx = np.vstack([iz, iy, ix])
        dx_um = map_coordinates(disp_np[0], coords_zyx, order=1, mode="nearest") * 0.5 * max(nx - 1, 1) * sx
        dy_um = map_coordinates(disp_np[1], coords_zyx, order=1, mode="nearest") * 0.5 * max(ny - 1, 1) * sy
        dz_um = map_coordinates(disp_np[2], coords_zyx, order=1, mode="nearest") * 0.5 * max(nz - 1, 1) * sz
        return np.column_stack([pts_xyz[:, 0] + dx_um, pts_xyz[:, 1] + dy_um, pts_xyz[:, 2] + dz_um]).astype(np.float64)

    return warped_zyx, _map_pts(points_xyz_um), _map_pts(octant_points_xyz_um), jac_scale


def run_t3_registration_baselines(
    fixed_diad_zyx: np.ndarray,
    moving_i13_zyx: np.ndarray,
    stage0c_yaml: Path | str,
    out_dir: Path | str,
    diad_spacing_zyx_um: Tuple[float, float, float] = (0.54, 0.54, 0.54),
    i13_spacing_zyx_um: Tuple[float, float, float] = (1.625, 1.625, 1.625),
    fiducial_mask_zyx: Optional[np.ndarray] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    with_transport: bool = True,
    with_mechanics: bool = False,
    max_iterations: int = 80,
    max_transport_roi_side: int = 56,
    multi_seed_demons: bool = False,
    run_voxelmorph_lite: bool = False,
    resume: bool = False,
    voxelmorph_cmd: Optional[str] = None,
) -> Dict[str, Any]:
    """Run and evaluate Task T3 registration baselines against Stage 0C fiducial & pellet references."""
    from multimodal_benchmark.metrics.transport import compute_transport_discrepancy
    from registration.cross_beamline_audit import auto_segment_fiducial_and_pellet_masks

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    pellet_mask_zyx: Optional[np.ndarray] = None
    if fiducial_mask_zyx is None and min(fixed_diad_zyx.shape) >= 32:
        fiducial_mask_zyx, pellet_mask_zyx = auto_segment_fiducial_and_pellet_masks(
            fixed_diad_zyx, voxel_um=float(diad_spacing_zyx_um[0])
        )

    transport_slices = _compute_pellet_transport_bbox(
        fixed_diad_zyx.shape, pellet_mask_zyx, max_side=max_transport_roi_side
    )

    ref_bundle = build_t3_reference_bundle_from_stage0c(
        stage0c_yaml=stage0c_yaml,
        fixed_diad_zyx=fixed_diad_zyx,
        diad_spacing_zyx_um=diad_spacing_zyx_um,
        fiducial_mask_zyx=fiducial_mask_zyx,
    )

    # Two-parameter linear Beer-Lambert calibration (avoids quantile rank-forcing while matching energy scale)
    mov_matched = _calibrate_linear_beer_lambert(moving_i13_zyx, fixed_diad_zyx)

    # Resample moving I13-2 using Stage 0C global_pellet_transform so the registration transport reference
    # shares the exact I13-2 optical PSF/modality (isolating registration error from 1.62 vs 0.54 um blur).
    s0c_doc = yaml.safe_load(Path(stage0c_yaml).read_text(encoding="utf-8"))
    pel_ref_tx = _dict_to_similarity_transform(s0c_doc.get("global_pellet_transform", s0c_doc["fiducial_transform"]))
    ref_i13_pellet_aligned = resample_moving_to_fixed_zyx(
        moving_zyx=mov_matched,
        moving_spacing_zyx_um=i13_spacing_zyx_um,
        fixed_shape_zyx=fixed_diad_zyx.shape,
        fixed_spacing_zyx_um=diad_spacing_zyx_um,
        transform=pel_ref_tx,
    )
    ref_bundle["pred"] = np.asarray(ref_i13_pellet_aligned[transport_slices], dtype=np.float32).copy()
    ref_npz = dest / "t3_stage0c_reference.npz"
    np.savez_compressed(ref_npz, **ref_bundle)

    cross_beamline_floor: Dict[str, float] = {}
    if with_transport:
        cross_beamline_floor = compute_transport_discrepancy(
            np.asarray(ref_i13_pellet_aligned[transport_slices], dtype=np.float32),
            np.asarray(fixed_diad_zyx[transport_slices], dtype=np.float32),
            inputs_are_grayscale=True,
            voxel_size_um=float(diad_spacing_zyx_um[0]),
            report_threshold_sensitivity=True,
        )

    fid_pts = ref_bundle["fiducial_points_xyz_um"]
    oct_pts = ref_bundle["pellet_octants_xyz_um"]

    score_records: List[Dict[str, Any]] = []

    def _try_load_cached(method_id: str, run_tag: str) -> Optional[Dict[str, Any]]:
        if not resume:
            return None
        candidates = [dest / f"t3_{method_id}_{run_tag}" / "zn13x_bench_t3_score.json"]
        if method_id == "6dof_rigid_nmi":
            candidates.append(dest / f"t3_3dof_rigid_nmi_{run_tag}" / "zn13x_bench_t3_score.json")
        for sj in candidates:
            if sj.is_file():
                d = json.loads(sj.read_text(encoding="utf-8"))
                if "pore_iou" in d.get("metrics", {}):
                    d["method"] = method_id
                    score_records.append(d)
                    return d
        return None

    def _score_and_save(
        method_id: str,
        pred_fid: np.ndarray,
        pred_oct: np.ndarray,
        aligned_zyx: np.ndarray,
        pred_scale: Optional[float] = None,
        run_tag: str = "single",
    ) -> Dict[str, Any]:
        pred_b: Dict[str, Any] = {
            "mapped_fiducials_xyz_um": np.asarray(pred_fid, dtype=np.float64),
            "mapped_octants_xyz_um": np.asarray(pred_oct, dtype=np.float64),
            "pred": np.asarray(aligned_zyx[transport_slices], dtype=np.float32).copy(),
        }
        if pred_scale is not None:
            pred_b["scale"] = np.float64(pred_scale)

        run_dir = dest / f"t3_{method_id}_{run_tag}"
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / "pred_t3.npz", **pred_b)

        scored = evaluate_bundles(
            task_id="t3",
            pred_bundle=pred_b,
            ref_bundle=ref_bundle,
            method_name=method_id,
            voxel_size_um=float(diad_spacing_zyx_um[0]),
            with_transport=with_transport,
            with_mechanics=with_mechanics,
            report_threshold_sensitivity=False,
            bootstrap_samples=0,
        )
        score_json = run_dir / "zn13x_bench_t3_score.json"
        score_json.write_text(json.dumps(scored, indent=2), encoding="utf-8")
        score_records.append(scored)
        return scored

    # 1. Simplest baseline: Nominal Header Identity (single deterministic run)
    if _try_load_cached("nominal_header", "single") is None:
        id_tx = SimilarityTransform3D(
            matrix_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_xyz_um=(0.0, 0.0, 0.0),
            center_xyz_um=(0.0, 0.0, 0.0),
            scale=1.0,
            versor_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        id_aligned = resample_moving_to_fixed_zyx(
            moving_zyx=mov_matched,
            moving_spacing_zyx_um=i13_spacing_zyx_um,
            fixed_shape_zyx=fixed_diad_zyx.shape,
            fixed_spacing_zyx_um=diad_spacing_zyx_um,
            transform=id_tx,
        )
        _score_and_save(
            "nominal_header",
            id_tx.transform_points_xyz_um(fid_pts),
            id_tx.transform_points_xyz_um(oct_pts),
            id_aligned,
            pred_scale=1.0,
            run_tag="single",
        )

    # 2 & 3. 6-DOF Rigid (Euler3DTransform) and 7-DOF Similarity NMI across multi-start perturbation seeds (pellet-only mask)
    per_seed_7dof: List[Tuple[int, SimilarityTransform3D, np.ndarray]] = []

    for method_id, allow_scale in (("6dof_rigid_nmi", False), ("7dof_similarity_nmi", True)):
        for seed in seeds:
            rtag = f"seed{int(seed)}"
            cached_3d = _try_load_cached(method_id, rtag) if not allow_scale else None
            if cached_3d is not None:
                continue
            reg_res = register_3d_similarity(
                fixed_zyx=fixed_diad_zyx,
                moving_zyx=mov_matched,
                fixed_spacing_zyx_um=diad_spacing_zyx_um,
                moving_spacing_zyx_um=i13_spacing_zyx_um,
                fixed_mask_zyx=pellet_mask_zyx,
                metric="mattes_mi",
                max_iterations=max_iterations,
                shrink_factors=(2, 1),
                smoothing_sigmas=(1.0, 0.0),
                allow_scale=allow_scale,
                search_z_azimuth=True,
                perturbation_seed=int(seed),
            )
            tx = reg_res.transform
            aligned = resample_moving_to_fixed_zyx(
                moving_zyx=mov_matched,
                moving_spacing_zyx_um=i13_spacing_zyx_um,
                fixed_shape_zyx=fixed_diad_zyx.shape,
                fixed_spacing_zyx_um=diad_spacing_zyx_um,
                transform=tx,
            )
            if _try_load_cached(method_id, rtag) is None:
                _score_and_save(
                    method_id,
                    tx.transform_points_xyz_um(fid_pts),
                    tx.transform_points_xyz_um(oct_pts),
                    aligned,
                    pred_scale=tx.scale,
                    run_tag=rtag,
                )
            if allow_scale:
                per_seed_7dof.append((int(seed), tx, aligned))

    # 4. Deformable refinement on top of 7-DOF initialization (3D Diffeomorphic Demons)
    assert len(per_seed_7dof) > 0
    demons_inits = per_seed_7dof if multi_seed_demons else [per_seed_7dof[0]]
    for seed, tx7, aligned7 in demons_inits:
        dtag = f"seed{int(seed)}" if multi_seed_demons else "single"
        if _try_load_cached("demons_deformable", dtag) is not None:
            continue
        warped_demons, dem_fid_local, dem_oct_local = _run_diffeomorphic_demons_3d(
            fixed_zyx=fixed_diad_zyx,
            moving_zyx=aligned7,
            spacing_zyx_um=diad_spacing_zyx_um,
            points_xyz_um=fid_pts,
            octant_points_xyz_um=oct_pts,
            num_iterations=25,
        )
        _score_and_save(
            "demons_deformable",
            tx7.transform_points_xyz_um(dem_fid_local),
            tx7.transform_points_xyz_um(dem_oct_local),
            warped_demons,
            pred_scale=None,
            run_tag=dtag,
        )

    # 5. Built-in 3D Diffeomorphic Neural Registration (VoxelMorph-Lite SVF across seeds)
    if run_voxelmorph_lite:
        for seed, tx7, aligned7 in per_seed_7dof:
            vtag = f"seed{int(seed)}"
            if _try_load_cached("voxelmorph_lite", vtag) is not None:
                continue
            w_pt = dest / "weights" / f"voxelmorph_lite_seed{int(seed)}.pt"
            warped_vxm, vxm_fid_local, vxm_oct_local, vxm_jac_scale = _run_voxelmorph_lite_3d(
                fixed_zyx=fixed_diad_zyx,
                moving_zyx=aligned7,
                pellet_mask_zyx=pellet_mask_zyx,
                spacing_zyx_um=diad_spacing_zyx_um,
                points_xyz_um=fid_pts,
                octant_points_xyz_um=oct_pts,
                seed=int(seed),
                weights_out=w_pt,
            )
            _score_and_save(
                "voxelmorph_lite",
                tx7.transform_points_xyz_um(vxm_fid_local),
                tx7.transform_points_xyz_um(vxm_oct_local),
                warped_vxm,
                pred_scale=float(tx7.scale) * float(vxm_jac_scale),
                run_tag=vtag,
            )

    # Optional external VoxelMorph CLI adapter (`{fixed}`, `{moving}`, `{out_npz}`)
    if voxelmorph_cmd:
        best_7dof_tx, best_7dof_aligned = per_seed_7dof[0][1], per_seed_7dof[0][2]
        vxm_dir = dest / "t3_voxelmorph_external"
        vxm_dir.mkdir(parents=True, exist_ok=True)
        fix_npy = vxm_dir / "fixed_diad.npy"
        mov_npy = vxm_dir / "moving_i13_7dof_init.npy"
        out_npz = vxm_dir / "voxelmorph_pred.npz"
        np.save(fix_npy, np.asarray(fixed_diad_zyx, dtype=np.float32))
        np.save(mov_npy, np.asarray(best_7dof_aligned, dtype=np.float32))
        formatted = voxelmorph_cmd.format(fixed=str(fix_npy), moving=str(mov_npy), out_npz=str(out_npz))
        subprocess.run(shlex.split(formatted), check=True)
        with np.load(out_npz, allow_pickle=False) as vd:
            _score_and_save(
                "voxelmorph",
                vd["mapped_fiducials_xyz_um"],
                vd.get("mapped_octants_xyz_um", best_7dof_tx.transform_points_xyz_um(oct_pts)),
                vd.get("pred", best_7dof_aligned),
                pred_scale=None,
                run_tag="single",
            )

    summary_path = dest / "t3_registration_summary.json"
    summary_payload = {
        "stage0c_yaml": str(stage0c_yaml),
        "reference_npz": str(ref_npz),
        "transport_reference_mode": "same_modality_stage0c_pellet_7dof_i13",
        "cross_beamline_i13_vs_diad_resolution_floor": cross_beamline_floor,
        "num_runs": len(score_records),
        "runs": score_records,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Task T3 cross-beamline registration baselines (gated on Stage 0C YAML)."
    )
    parser.add_argument(
        "--stage0c-yaml",
        type=Path,
        default=Path("configs/stage0c_cross_beamline_regions.yaml"),
        help="Path to Stage 0C certified cross-beamline registration YAML.",
    )
    parser.add_argument("--i13-h5", type=Path, required=True, help="Path to I13-2 169067 float32 Savu HDF5.")
    parser.add_argument("--diad-h5", type=Path, required=True, help="Path to DIAD k11-43334 float32 Savu HDF5.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/t3_registration_baselines"))
    parser.add_argument("--stride", type=int, default=4, help="Spatial downsampling stride for registration slab.")
    parser.add_argument("--z-min", type=int, default=640)
    parser.add_argument("--z-max", type=int, default=1408)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-iterations", type=int, default=55, help="Max optimizer iterations per NMI stage.")
    parser.add_argument("--no-transport", action="store_true", help="Skip OpenImpala physical transport metrics.")
    parser.add_argument("--with-mechanics", action="store_true", help="Also compute 3D homogenised stiffness metrics.")
    parser.add_argument("--no-voxelmorph-lite", action="store_true", help="Skip built-in 3D VoxelMorph-Lite neural runs.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing zn13x_bench_t3_score.json checkpoints.")
    parser.add_argument("--voxelmorph-cmd", type=str, default=None, help="Optional external VoxelMorph CLI template.")
    args = parser.parse_args(argv)

    if not args.stage0c_yaml.is_file():
        raise FileNotFoundError(
            f"Task T3 is gated until Stage 0C produces '{args.stage0c_yaml}' (run 01_stage0_audit_and_extract.sh first)."
        )

    s = max(1, int(args.stride))
    with open(args.stage0c_yaml, "r", encoding="utf-8") as fh:
        s0c_meta = yaml.safe_load(fh) or {}
    prov = s0c_meta.get("provenance") or {}

    if "i13_crop_bounds_sub_zyx" in prov and "effective_diad_voxel_um" in prov:
        d_stride = int(prov.get("diad_stride", s))
        i_stride = int(prov.get("i13_stride", max(1, s // 2)))
        diad_zyx, _, _ = read_savu_or_zyx_slab(args.diad_h5, z0=0, z1=None, z_stride=d_stride, yx_stride=d_stride)
        if prov.get("diad_astra_flip_x_detected", False):
            diad_zyx = diad_zyx[:, :, ::-1].copy()
        i13_full_sub, _, _ = read_savu_or_zyx_slab(args.i13_h5, z0=0, z1=None, z_stride=i_stride, yx_stride=i_stride)
        bz0, bz1, by0, by1, bx0, bx1 = [int(v) for v in prov["i13_crop_bounds_sub_zyx"]]
        i13_zyx = i13_full_sub[bz0:bz1, by0:by1, bx0:bx1].copy()
        del i13_full_sub
        diad_sp = (float(prov["effective_diad_voxel_um"]),) * 3
        i13_sp = (float(prov["effective_i13_voxel_um"]),) * 3
    else:
        diad_zyx, _, _ = read_savu_or_zyx_slab(args.diad_h5, z0=args.z_min, z1=args.z_max, z_stride=s, yx_stride=s)
        s_i13 = max(1, s // 2)
        i13_zyx, _, _ = read_savu_or_zyx_slab(
            args.i13_h5, z0=args.z_min // 3, z1=args.z_max // 3, z_stride=s_i13, yx_stride=s_i13
        )
        diad_sp = (0.54 * s, 0.54 * s, 0.54 * s)
        i13_sp = (1.625 * s_i13, 1.625 * s_i13, 1.625 * s_i13)

    has_torch = False
    try:
        import torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False

    summary = run_t3_registration_baselines(
        fixed_diad_zyx=diad_zyx,
        moving_i13_zyx=i13_zyx,
        stage0c_yaml=args.stage0c_yaml,
        out_dir=args.out_dir,
        diad_spacing_zyx_um=diad_sp,
        i13_spacing_zyx_um=i13_sp,
        seeds=args.seeds,
        with_transport=not args.no_transport,
        with_mechanics=bool(args.with_mechanics),
        max_iterations=int(args.max_iterations),
        multi_seed_demons=True,
        run_voxelmorph_lite=has_torch and not args.no_voxelmorph_lite,
        resume=bool(args.resume),
        voxelmorph_cmd=args.voxelmorph_cmd,
    )
    print(json.dumps({"num_runs": summary["num_runs"], "out_dir": str(args.out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
