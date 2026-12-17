"""Stage 0C: Cross-beamline (I13-2 <-> DIAD) fiducial-vs-pellet rigid slip & octant deformation audit."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import yaml
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, gaussian_filter
from scipy.signal import fftconvolve

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from registration.diad_correlative import read_savu_or_zyx_slab
    from registration.i13_ladder import (
        LadderRegistrationResult,
        SimilarityTransform3D,
        numpy_zyx_to_sitk,
        register_3d_similarity,
        resample_moving_to_fixed_zyx,
    )
else:
    from .diad_correlative import read_savu_or_zyx_slab
    from .i13_ladder import (
        LadderRegistrationResult,
        SimilarityTransform3D,
        numpy_zyx_to_sitk,
        register_3d_similarity,
        resample_moving_to_fixed_zyx,
    )


@dataclass(frozen=True)
class OctantDriftEntry:
    octant_zyx_index: Tuple[int, int, int]
    bbox_zyx: Tuple[int, int, int, int, int, int]
    solid_voxels: int
    local_vs_global_disp_um: float
    local_scale: float
    certified: bool
    local_vs_global_disp_vox: float = 0.0


@dataclass(frozen=True)
class Stage0CAuditReport:
    status: str
    fiducial_transform: SimilarityTransform3D
    pellet_transform: SimilarityTransform3D
    pellet_vs_fiducial_slip_um: float
    pellet_moved_inside_capillary: bool
    max_octant_drift_um: float
    mean_octant_drift_um: float
    octant_results: List[OctantDriftEntry]
    certified_octant_count: int
    phase_cnr_zn_vs_na: Optional[float]
    working_voxel_um: float = 1.0
    octant_rigidity_threshold_vox: float = 1.0
    xct_sr_registration_gate_um: float = 1.0
    certified_octant_count_1p5_vox: int = 0
    cross_beamline_xct_sr_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_certified_regions_yaml(self, path: Path | str) -> None:
        rigidity_um = round(float(self.octant_rigidity_threshold_vox) * float(self.working_voxel_um), 4)
        sr_ok = bool(
            self.cross_beamline_xct_sr_enabled
            and len(self.octant_results) > 0
            and self.max_octant_drift_um <= float(self.xct_sr_registration_gate_um)
        )
        payload = {
            "stage0c_status": self.status,
            "pellet_vs_fiducial_slip_um": round(self.pellet_vs_fiducial_slip_um, 4),
            "pellet_moved_inside_capillary": self.pellet_moved_inside_capillary,
            "max_octant_drift_um": round(self.max_octant_drift_um, 4),
            "mean_octant_drift_um": round(self.mean_octant_drift_um, 4),
            "working_voxel_um": round(float(self.working_voxel_um), 4),
            "octant_rigidity_threshold_vox": round(float(self.octant_rigidity_threshold_vox), 4),
            "octant_rigidity_threshold_um": rigidity_um,
            "certified_octant_count_1p0_vox": int(self.certified_octant_count),
            "certified_octant_count_1p5_vox": int(self.certified_octant_count_1p5_vox),
            "xct_sr_registration_gate_um": round(float(self.xct_sr_registration_gate_um), 4),
            "cross_beamline_xct_sr_enabled": sr_ok,
            "phase_cnr_zn_vs_na": round(self.phase_cnr_zn_vs_na, 4) if self.phase_cnr_zn_vs_na is not None else None,
            "t4b_direct_xct_phase_seg_feasible": (
                bool(self.phase_cnr_zn_vs_na >= 1.5) if self.phase_cnr_zn_vs_na is not None else None
            ),
            "global_pellet_transform": asdict(self.pellet_transform),
            "fiducial_transform": asdict(self.fiducial_transform),
            "certified_octants": [asdict(o) for o in self.octant_results if o.certified],
            "rejected_octants": [asdict(o) for o in self.octant_results if not o.certified],
        }
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(payload, fh, sort_keys=False)


def load_stage0c_regions_yaml(path: Path | str) -> Dict[str, Any]:
    """Load a Stage 0C certified-regions YAML, mapping deprecated `t2_cross_beamline_sr_enabled` onto `cross_beamline_xct_sr_enabled`."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in Stage 0C YAML '{path}', got {type(raw).__name__}.")
    doc: Dict[str, Any] = dict(raw)
    if "cross_beamline_xct_sr_enabled" not in doc and "t2_cross_beamline_sr_enabled" in doc:
        doc["cross_beamline_xct_sr_enabled"] = bool(doc["t2_cross_beamline_sr_enabled"])
    return doc


def match_histograms_masked(
    source: np.ndarray,
    reference: np.ndarray,
    source_mask: Optional[np.ndarray] = None,
    reference_mask: Optional[np.ndarray] = None,
    num_quantiles: int = 256,
) -> np.ndarray:
    """Match empirical intensity quantiles of source to reference inside foreground masks."""
    src = np.asarray(source, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    s_vals = src[source_mask > 0] if source_mask is not None and np.any(source_mask > 0) else src.ravel()
    r_vals = ref[reference_mask > 0] if reference_mask is not None and np.any(reference_mask > 0) else ref.ravel()

    qs = np.linspace(0.0, 100.0, num_quantiles)
    s_quant = np.percentile(s_vals, qs)
    r_quant = np.percentile(r_vals, qs)
    # Ensure strict monotonicity for np.interp
    s_unique, idx = np.unique(s_quant, return_index=True)
    r_unique = r_quant[idx]
    if s_unique.size < 2:
        return src.copy()
    matched = np.interp(src.ravel(), s_unique, r_unique).reshape(src.shape)
    return matched.astype(np.float32)


def compute_phase_cnr(
    xct_zyx: np.ndarray,
    zn_mask_zyx: np.ndarray,
    na_mask_zyx: np.ndarray,
    erosion_iters: int = 1,
) -> float:
    """Compute Contrast-to-Noise Ratio CNR(Zn-13X, Na-13X) inside eroded solid interiors (away from phase-contrast fringes)."""
    vol = np.asarray(xct_zyx, dtype=np.float64)
    zm = zn_mask_zyx > 0
    nm = na_mask_zyx > 0
    if erosion_iters > 0:
        zm_er = binary_erosion(zm, iterations=erosion_iters)
        nm_er = binary_erosion(nm, iterations=erosion_iters)
        if np.any(zm_er):
            zm = zm_er
        if np.any(nm_er):
            nm = nm_er
    if not (np.any(zm) and np.any(nm)):
        return 0.0
    zn_vals = vol[zm]
    na_vals = vol[nm]
    denom = np.sqrt(np.var(zn_vals) + np.var(na_vals)) + 1e-12
    return float(abs(np.mean(zn_vals) - np.mean(na_vals)) / denom)


def _mean_transform_displacement_um(
    tx_a: SimilarityTransform3D,
    tx_b: SimilarityTransform3D,
    pts_xyz_um: np.ndarray,
) -> float:
    pa = tx_a.transform_points_xyz_um(pts_xyz_um)
    pb = tx_b.transform_points_xyz_um(pts_xyz_um)
    return float(np.mean(np.linalg.norm(pa - pb, axis=1)))


def save_checkerboard_qc_png(
    fixed_slice: np.ndarray,
    aligned_moving_slice: np.ndarray,
    out_path: Path | str,
    tile_px: int = 16,
) -> None:
    """Render a 2D checkerboard & difference QC overlay between fixed DIAD and aligned I13-2 slices."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _norm01(arr: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(arr, [2.0, 98.0])
        return np.clip((arr - lo) / (hi - lo + 1e-12), 0.0, 1.0)

    f01 = _norm01(fixed_slice)
    m01 = _norm01(aligned_moving_slice)
    ny, nx = f01.shape
    yy, xx = np.indices((ny, nx))
    grid = ((yy // tile_px) + (xx // tile_px)) % 2 == 0
    checker = np.where(grid, f01, m01)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    axes[0].imshow(f01, cmap="gray")
    axes[0].set_title("Fixed (DIAD XCT)")
    axes[1].imshow(checker, cmap="gray")
    axes[1].set_title("Checkerboard Overlay")
    im = axes[2].imshow(f01 - m01, cmap="coolwarm", vmin=-0.5, vmax=0.5)
    axes[2].set_title("Signed Residual")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_orthogonal_checkerboard_qc_png(
    fixed_zyx: np.ndarray,
    aligned_moving_zyx: np.ndarray,
    out_path: Path | str,
    tile_px: int = 16,
) -> None:
    """Render a 2x3 orthogonal (mid-XY horizontal + mid-XZ vertical) checkerboard & signed-residual QC figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _norm01(arr: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(arr, [2.0, 98.0])
        return np.clip((arr - lo) / (hi - lo + 1e-12), 0.0, 1.0)

    mid_z = fixed_zyx.shape[0] // 2
    mid_y = fixed_zyx.shape[1] // 2
    planes = [
        ("Mid-XY Slice", fixed_zyx[mid_z], aligned_moving_zyx[mid_z]),
        ("Mid-XZ Vertical Slice", fixed_zyx[:, mid_y, :], aligned_moving_zyx[:, mid_y, :]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), constrained_layout=True)
    for row_idx, (plane_label, f_sl, m_sl) in enumerate(planes):
        f01 = _norm01(f_sl)
        m01 = _norm01(m_sl)
        ny, nx = f01.shape
        yy, xx = np.indices((ny, nx))
        grid = ((yy // tile_px) + (xx // tile_px)) % 2 == 0
        checker = np.where(grid, f01, m01)

        axes[row_idx, 0].imshow(f01, cmap="gray")
        axes[row_idx, 0].set_title(f"{plane_label}: Fixed (DIAD)")
        axes[row_idx, 1].imshow(checker, cmap="gray")
        axes[row_idx, 1].set_title(f"{plane_label}: Checkerboard")
        im = axes[row_idx, 2].imshow(f01 - m01, cmap="coolwarm", vmin=-0.5, vmax=0.5)
        axes[row_idx, 2].set_title(f"{plane_label}: Signed Residual")
        fig.colorbar(im, ax=axes[row_idx, 2], fraction=0.046)
        for col_idx in range(3):
            axes[row_idx, col_idx].axis("off")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _refine_pellet_similarity_moving_fiducials_masked(
    diad_zyx: np.ndarray,
    i13_zyx: np.ndarray,
    diad_spacing_zyx_um: Tuple[float, float, float],
    i13_spacing_zyx_um: Tuple[float, float, float],
    diad_fiducial_mask_zyx: np.ndarray,
    diad_pellet_mask_zyx: np.ndarray,
    init_pellet_tx: SimilarityTransform3D,
    fiducial_tx: SimilarityTransform3D,
) -> Tuple[SimilarityTransform3D, np.ndarray, np.ndarray]:
    """Warm-started 7-DOF pellet refinement masking out exterior capillary walls, ruby sphere, and loose NIST beads in both volumes."""
    if __package__ in (None, ""):
        from registration.i13_ladder import _require_sitk
    else:
        from .i13_ladder import _require_sitk

    sitk = _require_sitk()
    i13_fid_direct, _ = auto_segment_fiducial_and_pellet_masks(
        i13_zyx, voxel_um=float(i13_spacing_zyx_um[0])
    )
    inv_fid_bc = fiducial_tx.to_basecoat(from_space="fixed", to_space="moving").inverse()
    i13_fid_mapped = (
        resample_moving_to_fixed_zyx(
            (diad_fiducial_mask_zyx > 0).astype(np.float32),
            diad_spacing_zyx_um,
            i13_zyx.shape,
            i13_spacing_zyx_um,
            inv_fid_bc,
            interpolator="nearest",
        )
        > 0.5
    )
    i13_fid_union = (i13_fid_direct > 0) | i13_fid_mapped
    i13_non_fid_mask = (~binary_dilation(i13_fid_union, iterations=2)).astype(np.uint8)
    if int(np.count_nonzero(i13_non_fid_mask)) < 64:
        i13_non_fid_mask = np.ones_like(i13_zyx, dtype=np.uint8)

    filled_pel = np.array([binary_fill_holes(sl) for sl in (diad_pellet_mask_zyx > 0)], dtype=bool)
    d_pel_full = (
        binary_dilation(filled_pel, iterations=3) & (~binary_dilation(diad_fiducial_mask_zyx > 0, iterations=2))
    ).astype(np.uint8)
    if int(np.count_nonzero(d_pel_full)) < 64:
        d_pel_full = (diad_pellet_mask_zyx > 0).astype(np.uint8)

    d_sm = gaussian_filter(diad_zyx.astype(np.float32), sigma=1.2)
    i_sm = match_histograms_masked(
        gaussian_filter(i13_zyx.astype(np.float32), sigma=1.2),
        d_sm,
        source_mask=i13_non_fid_mask,
        reference_mask=d_pel_full,
    )

    fix_img = numpy_zyx_to_sitk(d_sm, diad_spacing_zyx_um)
    mov_img = numpy_zyx_to_sitk(i_sm, i13_spacing_zyx_um)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    m_fix = sitk.GetImageFromArray(d_pel_full)
    m_fix.CopyInformation(fix_img)
    reg.SetMetricFixedMask(m_fix)
    m_mov = sitk.GetImageFromArray(i13_non_fid_mask)
    m_mov.CopyInformation(mov_img)
    reg.SetMetricMovingMask(m_mov)

    active = max(1, int(np.count_nonzero(d_pel_full > 0)))
    eff_pct = min(0.25, max(0.01, 60_000.0 / float(active)))
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(eff_pct, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=max(1.0, float(diad_spacing_zyx_um[0]) * 0.75),
        minStep=1e-4,
        numberOfIterations=200,
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    min_dim = min(min(diad_zyx.shape), min(i13_zyx.shape))
    shrinks = [sh for sh in (2, 1) if min_dim // sh >= 8] or [1]
    sigmas = [1.0, 0.0][-len(shrinks) :]
    reg.SetShrinkFactorsPerLevel(shrinks)
    reg.SetSmoothingSigmasPerLevel(sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(init_pellet_tx.to_sitk(), inPlace=False)
    refined_tx = SimilarityTransform3D.from_sitk(reg.Execute(fix_img, mov_img))
    return refined_tx, i13_non_fid_mask, d_pel_full


def run_stage0c_pellet_vs_fiducial_audit(
    diad_zyx: np.ndarray,
    i13_zyx: np.ndarray,
    diad_spacing_zyx_um: Tuple[float, float, float],
    i13_spacing_zyx_um: Tuple[float, float, float],
    diad_fiducial_mask_zyx: np.ndarray,
    diad_pellet_mask_zyx: np.ndarray,
    slip_threshold_um: float = 1.5,
    octant_rigidity_threshold_vox: float = 1.0,
    xct_sr_registration_gate_um: float = 1.0,
    min_octant_voxels: int = 64,
    zn_mask_zyx: Optional[np.ndarray] = None,
    na_mask_zyx: Optional[np.ndarray] = None,
    qc_png_path: Optional[Path | str] = None,
    masked_pellet_refinement: bool = False,
    qc_ortho_png_path: Optional[Path | str] = None,
) -> Stage0CAuditReport:
    """Execute the Stage 0C cross-beamline diagnostic protocol:

    1. Histogram-match moving I13-2 volume to fixed DIAD volume.
    2. Fit 7-DOF similarity transform on fiducials (capillary wall + ruby/NIST spheres).
    3. Fit independent 7-DOF similarity transform on masked Zn-13X pellet (with optional moving-fiducial exclusion).
    4. Compare pellet vs fiducial transforms at pellet coordinates to detect intra-capillary slip.
    5. Partition pellet into 2x2x2 octants and fit local rigid refinements to detect non-rigid swelling/settling.
       Octant certification and status use `octant_rigidity_threshold_vox` (working voxels of the fixed audit grid),
       while `cross_beamline_xct_sr_enabled` independently enforces `xct_sr_registration_gate_um` (in um).
    """
    i13_matched = match_histograms_masked(i13_zyx, diad_zyx)

    fid_res: LadderRegistrationResult = register_3d_similarity(
        fixed_zyx=diad_zyx,
        moving_zyx=i13_matched,
        fixed_spacing_zyx_um=diad_spacing_zyx_um,
        moving_spacing_zyx_um=i13_spacing_zyx_um,
        fixed_mask_zyx=diad_fiducial_mask_zyx,
        metric="mattes_mi",
        allow_scale=True,
        search_z_azimuth=True,
    )

    pel_res: LadderRegistrationResult = register_3d_similarity(
        fixed_zyx=diad_zyx,
        moving_zyx=i13_matched,
        fixed_spacing_zyx_um=diad_spacing_zyx_um,
        moving_spacing_zyx_um=i13_spacing_zyx_um,
        fixed_mask_zyx=diad_pellet_mask_zyx,
        metric="mattes_mi",
        allow_scale=True,
        search_z_azimuth=True,
    )

    pellet_tx = pel_res.transform
    moving_non_fid_in_pellet_frame: Optional[np.ndarray] = None
    octant_fixed_vol = diad_zyx
    if masked_pellet_refinement:
        pellet_tx, i13_non_fid_mask, d_pel_full = _refine_pellet_similarity_moving_fiducials_masked(
            diad_zyx=diad_zyx,
            i13_zyx=i13_zyx,
            diad_spacing_zyx_um=diad_spacing_zyx_um,
            i13_spacing_zyx_um=i13_spacing_zyx_um,
            diad_fiducial_mask_zyx=diad_fiducial_mask_zyx,
            diad_pellet_mask_zyx=diad_pellet_mask_zyx,
            init_pellet_tx=pellet_tx,
            fiducial_tx=fid_res.transform,
        )
        i13_matched = match_histograms_masked(
            i13_zyx, diad_zyx, source_mask=i13_non_fid_mask, reference_mask=d_pel_full
        )
        moving_non_fid_in_pellet_frame = (
            resample_moving_to_fixed_zyx(
                moving_zyx=i13_non_fid_mask.astype(np.float32),
                moving_spacing_zyx_um=i13_spacing_zyx_um,
                fixed_shape_zyx=diad_zyx.shape,
                fixed_spacing_zyx_um=diad_spacing_zyx_um,
                transform=pellet_tx,
                interpolator="nearest",
            )
            > 0.5
        ).astype(np.uint8)
        octant_fixed_vol = gaussian_filter(diad_zyx.astype(np.float32), sigma=1.0)

    # Sample physical coordinates inside pellet mask to measure fiducial-vs-pellet displacement
    zz, yy, xx = np.where(diad_pellet_mask_zyx > 0)
    if zz.size == 0:
        raise ValueError("diad_pellet_mask_zyx is empty; cannot audit pellet registration.")
    step = max(1, zz.size // 2000)
    sz, sy, sx = diad_spacing_zyx_um
    pel_pts_xyz_um = np.column_stack([xx[::step] * sx, yy[::step] * sy, zz[::step] * sz])

    slip_um = _mean_transform_displacement_um(fid_res.transform, pellet_tx, pel_pts_xyz_um)
    pellet_slipped = bool(slip_um > slip_threshold_um)

    # Resample I13-2 using global pellet transform first so octant residuals directly measure local drift!
    i13_in_diad_pellet_frame = resample_moving_to_fixed_zyx(
        moving_zyx=i13_matched,
        moving_spacing_zyx_um=i13_spacing_zyx_um,
        fixed_shape_zyx=diad_zyx.shape,
        fixed_spacing_zyx_um=diad_spacing_zyx_um,
        transform=pellet_tx,
    )
    octant_moving_vol = (
        gaussian_filter(i13_in_diad_pellet_frame.astype(np.float32), sigma=1.0)
        if masked_pellet_refinement
        else i13_in_diad_pellet_frame
    )

    if qc_png_path is not None:
        mid_z = diad_zyx.shape[0] // 2
        save_checkerboard_qc_png(diad_zyx[mid_z], i13_in_diad_pellet_frame[mid_z], qc_png_path)
    if qc_ortho_png_path is not None:
        save_orthogonal_checkerboard_qc_png(diad_zyx, i13_in_diad_pellet_frame, qc_ortho_png_path)

    nz, ny, nx = diad_zyx.shape
    z_splits = [0, nz // 2, nz]
    y_splits = [0, ny // 2, ny]
    x_splits = [0, nx // 2, nx]
    working_voxel_um = float(np.mean([sz, sy, sx]))
    rigidity_threshold_um = float(octant_rigidity_threshold_vox) * working_voxel_um

    octants: List[OctantDriftEntry] = []
    for iz in range(2):
        for iy in range(2):
            for ix in range(2):
                z0, z1 = z_splits[iz], z_splits[iz + 1]
                y0, y1 = y_splits[iy], y_splits[iy + 1]
                x0, x1 = x_splits[ix], x_splits[ix + 1]
                sub_mask = diad_pellet_mask_zyx[z0:z1, y0:y1, x0:x1]
                n_vox = int(np.count_nonzero(sub_mask > 0))
                if n_vox < min_octant_voxels:
                    continue

                sub_fix = octant_fixed_vol[z0:z1, y0:y1, x0:x1]
                sub_mov = octant_moving_vol[z0:z1, y0:y1, x0:x1]
                sub_mov_mask = (
                    moving_non_fid_in_pellet_frame[z0:z1, y0:y1, x0:x1]
                    if moving_non_fid_in_pellet_frame is not None
                    else None
                )
                origin_um = (z0 * sz, y0 * sy, x0 * sx)

                local_res = register_3d_similarity(
                    fixed_zyx=sub_fix,
                    moving_zyx=sub_mov,
                    fixed_spacing_zyx_um=diad_spacing_zyx_um,
                    moving_spacing_zyx_um=diad_spacing_zyx_um,
                    fixed_mask_zyx=sub_mask,
                    moving_mask_zyx=sub_mov_mask,
                    fixed_origin_zyx_um=origin_um,
                    moving_origin_zyx_um=origin_um,
                    metric="mattes_mi",
                    max_iterations=80,
                    shrink_factors=(2, 1),
                    smoothing_sigmas=(1.0, 0.0),
                    allow_scale=False,
                )

                ozz, oyy, oxx = np.where(sub_mask > 0)
                ostep = max(1, ozz.size // 500)
                opts_xyz = np.column_stack(
                    [(x0 + oxx[::ostep]) * sx, (y0 + oyy[::ostep]) * sy, (z0 + ozz[::ostep]) * sz]
                )
                mapped_opts = local_res.transform.transform_points_xyz_um(opts_xyz)
                drift_um = float(np.mean(np.linalg.norm(mapped_opts - opts_xyz, axis=1)))
                drift_vox = float(drift_um / working_voxel_um) if working_voxel_um > 0.0 else 0.0
                octants.append(
                    OctantDriftEntry(
                        octant_zyx_index=(iz, iy, ix),
                        bbox_zyx=(z0, z1, y0, y1, x0, x1),
                        solid_voxels=n_vox,
                        local_vs_global_disp_um=drift_um,
                        local_scale=local_res.transform.scale,
                        certified=bool(drift_um <= rigidity_threshold_um),
                        local_vs_global_disp_vox=round(drift_vox, 4),
                    )
                )

    drifts = [o.local_vs_global_disp_um for o in octants] or [0.0]
    max_drift = float(np.max(drifts))
    mean_drift = float(np.mean(drifts))
    n_cert = sum(1 for o in octants if o.certified)
    n_cert_1p5 = sum(1 for o in octants if o.local_vs_global_disp_um <= 1.5 * working_voxel_um)

    if max_drift <= rigidity_threshold_um and len(octants) > 0:
        status = "GLOBAL_SIMILARITY_CERTIFIED"
    elif n_cert > 0:
        status = "PIECEWISE_OCTANT_CERTIFIED"
    else:
        status = "T2_DEGRADED_OR_RESTRICTED"

    # Cross-beamline XCT super-resolution is strictly gated on physical full-resolution drift (default <= 1.0 um);
    # coarse-grid rigidity status (GLOBAL_SIMILARITY_CERTIFIED / PIECEWISE_OCTANT_CERTIFIED) must never flip SR on.
    sr_enabled = bool(len(octants) > 0 and max_drift <= float(xct_sr_registration_gate_um))

    cnr_val: Optional[float] = None
    if zn_mask_zyx is not None and na_mask_zyx is not None:
        cnr_val = compute_phase_cnr(diad_zyx, zn_mask_zyx, na_mask_zyx)

    return Stage0CAuditReport(
        status=status,
        fiducial_transform=fid_res.transform,
        pellet_transform=pellet_tx,
        pellet_vs_fiducial_slip_um=slip_um,
        pellet_moved_inside_capillary=pellet_slipped,
        max_octant_drift_um=max_drift,
        mean_octant_drift_um=mean_drift,
        octant_results=octants,
        certified_octant_count=n_cert,
        phase_cnr_zn_vs_na=cnr_val,
        working_voxel_um=working_voxel_um,
        octant_rigidity_threshold_vox=float(octant_rigidity_threshold_vox),
        xct_sr_registration_gate_um=float(xct_sr_registration_gate_um),
        certified_octant_count_1p5_vox=n_cert_1p5,
        cross_beamline_xct_sr_enabled=sr_enabled,
    )


def auto_segment_fiducial_and_pellet_masks(
    vol_zyx: np.ndarray,
    voxel_um: float,
    guard_um: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Automatically segment strictly disjoint fiducial (capillary wall + homogeneous spheres) and porous pellet masks."""
    from scipy.ndimage import label as nd_label

    vol_f = vol_zyx.astype(np.float32)
    sig = max(1.5, 6.0 / float(voxel_um))
    lmean = gaussian_filter(vol_f, sigma=sig)
    lvar = np.maximum(gaussian_filter((vol_f - lmean) ** 2, sigma=sig), 0.0)
    lstd = np.sqrt(lvar)

    air_p20 = float(np.percentile(lmean, 20.0))
    solid_p90 = float(np.percentile(lmean, 90.0))
    contrast = max(solid_p90 - air_p20, 1e-5)
    fg = lmean > air_p20 + 0.20 * contrast
    std_med = float(np.percentile(lstd[fg], 50.0)) if np.any(fg) else float(np.median(lstd))

    # 1. Z-invariant cylindrical capillary wall: bright median along Z with small Z interquartile variation
    z_med = np.median(vol_f, axis=0)
    z_iqr = np.percentile(vol_f, 85.0, axis=0) - np.percentile(vol_f, 15.0, axis=0)
    cap_wall_2d = (z_med > air_p20 + 0.22 * contrast) & (z_iqr < 0.45 * contrast)
    cap_wall_3d = np.broadcast_to(cap_wall_2d[None, :, :], vol_f.shape)

    # 2. Homogeneous dense spheres/beads (ruby sphere + NIST borosilicate beads)
    homog_spheres = (lmean > air_p20 + 0.28 * contrast) & (lstd <= std_med * 0.92)
    fid_core = cap_wall_3d | homog_spheres
    fid_edges = binary_dilation(fid_core, iterations=max(1, int(round(8.0 / voxel_um))))

    # 3. Textured macroporous catalyst fragment (kept as largest connected component away from fiducials)
    guard_iters = max(1, int(round(guard_um / voxel_um)))
    pellet_raw = (lmean > air_p20 + 0.15 * contrast) & (lstd > std_med * 1.05) & (~binary_dilation(fid_core, iterations=guard_iters))
    lbl, n_cc = nd_label(pellet_raw)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        pellet_core = lbl == int(np.argmax(counts))
    else:
        pellet_core = pellet_raw

    pellet_clean = binary_dilation(pellet_core, iterations=max(1, int(round(8.0 / voxel_um)))) & (
        ~binary_dilation(fid_core, iterations=guard_iters)
    )
    fid_clean = fid_edges & (~binary_dilation(pellet_clean, iterations=guard_iters))

    if int(np.count_nonzero(pellet_clean)) < 32:
        pellet_clean = (lmean > air_p20 + 0.15 * contrast) & (lstd > std_med * 1.05)
    if int(np.count_nonzero(fid_clean)) < 32:
        fid_clean = fid_core & (~pellet_clean)

    return fid_clean.astype(np.uint8), pellet_clean.astype(np.uint8)


def _locate_best_3d_overlap_and_chirality(
    diad_zyx: np.ndarray,
    i13_zyx: np.ndarray,
    test_flip_x: bool = True,
) -> Tuple[bool, Tuple[int, int, int], float]:
    """Find whether DIAD x-axis is mirrored relative to I13-2 and locate DIAD's center inside I13-2 via 3D FFT NCC."""
    from scipy.ndimage import rotate as nd_rotate

    max_dim = max(max(diad_zyx.shape), max(i13_zyx.shape))
    ds = max(1, max_dim // 160)
    if (
        ds > 1
        and min(diad_zyx.shape) // ds >= 16
        and (i13_zyx.shape[0] // ds) > (diad_zyx.shape[0] // ds) + 2
        and (i13_zyx.shape[1] // ds) > (diad_zyx.shape[1] // ds) + 2
        and (i13_zyx.shape[2] // ds) > (diad_zyx.shape[2] // ds) + 2
    ):
        d_in = gaussian_filter(diad_zyx[::ds, ::ds, ::ds].astype(np.float32), sigma=1.0)
        i_in = gaussian_filter(i13_zyx[::ds, ::ds, ::ds].astype(np.float32), sigma=1.0)
    else:
        ds = 1
        d_in = gaussian_filter(diad_zyx.astype(np.float32), sigma=1.5)
        i_in = gaussian_filter(i13_zyx.astype(np.float32), sigma=1.5)

    def _norm_interior_cylinder(v: np.ndarray) -> np.ndarray:
        _, ny, nx = v.shape
        yy, xx = np.ogrid[:ny, :nx]
        cy, cx = 0.5 * (ny - 1), 0.5 * (nx - 1)
        r = 0.36 * min(ny, nx)
        mask2d = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)
        out = np.zeros_like(v)
        vals = v[:, mask2d]
        if vals.size > 0:
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 90.0) - np.percentile(vals, 10.0)) + 1e-8
            out[:, mask2d] = np.clip((v[:, mask2d] - med) / iqr, -2.0, 4.0)
        return out

    d_cyl = _norm_interior_cylinder(d_in)
    i_cyl = _norm_interior_cylinder(i_in)
    dz, dy, dx = d_cyl.shape

    angles = range(0, 360, 10) if test_flip_x else (0,)
    flips = (False, True) if test_flip_x else (False,)
    best = (-2.0, False, (i13_zyx.shape[0] // 2, i13_zyx.shape[1] // 2, i13_zyx.shape[2] // 2))

    for fx in flips:
        d_base = d_cyl[:, :, ::-1] if fx else d_cyl
        for ang in angles:
            d_rot = (
                nd_rotate(d_base, angle=float(ang), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
                if ang != 0
                else d_base
            )
            d_std = float(np.std(d_rot))
            if d_std < 1e-12:
                continue
            tmpl = (d_rot - float(np.mean(d_rot))) / d_std
            ncc = fftconvolve(i_cyl, tmpl[::-1, ::-1, ::-1], mode="valid") / float(tmpl.size)
            bz, by, bx = [int(v) for v in np.unravel_index(np.argmax(ncc), ncc.shape)]
            patch = i_cyl[bz : bz + dz, by : by + dy, bx : bx + dx]
            p_std = float(np.std(patch))
            r = float(np.corrcoef(patch.ravel(), d_rot.ravel())[0, 1]) if p_std > 1e-12 else float(ncc[bz, by, bx])
            if r > best[0]:
                cz = int(round((bz + 0.5 * dz) * ds))
                cy = int(round((by + 0.5 * dy) * ds))
                cx = int(round((bx + 0.5 * dx) * ds))
                best = (r, fx, (cz, cy, cx))
    return best[1], best[2], best[0]


_ZENODO_I13_169067_URL = "https://zenodo.org/records/13327651/files/tomo_p4_tomopy_recon.h5?download=1"
_ZENODO_I13_169067_DATASET = "4-TomopyRecon-tomo/data"
_ZENODO_DIAD_43334_URL = "https://zenodo.org/records/13349402/files/tomo_p4_astra_recon_gpu.h5?download=1"
_ZENODO_DIAD_43334_DATASET = "4-AstraReconGpu-tomo/data"


def _resolve_h5_voxel_and_stride(
    h5_path: Path,
    voxel_um: Optional[float],
    stride: Optional[int],
    raw_default_voxel_um: float,
    raw_default_stride: int,
) -> Tuple[float, int]:
    """Auto-detect pre-strided Zenodo cache attributes (`effective_voxel_size_um`) to prevent silent double-striding."""
    cached_eff_vox: Optional[float] = None
    if Path(h5_path).is_file():
        with h5py.File(h5_path, "r") as fh:
            if "effective_voxel_size_um" in fh.attrs:
                cached_eff_vox = float(fh.attrs["effective_voxel_size_um"])
            elif "provenance_json" in fh.attrs:
                prov = json.loads(str(fh.attrs["provenance_json"]))
                if "effective_voxel_size_um" in prov:
                    cached_eff_vox = float(prov["effective_voxel_size_um"])

    if cached_eff_vox is not None:
        resolved_vox = cached_eff_vox if voxel_um is None else float(voxel_um)
        resolved_stride = 1 if stride is None else int(stride)
    else:
        resolved_vox = float(raw_default_voxel_um) if voxel_um is None else float(voxel_um)
        resolved_stride = int(raw_default_stride) if stride is None else int(stride)
    return resolved_vox, resolved_stride


def _ensure_zenodo_stage0c_caches(
    cache_dir: Path,
    i13_h5: Optional[Path] = None,
    diad_h5: Optional[Path] = None,
    min_interval_sec: float = 0.50,
) -> Tuple[Path, Path]:
    """Stream or reuse cached strided 32-bit I13-2 `169067` and DIAD `k11-43334` sub-volumes from public Zenodo."""
    if __package__ in (None, ""):
        from registration._zenodo_savu_stream import stream_zenodo_savu_subvolume_to_h5
    else:
        from ._zenodo_savu_stream import stream_zenodo_savu_subvolume_to_h5

    cache_dir.mkdir(parents=True, exist_ok=True)
    diad_target = diad_h5 if diad_h5 is not None else (cache_dir / "k11-43334_stride6_float32.h5")
    i13_target = i13_h5 if i13_h5 is not None else (cache_dir / "169067_stride2_capillary_float32.h5")

    stream_zenodo_savu_subvolume_to_h5(
        _ZENODO_DIAD_43334_URL,
        _ZENODO_DIAD_43334_DATASET,
        diad_target,
        y_range=(280, 2280),
        x_range=(280, 2280),
        stride=6,
        nominal_voxel_um=0.5400,
        min_interval_sec=min_interval_sec,
    )
    stream_zenodo_savu_subvolume_to_h5(
        _ZENODO_I13_169067_URL,
        _ZENODO_I13_169067_DATASET,
        i13_target,
        z_range=(480, 2000),
        y_range=(890, 1650),
        x_range=(790, 1550),
        stride=2,
        nominal_voxel_um=1.6250,
        min_interval_sec=min_interval_sec,
    )
    return i13_target, diad_target


def run_cross_beamline_cli_audit(
    i13_h5: Path,
    diad_h5: Path,
    out_yaml: Path,
    qc_png: Optional[Path] = None,
    i13_voxel_um: Optional[float] = None,
    diad_voxel_um: Optional[float] = None,
    i13_stride: Optional[int] = None,
    diad_stride: Optional[int] = None,
    slip_threshold_um: float = 1.5,
    octant_rigidity_threshold_vox: float = 1.0,
    xct_sr_registration_gate_um: float = 1.0,
    masked_pellet_refinement: bool = False,
    qc_ortho_png: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stream-downsample 53 GB I13-2 & 57 GB DIAD HDF5 stacks, resolve x-chirality, and run Stage 0C slip/octant audit."""
    res_i13_vox, res_i13_stride = _resolve_h5_voxel_and_stride(
        i13_h5, i13_voxel_um, i13_stride, raw_default_voxel_um=1.625, raw_default_stride=2
    )
    res_diad_vox, res_diad_stride = _resolve_h5_voxel_and_stride(
        diad_h5, diad_voxel_um, diad_stride, raw_default_voxel_um=0.54, raw_default_stride=6
    )

    diad_sub, diad_full_zyx, diad_ds = read_savu_or_zyx_slab(
        diad_h5, z0=0, z1=None, z_stride=res_diad_stride, yx_stride=res_diad_stride
    )
    i13_sub, i13_full_zyx, i13_ds = read_savu_or_zyx_slab(
        i13_h5, z0=0, z1=None, z_stride=res_i13_stride, yx_stride=res_i13_stride
    )
    d_vox = res_diad_vox * res_diad_stride
    i_vox = res_i13_vox * res_i13_stride

    flip_x, i13_center_zyx, ncc_peak = (
        _locate_best_3d_overlap_and_chirality(diad_sub, i13_sub, test_flip_x=True)
        if (i13_sub.shape[0] > diad_sub.shape[0] + 4 and i13_sub.shape[1] > diad_sub.shape[1] + 4)
        else (False, (i13_sub.shape[0] // 2, i13_sub.shape[1] // 2, i13_sub.shape[2] // 2), 1.0)
    )
    if flip_x:
        diad_sub = diad_sub[:, :, ::-1].copy()

    # Crop i13_sub symmetrically around located overlap center so geometric center matches i13_center_zyx
    cz = int(np.clip(i13_center_zyx[0], 16, i13_sub.shape[0] - 16))
    cy = int(np.clip(i13_center_zyx[1], 16, i13_sub.shape[1] - 16))
    cx = int(np.clip(i13_center_zyx[2], 16, i13_sub.shape[2] - 16))
    hz = min(cz, i13_sub.shape[0] - cz, int(round(0.55 * diad_sub.shape[0] * d_vox / i_vox)))
    hy = min(cy, i13_sub.shape[1] - cy, int(round(0.55 * diad_sub.shape[1] * d_vox / i_vox)))
    hx = min(cx, i13_sub.shape[2] - cx, int(round(0.55 * diad_sub.shape[2] * d_vox / i_vox)))
    i13_crop = i13_sub[cz - hz : cz + hz, cy - hy : cy + hy, cx - hx : cx + hx].copy()

    fid_mask, pel_mask = auto_segment_fiducial_and_pellet_masks(diad_sub, voxel_um=d_vox)
    report = run_stage0c_pellet_vs_fiducial_audit(
        diad_zyx=diad_sub,
        i13_zyx=i13_crop,
        diad_spacing_zyx_um=(d_vox, d_vox, d_vox),
        i13_spacing_zyx_um=(i_vox, i_vox, i_vox),
        diad_fiducial_mask_zyx=fid_mask,
        diad_pellet_mask_zyx=pel_mask,
        slip_threshold_um=slip_threshold_um,
        octant_rigidity_threshold_vox=octant_rigidity_threshold_vox,
        xct_sr_registration_gate_um=xct_sr_registration_gate_um,
        min_octant_voxels=max(16, int(pel_mask.sum()) // 64),
        qc_png_path=qc_png,
        masked_pellet_refinement=masked_pellet_refinement,
        qc_ortho_png_path=qc_ortho_png,
    )

    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    report.save_certified_regions_yaml(out_yaml)

    # Append HDF5 provenance & chirality metadata to exported YAML
    with open(out_yaml, "r", encoding="utf-8") as fh:
        saved = yaml.safe_load(fh)
    prov: Dict[str, Any] = {
        "i13_h5": str(i13_h5),
        "i13_dataset": i13_ds,
        "i13_full_shape_zyx": list(i13_full_zyx),
        "i13_stride": int(res_i13_stride),
        "effective_i13_voxel_um": round(float(i_vox), 6),
        "diad_h5": str(diad_h5),
        "diad_dataset": diad_ds,
        "diad_full_shape_zyx": list(diad_full_zyx),
        "diad_stride": int(res_diad_stride),
        "effective_diad_voxel_um": round(float(d_vox), 6),
        "diad_astra_flip_x_detected": bool(flip_x),
        "coarse_3d_fft_ncc_peak": round(float(ncc_peak), 4),
        "i13_overlap_center_sub_zyx": list(i13_center_zyx),
        "i13_crop_bounds_sub_zyx": [int(cz - hz), int(cz + hz), int(cy - hy), int(cy + hy), int(cx - hx), int(cx + hx)],
    }
    if masked_pellet_refinement:
        prov["masked_pellet_refinement"] = True
    saved["provenance"] = prov
    with open(out_yaml, "w", encoding="utf-8") as fh:
        yaml.safe_dump(saved, fh, sort_keys=False)
    return saved


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 0C: Cross-beamline (I13-2 <-> DIAD) fiducial-vs-pellet slip & 2x2x2 octant audit."
    )
    parser.add_argument(
        "--i13-h5",
        type=Path,
        default=None,
        help="Path to 169067 Savu/HDF5 volume (or streamed cache; optional when --stream-zenodo is passed).",
    )
    parser.add_argument(
        "--diad-h5",
        type=Path,
        default=None,
        help="Path to k11-43334 DIAD Savu/HDF5 volume (or streamed cache; optional when --stream-zenodo is passed).",
    )
    parser.add_argument(
        "--stream-zenodo",
        action="store_true",
        help="Stream strided 32-bit 169067 and k11-43334 sub-volumes over HTTP 206 from Zenodo if not cached.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/zenodo_streamed"),
        help="Cache directory used by --stream-zenodo (default: data/cache/zenodo_streamed).",
    )
    parser.add_argument(
        "--i13-voxel-um",
        type=float,
        default=None,
        help="Input I13-2 voxel pitch in um (auto-detected from HDF5 attrs if cached, else 1.625).",
    )
    parser.add_argument(
        "--diad-voxel-um",
        type=float,
        default=None,
        help="Input DIAD voxel pitch in um (auto-detected from HDF5 attrs if cached, else 0.54).",
    )
    parser.add_argument(
        "--i13-stride",
        type=int,
        default=None,
        help="Additional stream stride on I13-2 volume (auto: 1 if pre-strided cache, else 2 -> 3.25 um).",
    )
    parser.add_argument(
        "--diad-stride",
        type=int,
        default=None,
        help="Additional stream stride on DIAD volume (auto: 1 if pre-strided cache, else 6 -> 3.24 um).",
    )
    parser.add_argument("--slip-threshold-um", type=float, default=1.5)
    parser.add_argument(
        "--octant-rigidity-threshold-vox",
        type=float,
        default=1.0,
        help="Octant rigidity certification threshold in working voxels of the audit grid (default: 1.0).",
    )
    parser.add_argument(
        "--xct-sr-gate-um",
        type=float,
        default=1.0,
        dest="xct_sr_registration_gate_um",
        help="Full-resolution cross-beamline XCT super-resolution registration gate in um (default: 1.0).",
    )
    parser.add_argument(
        "--masked-pellet-refinement",
        action="store_true",
        help="Run warm-started moving-fiducial-masked 7-DOF pellet refinement (excludes capillary wall & ruby/NIST spheres in moving volume).",
    )
    parser.add_argument("--out-yaml", type=Path, default=Path("outputs/stage0c_cross_beamline_regions.yaml"))
    parser.add_argument("--qc-png", type=Path, default=Path("outputs/stage0c_cross_beamline_qc.png"))
    parser.add_argument(
        "--qc-ortho-png",
        type=Path,
        default=None,
        help="Optional 2x3 orthogonal (mid-XY + mid-XZ) checkerboard QC figure path.",
    )
    args = parser.parse_args(argv)

    i13_h5 = args.i13_h5
    diad_h5 = args.diad_h5
    if args.stream_zenodo:
        i13_h5, diad_h5 = _ensure_zenodo_stage0c_caches(
            cache_dir=args.cache_dir, i13_h5=i13_h5, diad_h5=diad_h5
        )
    elif i13_h5 is None or diad_h5 is None:
        parser.error("Provide both --i13-h5 and --diad-h5, or pass --stream-zenodo.")

    assert i13_h5 is not None and diad_h5 is not None
    summary = run_cross_beamline_cli_audit(
        i13_h5=i13_h5,
        diad_h5=diad_h5,
        out_yaml=args.out_yaml,
        qc_png=args.qc_png,
        i13_voxel_um=args.i13_voxel_um,
        diad_voxel_um=args.diad_voxel_um,
        i13_stride=args.i13_stride,
        diad_stride=args.diad_stride,
        slip_threshold_um=args.slip_threshold_um,
        octant_rigidity_threshold_vox=args.octant_rigidity_threshold_vox,
        xct_sr_registration_gate_um=args.xct_sr_registration_gate_um,
        masked_pellet_refinement=args.masked_pellet_refinement,
        qc_ortho_png=args.qc_ortho_png,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

