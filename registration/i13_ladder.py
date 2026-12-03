"""Stage 0B: I13-2 multi-magnification 7-DOF similarity registration, landmark TRE, and local-tomography mask."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from basecoat import (
    AxisSpec,
    SimilarityTransform3D as BasecoatSimilarityTransform3D,
    Volume,
    resample_volume,
)
from scipy.ndimage import center_of_mass, gaussian_filter, label as nd_label, map_coordinates, sobel
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu


def _require_sitk() -> Any:
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError(
            "SimpleITK is required for multi-resolution NMI/MSE registration fitting; "
            "install via `pip install multimodal-benchmark[registration]`."
        ) from exc
    return sitk


def _rotmat_xyz_to_versor_xyzw(r_xyz: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert an orthonormal right-handed 3x3 XYZ rotation matrix to an ITK unit versor (qx, qy, qz, qw)."""
    tr = float(r_xyz[0, 0] + r_xyz[1, 1] + r_xyz[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r_xyz[2, 1] - r_xyz[1, 2]) / s
        qy = (r_xyz[0, 2] - r_xyz[2, 0]) / s
        qz = (r_xyz[1, 0] - r_xyz[0, 1]) / s
    elif r_xyz[0, 0] > r_xyz[1, 1] and r_xyz[0, 0] > r_xyz[2, 2]:
        s = math.sqrt(1.0 + r_xyz[0, 0] - r_xyz[1, 1] - r_xyz[2, 2]) * 2.0
        qw = (r_xyz[2, 1] - r_xyz[1, 2]) / s
        qx = 0.25 * s
        qy = (r_xyz[0, 1] + r_xyz[1, 0]) / s
        qz = (r_xyz[0, 2] + r_xyz[2, 0]) / s
    elif r_xyz[1, 1] > r_xyz[2, 2]:
        s = math.sqrt(1.0 + r_xyz[1, 1] - r_xyz[0, 0] - r_xyz[2, 2]) * 2.0
        qw = (r_xyz[0, 2] - r_xyz[2, 0]) / s
        qx = (r_xyz[0, 1] + r_xyz[1, 0]) / s
        qy = 0.25 * s
        qz = (r_xyz[1, 2] + r_xyz[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r_xyz[2, 2] - r_xyz[0, 0] - r_xyz[1, 1]) * 2.0
        qw = (r_xyz[1, 0] - r_xyz[0, 1]) / s
        qx = (r_xyz[0, 2] + r_xyz[2, 0]) / s
        qy = (r_xyz[1, 2] + r_xyz[2, 1]) / s
        qz = 0.25 * s
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    nrm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (float(qx / nrm), float(qy / nrm), float(qz / nrm), float(qw / nrm))


@dataclass(frozen=True)
class SimilarityTransform3D:
    """3D 7-DOF similarity transform DTO in physical micron coordinates (SimpleITK XYZ schema, backed by basecoat)."""

    matrix_3x3: Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
    translation_xyz_um: Tuple[float, float, float]
    center_xyz_um: Tuple[float, float, float]
    scale: float
    versor_xyzw: Tuple[float, float, float, float]

    def to_basecoat(
        self,
        from_space: str = "fixed",
        to_space: str = "moving",
    ) -> BasecoatSimilarityTransform3D:
        """Convert to a `basecoat.SimilarityTransform3D` in canonical `('z', 'y', 'x')` order."""
        scaled_xyz = np.asarray(self.matrix_3x3, dtype=np.float64)
        r_xyz = scaled_xyz / float(self.scale)
        r_zyx = r_xyz[::-1, ::-1]
        cx, cy, cz = self.center_xyz_um
        tx, ty, tz = self.translation_xyz_um
        return BasecoatSimilarityTransform3D(
            rotation_zyx=r_zyx,
            scale=float(self.scale),
            center_zyx=(float(cz), float(cy), float(cx)),
            translation_zyx=(float(tz), float(ty), float(tx)),
            from_space=from_space,
            to_space=to_space,
            unit="um",
        )

    @classmethod
    def from_basecoat(cls, tx: BasecoatSimilarityTransform3D) -> "SimilarityTransform3D":
        """Construct from a `basecoat.SimilarityTransform3D` without requiring SimpleITK."""
        r_xyz = np.asarray(tx.rotation_zyx, dtype=np.float64)[::-1, ::-1]
        scaled_xyz = float(tx.scale) * r_xyz
        cz, cy, cx = tx.center_zyx
        tz, ty, tx_um = tx.translation_zyx
        return cls(
            matrix_3x3=tuple(tuple(float(v) for v in row) for row in scaled_xyz),  # type: ignore[arg-type]
            translation_xyz_um=(float(tx_um), float(ty), float(tz)),
            center_xyz_um=(float(cx), float(cy), float(cz)),
            scale=float(tx.scale),
            versor_xyzw=_rotmat_xyz_to_versor_xyzw(r_xyz),
        )

    def transform_points_xyz_um(self, pts_xyz_um: np.ndarray) -> np.ndarray:
        """Map fixed physical points (N, 3) in (x, y, z) um to moving physical points via basecoat."""
        pts_xyz = np.asarray(pts_xyz_um, dtype=np.float64)
        mapped_zyx = self.to_basecoat().transform_points(pts_xyz[..., ::-1])
        return mapped_zyx[..., ::-1]

    def to_sitk(self) -> Any:
        return self.to_basecoat().to_sitk()

    @classmethod
    def from_sitk(cls, tx: Any) -> "SimilarityTransform3D":
        bc = BasecoatSimilarityTransform3D.from_sitk(tx, from_space="fixed", to_space="moving", unit="um")
        return cls.from_basecoat(bc)

    def save_json(self, path: Path | str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def load_json(cls, path: Path | str) -> "SimilarityTransform3D":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(
            matrix_3x3=tuple(tuple(float(v) for v in row) for row in raw["matrix_3x3"]),
            translation_xyz_um=tuple(float(v) for v in raw["translation_xyz_um"]),
            center_xyz_um=tuple(float(v) for v in raw["center_xyz_um"]),
            scale=float(raw["scale"]),
            versor_xyzw=tuple(float(v) for v in raw["versor_xyzw"]),
        )


@dataclass(frozen=True)
class LadderRegistrationResult:
    transform: SimilarityTransform3D
    final_metric_value: float
    stop_condition: str
    tre_mean_um: float
    tre_median_um: float
    tre_p95_um: float
    num_matched_landmarks: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def numpy_zyx_to_sitk(
    vol_zyx: np.ndarray,
    spacing_zyx_um: Tuple[float, float, float],
    origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Any:
    """Convert a (Z, Y, X) NumPy volume to a SimpleITK Image with physical (X, Y, Z) spacing in um."""
    sitk = _require_sitk()
    img = sitk.GetImageFromArray(np.asarray(vol_zyx, dtype=np.float32))
    sz, sy, sx = spacing_zyx_um
    oz, oy, ox = origin_zyx_um
    img.SetSpacing((float(sx), float(sy), float(sz)))
    img.SetOrigin((float(ox), float(oy), float(oz)))
    return img


def resample_moving_to_fixed_zyx(
    moving_zyx: np.ndarray,
    moving_spacing_zyx_um: Tuple[float, float, float],
    fixed_shape_zyx: Tuple[int, int, int],
    fixed_spacing_zyx_um: Tuple[float, float, float],
    transform: SimilarityTransform3D | BasecoatSimilarityTransform3D,
    moving_origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    fixed_origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    interpolator: Optional[int | str] = None,
) -> np.ndarray:
    """Resample moving 3D volume onto fixed physical grid using `basecoat.resample_volume`."""
    bc_tx = (
        transform
        if isinstance(transform, BasecoatSimilarityTransform3D)
        else transform.to_basecoat(from_space="fixed", to_space="moving")
    )
    moving_axes = tuple(
        AxisSpec(name=ax, kind="space", unit="um", scale=float(sp), offset=float(orig))
        for ax, sp, orig in zip(("z", "y", "x"), moving_spacing_zyx_um, moving_origin_zyx_um, strict=True)
    )
    fixed_axes = tuple(
        AxisSpec(name=ax, kind="space", unit="um", scale=float(sp), offset=float(orig))
        for ax, sp, orig in zip(("z", "y", "x"), fixed_spacing_zyx_um, fixed_origin_zyx_um, strict=True)
    )
    # Map SimpleITK interpolator enum constants (sitkNearestNeighbor == 1, sitkLinear == 2, sitkBSpline == 23)
    if interpolator is None or interpolator in (2, "linear"):
        spline_order = 1
    elif interpolator in (1, "nearest"):
        spline_order = 0
    elif interpolator in (23, "cubic", "bspline"):
        spline_order = 3
    else:
        raise ValueError(
            f"Unsupported interpolator={interpolator!r}; pass None/'linear' (2), 'nearest' (1), or 'bspline' (23)."
        )

    mov_vol = Volume(np.asarray(moving_zyx, dtype=np.float32), axes=moving_axes, space=bc_tx.to_space)
    out_vol = resample_volume(
        mov_vol,
        fixed_axes,
        target_shape=(int(fixed_shape_zyx[0]), int(fixed_shape_zyx[1]), int(fixed_shape_zyx[2])),
        transform=bc_tx,
        order=spline_order,
    )
    return np.asarray(out_vol.data, dtype=np.float32)


def extract_feature_centroids_xyz_um(
    vol_zyx: np.ndarray,
    spacing_zyx_um: Tuple[float, float, float],
    origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    min_voxels: int = 12,
    max_voxels: int = 50000,
    bright_features: bool = True,
) -> np.ndarray:
    """Extract 3D physical centroids (X, Y, Z) in um of isolated beads/inclusions or closed macropores."""
    vol = np.asarray(vol_zyx, dtype=np.float32)
    if np.ptp(vol) < 1e-8:
        return np.zeros((0, 3), dtype=np.float64)

    thresh = float(threshold_otsu(vol))
    binary = (vol > thresh) if bright_features else (vol < thresh)
    labeled, n_comp = nd_label(binary)
    if n_comp == 0:
        return np.zeros((0, 3), dtype=np.float64)

    counts = np.bincount(labeled.ravel())
    valid_labels = np.where((counts >= min_voxels) & (counts <= max_voxels))[0]
    valid_labels = valid_labels[valid_labels > 0]
    if valid_labels.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    sz, sy, sx = spacing_zyx_um
    oz, oy, ox = origin_zyx_um
    coms_zyx = center_of_mass(binary, labeled, valid_labels[:250])
    if isinstance(coms_zyx, tuple):
        coms_zyx = [coms_zyx]
    centroids: List[Tuple[float, float, float]] = [
        (ox + float(cx) * sx, oy + float(cy) * sy, oz + float(cz) * sz)
        for cz, cy, cx in coms_zyx
    ]
    return np.asarray(centroids, dtype=np.float64)


def compute_centroid_tre_um(
    fixed_pts_xyz_um: np.ndarray,
    moving_pts_xyz_um: np.ndarray,
    transform: SimilarityTransform3D,
    max_match_dist_um: float = 25.0,
) -> Tuple[float, float, float, int]:
    """Compute Target Registration Error (mean, median, p95 in um) between matched 3D landmarks."""
    f_pts = np.asarray(fixed_pts_xyz_um, dtype=np.float64)
    m_pts = np.asarray(moving_pts_xyz_um, dtype=np.float64)
    if f_pts.shape[0] == 0 or m_pts.shape[0] == 0:
        return float("nan"), float("nan"), float("nan"), 0

    mapped_f = transform.transform_points_xyz_um(f_pts)
    tree = cKDTree(m_pts)
    dists, _ = tree.query(mapped_f, k=1)
    inliers = dists[dists <= max_match_dist_um]
    if inliers.size == 0:
        return float(np.mean(dists)), float(np.median(dists)), float(np.percentile(dists, 95.0)), 0
    return (
        float(np.mean(inliers)),
        float(np.median(inliers)),
        float(np.percentile(inliers, 95.0)),
        int(inliers.size),
    )


def register_3d_similarity(
    fixed_zyx: np.ndarray,
    moving_zyx: np.ndarray,
    fixed_spacing_zyx_um: Tuple[float, float, float],
    moving_spacing_zyx_um: Tuple[float, float, float],
    fixed_mask_zyx: Optional[np.ndarray] = None,
    moving_mask_zyx: Optional[np.ndarray] = None,
    fixed_origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    moving_origin_zyx_um: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    metric: str = "mattes_mi",
    histogram_bins: int = 32,
    sampling_percentage: float = 0.20,
    max_iterations: int = 200,
    shrink_factors: Sequence[int] = (4, 2, 1),
    smoothing_sigmas: Sequence[float] = (2.0, 1.0, 0.0),
    allow_scale: bool = True,
    search_z_azimuth: bool = False,
    perturbation_seed: Optional[int] = None,
) -> LadderRegistrationResult:
    """Fit a 3D 7-DOF similarity (or 6-DOF rigid) transform using multi-resolution SimpleITK pyramid."""
    sitk = _require_sitk()
    fix_img = numpy_zyx_to_sitk(fixed_zyx, fixed_spacing_zyx_um, fixed_origin_zyx_um)
    mov_img = numpy_zyx_to_sitk(moving_zyx, moving_spacing_zyx_um, moving_origin_zyx_um)

    base_tx = sitk.Similarity3DTransform() if allow_scale else sitk.Euler3DTransform()
    init_tx = sitk.CenteredTransformInitializer(
        fix_img,
        mov_img,
        base_tx,
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    if search_z_azimuth and min(fixed_zyx.shape) >= 16:
        from scipy.signal import fftconvolve

        sh = max(1, min(fixed_zyx.shape) // 48)
        fix_sm = sitk.DiscreteGaussian(fix_img, float(fixed_spacing_zyx_um[0]) * sh) if sh > 1 else fix_img
        mov_sm = sitk.DiscreteGaussian(mov_img, float(moving_spacing_zyx_um[0]) * sh) if sh > 1 else mov_img
        fix_sub = sitk.Shrink(fix_sm, [sh, sh, sh]) if sh > 1 else fix_sm
        mov_sub = sitk.Shrink(mov_sm, [sh, sh, sh]) if sh > 1 else mov_sm
        f_arr = sitk.GetArrayFromImage(fix_sub).astype(np.float32)
        snz, sny, snx = f_arr.shape
        yy, xx = np.ogrid[:sny, :snx]
        cy_s, cx_s = 0.5 * (sny - 1), 0.5 * (snx - 1)
        cyl_mask = ((yy - cy_s) ** 2 + (xx - cx_s) ** 2) <= (0.37 * min(sny, snx)) ** 2
        f_cyl = np.zeros_like(f_arr)
        f_vals = f_arr[:, cyl_mask]
        f_std = float(np.std(f_vals))
        if f_std > 1e-12:
            f_cyl[:, cyl_mask] = (f_vals - float(np.mean(f_vals))) / f_std
            best_ang_rad = 0.0
            best_corr = -2.0
            best_shift_zyx_vox = (0, 0, 0)
            hz_t, hy_t, hx_t = max(4, snz // 3), max(4, sny // 3), max(4, snx // 3)
            cz_i, cy_i, cx_i = snz // 2, sny // 2, snx // 2
            f_tmpl = f_cyl[cz_i - hz_t : cz_i + hz_t, cy_i - hy_t : cy_i + hy_t, cx_i - hx_t : cx_i + hx_t]
            f_tmpl = (f_tmpl - float(np.mean(f_tmpl))) / (float(np.std(f_tmpl)) + 1e-8)

            for deg in range(0, 360, 10):
                rad = math.radians(float(deg))
                cand = sitk.Similarity3DTransform(init_tx) if allow_scale else sitk.Euler3DTransform(init_tx)
                if allow_scale:
                    cand.SetRotation((0.0, 0.0, 1.0), rad)
                else:
                    cand.SetRotation(0.0, 0.0, rad)
                w_img = sitk.Resample(mov_sub, fix_sub, cand, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                w_arr = sitk.GetArrayFromImage(w_img).astype(np.float32)
                w_vals = w_arr[:, cyl_mask]
                w_std = float(np.std(w_vals))
                if w_std <= 1e-12:
                    continue
                w_cyl = np.zeros_like(w_arr)
                w_cyl[:, cyl_mask] = (w_vals - float(np.mean(w_vals))) / w_std
                ncc = fftconvolve(w_cyl, f_tmpl[::-1, ::-1, ::-1], mode="valid") / float(f_tmpl.size)
                bz, by, bx = [int(v) for v in np.unravel_index(np.argmax(ncc), ncc.shape)]
                pk = float(ncc[bz, by, bx])
                if pk > best_corr:
                    best_corr = pk
                    best_ang_rad = rad
                    dz_v = (bz + hz_t) - cz_i
                    dy_v = (by + hy_t) - cy_i
                    dx_v = (bx + hx_t) - cx_i
                    best_shift_zyx_vox = (dz_v, dy_v, dx_v)

            sp_sub_xyz = fix_sub.GetSpacing()
            dx_um = best_shift_zyx_vox[2] * sp_sub_xyz[0]
            dy_um = best_shift_zyx_vox[1] * sp_sub_xyz[1]
            dz_um = best_shift_zyx_vox[0] * sp_sub_xyz[2]
            if perturbation_seed is not None:
                rng_p = np.random.default_rng(int(perturbation_seed))
                best_ang_rad += float(rng_p.normal(0.0, math.radians(3.5)))
            if allow_scale:
                init_tx = sitk.Similarity3DTransform(init_tx)
                init_tx.SetRotation((0.0, 0.0, 1.0), best_ang_rad)
            else:
                init_tx = sitk.Euler3DTransform(init_tx)
                init_tx.SetRotation(0.0, 0.0, best_ang_rad)
            r_mat = np.asarray(init_tx.GetMatrix(), dtype=np.float64).reshape(3, 3)
            delta_t = r_mat @ np.array([dx_um, dy_um, dz_um], dtype=np.float64)
            if perturbation_seed is not None:
                rng_t = np.random.default_rng(int(perturbation_seed) + 1000)
                delta_t = delta_t + rng_t.normal(0.0, float(fixed_spacing_zyx_um[0]) * 2.5, size=3)
            old_t = np.asarray(init_tx.GetTranslation(), dtype=np.float64)
            init_tx.SetTranslation(tuple(float(v) for v in (old_t + delta_t)))

    reg = sitk.ImageRegistrationMethod()
    if metric == "mean_squares":
        reg.SetMetricAsMeanSquares()
    else:
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(histogram_bins))

    reg.SetMetricSamplingStrategy(reg.REGULAR if perturbation_seed is None else reg.RANDOM)
    eff_pct = float(sampling_percentage)
    active_voxels = (
        max(1, int(np.count_nonzero(fixed_mask_zyx > 0)))
        if fixed_mask_zyx is not None
        else int(fixed_zyx.size)
    )
    if active_voxels > 120_000:
        eff_pct = min(0.50, max(0.02, 120_000.0 / float(active_voxels)))
    elif fixed_mask_zyx is not None and fixed_zyx.size > 1_000_000:
        eff_pct = min(0.50, max(eff_pct, 80_000.0 / float(max(1, active_voxels)) * (active_voxels / float(fixed_zyx.size))))
    reg.SetMetricSamplingPercentage(eff_pct, seed=int(42 if perturbation_seed is None else perturbation_seed))
    reg.SetInterpolator(sitk.sitkLinear)

    if fixed_mask_zyx is not None:
        m_fix = sitk.GetImageFromArray((fixed_mask_zyx > 0).astype(np.uint8))
        m_fix.CopyInformation(fix_img)
        reg.SetMetricFixedMask(m_fix)
    if moving_mask_zyx is not None:
        m_mov = sitk.GetImageFromArray((moving_mask_zyx > 0).astype(np.uint8))
        m_mov.CopyInformation(mov_img)
        reg.SetMetricMovingMask(m_mov)

    eff_lr = max(1.0, float(fixed_spacing_zyx_um[0]) * 1.5) if search_z_azimuth else 1.0
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=eff_lr,
        minStep=1e-4,
        numberOfIterations=int(max_iterations),
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-5,
    )
    reg.SetOptimizerScalesFromPhysicalShift()

    # Clamp shrink factors to small test volumes cleanly
    min_dim = min(min(fixed_zyx.shape), min(moving_zyx.shape))
    valid_shrinks: List[int] = []
    valid_sigmas: List[float] = []
    for sh, sg in zip(shrink_factors, smoothing_sigmas):
        if min_dim // sh >= 8:
            valid_shrinks.append(int(sh))
            valid_sigmas.append(float(sg))
    if not valid_shrinks:
        valid_shrinks = [1]
        valid_sigmas = [0.0]

    reg.SetShrinkFactorsPerLevel(shrinkFactors=valid_shrinks)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=valid_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(init_tx, inPlace=True)

    final_tx = reg.Execute(fix_img, mov_img)
    if not allow_scale:
        if isinstance(final_tx, sitk.CompositeTransform):
            final_tx = final_tx.GetNthTransform(final_tx.GetNumberOfTransforms() - 1)
        euler = sitk.Euler3DTransform(final_tx)
        sim_wrap = sitk.Similarity3DTransform()
        sim_wrap.SetCenter(euler.GetCenter())
        sim_wrap.SetMatrix(euler.GetMatrix())
        sim_wrap.SetTranslation(euler.GetTranslation())
        sim_wrap.SetScale(1.0)
        sim_dto = SimilarityTransform3D.from_sitk(sim_wrap)
    else:
        sim_dto = SimilarityTransform3D.from_sitk(final_tx)

    f_pts = extract_feature_centroids_xyz_um(fixed_zyx, fixed_spacing_zyx_um, fixed_origin_zyx_um)
    m_pts = extract_feature_centroids_xyz_um(moving_zyx, moving_spacing_zyx_um, moving_origin_zyx_um)
    max_tol = max(fixed_spacing_zyx_um[0], moving_spacing_zyx_um[0]) * 12.0
    tre_mean, tre_med, tre_p95, n_match = compute_centroid_tre_um(f_pts, m_pts, sim_dto, max_match_dist_um=max_tol)

    return LadderRegistrationResult(
        transform=sim_dto,
        final_metric_value=float(reg.GetMetricValue()),
        stop_condition=str(reg.GetOptimizerStopConditionDescription()),
        tre_mean_um=tre_mean,
        tre_median_um=tre_med,
        tre_p95_um=tre_p95,
        num_matched_landmarks=n_match,
    )


def radial_non_cupping_mask(
    shape_zyx: Tuple[int, int, int],
    valid_radius_fraction: float = 0.85,
) -> np.ndarray:
    """Create cylindrical validity mask excluding FBP truncation cupping near the 0.325 um FOV boundary."""
    nz, ny, nx = shape_zyx
    cy, cx = 0.5 * (ny - 1), 0.5 * (nx - 1)
    r_max = float(min(cy, cx)) * float(valid_radius_fraction)
    yy, xx = np.ogrid[:ny, :nx]
    disk = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r_max * r_max)
    return np.broadcast_to(disk[None, :, :], (nz, ny, nx)).copy()


@dataclass(frozen=True)
class SphereFitResult:
    """Sub-voxel 3D calibration sphere fit on radial-normal-filtered sphere-to-air cap points."""

    center_zyx_vox: Tuple[float, float, float]
    radius_vox: float
    diameter_vox: float
    nominal_voxel_um: float
    apparent_diameter_nominal_um: float
    calibrated_voxel_um: float
    voxel_scale_error_pct: float
    sphericity_rmse_vox: float
    sphericity_rmse_um: float
    num_surface_points: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def fit_calibration_sphere_3d(
    vol_or_dataset_zyx: Any,
    nominal_voxel_um: float,
    seed_center_zyx_vox: Tuple[float, float, float],
    reference_diameter_um: float = 500.0,
    border_margin_vox: int = 12,
    smooth_sigma_vox: float = 1.5,
    max_working_radius_vox: float = 200.0,
) -> SphereFitResult:
    """Fit a 3D sphere (z - z0)^2 + (y - y0)^2 + (x - x0)^2 = R^2 to outward-normal sphere-to-air points.

    Works even when the sphere is partially clipped by a sub-volume boundary or touches a glass capillary wall
    by restricting to interior non-border points whose outward gradient normal aligns with the radial vector
    and transitions cleanly from interior sphere plateau to exterior air plateau.
    """
    nz, ny, nx = vol_or_dataset_zyx.shape
    r_est_full = (0.5 * reference_diameter_um) / float(nominal_voxel_um)
    stride = max(1, int(np.ceil(r_est_full / float(max_working_radius_vox))))
    pad = max(16 * stride, int(round(r_est_full * 1.25)))
    cz, cy, cx = [float(v) for v in seed_center_zyx_vox]
    z0, z1 = max(0, int(round(cz - pad))), min(nz, int(round(cz + pad)))
    y0, y1 = max(0, int(round(cy - pad))), min(ny, int(round(cy + pad)))
    x0, x1 = max(0, int(round(cx - pad))), min(nx, int(round(cx + pad)))

    sub = np.asarray(vol_or_dataset_zyx[z0:z1:stride, y0:y1:stride, x0:x1:stride], dtype=np.float32)
    sm = gaussian_filter(sub, sigma=float(smooth_sigma_vox))
    del sub

    eff_vox_um = float(nominal_voxel_um) * stride
    r_est = r_est_full / stride
    cz_s, cy_s, cx_s = (cz - z0) / stride, (cy - y0) / stride, (cx - x0) / stride

    half_win = max(3, min(8, min(sm.shape) // 8))
    sz = int(np.clip(cz_s, half_win + 1, sm.shape[0] - half_win - 2))
    sy = int(np.clip(cy_s, half_win + 1, sm.shape[1] - half_win - 2))
    sx = int(np.clip(cx_s, half_win + 1, sm.shape[2] - half_win - 2))
    in_val = float(
        np.median(
            sm[
                sz - half_win : sz + half_win,
                sy - half_win : sy + half_win,
                sx - half_win : sx + half_win,
            ]
        )
    )
    air_val = float(np.percentile(sm, 15.0))
    mid_val = 0.5 * (in_val + air_val)
    contrast = max(abs(in_val - air_val), 1e-4)

    gz = sobel(sm, axis=0) * np.float32(0.125)
    gy = sobel(sm, axis=1) * np.float32(0.125)
    gx = sobel(sm, axis=2) * np.float32(0.125)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx) + np.float32(1e-8)

    c_cur = np.array([cz_s, cy_s, cx_s], dtype=np.float64)
    r_cur = float(r_est)
    pts_loc_final = np.zeros((0, 3), dtype=np.float64)
    bm = max(2, int(np.ceil(border_margin_vox / stride)))

    zz_idx = np.arange(sm.shape[0], dtype=np.float32)[:, None, None]
    yy_idx = np.arange(sm.shape[1], dtype=np.float32)[None, :, None]
    xx_idx = np.arange(sm.shape[2], dtype=np.float32)[None, None, :]
    glob_z = z0 + zz_idx * stride
    glob_y = y0 + yy_idx * stride
    glob_x = x0 + xx_idx * stride
    full_ok = (
        (glob_z >= border_margin_vox)
        & (glob_z < nz - border_margin_vox)
        & (glob_y >= border_margin_vox)
        & (glob_y < ny - border_margin_vox)
        & (glob_x >= border_margin_vox)
        & (glob_x < nx - border_margin_vox)
    )

    for it in range(4):
        dz = zz_idx - np.float32(c_cur[0])
        dy = yy_idx - np.float32(c_cur[1])
        dx = xx_idx - np.float32(c_cur[2])
        rr = np.sqrt(dz * dz + dy * dy + dx * dx) + np.float32(1e-8)
        dot_rad = -(gz * dz + gy * dy + gx * dx) / (gmag * rr)
        tol_r = (0.14 if it == 0 else 0.05) * r_cur
        cand = (
            full_ok
            & (np.abs(rr - np.float32(r_cur)) < np.float32(tol_r))
            & (dot_rad > np.float32(0.96))
            & (np.abs(sm - np.float32(mid_val)) < np.float32(0.10 * contrast))
            & (gmag > np.float32(0.12 * contrast))
        )
        del dz, dy, dx, rr, dot_rad
        pts_loc = np.argwhere(cand).astype(np.float64)
        if pts_loc.shape[0] < 16:
            break
        u_vec = pts_loc - c_cur[None, :]
        u_vec /= np.linalg.norm(u_vec, axis=1, keepdims=True) + 1e-8
        step_d = max(3.0, min(0.35 * r_cur, 10.0 / eff_vox_um))
        v_in = map_coordinates(sm, (pts_loc - step_d * u_vec).T, order=1, mode="nearest")
        v_out = map_coordinates(sm, (pts_loc + step_d * u_vec).T, order=1, mode="nearest")
        v_out2 = map_coordinates(sm, (pts_loc + 1.8 * step_d * u_vec).T, order=1, mode="nearest")
        clean = (
            (np.abs(v_in - in_val) < 0.18 * contrast)
            & (np.abs(v_out - air_val) < 0.18 * contrast)
            & (np.abs(v_out2 - air_val) < 0.22 * contrast)
        )
        if np.count_nonzero(clean) >= 16:
            pts_loc = pts_loc[clean]
        if it >= 2 and pts_loc.shape[0] > 100:
            resid_prev = np.abs(np.linalg.norm(pts_loc - c_cur[None, :], axis=1) - r_cur)
            inliers = resid_prev < max(1.5, 2.5 / eff_vox_um)
            if np.count_nonzero(inliers) >= 50:
                pts_loc = pts_loc[inliers]
        if pts_loc.shape[0] > 25000:
            rng = np.random.default_rng(42 + it)
            pts_loc = pts_loc[rng.choice(pts_loc.shape[0], size=25000, replace=False)]

        pts_loc_final = pts_loc
        fit = least_squares(
            lambda p: np.linalg.norm(pts_loc_final - p[:3][None, :], axis=1) - p[3],
            np.append(c_cur, r_cur),
            loss="cauchy",
            f_scale=0.5,
        )
        c_cur, r_cur = fit.x[:3], float(fit.x[3])

    if pts_loc_final.shape[0] == 0:
        raise ValueError("No clean sphere-to-air surface points found around seed_center_zyx_vox.")

    resid_s = np.abs(np.linalg.norm(pts_loc_final - c_cur[None, :], axis=1) - r_cur)
    rmse_vox = float(np.sqrt(np.mean(resid_s * resid_s))) * stride
    c_glob = (z0 + c_cur[0] * stride, y0 + c_cur[1] * stride, x0 + c_cur[2] * stride)
    r_glob = r_cur * stride
    diam_vox = 2.0 * r_glob
    nom_diam_um = diam_vox * float(nominal_voxel_um)
    cal_vox_um = float(reference_diameter_um) / diam_vox
    err_pct = (cal_vox_um / float(nominal_voxel_um) - 1.0) * 100.0

    return SphereFitResult(
        center_zyx_vox=(float(c_glob[0]), float(c_glob[1]), float(c_glob[2])),
        radius_vox=r_glob,
        diameter_vox=diam_vox,
        nominal_voxel_um=float(nominal_voxel_um),
        apparent_diameter_nominal_um=nom_diam_um,
        calibrated_voxel_um=cal_vox_um,
        voxel_scale_error_pct=err_pct,
        sphericity_rmse_vox=rmse_vox,
        sphericity_rmse_um=rmse_vox * cal_vox_um,
        num_surface_points=int(pts_loc_final.shape[0]),
    )


def read_i13_nexus_stage_metadata(nexus_path: Path | str) -> Dict[str, Any]:
    """Read sample stage, camera bore-sight, turret/scintillator, and timing metadata from raw I13-2 .nxs."""
    fields = {
        "title": "entry1/title",
        "experiment_identifier": "entry1/experiment_identifier",
        "start_time": "entry1/start_time",
        "end_time": "entry1/end_time",
        "turret_name": "entry1/before_scan/det_cfg/turret_name",
        "focus_mm": "entry1/before_scan/det_cfg/focus",
        "translate_x_mm": "entry1/before_scan/translate_x/translate_x",
        "cs1_x_mm": "entry1/before_scan/cs1/cs1_x",
        "cs1_y_mm": "entry1/before_scan/cs1/cs1_y",
        "cs1_z_mm": "entry1/before_scan/cs1/cs1_z",
        "ss1_samplex_um": "entry1/before_scan/sample_stage/ss1_samplex",
        "ss1_sampley_um": "entry1/before_scan/sample_stage/ss1_sampley",
        "ss1_samplez_um": "entry1/before_scan/sample_stage/ss1_samplez",
        "ss1_X_mm": "entry1/before_scan/sample_stage/ss1_X",
        "ss1_Y_mm": "entry1/before_scan/sample_stage/ss1_Y",
        "ss1_Z_mm": "entry1/before_scan/sample_stage/ss1_Z",
        "ss1_pitch_deg": "entry1/before_scan/sample_stage/ss1_pitch",
        "ss1_roll_deg": "entry1/before_scan/sample_stage/ss1_roll",
        "detector_distance_mm": "entry1/tomo_entry/instrument/detector/distance",
        "nominal_pixel_size_um": "entry1/tomo_entry/instrument/detector/x_pixel_size",
    }
    out: Dict[str, Any] = {}
    with h5py.File(nexus_path, "r") as fh:
        for key, h5_path in fields.items():
            if h5_path not in fh:
                continue
            val = fh[h5_path][()]
            if isinstance(val, bytes):
                sval = val.decode("utf-8", "replace")
                try:
                    out[key] = float(sval) if key.endswith("_mm") else sval
                except ValueError:
                    out[key] = sval
            elif isinstance(val, np.generic):
                out[key] = val.item()
            else:
                out[key] = val
    return out


def refit_i13_ladder_float32(
    h5_dir: Path | str,
    out_json: Path | str,
    out_certified_yaml: Optional[Path | str] = None,
    z0: int = 640,
    z1: int = 1280,
    stride: int = 4,
    valid_radius_fraction: float = 0.82,
    max_iterations: int = 120,
) -> Dict[str, Any]:
    """Stream-refit I13-2 7-DOF similarity transforms directly on 32-bit float Savu HDF5 reconstructions."""
    from basecoat import read_savu_subvolume

    hdir = Path(h5_dir)
    scan_specs: Dict[str, Tuple[float, float]] = {
        "169068": (2.6000, 2.5945),
        "169067": (1.6250, 1.6212),
        "169066": (0.8125, 0.8006),
        "169065": (0.3250, 0.3211),
    }

    def _resolve_scan_h5(scan_id: str) -> Path:
        for pat in (
            f"{scan_id}_tomo_p4_tomopy_recon.h5",
            f"{scan_id}_recon.h5",
            f"{scan_id}.h5",
        ):
            cand = hdir / pat
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Could not find 32-bit float HDF5 for I13-2 scan {scan_id} inside {hdir}")

    loaded: Dict[str, Tuple[np.ndarray, Tuple[float, float, float], Tuple[float, float, float]]] = {}
    ref_hr_nom = 0.8125
    for sid, (nom_um, _cal_um) in scan_specs.items():
        p = _resolve_scan_h5(sid)
        pre_stride = 1
        full_zyx_prov: Optional[List[int]] = None
        z_start_prov = 0
        y_start_prov = 0
        x_start_prov = 0
        with h5py.File(p, "r") as fh:
            if "provenance_json" in fh.attrs:
                prov = json.loads(str(fh.attrs["provenance_json"]))
                pre_stride = int(prov.get("stride", 1))
                full_zyx_prov = [int(v) for v in prov["full_shape_zyx"]]
                z_start_prov = int(prov.get("z_range", [0, 0])[0])
                y_start_prov = int(prov.get("y_range", [0, 0])[0])
                x_start_prov = int(prov.get("x_range", [0, 0])[0])

        eff_read_stride = 1 if pre_stride > 1 else max(1, int(stride))
        eff_nom_um = float(nom_um) * pre_stride

        if pre_stride > 1 and full_zyx_prov is not None:
            # Pre-strided Zenodo cache: express origin relative to full Savu optical centre in um
            vol = read_savu_subvolume(
                p,
                stride=1,
                voxel_size_um=eff_nom_um,
                origin_um=(
                    (z_start_prov - 0.5 * (full_zyx_prov[0] - 1)) * nom_um,
                    (y_start_prov - 0.5 * (full_zyx_prov[1] - 1)) * nom_um,
                    (x_start_prov - 0.5 * (full_zyx_prov[2] - 1)) * nom_um,
                ),
                space=f"i13_{sid}",
                dtype=np.float32,
            )
        else:
            from basecoat import open_savu_h5

            with open_savu_h5(p) as lv:
                nz_full, ny_full, nx_full = (int(lv.shape[0]), int(lv.shape[1]), int(lv.shape[2]))
            if nz_full >= 512:
                z_mid_ref = 0.5 * (nz_full - 1)
                z_lo = int(np.clip(round(z_mid_ref + (z0 - z_mid_ref) * ref_hr_nom / nom_um), 0, nz_full - 8))
                z_hi = int(np.clip(round(z_mid_ref + (z1 - z_mid_ref) * ref_hr_nom / nom_um), z_lo + 8, nz_full))
                orig_zyx = (
                    (z_lo - 0.5 * (nz_full - 1)) * nom_um,
                    -0.5 * (ny_full - 1) * nom_um,
                    -0.5 * (nx_full - 1) * nom_um,
                )
            else:
                z_lo = max(0, int(round(z0 * ref_hr_nom / nom_um)))
                z_hi = min(nz_full, max(z_lo + 8, int(round(z1 * ref_hr_nom / nom_um))))
                orig_zyx = (z_lo * nom_um, 0.0, 0.0)

            vol = read_savu_subvolume(
                p,
                zyx_slices=(slice(z_lo, z_hi), slice(None), slice(None)),
                stride=eff_read_stride,
                voxel_size_um=nom_um,
                origin_um=orig_zyx,
                space=f"i13_{sid}",
                dtype=np.float32,
            )

        sp_um = vol.spacing_in("um")
        orig_um = vol.origin_in("um")
        loaded[sid] = (
            np.asarray(vol.data, dtype=np.float32),
            (float(sp_um[0]), float(sp_um[1]), float(sp_um[2])),
            (float(orig_um[0]), float(orig_um[1]), float(orig_um[2])),
        )

    from scipy.ndimage import zoom as nd_zoom
    from .cross_beamline_audit import _locate_best_3d_overlap_and_chirality

    pair_defs = [
        ("1p604x", "169068", "169067", 1.6),
        ("2p026x", "169067", "169066", 2.0),
        ("2p493x", "169066", "169065", 2.5),
        ("5p051x", "169067", "169065", 5.0),
    ]
    tracks_out: Dict[str, Any] = {}
    bc_rungs: Dict[str, BasecoatSimilarityTransform3D] = {}

    for tname, lr_id, hr_id, nom_ratio in pair_defs:
        lr_arr, lr_sp, lr_orig = loaded[lr_id]
        hr_arr, hr_sp, hr_orig = loaded[hr_id]

        # When HR spans nearly the full capillary height (e.g. 169067 inside 169068), take its clean upper pellet slab
        if hr_arr.shape[0] >= 48 and (hr_arr.shape[0] * hr_sp[0]) > 0.72 * (lr_arr.shape[0] * lr_sp[0]):
            z_cut0 = int(round(0.36 * hr_arr.shape[0]))
            z_cut1 = int(round(0.92 * hr_arr.shape[0]))
            hr_orig = (hr_orig[0] + z_cut0 * hr_sp[0], hr_orig[1], hr_orig[2])
            hr_arr = hr_arr[z_cut0:z_cut1]

        # Coarse 3D FFT NCC turret bore-sight alignment when LR spans a wider physical FOV than HR
        ncc_peak: Optional[float] = None
        hr_scale_to_lr = hr_sp[0] / lr_sp[0]
        hr_on_lr = (
            nd_zoom(hr_arr, zoom=hr_scale_to_lr, order=1)
            if abs(hr_scale_to_lr - 1.0) > 0.05 and min(hr_arr.shape) >= 24
            else hr_arr
        )
        my_t = int(round(0.10 * hr_on_lr.shape[1])) if hr_on_lr.shape[1] >= 40 else 0
        mx_t = int(round(0.10 * hr_on_lr.shape[2])) if hr_on_lr.shape[2] >= 40 else 0
        hr_tmpl = (
            hr_on_lr[:, my_t : hr_on_lr.shape[1] - my_t, mx_t : hr_on_lr.shape[2] - mx_t]
            if (my_t > 0 and mx_t > 0)
            else hr_on_lr
        )
        mov_sub = lr_arr
        mov_orig = lr_orig
        if (
            min(hr_tmpl.shape) >= 16
            and lr_arr.shape[0] > hr_tmpl.shape[0] + 6
            and lr_arr.shape[1] > hr_tmpl.shape[1] + 6
            and lr_arr.shape[2] > hr_tmpl.shape[2] + 6
        ):
            _, lr_c_zyx, pk = _locate_best_3d_overlap_and_chirality(hr_tmpl, lr_arr, test_flip_x=False)
            ncc_peak = round(float(pk), 5)
            cz, cy, cx = (int(lr_c_zyx[0]), int(lr_c_zyx[1]), int(lr_c_zyx[2]))
            hz = min(int(round(0.60 * hr_on_lr.shape[0])), cz, lr_arr.shape[0] - cz)
            hy = min(int(round(0.60 * hr_on_lr.shape[1])), cy, lr_arr.shape[1] - cy)
            hx = min(int(round(0.60 * hr_on_lr.shape[2])), cx, lr_arr.shape[2] - cx)
            if min(hz, hy, hx) >= 8:
                mov_sub = lr_arr[cz - hz : cz + hz, cy - hy : cy + hy, cx - hx : cx + hx].copy()
                mov_orig = (
                    lr_orig[0] + (cz - hz) * lr_sp[0],
                    lr_orig[1] + (cy - hy) * lr_sp[1],
                    lr_orig[2] + (cx - hx) * lr_sp[2],
                )

        hr_mask = radial_non_cupping_mask(hr_arr.shape, valid_radius_fraction=valid_radius_fraction).astype(np.uint8)
        lr_mask = radial_non_cupping_mask(mov_sub.shape, valid_radius_fraction=0.95).astype(np.uint8)
        fit_res = register_3d_similarity(
            fixed_zyx=hr_arr,
            moving_zyx=mov_sub,
            fixed_spacing_zyx_um=hr_sp,
            moving_spacing_zyx_um=lr_sp,
            fixed_mask_zyx=hr_mask,
            moving_mask_zyx=lr_mask,
            fixed_origin_zyx_um=hr_orig,
            moving_origin_zyx_um=mov_orig,
            max_iterations=max_iterations,
            shrink_factors=(4, 2, 1),
            smoothing_sigmas=(2.0, 1.0, 0.0),
        )
        bc_tx = fit_res.transform.to_basecoat(from_space=f"i13_{hr_id}", to_space=f"i13_{lr_id}")
        bc_rungs[tname] = bc_tx
        true_mag = float(nom_ratio) / max(float(fit_res.transform.scale), 1e-12)
        tracks_out[tname] = {
            "lr_scan": lr_id,
            "hr_scan": hr_id,
            "nominal_ratio": nom_ratio,
            "true_magnification_ratio": round(true_mag, 5),
            "fitted_scale_factor_lr_over_hr_nom": round(float(fit_res.transform.scale), 6),
            "coarse_3d_fft_ncc_peak": ncc_peak,
            "final_mattes_mi": round(float(fit_res.final_metric_value), 6),
            "similarity_transform_hr_to_lr": asdict(fit_res.transform),
            "tre_mean_um": fit_res.tre_mean_um,
            "tre_median_um": fit_res.tre_median_um,
            "tre_p95_um": fit_res.tre_p95_um,
            "num_matched_landmarks": fit_res.num_matched_landmarks,
        }

    # Chain 8p101x (i13_169065 -> i13_169066 -> i13_169067 -> i13_169068) via basecoat .then_similarity()
    bc_65_to_68 = bc_rungs["2p493x"].then_similarity(bc_rungs["2p026x"]).then_similarity(bc_rungs["1p604x"])
    dto_8x = SimilarityTransform3D.from_basecoat(bc_65_to_68)
    tracks_out["8p101x"] = {
        "exploratory": True,
        "chained_from": ["2p493x", "2p026x", "1p604x"],
        "lr_scan": "169068",
        "hr_scan": "169065",
        "nominal_ratio": 8.0,
        "true_magnification_ratio": round(8.0 / max(float(dto_8x.scale), 1e-12), 5),
        "fitted_scale_factor_lr_over_hr_nom": round(float(dto_8x.scale), 6),
        "similarity_transform_hr_to_lr": asdict(dto_8x),
    }

    payload: Dict[str, Any] = {
        "schema_version": "2.1.0",
        "status": "refitted_on_32bit_float32_savu_volumes",
        "z_window_ref_0p8125um": [int(z0), int(z1)],
        "stream_stride": int(stride),
        "valid_radius_fraction": float(valid_radius_fraction),
        "tracks": tracks_out,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if out_certified_yaml is not None:
        import yaml

        ypath = Path(out_certified_yaml)
        ypath.parent.mkdir(parents=True, exist_ok=True)
        existing: Dict[str, Any] = {}
        if ypath.is_file():
            existing = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
        existing["float32_savu_refit"] = payload
        ypath.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")

    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 0B: Refit 7-DOF I13-2 multi-magnification similarity transforms on 32-bit float Savu HDF5s."
    )
    parser.add_argument("--h5-dir", type=Path, required=True, help="Directory containing 169065..169068 Savu HDF5 files.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/i13_float32_refitted_transforms.json"),
        help="Output JSON path for refitted 32-bit 7-DOF transforms.",
    )
    parser.add_argument(
        "--out-certified-yaml",
        type=Path,
        default=None,
        help="Optional certified_regions YAML path to update with `float32_savu_refit` section.",
    )
    parser.add_argument("--z0", type=int, default=640, help="Clean slab start z-index in 169066 (0.8125 um) coordinates.")
    parser.add_argument("--z1", type=int, default=1280, help="Clean slab stop z-index in 169066 (0.8125 um) coordinates.")
    parser.add_argument("--stride", type=int, default=4, help="Out-of-core spatial stride for multi-resolution fitting.")
    parser.add_argument("--valid-radius-fraction", type=float, default=0.82)
    parser.add_argument("--max-iterations", type=int, default=120)
    args = parser.parse_args(argv)

    summary = refit_i13_ladder_float32(
        h5_dir=args.h5_dir,
        out_json=args.out_json,
        out_certified_yaml=args.out_certified_yaml,
        z0=args.z0,
        z1=args.z1,
        stride=args.stride,
        valid_radius_fraction=args.valid_radius_fraction,
        max_iterations=args.max_iterations,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

