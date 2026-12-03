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
    fix_img = sitk.GetImageFromArray(np.asarray(fixed_zyx, dtype=np.float32))
    mov_img = sitk.GetImageFromArray(np.asarray(moving_zyx, dtype=np.float32))
    fix_img.SetSpacing((sx, sy, sz))
    mov_img.SetSpacing((sx, sy, sz))

    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(128)
    matcher.SetNumberOfMatchPoints(16)
    matcher.ThresholdAtMeanIntensityOn()
    mov_matched = matcher.Execute(mov_img, fix_img)

    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(int(num_iterations))
    demons.SetStandardDeviations(1.5)
    disp_field = demons.Execute(fix_img, mov_matched)
    disp_tx = sitk.DisplacementFieldTransform(disp_field)

    warped_img = sitk.Resample(
        mov_img,
        fix_img,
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
    voxelmorph_cmd: Optional[str] = None,
) -> Dict[str, Any]:
    """Run and evaluate Task T3 registration baselines against Stage 0C fiducial reference."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    ref_bundle = build_t3_reference_bundle_from_stage0c(
        stage0c_yaml=stage0c_yaml,
        fixed_diad_zyx=fixed_diad_zyx,
        diad_spacing_zyx_um=diad_spacing_zyx_um,
        fiducial_mask_zyx=fiducial_mask_zyx,
    )
    ref_npz = dest / "t3_stage0c_reference.npz"
    np.savez_compressed(ref_npz, **ref_bundle)

    fid_pts = ref_bundle["fiducial_points_xyz_um"]
    oct_pts = ref_bundle["pellet_octants_xyz_um"]
    mov_matched = match_histograms_masked(moving_i13_zyx, fixed_diad_zyx)

    score_records: List[Dict[str, Any]] = []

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
            "pred": np.asarray(aligned_zyx, dtype=np.float32),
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
    id_tx = SimilarityTransform3D(
        matrix_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_xyz_um=(0.0, 0.0, 0.0),
        center_xyz_um=(0.0, 0.0, 0.0),
        scale=1.0,
        versor_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    id_aligned = resample_moving_to_fixed_zyx(
        moving_zyx=moving_i13_zyx,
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

    # 2 & 3. 3-DOF Rigid and 7-DOF NMI across multi-start translation perturbation seeds
    best_7dof_tx: Optional[SimilarityTransform3D] = None
    best_7dof_aligned: Optional[np.ndarray] = None

    for method_id, allow_scale in (("3dof_rigid_nmi", False), ("7dof_similarity_nmi", True)):
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            jitter_um = tuple(float(v) for v in rng.normal(0.0, 1.5, size=3))
            mov_orig = (jitter_um[2], jitter_um[1], jitter_um[0])
            reg_res = register_3d_similarity(
                fixed_zyx=fixed_diad_zyx,
                moving_zyx=mov_matched,
                fixed_spacing_zyx_um=diad_spacing_zyx_um,
                moving_spacing_zyx_um=i13_spacing_zyx_um,
                moving_origin_zyx_um=mov_orig,
                metric="mattes_mi",
                max_iterations=max_iterations,
                shrink_factors=(2, 1),
                smoothing_sigmas=(1.0, 0.0),
                allow_scale=allow_scale,
            )
            tx = SimilarityTransform3D(
                matrix_3x3=reg_res.transform.matrix_3x3,
                translation_xyz_um=(
                    reg_res.transform.translation_xyz_um[0] - jitter_um[0],
                    reg_res.transform.translation_xyz_um[1] - jitter_um[1],
                    reg_res.transform.translation_xyz_um[2] - jitter_um[2],
                ),
                center_xyz_um=reg_res.transform.center_xyz_um,
                scale=reg_res.transform.scale,
                versor_xyzw=reg_res.transform.versor_xyzw,
            )
            aligned = resample_moving_to_fixed_zyx(
                moving_zyx=moving_i13_zyx,
                moving_spacing_zyx_um=i13_spacing_zyx_um,
                fixed_shape_zyx=fixed_diad_zyx.shape,
                fixed_spacing_zyx_um=diad_spacing_zyx_um,
                transform=tx,
            )
            _score_and_save(
                method_id,
                tx.transform_points_xyz_um(fid_pts),
                tx.transform_points_xyz_um(oct_pts),
                aligned,
                pred_scale=tx.scale,
                run_tag=f"seed{int(seed)}",
            )
            if allow_scale and best_7dof_tx is None:
                best_7dof_tx = tx
                best_7dof_aligned = aligned

    # 4. Built-in Deformable refinement on top of 7-DOF initialization (3D Diffeomorphic Demons)
    assert best_7dof_tx is not None and best_7dof_aligned is not None
    warped_demons, dem_fid_local, dem_oct_local = _run_diffeomorphic_demons_3d(
        fixed_zyx=fixed_diad_zyx,
        moving_zyx=best_7dof_aligned,
        spacing_zyx_um=diad_spacing_zyx_um,
        points_xyz_um=fid_pts,
        octant_points_xyz_um=oct_pts,
        num_iterations=20,
    )
    _score_and_save(
        "demons_deformable",
        best_7dof_tx.transform_points_xyz_um(dem_fid_local),
        best_7dof_tx.transform_points_xyz_um(dem_oct_local),
        warped_demons,
        pred_scale=None,
        run_tag="single",
    )

    # Optional external VoxelMorph CLI adapter (`{fixed}`, `{moving}`, `{out_npz}`)
    if voxelmorph_cmd:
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
        default=Path("outputs/stage0c_cross_beamline_regions.yaml"),
        help="Path to Stage 0C certified cross-beamline registration YAML.",
    )
    parser.add_argument("--i13-h5", type=Path, required=True, help="Path to I13-2 169067 float32 Savu HDF5.")
    parser.add_argument("--diad-h5", type=Path, required=True, help="Path to DIAD k11-43334 float32 Savu HDF5.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/t3_registration_baselines"))
    parser.add_argument("--stride", type=int, default=4, help="Spatial downsampling stride for registration slab.")
    parser.add_argument("--z-min", type=int, default=640)
    parser.add_argument("--z-max", type=int, default=1408)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--no-transport", action="store_true", help="Skip OpenImpala physical transport metrics.")
    parser.add_argument("--with-mechanics", action="store_true", help="Also compute 3D homogenised stiffness metrics.")
    parser.add_argument("--voxelmorph-cmd", type=str, default=None, help="Optional VoxelMorph CLI template.")
    args = parser.parse_args(argv)

    if not args.stage0c_yaml.is_file():
        raise FileNotFoundError(
            f"Task T3 is gated until Stage 0C produces '{args.stage0c_yaml}' (run 01_stage0_audit_and_extract.sh first)."
        )

    s = max(1, int(args.stride))
    diad_zyx, _, _ = read_savu_or_zyx_slab(args.diad_h5, z0=args.z_min, z1=args.z_max, z_stride=s, yx_stride=s)
    i13_zyx, _, _ = read_savu_or_zyx_slab(args.i13_h5, z0=args.z_min // 3, z1=args.z_max // 3, z_stride=max(1, s // 2), yx_stride=max(1, s // 2))
    diad_sp = (0.54 * s, 0.54 * s, 0.54 * s)
    s_i13 = max(1, s // 2)
    i13_sp = (1.625 * s_i13, 1.625 * s_i13, 1.625 * s_i13)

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
        voxelmorph_cmd=args.voxelmorph_cmd,
    )
    print(json.dumps({"num_runs": summary["num_runs"], "out_dir": str(args.out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
