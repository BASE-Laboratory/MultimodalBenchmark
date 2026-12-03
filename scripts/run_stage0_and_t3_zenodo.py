#!/usr/bin/env python3
"""Turnkey non-SLURM runner for Stage 0A-2, Stage 0B, Stage 0C, and Task T3 baselines via public Zenodo.

Streams strided 32-bit `float32` Savu sub-volumes over HTTP 206 multi-range requests (`registration._zenodo_savu_stream`)
and downloads DIAD XRD-CT sinograms from `10.5281/zenodo.13329639` so all CPU geometry audits and Task T3
registration + OpenImpala transport baselines run without SCARF/Hamilton or 270+ GB local disk staging.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.run_t3_registration_suite import main as run_t3_cli_main
from registration._zenodo_savu_stream import download_zenodo_file, stream_zenodo_savu_subvolume_to_h5
from registration.cross_beamline_audit import run_cross_beamline_cli_audit
from registration.diad_correlative import run_diad_correlative_cli_audit
from registration.i13_ladder import refit_i13_ladder_float32

ZENODO_SAVU_URLS: Dict[str, tuple[str, str, float]] = {
    "169068": (
        "https://zenodo.org/records/12206815/files/tomo_p4_tomopy_recon.h5?download=1",
        "4-TomopyRecon-tomo/data",
        2.6000,
    ),
    "169067": (
        "https://zenodo.org/records/13327651/files/tomo_p4_tomopy_recon.h5?download=1",
        "4-TomopyRecon-tomo/data",
        1.6250,
    ),
    "169066": (
        "https://zenodo.org/records/13327682/files/tomo_p4_tomopy_recon.h5?download=1",
        "4-TomopyRecon-tomo/data",
        0.8125,
    ),
    "169065": (
        "https://zenodo.org/records/13327692/files/tomo_p4_tomopy_recon.h5?download=1",
        "4-TomopyRecon-tomo/data",
        0.3250,
    ),
    "k11-43334": (
        "https://zenodo.org/records/13349402/files/tomo_p4_astra_recon_gpu.h5?download=1",
        "4-AstraReconGpu-tomo/data",
        0.5400,
    ),
}

XRDCT_RECORD_BASE = "https://zenodo.org/records/13329639/files"
XRDCT_25UM_SCANS = (43322, 43323, 43324, 43325)
XRDCT_50UM_KEY_SCANS = (43344, 43345, 43346, 43395, 43398, 43399)
XRDCT_50UM_ALL_SCANS = tuple(list(range(43336, 43348)) + list(range(43393, 43401)))


def _derive_stride4_pellet_h5_from_stride2_169067(
    src_h5: Path,
    dst_h5: Path,
    z_min_full: int = 480,
    sub_stride: int = 1,
) -> Path:
    """Stage the already-streamed stride-2 `169067` (`3.25 um`) cache for Stage 0B multi-rung fitting."""
    if dst_h5.is_file():
        with h5py.File(dst_h5, "r") as chk:
            if "provenance_json" in chk.attrs:
                old_p = json.loads(str(chk.attrs["provenance_json"]))
                if int(old_p.get("z_range", [9999, 0])[0]) <= int(z_min_full) and int(old_p.get("stride", 99)) == 2 * int(sub_stride):
                    return dst_h5
    with h5py.File(src_h5, "r") as fh:
        vol = np.asarray(fh["volume"][:], dtype=np.float32)
        prov = json.loads(str(fh.attrs["provenance_json"]))
    z0_src = int(prov["z_range"][0])
    s_src = int(prov["stride"])
    idx0 = max(0, (int(z_min_full) - z0_src) // s_src)
    sub = vol[idx0::sub_stride, ::sub_stride, ::sub_stride].copy()
    new_prov = dict(prov)
    new_prov["z_range"] = [z0_src + idx0 * s_src, int(prov["z_range"][1])]
    new_prov["stride"] = s_src * int(sub_stride)
    new_prov["effective_voxel_size_um"] = float(prov["nominal_voxel_um"]) * s_src * int(sub_stride)

    dst_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst_h5, "w") as out_fh:
        out_fh.create_dataset("volume", data=sub, chunks=True)
        out_fh.attrs["stream_complete"] = True
        out_fh.attrs["effective_voxel_size_um"] = new_prov["effective_voxel_size_um"]
        out_fh.attrs["provenance_json"] = json.dumps(new_prov)
    return dst_h5


def run_pipeline(
    cache_dir: Path,
    outputs_dir: Path,
    steps: Sequence[str],
    all_50um: bool = False,
    min_interval_sec: float = 0.54,
) -> Dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    xrdct_dir = cache_dir / "xrdct"
    i13_ladder_dir = cache_dir / "i13_ladder_float32"
    i13_ladder_dir.mkdir(parents=True, exist_ok=True)

    diad_h5 = cache_dir / "k11-43334_stride6_float32.h5"
    i13_67_s2_h5 = cache_dir / "169067_stride2_capillary_float32.h5"
    stage0a_json = outputs_dir / "stage0a_diad_correlative.json"
    stage0a_png = outputs_dir / "stage0a_diad_correlative_qc.png"
    stage0c_yaml = outputs_dir / "stage0c_cross_beamline_regions.yaml"
    stage0c_png = outputs_dir / "stage0c_cross_beamline_qc.png"
    t3_out_dir = outputs_dir / "t3_registration_baselines"
    stage0b_json = outputs_dir / "i13_float32_refitted_transforms.json"
    cert_yaml = REPO_ROOT / "configs" / "i13_certified_regions.yaml"

    summary_out: Dict[str, Any] = {}

    if "1" in steps or "all" in steps:
        diad_url, diad_ds, diad_vox = ZENODO_SAVU_URLS["k11-43334"]
        print("=== [1/5] Streaming DIAD k11-43334 32-bit XCT (stride=6 -> 3.24 um, 1.08 mm capillary FOV) ===", flush=True)
        # [280, 2280) spans 2000 px = 1.08 mm (wider than 1.00 mm capillary OD and 975 um XRD-CT span)
        r1 = stream_zenodo_savu_subvolume_to_h5(
            diad_url,
            diad_ds,
            diad_h5,
            y_range=(280, 2280),
            x_range=(280, 2280),
            stride=6,
            nominal_voxel_um=diad_vox,
            min_interval_sec=min_interval_sec,
        )
        summary_out["step1_diad_h5"] = r1

    if "2" in steps or "all" in steps:
        from concurrent.futures import ThreadPoolExecutor

        print("=== [2/5] Downloading DIAD XRD-CT sinograms & running Stage 0A-2 correlative z-audit ===", flush=True)
        dl_jobs = [
            (f"{XRDCT_RECORD_BASE}/k11-{sid25}-diffraction-DiffInt_Mask_Azz_Txt.nxs?download=1", xrdct_dir / f"k11-{sid25}-diffraction-DiffInt_Mask_Azz_Txt.nxs")
            for sid25 in XRDCT_25UM_SCANS
        ]
        scans_50 = XRDCT_50UM_ALL_SCANS if all_50um else XRDCT_50UM_KEY_SCANS
        for sid50 in scans_50:
            fname = f"k11-{sid50}-diffraction-DiffInt_Mask_Azz_Txt_50um.nxs"
            dl_jobs.append((f"{XRDCT_RECORD_BASE}/{fname}?download=1", xrdct_dir / fname))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda j: download_zenodo_file(j[0], j[1]), dl_jobs))

        s0a_rep = run_diad_correlative_cli_audit(
            diad_xct_h5=diad_h5,
            xrdct_dir=xrdct_dir,
            out_json=stage0a_json,
            qc_png=stage0a_png,
            xct_voxel_um=0.54 * 6,
            z_stride=1,
            yx_stride=1,
        )
        print("Stage 0A-2 correlative axial pairing:", json.dumps(s0a_rep.get("correlative_xct_axial_pairing", {}), indent=2), flush=True)
        summary_out["step2_stage0a"] = str(stage0a_json)

    if "3" in steps or "all" in steps:
        print("=== [3/5] Streaming I13-2 169067 32-bit XCT (stride=2 -> 3.25 um) & running Stage 0C ===", flush=True)
        i13_67_url, i13_67_ds, i13_67_vox = ZENODO_SAVU_URLS["169067"]
        # 760x760 px at 1.625 um = 1.235 mm x 1.235 mm around fg_com=(1271, 1170); z=[480, 2000) = 2.47 mm height
        stream_zenodo_savu_subvolume_to_h5(
            i13_67_url,
            i13_67_ds,
            i13_67_s2_h5,
            z_range=(480, 2000),
            y_range=(890, 1650),
            x_range=(790, 1550),
            stride=2,
            nominal_voxel_um=i13_67_vox,
            min_interval_sec=0.48,
        )

        s0c_rep = run_cross_beamline_cli_audit(
            i13_h5=i13_67_s2_h5,
            diad_h5=diad_h5,
            out_yaml=stage0c_yaml,
            qc_png=stage0c_png,
            i13_voxel_um=1.625 * 2,
            diad_voxel_um=0.54 * 6,
            i13_stride=1,
            diad_stride=1,
        )
        print(
            f"Stage 0C status={s0c_rep.get('stage0c_status')} slip_um={s0c_rep.get('pellet_vs_fiducial_slip_um')} "
            f"max_octant_drift_um={s0c_rep.get('max_octant_drift_um')} flip_x={s0c_rep.get('provenance', {}).get('diad_astra_flip_x_detected')}",
            flush=True,
        )
        summary_out["step3_stage0c"] = str(stage0c_yaml)

    if "4" in steps or "all" in steps:
        print("=== [4/5] Running Task T3 registration baseline suite + OpenImpala transport evaluation ===", flush=True)
        rc = run_t3_cli_main(
            [
                "--stage0c-yaml",
                str(stage0c_yaml),
                "--i13-h5",
                str(i13_67_s2_h5),
                "--diad-h5",
                str(diad_h5),
                "--out-dir",
                str(t3_out_dir),
                "--stride",
                "1",
            ]
        )
        if rc != 0:
            raise RuntimeError(f"Task T3 baseline runner exited with code {rc}")
        summary_out["step4_t3_summary"] = str(t3_out_dir / "t3_registration_summary.json")

    if "5" in steps or "all" in steps:
        print("=== [5/5] Streaming I13-2 ladder 32-bit pellet slabs (169068, 169066, 169065) & refitting 7-DOF ===", flush=True)
        _derive_stride4_pellet_h5_from_stride2_169067(
            i13_67_s2_h5, i13_ladder_dir / "169067_tomo_p4_tomopy_recon.h5", z_min_full=480, sub_stride=1
        )

        u68, ds68, v68 = ZENODO_SAVU_URLS["169068"]
        stream_zenodo_savu_subvolume_to_h5(
            u68,
            ds68,
            i13_ladder_dir / "169068_tomo_p4_tomopy_recon.h5",
            z_range=(750, 1750),
            y_range=(850, 1750),
            x_range=(850, 1750),
            stride=4,
            nominal_voxel_um=v68,
            min_interval_sec=min_interval_sec,
        )

        u66, ds66, v66 = ZENODO_SAVU_URLS["169066"]
        stream_zenodo_savu_subvolume_to_h5(
            u66,
            ds66,
            i13_ladder_dir / "169066_tomo_p4_tomopy_recon.h5",
            z_range=(680, 1800),
            y_range=(650, 1950),
            x_range=(550, 1850),
            stride=4,
            nominal_voxel_um=v66,
            min_interval_sec=min_interval_sec,
        )

        u65, ds65, v65 = ZENODO_SAVU_URLS["169065"]
        stream_zenodo_savu_subvolume_to_h5(
            u65,
            ds65,
            i13_ladder_dir / "169065_tomo_p4_tomopy_recon.h5",
            z_range=(600, 1880),
            y_range=(350, 2150),
            x_range=(350, 2150),
            stride=4,
            nominal_voxel_um=v65,
            min_interval_sec=min_interval_sec,
        )

        s0b_rep = refit_i13_ladder_float32(
            h5_dir=i13_ladder_dir,
            out_json=stage0b_json,
            out_certified_yaml=cert_yaml,
            stride=4,
            max_iterations=160,
        )
        print("Stage 0B 32-bit 7-DOF refit summary:", json.dumps(
            {k: {"ratio": v["true_magnification_ratio"], "scale": v["fitted_scale_factor_lr_over_hr_nom"], "tre_mean_um": v.get("tre_mean_um")} for k, v in s0b_rep["tracks"].items()},
            indent=2,
        ), flush=True)
        summary_out["step5_stage0b"] = str(stage0b_json)

    return summary_out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--step",
        nargs="+",
        default=["all"],
        choices=["1", "2", "3", "4", "5", "all"],
        help="Pipeline step(s) to execute (1=DIAD XCT stream, 2=Stage 0A-2, 3=Stage 0C, 4=Task T3, 5=Stage 0B).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "data" / "cache" / "zenodo_streamed",
        help="Gitignored cache directory for streamed Savu HDF5 sub-volumes and XRD-CT sinograms.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Output directory for Stage 0 JSON/YAML/PNG artefacts and Task T3 baseline scores.",
    )
    parser.add_argument(
        "--all-50um",
        action="store_true",
        help="Download and align all twenty 50 um XRD-CT scans instead of the 6 candidate/matched heights.",
    )
    parser.add_argument(
        "--min-interval-sec",
        type=float,
        default=0.54,
        help="Minimum interval between multi-range HTTP requests across worker pool (~111 req/min < 133 req/min Zenodo limit).",
    )
    args = parser.parse_args(argv)
    res = run_pipeline(
        cache_dir=args.cache_dir,
        outputs_dir=args.outputs_dir,
        steps=args.step,
        all_50um=args.all_50um,
        min_interval_sec=args.min_interval_sec,
    )
    print("ZENODO_STEP_COMPLETE:", json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
