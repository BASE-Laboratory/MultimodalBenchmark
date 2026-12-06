"""Aggregate `outputs/t3_registration_baselines/t3_registration_summary.json` into the paper results JSON."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from multimodal_benchmark.evaluator import bootstrap_ci_95

KEYS = (
    "fiducial_tre_mean_um",
    "fiducial_tre_p95_um",
    "scale_rel_err_pct",
    "octant_residual_drift_mean_um",
    "pellet_tre_mean_um",
    "pore_iou",
    "porosity_abs_err",
    "d_eff_rel_err",
    "tortuosity_rel_err",
    "ssa_rel_err",
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    summ = json.loads((root / "outputs/t3_registration_baselines/t3_registration_summary.json").read_text())
    by_m: dict[str, list[dict[str, float]]] = defaultdict(list)
    for run in summ["runs"]:
        by_m[run["method"]].append(run["metrics"])

    agg = {}
    for meth, runs in by_m.items():
        vals = {k: [float(r[k]) for r in runs] for k in KEYS}
        agg[meth] = {
            "num_runs": len(runs),
            "mean": {k: round(float(np.mean(v)), 5) for k, v in vals.items()},
            "std": {k: round(float(np.std(v)), 5) for k, v in vals.items()},
            "bootstrap_ci95": (
                {k: {kk: round(vv, 5) for kk, vv in bootstrap_ci_95(v, n_boot=1000).items()} for k, v in vals.items()}
                if len(runs) > 1
                else {}
            ),
            "per_seed": [{k: round(float(r[k]), 5) for k in KEYS} for r in runs],
        }

    floor = summ["cross_beamline_i13_vs_diad_resolution_floor"]
    out_p = root / "paper/executed_stage0_and_t3_zenodo_results.json"
    data = json.loads(out_p.read_text())
    data["t3_cross_beamline_registration_baselines"] = {
        "transport_reference_mode": summ["transport_reference_mode"],
        "transport_reference_note": (
            "OpenImpala metrics compare each registered DIAD sub-volume against the same-modality Stage 0C "
            "pellet-aligned I13-2 sub-volume; the I13-2 (1.62 um) vs DIAD (0.54 um) optical-resolution gap is "
            "reported separately as cross_beamline_i13_vs_diad_resolution_floor."
        ),
        "seeds": [42, 137, 2026],
        "cross_beamline_i13_vs_diad_resolution_floor": {k: round(float(v), 5) for k, v in floor.items()},
        "aggregated": agg,
    }
    out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    for m, a in agg.items():
        mu, sd = a["mean"], a["std"]
        print(
            f"{m:22s} n={a['num_runs']} TRE={mu['fiducial_tre_mean_um']:.1f}±{sd['fiducial_tre_mean_um']:.1f} "
            f"drift={mu['octant_residual_drift_mean_um']:.1f}±{sd['octant_residual_drift_mean_um']:.1f} "
            f"pelletTRE={mu['pellet_tre_mean_um']:.1f}±{sd['pellet_tre_mean_um']:.1f} "
            f"scale={mu['scale_rel_err_pct']:.2f}±{sd['scale_rel_err_pct']:.2f} "
            f"IoU={mu['pore_iou']:.3f} dDeff={100*mu['d_eff_rel_err']:.1f}±{100*sd['d_eff_rel_err']:.1f}% "
            f"dtau={100*mu['tortuosity_rel_err']:.1f}±{100*sd['tortuosity_rel_err']:.1f}% "
            f"dSSA={100*mu['ssa_rel_err']:.1f}±{100*sd['ssa_rel_err']:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
