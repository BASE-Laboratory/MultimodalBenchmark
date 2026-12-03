#!/usr/bin/env bash
# SLURM Job for Task T3 Cross-Beamline Registration Baselines (I13-2 169067 <-> DIAD k11-43334)
# Runs Nominal Header, 3-DOF Rigid (3 seeds), 7-DOF NMI (3 seeds), and 3D Diffeomorphic Demons (+ optional VoxelMorph),
# scored on fiducial TRE, scale error, octant drift, and OpenImpala physical transport metrics.
# Requires Stage 0C (outputs/stage0c_cross_beamline_regions.yaml) to have completed first.
#SBATCH --job-name=zn13x_t3_reg
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_t3_%j.out

set -euo pipefail
mkdir -p logs outputs/t3_registration_baselines

ZENODO_FLOAT32_DIR="${ZENODO_FLOAT32_DIR:-/work/zn13x_zenodo_float32}"
STAGE0C_YAML="${STAGE0C_YAML:-outputs/stage0c_cross_beamline_regions.yaml}"

if [[ ! -f "${STAGE0C_YAML}" ]]; then
  echo "ERROR: Task T3 cross-beamline registration is gated until Stage 0C (${STAGE0C_YAML}) has run." >&2
  exit 1
fi

python -m baselines.run_t3_registration_suite \
  --stage0c-yaml "${STAGE0C_YAML}" \
  --i13-h5 "${ZENODO_FLOAT32_DIR}/169067_tomo_p4_tomopy_recon.h5" \
  --diad-h5 "${ZENODO_FLOAT32_DIR}/k11-43334_tomo_p4_astra_recon_gpu.h5" \
  --out-dir outputs/t3_registration_baselines \
  --seeds 42 137 2026
