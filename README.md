# MultimodalBenchmark (`Zn-13X-Bench`): 3D Synchrotron XCT & XRD-CT Benchmark Suite

Official codebase (`v2.0.1`, `BSD-3-Clause` licence) for **`Zn-13X-Bench`**, the benchmark (tasks, splits, metrics, code) built on the **`Zn-13X dataset`** published in **Three-dimensional, multimodal synchrotron data for machine learning applications** (*Scientific Data* **12**, 329, 2025; [doi:10.1038/s41597-025-04605-9](https://doi.org/10.1038/s41597-025-04605-9) | [arXiv:2409.07322](https://arxiv.org/abs/2409.07322), `CC-BY-4.0` licence).

**Maintainer:** James Le Houx ([BASE Laboratory](https://github.com/BASE-Laboratory))

The `Zn-13X dataset` images a binderless **Zn-doped Zeolite 13X** catalyst pellet mounted inside a `1 mm` borosilicate glass capillary alongside **fiducials** (the `0.5 mm` ruby sphere and `0.1–0.4 mm` NIST borosilicate beads used to check registration and scale) across two Diamond Light Source (DLS) beamlines and a laboratory diffractometer:

- **Resolution ladder (`I13-2` + `DIAD` XCT):** `I13-2` X-ray computed tomography (XCT) scans at `2.6 µm`, `1.625 µm`, `0.8125 µm`, and `0.325 µm` **voxel size** (the edge length of one 3D pixel; `2110 × 2510 × 2510`, 32-bit float + 8-bit cropped sub-volumes), plus `DIAD` (beamline K11) XCT at `0.54 µm` voxel size (`2160 × 2560 × 2560`).
- **DIAD `XRD-CT` `phase maps`:** Co-mounted X-ray diffraction computed tomography (`XRD-CT`, which maps crystalline phases in 3D) at `50 µm` step size (`20 × 20` slices, 40 projections) and `25 µm` step size (`40 × 40` slices, 79–80 projections), yielding **phase maps** (volumes giving the amount of Na- or Zn-exchanged 13X per voxel) from the `0.005–0.01 Å⁻¹` peak shift between **Na-13X** (`q ≈ 1.651 Å⁻¹`) and **Zn-13X** (`q ≈ 1.656 Å⁻¹`).
- **ISIS Materials Characterisation Laboratory Rigaku SmartLab Powder XRD:** Cu-$K\alpha$ reference patterns for pure Na-13X, partially Zn-exchanged 13X, fully Zn-exchanged 13X, and an empty borosilicate capillary.

---

## Repository Structure

```text
MultimodalBenchmark/
├── configs/
│   ├── manifest.yaml                  # Verified Zenodo DOIs, MD5s, shapes & HDF5 paths
│   ├── i13_benchmark_transforms.json  # 7-DOF transforms (verified on 32-bit float Savu)
│   ├── i13_certified_regions.yaml     # OpenLSR-X --certified-regions compatible transform YAML
│   ├── stage0c_cross_beamline_regions.yaml # Stage 0C cross-beamline fiducial & pellet 7-DOF audit
│   ├── croissant.json                 # MLCommons Croissant 1.0 JSON-LD metadata (v2.0.1)
│   ├── tasks/tasks.yaml               # Formal YAML specs for Tasks T1, T2, T3 & optional T4
│   └── baselines/                     # 3-seed T1 & 4-fold LOSO T2 baseline configs
├── registration/                      # Metrology, stage-motor & 7-DOF registration audits
│   ├── xrdct_reference.py             # Conjugate COR, NNLS unmixing & SB-FRC / 1/2-bit floor
│   ├── diad_correlative.py            # Stage 0A-2: Astra flip_x, XCT<->XRD-CT & /entry stage z
│   ├── i13_ladder.py                  # Stage 0B: 7-DOF I13-2 resolution ladder & fiducial metrology
│   ├── cross_beamline_audit.py        # Stage 0C: Fiducial-vs-pellet slip & octant gate (Task T3)
│   └── _zenodo_savu_stream.py         # HTTP 206 multi-range Savu float32 sub-volume streamer
├── preprocessing/                     # Documented secondary track (NOT a standalone task)
│   ├── artifact_cleanup.py            # Frozen polar de-ringing, ruby z-mask & 360-closure fix
│   ├── extract_benchmark_tracks.py    # SCARF/Hamilton float32 primary/cleaned/lite/NGFF extractor
│   └── prepare_baseline_inputs.py     # Split-sliced TIFF & calibrated .ome.zarr baseline builder
├── tasks/                             # Task specs & submission schema validators
├── splits/                            # LR-voxel-buffered T1 slabs & 4-fold LOSO T2 CV splits
├── baselines/                         # Classical & learned runners (T1, T2, T3 & optional T4)
├── scripts/
│   ├── run_stage0_and_t3_zenodo.py    # Turnkey Zenodo HTTP 206 Stage 0 & Task T3 runner (no HPC needed)
│   └── slurm/                         # Turnkey SCARF/Hamilton SLURM jobs (01..04)
├── src/multimodal_benchmark/          # Core I/O, manifest verifier, OpenImpala & mechanics evaluators
├── DATASHEET.md                       # NeurIPS Datasets & Benchmarks Datasheet (Gebru et al.)
├── evaluate.py                        # Unified CLI evaluator outputting JSON + Markdown rows
└── *.ipynb, DIAD_Savu/, I13_2_Savu/   # Original 2025 Scientific Data companion notebooks
```

---

## `Zn-13X-Bench` Tasks & Two-Track Reference Versioning

- **Primary Reference Track (`raw_float32`, Default):** Registered, **uncleaned** `32-bit float` **real-paired** sub-volumes (two scans of the same sample region at different voxel sizes or modalities, registered, with no **synthetic degradation**) resampled via the 7-DOF transforms in [`configs/i13_benchmark_transforms.json`](configs/i13_benchmark_transforms.json) (verified directly against the `32-bit float` Savu volumes within `0.06%–0.33%` across adjacent rungs).
- **Cleaned Track (`cleaned_dering_v1`, Secondary Documented Track):** Same sub-volumes after frozen conservative polar de-ringing (`98.7–99.2%` phantom edge retention; $|r(\Delta_1, \text{Zn})| \le 0.026$), ruby `z`-masking, and `XRD-CT` `360°`/COR fixes, published with exact difference maps (polynomial cupping and axial $z$-detrending excluded to preserve real $\text{Zn}/\text{Na}$ chemistry).
- **Headline Experiment (`T1`):** A compact `ResNet3D-SR-Lite` is trained in four regimes (`synthetic_clean` **synthetic degradation**, `synthetic_noisy` **semi-synthetic**, **`synthetic_jittered`** **semi-synthetic** `~2.5` HR-voxel 3D registration-jitter control, and `real_paired` **real-paired**) with three seeds each, and scored on `N = 8` disjoint **real-paired** `2.026×` test blocks (`8.101×` retained as exploratory due to `r = 0.07` direct overlap). Scores are image metrics plus **physical metrics** (porosity, tortuosity factor, effective diffusivity and SSA computed with `OpenImpala`), each reported against a noise floor (threshold span, block-to-block spread, adjacent-slice reference-vs-reference) and two attainable ceilings. Full-size `OpenLSR-X` backbones and `--with-mechanics` stiffness (`Willot 2015` rotated-FFT PCG / `SMS`) are optional extensions.

| Task | Pairing & Input | Reference (`raw_float32` Primary) | Baselines | Image & Physical Metrics |
|---|---|---|---|---|
| **T1: XCT Super-Resolution** | **Real-paired** lower-res `I13-2` `float32` scan on the resolution ladder (`1.604×, 2.026×, 2.493×, 5.051×`; `8.101×` exploratory) | Higher-res `I13-2` scan resampled via 7-DOF transform (LR-voxel-buffered slabs above ruby shadow) | `Tricubic`, `Lanczos`, `TV-Deconv`, `ResNet3D-SR-Lite` (4 regimes × 3 seeds); optional `OpenLSR-X` | PSNR, SSIM, 3D FSC (`0.5` and AUC); **physical metrics** (`OpenImpala` porosity, tortuosity factor $\tau$, $D_{\text{eff}}/D_0$, SSA + `±5%` modal-separation threshold sensitivity) |
| **T2: XRD-CT Phase Map Fusion** | **Real-paired** `50 µm` `XRD-CT` `phase maps` (SB-FRC `≤100 µm`, Nyquist-limited) + co-registered `0.54 µm` `DIAD` XCT | `25 µm` `XRD-CT` `phase maps` at `z = 9, 14, 17, 18` (`4 × 40 × 40`, `~2,200` in-pellet px; 4-fold LOSO CV) | `Nearest`, `Bilinear`, `Bicubic`, `Guided Filter`, unmasked cross-modal CNN, `X-FUSE-Lite`; optional full `X-FUSE` | Band-limited (`k ≤ 0.43 cyc/px`) RMSE & smoothed $\chi^2_\nu$; reaction-front position (`µm`), in-pellet Na/Zn corr & pore-mask chemical leakage |
| **T3: Cross-Beamline Registration** | **Real-paired** unaligned `I13-2` (`1.625 µm` voxel size) & `DIAD` (`0.54 µm` voxel size) `float32` XCT | Stage 0C 7-DOF audit ([`configs/stage0c_cross_beamline_regions.yaml`](configs/stage0c_cross_beamline_regions.yaml); `117.12 µm` pellet-vs-fiducial settling) | `Nominal Header`, `3-DOF Rigid`, `7-DOF Similarity`, `3D Demons`, `VoxelMorph-Lite` | Fiducial & pellet TRE (`µm`), scale error (`%`), `2×2×2` octant drift (`µm`); pore IoU and **physical metrics** (`OpenImpala` $\tau$, $D_{\text{eff}}/D_0$, SSA) against a same-modality `I13-2` reference |
| **T4: Sparse-View Reconstruction** *(Optional)* | **Semi-synthetic** subsampled `25 µm` `XRD-CT` sinograms (`10, 20, 40` views of `79`) | Full `40 × 79` continuum-subtracted `25 µm` `phase map` reconstruction | `FBP`, `Non-Neg SIRT`, `ResUNet2D-Lite` post-processing | Smoothed odd/even $\chi^2_\nu$, RMSE, 2D `FRC(0.5)` / `SB-FRC(0.5)`

---

## Installation

### Modern Benchmark Package (`uv` / `pip`, Recommended)

```bash
git clone https://github.com/BASE-Laboratory/MultimodalBenchmark.git
cd MultimodalBenchmark
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[transport,dev]"
```

### Legacy 2025 Paper Notebooks (`conda`)

To run the original 2025 *Scientific Data* companion notebooks (`XRD_Analysis_ascii.ipynb`, `Sinograms.ipynb`, `DiffTomo_Analysis.ipynb`, `I13-2_Alignment.ipynb`):

```bash
conda env create -f multimodal-xrdct.yml
conda activate multimodal-xrdct
jupyter notebook Sinograms.ipynb
```

---

## Quickstart

### 1. Inspect & Verify Zenodo Records (`configs/manifest.yaml`)

> **Errata & Quantitative Data Note:**
> 1. In the published *Scientific Data* paper body text, the reconstructed `DIAD` `0.54 µm` XCT link `10.5281/zenodo.13327988` returns HTTP 404. Use Reference 18's verified DOI **`10.5281/zenodo.13349402`** (`tomo_p4_astra_recon_gpu.h5`), mapped automatically in [`configs/manifest.yaml`](configs/manifest.yaml).
> 2. The `500 MB` `8-bit` cropped sub-volumes (`10.5281/zenodo.14245751`) are suitable for geometric registration previews only; all quantitative pore thresholding and `OpenImpala` physical metrics must use the `32-bit float` reconstructed volumes (`12206815, 13327651, 13327682, 13327692, 13349402`). You can reproduce Stage 0A-2, Stage 0B, Stage 0C, and Task T3 without downloading full `53–57 GB` HDF5 stacks by streaming strided `float32` Savu sub-volumes over HTTP 206 byte-range requests (`python scripts/run_stage0_and_t3_zenodo.py --step all`), or run directly against local Lustre paths on **SCARF** or **Hamilton**.

```bash
# Download lightweight (<4 MB) powder XRD & reconstructed XRD-CT reference files and verify MD5s
mmbench verify-manifest --manifest configs/manifest.yaml --cache-dir data/cache/zenodo --download-lightweight
```

### 2. Stage 0 Registration & Reference Artefact Audit (HTTP 206 Zenodo Stream or SCARF / Hamilton)

```bash
# Stage 0A-1: Audit powder XRD endmembers + 25 um / 50 um XRD-CT phase maps & odd/even FRC artefact floor
python -m registration.xrdct_reference --data-dir data/cache/zenodo --out-dir outputs/stage0_xrdct

# Reproduce Stage 0A-2, Stage 0B 32-bit refit, Stage 0C & Task T3 directly from Zenodo via HTTP 206 byte-range streaming
python scripts/run_stage0_and_t3_zenodo.py --step all

# Or run Stage 0A-2 and Stage 0C directly against local SCARF/Hamilton Lustre paths:
python -m registration.diad_correlative \
  --diad-xct-h5 /dls/k11/data/2024/mg32980-1/processing/tomo_p4_astra_recon_gpu.h5 \
  --xrdct-dir data/cache/zenodo \
  --dls-raw-nexus-dir /dls/k11/data/2024/mg32980-1/nexus \
  --out-json outputs/stage0a_diad_correlative.json

python -m registration.cross_beamline_audit \
  --i13-h5 /dls/i13/data/2024/mg32980-2/processing/169067_tomo_p4_tomopy_recon.h5 \
  --diad-h5 /dls/k11/data/2024/mg32980-1/processing/tomo_p4_astra_recon_gpu.h5 \
  --out-yaml configs/stage0c_cross_beamline_regions.yaml
```

### 3. Generate Leakage-Free Splits & Score a Submission

```bash
# Generate deterministic 3D splits with LR-voxel buffers & >=100 um axial z-guard bands
python -m splits.generate_splits --out splits/benchmark_splits_v1.json

# Evaluate any baseline or model submission (.ome.zarr, .tiff, .npz, or .h5) into JSON + Markdown rows
python evaluate.py --task t2 --prediction outputs/xfuse_pred_43322.ome.zarr --reference data/benchmarks/zn13x_t2_diad/ref_25um_43322.ome.zarr --markdown
```

### 4. Reproduce the Executed Baselines (CPU only, `pip install -e ".[transport,ml]"`)

Every number in the paper comes from the runners below. Each writes a checkpoint per block or seed, so an interrupted job resumes with `--resume`.

```bash
# T1: ceilings, OpenImpala noise floors, cleanup sensitivity, classical upsamplers, ResNet3D-SR-Lite (4 regimes x 3 seeds)
OPENIMPALA_BACKEND=pure python -m baselines.run_t1_neural_and_noisefloor --stage audit
OPENIMPALA_BACKEND=pure python -m baselines.run_t1_neural_and_noisefloor --stage neural --steps 90 --resume

# T2 and optional T4: classical and compact neural baselines, 4-fold LOSO x 3 seeds
python -m baselines.run_xrdct_classical_suite
python -m baselines.run_xrdct_neural_suite

# T3: nominal, rigid, similarity, Demons, VoxelMorph-Lite (3 seeds), streamed from Zenodo, then aggregated into the paper JSON
OPENIMPALA_BACKEND=pure python scripts/run_stage0_and_t3_zenodo.py --step 4
PYTHONPATH=. python scripts/aggregate_t3_summary.py
```

---

## Licences & Citation

- **Code licence:** `BSD-3-Clause` ([`LICENSE`](LICENSE)).
- **Data licence:** Both the upstream `Zn-13X dataset` and derived `Zn-13X-Bench` reference bundles are distributed under `CC-BY-4.0`.

If you use the `Zn-13X dataset` or `Zn-13X-Bench`, please cite:

```bibtex
@article{green2025multimodal,
  title   = {Three-dimensional, multimodal synchrotron data for machine learning applications},
  author  = {Green, Calum and Ahmed, Sharif and Marathe, Shashidhara and Perera, Liam and Leonardi, Alberto and Gmyrek, Killian and Dini, Daniele and Le Houx, James},
  journal = {Scientific Data},
  volume  = {12},
  number  = {1},
  pages   = {329},
  year    = {2025},
  doi     = {10.1038/s41597-025-04605-9}
}
```

For physical metrics computed via [`OpenImpala`](https://github.com/BASE-Laboratory/OpenImpala) (`v5.1+`), super-resolution baselines via [`OpenLSR-X`](https://github.com/BASE-Laboratory/OpenLSR-X) (`v0.2.2`), correlative fusion baselines via [`X-FUSE`](https://github.com/BASE-Laboratory/X-FUSE) (`v1.0.0`), or core data plumbing via [`basecoat`](https://github.com/BASE-Laboratory/basecoat) (`v0.3.0`), please also cite the respective BASE Laboratory packages.
