# Datasheet for `Zn-13X-Bench`

*Structured following Gebru et al. (2021), "Datasheets for Datasets," for the NeurIPS Datasets & Benchmarks track.*

---

## 1. Motivation

- **For what purpose was the benchmark created?**
  `Zn-13X-Bench` is the benchmark (tasks, splits, metrics, code) built on the **`Zn-13X dataset`** of Green *et al.*, *Scientific Data* **12**, 329 (2025) ([doi:10.1038/s41597-025-04605-9](https://doi.org/10.1038/s41597-025-04605-9)). Most tomographic super-resolution and multimodal fusion benchmarks rely on **synthetic degradation** (a low-resolution input made by blurring and downsampling a high-resolution scan) and evaluate predictions with image metrics alone (PSNR, SSIM). `Zn-13X-Bench` provides **real-paired** scans (two scans of the same sample region at different voxel sizes or modalities, registered, with no synthetic degradation) alongside **physical metrics** (porosity, tortuosity factor $\tau$, and effective diffusivity $D_{\text{eff}}/D_0$ computed with [`OpenImpala`](https://github.com/BASE-Laboratory/OpenImpala)) and chemical reaction-front error.
- **Who created the benchmark and who funded the underlying acquisitions?**
  Created by James Le Houx (University of Greenwich; The Faraday Institution), Calum Green (Imperial College London, work conducted), Sharif Ahmed, Shashidhara Marathe, Liam Perera, and Alberto Leonardi (Diamond Light Source), and Killian Gmyrek and Daniele Dini (Imperial College London). Synchrotron acquisitions were performed at **Diamond Light Source** beamlines **`I13-2`** (visit `mg32980-2`) and **`DIAD`** (beamline K11, visit `mg32980-1`), with laboratory powder diffraction at the **ISIS Materials Characterisation Laboratory**.

---

## 2. Composition

- **What do the instances represent?**
  All measurements image a single porous catalyst specimen: a binderless **Zn-exchanged Zeolite 13X** pellet mounted inside a `~1 mm` borosilicate glass capillary alongside **fiducials** (the nominal `500 µm` $\text{Al}_2\text{O}_3$ ruby sphere and `100–400 µm` NIST borosilicate beads used to check registration and scale):
  1. **Task T1 (`Real-Paired XCT Super-Resolution`):** **Real-paired** `32-bit float` 3D sub-volumes across the `I13-2` **resolution ladder** (`2.6`, `1.625`, `0.8125`, and `0.325 µm` nominal **voxel size**, where voxel size is the edge length of one 3D pixel) at fiducial-calibrated core ratios of **`1.604×`**, **`2.026×`** (headline), **`2.493×`**, and **`5.051×`**, plus an **exploratory** chained **`8.101×`** track (`169068 → 169065`, where direct overlap has `r = 0.07` and a `2.4%` direct-vs-chained scale gap), split into disjoint axial slabs above the ruby sphere's pink-beam shadow.
  2. **Task T2 (`XRD-CT Phase Map Super-Resolution & Fusion`):** Four **real-paired** `25 µm` pencil-beam **`XRD-CT`** (X-ray diffraction computed tomography, which maps crystalline phases in 3D) reference **`phase maps`** (volumes giving the amount of Na- or Zn-exchanged 13X per voxel; `40 × 40` images = `~2,200` in-pellet pixels total from `40 × 79` deduplicated-angle sinograms at heights `z = 9, 14, 17, 18`: scans `43324, 43322, 43323, 43325`) paired with `50 µm` full-volume `XRD-CT` `phase maps` (`20 × 39` deduplicated angles, `+47.5°` motor-zero corrected) and co-registered `0.54 µm` `DIAD` `float32` XCT, evaluated via **4-fold leave-one-slice-out (LOSO) cross-validation**. Because labelled supervision spans three `40 × 40` slices per fold, T2 favours zero-shot / self-supervised forward-PSF methods (`Guided Filter`, `X-FUSE`) over heavily parameterised supervised decoders.
  3. **Task T3 (`Cross-Beamline Registration`):** **Real-paired** unaligned `I13-2` (`169067`, `1.625 µm` voxel size) and `DIAD` (`k11-43334`, `0.54 µm` voxel size) `float32` XCT volumes evaluated against the Stage 0C 7-DOF similarity audit ([`configs/stage0c_cross_beamline_regions.yaml`](configs/stage0c_cross_beamline_regions.yaml), which documents a `117.12 µm` intra-capillary pellet settling shift relative to the ruby sphere and NIST beads between the two beamline visits) on held-out fiducial TRE, scale error, octant residual drift, and `OpenImpala` physical metrics.
  4. **Task T4 (`Sparse-View XRD-CT Reconstruction`, *Optional Extension*):** **Semi-synthetic** angularly subsampled `25 µm` `XRD-CT` sinograms (`10`, `20`, and `40` views out of `79`) evaluated against the full `79`-angle reference `phase map` reconstructions.
- **Are there any errors, noise, or redundancies in the data?**
  Documenting these physical limits is central to `Zn-13X-Bench`:
  - **Effective spatial resolution of `25 µm` `XRD-CT` `phase maps`:** Spearman–Brown full-dataset corrected odd/even `FRC(0.5)` is **`58.5 µm`** (`1/2-bit`: `57.9 µm`; raw half-map `FRC(0.5)`: `64.3 µm`) versus **`103.6 µm`** (`1/2-bit`: `111.5 µm`) on `50 µm` inputs (`1.79×–1.93×` true resolution gain). Task T2 scores primary RMSE and reaction-front residuals band-limited to `k ≤ 0.43 cyc/px` (`~58 µm`).
  - **Residual sub-voxel registration uncertainty:** Disjoint fiducial-vs-pellet 7-DOF comparisons bound rigid stability to `1.9–3.0 µm` (`~2.4–3.7` HR voxels at `0.80 µm`). Task T1 therefore includes a **semi-synthetic** `synthetic_jittered` training control (`~2.5` HR-voxel 3D jitter) alongside `synthetic_clean` (**synthetic degradation**), `synthetic_noisy` (**semi-synthetic**), and `real_paired` (**real-paired**) to separate misalignment-induced L1/L2 smoothing from physical scintillator and phase-contrast domain shift.
  - **Intra-capillary settling between beamline visits:** Stage 0C confirms that over the `16`-day transfer between `I13-2` and `DIAD`, the loose catalyst pellet settled by `117.12 µm` inside the capillary relative to the fiducial stack (`208.9°` mount rotation; octant residual drift `20.96 ± 9.85 µm`). Cross-beamline super-resolution is therefore disabled (`t2_cross_beamline_sr_enabled: false`), and Task T3 tests decoupled fiducial-versus-specimen registration directly.
  - **Unretrieved Fresnel phase fringes:** Neither `I13-2` (`z_sd = 30 mm`) nor `DIAD` applied Paganin phase retrieval, and scintillator thickness (`500/100/25 µm`) and exposure (`0.024–1.0 s`) vary across turrets, creating an irreducible high-frequency fringe floor.
  - **Fiducial tolerance:** Manufacturing tolerance on the `500 µm` ruby sphere cancels identically in magnification *ratios* (`R_i / R_j`), while propagating (`±δD / 500 µm`) to absolute voxel sizes.
  - **Axial chemistry shift:** Because $\text{Zn}^{2+} \leftrightarrow \text{Na}^{+}$ exchange varies with height (`99% Zn` base to `10% Zn` top), axial `train / val / test` slabs test out-of-distribution attenuation shift.

---

## 3. Collection Process

- **How was the data acquired?**
  Experimental acquisition details are documented in Green *et al.*, *Scientific Data* **12**, 329 (2025). `I13-2` resolution ladder scans (`169065–169068`) were acquired in reverse magnification order (`10× → 4× → 2× → 1.25×`) over `2 h 19 min` on `2024-04-15` without sample-stage translation (`Δss1_samplexyz ≤ 0.4 µm`). `DIAD` XCT (`k11-43334`) and `XRD-CT` (`k11-43322..43401`) were acquired on `2024-05-01..05`.

---

## 4. Preprocessing, Cleaning, and Documented Tracks

- **Two-Track Release Policy:**
  - **Primary Track (`raw_float32`):** Registered, **uncleaned** `32-bit float` **real-paired** sub-volumes resampled with the 7-DOF transforms in [`configs/i13_benchmark_transforms.json`](configs/i13_benchmark_transforms.json) (verified directly on the `32-bit float` Savu reconstructions within `0.06%–0.33%` across adjacent rungs via [`scripts/run_stage0_and_t3_zenodo.py`](scripts/run_stage0_and_t3_zenodo.py)). Used as the primary scoring reference for all tasks.
  - **Cleaned Track (`cleaned_dering_v1`):** Versioned secondary track applying frozen conservative polar de-ringing (`remove_rings_polar_conservative`, `98.7–99.2%` true edge sharpness retention on a ground-truth phantom and $|r(\Delta_1, \text{Zn})| \le 0.026$), ruby `z`-slab shadow masking (`clean_z_mask`), and `XRD-CT` `0°/360°` duplicate-endpoint + conjugate COR fixes, published with exact difference maps. Polynomial radial cupping detrending and axial $z$-flattening are excluded from reference generation because empirical checks show radial and axial polynomial fits correlate with real $\text{Zn}/\text{Na}$ core–shell and axial chemistry ($r = +0.28\text{ to }+0.59$).
  - The `8-bit` cropped sub-volumes (`Zenodo 14245751`) are never used for quantitative leaderboard scoring.

---

## 5. Uses

- **Intended uses:** Benchmarking 3D tomographic super-resolution (comparing synthetic degradation, semi-synthetic controls, and real-paired training with image metrics and `OpenImpala` physical metrics), multimodal XCT + `XRD-CT` `phase map` fusion, cross-beamline registration, and sparse-view diffraction tomography reconstruction.
- **Tasks that should NOT use this benchmark:** Standalone de-ringing or standalone heuristic Otsu segmentation competitions, where target references would reflect algorithmic post-processing rather than independent physical measurements.

---

## 6. Distribution & Licences

- **How is the benchmark distributed, and under what licences?**
  - Upstream raw and reconstructed `Zn-13X dataset` archives remain on their existing Zenodo DOIs under **CC-BY-4.0** (listed in [`configs/manifest.yaml`](configs/manifest.yaml), noting that `DIAD` `0.54 µm` XCT resolves at `10.5281/zenodo.13349402`).
  - Derived registered `float32` sub-volumes (`primary_raw_float32`, `cleaned_dering_v1` + difference maps, OME-Zarr v0.4 multiscale pyramids, and `< 2 GB` `zn13x_bench_lite`) are distributed under **CC-BY-4.0** via a Zenodo derived-data record (`isDerivedFrom`), a Hugging Face Hub mirror, MLCommons Croissant 1.0 metadata ([`configs/croissant.json`](configs/croissant.json), `v2.0.1`), and tagged **BSD-3-Clause** code releases of [`BASE-Laboratory/MultimodalBenchmark`](https://github.com/BASE-Laboratory/MultimodalBenchmark) (`v2.0.1`).

---

## 7. Maintenance & Remaining GPU Baselines

- **Maintainers:** James Le Houx, BASE Laboratory (`https://github.com/BASE-Laboratory/MultimodalBenchmark`).
- **Completed 32-Bit Geometry Audits & Remaining GPU Sweeps:**
  1. **Completed via Zenodo HTTP 206 Streaming ([`scripts/run_stage0_and_t3_zenodo.py`](scripts/run_stage0_and_t3_zenodo.py)):** Stage 0A-2 (`flip_x = False` across all `DIAD` slices; pure-Zn `43324 -> 43345` corroborated within `7.33 µm`), Stage 0B (`32-bit float` Savu 7-DOF verification within `0.06%–0.33%` of preview/ruby ratios), Stage 0C ([`configs/stage0c_cross_beamline_regions.yaml`](configs/stage0c_cross_beamline_regions.yaml)), Task T1 full-resolution `float32` classical baselines on `test_10`, Task T2 `Guided Filter` 4-fold LOSO, and Task T3 rigid/similarity/deformable baselines with `OpenImpala` physical metrics.
  2. **Remaining GPU Neural-Network Sweeps ([`scripts/slurm/`](scripts/slurm/)):** 36-run Task T1 `OpenLSR-X` / `SwinIR` / `SRResNet` training array + full 16-block `256³` GPU `OpenImpala` transport sweep (`02_t1_headline_array.sh`), Task T2 `X-FUSE` 4-fold LOSO array (`03_t2_loso_array.sh`), optional learned `VoxelMorph` / `U-Net` baselines, and optional raw `/dls/k11` motor-log cross-check on Diamond Lustre.
