# Proposed Stage 0C (`v2`) and Task T3 Manuscript Update

> **Scope note:** Folded into `paper/main.tex` on branch `feat/neurips-db-stage1-stage2-revision` (uncommitted pending diff review). `configs/stage0c_cross_beamline_regions.yaml` (`v1`) remains **untouched**. The moving-fiducial-masked pellet fit and deterministic 6-DOF `(b) wall + ruby` rigid fiducial frame are recorded in `configs/stage0c_cross_beamline_regions_v2.yaml`, and all Task T3 baselines were re-executed against `v2` via `baselines/run_t3_registration_suite.py` (`outputs/t3_registration_baselines_v2/`).

---

## 1. Audit Log, Retraction & Metric Reconciliation

1. **Why `configs/stage0c_cross_beamline_regions_v2.yaml` supersedes `v1`:**
   - **Moving-fiducial masking on pellet fit:** `v1` masked the pellet only in the fixed DIAD volume (`SetMetricFixedMask`) while leaving exterior fiducials (`500 µm` ruby sphere, bottom NIST borosilicate beads, and glass capillary wall) unmasked in the moving I13-2 volume. Contact between the tilted shard and those unmasked exterior spheres arrested optimisation ~16° short of the true settled pose, leaving `20.96 ± 9.85 µm` (`max 41.11 µm`) $2 \times 2 \times 2$ octant drift. Masking exterior fiducials in **both** volumes reduces octant drift `5.9×` to **`3.57 ± 0.94 µm`** (`min 2.40 µm`, `max 5.07 µm`, ~`1.1` working voxels on the `3.24 µm` grid — rigid to about one working voxel) with isotropic scale **`0.99406`** (within `0.36%` of the ruby-calibrated voxel ratio).
   - **Deterministic 6-DOF rigid `(b) wall + ruby` fiducial frame:** `v1` fitted a multi-threaded 7-DOF similarity transform (`scale = 1.0168`) seeded by an unmasked coarse search. `v2` fits a single-threaded deterministic 6-DOF rigid `Euler3DTransform` (`scale = 1.0`, `seed = 42`, bit-exact `max |Δparam| = 0.0` across independent processes) strictly on the borosilicate capillary wall plus the off-axis `500 µm` ruby sphere (`ruby centre TRE = 4.53 µm`, capillary axis residual `0.12°`), excluding the pellet in both volumes.
   - **Headline slip convention:** `v2` reports **`170.4 µm`** (`170.41 µm` on the `20 µm`-guarded Stage 0C interior pellet mask, matching `v1`'s `117.1 µm` / `117.12 µm` mask convention) as the headline figure everywhere, with **`191.5 µm`** (`191.55 µm` across the full un-eroded shard envelope) as secondary.
2. **Explicit retraction of the earlier "loose beads rearranged" finding:**
   - Under deterministic 6-DOF rigid fitting (`scale = 1.0`) initialised at the unclipped 3D sphere centre, **`(b) wall + ruby` and `(c) wall + ruby + NIST beads` agree to `0.19 µm` in pellet-vs-fiducial slip on the `20 µm`-guarded Stage 0C interior mask** (`170.41 µm` vs `170.22 µm`; **`0.29 µm` across the full shard envelope**, `191.55 µm` vs `191.26 µm`) and **`0.04°` in total 3D rotation** (`30.13°` vs `30.09°`, both `21.45°` out-of-plane bore tilt).
   - The earlier suggestion that the bottom NIST beads had rearranged relative to the top ruby sphere and capillary wall is **retracted**: it was an artefact of the unconstrained 7-DOF fiducial scale fit (`scale = 1.017–1.112`) trading isotropic scale against axial FOV truncation of the top ruby cap and bottom bead bed.
3. **Why the 5-init log reported `Pearson r = 0.395` whereas the earlier masked prototype reported `0.619`, and single manuscript convention:**
   - The numerical difference between `0.395` and `0.619` in diagnostic logs came from mask/smoothing definitions rather than transform differences (`scale = 0.9925` vs `0.9941`): the 5-init worker evaluated `np.corrcoef` on `σ = 1.2` pre-smoothed volumes over the outward-dilated `d_pel_full` mask without zeroing moving exterior spheres (`r = 0.3951`), whereas the earlier prototype zeroed moving fiducials to background air and evaluated at stronger smoothing (`r = 0.6193`, which included high-contrast shard-vs-air rim correlation).
   - **Single convention reported in the manuscript:** unsmoothed (`σ = 0`), `20 µm`-guarded Stage 0C interior pellet mask (`d_pel_auto`, zero sphere or rim leakage), under which `v2` increases 3D Pearson correlation over `v1` from **`0.113` to `0.361`**.

---

## 2. Old (`v1`) vs New (`v2`) Task T3 Results Side by Side

| Method | Ver. | Fiducial TRE (µm) ↓ | Octant Drift (µm) ↓ | Pellet TRE (µm) ↓ | Scale Err. vs Fid. / Pel. (%) ↓ | Pore IoU (Fix / PM) ↑ | `\|ΔD_eff\|/D_eff` (Fix / PM) ↓ | `\|Δτ\|/τ` (Fix / PM) ↓ | `\|ΔSSA\|/SSA` (Fix / PM) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal header** | `v1` | `662.7` | `735.8` | `737.8` | `1.65` / `1.33` | `0.263 / 0.330` | `61.1% / 10.0%` | `142.5% / 6.7%` | `38.8% / 26.7%` |
|  | **`v2`** | **`671.4`** | **`714.2`** | **`719.5`** | **`0.00` / `0.60`** | **`0.267 / 0.330`** | **`59.6% / 9.7%`** | **`126.8% / 6.4%`** | **`37.8% / 26.5%`** |
| **3-DOF translation (NMI)** | `v1`* | `880.2 ± 9.4` | `735.8 ± 0.0` | `978.0 ± 8.1` | `1.65` / `1.33` | `0.245 / 0.327` | `93.5% / 15.5%` | `721.9% / 19.0%` | `3.8% / 10.8%` |
|  | **`v2`** | **`667.0 ± 0.7`** | **`714.2 ± 0.0`** | **`720.3 ± 0.4`** | **`0.00` / `0.60`** | **`0.301 / 0.331`** | **`56.3% / 17.2%`** | **`128.0% / 25.8%`** | **`4.3% / 3.9%`** |
| **6-DOF rigid (NMI)** | `v1` | `99.4 ± 15.2` | `77.4 ± 6.2` | `84.2 ± 6.6` | `1.65 ± 0.00` / `1.33` | `0.336 / 0.335` | `5.4% / 2.0%` | `4.2% / 1.9%` | `1.1% / 1.1%` |
|  | **`v2`** | **`89.2 ± 19.4`** | **`171.5 ± 9.1`** | **`191.0 ± 10.4`** | **`0.00 ± 0.00` / `0.60`** | **`0.338 / 0.333`** | **`5.7% / 1.6%`** | **`3.5% / 1.6%`** | **`0.9% / 0.9%`** |
| **7-DOF similarity (NMI)** | `v1` | `107.7 ± 20.4` | `49.8 ± 16.4` | `60.9 ± 20.8` | `1.31 ± 0.91` / `1.68` | `0.339 / 0.333` | `9.3% / 1.8%` | `5.1% / 1.7%` | `1.1% / 1.0%` |
|  | **`v2`** | **`102.5 ± 31.4`** | **`141.1 ± 16.3`** | **`164.1 ± 23.6`** | **`0.45 ± 0.13` / `0.55`** | **`0.343 / 0.334`** | **`14.6% / 1.3%`** | **`8.4% / 1.3%`** | **`0.6% / 0.9%`** |
| **3D Diffeo. Demons** | `v1` | `122.8 ± 24.8` | `34.2 ± 22.7` | `39.6 ± 25.8` | `1.04 ± 0.48` / `1.95` | `0.344 / 0.338` | `18.1% / 8.1%` | `12.6% / 7.4%` | `13.3% / 13.2%` |
|  | **`v2`** | **`101.2 ± 31.3`** | **`140.6 ± 15.6`** | **`164.1 ± 23.2`** | **`0.47 ± 0.14` / `0.35`** | **`0.350 / 0.336`** | **`34.9% / 8.7%`** | **`19.8% / 7.8%`** | **`14.9% / 14.4%`** |
| **VoxelMorph-Lite** | `v1` | `146.1 ± 18.5` | `40.9 ± 16.9` | `56.0 ± 19.0` | `1.26 ± 0.86` / `2.18` | `0.348 / 0.338` | `29.4% / 11.1%` | `18.5% / 9.8%` | `16.6% / 16.4%` |
|  | **`v2`** | **`118.6 ± 27.7`** | **`132.5 ± 17.9`** | **`151.1 ± 28.8`** | **`0.61 ± 0.77` / `0.81`** | **`0.356 / 0.337`** | **`43.1% / 9.2%`** | **`22.6% / 7.8%`** | **`15.5% / 14.8%`** |
| *I13-2 vs DIAD res. floor* | `v1` | -- | -- | -- | -- | `0.328 / 0.326` | `27.8% / 25.5%` | `21.5% / 20.5%` | `14.5% / 14.5%` |
|  | **`v2`** | -- | -- | -- | -- | **`0.389 / 0.388`** | **`28.1% / 25.5%`** | **`21.8% / 20.6%`** | **`14.7% / 14.7%`** |

*\*Note on `3-DOF translation`: in `v1`, `scripts/run_stage1_fast_audits.py` loaded the uncropped `760 × 380 × 380` `169067` cache rather than the `provenance["i13_crop_bounds_sub_zyx"]` overlap crop used by all other baselines; `v2` evaluates `3-DOF translation` on the exact same overlap crop as the rest of the suite.*

---

## 3. Replacement Passages Folded into `paper/main.tex`

### 3.1 Abstract (Line 44)

```latex
Audits show that the unglued pellet settled $170.4$\,\textmu m (guarded interior mask) and tilted $21.5^\circ$ inside its capillary between visits,
```

### 3.2 Section 2: Dataset (Line 128)

```latex
Between the April I13-2 and May DIAD visits, the capillary frame was remounted rotated by $199.2^\circ$ (ruby-sphere azimuth) while the unglued shard settled $170.4$\,\textmu m ($20$\,\textmu m-guarded interior mask, $191.5$\,\textmu m full envelope) and tilted $21.5^\circ$, consistent with resting against the bore while remaining rigid to about one working voxel (Appendix~\ref{sec:methods_cross_beamline}). Within-visit Tasks~T1 and~T2 are unaffected, whereas cross-beamline XCT super-resolution is disabled and Task~T3 tests registration under this settling.
```

### 3.3 Section 3.3: Task T3 Specification (`Pairing`, `Metrics`, `Known limits`)

```latex
  \item \textbf{Pairing:} Real-paired scans of the same capillary across visits, audited with a 6-DOF rigid capillary-and-ruby fit and a moving-fiducial-masked 7-DOF interior pellet fit.
  \item \textbf{Metrics:} Interior octant drift (\textmu m) and OpenImpala pore IoU, $|\Delta D_{\mathrm{eff}}|/D_{\mathrm{eff}}$, $|\Delta\tau|/\tau$, and $|\Delta\mathrm{SSA}|/\mathrm{SSA}$ (fixed and porosity-matched) target the 7-DOF interior pellet pose. Exterior fiducial target registration error (TRE, \textmu m) and scale error (\%) target the 6-DOF capillary-and-ruby pose.
  \item \textbf{Known limits:} Because the shard settled $170.4$\,\textmu m ($20$\,\textmu m-guarded interior mask, $191.5$\,\textmu m full envelope) and tilted $21.5^\circ$, no rigid transform zeroes both fiducial TRE and pellet drift. Scoring transport against the 7-DOF pellet reference avoids cross-beamline blur differences while favouring similarity transforms.
```

### 3.4 Section 4.2: Task T3 Results Paragraph & Table 7 (`tab:t3_results`)

```latex
In Task~T3, nominal headers and 3-DOF translation failed across all metrics because neither recovered the $199.2^\circ$ capillary-frame remount rotation (Table~\ref{tab:t3_results}). Moving-fiducial masking in the Stage~0C pellet reference raised direct I13-2-versus-DIAD pore IoU to $0.389$, above all unmasked baselines ($0.338$--$0.356$). Unmasked baselines show $132.5$--$171.5$\,\textmu m octant drift ($151.1$--$191.0$\,\textmu m pellet TRE) alongside $89.2$--$118.6$\,\textmu m fiducial TRE because exterior walls and spheres pull them toward the capillary, and the pellet moved $170.4$\,\textmu m relative to it ($20$\,\textmu m-guarded interior mask, $191.5$\,\textmu m full envelope). Against the 7-DOF pellet-pose I13-2 reference, 6-DOF rigid and 7-DOF similarity gave $1.6\%$ and $1.3\%$ porosity-matched $|\Delta D_{\mathrm{eff}}|/D_{\mathrm{eff}}$ and $0.9\%$ $|\Delta\mathrm{SSA}|/\mathrm{SSA}$. Non-rigid Demons and VoxelMorph-Lite slightly raised fixed pore IoU ($0.350$ and $0.356$) while raising porosity-matched $|\Delta D_{\mathrm{eff}}|/D_{\mathrm{eff}}$ to $8.7\%$ and $9.2\%$ and $|\Delta\mathrm{SSA}|/\mathrm{SSA}$ to $14.4\%$ and $14.8\%$, showing local warps blur pore walls beyond 7-DOF-reference proximity ($25.5\%$ I13-2 vs.\ DIAD floor).

\begin{table}[t]
\centering
\caption{Task T3 cross-beamline registration on I13-2 (169067) and DIAD (43334) 32-bit XCT ($3.25$\,\textmu m grid, 3 seeds, Appendix~\ref{sec:methods_cross_beamline}). Octant drift and OpenImpala metrics (fixed, Fix / porosity-matched, PM) target the Stage~0C v2 interior pellet pose, while fiducial TRE and scale error target the 6-DOF capillary-and-ruby pose. Unmasked fits align the capillary, giving $132.5$--$171.5$\,\textmu m drift from the $170.4$\,\textmu m guarded-interior slip.}
\label{tab:t3_results}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Method & Protocol & Fiducial TRE & Octant Drift & Scale Err. & Pore IoU & $|\Delta D_{\mathrm{eff}}|/D_{\mathrm{eff}}$ & $|\Delta\tau|/\tau$ & $|\Delta\mathrm{SSA}|/\mathrm{SSA}$ \\
 & & (\textmu m) $\downarrow$ & (\textmu m) $\downarrow$ & (\%) $\downarrow$ & (Fix / PM) $\uparrow$ & (Fix / PM) $\downarrow$ & (Fix / PM) $\downarrow$ & (Fix / PM) $\downarrow$ \\
\midrule
Nominal header & Single run & $671.4$ & $714.2$ & $0.00$ & $0.267 / 0.330$ & $59.6\% / 9.7\%$ & $126.8\% / 6.4\%$ & $37.8\% / 26.5\%$ \\
3-DOF translation-only (NMI) & 3 seeds & $667.0 \pm 0.7$ & $714.2 \pm 0.0$ & $0.00 \pm 0.00$ & $0.301 / 0.331$ & $56.3\% / 17.2\%$ & $128.0\% / 25.8\%$ & $4.3\% / 3.9\%$ \\
6-DOF rigid (NMI) & 3 seeds & $89.2 \pm 19.4$ & $171.5 \pm 9.1$ & $0.00 \pm 0.00$ & $0.338 / 0.333$ & $5.7\% / 1.6\%$ & $3.5\% / 1.6\%$ & $0.9\% / 0.9\%$ \\
7-DOF similarity (NMI) & 3 seeds & $102.5 \pm 31.4$ & $141.1 \pm 16.3$ & $0.45 \pm 0.13$ & $0.343 / 0.334$ & $14.6\% / 1.3\%$ & $8.4\% / 1.3\%$ & $0.6\% / 0.9\%$ \\
3D Diffeomorphic Demons$^\dagger$ & 3 seeds & $101.2 \pm 31.3$ & $140.6 \pm 15.6$ & $0.47 \pm 0.14$ & $0.350 / 0.336$ & $34.9\% / 8.7\%$ & $19.8\% / 7.8\%$ & $14.9\% / 14.4\%$ \\
VoxelMorph-Lite~\cite{balakrishnan2019voxelmorph} & 3 seeds & $118.6 \pm 27.7$ & $132.5 \pm 17.9$ & $0.61 \pm 0.77$ & $\mathbf{0.356} / \mathbf{0.337}$ & $43.1\% / 9.2\%$ & $22.6\% / 7.8\%$ & $15.5\% / 14.8\%$ \\
\midrule
\emph{I13-2 vs.\ DIAD res.\ floor} & \emph{Stage 0C v2 ref.} & -- & -- & -- & $0.389 / 0.388$ & $28.1\% / 25.5\%$ & $21.8\% / 20.6\%$ & $14.7\% / 14.7\%$ \\
\bottomrule
\multicolumn{9}{l}{\scriptsize $^\dagger$All multi-seed baselines register against the unmasked moving scan across perturbation seeds $\{42, 137, 2026\}$ (bottom row: I13-2 vs.\ DIAD resolution floor).}
\end{tabular}%
}
\end{table}
```

### 3.5 Appendix A.3: Cross-Beamline Audit (`\ref{sec:methods_cross_beamline}`, Line 408)

```latex
Streaming DIAD \texttt{k11-43334} ($3.24$\,\textmu m grid) against XRD-CT slices and I13-2 \texttt{169067} ($3.25$\,\textmu m grid) confirmed unmirrored reconstruction handedness across both visits (2D slice $r = 0.76$--$0.92$, 3D cross-correlation $0.444$ vs.\ $0.361$ mirrored). Stage~0C (\texttt{configs/stage0c\_cross\_beamline\_regions\_v2.yaml}, superseding archived \texttt{v1}) separates holder motion from internal specimen settling by fitting a 6-DOF rigid transform to exterior fiducials with the pellet excluded and a 7-DOF similarity transform to the interior zeolite shard with exterior fiducials masked in both scans.

Comparing three 6-DOF fiducial subsets clarifies what each landmark constrains (Table~\ref{tab:si_stage0c_audit}). The cylindrical borosilicate wall ($964.0$\,\textmu m inner diameter, $996.0$\,\textmu m outer diameter) locks the 3D bore axis to $0.1^\circ$ and yields an invariant $21.3^\circ$--$21.5^\circ$ out-of-plane shard tilt, yet cannot constrain rotation about or translation along the bore axis. Adding the off-axis $500$\,\textmu m ruby sphere ($227.5$\,\textmu m from the bore centre) constrains all six rigid degrees of freedom at $4.5$\,\textmu m ruby-centre error and measures a $199.2^\circ$ capillary-frame remount rotation from I13-2 to DIAD ($127.3^\circ$ to $326.6^\circ$ ruby azimuth). Earlier \texttt{v1} audits reported $208.9^\circ$ because an unmasked cylindrical azimuth search was pulled by the shard's $-21.3^\circ$ internal twist inside the rotationally symmetric wall. Adding the bottom NIST borosilicate beads changes guarded-interior slip by only $0.2$\,\textmu m and 3D rotation by $0.04^\circ$, confirming that the beads remained stationary relative to the wall and ruby sphere.

Relative to the capillary-and-ruby frame, the shard settled $170.4$\,\textmu m on the $20$\,\textmu m-guarded interior mask ($191.5$\,\textmu m across its full outer envelope, axial shift $-76.7$\,\textmu m, lateral shift $124.3$\,\textmu m) and rotated $30.1^\circ$ in 3D ($21.5^\circ$ out-of-plane bore tilt). Masking exterior spheres and walls in the moving I13-2 volume prevented premature contact with the ruby sphere, reducing $2 \times 2 \times 2$ octant drift from $21.0 \pm 9.9$\,\textmu m in \texttt{v1} to $3.57 \pm 0.94$\,\textmu m ($\max 5.07$\,\textmu m, scale $0.9941$) and raising unsmoothed guarded-interior Pearson correlation from $0.113$ to $0.361$. Under the decoupled working-voxel rigidity rule ($3.24$\,\textmu m grid), $3/8$ octants fall within $1.0$ working voxel and $7/8$ fall within $1.5$ working voxels, while cross-beamline XCT super-resolution remains disabled because all octant drifts exceed the $1.0$\,\textmu m full-resolution pairing gate. Five perturbed warm-starts confirm a tight local basin, whereas cold starts from $0^\circ$ tilt require coarse 3D angular search (Table~\ref{tab:si_stage0c_audit}).

Three-dimensional bore-clearance geometry confirms that a $21.5^\circ$ tilt fits inside the $964.0$\,\textmu m inner bore. Because the specimen is a diagonally cleaved wedge shard ($898 \times 835 \times 1{,}048$\,\textmu m bore-aligned bounding box, $1{,}172 \times 915 \times 729$\,\textmu m oriented bounding box, $0.355\,\mathrm{mm}^3$ convex hull), rigid interpolation of its convex hull from the I13-2 pose ($901.4$\,\textmu m enclosing diameter, $+62.6$\,\textmu m clearance) to the DIAD pose ($947.4$\,\textmu m, $+16.6$\,\textmu m clearance) stays inside the bore throughout and reaches zero radial clearance at $23.2^\circ$ bore tilt, consistent with the shard resting against the bore.

\begin{table}[t]
\centering
\caption{Stage 0C cross-beamline 6-DOF rigid fiducial subsets and 5-start 7-DOF masked-pellet stability ($3.24$\,\textmu m DIAD / $3.25$\,\textmu m I13-2 grid). Slip is reported on the $20$\,\textmu m-guarded interior pellet mask (headline) and full shard envelope (secondary).}
\label{tab:si_stage0c_audit}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Audit Variant & Constrained Rigid DOFs & Guarded Slip (\textmu m) & Full-Env.\ Slip (\textmu m) & Bore Tilt ($^\circ$) & Total 3D Rot.\ ($^\circ$) & Scale / Fiducial Check \\
\midrule
(a) Capillary wall only (6-DOF) & $4/6$ (bore azimuth \& axial shift free) & -- & -- & $21.3$--$21.5$ & -- & $1.0000$ (fixed), axis resid.\ $0.1^\circ$ \\
(b) Wall + ruby sphere (6-DOF \texttt{v2} ref.) & $6/6$ ($199.2^\circ$ capillary remount) & $170.4$ & $191.5$ & $21.5$ & $30.1$ & $1.0000$ (fixed), ruby TRE $4.5$\,\textmu m \\
(c) Wall + ruby + NIST beads (6-DOF) & $6/6$ (beads stationary vs.\ ruby) & $170.2$ & $191.3$ & $21.5$ & $30.1$ & $1.0000$ (fixed), ruby TRE $5.4$\,\textmu m \\
\midrule
Masked pellet: 5 perturbed warm-starts & 7-DOF ($\sigma_{\mathrm{rot}}{=}5^\circ$, $\sigma_{\mathrm{trans}}{=}20$\,\textmu m, $\sigma_s{=}0.02$) & $171.9 \pm 3.4$ & $193.2 \pm 3.8$ & $21.9 \pm 1.0$ & $30.3 \pm 0.5$ & $0.9952 \pm 0.0024$ ($4/5$ within $0.02$\,\textmu m) \\
Masked pellet: 5 cold starts ($0^\circ$ tilt) & 7-DOF without 3D angular search & $171.8 \pm 27.2$ & $186.1 \pm 28.1$ & $16.6 \pm 6.5$ & $20.9 \pm 8.4$ & $0.9689 \pm 0.0262$ (needs 3D search) \\
\bottomrule
\end{tabular}%
}
\end{table}
```

### 3.6 Appendix A.5: Task T3 Re-execution Note (Line 465 tail)

```latex
In Task~T3 (\texttt{baselines/\allowbreak run\_t3\_registration\_suite.py}, \texttt{outputs/\allowbreak t3\_registration\_baselines\_v2/}), all baselines were re-executed on the canonical Stage~0C overlap crop against \texttt{configs/\allowbreak stage0c\_cross\_beamline\_regions\_v2.yaml}: auditing \texttt{register\_3d\_similarity(...,\allowbreak allow\_scale=False)} confirmed that it instantiates \texttt{sitk.\allowbreak Euler3DTransform()} (3 Euler angles + 3 translations = 6-DOF rigid, formerly mislabelled ``3-DOF rigid''), true 3-DOF translation-only (\texttt{sitk.\allowbreak TranslationTransform(3)}) was evaluated on the identical overlap crop, and 3D Diffeomorphic Demons was scored across matched perturbation seeds $\{42, 137, 2026\}$ (fiducial $\mathrm{TRE} = 144.3, 71.3, 87.9$\,\textmu m $\to 101.2 \pm 31.3$\,\textmu m on \texttt{v2}; $122.8 \pm 24.8$\,\textmu m on archived \texttt{v1}).
```
