# Benchmarks

The benchmark bank runs HyperShape on fixed problems with every method that applies and reports every run in one
fixed table, so that methods, discretisations and versions can be compared on the same footing. It lives in the
folder `validation/` of the repository, outside the package: the cases are scripts written with the public API, and
the shared helpers (`validation/common/`) are scripts included by them, not part of HyperShape. The
[Validation](validation.md) page discusses each case against its reference; this page describes the bank, its table
and the rule for comparing methods, and collects the tables of the cases that exist today.

## Running the bank

```
julia --project=validation -e 'using Pkg; Pkg.instantiate()'
julia --project=validation -t 4 validation/run_all.jl                    # every case, about 45 min
julia --project=validation -t 4 validation/run_all.jl mbb_top88 bridge_takezawa   # some of them
```

`run_all.jl` runs each case script in its own Julia process (with the threads of the calling one), keeps its output
in `results/<case>.log` and joins the tables of the cases into `results/report.csv` and `results/report.md`. Each
script can also be run alone (`julia --project=validation -t 4 validation/<case>.jl`); it prints its own table and
then writes its rows of the fixed table to `results/<case>.csv` and `results/<case>.md`. The folder is
`validation/results` (not versioned) or `ENV["HYPERSHAPE_RESULTS"]`. A case fails when its script stops with an
error or one of its checks does not hold (the script exits with code 1); `run_all.jl` reports it, still runs the
others and exits with code 1. Times are measured after runs on small meshes that compile every variant of the case,
with the machine free (one run at a time, load average checked before); the tables carry the machine, the threads,
the Julia version and the commit (`+dirty` when the tree had changes).

## The table

One row per run. A reference (a port of another code, a code run in Octave, a published value) has its own row, first,
with the measures of its design when its design is available, and "–" for what it does not have.

| column | meaning |
|---|---|
| case, variant | the problem and its mesh; the design variables, the method and the options that are not the defaults |
| J | the objective of the method on its final design (`result.objective`; the cases use `scale = 1.0`) |
| J\_bin | the objective of the final design read as 0/1 per cell, with the same mesh, loads and supports and the material law `E = Emin + (1 − Emin) χ` (plain Gridap, `binary_evaluator`): solid where the cell mean of the physical field is at least ½, or, in the comparisons between methods and between meshes (the MBB beam with every method, the mesh study, Kim et al.), solid on the cells with the largest cell means up to the target volume (`volume_threshold`: the threshold ½ gives each method a different volume) |
| ref, vs ref | the reference value of the case and the deviation from it, with the column it is compared with (J or J\_bin) |
| V | the volume fraction that the constraint sees (`vf · (1 + g)`, from the history of the constraint `volume`, a `Volume(…; max_fraction = vf)` with its default scale) |
| V\_bin | the fraction of solid cells of the 0/1 design (the target volume when the volume is kept; the short tables give the fraction with the threshold ½ too) |
| grey | Sigmund's measure of grey of the cell means, mean of `4χ(1 − χ)` (0 for a 0/1 design; with a level set and `Ersatz()` it only sees the cut cells) |
| perimeter | of the 0/1 design, in domain units: the interior faces between a solid and a void cell times their length (an area in 3D). A staircase measure: comparable between methods on the same mesh; under refinement it tends to the ℓ¹ length of the boundary, not to the Euclidean one |
| holes | interior holes of the 0/1 design: connected components (by faces) of void cells that do not touch the boundary of the domain; in 3D, closed cavities. In the older cases specks of one or two grey cells count as holes; in the MBB beam with every method and the mesh study a hole counts when its area is at least π(rmin/2)² (the same physical size on every mesh) |
| iterations | accepted iterations, with the status and the reason of the stop |
| solves | solves of the state, of the adjoint, of the filter (forward and transpose) and of the method's own step, summed over the history (`forward/adjoint/filter/step_solves`): the step of reaction–diffusion solves with its diffusion operator (one per iteration, one per implicit substep of the double well, none with the explicit scheme); a density method has none (0) |
| time | seconds of `solve!`, without compilation |
| time ÷ state solves | the time divided by the number of state solves: the cost of the method per state solve on that mesh and machine, with everything else included (filter, the step of reaction–diffusion, the evaluations of the volume, monitors such as the binary compliance of levelset88). It is not the time of one solve: the solves column counts each kind, the time of each kind is not measured |

## Comparing designs

The objective that a method optimises is not comparable between methods: SIMP with a filter keeps grey material,
a level set with `Ersatz()` has cut cells, a density of reaction–diffusion has a diffuse interface. The common
measure is `J_bin`, the same problem evaluated with the design read as 0/1 per cell. The tolerances of the bank are:

- **against another code with the same discretisation and formulation** (a published value of it, a port or a
  reference driver): J within **1 %**. Cases: the MBB with the cell mean and OC as top88 against Fig. 4 of Andreassen
  et al. (2011), the PDE filter (+0.00 %); SiMPL with the sensitivity of the authors' code against their tables 1 and
  2 (+0.00 %); the volume-to-point problem with the cell mean and OC as top88 against the reference driver in Octave
  (−0.0002 %);
- **against a published value** obtained with another discretisation or formulation: J within **5 %** (SiMPL with
  the exact sensitivity and OC: −0.40 % to −0.99 %). The bridge of Takezawa et al. uses 3 %, the tolerance decided for
  the double well (the default reproduces 23.3 within 2.6 %);
- **between methods** of HyperShape on the same mesh, and against another code or method run on the same mesh
  (top88.m with its convolution density filter, `ft = 2`, against the Helmholtz filter with `r = rmin/(2√3)`;
  levelset88): `J_bin` within **5 %**. On the MBB beam with every method the reference is the run of density SiMPL
  with a P0 design (the method whose published values the bank reproduces; one run rather than the median, so that
  adding a method does not move the reference). Between density and reaction–diffusion methods this rule is a
  **sanity check**, not a comparison of optima: their regularisations (the filter radius `rmin` against the diffusion
  `τ`) are different and not calibrated against each other, so the methods solve different regularised problems (the
  level set with `τ = 2e-4` is allowed more perimeter and ends with more members). The tables give the perimeter of
  the 0/1 design next to J and `J_bin`;
- **under refinement**, with the lengths (filter radius, τ), loads and volume in domain units on h, h/2 and h/4, every
  design read as 0/1 keeping the volume and evaluated on the common finest mesh h/4 (exact prolongation: the meshes are
  nested), so that the difference is that of the designs and not that of the discretisation of the state: between
  h/2 and h/4, `J_bin` within **1 %**, the same number of holes (of a physical minimum area) and the iterations within
  ± 25 %. The fraction of cells that change phase is given with it.

Each script checks its own rule and exits with code 1 when it does not hold (the 3D cantilever and the mesh study of
the double well have no reference value: their checks are consistency, symmetry, convergence and volume, and J in
the measured intervals). The mesh study records the outcome of its rule for each method as a result (the
reaction–diffusion level set does not meet it, see below) and exits with code 1 only when an outcome changes.

`J_bin` is the objective of the problem evaluated on the 0/1 design, whatever it is: the compliance, the thermal
compliance, or the mean displacement of the output port of the inverter (negative, minimised: the sign is kept and the
deviations are relative to the reference, so +1 % is a mechanism 1 % better). In conduction with a high contrast
`J_bin` of a sharp-interface design is sensitive to the mesh where the whole flux goes through a narrow neck (the
sink of the trident H3): half a cut cell of conductor more or less there changes J by a few percent.

The void stiffness `Emin` is that of each reference where there is one (1e-9 for top88 and for Kim et al., whose 1e-3 Pa
is 5e-15 of their E₀; 1e-6 for SiMPL; 1e-4 for levelset88; 1e-5 for the double well); the benchmarks with physical
parameters use 1e-3, a void at which the six methods, the level set with `Ersatz()` included, behave well; the
volume-to-point problem has a second conductor, k0 = 1e-2, a parameter of the problem. `J_bin`
depends on it (the void carries a little load), so values are compared within a table only.

## Cases

The cases that exist today, with their rows of the fixed table (`LUSolver`, backend `:compiled`; the discussion of
each case is on the [Validation](validation.md) page). The first row of the top88 and levelset88 tables is the
reference code; "–" marks what a row does not have. The SVG figures of the designs beside their reference
(`mbb_top88_<mesh>.svg`, `otomori_levelset88.svg`, `mbb_methods.svg`, `mbb_kim2020.svg`, `mesh_study_<problem>.svg`,
`inverter.svg`, `inverter_mesh.svg`, `heat_flux.svg`, `heat_trident.svg`, `heat_vtp.svg`, `heat_vtp_mesh.svg`) are
written to the results folder; those of the MBB beam with every method, Kim et al. (2020), the mesh study, the
inverter and the heat cases are shown below.

### MBB beam against top88 (Andreassen et al. 2011)

Two references: Fig. 4 of the paper (PDE filter), 1 % on J, for the cell mean with OC as top88; `top88.m` run in Octave 9.1 with its density filter (`ft = 2`; its compliance is that of Fig. 3), 5 % on `J_bin`, for the other rows (the script checks every row against it). `validation/mbb_top88.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:17.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB top88 60×20 | Andreassen et al. (2011), Fig. 4, PDE density filter (published) | 237.6 | – | – | – | – | – | – | – | – | – | – | – | – |
| MBB top88 60×20 | top88.m in Octave 9.1, density filter ft = 2, rmin = 2.4 (Fig. 3: 233.71) | 233.713 | 187.446 | – | – | 0.5000 | 0.5100 | 0.330 | 217 | 2 | 144 | – | – | – |
| MBB top88 60×20 | P0, cell mean, OC as top88 | 237.606 | 187.333 | 237.6 | +0.00 % (J) | 0.5000 | 0.5100 | 0.349 | 219 | 2 | 138 (converged, change_tol) | 139/0/277/0 | 1.4 | 0.00983 |
| MBB top88 60×20 | P0, Gauss points, OC as top88 | 235.032 | 188.342 | 187.446 | +0.48 % (J_bin) | 0.5000 | 0.5108 | 0.358 | 220 | 2 | 88 (converged, change_tol) | 89/0/177/0 | 0.8 | 0.00882 |
| MBB top88 60×20 | P1, Gauss points, OC as top88 | 237.555 | 187.347 | 187.446 | -0.05 % (J_bin) | 0.5000 | 0.5217 | 0.367 | 219 | 2 | 137 (converged, change_tol) | 138/0/275/0 | 1.4 | 0.00997 |
| MBB top88 60×20 | P0, cell mean, OC() | 238.978 | 188.369 | 187.446 | +0.49 % (J_bin) | 0.5000 | 0.5108 | 0.360 | 220 | 2 | 72 (converged, objective_range) | 73/0/145/0 | 0.8 | 0.0106 |
| MBB top88 60×20 | P0, Gauss points, SiMPL() | 235.069 | 188.056 | 187.446 | +0.33 % (J_bin) | 0.5000 | 0.5125 | 0.357 | 220 | 2 | 39 (converged, objective_range) | 50/0/89/0 | 0.5 | 0.01 |
| MBB top88 60×20 | P1, Gauss points, SiMPL() | 239.291 | 187.242 | 187.446 | -0.11 % (J_bin) | 0.5000 | 0.5242 | 0.377 | 220 | 2 | 36 (converged, objective_range) | 45/0/81/0 | 0.4 | 0.00831 |
| MBB top88 150×50 | Andreassen et al. (2011), Fig. 4, PDE density filter (published) | 235.36 | – | – | – | – | – | – | – | – | – | – | – | – |
| MBB top88 150×50 | top88.m in Octave 9.1, density filter ft = 2, rmin = 6.0 (Fig. 3: 235.73) | 235.735 | 189.651 | – | – | 0.5000 | 0.5129 | 0.334 | 549 | 2 | 362 | – | – | – |
| MBB top88 150×50 | P0, cell mean, OC as top88 | 235.363 | 190.528 | 235.36 | +0.00 % (J) | 0.5000 | 0.5077 | 0.326 | 564 | 2 | 457 (converged, change_tol) | 458/0/915/0 | 18.3 | 0.0399 |
| MBB top88 150×50 | P0, Gauss points, OC as top88 | 234.75 | 190.473 | 189.651 | +0.43 % (J_bin) | 0.5000 | 0.5076 | 0.326 | 564 | 2 | 543 (converged, change_tol) | 544/0/1087/0 | 20.4 | 0.0375 |
| MBB top88 150×50 | P1, Gauss points, OC as top88 | 235.373 | 190.21 | 189.651 | +0.29 % (J_bin) | 0.5000 | 0.5108 | 0.327 | 562 | 2 | 365 (converged, change_tol) | 366/0/731/0 | 14.6 | 0.0398 |
| MBB top88 150×50 | P0, cell mean, OC() | 237.021 | 191.381 | 189.651 | +0.91 % (J_bin) | 0.5000 | 0.5093 | 0.332 | 561 | 2 | 58 (converged, objective_range) | 59/0/117/0 | 2.3 | 0.0389 |
| MBB top88 150×50 | P0, Gauss points, SiMPL() | 235.542 | 190.702 | 189.651 | +0.55 % (J_bin) | 0.5000 | 0.5087 | 0.329 | 566 | 2 | 45 (converged, objective_range) | 59/0/104/0 | 2.2 | 0.0365 |
| MBB top88 150×50 | P1, Gauss points, SiMPL() | 235.934 | 191.007 | 189.651 | +0.72 % (J_bin) | 0.5000 | 0.5092 | 0.331 | 564 | 2 | 48 (converged, objective_range) | 59/0/107/0 | 2.1 | 0.0353 |

### MBB beam against SiMPL, 768 × 256

Published values (tables 1 and 2 of the paper), compared on J: 1 % with the sensitivity of the authors' code, 5 % with the exact one and with OC. `validation/mbb_simpl.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:26.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB SiMPL 768×256 | rmin 0.05, P0, SiMPL, authors' sensitivity, S ≤ 1e-5 (table 1) | 0.0012078 | 0.000967674 | 0.0012078 | +0.00 % (J) | 0.3000 | 0.3016 | 0.197 | 17.7 | 6 | 50 (converged, stationarity_tol) | 58/0/108/0 | 66.4 | 1.15 |
| MBB SiMPL 768×256 | rmin 0.05, P0, SiMPL, exact sensitivity, S ≤ 1e-5 | 0.00119603 | 0.000964159 | 0.0012078 | -0.97 % (J) | 0.3000 | 0.3005 | 0.190 | 17.2 | 4 | 104 (converged, stationarity_tol) | 114/0/218/0 | 135.9 | 1.19 |
| MBB SiMPL 768×256 | rmin 0.05, P1, SiMPL, exact sensitivity, S ≤ 1e-5 | 0.00120303 | 0.000966876 | 0.0012078 | -0.40 % (J) | 0.3000 | 0.3002 | 0.195 | 17.71 | 6 | 73 (converged, stationarity_tol) | 81/0/154/0 | 91.3 | 1.13 |
| MBB SiMPL 768×256 | rmin 0.02, P0, SiMPL, authors' sensitivity, 29 iterations (table 2) | 0.00105663 | 0.000971927 | 0.0010566 | +0.00 % (J) | 0.3000 | 0.3008 | 0.089 | 19.03 | 10 | 29 (maxiter) | 31/0/60/0 | 37.1 | 1.2 |
| MBB SiMPL 768×256 | rmin 0.05, P0, OC(), default stop (vs OC of table 1) | 0.00121132 | 0.00098081 | 0.0012234 | -0.99 % (J) | 0.3000 | 0.2993 | 0.196 | 17.97 | 7 | 102 (converged, objective_range) | 103/0/205/0 | 121.9 | 1.18 |

### 3D cantilever 24 × 12 × 12

No reference; the perimeter is an area and the holes are closed cavities. `validation/cantilever3d.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:28.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cantilever 3D 24×12×12 | P0, OC() | 1.65812 | 0.874251 | – | – | 0.3000 | 0.2847 | 0.483 | 7.264 | 0 | 82 (converged, objective_range) | 83/0/165/0 | 15.2 | 0.183 |
| cantilever 3D 24×12×12 | P0, SiMPL() | 1.27693 | 0.738577 | – | – | 0.3000 | 0.2969 | 0.407 | 5.792 | 0 | 30 (converged, objective_range) | 34/0/64/0 | 6.5 | 0.192 |
| cantilever 3D 24×12×12 | P1, OC() | 1.71558 | 0.893944 | – | – | 0.3000 | 0.2784 | 0.500 | 7.264 | 0 | 90 (converged, objective_range) | 91/0/181/0 | 17.5 | 0.192 |
| cantilever 3D 24×12×12 | P1, SiMPL() | 1.31487 | 0.777166 | – | – | 0.3000 | 0.2859 | 0.420 | 5.556 | 0 | 30 (converged, objective_range) | 36/0/66/0 | 6.9 | 0.191 |

### Bridge of Takezawa et al. (2010), 200 × 100

Published J = 23.3 at 100 iterations, compared on J within 3 % (the tolerance decided for the double well). `validation/bridge_takezawa.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:29.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bridge Takezawa 200×100 | reaction–diffusion double well, method default, seed takezawa | 23.6684 | 22.0839 | 23.3 | +1.58 % (J) | 0.3000 | 0.3034 | 0.100 | 18.95 | 9 | 100 (maxiter) | 101/0/0/388 | 11.0 | 0.109 |
| bridge Takezawa 200×100 | reaction–diffusion double well, method default, seed hex | 23.8995 | 21.9336 | 23.3 | +2.57 % (J) | 0.3000 | 0.3105 | 0.087 | 16.6 | 6 | 100 (maxiter) | 101/0/0/396 | 10.9 | 0.108 |
| bridge Takezawa 200×100 | reaction–diffusion double well, method takezawa2010, seed takezawa | 23.6144 | 21.6804 | 23.3 | +1.35 % (J) | 0.3001 | 0.3072 | 0.104 | 19.73 | 9 | 100 (maxiter) | 101/0/0/0 | 11.0 | 0.108 |
| bridge Takezawa 200×100 | reaction–diffusion double well, method takezawa2010, seed hex | 23.6614 | 21.5482 | 23.3 | +1.55 % (J) | 0.3001 | 0.3083 | 0.108 | 20.86 | 8 | 100 (maxiter) | 101/0/0/0 | 11.0 | 0.109 |

### Cantilever 2 × 1 with the double well: mesh independence

No reference; J within ±2.7 % of the value on 200 × 100. `validation/mesh_double_well.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:31.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cantilever 2×1 double well 100×50 | reaction–diffusion double well, κ = 1e-5, T = 25, seed :hex | 2.5582 | 2.43937 | – | – | 0.5000 | 0.5052 | 0.114 | 12.16 | 6 | 92 (converged, all) | 93/0/0/181 | 2.7 | 0.0293 |
| cantilever 2×1 double well 200×100 | reaction–diffusion double well, κ = 1e-5, T = 25, seed :hex | 2.49332 | 2.41558 | – | – | 0.5000 | 0.5033 | 0.070 | 13.88 | 8 | 75 (converged, all) | 76/0/0/371 | 7.9 | 0.105 |
| cantilever 2×1 double well 400×200 | reaction–diffusion double well, κ = 1e-5, T = 25, seed :hex | 2.42552 | 2.3795 | – | – | 0.5001 | 0.5004 | 0.049 | 16.92 | 14 | 100 (converged, all) | 101/0/0/1905 | 48.1 | 0.476 |

### Cantilever of levelset88 (Otomori et al. 2015), 80 × 64

levelset88 run in Octave 9.1, another method on the same mesh: rule between methods on `J_bin`; the HyperShape row reads its design as the rest of the bank (cell mean of the physical field of `Ersatz()` at least ½), the Octave row by its own rule (mean nodal φ positive). `validation/otomori_levelset88.jl`; Apple M5 Max, 4 threads, Julia 1.13.0 · commit cd77bab · 2026-11-28 12:32.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cantilever levelset88 80×64 | levelset88 in Octave 9.1, stop of Otomori (reference; its elements: mean nodal φ > 0) | 534.949 | 534.949 | – | – | 0.4996 | 0.4996 | 0.000 | 722 | 8 | 112 | – | – | – |
| cantilever levelset88 80×64 | reaction–diffusion level set, Ersatz(), phi_bc = :zero_boundary | 519.405 | 531.802 | 534.949 | -0.59 % (J_bin) | 0.5001 | 0.4996 | 0.060 | 598 | 5 | 128 (converged, all) | 129/0/0/128 | 7.5 | 0.0584 |

### MBB beam: one problem, every method

One problem with physical parameters, solved with the six methods of the bank; only the block of design variables and
the method change between the runs. The half MBB beam (0, 3) × (0, 1), plane stress, E = 1, ν = 0.3, Emin = 1e-3; a
total force (0, −1) spread over x ≤ 0.075 of the top, symmetry on x = 0, a roller on x ≥ 2.925 of the bottom (the
widths are multiples of the cell size on every mesh of the bank: checked); volume fraction 0.5; mesh 240 × 80. The
Helmholtz filter radius `rmin = 0.06` is in domain units, the diffusion `τ = 2e-4` is dimensionless (κ = τ|D| = 6e-4).
The methods (`BENCH_METHODS` in `validation/common/problems.jl`): density OC and density SiMPL, each with a P0 and a P1
design (the filtered density, SIMP p = 3, no projection), the reaction–diffusion level set (φ ∈ [−1, 1] read through
`Ersatz()`, `E = Emin + (1 − Emin) χ`) and the reaction–diffusion density (φ ∈ [0, 1], SIMP); every run with its
default stop. The designs are read as 0/1 keeping the volume 0.5. Rule between methods: `J_bin` within 5 % of density
SiMPL, P0, a sanity check between methods whose regularisations (`rmin` and `τ`) are not calibrated against each
other: they do not solve the same regularised problem, and the perimeter column shows how much boundary each one is
allowed. Holes: at least π(rmin/2)². `validation/mbb_methods.jl`.

| variant | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |
|---|---|---|---|---|---|---|---|
| density OC, P0 | 186.686 | 166.629 | +0.27 % | 15.75 | 6 | 0.5044 | 56 |
| density OC, P1 | 186.707 | 166.883 | +0.42 % | 15.76 | 6 | 0.5090 | 74 |
| density SiMPL, P0 (reference) | 185.212 | 166.186 | +0.00 % | 14.74 | 4 | 0.5044 | 43 |
| density SiMPL, P1 | 185.4 | 166.461 | +0.17 % | 14.56 | 4 | 0.5058 | 51 |
| reaction–diffusion level set, Ersatz() | 160.35 | 162.42 | -2.27 % | 17.68 | 7 | 0.5008 | 67 |
| reaction–diffusion density | 171.255 | 164.315 | -1.13 % | 12.68 | 3 | 0.5011 | 151 |

![The six designs of the MBB beam 240 × 80 read as 0/1 keeping the volume, the reference (density SiMPL, P0) first](assets/benchmarks/mbb_methods.svg)

The objectives that the methods optimise differ by 16 % (160.4 for the level set with its cut cells to 186.7 for OC
with its grey material); read as 0/1 keeping the volume, the six designs are within 2.7 % (`J_bin` from −2.27 % to
+0.42 % of the reference): the sanity check holds with a margin of about 3 points. Differences below 2 % between the
density methods are not read as a ranking (with the threshold ½ instead, OC P1 would move from +0.42 % to −0.88 %
because it keeps 1.8 % more material). The perimeters show the different regularisations: 12.7 for the
reaction–diffusion density, 14.6–15.8 for the density methods (`rmin = 0.06`), 17.7 for the level set (`τ = 2e-4`),
which ends with the most holes (7) and the lowest `J_bin`; the reaction–diffusion density needs the most iterations
(151). Matching the regularisations (calibrating `τ` against `rmin`) is not done here.

The fixed report table (`J_bin`, `V_bin`, perimeter and holes of the design read keeping the volume):

Apple M5 Max, 4 threads, Julia 1.13.0 · commit 9554a90+dirty · 2026-11-29 16:45.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB 240×80 | density OC, P0 | 186.686 | 166.629 | 166.186 | +0.27 % (J_bin) | 0.5000 | 0.5000 | 0.222 | 15.75 | 6 | 56 (converged, objective_range) | 57/0/113/0 | 5.7 | 0.1 |
| MBB 240×80 | density OC, P1 | 186.707 | 166.883 | 166.186 | +0.42 % (J_bin) | 0.5000 | 0.5000 | 0.225 | 15.76 | 6 | 74 (converged, objective_range) | 75/0/149/0 | 7.1 | 0.0946 |
| MBB 240×80 | density SiMPL, P0 (reference) | 185.212 | 166.186 | 166.186 | +0.00 % (J_bin) | 0.5000 | 0.5000 | 0.207 | 14.74 | 4 | 43 (converged, objective_range) | 48/0/91/0 | 4.5 | 0.0944 |
| MBB 240×80 | density SiMPL, P1 | 185.4 | 166.461 | 166.186 | +0.17 % (J_bin) | 0.5000 | 0.5000 | 0.209 | 14.56 | 4 | 51 (converged, objective_range) | 56/0/107/0 | 5.2 | 0.0926 |
| MBB 240×80 | reaction–diffusion level set, Ersatz() | 160.35 | 162.42 | 166.186 | -2.27 % (J_bin) | 0.5000 | 0.5000 | 0.040 | 17.68 | 7 | 67 (converged, all) | 68/0/0/67 | 7.0 | 0.102 |
| MBB 240×80 | reaction–diffusion density | 171.255 | 164.315 | 166.186 | -1.13 % (J_bin) | 0.4999 | 0.5000 | 0.091 | 12.68 | 3 | 151 (converged, all) | 152/0/0/151 | 16.0 | 0.105 |

### Half MBB beam of Kim et al. (2020), loop 1

The first stage of Kim, Kim, Choi and Yoon (2020, *Struct. Multidiscip. Optim.* 62:439–455), the reaction–diffusion
density with the settings of the paper (`KIM2020`, `validation/common/presets.jl`). From the paper (Listings 4 and 5,
the appendix and Table 4, checked in the PDF): (0, 3) × (0, 1), plane strain (λ = Eν/((1 + ν)(1 − 2ν))), E₀ = 2e11,
ν = 0.33 (the listing, which produced Table 4; their Table 1 says 0.3), p = 3, u₁ = 0 on the left side, u₂ = 0 on the
bottom for x ≥ L − L/160, f = (0, −1e4) on the top for x ≤ L/160, φ₀ = 0.5, volume 0.45, κ = 1e-3 |Ω|, Δt = 0.1, the
augmented Lagrangian with q₀ = 0, r₀ = 0.2, γ = 1.025, the stop max |Δφ| ≤ 0.01; φ in P2 and u in P1 on 9 472
unstructured triangles. **Table 4, loop 1: 132 iterations, compliance 3.49e-5, grey 18.68 %.** Here: E = 1, f = 1
(their compliance is ours times f²/E₀ = 5e-4, so 3.49e-5 is 0.0698), φ in P1 and u in Q1 on the Cartesian meshes
160 × 53 (the load is one cell wide) and 320 × 106, Emin = 1e-9, `τ = 1e-3`, `StopCriteria(change_tol = 0.01)`. One
difference in the penalty of the augmented Lagrangian: their code multiplies r by γ at every iteration without bound
(r ≈ 5.2 at iteration 132); `Bertsekas(…)` grows it only while the constraint is violated, up to `μmax = 2`, a cap that
does not act (a run with `μmax = 1e6` gives the same iterates); no measurable effect. The rule of a published value with
another discretisation: J within 5 %. `J_bin` (the design read as 0/1 keeping the volume 0.45) is given for
information. `validation/mbb_kim2020.jl`.

Apple M5 Max, 4 threads, Julia 1.13.0 · commit 9554a90+dirty · 2026-11-29 16:46.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB Kim 2020 | Kim et al. (2020), table 4, loop 1: φ P2, 9 472 triangles (published: 3.49e-5 in their units, grey of the field 18.68 %) | 0.0698 | – | – | – | – | – | – | – | – | 132 | – | – | – |
| MBB Kim 2020 160×53 | reaction–diffusion density, KIM2020, φ P1, change_tol = 0.01 (grey of the field 17.53 %) | 0.0695349 | 0.0624578 | 0.0698 | -0.38 % (J) | 0.4499 | 0.4500 | 0.180 | 11.56 | 2 | 126 (converged, change_tol) | 127/0/0/126 | 5.7 | 0.0448 |
| MBB Kim 2020 320×106 | reaction–diffusion density, KIM2020, φ P1, change_tol = 0.01 (grey of the field 17.19 %) | 0.0695808 | 0.0624903 | 0.0698 | -0.31 % (J) | 0.4500 | 0.4500 | 0.173 | 11.63 | 2 | 118 (converged, change_tol) | 119/0/0/118 | 20.7 | 0.174 |

![The design on 160 × 53 read as 0/1 and the whole histories of the compliance against the published value at its iteration](assets/benchmarks/mbb_kim2020.svg)

The first stage of Kim et al. is reproduced within 0.4 % (−0.38 % on 160 × 53, −0.31 % on 320 × 106), with 126 and
118 iterations against their 132 and a grey of the field of 17.5 % and 17.2 % against their 18.68 % (P1 against their
P2 on another mesh; the iterations and the grey are reported, without a rule). The design read as 0/1 keeping the
volume has `J_bin` = 3.12e-5 in their units, 2.8 % above the compliance of their loop 2 (3.037e-5 on the refined
mesh), which is the 0/1 design that the second stage approaches.

### Mesh study (h, h/2, h/4)

The MBB beam above (`rmin = 0.06`) on 120 × 40, 240 × 80 and 480 × 160, and the cantilever (0, 2) × (0, 1) clamped on
x = 0 with a unit traction (0, −1) on x = 2, |y − ½| ≤ 0.1 (plane stress, ν = 0.3, volume fraction 0.5,
`rmin = 0.048`) on 100 × 50, 200 × 100 and 400 × 200, and the heat conduction problem H0 below (`rmin = 0.04`,
kmin = 1e-3, volume fraction 0.4) on 100 × 100, 200 × 200 and 400 × 400, with density SiMPL (P0) and the
reaction–diffusion level set; `τ = 2e-4` (κ = τ|D|: 6e-4 on the MBB, 4e-4 on the cantilever, 2e-4 on the heat
problem), Emin = 1e-3, loads and volume the same on every mesh (on 50 × 50 density SiMPL ends the heat problem
stalled, so its coarsest mesh is 100 × 100).
Every design is read as 0/1 keeping the volume, prolonged exactly to h/4 and evaluated there (`mesh_comparison`); the
short table gives also `J_bin` on its own mesh, which mixes the change of the design with the discretisation error of
the state (they go in opposite directions: on its own mesh the h/2 designs looked within 0.2–0.6 % of h/4). Rule
(between h/2 and h/4): `J_bin` on h/4 within 1 %, the same number of holes of at least π(rmin/2)², iterations within
± 25 %; the run on h/4 is the reference. `validation/mesh_study.jl`.

| problem | method | mesh | J | J_bin (own mesh) | J_bin on h/4 | vs h/4 (on h/4) | cells changing phase on h/4 | perimeter | holes | V_bin (½) | iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB | density SiMPL, P0 | 120 × 40 | 185.607 | 167.586 | 171.021 | +2.99 % | 5.09 % | 13.08 | 3 | 0.5054 | 37 |
| MBB | density SiMPL, P0 | 240 × 80 | 185.212 | 166.186 | 167.398 | +0.81 % | 1.88 % | 14.74 | 4 | 0.5044 | 43 |
| MBB | density SiMPL, P0 | 480 × 160 | 185.444 | 166.054 | 166.054 | +0.00 % | 0.00 % | 15.06 | 5 | 0.5041 | 47 |
| MBB | reaction–diffusion level set, Ersatz() | 120 × 40 | 161.394 | 166.523 | 172.373 | +6.53 % | 16.03 % | 15.48 | 5 | 0.4975 | 74 |
| MBB | reaction–diffusion level set, Ersatz() | 240 × 80 | 160.35 | 162.42 | 164.202 | +1.48 % | 5.76 % | 17.68 | 7 | 0.5008 | 67 |
| MBB | reaction–diffusion level set, Ersatz() | 480 × 160 | 160.934 | 161.804 | 161.804 | +0.00 % | 0.00 % | 17.71 | 7 | 0.4995 | 69 |
| cantilever 2×1 | density SiMPL, P0 | 100 × 50 | 2.70416 | 2.44319 | 2.48486 | +3.05 % | 2.83 % | 10.52 | 3 | 0.5032 | 34 |
| cantilever 2×1 | density SiMPL, P0 | 200 × 100 | 2.68632 | 2.4207 | 2.43393 | +0.94 % | 0.92 % | 10.56 | 3 | 0.5018 | 33 |
| cantilever 2×1 | density SiMPL, P0 | 400 × 200 | 2.68144 | 2.41126 | 2.41126 | +0.00 % | 0.00 % | 10.56 | 3 | 0.5018 | 34 |
| cantilever 2×1 | reaction–diffusion level set, Ersatz() | 100 × 50 | 2.38004 | 2.43482 | 2.49869 | +4.31 % | 6.17 % | 12.8 | 6 | 0.4988 | 68 |
| cantilever 2×1 | reaction–diffusion level set, Ersatz() | 200 × 100 | 2.38044 | 2.40529 | 2.42601 | +1.27 % | 2.37 % | 12.98 | 6 | 0.4990 | 64 |
| cantilever 2×1 | reaction–diffusion level set, Ersatz() | 400 × 200 | 2.38388 | 2.39548 | 2.39548 | +0.00 % | 0.00 % | 12.76 | 6 | 0.5000 | 57 |
| heat H0 | density SiMPL, P0 | 100 × 100 | 0.126796 | 0.114227 | 0.114806 | +0.98 % | 0.84 % | 4.4 | 0 | 0.4004 | 26 |
| heat H0 | density SiMPL, P0 | 200 × 200 | 0.126588 | 0.113886 | 0.114088 | +0.35 % | 0.42 % | 4.42 | 0 | 0.4004 | 26 |
| heat H0 | density SiMPL, P0 | 400 × 400 | 0.126551 | 0.113694 | 0.113694 | +0.00 % | 0.00 % | 4.415 | 0 | 0.4004 | 27 |
| heat H0 | reaction–diffusion level set, Ersatz() | 100 × 100 | 0.113232 | 0.114149 | 0.114738 | +1.16 % | 0.95 % | 4.78 | 0 | 0.3996 | 55 |
| heat H0 | reaction–diffusion level set, Ersatz() | 200 × 200 | 0.113244 | 0.113652 | 0.11386 | +0.38 % | 0.44 % | 4.79 | 0 | 0.3998 | 57 |
| heat H0 | reaction–diffusion level set, Ersatz() | 400 × 400 | 0.113217 | 0.113427 | 0.113427 | +0.00 % | 0.00 % | 4.79 | 0 | 0.4000 | 59 |

- MBB, density SiMPL, P0: h/2 against h/4 on h/4: J_bin +0.81 % (≤ 1 %: yes), holes 4 / 5 (same: no), iterations 43 / 47, -8.5 % (± 25 %: yes), 1.88 % cells change: rule not met (as documented)
- MBB, reaction–diffusion level set, Ersatz(): h/2 against h/4 on h/4: J_bin +1.48 % (≤ 1 %: no), holes 7 / 7 (same: yes), iterations 67 / 69, -2.9 % (± 25 %: yes), 5.76 % cells change: rule not met (as documented)
- cantilever 2×1, density SiMPL, P0: h/2 against h/4 on h/4: J_bin +0.94 % (≤ 1 %: yes), holes 3 / 3 (same: yes), iterations 33 / 34, -2.9 % (± 25 %: yes), 0.92 % cells change: rule met (as documented)
- cantilever 2×1, reaction–diffusion level set, Ersatz(): h/2 against h/4 on h/4: J_bin +1.27 % (≤ 1 %: no), holes 6 / 6 (same: yes), iterations 64 / 57, +12.3 % (± 25 %: yes), 2.37 % cells change: rule not met (as documented)
- heat H0, density SiMPL, P0: h/2 against h/4 on h/4: J_bin +0.35 % (≤ 1 %: yes), holes 0 / 0 (same: yes), iterations 26 / 27, -3.7 % (± 25 %: yes), 0.42 % cells change: rule met (as documented)
- heat H0, reaction–diffusion level set, Ersatz(): h/2 against h/4 on h/4: J_bin +0.38 % (≤ 1 %: yes), holes 0 / 0 (same: yes), iterations 57 / 59, -3.4 % (± 25 %: yes), 0.44 % cells change: rule met (as documented)

![MBB beam: rows, methods; columns, h, h/2 and h/4 (the reference)](assets/benchmarks/mesh_study_mbb.svg)

![Cantilever: rows, methods; columns, h, h/2 and h/4 (the reference)](assets/benchmarks/mesh_study_cantilever.svg)

![Heat H0: rows, methods; columns, h, h/2 and h/4 (the reference)](assets/benchmarks/mesh_study_heat_flux.svg)

On the common mesh h/4 the rule is met by density SiMPL on the cantilever only (`J_bin` +0.94 %, the same 3 holes,
0.9 % of the cells change). On the MBB beam density SiMPL meets the 1 % (+0.81 %) but not the holes: a small hole
under the load is below π(rmin/2)² on h/2 and above it on h/4 (4 against 5). **The reaction–diffusion level set does
not meet the 1 %**: +1.48 % on the MBB beam and +1.27 % on the cantilever, with 5.8 % and 2.4 % of the cells changing
phase between h/2 and h/4: with a fixed τ its members keep moving under refinement (on h, +6.5 % and +4.3 %). These
outcomes are results of the study, recorded in the script, which fails only if one of them changes. **The heat
problem H0 is the first of the bank where both methods meet the rule**: `J_bin` +0.35 % (density SiMPL) and +0.38 %
(the level set) between h/2 and h/4, 0.4 % of the cells changing phase, no holes on any mesh: one concentrated heat
input and two thick arms, no member that the mesh keeps refining. Evaluated on their
own meshes, as in the first version of this study, the same designs looked within 0.2–0.6 % of h/4: the
discretisation error of the state, of the opposite sign, hid most of the difference.

The fixed report table (`J_bin` on the own mesh; vs ref against the design on h/4 on its mesh):

Apple M5 Max, 4 threads, Julia 1.13.0 · commit da1678b+dirty · 2026-11-30 15:26

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB 120×40 | density SiMPL, P0 | 185.607 | 167.586 | 166.054 | +0.92 % (J_bin) | 0.5000 | 0.5000 | 0.206 | 13.08 | 3 | 37 (converged, objective_range) | 42/0/79/0 | 1.1 | 0.0251 |
| MBB 240×80 | density SiMPL, P0 | 185.212 | 166.186 | 166.054 | +0.08 % (J_bin) | 0.5000 | 0.5000 | 0.207 | 14.74 | 4 | 43 (converged, objective_range) | 48/0/91/0 | 4.5 | 0.0941 |
| MBB 480×160 | density SiMPL, P0 (h/4: reference) | 185.444 | 166.054 | 166.054 | +0.00 % (J_bin) | 0.5000 | 0.5000 | 0.206 | 15.06 | 5 | 47 (converged, objective_range) | 57/0/104/0 | 20.6 | 0.361 |
| MBB 120×40 | reaction–diffusion level set, Ersatz() | 161.394 | 166.523 | 161.804 | +2.92 % (J_bin) | 0.5000 | 0.5000 | 0.070 | 15.48 | 5 | 74 (converged, all) | 75/0/0/74 | 2.2 | 0.0292 |
| MBB 240×80 | reaction–diffusion level set, Ersatz() | 160.35 | 162.42 | 161.804 | +0.38 % (J_bin) | 0.5000 | 0.5000 | 0.040 | 17.68 | 7 | 67 (converged, all) | 68/0/0/67 | 6.6 | 0.097 |
| MBB 480×160 | reaction–diffusion level set, Ersatz() (h/4: reference) | 160.934 | 161.804 | 161.804 | +0.00 % (J_bin) | 0.5000 | 0.5000 | 0.020 | 17.71 | 7 | 69 (converged, all) | 70/0/0/69 | 29.2 | 0.417 |
| cantilever 2×1 100×50 | density SiMPL, P0 | 2.70416 | 2.44319 | 2.41126 | +1.32 % (J_bin) | 0.5000 | 0.5000 | 0.185 | 10.52 | 3 | 34 (converged, objective_range) | 37/0/71/0 | 1.1 | 0.0286 |
| cantilever 2×1 200×100 | density SiMPL, P0 | 2.68632 | 2.4207 | 2.41126 | +0.39 % (J_bin) | 0.5000 | 0.5000 | 0.173 | 10.56 | 3 | 33 (converged, objective_range) | 36/0/69/0 | 5.0 | 0.138 |
| cantilever 2×1 400×200 | density SiMPL, P0 (h/4: reference) | 2.68144 | 2.41126 | 2.41126 | +0.00 % (J_bin) | 0.5000 | 0.5000 | 0.170 | 10.56 | 3 | 34 (converged, objective_range) | 37/0/71/0 | 14.3 | 0.388 |
| cantilever 2×1 100×50 | reaction–diffusion level set, Ersatz() | 2.38004 | 2.43482 | 2.39548 | +1.64 % (J_bin) | 0.5000 | 0.5000 | 0.067 | 12.8 | 6 | 68 (converged, all) | 69/0/0/68 | 2.0 | 0.0296 |
| cantilever 2×1 200×100 | reaction–diffusion level set, Ersatz() | 2.38044 | 2.40529 | 2.39548 | +0.41 % (J_bin) | 0.4999 | 0.5000 | 0.033 | 12.98 | 6 | 64 (converged, all) | 65/0/0/64 | 6.7 | 0.102 |
| cantilever 2×1 400×200 | reaction–diffusion level set, Ersatz() (h/4: reference) | 2.38388 | 2.39548 | 2.39548 | +0.00 % (J_bin) | 0.4999 | 0.5000 | 0.016 | 12.76 | 6 | 57 (converged, all) | 58/0/0/57 | 24.6 | 0.424 |
| heat H0 100×100 | density SiMPL, P0 | 0.126796 | 0.114227 | 0.113694 | +0.47 % (J_bin) | 0.4000 | 0.4000 | 0.127 | 4.4 | 0 | 26 (converged, objective_range) | 30/0/56/0 | 0.7 | 0.0238 |
| heat H0 200×200 | density SiMPL, P0 | 0.126588 | 0.113886 | 0.113694 | +0.17 % (J_bin) | 0.4000 | 0.4000 | 0.124 | 4.42 | 0 | 26 (converged, objective_range) | 28/0/54/0 | 2.1 | 0.0735 |
| heat H0 400×400 | density SiMPL, P0 (h/4: reference) | 0.126551 | 0.113694 | 0.113694 | +0.00 % (J_bin) | 0.4000 | 0.4000 | 0.122 | 4.415 | 0 | 27 (converged, objective_range) | 28/0/55/0 | 7.9 | 0.283 |
| heat H0 100×100 | reaction–diffusion level set, Ersatz() | 0.113232 | 0.114149 | 0.113427 | +0.64 % (J_bin) | 0.4000 | 0.4000 | 0.026 | 4.78 | 0 | 55 (converged, all) | 56/0/0/55 | 1.3 | 0.0231 |
| heat H0 200×200 | reaction–diffusion level set, Ersatz() | 0.113244 | 0.113652 | 0.113427 | +0.20 % (J_bin) | 0.3999 | 0.4000 | 0.013 | 4.79 | 0 | 57 (converged, all) | 58/0/0/57 | 4.6 | 0.0798 |
| heat H0 400×400 | reaction–diffusion level set, Ersatz() (h/4: reference) | 0.113217 | 0.113427 | 0.113427 | +0.00 % (J_bin) | 0.4000 | 0.4000 | 0.006 | 4.79 | 0 | 59 (converged, all) | 60/0/0/59 | 17.7 | 0.294 |

### Force inverter: one problem, every method

A compliant mechanism: the objective is not the compliance and its adjoint is not the state. The upper half
(0, 1) × (0, ½) of the unit square with symmetry on y = 0, plane stress, E = 1, ν = 0.3, Emin = 1e-3, clamped on
x = 0 for y ≥ 0.45; a total input force 1 along +x spread over the input port (x = 0, y ≤ 0.05) and springs of total
stiffness k_in = k_out = 0.1 spread over the input port and the output port (x = 1, y ≤ 0.05), the stiffness of top3d
(Liu and Tovar 2014, §6.2); volume fraction 0.3; the objective is the mean displacement of the output port along +x,
minimised (negative: the mechanism inverts the motion; `J_bin` is the same functional evaluated on the 0/1 design);
`rmin = 0.025`, `τ = 2e-4` (κ = 1e-4); mesh 160 × 80 (ports of 8 cells). In the user's script the springs are two
boundary terms of the bilinear form, and the objective needs `AdjointProblem(SymmetricState(); …)` and
`dJdu = LinearInState()`. No published value can be reproduced (the one of SiMPL, −0.4598 on 512 × 512, depends on
settings that the paper does not give): the reference is density SiMPL, P0, on the same mesh. Two settings of the
methods are written in the script, as a user writes them: **`Δt = 0.1` for reaction–diffusion** (with the default step
the density ends in a limit cycle of period 2 and never meets its stop; the level set stops on 160 × 80 but cycles
with period 3 on 320 × 160), and two informative rows of OC: with the step of the mechanism codes (`move = 0.1`,
`damping = 0.3`) and with `move = 0.05`. Rule: `J_bin` within 5 % of the reference for SiMPL P1 and the two
reaction–diffusion rows; OC is informative. `validation/inverter.jl`.

| variant | role | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |
|---|---|---|---|---|---|---|---|---|
| density SiMPL, P0 | reference | -1.16123 | -1.30727 | +0.00 % | 4.213 | 1 | 0.3016 | 57 (converged) |
| density SiMPL, P1 | rule (5 %) | -1.15837 | -1.29974 | -0.58 % | 4.269 | 1 | 0.3014 | 37 (converged) |
| reaction–diffusion level set, Ersatz(), Δt = 0.1 | rule (5 %) | -1.32525 | -1.32006 | +0.98 % | 4.194 | 1 | 0.3005 | 71 (converged) |
| reaction–diffusion density, Δt = 0.1 | rule (5 %) | -1.2853 | -1.33221 | +1.91 % | 4.425 | 1 | 0.3007 | 91 (converged) |
| density OC, P0, move 0.1, damping 0.3 | informative | -0.0752973 | -0.0688097 | -94.74 % | 4.644 | 2 | 0.3019 | 66 (converged) |
| density OC, P0, move 0.05, damping 0.3 | informative | -1.0732 | -1.2304 | -5.88 % | 4.481 | 1 | 0.3010 | 70 (converged) |

![The six designs of the force inverter 160 × 80 read as 0/1 keeping the volume and mirrored about the axis, the reference (density SiMPL, P0) first](assets/benchmarks/inverter.svg)

The four methods with the rule give the same topology (one hole, the classical inverter) within 2.5 % (`J_bin` from
−0.58 % to +1.91 % of the reference). **OC with the step of the mechanism codes does not invert** (`J_bin` −0.069,
−95 %): its design has no material at the input port, so the load acts on void and spring. With SIMP a region that
OC empties in its first steps does not come back (the derivative vanishes at ρ = 0, and the density filter does not
restore it). Halving the step, `OC(adapt = nothing, move = 0.05, damping = 0.3)`, gives the same
topology 5.9 % behind the reference. The failure is checked by the script and by the test suite (`J_bin` above −0.2).
The radius `rmin = 0.025` is that of this problem (with 0.04, half the width of the hinges and bars, density SiMPL
keeps a grey of 0.21 and the level set is 3.3 % away; with 0.0125 thin bars appear); the springs 0.1 / 0.1 balance the
stiffness of the structure (with 1 / 0.01 the output is nearly free, the hinges decide J and the methods are 9.5 %
apart). The mesh study is informative (no rule; the hinges sharpen with the mesh):

| method | mesh | J | J_bin (own mesh) | J_bin on 320 × 160 | vs 320 × 160 (on it) | cells changing phase | holes | iterations |
|---|---|---|---|---|---|---|---|---|
| density SiMPL, P0 | 80 × 40 | -1.13638 | -1.28909 | -1.25416 | -4.11 % | 4.68 % | 1 | 43 (converged) |
| density SiMPL, P0 | 160 × 80 | -1.16123 | -1.30727 | -1.29659 | -0.86 % | 5.44 % | 1 | 57 (converged) |
| density SiMPL, P0 | 320 × 160 | -1.15699 | -1.30785 | -1.30785 | +0.00 % | 0.00 % | 1 | 38 (converged) |
| reaction–diffusion level set, Ersatz(), Δt = 0.1 | 80 × 40 | -1.22376 | -1.24497 | -1.21932 | -6.12 % | 26.82 % | 0 | 88 (converged) |
| reaction–diffusion level set, Ersatz(), Δt = 0.1 | 160 × 80 | -1.32525 | -1.32006 | -1.30777 | +0.69 % | 4.80 % | 1 | 71 (converged) |
| reaction–diffusion level set, Ersatz(), Δt = 0.1 | 320 × 160 | -1.32294 | -1.29876 | -1.29876 | +0.00 % | 0.00 % | 1 | 167 (converged) |

On 80 × 40 the level set ends without the hole (27 % of the cells differ from its design on 320 × 160); density SiMPL
keeps the topology on the three meshes and its design on 160 × 80 is within 0.9 % of the one on 320 × 160 on that
mesh. Between methods the rule of 5 % holds on the three meshes.

The fixed report table (`J_bin`, `V_bin`, perimeter and holes of the design read keeping the volume; the rows of the
mesh study are compared with the design on 320 × 160 on its own mesh):

Apple M5 Max, 4 threads, Julia 1.13.0 · commit da1678b+dirty · 2026-11-30 16:04.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| inverter 160×80 | density SiMPL, P0 (reference) | -1.16123 | -1.30727 | -1.30727 | +0.00 % (J_bin) | 0.3000 | 0.3000 | 0.140 | 4.213 | 1 | 57 (converged, objective_range) | 76/57/133/0 | 5.6 | 0.0738 |
| inverter 160×80 | density SiMPL, P1 | -1.15837 | -1.29974 | -1.30727 | -0.58 % (J_bin) | 0.3000 | 0.3000 | 0.144 | 4.269 | 1 | 37 (converged, objective_range) | 43/37/80/0 | 3.3 | 0.0776 |
| inverter 160×80 | reaction–diffusion level set, Ersatz(), Δt = 0.1 | -1.32525 | -1.32006 | -1.30727 | +0.98 % (J_bin) | 0.3000 | 0.3000 | 0.026 | 4.194 | 1 | 71 (converged, all) | 72/71/0/71 | 5.8 | 0.0807 |
| inverter 160×80 | reaction–diffusion density, Δt = 0.1 | -1.2853 | -1.33221 | -1.30727 | +1.91 % (J_bin) | 0.3000 | 0.3000 | 0.065 | 4.425 | 1 | 91 (converged, all) | 92/91/0/91 | 6.7 | 0.0725 |
| inverter 160×80 | density OC, P0, move 0.1, damping 0.3 (informative) | -0.0752973 | -0.0688097 | -1.30727 | -94.74 % (J_bin) | 0.3000 | 0.3000 | 0.158 | 4.644 | 2 | 66 (converged, objective_range) | 67/66/133/0 | 4.9 | 0.0724 |
| inverter 160×80 | density OC, P0, move 0.05, damping 0.3 (informative) | -1.0732 | -1.2304 | -1.30727 | -5.88 % (J_bin) | 0.3000 | 0.3000 | 0.151 | 4.481 | 1 | 70 (converged, objective_range) | 71/70/141/0 | 5.2 | 0.0731 |
| inverter 80×40 (mesh study) | density SiMPL, P0 | -1.13638 | -1.28909 | -1.30785 | -1.43 % (J_bin) | 0.3000 | 0.3000 | 0.155 | 4.288 | 1 | 43 (converged, objective_range) | 49/43/92/0 | 1.1 | 0.0235 |
| inverter 160×80 (mesh study) | density SiMPL, P0 | -1.16123 | -1.30727 | -1.30785 | -0.04 % (J_bin) | 0.3000 | 0.3000 | 0.140 | 4.213 | 1 | 57 (converged, objective_range) | 76/57/133/0 | 5.6 | 0.0738 |
| inverter 320×160 (mesh study) | density SiMPL, P0 (finest: reference) | -1.15699 | -1.30785 | -1.30785 | +0.00 % (J_bin) | 0.3000 | 0.3000 | 0.140 | 4.406 | 1 | 38 (converged, objective_range) | 62/38/100/0 | 20.1 | 0.324 |
| inverter 80×40 (mesh study) | reaction–diffusion level set, Ersatz(), Δt = 0.1 | -1.22376 | -1.24497 | -1.29876 | -4.14 % (J_bin) | 0.2999 | 0.3000 | 0.050 | 3.563 | 0 | 88 (converged, all) | 89/88/0/88 | 2.0 | 0.0224 |
| inverter 160×80 (mesh study) | reaction–diffusion level set, Ersatz(), Δt = 0.1 | -1.32525 | -1.32006 | -1.29876 | +1.64 % (J_bin) | 0.3000 | 0.3000 | 0.026 | 4.194 | 1 | 71 (converged, all) | 72/71/0/71 | 5.8 | 0.0807 |
| inverter 320×160 (mesh study) | reaction–diffusion level set, Ersatz(), Δt = 0.1 (finest: reference) | -1.32294 | -1.29876 | -1.29876 | +0.00 % (J_bin) | 0.3000 | 0.3000 | 0.014 | 4.353 | 1 | 167 (converged, all) | 168/167/0/167 | 55.3 | 0.329 |

### Heat conduction with a flux on the boundary (H0 and H3)

Steady conduction on the unit square, k = kmin + (1 − kmin) ρ³ (densities) or kmin + (1 − kmin) χ (the level set),
kmin = 1e-3, volume fraction 0.4, the objective the thermal compliance J = ∫ q T dΓ (self-adjoint), `rmin = 0.04`,
`τ = 2e-4`, the six methods of the bank with their defaults. **H0** is the thermal problem of GridapTopOpt (Wegert et
al. 2024): T = 0 on x = 0 for y ≤ 0.2 and y ≥ 0.8, a flux density 1 entering on x = 1 for |y − ½| ≤ 0.1; mesh
100 × 100. **H3** has one sink, T = 0 on x = 0 for |y − ½| ≤ 0.05, and a total flux 1 entering through three patches
of width 0.2 at the middle of the other three sides; mesh 200 × 200. No published value of J exists (GridapTopOpt
gives the setup, not J): the reference is density SiMPL, P0, on the same mesh, and in H0 also the mesh (see the mesh
study). Rule: `J_bin` within 5 % for every row. `validation/heat_flux.jl`.

heat H0, 100 × 100 (H0: sink on x = 0 for y ≤ 0.2 and y ≥ 0.8, flux density 1 on x = 1 for |y − ½| ≤ 0.1)

| variant | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |
|---|---|---|---|---|---|---|---|
| density OC, P0 | 0.127918 | 0.11462 | +0.34 % | 4.54 | 0 | 0.3996 | 35 (converged) |
| density OC, P1 | 0.128177 | 0.114622 | +0.35 % | 4.54 | 0 | 0.4012 | 35 (converged) |
| density SiMPL, P0 | 0.126796 | 0.114227 | +0.00 % | 4.4 | 0 | 0.4004 | 26 (converged) |
| density SiMPL, P1 | 0.127097 | 0.114333 | +0.09 % | 4.38 | 0 | 0.4008 | 24 (converged) |
| reaction–diffusion level set, Ersatz() | 0.113232 | 0.114149 | -0.07 % | 4.78 | 0 | 0.3996 | 55 (converged) |
| reaction–diffusion density | 0.117582 | 0.113859 | -0.32 % | 4.6 | 0 | 0.4012 | 48 (converged) |

![The six designs of H0 on 100 × 100 read as 0/1 keeping the volume, the reference (density SiMPL, P0) first](assets/benchmarks/heat_flux.svg)

heat H3, 200 × 200 (H3: sink on x = 0 for |y − ½| ≤ 0.05, total flux 1 through three patches of width 0.2)

| variant | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |
|---|---|---|---|---|---|---|---|
| density OC, P0 | 1.97315 | 1.80107 | +0.50 % | 4.39 | 0 | 0.3999 | 37 (converged) |
| density OC, P1 | 1.97455 | 1.80103 | +0.49 % | 4.39 | 0 | 0.4012 | 36 (converged) |
| density SiMPL, P0 | 1.96711 | 1.79219 | +0.00 % | 4.47 | 0 | 0.4006 | 28 (converged) |
| density SiMPL, P1 | 1.96723 | 1.79284 | +0.04 % | 4.49 | 0 | 0.4007 | 29 (converged) |
| reaction–diffusion level set, Ersatz() | 1.79026 | 1.82373 | +1.76 % | 4.46 | 0 | 0.4000 | 51 (converged) |
| reaction–diffusion density | 1.84323 | 1.79178 | -0.02 % | 4.47 | 0 | 0.3989 | 34 (converged) |

![The six designs of H3 on 200 × 200 read as 0/1 keeping the volume, the reference (density SiMPL, P0) first](assets/benchmarks/heat_trident.svg)

In H0 the six methods are within 0.7 % without changing any option, and every one stops with its default stop: one
concentrated heat input, two thick arms, no fine scale. H3 is a trident whose three arms share the material: the
density methods and the reaction–diffusion density are within 0.5 %, and the level set is 1.8 % above with its own J
(1.790, with `Ersatz()`) below every other `J_bin`. The difference is the reading of its cut cells: the whole heat goes
through the sink, a neck of width 0.1, and with the contrast 1e3 half a cut cell of conductor more or less there changes
J by a few percent. It closes with the mesh (+7.1 % on 100 × 100, +1.8 % on 200 × 200) and with the contrast (+0.6 %
with kmin = 1e-2 on 100 × 100), not with τ. Spreading the flux over a whole side or over many small patches brings
back the fine scale of a uniform source (grey density designs, a level set that does not stop, 10–35 % between
methods): those setups need a study of the minimum length scale and are not in the bank; a uniform source with a
contrast that the mesh resolves is the volume-to-point case below.

The fixed report table:

Apple M5 Max, 4 threads, Julia 1.13.0 · commit da1678b+dirty · 2026-11-30 15:08.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heat H0 100×100 | density OC, P0 | 0.127918 | 0.11462 | 0.114227 | +0.34 % (J_bin) | 0.4000 | 0.4000 | 0.131 | 4.54 | 0 | 35 (converged, objective_range) | 36/0/71/0 | 1.0 | 0.0271 |
| heat H0 100×100 | density OC, P1 | 0.128177 | 0.114622 | 0.114227 | +0.35 % (J_bin) | 0.4000 | 0.4000 | 0.133 | 4.54 | 0 | 35 (converged, objective_range) | 36/0/71/0 | 1.0 | 0.0266 |
| heat H0 100×100 | density SiMPL, P0 (reference) | 0.126796 | 0.114227 | 0.114227 | +0.00 % (J_bin) | 0.4000 | 0.4000 | 0.127 | 4.4 | 0 | 26 (converged, objective_range) | 30/0/56/0 | 0.7 | 0.0244 |
| heat H0 100×100 | density SiMPL, P1 | 0.127097 | 0.114333 | 0.114227 | +0.09 % (J_bin) | 0.4000 | 0.4000 | 0.130 | 4.38 | 0 | 24 (converged, objective_range) | 43/0/67/0 | 1.0 | 0.0226 |
| heat H0 100×100 | reaction–diffusion level set, Ersatz() | 0.113232 | 0.114149 | 0.114227 | -0.07 % (J_bin) | 0.4000 | 0.4000 | 0.026 | 4.78 | 0 | 55 (converged, all) | 56/0/0/55 | 1.5 | 0.0276 |
| heat H0 100×100 | reaction–diffusion density | 0.117582 | 0.113859 | 0.114227 | -0.32 % (J_bin) | 0.4001 | 0.4000 | 0.055 | 4.6 | 0 | 48 (converged, all) | 49/0/0/48 | 1.1 | 0.023 |
| heat H3 200×200 | density OC, P0 | 1.97315 | 1.80107 | 1.79219 | +0.50 % (J_bin) | 0.4000 | 0.4000 | 0.123 | 4.39 | 0 | 37 (converged, objective_range) | 38/0/75/0 | 2.8 | 0.074 |
| heat H3 200×200 | density OC, P1 | 1.97455 | 1.80103 | 1.79219 | +0.49 % (J_bin) | 0.4000 | 0.4000 | 0.124 | 4.39 | 0 | 36 (converged, objective_range) | 37/0/73/0 | 3.0 | 0.0799 |
| heat H3 200×200 | density SiMPL, P0 (reference) | 1.96711 | 1.79219 | 1.79219 | +0.00 % (J_bin) | 0.4000 | 0.4000 | 0.126 | 4.47 | 0 | 28 (converged, objective_range) | 30/0/58/0 | 2.4 | 0.0805 |
| heat H3 200×200 | density SiMPL, P1 | 1.96723 | 1.79284 | 1.79219 | +0.04 % (J_bin) | 0.4000 | 0.4000 | 0.126 | 4.49 | 0 | 29 (converged, objective_range) | 32/0/61/0 | 2.6 | 0.0826 |
| heat H3 200×200 | reaction–diffusion level set, Ersatz() | 1.79026 | 1.82373 | 1.79219 | +1.76 % (J_bin) | 0.4001 | 0.4000 | 0.011 | 4.46 | 0 | 51 (converged, all) | 52/0/0/51 | 4.4 | 0.0839 |
| heat H3 200×200 | reaction–diffusion density | 1.84323 | 1.79178 | 1.79219 | -0.02 % (J_bin) | 0.3999 | 0.4000 | 0.045 | 4.47 | 0 | 34 (converged, all) | 35/0/0/34 | 2.8 | 0.0794 |

### Volume-to-point heat conduction (Bejan 1997)

The classical tree: the unit square generates heat uniformly (q = 1, total 1) and is insulated except for a short
sink, T = 0 on y = 0 for |x − ½| ≤ 0.05; a fraction 0.2 of a good conductor (k = 1) is laid out in a poor one
(k0 = 1e-2, a second material: contrast 100) to minimise J = ∫ q T dΩ, which is the mean temperature; SIMP p = 3,
`rmin = 0.02` (2 cells), `τ = 2e-4`, mesh 100 × 100. The problem goes back to Bejan (1997); the topology optimisation
version is the heat code of the book of Bendsøe and Sigmund (2003), which is not distributed with the open codes
(top88 and top3d refer to the book for it) and uses a sensitivity filter that HyperShape does not have: no published
J is reproduced. With a contrast of 1e3 (and a volume of 0.4 or less) the branches are thinner than the mesh (grey designs, a level set that does not stop, 20–60 % between methods);
contrast 100 and volume 0.2 give a tree of about ten branches that the mesh resolves. Three references:

- **a reference driver in Octave** written for the bank (`validation/data/vtp`: its CSV files and a description of
  the algorithm detailed enough to write it again; the driver is not in the repository): Q1 elements, one density per
  cell, the cell mean of the Helmholtz-filtered density as in top88, OC with move 0.2, stop at max|Δx| ≤ 0.01. The
  row "P0, cell mean, OC as top88" is HyperShape with that formulation (`CellMean(dΩ) ∘ HelmholtzFilter`,
  `OC(adapt = nothing)`, `StopCriteria(change_tol = 0.01)`): rule J within **1 %** (another code, the same
  discretisation and formulation). It is a second implementation of the same algorithm, not a published value;
- **between methods**, density SiMPL, P0: `J_bin` within 5 % for density SiMPL P1 and the reaction–diffusion density
  (`Δt = 0.1`: with the default step neither reaction–diffusion row stops, as in the inverter);
- **the mesh** (informative).

Density OC and the reaction–diffusion level set are informative rows, and so is density SiMPL P0 with a tanh
projection (β from 1 to 16, doubling every 40 iterations). `validation/heat_vtp.jl`.

| variant | role | J | J_bin | vs ref | perimeter | holes | grey | iterations |
|---|---|---|---|---|---|---|---|---|
| reference driver in Octave | reference of the implementation | 3.26042 | 3.10695 | – | 7.46 | 0 | 0.121 | 490 |
| P0, cell mean, OC as top88 | rule (1 % on J) | 3.26042 | 3.10693 | -0.00 % (J) | 7.5 | 0 | 0.121 | 491 (converged) |
| density OC, P0 | informative | 3.47243 | 3.39223 | +40.55 % (J_bin) | 7.1 | 0 | 0.116 | 119 (converged) |
| density OC, P1 | informative | 3.34269 | 3.26747 | +35.38 % (J_bin) | 6.98 | 0 | 0.120 | 226 (converged) |
| density SiMPL, P0 | reference between methods | 2.70264 | 2.41349 | +0.00 % (J_bin) | 9.46 | 0 | 0.148 | 72 (converged) |
| density SiMPL, P1 | rule (5 %) | 2.66183 | 2.40572 | -0.32 % (J_bin) | 8.5 | 0 | 0.145 | 80 (converged) |
| reaction–diffusion level set, Ersatz(), Δt = 0.1 | informative | 2.54728 | 2.76084 | +14.39 % (J_bin) | 6.52 | 0 | 0.039 | 75 (converged) |
| reaction–diffusion density, Δt = 0.1 | rule (5 %) | 2.43797 | 2.32543 | -3.65 % (J_bin) | 8.6 | 0 | 0.103 | 112 (converged) |
| density SiMPL, P0, TanhProjection β = 1 → 16 every 40 iterations | informative | 2.16119 | 2.19147 | -9.20 % (J_bin) | 10.88 | 0 | 0.063 | 175 (converged) |

![The volume-to-point designs on 100 × 100 read as 0/1 keeping the volume: the driver in Octave (the reference) and the row of HyperShape that reproduces it, the design with projection, then the six methods with their reference (density SiMPL, P0)](assets/benchmarks/heat_vtp.svg)

The formulation of the driver is reproduced: J −0.0002 % after 491 iterations against 490 (the history of HyperShape
is shifted by one, as with top88), 0.04 % of the cells in a different phase; the state agrees to 11 digits. **The
problem has many local minima, and the methods land in different trees.** OC, in HyperShape and in the driver alike,
ends in a tree confined to the lower half of the square (+35 % to +41 % in `J_bin`); density SiMPL finds a better
one (22 % better than the OC of the reference formulation in `J_bin`, a fact checked by the script); the
reaction–diffusion density finds a slightly better one still (−3.7 %), and the projection the sharpest (−9.2 %). The
level set, started from solid, only removes material: it grows five to nine needles without side branches (+14 % on
100 × 100, +44 % on 200 × 200) and its needles lose at the 0/1 reading (its own J, 2.547, is below the `J_bin` of
SiMPL). That trees are not the optimum of this problem is the point of Yan, Wang and Sigmund (2018, *On the non-optimality
of tree structures for heat conduction*, Int. J. Heat Mass Transf. 122:660–680); here the rule
between methods is kept for the rows that reach the same tree, and the spread of the others is the result. Mesh study
(density SiMPL P0, every design read as 0/1 keeping the volume and evaluated on 400 × 400; informative):

| method | mesh | J | J_bin (own mesh) | J_bin on 400 × 400 | vs 400 × 400 (on it) | cells changing phase | perimeter | iterations |
|---|---|---|---|---|---|---|---|---|
| density SiMPL, P0 | 100 × 100 | 2.70264 | 2.41349 | 2.45431 | +12.45 % | 7.86 % | 9.46 | 72 (converged) |
| density SiMPL, P0 | 200 × 200 | 2.55473 | 2.21699 | 2.2321 | +2.27 % | 3.86 % | 10.32 | 90 (converged) |
| density SiMPL, P0 | 400 × 400 | 2.5464 | 2.18248 | 2.18248 | +0.00 % | 0.00 % | 10.73 | 88 (converged) |

The tree gains branches as the mesh resolves them (on 100 × 100 `rmin` is two cells): `J_bin` on 400 × 400 drops by
12 % from the design of 100 × 100 and by 2.3 % from that of 200 × 200, so the 1 % rule of the mesh study does not hold
and is not required. The relation between the methods does not change with the mesh: the reaction–diffusion density
is 3.7 % below density SiMPL on 100², 200² and 400² (measured in the design study of the case).

The fixed report table (the first row is the driver; the rows of the mesh study are compared with the design on
400 × 400 on its own mesh):

Apple M5 Max, 4 threads, Julia 1.13.0 · commit da1678b+dirty · 2026-11-30 16:08.

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| volume-to-point 100×100 | reference driver in Octave 9.1 (data/vtp): P0, cell mean, OC move 0.2, change ≤ 0.01 | 3.26042 | 3.10695 | – | – | 0.2000 | 0.2000 | 0.121 | 7.46 | 0 | 490 | – | – | – |
| volume-to-point 100×100 | P0, cell mean, OC as top88 (against the driver: J, 1 %) | 3.26042 | 3.10693 | 3.26042 | -0.00 % (J) | 0.2000 | 0.2000 | 0.121 | 7.5 | 0 | 491 (converged, change_tol) | 492/0/983/0 | 13.2 | 0.0268 |
| volume-to-point 100×100 | density OC, P0 (informative) | 3.47243 | 3.39223 | 2.41349 | +40.55 % (J_bin) | 0.2000 | 0.2000 | 0.116 | 7.1 | 0 | 119 (converged, objective_range) | 120/0/239/0 | 3.6 | 0.0298 |
| volume-to-point 100×100 | density OC, P1 (informative) | 3.34269 | 3.26747 | 2.41349 | +35.38 % (J_bin) | 0.2000 | 0.2000 | 0.120 | 6.98 | 0 | 226 (converged, objective_range) | 227/0/453/0 | 5.7 | 0.0253 |
| volume-to-point 100×100 | density SiMPL, P0 (reference between methods) | 2.70264 | 2.41349 | 2.41349 | +0.00 % (J_bin) | 0.2000 | 0.2000 | 0.148 | 9.46 | 0 | 72 (converged, objective_range) | 78/0/150/0 | 1.8 | 0.0229 |
| volume-to-point 100×100 | density SiMPL, P1 | 2.66183 | 2.40572 | 2.41349 | -0.32 % (J_bin) | 0.2000 | 0.2000 | 0.145 | 8.5 | 0 | 80 (converged, objective_range) | 89/0/169/0 | 2.5 | 0.0281 |
| volume-to-point 100×100 | reaction–diffusion level set, Ersatz(), Δt = 0.1 (informative) | 2.54728 | 2.76084 | 2.41349 | +14.39 % (J_bin) | 0.2000 | 0.2000 | 0.039 | 6.52 | 0 | 75 (converged, all) | 76/0/0/75 | 2.1 | 0.0279 |
| volume-to-point 100×100 | reaction–diffusion density, Δt = 0.1 | 2.43797 | 2.32543 | 2.41349 | -3.65 % (J_bin) | 0.2001 | 0.2000 | 0.103 | 8.6 | 0 | 112 (converged, all) | 113/0/0/112 | 2.6 | 0.0232 |
| volume-to-point 100×100 | density SiMPL, P0, TanhProjection β = 1 → 16 every 40 iterations (informative) | 2.16119 | 2.19147 | 2.41349 | -9.20 % (J_bin) | 0.2000 | 0.2000 | 0.063 | 10.88 | 0 | 175 (converged, objective_range) | 199/0/850/0 | 6.6 | 0.0334 |
| volume-to-point 100×100 (mesh study) | density SiMPL, P0 | 2.70264 | 2.41349 | 2.18248 | +10.58 % (J_bin) | 0.2000 | 0.2000 | 0.148 | 9.46 | 0 | 72 (converged, objective_range) | 78/0/150/0 | 1.8 | 0.0229 |
| volume-to-point 200×200 (mesh study) | density SiMPL, P0 | 2.55473 | 2.21699 | 2.18248 | +1.58 % (J_bin) | 0.2000 | 0.2000 | 0.142 | 10.32 | 0 | 90 (converged, objective_range) | 98/0/188/0 | 8.1 | 0.083 |
| volume-to-point 400×400 (mesh study) | density SiMPL, P0 (finest: reference) | 2.5464 | 2.18248 | 2.18248 | +0.00 % (J_bin) | 0.2000 | 0.2000 | 0.143 | 10.73 | 0 | 88 (converged, objective_range) | 94/0/182/0 | 33.2 | 0.353 |
