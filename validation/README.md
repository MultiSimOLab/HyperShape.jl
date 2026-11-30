# Validation

Long validation cases of HyperShape, outside CI. The fast ones run in the test suite (`test/Validation`). Results and
discussion: the *Validation* page of the documentation.

```
julia --project=validation -e 'using Pkg; Pkg.instantiate()'
julia --project=validation -t 4 validation/mbb_top88.jl      # about 2 min
julia --project=validation -t 4 validation/cantilever3d.jl   # about 2 min
julia --project=validation -t 4 validation/mbb_simpl.jl      # about 9 min
julia --project=validation -t 4 validation/bridge_takezawa.jl # about 1.5 min
julia --project=validation -t 4 validation/mesh_double_well.jl # about 2 min
julia --project=validation -t 4 validation/otomori_levelset88.jl [outdir] # about 0.9 min, writes otomori_levelset88.svg
julia --project=validation -t 4 validation/mbb_methods.jl [outdir]  # about 3.0 min, writes mbb_methods.svg
julia --project=validation -t 4 validation/mbb_kim2020.jl [outdir]  # about 1.3 min, writes mbb_kim2020.svg
julia --project=validation -t 4 validation/mesh_study.jl [outdir]   # about 9 min, writes mesh_study_<problem>.svg
julia --project=validation -t 4 validation/mbb_unstructured.jl [outdir] # about 6.5 min, writes mbb_unstructured.svg, mbb_unstructured_mesh.svg
julia --project=validation -t 4 validation/inverter.jl [outdir]     # about 5 min, writes inverter.svg, inverter_mesh.svg
julia --project=validation -t 4 validation/heat_flux.jl [outdir]    # about 2.6 min, writes heat_flux.svg, heat_trident.svg
julia --project=validation -t 4 validation/heat_vtp.jl [outdir]     # about 4.3 min, writes heat_vtp.svg, heat_vtp_mesh.svg
julia --project=validation -t 4 validation/run_all.jl [case ...]   # all of the above, about 51 min
```

Every script also writes its rows of the fixed report table (`<case>.csv` and `<case>.md`) in `validation/results`
(or `ENV["HYPERSHAPE_RESULTS"]`; the folder is not versioned); `run_all.jl` runs each script in its own process and
joins the tables into `results/report.csv` and `results/report.md`. Each script checks the rule of its case and exits
with code 1 when it does not hold; `run_all.jl` then reports the case as failed and exits with code 1. The columns and the rule for comparing methods
are on the *Benchmarks* page of the documentation.

| File | Content |
|---|---|
| `common/common.jl` | includes the shared helpers below (scripts, not a library); also included by `test/Validation` and `test/ReactionDiffusion` |
| `common/problems.jl` | the problems: a `build_*` function builds each one with its evaluators (`cells()`, `jbin`, …) without optimising, `run_case(b, method)` optimises it. `build_mbb`/`mbb` (half MBB beam, top88 and SiMPL setups), `top88_reference` (reads `data/top88`), `vtp_reference` (reads `data/vtp`), `build_cantilever3d`/`cantilever3d`, `build_bridge`/`bridge` (Takezawa et al. 2010, double well), `build_cantilever_dw`/`cantilever_dw` (double well); `compliance_geometry`, `design_block` and `build_compliance` (the MBB beam, the cantilever and the half MBB beam of Kim et al. 2020 with physical parameters and a block of design variables: density, level set, reaction–diffusion density; on a Cartesian mesh or on a 2D model of any cells), `mechanism_geometry` and `build_mechanism` (compliant mechanisms with springs at the ports: the force inverter), `heat_geometry` and `build_heat` (heat conduction: H0 of GridapTopOpt, the trident H3, the volume-to-point problem), `BENCH_METHODS`, `bench_case` (the six methods of the bank on any of these problems) and `mesh_comparison` (designs of nested meshes on the finest one, Cartesian or refined by `Gridap.Adaptivity.refine`); `design_block` also takes `cellmean` and `projection` |
| `common/measures.jl` | cell means, `volume_threshold` (0/1 keeping the volume), `prolong`, `phase_change`, `min_hole_cells`, `MeshCells` and the same measures weighted by the cell areas on meshes that are not Cartesian, `rasterize` (a design of any mesh on a Cartesian grid), `binary_evaluator` (`J_bin`: the objective of the design read as 0/1 per cell; `objective` for a functional other than the compliance), `density_evaluator` (the objective of a design given by one density per cell), `binary_volume`, `grey`, `perimeter`, `interior_holes` |
| `common/report.jl` | the fixed report table: `report_row`, `reference_row`, `write_report` (CSV and Markdown) |
| `common/figure.jl` | `design_figure`: SVG of 0/1 designs beside their reference, with histories; `design_grid`: a grid of 0/1 designs (the reference first); `mirror_y`: a half-domain completed by symmetry; `mesh_figure`: the edges of triangle meshes in a window |
| `run_all.jl` | runs every case and joins the report tables |
| `mbb_top88.jl` | MBB 60×20 and 150×50 against top88 (Andreassen et al. 2011): Fig. 4 (PDE filter, published) and top88.m run in Octave with its density filter (`data/top88`: CSV and how to regenerate them; the code of top88 and the Octave driver are not included) |
| `mbb_simpl.jl` | MBB 768×256 against SiMPL (Kim, Lazarov, Surowiec, Keith, arXiv:2411.19421) |
| `cantilever3d.jl` | 3D cantilever 24×12×12: Taylor tests, symmetry, OC and SiMPL |
| `bridge_takezawa.jl` | bridge 200×100 with the double well against Takezawa, Nishiwaki and Kitamura (2010): J = 23.3 |
| `mesh_double_well.jl` | cantilever with the double well on 100×50, 200×100 and 400×200 with physical κ and T: mesh independence of J |
| `otomori_levelset88.jl` | cantilever 80×64 of levelset88 (Otomori et al. 2015) with the reaction–diffusion level set (`ReactionDiffusion`, `Ersatz()`, `phi_bc = :zero_boundary`) against the literal code run in Octave (`data/levelset88`): compliance, volume and design, table and SVG figure; a comparison, not a reproduction |
| `mbb_methods.jl` | MBB 240×80 with physical parameters and the six methods (density OC and density SiMPL with P0 and P1 designs, the reaction–diffusion level set, the reaction–diffusion density), changing only the design variables and the method: `J_bin` (0/1 keeping the volume) within 5 % of density SiMPL P0, a sanity check between uncalibrated regularisations; perimeter, holes and V_bin beside it |
| `mbb_kim2020.jl` | the first stage (loop 1) of the half MBB beam of Kim et al. (2020) with the reaction–diffusion density and `KIM2020`, 160×53 and 320×106, against their Table 4 (3.49e-5, 132 iterations, grey 18.68 %): J within 5 % |
| `mesh_study.jl` | MBB (120×40, 240×80, 480×160), cantilever (100×50, 200×100, 400×200) and heat H0 (100², 200², 400²) with physical lengths, density SiMPL P0 and the reaction–diffusion level set, every design evaluated on the common finest mesh: between h/2 and h/4 `J_bin` within 1 %, the same holes, iterations within ± 25 %; the outcome of each method is a documented result (the level set does not meet the 1 %), the script fails only if it changes |
| `mbb_unstructured.jl` | the MBB beam of the mesh study on unstructured triangles: a Delaunay mesh of Gmsh generated in the script (checked against its documented vertices and cells) with the node density of 120×40 and its red refinements h/2 and h/4, density SiMPL P0 and the reaction–diffusion level set, the Cartesian runs of the same levels as references: the rule of the mesh study between h/2 and h/4 (documented outcome), `J_bin` within 1 % of the Cartesian run of the same level on a common 480×160 mesh with the same holes, convergence and volume |
| `inverter.jl` | the force inverter 160×80 (springs 0.1 / 0.1, V = 0.3, rmin = 0.025): density SiMPL P0 (reference), SiMPL P1, the reaction–diffusion level set and density with Δt = 0.1, `J_bin` within 5 %; two informative rows of OC (move 0.1 fails, move 0.05 inverts); an informative mesh study 80×40, 160×80, 320×160 |
| `heat_flux.jl` | heat conduction with a flux on the boundary, the six methods with their defaults: H0 (GridapTopOpt) on 100×100 and the trident H3 on 200×200, `J_bin` within 5 % of density SiMPL P0 |
| `heat_vtp.jl` | volume-to-point heat conduction (Bejan 1997) on 100×100: P0 with the cell mean and OC as top88 against the reference driver in Octave (`data/vtp`, J within 1 %); density SiMPL P1 and the reaction–diffusion density within 5 % of density SiMPL P0; OC, the level set and SiMPL with projection informative; an informative mesh study 100², 200², 400² |

Each script prints its Markdown table with the machine, the threads and the Julia version, then the fixed report table.
