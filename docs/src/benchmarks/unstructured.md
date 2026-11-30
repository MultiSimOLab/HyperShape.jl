# Unstructured meshes

The MBB beam of the [mesh study](mesh_study.md) on unstructured triangles: the same problem, lengths and methods,
only the mesh changes. The rows of the fixed table are described on the [Benchmarks](../benchmarks.md) page
(`LUSolver`, backend `:compiled`). `validation/mbb_unstructured.jl`.

The mesh is generated in the script with the API of Gmsh (GridapGmsh): the half MBB beam (0, 3) × (0, 1) with
vertices at the ends of the load and of the roller, Delaunay triangles (`Mesh.Algorithm = 5`) of size
a₀ = h √(2/√3) with h = 3/120, which gives equilateral triangles the node density of 120 × 40. The default algorithm of
Gmsh (frontal-Delaunay) gives in a rectangle an almost perfect lattice of equilateral triangles (edges along 0°, 60°
and 120°), a structured mesh in disguise; Delaunay gives edges in every direction. The script stops if the mesh does
not have the documented 5659 vertices and 11016 triangles (gmsh\_jll 4.15.4 of the Manifest). h/2 and h/4 are its
uniform red refinements (`Gridap.Adaptivity.refine`, each triangle into four: 44064 and 176256 triangles), so the
meshes are nested and a design is prolonged exactly to h/4, as on the Cartesian meshes. The problem: density SiMPL
(P0) and the reaction–diffusion level set (`Ersatz()`), `rmin = 0.06`, `τ = 2e-4`, Emin = 1e-3, volume 0.5, the
default stop; the Cartesian runs of the same levels (120 × 40, 240 × 80, 480 × 160) are the references.

The measures of the bank are weighted by the cell areas on these meshes (`MeshCells` in `validation/common`):
a design is read as 0/1 keeping the area of the solid (`volume_threshold(χ, vf, area)`), the holes are counted by
their area (at least π(rmin/2)²), the perimeter is the length of the edges between solid and void (on triangles a
zigzag: not comparable with the staircase of the Cartesian meshes). Designs of different meshes are compared on a
common Cartesian mesh, 480 × 160: `rasterize` gives each of its cells the value of the triangle that contains its
centre (the cell means; the Cartesian designs are prolonged), and the design is read there as 0/1 keeping the volume.

Checks of the script:
1. the rule of the mesh study between h/2 and h/4 on the triangles (on h/4, nested): its outcome per method is a
   documented result, and the script fails only if it changes;
2. against the Cartesian run of the same level on 480 × 160: on h/2 and h/4 `J_bin` within 1 %, the same holes and the
   iterations within ± 25 %; on h, where rmin is 2.4 cells, `J_bin` within 5 % (the rule between discretisations of
   the bank), holes and iterations informative;
3. every run converged, with the volume 0.5 ± 1e-3.

| method | mesh | vertices | cells | J | J_bin (own mesh) | J_bin on h/4 | vs h/4 (on h/4) | area changing phase on h/4 | J_bin on 480 × 160 | vs Cartesian (on 480 × 160) | holes (own mesh) | holes on 480 × 160 | perimeter | iterations | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| density SiMPL, P0 | Cartesian 120 × 40 (reference) | 4961 | 4800 | 185.607 | 167.586 | 171.021 | +2.99 % | 5.09 % | 171.021 | +0.00 % | 3 | 3 | 13.08 | 37 | 1.1 |
| density SiMPL, P0 | triangles, level 1 | 5659 | 11016 | 183.821 | 165.473 | 169.474 | +2.17 % | 4.88 % | 170.132 | -0.52 % | 3 | 3 | 12.67 | 43 | 1.4 |
| density SiMPL, P0 | Cartesian 240 × 80 (reference) | 19521 | 19200 | 185.212 | 166.186 | 167.398 | +0.81 % | 1.88 % | 167.398 | +0.00 % | 4 | 4 | 14.74 | 43 | 4.4 |
| density SiMPL, P0 | triangles, level 2 | 22333 | 44064 | 184.999 | 165.87 | 167.247 | +0.83 % | 2.46 % | 167.895 | +0.30 % | 4 | 4 | 14.38 | 40 | 5.3 |
| density SiMPL, P0 | Cartesian 480 × 160 (reference) | 77441 | 76800 | 185.444 | 166.054 | 166.054 | +0.00 % | 0.00 % | 166.054 | +0.00 % | 5 | 5 | 15.06 | 47 | 19.8 |
| density SiMPL, P0 | triangles, level 3 | 88729 | 176256 | 185.236 | 165.871 | 165.871 | +0.00 % | 0.00 % | 166.649 | +0.36 % | 5 | 5 | 15.09 | 42 | 24.6 |
| reaction–diffusion level set, Ersatz() | Cartesian 120 × 40 (reference) | 4961 | 4800 | 161.394 | 166.523 | 172.373 | +6.53 % | 16.03 % | 172.373 | +0.00 % | 5 | 5 | 15.48 | 74 | 2.1 |
| reaction–diffusion level set, Ersatz() | triangles, level 1 | 5659 | 11016 | 161.815 | 163.25 | 168.532 | +4.55 % | 14.38 % | 168.829 | -2.06 % | 4 | 4 | 15.1 | 134 | 4.7 |
| reaction–diffusion level set, Ersatz() | Cartesian 240 × 80 (reference) | 19521 | 19200 | 160.35 | 162.42 | 164.202 | +1.48 % | 5.76 % | 164.202 | +0.00 % | 7 | 7 | 17.68 | 67 | 6.7 |
| reaction–diffusion level set, Ersatz() | triangles, level 2 | 22333 | 44064 | 160.03 | 161.117 | 163.181 | +1.23 % | 3.60 % | 164.129 | -0.04 % | 7 | 7 | 18.85 | 71 | 9.8 |
| reaction–diffusion level set, Ersatz() | Cartesian 480 × 160 (reference) | 77441 | 76800 | 160.934 | 161.804 | 161.804 | +0.00 % | 0.00 % | 161.804 | +0.00 % | 7 | 7 | 17.71 | 69 | 28.8 |
| reaction–diffusion level set, Ersatz() | triangles, level 3 | 88729 | 176256 | 160.758 | 161.202 | 161.202 | +0.00 % | 0.00 % | 162.453 | +0.40 % | 7 | 7 | 19.35 | 73 | 45.4 |

- density SiMPL, P0, level 1 (120 × 40): triangles against the Cartesian run on 480 × 160: J_bin -0.52 % (≤ 5 %: yes), holes 3 / 3 (informative on h), iterations 43 / 37, +16.2 % (informative on h)
- density SiMPL, P0, level 2 (240 × 80): triangles against the Cartesian run on 480 × 160: J_bin +0.30 % (≤ 1 %: yes), holes 4 / 4 (same: yes), iterations 40 / 43, -7.0 % (± 25 %: yes)
- density SiMPL, P0, level 3 (480 × 160): triangles against the Cartesian run on 480 × 160: J_bin +0.36 % (≤ 1 %: yes), holes 5 / 5 (same: yes), iterations 42 / 47, -10.6 % (± 25 %: yes)
- density SiMPL, P0, triangles: h/2 against h/4 on h/4: J_bin +0.83 % (≤ 1 %: yes), holes 4 / 5 (same: no), iterations 40 / 42, -4.8 % (± 25 %: yes), 2.46 % of the area changes: rule not met (as documented)
- reaction–diffusion level set, Ersatz(), level 1 (120 × 40): triangles against the Cartesian run on 480 × 160: J_bin -2.06 % (≤ 5 %: yes), holes 4 / 5 (informative on h), iterations 134 / 74, +81.1 % (informative on h)
- reaction–diffusion level set, Ersatz(), level 2 (240 × 80): triangles against the Cartesian run on 480 × 160: J_bin -0.04 % (≤ 1 %: yes), holes 7 / 7 (same: yes), iterations 71 / 67, +6.0 % (± 25 %: yes)
- reaction–diffusion level set, Ersatz(), level 3 (480 × 160): triangles against the Cartesian run on 480 × 160: J_bin +0.40 % (≤ 1 %: yes), holes 7 / 7 (same: yes), iterations 73 / 69, +5.8 % (± 25 %: yes)
- reaction–diffusion level set, Ersatz(), triangles: h/2 against h/4 on h/4: J_bin +1.23 % (≤ 1 %: no), holes 7 / 7 (same: yes), iterations 71 / 73, -2.7 % (± 25 %: yes), 3.60 % of the area changes: rule not met (as documented)

![MBB beam: for each method, the Cartesian reference and the triangles; columns h, h/2 and h/4](../assets/benchmarks/mbb_unstructured.svg)

![The meshes near the load: the Cartesian reference 120 × 40, the Delaunay mesh of Gmsh and its red refinement](../assets/benchmarks/mbb_unstructured_mesh.svg)

**The designs are those of the Cartesian meshes.** On h/2 and h/4 both methods give on triangles the members and
holes of the Cartesian run of the same level, with `J_bin` on the common mesh within 0.4 % of it (density SiMPL +0.30 %
and +0.36 %, the level set −0.04 % and +0.40 %) and the same iterations within a few (40 and 42 against 43 and 47;
71 and 73 against 67 and 69). On its own mesh `J_bin` of the triangles is 0.1–2.0 % lower than the Cartesian one with
a similar number of vertices (the column vs ref of the fixed table; the most on h): linear triangles are stiffer than
bilinear quadrilaterals, a difference of the discretisation of the state and not of the design, which disappears on the common
mesh. **On h the level set gives another design**: `J_bin` −2.06 % on the common mesh, 4 holes against 5, and 134
iterations against 74: around iteration 78 it breaks the thin diagonal bar on the left (J jumps from about 159.5 to
164–167, history of `design/probe/hist_D0_ls.txt` in the work folder of this benchmark, the same mesh, run of
2026-11-29) and settles again at 161.8. Density SiMPL on h stays within 0.52 % with the same 3 holes.

**Dependence on the mesh, the same as on Cartesian meshes.** Between h/2 and h/4, on h/4: density SiMPL +0.83 %
(Cartesian +0.81 %) and again 4 holes against 5 (the small hole under the load), the level set +1.23 % (Cartesian
+1.48 %), with 3.6 % of the area changing phase (5.8 %). Both outcomes are those of the Cartesian mesh study.

**The verdict of the level set against 1 % depends on the family of meshes.** Nested families give +1.2–1.5 % between
h/2 and h/4 (Cartesian +1.48 %; Delaunay with red refinement +1.23 %, this page; frontal-Delaunay with red refinement
+1.07 %), but meshes of Gmsh generated anew at each size (a₀/2, a₀/4, not nested; compared by sampling on 480 × 160)
give +0.90 %: the 1 % lies within the spread between meshes of the same size. The last two figures come from the probe
of the design of this benchmark (2026-11-29, Apple M5 Max, 4 threads, Julia 1.13; not run by the script). In that
probe, `simplexify(240 × 80)` (every diagonal in the same direction) was the only mesh that changed the topology of
the level set (5 holes instead of 7, 105 iterations instead of 67–71, 8.8 % of the area different from the Cartesian
design, against about 2 % for the meshes of Gmsh): the bias appears with a structured anisotropic mesh, not with the
unstructured ones.

The fixed report table (`J_bin` on the own mesh, the volume kept; vs ref: the triangles against the Cartesian run of
the same level, each on its own mesh):

Apple M5 Max, 4 threads, Julia 1.13.0 · commit c764297+dirty · 2026-11-30 21:01

| case | variant | J | J_bin | ref | vs ref | V | V_bin | grey | perimeter | holes | iterations | solves state/adjoint/filter/step | time (s) | time ÷ state solves (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBB 120×40 | density SiMPL, P0 (Cartesian reference) | 185.607 | 167.586 | – | – | 0.5000 | 0.5000 | 0.206 | 13.08 | 3 | 37 (converged, objective_range) | 42/0/79/0 | 1.1 | 0.0271 |
| MBB triangles, 11016 cells | density SiMPL, P0 | 183.821 | 165.473 | 167.586 | -1.26 % (J_bin) | 0.5000 | 0.5000 | 0.199 | 12.67 | 3 | 43 (converged, objective_range) | 47/0/90/0 | 1.4 | 0.0305 |
| MBB 240×80 | density SiMPL, P0 (Cartesian reference) | 185.212 | 166.186 | – | – | 0.5000 | 0.5000 | 0.207 | 14.74 | 4 | 43 (converged, objective_range) | 48/0/91/0 | 4.4 | 0.0914 |
| MBB triangles, 44064 cells | density SiMPL, P0 | 184.999 | 165.87 | 166.186 | -0.19 % (J_bin) | 0.5000 | 0.5000 | 0.205 | 14.38 | 4 | 40 (converged, objective_range) | 45/0/85/0 | 5.3 | 0.117 |
| MBB 480×160 | density SiMPL, P0 (Cartesian reference) | 185.444 | 166.054 | – | – | 0.5000 | 0.5000 | 0.206 | 15.06 | 5 | 47 (converged, objective_range) | 57/0/104/0 | 19.8 | 0.348 |
| MBB triangles, 176256 cells | density SiMPL, P0 | 185.236 | 165.871 | 166.054 | -0.11 % (J_bin) | 0.5000 | 0.5000 | 0.204 | 15.09 | 5 | 42 (converged, objective_range) | 48/0/90/0 | 24.6 | 0.513 |
| MBB 120×40 | reaction–diffusion level set, Ersatz() (Cartesian reference) | 161.394 | 166.523 | – | – | 0.5000 | 0.5000 | 0.070 | 15.48 | 5 | 74 (converged, all) | 75/0/0/74 | 2.1 | 0.0274 |
| MBB triangles, 11016 cells | reaction–diffusion level set, Ersatz() | 161.815 | 163.25 | 166.523 | -1.97 % (J_bin) | 0.5000 | 0.4999 | 0.046 | 15.1 | 4 | 134 (converged, all) | 135/0/0/134 | 4.7 | 0.035 |
| MBB 240×80 | reaction–diffusion level set, Ersatz() (Cartesian reference) | 160.35 | 162.42 | – | – | 0.5000 | 0.5000 | 0.040 | 17.68 | 7 | 67 (converged, all) | 68/0/0/67 | 6.7 | 0.0978 |
| MBB triangles, 44064 cells | reaction–diffusion level set, Ersatz() | 160.03 | 161.117 | 162.42 | -0.80 % (J_bin) | 0.5000 | 0.5000 | 0.028 | 18.85 | 7 | 71 (converged, all) | 72/0/0/71 | 9.8 | 0.136 |
| MBB 480×160 | reaction–diffusion level set, Ersatz() (Cartesian reference) | 160.934 | 161.804 | – | – | 0.5000 | 0.5000 | 0.020 | 17.71 | 7 | 69 (converged, all) | 70/0/0/69 | 28.8 | 0.411 |
| MBB triangles, 176256 cells | reaction–diffusion level set, Ersatz() | 160.758 | 161.202 | 161.804 | -0.37 % (J_bin) | 0.5000 | 0.5000 | 0.014 | 19.35 | 7 | 73 (converged, all) | 74/0/0/73 | 45.4 | 0.614 |
