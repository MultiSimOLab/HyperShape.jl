# Reference of the volume-to-point heat conduction problem

Used by `validation/heat_vtp.jl` and `test/Validation`. The files were produced with GNU Octave 9.1.0 (2026-11-29) by
a reference driver written for this bank (code of HyperShape's validation, MIT licence; it is not `toph.m` of Bendsøe
and Sigmund and shares no line with it). The driver is not kept in the repository: it is described below in enough
detail to write it again.

**Problem.** The unit square, n × n bilinear (Q1) elements (h = 1/n); a uniform heat generation q = 1 (total 1) with
its consistent load (h²/4 on each node of each element); T = 0 on the nodes of the bottom side with |x − ½| ≤ 0.05
(the sink, width 0.1), the rest of the boundary insulated; one density ρₑ per element, the conductivity
kₑ = k0 + (1 − k0) xPhysₑ³ with k0 = 1e-2; volume fraction 0.2; J = Fᵀ T, the thermal compliance (with q = 1 on the
unit square, the mean temperature). This is `heat_geometry(:heat_vtp)` of `validation/common/problems.jl`.

**Algorithm.**
- Element matrices: conduction `KE = [4 −1 −2 −1; −1 4 −1 −2; −2 −1 4 −1; −1 −2 −1 4]/6` (∫∇Nₐ·∇N_b on a square of
  any size, nodes counter-clockwise from the bottom-left one), mass `ME = h² [4 2 1 2; 2 4 2 1; 1 2 4 2; 2 1 2 4]/36`.
- Filter: the Helmholtz (PDE) filter of section 4.2 of top88 with `r = rmin/(2√3)` (rmin in domain units): with
  `KF = Σₑ (r² KE + ME)` (nodal, Cholesky factor) and `TF` the nodal integrals ∫Nₐ over each element (h²/4),
  `filt(v) = TFᵀ KF⁻¹ TF v / h²`, so that `xPhys = filt(x)` is the element mean of the filtered field. The
  sensitivities are filtered with the same operator (it is symmetric).
- Start `x = 0.2` everywhere, `xPhys = filt(x)`. At each iteration: assemble `K` with `kₑ`, solve for T with the sink
  nodes fixed, `J = Fᵀ T`; `dc = filt(−3 (1 − k0) xPhys² ⊙ cₑ)` with `cₑ = Tₑᵀ KE Tₑ`, `dv = filt(1)`; OC update
  `xnew = max(0, max(x − 0.2, min(1, min(x + 0.2, x ⊙ √(−dc ./ dv / λ)))))` with λ found by bisection on
  [0, 1e9] until `(l2 − l1)/(l1 + l2) ≤ 1e-3`, the volume of `filt(xnew)` against 0.2 n²; `change = max|xnew − x|`;
  stop when `change ≤ 0.01` (or at 2000 iterations).
- Written after the loop: the history and the final `xPhys`.

Runs (Octave 9.1, `octave-cli`; signature `vtp_ref(n, volfrac, p, rmin, kmin, w, maxit, tag)`):

| file prefix | call | iterations | J before the last update (last line of the history) | J of the final design |
|---|---|---|---|---|
| `vtp_100x100` | `vtp_ref(100, 0.2, 3, 0.02, 1e-2, 0.1, 2000, ·)` | 490 | 3.2604441403 | 3.2604216988 |
| `vtp_40x40` | `vtp_ref(40, 0.2, 3, 0.05, 1e-2, 0.1, 2000, ·)` | 232 | 3.6578555701 | 3.6577841351 |

The J of the final design is the one the driver printed (kept in `VTP_REFERENCE`, `validation/common/problems.jl`);
evaluated by `build_heat(…; cellmean = true).jdens` (Gridap, the same elements) it agrees to 6e-12 (checked to 1e-9 by
`heat_vtp.jl` and the tests). The 100 × 100 run takes 43 s in Octave, the 40 × 40 run 1.8 s (Apple M5 Max).

Files:

- `vtp_<n>x<n>_hist.csv`: `it, J, vol, change` at each iteration, 17 significant digits: J of the physical design
  before the update of iteration `it`, its volume fraction and the change of the update.
- `vtp_<n>x<n>_xPhys.csv`: the final physical design `xPhys`, one value per line, element (i, j) with i along x
  (fastest) and j along y upwards: Gridap's order of the cells of `CartesianDiscreteModel`.
