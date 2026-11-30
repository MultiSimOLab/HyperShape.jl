# Volume-to-point heat conduction (Bejan 1997), with every method and against a reference driver in Octave: the unit
# square generates heat uniformly (q = 1, total 1) and is insulated except for a short sink, T = 0 on y = 0 for
# |x − ½| ≤ 0.05 (heat_geometry(:heat_vtp) and build_heat, common/problems.jl); a fraction 0.2 of a good conductor
# (k = 1) is laid out in a poor one (k0 = 1e-2: a second material, contrast 100) to minimise the thermal compliance
# J = ∫ q T dΩ (with q = 1 on the unit square, the mean temperature); SIMP k = k0 + (1 − k0) ρ³ (densities),
# k0 + (1 − k0) χ (the level set); Helmholtz filter radius rmin = 0.02 (2 cells), dimensionless diffusion τ = 2e-4;
# mesh 100 × 100. The optimised layout is a tree; the contrast 100 and the volume 0.2 give a tree that the mesh
# resolves (with a contrast of 1e3 the branches were thinner than the mesh in the probes that chose the setup, outside
# the bank: see the Validation page).
#
# Rows:
# - the reference: the design of the reference driver in Octave (data/vtp: P0 elements, one density per cell, the cell
#   mean of the Helmholtz-filtered density as in top88, SIMP p = 3, OC with move 0.2, stop at max|Δx| ≤ 0.01), its J
#   evaluated here (the same finite elements: it is the J that the driver printed for that design, checked to 1e-9);
# - "P0, cell mean, OC as top88": HyperShape with the formulation of the driver (CellMean(dΩ) ∘ HelmholtzFilter,
#   OC(adapt = nothing), StopCriteria(change_tol = 0.01)): J within 1 % of the reference (the rule against another
#   code with the same discretisation and formulation), and the iterations within ± 10 %;
# - the six methods of BENCH_METHODS, the two of reaction–diffusion with Δt = 0.1 (with their default step neither
#   stops: the same setting as in the inverter); the reference between methods is density SiMPL P0. Rule (J_bin, the
#   design read as 0/1 keeping the volume, within 5 % of it) for density SiMPL P1 and the reaction–diffusion density;
#   the density OC rows and the reaction–diffusion level set are informative: the problem has many local minima (the
#   trees are not the optimum, Yan, Wang and Sigmund 2018), OC ends in a worse tree confined to the lower half (the
#   driver in Octave ends in the same one, cell by cell), and the level set, started from solid, only removes material
#   and grows needles without side branches;
# - density SiMPL P0 with a tanh projection whose β goes 1 → 16 (doubling every 40 iterations), informative: the
#   sharpest tree, how much is left to gain over the filter alone.
# A documented fact, checked: density SiMPL P0 is better than the OC of the reference formulation by more than 10 %
# in J_bin. A mesh study (100², 200², 400², density SiMPL P0; every design read as 0/1 keeping the volume and evaluated
# on 400 × 400) is reported for information, without a rule: the tree gains branches as the mesh resolves them.
#
# Run: julia --project=validation -t 4 validation/heat_vtp.jl [output directory]
# Writes the fixed report table heat_vtp.csv/.md, the short tables heat_vtp_summary.md and the figures heat_vtp.svg
# (the design of the driver in Octave and the row that reproduces it first, then the methods with their reference) and
# heat_vtp_mesh.svg in the output directory (default validation/results or ENV["HYPERSHAPE_RESULTS"]). Exits with
# code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const N, TAU, RMIN, VF, DT = 100, 2e-4, 0.02, 0.2, 0.1      # VF: the volume fraction of heat_geometry(:heat_vtp)
const MIN_AREA = π * (RMIN / 2)^2
const REFERENCE = "density SiMPL, P0"
const VTP_METHODS = (
  (bench_method("density OC, P0")..., :informative),
  (bench_method("density OC, P1")..., :informative),
  (bench_method("density SiMPL, P0")..., :rule),
  (bench_method("density SiMPL, P1")..., :rule),
  ("reaction–diffusion level set, Ersatz(), Δt = 0.1", (; design = :levelset), (b, τ) -> ReactionDiffusion(; τ, Δt = DT), :informative),
  ("reaction–diffusion density, Δt = 0.1", (; design = :rd_density), (b, τ) -> ReactionDiffusion(; τ, Δt = DT), :rule))
const AS_REF = "P0, cell mean, OC as top88"
const PROJ = "density SiMPL, P0, TanhProjection β = 1 → 16 every 40 iterations"
const MESHES = (100, 200, 400)
println("Volume-to-point heat conduction, $(N) × $(N), k0 = 1e-2, V = $VF, rmin = $RMIN, τ = $TAU · ", machine(), "\n")

# the reference driver in Octave and the case built with its formulation
REF = vtp_reference(N)
reference_case(n; rmin) = build_heat(; problem = :heat_vtp, design = :density, nx = n, ny = n, rmin, cellmean = true)
as_ref_method() = DensityMethod(OC(adapt = nothing))
const AS_REF_STOP = StopCriteria(change_tol = 0.01)
projected(n) = (p = TanhProjection(β = 1.0, η = 0.5);
                (bench_case(:heat_vtp, bench_method("density SiMPL, P0"); nx = n, ny = n, rmin = RMIN, projection = p), p))
run_projected(n; maxiter = 600) = ((b, p) = projected(n);
  run_case(b, DensityMethod(SiMPL()); maxiter, continuation = Continuation(β = p => [1, 2, 4, 8, 16]; every = 40)))

# compile every row: runs on a small mesh (the times exclude the compilation)
for entry in VTP_METHODS
  b = bench_case(:heat_vtp, entry; nx = 20, ny = 20, rmin = 0.1)
  c = run_case(b, entry[3](b, TAU); maxiter = 30)
  c.jbin(volume_threshold(c.cells, VF))
end
let b = reference_case(20; rmin = 0.1)
  run_case(b, as_ref_method(); maxiter = 30, stop = AS_REF_STOP)
  b.jdens(b.cells())
end
run_projected(20; maxiter = 30)

case = "volume-to-point $(N)×$(N)"
bref = reference_case(N; rmin = REF.rmin)
Jref = bref.jdens(REF.xPhys)                          # the final design of the driver, evaluated here
Bref = volume_threshold(REF.xPhys, VF)
mc = min_hole_cells(MIN_AREA, bref.hcell)
@printf("reference driver (Octave): %d iterations, J of its final design %.10g here, %.10g printed by the driver (%.1e)\n",
        REF.iterations, Jref, REF.Jfinal, abs(Jref / REF.Jfinal - 1))
cr = run_case(bref, as_ref_method(); maxiter = 2000, stop = AS_REF_STOP)
runs = [(entry[1], entry[4], (b = bench_case(:heat_vtp, entry; nx = N, ny = N, rmin = RMIN); run_case(b, entry[3](b, TAU); maxiter = 600)))
        for entry in VTP_METHODS]
cproj = run_projected(N)
k0 = findfirst(r -> r[1] == REFERENCE, runs)
c0 = runs[k0][3]
ref = c0.jbin(volume_threshold(c0.cells, VF))

row_ref = reference_row(case, "reference driver in Octave 9.1 (data/vtp): P0, cell mean, OC move 0.2, change ≤ 0.01";
                        J = Jref, J_bin = bref.jbin(Bref), V = sum(REF.xPhys) / length(REF.xPhys), V_bin = binary_volume(Bref),
                        grey = grey(REF.xPhys), perimeter = perimeter(Bref, bref.n, bref.hcell),
                        holes = interior_holes(reshape(Bref, bref.n); min_cells = mc), iterations = REF.iterations)
row_as = report_row(case, AS_REF * " (against the driver: J, 1 %)", cr; ref = Jref, basis = :J, V = volume_fraction(cr),
                    binary = volume_threshold(cr.cells, VF), min_cells = mc)
rows_m = [report_row(case, name * (name == REFERENCE ? " (reference between methods)" : role === :informative ? " (informative)" : ""),
                     c; ref, basis = :J_bin, V = volume_fraction(c), binary = volume_threshold(c.cells, VF), min_cells = mc)
          for (name, role, c) in runs]
row_p = report_row(case, PROJ * " (informative)", cproj; ref, basis = :J_bin, V = volume_fraction(cproj),
                   binary = volume_threshold(cproj.cells, VF), min_cells = mc)
rows = Any[row_ref, row_as, rows_m..., row_p]
summary = ["| variant | role | J | J_bin | vs ref | perimeter | holes | grey | iterations |", "|---|---|---|---|---|---|---|---|---|"]
line(name, role, r) = @sprintf("| %s | %s | %.6g | %.6g | %s | %.4g | %d | %.3f | %s |", name, role, r.J, r.J_bin,
                               r.vs_ref === missing ? "–" : @sprintf("%+.2f %% (%s)", 100 * r.vs_ref, r.basis === :J ? "J" : "J_bin"),
                               r.perimeter, r.holes, r.grey, r.status === missing ? string(r.iterations) : "$(r.iterations) ($(r.status))")
push!(summary, line("reference driver in Octave", "reference of the implementation", row_ref))
push!(summary, line(AS_REF, "rule (1 % on J)", row_as))
for (k, r) in enumerate(rows_m)
  push!(summary, line(runs[k][1], k == k0 ? "reference between methods" : runs[k][2] === :rule ? "rule (5 %)" : "informative", r))
end
push!(summary, line(PROJ, "informative", row_p))
println(join(summary, "\n"))

# checks
ok = true
check(good, what) = (good || println("CHECK FAILED: ", what); global ok &= good)
check(abs(Jref / REF.Jfinal - 1) <= 1e-9, "the design of the driver evaluated here, $(Jref), against the J it printed $(REF.Jfinal)")
check(cr.result.status === :converged && abs(row_as.vs_ref) <= 0.01 && abs(cr.result.iterations / REF.iterations - 1) <= 0.1 &&
      abs(row_as.V - VF) <= 1e-3,
      "$AS_REF: J $(row_as.J) against $(Jref) ($(row_as.vs_ref)), $(cr.result.iterations) iterations against $(REF.iterations), $(cr.result.status), V $(row_as.V)")
@printf("%s against the driver: J %+.4f %%, %d iterations against %d, %.3f %% of the cells in another phase (both read keeping the volume)\n",
        AS_REF, 100 * row_as.vs_ref, cr.result.iterations, REF.iterations, 100 * phase_change(volume_threshold(cr.cells, VF), Bref))
for (k, r) in enumerate(rows_m)
  runs[k][2] === :rule || continue
  check(r.status === :converged && abs(r.V - VF) <= 1e-3 && abs(r.vs_ref) <= 0.05,
        "$(runs[k][1]): status $(r.status), V $(r.V), vs ref $(r.vs_ref)")
end
gain = rows_m[k0].J_bin / row_as.J_bin - 1
@printf("\ndensity SiMPL P0 against %s: J_bin %+.2f %% (the documented fact, better by more than 10 %%: %s)\n", AS_REF,
        100 * gain, gain < -0.1 ? "as documented" : "CHANGED: update the documentation")
ok &= gain < -0.1

# the mesh study (informative): density SiMPL P0 on 100², 200², 400², evaluated on 400²
entry = bench_method("density SiMPL, P0")
cs = [n == N ? c0 : (b = bench_case(:heat_vtp, entry; nx = n, ny = n, rmin = RMIN); run_case(b, entry[3](b, TAU); maxiter = 600))
      for n in MESHES]
cmp = mesh_comparison(cs, VF; min_area = MIN_AREA)
Jf = cmp[end].J_fine
msummary = ["| method | mesh | J | J_bin (own mesh) | J_bin on 400 × 400 | vs 400 × 400 (on it) | cells changing phase | perimeter | iterations |",
            "|---|---|---|---|---|---|---|---|---|"]
mdesigns = []
for (k, (c, m)) in enumerate(zip(cs, cmp))
  r = report_row("volume-to-point $(c.n[1])×$(c.n[2]) (mesh study)", REFERENCE * (k == length(cs) ? " (finest: reference)" : ""), c;
                 ref = cmp[end].J_own, basis = :J_bin, V = volume_fraction(c), binary = vec(m.B),
                 min_cells = min_hole_cells(MIN_AREA, c.hcell))
  push!(rows, r)
  push!(msummary, @sprintf("| %s | %d × %d | %.6g | %.6g | %.6g | %+.2f %% | %.2f %% | %.4g | %d (%s) |", REFERENCE, c.n...,
                           r.J, m.J_own, m.J_fine, 100 * (m.J_fine / Jf - 1), 100 * m.phase_change, r.perimeter,
                           r.iterations, r.status))
  push!(mdesigns, (m.B, ("$(REFERENCE), $(c.n[1]) × $(c.n[2])" * (k == length(cs) ? " (reference)" : ""),
                   @sprintf("J_bin on 400 × 400 = %.4f (%+.2f %%), %.1f %% cells change, %d it.", m.J_fine,
                            100 * (m.J_fine / Jf - 1), 100 * m.phase_change, r.iterations)), 300 / c.n[1]))
end
println("\nMesh study (informative, no rule):\n", join(msummary, "\n"))
mkpath(OUTDIR)
write(joinpath(OUTDIR, "heat_vtp_summary.md"), join(summary, "\n") * "\n\nMesh study (informative):\n\n" * join(msummary, "\n") * "\n")
write_report("heat_vtp", rows; title = "Volume-to-point heat conduction $(N) × $(N): the reference driver and every method", dir = OUTDIR)

# the figures: the design of the driver and the row that reproduces it, then the methods (their reference first)
fig = joinpath(OUTDIR, "heat_vtp.svg")
dsg(B, t1, t2) = (reshape(B, N, N), (t1, t2), 3)
order = [k0; setdiff(eachindex(runs), k0)]
design_grid(fig; ncol = 3, gap = 50, designs = [
    dsg(Bref, "reference driver in Octave (reference)", @sprintf("J = %.4f, J_bin = %.4f, %d it.", Jref, row_ref.J_bin, REF.iterations)),
    dsg(volume_threshold(cr.cells, VF), AS_REF, @sprintf("J = %.4f (%+.3f %%), J_bin = %.4f, %d it.", row_as.J, 100 * row_as.vs_ref,
                                                         row_as.J_bin, row_as.iterations)),
    [dsg(volume_threshold(runs[k][3].cells, VF), runs[k][1] * (k == k0 ? " (reference between methods)" :
                                                              runs[k][2] === :informative ? " (informative)" : ""),
         @sprintf("J = %.4f, J_bin = %.4f (%+.2f %%), %d it.", rows_m[k].J, rows_m[k].J_bin, 100 * rows_m[k].vs_ref, rows_m[k].iterations))
     for k in order]...,
    dsg(volume_threshold(cproj.cells, VF), "density SiMPL, P0, projection β = 1 → 16 (informative)",
        @sprintf("J = %.4f, J_bin = %.4f (%+.2f %%), %d it.", row_p.J, row_p.J_bin, 100 * row_p.vs_ref, row_p.iterations))],
  note = ["Volume-to-point $(N)×$(N), k0 = 1e-2, V = $VF, rmin = $RMIN, τ = $TAU, Δt = $DT for reaction–diffusion; designs read as 0/1 keeping the volume;",
          "first: the driver in Octave (the reference of the implementation) and the row that reproduces it (J against the driver);",
          "then J_bin relative to the reference between methods (density SiMPL, P0)"])
fig2 = joinpath(OUTDIR, "heat_vtp_mesh.svg")
design_grid(fig2; designs = mdesigns, ncol = length(MESHES), gap = 50,
            note = ["Volume-to-point, density SiMPL P0 on 100², 200² and 400², the same physical parameters; informative;",
                    "J_bin of each design on 400² relative to the design on 400² (the reference)"])
println("figures: ", fig, ", ", fig2)
finish(ok, "$AS_REF within 1 % of the driver in Octave (J) and its iterations ± 10 %; density SiMPL P1 and the reaction–diffusion density within 5 % of density SiMPL P0 (J_bin), converged, volume 0.2 ± 1e-3; SiMPL P0 better than the OC of the reference formulation by more than 10 %")
