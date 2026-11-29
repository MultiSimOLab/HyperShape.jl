# The MBB beam changing only the design variables and the method: one problem with physical parameters (the half MBB
# beam (0, 3)×(0, 1) of compliance_geometry(:mbb): plane stress, E = 1, ν = 0.3, Emin = 1e-3, a total force (0, −1)
# spread over x ≤ 0.075 of the top, a roller on x ≥ 2.925 of the bottom, volume fraction 0.5; the Helmholtz filter
# radius rmin = 0.06 (domain units) and the dimensionless diffusion τ = 2e-4 (κ = τ|D| = 6e-4)) on the mesh 240 × 80,
# solved with the six methods of BENCH_METHODS (common/problems.jl): density OC and density SiMPL with P0 and P1
# designs, the reaction–diffusion level set (Ersatz()) and the reaction–diffusion density. Everything else is the same
# in the six runs (geometry, loads, mesh, volume, lengths, default stops).
#
# The objective that each method optimises is not comparable (grey material of SIMP, cut cells of Ersatz()), so the
# methods are compared on J_bin, the same problem evaluated with the design read as 0/1 per cell (E = Emin + (1 −
# Emin) χ), keeping the target volume (volume_threshold: the half of the cells with the largest cell means is solid; the
# threshold ½ gives each method a different volume). The rule between methods: J_bin within 5 % of the reference, the
# run of density SiMPL with a P0 design (the method with a published reference reproduced in the bank, mbb_simpl.jl; a
# run, not a median, so that adding a method does not move it). The rule is a sanity check, not a comparison of
# optima: the methods have different regularisations that are not calibrated against each other (the filter radius
# rmin of the density methods, the diffusion τ of reaction–diffusion), so they do not solve the same regularised
# problem; the level set with τ = 2e-4 is allowed more perimeter and ends with more members. The tables give, beside J
# and J_bin, the perimeter, the holes of at least π(rmin/2)² and V_bin, the solid fraction with the threshold ½.
# Checks: the rule, every run converged with its default stop, volume 0.5 ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/mbb_methods.jl [output directory]
# Writes the fixed report table mbb_methods.csv/.md, the short table mbb_methods_summary.md and the figure
# mbb_methods.svg (the six designs, the reference first) in the output directory (default validation/results or
# ENV["HYPERSHAPE_RESULTS"]). Exits with code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const NX, NY, TAU, RMIN, EMIN, VF = 240, 80, 2e-4, 0.06, 1e-3, 0.5
const MIN_AREA = π * (RMIN / 2)^2                      # the smallest hole counted, in domain units
const REFERENCE = "density SiMPL, P0"
println("MBB beam with every method, $(NX) × $(NY), rmin = $RMIN, τ = $TAU · ", machine(), "\n")

# compile every method: a whole run with the default stop on a small mesh (the times exclude the compilation)
for entry in BENCH_METHODS
  b = bench_case(:mbb, entry; nx = 40, ny = 10, rmin = RMIN, Emin = EMIN)
  c = run_case(b, entry[3](b, TAU); maxiter = 400)
  c.jbin(volume_threshold(c.cells, VF))
end

runs = map(BENCH_METHODS) do entry
  b = bench_case(:mbb, entry; nx = NX, ny = NY, rmin = RMIN, Emin = EMIN)
  (entry[1], run_case(b, entry[3](b, TAU); maxiter = 400))
end
k0 = findfirst(r -> r[1] == REFERENCE, runs)
c0 = runs[k0][2]
ref = c0.jbin(volume_threshold(c0.cells, VF))
case = "MBB $(NX)×$(NY)"
mc = min_hole_cells(MIN_AREA, c0.hcell)
rows = [report_row(case, name * (name == REFERENCE ? " (reference)" : ""), c; ref, basis = :J_bin, V = volume_fraction(c),
                   binary = volume_threshold(c.cells, VF), min_cells = mc) for (name, c) in runs]
vhalf = [binary_volume(c.cells) for (_, c) in runs]
summary = ["| variant | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |", "|---|---|---|---|---|---|---|---|"]
for (k, r) in enumerate(rows)
  line = @sprintf("| %s | %.6g | %.6g | %+.2f %% | %.4g | %d | %.4f | %d |", r.variant, r.J, r.J_bin, 100 * r.vs_ref,
                  r.perimeter, r.holes, vhalf[k], r.iterations)
  push!(summary, line)
end
println(join(summary, "\n"))
Jb = [r.J_bin for r in rows]
@printf("\nJ_bin (volume kept): reference (%s) %.6g; from %+.2f %% to %+.2f %% of it\n", REFERENCE, ref,
        100 * (minimum(Jb) / ref - 1), 100 * (maximum(Jb) / ref - 1))
println("(a sanity check between methods with different, uncalibrated regularisations: rmin of the filter against τ of ",
        "the diffusion; the perimeters differ)")
mkpath(OUTDIR)
write(joinpath(OUTDIR, "mbb_methods_summary.md"), join(summary, "\n") * "\n")
write_report("mbb_methods", rows; title = "MBB beam $(NX) × $(NY): one problem, every method", dir = OUTDIR)

# the figure: the six designs read as 0/1 keeping the volume, the reference first
order = [k0; setdiff(eachindex(runs), k0)]
fig = joinpath(OUTDIR, "mbb_methods.svg")
design_grid(fig; ncol = 2, designs = [begin
    name, c = runs[k]
    r = rows[k]
    (reshape(volume_threshold(c.cells, VF), NX, NY), (name * (k == k0 ? " (reference)" : ""),
     @sprintf("J = %.2f, J_bin = %.2f (%+.2f %%), perimeter %.2f, %d holes, V_bin(½) = %.3f, %d it.", r.J, r.J_bin,
              100 * r.vs_ref, r.perimeter, r.holes, vhalf[k], r.iterations)), 2)
  end for k in order],
  note = "MBB $(NX)×$(NY), rmin = $RMIN, τ = $TAU (not calibrated against each other), Emin = $EMIN; designs read as 0/1 keeping the volume 0.5; J_bin relative to the reference")
println("figure: ", fig)
finish(all(r -> abs(r.vs_ref) <= 0.05 && r.status === :converged && abs(r.V - VF) <= 1e-3, rows),
       "J_bin within 5 % of density SiMPL P0 (a sanity check between methods); converged; volume 0.5 ± 1e-3")
