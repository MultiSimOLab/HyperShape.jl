# The MBB beam changing only the design variables and the method: one problem with physical parameters (the half MBB
# beam (0, 3)×(0, 1) of compliance_geometry(:mbb): plane stress, E = 1, ν = 0.3, Emin = 1e-3, a total force (0, −1)
# spread over x ≤ 0.075 of the top, a roller on x ≥ 2.925 of the bottom, volume fraction 0.5; the Helmholtz filter
# radius rmin = 0.06 and the diffusion τ = 2e-4 in domain units) on the mesh 240 × 80, solved with the six methods of
# BENCH_METHODS (common/problems.jl): density OC and density SiMPL with P0 and P1 designs, the reaction–diffusion
# level set (Ersatz()) and the reaction–diffusion density. Everything else is the same in the six runs (geometry,
# loads, mesh, volume, lengths, default stops).
#
# The objective that each method optimises is not comparable (grey material of SIMP, cut cells of Ersatz()), so the
# methods are compared on J_bin, the same problem evaluated with the design read as 0/1 per cell (E = Emin + (1 −
# Emin) χ). The rule between methods: J_bin within 5 % of the reference, the run of density SiMPL with a P0 design
# (the method with a published reference reproduced in the bank, mbb_simpl.jl; a run, not a median, so that adding a
# method does not move it). The rule is a sanity check, not a comparison of optima: the methods have different
# regularisations that are not calibrated against each other (the filter radius rmin of the density methods, the
# diffusion τ of reaction–diffusion), so they do not solve the same regularised problem; the level set with τ = 2e-4
# is allowed more perimeter and ends with more members. The perimeter of each 0/1 design is printed beside J and
# J_bin. Checks: the rule, every run converged with its default stop, volume 0.5 ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/mbb_methods.jl [output directory]
# Writes the fixed report table mbb_methods.csv/.md and the figure mbb_methods.svg (the six designs, the reference
# first) in the output directory (default validation/results or ENV["HYPERSHAPE_RESULTS"]). Exits with code 1 if a
# check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const NX, NY, TAU, RMIN, EMIN = 240, 80, 2e-4, 0.06, 1e-3
const REFERENCE = "density SiMPL, P0"
println("MBB beam with every method, $(NX) × $(NY), rmin = $RMIN, τ = $TAU · ", machine(), "\n")

for (name, kw, m) in BENCH_METHODS                                     # compile every method (the times exclude it)
  b = build_compliance(; problem = :mbb, nx = 40, ny = 10, rmin = RMIN, Emin = EMIN, kw...)
  c = run_case(b, m(b, TAU); maxiter = 2, stop = nothing)
  c.jbin(c.cells)
end

runs = map(BENCH_METHODS) do (name, kw, m)
  b = build_compliance(; problem = :mbb, nx = NX, ny = NY, rmin = RMIN, Emin = EMIN, kw...)
  c = run_case(b, m(b, TAU); maxiter = 400)
  @printf("%-40s J = %.6g, J_bin = %.6g, perimeter = %.4g, %d holes, %d iterations (%s), %.1f s\n", name,
          c.result.objective, c.jbin(c.cells), perimeter(c.cells, c.n, c.hcell), interior_holes(reshape(c.cells, c.n)),
          c.result.iterations, c.result.status, c.time)
  flush(stdout)
  (name, c)
end
k0 = findfirst(r -> r[1] == REFERENCE, runs)
ref = runs[k0][2].jbin(runs[k0][2].cells)
case = "MBB $(NX)×$(NY)"
rows = [report_row(case, name * (name == REFERENCE ? " (reference)" : ""), c; ref, basis = :J_bin, V = volume_fraction(c))
        for (name, c) in runs]
Jb = [r.J_bin for r in rows]
med = sort(Jb)[(length(Jb) + 1) ÷ 2]
@printf("\nJ_bin: reference (%s) %.6g; from %+.2f %% to %+.2f %% of it; spread (max − min)/median %.2f %%\n", REFERENCE,
        ref, 100 * (minimum(Jb) / ref - 1), 100 * (maximum(Jb) / ref - 1), 100 * (maximum(Jb) - minimum(Jb)) / med)
println("(a sanity check between methods with different, uncalibrated regularisations: rmin of the filter against τ of ",
        "the diffusion; the perimeters differ: ", join((@sprintf("%.4g", r.perimeter) for r in rows), ", "), ")")
write_report("mbb_methods", rows; title = "MBB beam $(NX) × $(NY): one problem, every method", dir = OUTDIR)

# the figure: the six designs read as 0/1, the reference first
mkpath(OUTDIR)
order = [k0; setdiff(eachindex(runs), k0)]
fig = joinpath(OUTDIR, "mbb_methods.svg")
design_grid(fig; ncol = 2, designs = [begin
    name, c = runs[k]
    r = rows[k]
    (reshape(c.cells .>= 0.5, NX, NY), (name * (k == k0 ? " (reference)" : ""),
     @sprintf("J = %.2f, J_bin = %.2f (%+.2f %%), perimeter %.2f, %d holes, %d it.", r.J, r.J_bin, 100 * r.vs_ref,
              r.perimeter, r.holes, r.iterations)), 2)
  end for k in order],
  note = "MBB $(NX)×$(NY), rmin = $RMIN, τ = $TAU (not calibrated against each other), Emin = $EMIN; designs read as 0/1 (cell mean ≥ ½); J_bin relative to the reference")
println("figure: ", fig)
finish(all(r -> abs(r.vs_ref) <= 0.05 && r.status === :converged && abs(r.V - 0.5) <= 1e-3, rows),
       "J_bin within 5 % of density SiMPL P0 (a sanity check between methods); converged; volume 0.5 ± 1e-3")
