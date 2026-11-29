# Mesh study with physical parameters: the MBB beam (compliance_geometry(:mbb), rmin = 0.06) on 120 × 40, 240 × 80 and
# 480 × 160 and the cantilever 2 × 1 (compliance_geometry(:cantilever), rmin = 0.048) on 100 × 50, 200 × 100 and
# 400 × 200 (h, h/2, h/4), with one density method (density SiMPL, P0) and the reaction–diffusion level set
# (Ersatz()); the filter radius, τ = 2e-4, Emin = 1e-3, the loads and the volume are the same on every mesh (domain
# units), and every run uses its default stop.
#
# Checks (between h/2 and h/4, for each problem and method): J_bin within 1 %, the same number of interior holes,
# iterations within ± 25 %; every run converged with the volume at 0.5 ± 1e-3. The reference of the rule is the run on
# h/4 (the vs ref column).
#
# Run: julia --project=validation -t 4 validation/mesh_study.jl [output directory]
# Writes the fixed report table mesh_study.csv/.md and the figures mesh_study_mbb.svg and mesh_study_cantilever.svg
# (rows: methods; columns: meshes; the design on h/4, the reference of the rule, last) in the output directory
# (default validation/results or ENV["HYPERSHAPE_RESULTS"]). Exits with code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const TAU, EMIN = 2e-4, 1e-3
const PROBLEMS = ((:mbb, "MBB", 0.06, ((120, 40), (240, 80), (480, 160)), 4),
                  (:cantilever, "cantilever 2×1", 0.048, ((100, 50), (200, 100), (400, 200)), 4))
const METHODS = (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"))
println("Mesh study (h, h/2, h/4) with physical parameters, τ = $TAU, Emin = $EMIN · ", machine(), "\n")

for (kind, _, rmin, meshes, _) in PROBLEMS, (name, kw, m) in METHODS     # compile (the times exclude it)
  b = build_compliance(; problem = kind, nx = meshes[1][1] ÷ (kind === :mbb ? 3 : 2), ny = meshes[1][2] ÷ (kind === :mbb ? 4 : 2),
                       rmin, Emin = EMIN, kw...)
  run_case(b, m(b, TAU); maxiter = 2, stop = nothing).jbin(b.cells())
end

ok = true
rows = []
println("| problem | method | mesh | J | J_bin | perimeter | holes | iterations | V | time |\n|---|---|---|---|---|---|---|---|---|---|")
for (kind, label, rmin, meshes, cell) in PROBLEMS
  designs = []
  for (name, kw, m) in METHODS
    cs = map(meshes) do (nx, ny)
      b = build_compliance(; problem = kind, nx, ny, rmin, Emin = EMIN, kw...)
      run_case(b, m(b, TAU); maxiter = 400)
    end
    ref = cs[end].jbin(cs[end].cells)
    rs = [report_row("$label $(c.n[1])×$(c.n[2])", name * (k == length(cs) ? " (h/4: reference)" : ""), c; ref,
                     basis = :J_bin, V = volume_fraction(c)) for (k, c) in enumerate(cs)]
    append!(rows, rs)
    for (c, r) in zip(cs, rs)
      @printf("| %s | %s | %d × %d | %.6g | %.6g | %.4g | %d | %d (%s) | %.4f | %.1f s |\n", label, name, c.n..., r.J, r.J_bin, r.perimeter, r.holes,
              r.iterations, r.status, r.V, r.time)
      push!(designs, (reshape(c.cells .>= 0.5, c.n), ("$name, $(c.n[1]) × $(c.n[2])" * (c === cs[end] ? " (reference)" : ""),
                      @sprintf("J = %.4g, J_bin = %.4g (%+.2f %%), perimeter %.3g, %d holes, %d it.", r.J, r.J_bin, 100 * r.vs_ref, r.perimeter, r.holes, r.iterations)),
                      cell * meshes[1][1] ÷ c.n[1]))
    end
    a, f = rs[end-1], rs[end]                                    # h/2 and h/4
    pass = abs(a.vs_ref) <= 0.01 && a.holes == f.holes && abs(a.iterations / f.iterations - 1) <= 0.25 &&
           all(r -> r.status === :converged && abs(r.V - 0.5) <= 1e-3, rs)
    @printf("  %s, %s: h/2 against h/4: J_bin %+.2f %%, holes %d / %d, iterations %d / %d: %s\n", label, name, 100 * a.vs_ref,
            a.holes, f.holes, a.iterations, f.iterations, pass ? "pass" : "FAIL")
    flush(stdout)
    global ok &= pass
  end
  mkpath(OUTDIR)
  fig = joinpath(OUTDIR, "mesh_study_$(kind).svg")
  design_grid(fig; designs, ncol = length(meshes),
              note = "$label, rmin = $rmin, τ = $TAU, Emin = $EMIN on every mesh; designs read as 0/1 (cell mean ≥ ½); J_bin relative to h/4 (the reference)")
  println("figure: ", fig)
end
write_report("mesh_study", rows; title = "Mesh study (h, h/2, h/4) with physical parameters", dir = OUTDIR)
finish(ok, "between h/2 and h/4: J_bin within 1 %, the same holes, iterations within ± 25 %; converged; volume 0.5 ± 1e-3")
