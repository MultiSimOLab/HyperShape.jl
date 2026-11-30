# Mesh study with physical parameters: the MBB beam (compliance_geometry(:mbb), rmin = 0.06) on 120 × 40, 240 × 80 and
# 480 × 160, the cantilever 2 × 1 (compliance_geometry(:cantilever), rmin = 0.048) on 100 × 50, 200 × 100 and
# 400 × 200, and the heat conduction problem H0 (heat_geometry(:heat_flux), rmin = 0.04, kmin = 1e-3) on 100 × 100,
# 200 × 200 and 400 × 400 (h, h/2, h/4), with one density method (density SiMPL, P0) and the reaction–diffusion level
# set (Ersatz()); the filter radius, the dimensionless τ = 2e-4 (κ = τ|D|: 6e-4 on the MBB, 4e-4 on the cantilever,
# 2e-4 on the heat problem), Emin = 1e-3, the loads and the volume (0.5; 0.4 in the heat problem) are the same on
# every mesh, and every run uses its default stop. (On 50 × 50 density SiMPL ends the heat problem stalled: the
# coarsest heat mesh is 100 × 100.)
#
# The designs are compared on the common finest mesh h/4 (mesh_comparison, common/problems.jl): each one is read as 0/1
# keeping the volume, prolonged exactly to h/4 (nested meshes) and evaluated there, so that the difference between two
# meshes is that of the designs, not that of the discretisation of the state (J_bin on its own mesh, also given, mixes
# both, and they go in opposite directions). Besides: the fraction of the cells of h/4 that change phase, and the
# interior holes of at least π(rmin/2)² (the same physical size on every mesh).
#
# The rule (between h/2 and h/4): J_bin on h/4 within 1 %, the same holes, iterations within ± 25 %. Its outcome for
# each problem and method is a result of the study, recorded in EXPECTED with the measured values: the reaction–
# diffusion level set does not meet the 1 % (it keeps changing members between h/2 and h/4; see the Benchmarks page).
# The script checks that every outcome is the documented one (a change in either direction is reported and exits with
# code 1), and that every run converged with the volume of its problem ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/mesh_study.jl [output directory]
# Writes the fixed report table mesh_study.csv/.md (J_bin there: on the own mesh, volume kept; vs ref: against the
# design on h/4 on its mesh), the short table mesh_study_summary.md (J_bin on h/4, phase change, holes) and the figures
# mesh_study_mbb.svg, mesh_study_cantilever.svg and mesh_study_heat_flux.svg (rows: methods; columns: meshes; the
# design on h/4, the reference, last) in the output directory (default validation/results or ENV["HYPERSHAPE_RESULTS"]).
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const TAU, EMIN = 2e-4, 1e-3
const PROBLEMS = ((:mbb, "MBB", 0.06, ((120, 40), (240, 80), (480, 160)), 4),
                  (:cantilever, "cantilever 2×1", 0.048, ((100, 50), (200, 100), (400, 200)), 4),
                  (:heat_flux, "heat H0", 0.04, ((100, 100), (200, 200), (400, 400)), 4))
const METHODS = (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"))
# the documented outcome of the rule (true: met) for each problem and method (2026-11-29, Mac M5 Max, 4 threads):
# MBB, density SiMPL: J_bin +0.81 % but 4 holes on h/2 against 5 on h/4 (a small hole under the load grows with the
# mesh: below π(rmin/2)² on h/2, above it on h/4); the level set: J_bin +1.48 % (MBB) and +1.27 % (cantilever)
# heat H0 (2026-11-30, same machine): both meet it (J_bin +0.35 % and +0.38 % in the design study of the PR)
const EXPECTED = Dict((:mbb, "density SiMPL, P0") => false, (:mbb, "reaction–diffusion level set, Ersatz()") => false,
                      (:cantilever, "density SiMPL, P0") => true,
                      (:cantilever, "reaction–diffusion level set, Ersatz()") => false,
                      (:heat_flux, "density SiMPL, P0") => true,
                      (:heat_flux, "reaction–diffusion level set, Ersatz()") => true)
println("Mesh study (h, h/2, h/4) with physical parameters, τ = $TAU, Emin = $EMIN · ", machine(), "\n")
# the volume fraction of each problem (its geometry)
problem_vf(kind) = kind === :heat_flux ? heat_geometry(kind, 20, 20).vf : compliance_geometry(kind, 40, 20).vf

for (kind, _, rmin, meshes, _) in PROBLEMS, entry in METHODS     # compile: whole runs on small meshes
  nx, ny = meshes[1][1] ÷ (kind === :mbb ? 3 : 2), meshes[1][2] ÷ (kind === :mbb ? 4 : 2)
  b = bench_case(kind, entry; nx, ny, rmin, Emin = EMIN)
  c = run_case(b, entry[3](b, TAU); maxiter = 400)
  mesh_comparison([c], c.vf; min_area = π * (rmin / 2)^2)
end

ok = true
rows = []
summary = ["| problem | method | mesh | J | J_bin (own mesh) | J_bin on h/4 | vs h/4 (on h/4) | cells changing phase on h/4 | perimeter | holes | V_bin (½) | iterations |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
outcomes = String[]
for (kind, label, rmin, meshes, cell) in PROBLEMS
  VF = problem_vf(kind)
  designs = []
  for entry in METHODS
    name = entry[1]
    cs = map(meshes) do (nx, ny)
      b = bench_case(kind, entry; nx, ny, rmin, Emin = EMIN)
      run_case(b, entry[3](b, TAU); maxiter = 400)
    end
    cmp = mesh_comparison(cs, VF; min_area = π * (rmin / 2)^2)
    Jf = cmp[end].J_fine
    rs = [report_row("$label $(c.n[1])×$(c.n[2])", name * (k == length(cs) ? " (h/4: reference)" : ""), c;
                     ref = cmp[end].J_own, basis = :J_bin, V = volume_fraction(c), binary = vec(cmp[k].B),
                     min_cells = min_hole_cells(π * (rmin / 2)^2, c.hcell)) for (k, c) in enumerate(cs)]
    append!(rows, rs)
    for (k, (c, r, m)) in enumerate(zip(cs, rs, cmp))
      push!(summary, @sprintf("| %s | %s | %d × %d | %.6g | %.6g | %.6g | %+.2f %% | %.2f %% | %.4g | %d | %.4f | %d |", label, name,
                              c.n..., r.J, m.J_own, m.J_fine, 100 * (m.J_fine / Jf - 1), 100 * m.phase_change, r.perimeter,
                              m.holes, binary_volume(c.cells), r.iterations))
      push!(designs, (m.B, ("$name, $(c.n[1]) × $(c.n[2])" * (k == length(cs) ? " (reference)" : ""),
                      @sprintf("J_bin on h/4 = %.4g (%+.2f %%), %.1f %% cells change, perimeter %.3g, %d holes, V_bin(½) = %.3f, %d it.",
                               m.J_fine, 100 * (m.J_fine / Jf - 1), 100 * m.phase_change, r.perimeter, m.holes,
                               binary_volume(c.cells), r.iterations)),
                      cell * meshes[1][1] ÷ c.n[1]))
    end
    a, f = cmp[end-1], cmp[end]
    ia, iff = rs[end-1].iterations, rs[end].iterations
    okJ, okH, okI = abs(a.J_fine / f.J_fine - 1) <= 0.01, a.holes == f.holes, abs(ia / iff - 1) <= 0.25
    met = okJ && okH && okI
    expected = EXPECTED[(kind, name)]
    yn(b) = b ? "yes" : "no"
    line = @sprintf("%s, %s: h/2 against h/4 on h/4: J_bin %+.2f %% (≤ 1 %%: %s), holes %d / %d (same: %s), iterations %d / %d, %+.1f %% (± 25 %%: %s), %.2f %% cells change: rule %s (%s)",
                    label, name, 100 * (a.J_fine / f.J_fine - 1), yn(okJ), a.holes, f.holes, yn(okH), ia, iff,
                    100 * (ia / iff - 1), yn(okI), 100 * a.phase_change, met ? "met" : "not met",
                    met == expected ? "as documented" : "CHANGED from the documented outcome")
    println(line); push!(outcomes, line)
    flush(stdout)
    global ok &= met == expected && all(r -> r.status === :converged && abs(r.V - VF) <= 1e-3, rs)
  end
  mkpath(OUTDIR)
  fig = joinpath(OUTDIR, "mesh_study_$(kind).svg")
  design_grid(fig; designs, ncol = length(meshes),
              note = "$label, rmin = $rmin, τ = $TAU, Emin = $EMIN on every mesh; designs read as 0/1 keeping the volume $VF; J_bin of each design on h/4 relative to the design on h/4 (the reference)")
  println("figure: ", fig)
end
println("\n", join(summary, "\n"))
write(joinpath(OUTDIR, "mesh_study_summary.md"), join(summary, "\n") * "\n\n" * join(("- " * l for l in outcomes), "\n") * "\n")
write_report("mesh_study", rows; title = "Mesh study (h, h/2, h/4) with physical parameters", dir = OUTDIR)
finish(ok, "the rule between h/2 and h/4 (J_bin on h/4 within 1 %, the same holes, iterations ± 25 %) as documented for each method; converged; volume of the problem ± 1e-3")
