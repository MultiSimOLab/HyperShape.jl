# The first stage (loop 1) of the half MBB beam of Kim, Kim, Choi and Yoon (2020), FreeFEM++ code for reaction–
# diffusion equation–based topology optimization (Struct. Multidiscip. Optim. 62:439–455), with the reaction–diffusion
# density and the settings of the paper (KIM2020, common/presets.jl: Δt = 0.1, the L² normalisation, consistent mass,
# every constraint in the augmented Lagrangian, q₀ = 0, r₀ = 0.2, γ = 1.025). One difference in the penalty: their
# code multiplies r by γ at every iteration without bound (r ≈ 5.2 at iteration 132), Bertsekas(…) grows it only while
# the constraint is violated, up to μmax = 2 (the cap does not act: a run with μmax = 1e6 gives the same iterates);
# no measurable effect here.
#
#   the paper (appendix, Listings 4 and 5, section 4.3): (0, 3)×(0, 1), plane strain, E₀ = 2e11, ν = 0.33 (the listing,
#     which produced Table 4; their Table 1 says 0.3), p = 3,
#     u₁ = 0 on the left side, u₂ = 0 on the bottom for x ≥ L − L/160, f = (0, −1e4) on the top for x ≤ L/160, φ₀ = 0.5,
#     volume 0.45, κ = 1e-3 |Ω|, Δt = 0.1, the stop of loop 1 max|Δφ| ≤ 0.01; φ in P2 and u in P1 on 9 472 unstructured
#     triangles. Table 4 (half-MBB, loop 1): 132 iterations, compliance 3.49e-5, grey 18.68 %.
#   here: the same problem with E = 1 and f = 1 (the compliance scales with f²/E₀ = 5e-4: 3.49e-5 is 0.0698), φ in P1
#     and u in Q1 on the Cartesian 160 × 53 mesh (the load is one cell wide, L/160) and on 320 × 106 (a check of the
#     mesh), Emin = 1e-9 (theirs, 1e-3 Pa absolute, is 5e-15 of E₀), τ = 1e-3 (κ/|Ω|), StopCriteria(change_tol =
#     0.01) (their criterion).
#
# Our discretisation is not theirs (P1 against P2, another mesh, no refinement): the rule of a published value obtained
# with another discretisation, J within 5 % of 3.49e-5. The iterations (132) and the grey (18.68 %, Grey of the
# physical field, as their Mnd) are reported, without a rule. Checks: the rule on both meshes, converged, volume
# 0.45 ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/mbb_kim2020.jl [output directory]
# Writes the fixed report table mbb_kim2020.csv/.md and the figure mbb_kim2020.svg (the design on 160 × 53 and the
# histories of the compliance against the published value) in the output directory (default validation/results or
# ENV["HYPERSHAPE_RESULTS"]). Exits with code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const KIM_J, KIM_IT, KIM_GREY = 3.49e-5, 132, 0.1868        # Kim et al. (2020), table 4, half-MBB, loop 1
const UNITS = 5e-4                                           # f²/E₀ = 1e8/2e11: their compliance from ours
println("Kim et al. (2020), half MBB beam, loop 1 · ", machine(), "\n")

kim_case(nx, ny) = build_compliance(; problem = :kim2020, design = :rd_density, nx, ny, Emin = 1e-9, init = 0.5,
                                    volume_scale = 3.0)       # their constraint, (V − 0.45)·|Ω|/|Ω|: the fraction
kim_method() = ReactionDiffusion(; τ = 1e-3, KIM2020...)
const KIM_STOP = StopCriteria(change_tol = 0.01)

run_case(kim_case(160, 53), kim_method(); maxiter = 400, stop = KIM_STOP)   # compile: a whole run (the times exclude it)

ok = true
rows = Any[reference_row("MBB Kim 2020", "Kim et al. (2020), table 4, loop 1: φ P2, 9 472 triangles (published: 3.49e-5 in their units, grey of the field 18.68 %)";
                      J = KIM_J / UNITS, iterations = KIM_IT)]
runs = []
println("| mesh | J (their units) | vs 3.49e-5 | iterations (132) | grey of the field (18.68 %) | V | time |\n|---|---|---|---|---|---|---|")
for (nx, ny) in ((160, 53), (320, 106))
  c = run_case(kim_case(nx, ny), kim_method(); maxiter = 400, stop = KIM_STOP)
  g = c.result.history.monitors.grey[end]
  r = report_row("MBB Kim 2020 $(nx)×$(ny)", @sprintf("reaction–diffusion density, KIM2020, φ P1, change_tol = 0.01 (grey of the field %.2f %%)", 100g),
                 c; ref = KIM_J / UNITS, V = volume_fraction(c), binary = volume_threshold(c.cells, 0.45))
  push!(rows, r)
  push!(runs, (nx, ny, c))
  @printf("| %d × %d | %.4g | %+.2f %% | %d (%s, %s) | %.2f %% | %.4f | %.1f s |\n", nx, ny, UNITS * r.J, 100 * r.vs_ref,
          r.iterations, r.status, r.reason, 100 * g, r.V, r.time)
  global ok &= abs(r.vs_ref) <= 0.05 && r.status === :converged && abs(r.V - 0.45) <= 1e-3
end
write_report("mbb_kim2020", rows; title = "Half MBB beam of Kim et al. (2020), loop 1", dir = OUTDIR)

# the figure: the design on 160 × 53 read as 0/1 and the histories of the compliance on both meshes (their units)
# against the published value at their iteration
mkpath(OUTDIR)
fig = joinpath(OUTDIR, "mbb_kim2020.svg")
colors = ("#1f6fd1", "#d1491f")
curves = Any[(; x = [1, KIM_IT], y = [1e5 * KIM_J, 1e5 * KIM_J], color = "black", dash = "5,3",
           label = "Kim et al. (2020): 3.49e-5 at 132 it.")]
for (k, (nx, ny, c)) in enumerate(runs)
  h = c.result.history
  push!(curves, (; x = 1:h.n, y = 1e5 * UNITS .* h.objective[1:h.n], color = colors[k], dash = nothing,
                 label = "HyperShape, $(nx) × $(ny)"))
end
xmax = max(KIM_IT, maximum(c.result.iterations for (_, _, c) in runs)) + 5
nx, ny, c = runs[1]
design_figure(fig; stack = true, cell = 3, xmax, xticks = (1, 50, 100, KIM_IT), ystep = 0.5, yfrom = 1,
  ylabel = "compliance (their units, × 1e-5)", xlabel = "iteration", legend_below = true,
  designs = [(reshape(volume_threshold(c.cells, 0.45), nx, ny), ("HyperShape, reaction–diffusion density, $(nx) × $(ny): $(c.result.iterations) it.",
              @sprintf("J = %.4g (%+.2f %% against 3.49e-5), J_bin = %.4g (0/1 keeping the volume), grey %.2f %%",
                       UNITS * c.result.objective, 100 * (UNITS * c.result.objective / KIM_J - 1),
                       UNITS * c.jbin(volume_threshold(c.cells, 0.45)), 100 * c.result.history.monitors.grey[end])))],
  curves, vlines = [(KIM_IT, "black")],
  note = "dashed: Kim et al. (2020), table 4, loop 1; whole histories; design 0/1 keeping the volume 0.45")
println("figure: ", fig)
finish(ok, "J within 5 % of 3.49e-5 on 160 × 53 and 320 × 106; converged; volume 0.45 ± 1e-3")
