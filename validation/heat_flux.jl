# Heat conduction with a flux on the boundary, with every method: two problems with physical parameters
# (heat_geometry and build_heat, common/problems.jl) on the unit square, steady conduction with the conductivity
# k = kmin + (1 − kmin) ρ³ (densities) or kmin + (1 − kmin) χ (the level set), kmin = 1e-3, volume fraction 0.4, the
# objective the thermal compliance J = ∫ q T dΓ (self-adjoint), Helmholtz filter radius rmin = 0.04, dimensionless
# diffusion τ = 2e-4 (κ = 2e-4):
# - H0 (`:heat_flux`), the thermal problem of GridapTopOpt (Wegert et al. 2024): T = 0 on x = 0 for y ≤ 0.2 and
#   y ≥ 0.8, a flux density 1 entering on x = 1 for |y − ½| ≤ 0.1; mesh 100 × 100. One concentrated heat input: two
#   thick arms, no fine scale, and the six methods agree;
# - H3 (`:heat_trident`): T = 0 on x = 0 for |y − ½| ≤ 0.05, a total flux 1 entering through three patches of width
#   0.2 at the middle of the other three sides; mesh 200 × 200. A trident whose three arms share the material; the
#   whole heat goes through the sink of width 0.1, a narrow neck where J_bin of a sharp-interface design is sensitive
#   to the mesh (half a cut cell more or less of conductor changes J by a few percent with the contrast 1e3; the
#   level set is 7 % above the others on 100 × 100 and within 2 % on 200 × 200).
# Spreading the flux over a whole side or many small patches brings back the fine scale of a uniform source (grey
# designs, a level set that does not stop): not a benchmark between methods without a study of the minimum length
# scale; the uniform source with contrast 100 is the volume-to-point case (heat_vtp.jl). The mesh study of H0
# (100², 200², 400²) is in mesh_study.jl.
#
# The six methods of BENCH_METHODS with their defaults (only the block of design variables and the method change);
# no published value of J exists for either problem: the reference is another method on the same mesh, density SiMPL
# with a P0 design. Every row has the rule of the bank: J_bin (the design read as 0/1 keeping the volume) within 5 %
# of the reference, converged with its default stop, volume 0.4 ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/heat_flux.jl [output directory]
# Writes the fixed report table heat_flux.csv/.md (both problems), the short tables heat_flux_summary.md and the
# figures heat_flux.svg (H0) and heat_trident.svg (H3), the reference first, in the output directory (default
# validation/results or ENV["HYPERSHAPE_RESULTS"]). Exits with code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const TAU, RMIN, VF = 2e-4, 0.04, 0.4                  # VF: the volume fraction of heat_geometry (both problems)
const MIN_AREA = π * (RMIN / 2)^2
const REFERENCE = "density SiMPL, P0"
const PROBLEMS = ((:heat_flux, "heat H0", 100, "H0: sink on x = 0 for y ≤ 0.2 and y ≥ 0.8, flux density 1 on x = 1 for |y − ½| ≤ 0.1"),
                  (:heat_trident, "heat H3", 200, "H3: sink on x = 0 for |y − ½| ≤ 0.05, total flux 1 through three patches of width 0.2"))
println("Heat conduction with a boundary flux, every method, rmin = $RMIN, τ = $TAU · ", machine(), "\n")

for (kind, _, _, _) in PROBLEMS, entry in BENCH_METHODS     # compile: runs on a small mesh
  b = bench_case(kind, entry; nx = 20, ny = 20, rmin = 0.1)
  c = run_case(b, entry[3](b, TAU); maxiter = 30)
  c.jbin(volume_threshold(c.cells, VF))
end

ok = true
rows = []
summaries = String[]
for (kind, label, n, text) in PROBLEMS
  runs = map(BENCH_METHODS) do entry
    b = bench_case(kind, entry; nx = n, ny = n, rmin = RMIN)
    (entry[1], run_case(b, entry[3](b, TAU); maxiter = 500))
  end
  k0 = findfirst(r -> r[1] == REFERENCE, runs)
  c0 = runs[k0][2]
  ref = c0.jbin(volume_threshold(c0.cells, VF))
  mc = min_hole_cells(MIN_AREA, c0.hcell)
  rs = [report_row("$label $(n)×$(n)", name * (name == REFERENCE ? " (reference)" : ""), c; ref, basis = :J_bin,
                   V = volume_fraction(c), binary = volume_threshold(c.cells, VF), min_cells = mc) for (name, c) in runs]
  append!(rows, rs)
  summary = ["$label, $(n) × $(n) ($text)", "",
             "| variant | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |", "|---|---|---|---|---|---|---|---|"]
  for (k, r) in enumerate(rs)
    push!(summary, @sprintf("| %s | %.6g | %.6g | %+.2f %% | %.4g | %d | %.4f | %d (%s) |", runs[k][1], r.J, r.J_bin,
                            100 * r.vs_ref, r.perimeter, r.holes, binary_volume(runs[k][2].cells), r.iterations, r.status))
  end
  println(join(summary, "\n"), "\n")
  push!(summaries, join(summary, "\n"))
  for (k, r) in enumerate(rs)
    good = r.status === :converged && abs(r.V - VF) <= 1e-3 && abs(r.vs_ref) <= 0.05
    good || println("CHECK FAILED: $label, ", runs[k][1], " (status ", r.status, ", V ", r.V, ", vs ref ", r.vs_ref, ")")
    global ok &= good
  end
  mkpath(OUTDIR)
  fig = joinpath(OUTDIR, kind === :heat_flux ? "heat_flux.svg" : "heat_trident.svg")
  order = [k0; setdiff(eachindex(runs), k0)]
  design_grid(fig; ncol = 3, designs = [begin
      name, c = runs[k]
      r = rs[k]
      (reshape(volume_threshold(c.cells, VF), n, n), (name * (k == k0 ? " (reference)" : ""),
       @sprintf("J = %.4g, J_bin = %.4g (%+.2f %%), %d it.", r.J, r.J_bin, 100 * r.vs_ref, r.iterations)), 300 / n)
    end for k in order],
    note = "$label $(n)×$(n), kmin = 1e-3, rmin = $RMIN, τ = $TAU; designs read as 0/1 keeping the volume 0.4; J_bin relative to the reference")
  println("figure: ", fig, "\n")
end
write(joinpath(OUTDIR, "heat_flux_summary.md"), join(summaries, "\n\n") * "\n")
write_report("heat_flux", rows; title = "Heat conduction with a boundary flux: H0 (100 × 100) and H3 (200 × 200), every method", dir = OUTDIR)
finish(ok, "J_bin within 5 % of density SiMPL P0, converged, volume 0.4 ± 1e-3, in H0 and H3")
