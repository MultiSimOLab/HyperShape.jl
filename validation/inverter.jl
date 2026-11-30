# The force inverter, a compliant mechanism, with every method: one problem with physical parameters
# (mechanism_geometry(:inverter) and build_mechanism, common/problems.jl): the upper half (0, 1) × (0, ½) of the unit
# square with symmetry on y = 0, plane stress, E = 1, ν = 0.3, Emin = 1e-3, clamped on x = 0 for y ≥ 0.45; a total
# input force 1 along +x spread over the input port x = 0, y ≤ 0.05, and springs of total stiffness k_in = k_out = 0.1
# spread over the input port and the output port x = 1, y ≤ 0.05 (the stiffness of top3d, Liu and Tovar 2014, §6.2;
# with E = 1 and bars of width about 0.1 they balance the stiffness of the structure); volume fraction 0.3; the
# objective is the mean displacement of the output port along +x, minimised (negative: the mechanism inverts the
# motion); Helmholtz filter radius rmin = 0.025 (half the width of the hinges and bars would leave them grey at 0.04),
# dimensionless diffusion τ = 2e-4 (κ = τ|D| = 1e-4); mesh 160 × 80 (ports of 8 cells). No published value can be
# reproduced; the reference is another method on the same mesh, density SiMPL with a P0 design (as on the MBB beam).
#
# The rows (INVERTER_METHODS): density SiMPL P0 (reference), density SiMPL P1, the reaction–diffusion level set and
# the reaction–diffusion density, all with the rule of the bank (J_bin, the design read as 0/1 keeping the volume,
# within 5 % of the reference); and two informative rows of density OC. Only the block of design variables and the
# method change between the runs. Two settings of the methods are written here, as a user writes them:
# - reaction–diffusion with Δt = 0.1: in a mechanism the sensitivity concentrates at the hinges, and the default step
#   (0.2 for a level set, 0.4 for a density, calibrated on compliance) ends in a limit cycle (period 2 for the density
#   on this mesh, period 3 for the level set on 320 × 160: nodes that change sign at every step, so the default stop
#   is never met); halving or quartering the step removes it. Tuning Δt to the problem is the user's choice;
# - OC: with the step of the mechanism codes (move 0.1, damping 0.3, the damping that top3d recommends for compliant
#   mechanisms) OC empties the input port in its first iterations (the sensitivity there is positive at the start)
#   and SIMP cannot bring the material back (its derivative vanishes at ρ = 0): the load acts on void and spring and
#   J_bin stays near zero. With move 0.05 it inverts, a few percent behind the reference. Both rows are informative;
#   the failure of the first is a documented fact that the script checks (J_bin above −0.2).
# A mesh study (80 × 40, 160 × 80, 320 × 160; density SiMPL P0 and the level set; every design read as 0/1 keeping the
# volume and evaluated on 320 × 160, mesh_comparison) is reported for information, without a rule.
#
# Checks: the rows with the rule converged with their default stop, volume 0.3 ± 1e-3, J < 0, J_bin within 5 % of the
# reference; the documented failure of OC with move 0.1.
#
# Run: julia --project=validation -t 4 validation/inverter.jl [output directory]
# Writes the fixed report table inverter.csv/.md (the rows of the methods and those of the mesh study), the short
# tables inverter_summary.md and the figures inverter.svg (the designs mirrored about the axis, the reference first)
# and inverter_mesh.svg in the output directory (default validation/results or ENV["HYPERSHAPE_RESULTS"]). Exits with
# code 1 if a check fails.
include(joinpath(@__DIR__, "common", "common.jl"))
const OUTDIR = get(ARGS, 1, results_dir())
const NX, NY, TAU, RMIN, VF, DT = 160, 80, 2e-4, 0.025, 0.3, 0.1     # VF: the volume fraction of mechanism_geometry
const MIN_AREA = π * (RMIN / 2)^2                      # the smallest hole counted, in domain units
const REFERENCE = "density SiMPL, P0"
const INVERTER_METHODS = (
  (bench_method("density SiMPL, P0")..., :rule),
  (bench_method("density SiMPL, P1")..., :rule),
  ("reaction–diffusion level set, Ersatz(), Δt = 0.1", (; design = :levelset), (b, τ) -> ReactionDiffusion(; τ, Δt = DT), :rule),
  ("reaction–diffusion density, Δt = 0.1", (; design = :rd_density), (b, τ) -> ReactionDiffusion(; τ, Δt = DT), :rule),
  ("density OC, P0, move 0.1, damping 0.3", (; design = :density, order = 0),
   (b, τ) -> DensityMethod(OC(adapt = nothing, move = 0.1, damping = 0.3)), :informative),
  ("density OC, P0, move 0.05, damping 0.3", (; design = :density, order = 0),
   (b, τ) -> DensityMethod(OC(adapt = nothing, move = 0.05, damping = 0.3)), :informative))
const OC_FAILS = "density OC, P0, move 0.1, damping 0.3"
const MESHES = ((80, 40), (160, 80), (320, 160))
const MESH_METHODS = ("density SiMPL, P0", "reaction–diffusion level set, Ersatz(), Δt = 0.1")
println("Force inverter with every method, $(NX) × $(NY), k_in = k_out = 0.1, rmin = $RMIN, τ = $TAU · ", machine(), "\n")

# compile every method: runs on a small mesh (the times exclude the compilation)
for entry in INVERTER_METHODS
  b = bench_case(:inverter, entry; nx = 40, ny = 20, rmin = 0.05)
  c = run_case(b, entry[3](b, TAU); maxiter = 30)
  c.jbin(volume_threshold(c.cells, VF))
end

run_inverter(entry, nx, ny) = (b = bench_case(:inverter, entry; nx, ny, rmin = RMIN); run_case(b, entry[3](b, TAU); maxiter = 600))
runs = [(entry[1], entry[4], run_inverter(entry, NX, NY)) for entry in INVERTER_METHODS]
k0 = findfirst(r -> r[1] == REFERENCE, runs)
c0 = runs[k0][3]
ref = c0.jbin(volume_threshold(c0.cells, VF))
case = "inverter $(NX)×$(NY)"
mc = min_hole_cells(MIN_AREA, c0.hcell)
rows = [report_row(case, name * (name == REFERENCE ? " (reference)" : role === :informative ? " (informative)" : ""), c;
                   ref, basis = :J_bin, V = volume_fraction(c), binary = volume_threshold(c.cells, VF), min_cells = mc)
        for (name, role, c) in runs]
vhalf = [binary_volume(c.cells) for (_, _, c) in runs]
summary = ["| variant | role | J | J_bin | vs ref (J_bin) | perimeter | holes | V_bin (½) | iterations |",
           "|---|---|---|---|---|---|---|---|---|"]
for (k, r) in enumerate(rows)
  name, role, c = runs[k]
  push!(summary, @sprintf("| %s | %s | %.6g | %.6g | %+.2f %% | %.4g | %d | %.4f | %d (%s) |", name,
                          k == k0 ? "reference" : role === :rule ? "rule (5 %)" : "informative", r.J, r.J_bin,
                          100 * r.vs_ref, r.perimeter, r.holes, vhalf[k], r.iterations, r.status))
end
println(join(summary, "\n"))
ok = true
for (k, r) in enumerate(rows)
  runs[k][2] === :rule || continue
  good = r.status === :converged && abs(r.V - VF) <= 1e-3 && r.J < 0 && abs(r.vs_ref) <= 0.05
  good || println("CHECK FAILED: ", runs[k][1], " (status ", r.status, ", V ", r.V, ", J ", r.J, ", vs ref ", r.vs_ref, ")")
  global ok &= good
end
kf = findfirst(r -> r[1] == OC_FAILS, runs)
fails = rows[kf].J_bin > -0.2
@printf("\n%s: J_bin = %.4g (the documented failure, J_bin above −0.2: %s)\n", OC_FAILS, rows[kf].J_bin,
        fails ? "as documented" : "CHANGED: update the documentation")
ok &= fails

# the mesh study (informative): the designs on the three meshes read as 0/1 keeping the volume, evaluated on the finest
msummary = ["| method | mesh | J | J_bin (own mesh) | J_bin on 320 × 160 | vs 320 × 160 (on it) | cells changing phase | holes | iterations |",
            "|---|---|---|---|---|---|---|---|---|"]
mdesigns = []
for name in MESH_METHODS
  entry = only(e for e in INVERTER_METHODS if e[1] == name)
  cs = map(MESHES) do (nx, ny)
    (nx, ny) == (NX, NY) ? only(c for (n, _, c) in runs if n == name) : run_inverter(entry, nx, ny)
  end
  cmp = mesh_comparison(cs, VF; min_area = MIN_AREA)
  Jf = cmp[end].J_fine
  for (k, (c, m)) in enumerate(zip(cs, cmp))
    r = report_row("inverter $(c.n[1])×$(c.n[2]) (mesh study)", name * (k == length(cs) ? " (finest: reference)" : ""), c;
                   ref = cmp[end].J_own, basis = :J_bin, V = volume_fraction(c), binary = vec(m.B),
                   min_cells = min_hole_cells(MIN_AREA, c.hcell))
    push!(rows, r)
    push!(msummary, @sprintf("| %s | %d × %d | %.6g | %.6g | %.6g | %+.2f %% | %.2f %% | %d | %d (%s) |", name, c.n...,
                             r.J, m.J_own, m.J_fine, 100 * (m.J_fine / Jf - 1), 100 * m.phase_change, m.holes,
                             r.iterations, r.status))
    push!(mdesigns, (mirror_y(m.B), ("$name, $(c.n[1]) × $(c.n[2])" * (k == length(cs) ? " (reference)" : ""),
                     @sprintf("J_bin on 320 × 160 = %.4f (%+.2f %%), %.1f %% cells change, %d holes, %d it.", m.J_fine,
                              100 * (m.J_fine / Jf - 1), 100 * m.phase_change, m.holes, r.iterations)), 4 * 80 ÷ c.n[1]))
  end
end
println("\nMesh study (informative, no rule):\n", join(msummary, "\n"))
mkpath(OUTDIR)
write(joinpath(OUTDIR, "inverter_summary.md"), join(summary, "\n") * "\n\nMesh study (informative):\n\n" * join(msummary, "\n") * "\n")
write_report("inverter", rows; title = "Force inverter $(NX) × $(NY): one problem, every method", dir = OUTDIR)

# the figures: the designs read as 0/1 keeping the volume, mirrored about the axis (the whole inverter), the reference first
order = [k0; setdiff(eachindex(runs), k0)]
fig = joinpath(OUTDIR, "inverter.svg")
design_grid(fig; ncol = 2, gap = 40, designs = [begin
    name, role, c = runs[k]
    r = rows[k]
    (mirror_y(reshape(volume_threshold(c.cells, VF), NX, NY)),
     (name * (k == k0 ? " (reference)" : role === :informative ? " (informative)" : ""),
      @sprintf("J = %.3f, J_bin = %.3f (%+.2f %%), %d it.", r.J, r.J_bin, 100 * r.vs_ref, r.iterations)), 2)
  end for k in order],
  note = ["Force inverter $(NX)×$(NY) (upper half, mirrored), k_in = k_out = 0.1, rmin = $RMIN, τ = $TAU,",
          "Δt = $DT for reaction–diffusion; designs read as 0/1 keeping the volume 0.3;",
          "J_bin relative to the reference (density SiMPL, P0)"])
fig2 = joinpath(OUTDIR, "inverter_mesh.svg")
design_grid(fig2; designs = mdesigns, ncol = length(MESHES), gap = 60,
            note = ["Force inverter on 80×40, 160×80 and 320×160 (mirrored), the same physical parameters; informative;",
                    "J_bin of each design on 320×160 relative to the design on 320×160 (the reference)"])
println("figures: ", fig, ", ", fig2)
finish(ok, "J_bin within 5 % of density SiMPL P0 for the rows with the rule, converged, volume 0.3 ± 1e-3, J < 0; OC with move 0.1 fails as documented")
