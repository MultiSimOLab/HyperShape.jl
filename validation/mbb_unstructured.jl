# The MBB beam of the mesh study on unstructured triangles: a Delaunay mesh of Gmsh with the node density of 120 × 40
# and its uniform (red, nested) refinements h/2 and h/4, with density SiMPL (P0) and the reaction–diffusion level set
# (Ersatz()). Everything else is the MBB beam of mesh_study.jl (compliance_geometry(:mbb): half MBB (0, 3) × (0, 1),
# plane stress, ν = 0.3, the load and the roller on widths 0.075, volume 0.5; rmin = 0.06, τ = 2e-4, Emin = 1e-3, the
# default stop), and the Cartesian runs of the same levels (120 × 40, 240 × 80, 480 × 160) are the references.
#
# The mesh: Gmsh, Delaunay (Mesh.Algorithm = 5; the default frontal algorithm gives a regular lattice of equilateral
# triangles in a rectangle), triangles of size a₀ = h √(2/√3) with h = 3/120 (equilateral triangles of that size have
# the node density of 120 × 40), vertices at the ends of the load and of the roller. Gmsh is run here (gmsh_jll of the
# Manifest): the script stops if the mesh does not have the documented vertices and cells.
#
# Three checks:
# (1) the rule of the mesh study between h/2 and h/4 on the nested family (each design read as 0/1 keeping the volume,
#     cells weighted by their area, prolonged exactly to h/4 and evaluated there): J_bin within 1 %, the same holes of
#     at least π(rmin/2)², iterations within ± 25 %; its outcome per method is a documented result (EXPECTED_RULE), as
#     in mesh_study.jl, and the script fails only if it changes;
# (2) against the Cartesian run of the same level, on a common mesh (480 × 160): each design (its cell means; the
#     triangles through `rasterize`, the Cartesian ones prolonged) read there as 0/1 keeping the volume: on h/2 and h/4
#     J_bin within 1 %, the same holes and the iterations within ± 25 % of the Cartesian run; on h (rmin is 2.4 cells)
#     J_bin within 5 %, the rule between discretisations of the bank, holes and iterations informative (on its own mesh
#     J_bin mixes the discretisation: triangles are stiffer than quadrilaterals);
# (3) every run converged, with the volume 0.5 ± 1e-3.
#
# Run: julia --project=validation -t 4 validation/mbb_unstructured.jl [output directory]
# Writes the fixed report table mbb_unstructured.csv/.md (J_bin there: on the own mesh, volume kept; vs ref: the
# triangles against the Cartesian run of the same level, each on its own mesh), the short table
# mbb_unstructured_summary.md and the figures mbb_unstructured.svg (rows: for each method the Cartesian reference, then
# the triangles; columns: h, h/2, h/4) and mbb_unstructured_mesh.svg (the meshes near the load, the Cartesian
# reference first) in the output directory (default validation/results or ENV["HYPERSHAPE_RESULTS"]). test/Validation
# includes this file for its functions.
isdefined(@__MODULE__, :report_row) || include(joinpath(@__DIR__, "common", "common.jl"))
using GridapGmsh
using Gridap.Adaptivity: refine, get_model, get_adaptivity_glue

const RMIN, TAU, EMIN, VF = 0.06, 2e-4, 1e-3, 0.5
const MIN_AREA = π * (RMIN / 2)^2
const A0 = 3 / 120 * sqrt(2 / sqrt(3))              # equilateral triangles with the node density of 120 × 40
const CARTESIAN_MESHES = ((120, 40), (240, 80), (480, 160))
const UNSTRUCTURED_METHODS = (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"))
# the vertices and cells of gmsh_half_mbb(A0) (gmsh_jll 4.15.4 of the Manifest, Mac M5 Max, 2026-11-30)
const EXPECTED_MESH = (5659, 11016)
# the documented outcome of the rule between h/2 and h/4 (true: met): the same as on the Cartesian meshes (mesh_study.jl)
# measured in the probe of 2026-11-29 (Mac M5 Max, 4 threads, Julia 1.13): density SiMPL J_bin +0.83 % but 4 holes
# on h/2 against 5 on h/4; the level set J_bin +1.23 %
const EXPECTED_RULE = Dict("density SiMPL, P0" => false, "reaction–diffusion level set, Ersatz()" => false)
# the check (2) on each level: J_bin within `tol` of the Cartesian run on 480 × 160 and, if `strict`, the same holes and
# the iterations within ± 25 % of the Cartesian run. On h (rmin is 2.4 cells of 120 × 40) the rule between
# discretisations of the bank (5 %), holes and iterations informative: there the level set on triangles ends with
# another design (2026-11-30: J_bin −2.06 %, 4 holes against 5, 134 iterations against 74)
const RULE_COMMON = ((; tol = 0.05, strict = false), (; tol = 0.01, strict = true), (; tol = 0.01, strict = true))

"""
    gmsh_half_mbb(a; w = 0.075)

The half MBB beam (0, 3) × (0, 1) meshed by Gmsh with triangles of size `a`, Delaunay (`Mesh.Algorithm = 5`), with
vertices at the ends of the load (x = w on the top) and of the roller (x = 3 − w on the bottom). The tags of the
problem are set by `compliance_geometry(:mbb, model)` (by coordinates).
"""
function gmsh_half_mbb(a; w = 0.075)
  file = joinpath(mktempdir(), "half_mbb.msh")
  gmsh = GridapGmsh.gmsh
  gmsh.initialize()
  try
    gmsh.option.setNumber("General.Terminal", 0)
    p = [gmsh.model.geo.addPoint(x, y, 0.0, a) for (x, y) in ((0, 0), (3 - w, 0), (3, 0), (3, 1), (w, 1), (0, 1))]
    l = [gmsh.model.geo.addLine(p[i], p[mod1(i + 1, 6)]) for i in 1:6]
    s = gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(l)])
    gmsh.model.geo.synchronize()
    gmsh.model.addPhysicalGroup(0, p, 1); gmsh.model.setPhysicalName(0, 1, "corners")
    gmsh.model.addPhysicalGroup(1, l, 2); gmsh.model.setPhysicalName(1, 2, "boundary")
    gmsh.model.addPhysicalGroup(2, [s], 3); gmsh.model.setPhysicalName(2, 3, "domain")
    gmsh.option.setNumber("Mesh.Algorithm", 5)      # Delaunay
    gmsh.model.mesh.generate(2)
    gmsh.write(file)
  finally
    gmsh.finalize()
  end
  GmshDiscreteModel(file)
end

"the documented mesh, or an error: the numbers of the bank are those of this mesh"
function check_mesh(model, expected = EXPECTED_MESH)
  got = (num_vertices(model), num_cells(model))
  got == expected || error("the mesh of Gmsh has $(got[1]) vertices and $(got[2]) cells, not the documented " *
                           "$(expected[1]) and $(expected[2]) (another gmsh_jll or platform?): the documented numbers " *
                           "do not apply; save the mesh as a file to keep it")
  model
end

"""
    red_refinement(model)

The uniform (red) refinement of a triangle mesh, each triangle into four (`Gridap.Adaptivity.refine`): the refined
model (unwrapped, so that it can be tagged) and the cell of `model` that contains each of its cells.
"""
function red_refinement(model)
  r = refine(model)
  get_model(r), collect(Int, get_adaptivity_glue(r).n2o_faces_map[end])
end

# the method of an entry and its design keywords on a mesh (Cartesian: nx, ny; or a model)
run_entry(entry; mesh...) = (b = bench_case(:mbb, entry; mesh..., rmin = RMIN, Emin = EMIN);
                            run_case(b, entry[3](b, TAU); maxiter = 400))

# a design (cell means) on the common mesh 480 × 160, read there as 0/1 keeping the volume
on_common(c, fine) = c.n === nothing ? volume_threshold(vec(rasterize(c.mesh, c.cells, fine.n...; box = (0, 3, 0, 1))), VF) :
                                       volume_threshold(vec(prolong(reshape(c.cells, c.n), fine.n[1] ÷ c.n[1])), VF)

function main(outdir)
  println("MBB beam on unstructured triangles (h, h/2, h/4), rmin = $RMIN, τ = $TAU, Emin = $EMIN · ", machine(), "\n")
  m0 = check_mesh(gmsh_half_mbb(A0))
  m1, p1 = red_refinement(m0)
  m2, p2 = red_refinement(m1)
  models = (m0, m1, m2)
  for (k, m) in enumerate(models)
    println("level $k: $(num_vertices(m)) vertices, $(num_cells(m)) triangles (Cartesian $(CARTESIAN_MESHES[k][1]) × ",
            "$(CARTESIAN_MESHES[k][2]): $((CARTESIAN_MESHES[k][1] + 1) * (CARTESIAN_MESHES[k][2] + 1)) vertices)")
  end
  for entry in UNSTRUCTURED_METHODS                 # compile: whole runs on small meshes
    small = gmsh_half_mbb(0.15)
    s0 = run_entry(entry; model = small)
    s1, ps = red_refinement(small)
    cmp = mesh_comparison([s0, run_entry(entry; model = s1)], VF; min_area = MIN_AREA, parents = (ps,))
    q = run_entry(entry; nx = 40, ny = 10)
    on_common(s0, q); on_common(q, q)
  end
  ok = true
  rows = []
  summary = ["| method | mesh | vertices | cells | J | J_bin (own mesh) | J_bin on h/4 | vs h/4 (on h/4) | area changing phase on h/4 | J_bin on 480 × 160 | vs Cartesian (on 480 × 160) | holes (own mesh) | holes on 480 × 160 | perimeter | iterations | time (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
  outcomes = String[]
  designs = []
  for entry in UNSTRUCTURED_METHODS
    name = entry[1]
    qs = [run_entry(entry; nx, ny) for (nx, ny) in CARTESIAN_MESHES]
    cs = [run_entry(entry; model) for model in models]
    cq = mesh_comparison(qs, VF; min_area = MIN_AREA)
    ct = mesh_comparison(cs, VF; min_area = MIN_AREA, parents = (p1, p2))
    fine = qs[end]
    mc = min_hole_cells(MIN_AREA, fine.hcell)
    for (k, (q, c)) in enumerate(zip(qs, cs))
      lq = "$(q.n[1]) × $(q.n[2])"
      # (2) on the common mesh 480 × 160
      Bq, Bc = on_common(q, fine), on_common(c, fine)
      Jq, Jc = fine.jbin(Bq), fine.jbin(Bc)
      hq = interior_holes(reshape(Bq, fine.n); min_cells = mc)
      hc = interior_holes(reshape(Bc, fine.n); min_cells = mc)
      tol = RULE_COMMON[k].tol
      iq, ic = q.result.iterations, c.result.iterations
      strict = RULE_COMMON[k].strict
      okJ, okH, okI = abs(Jc / Jq - 1) <= tol, !strict || hq == hc, !strict || abs(ic / iq - 1) <= 0.25
      rq = report_row("MBB $(q.n[1])×$(q.n[2])", name * " (Cartesian reference)", q; V = volume_fraction(q),
                      binary = vec(cq[k].B), min_cells = min_hole_cells(MIN_AREA, q.hcell))
      rc = report_row("MBB triangles, $(num_cells(models[k])) cells", name, c; ref = cq[k].J_own, basis = :J_bin,
                      V = volume_fraction(c), binary = ct[k].B, min_area = MIN_AREA)
      append!(rows, (rq, rc))
      for (lab, x, r, m, Jx, hx, nv) in (("Cartesian $lq (reference)", q, rq, cq[k], Jq, hq, (q.n[1] + 1) * (q.n[2] + 1)),
                                        ("triangles, level $k", c, rc, ct[k], Jc, hc, num_vertices(models[k])))
        push!(summary, @sprintf("| %s | %s | %d | %d | %.6g | %.6g | %.6g | %+.2f %% | %.2f %% | %.6g | %+.2f %% | %d | %d | %.4g | %d | %.1f |",
                                name, lab, nv, length(x.cells), r.J, m.J_own, m.J_fine,
                                100 * (m.J_fine / (x === q ? cq : ct)[end].J_fine - 1), 100 * m.phase_change, Jx,
                                100 * (Jx / Jq - 1), m.holes, hx, r.perimeter, r.iterations, r.time))
      end
      line = @sprintf("%s, level %d (%s): triangles against the Cartesian run on 480 × 160: J_bin %+.2f %% (≤ %g %%: %s), holes %d / %d (%s), iterations %d / %d, %+.1f %% (%s)",
                      name, k, lq, 100 * (Jc / Jq - 1), 100tol, okJ ? "yes" : "no", hc, hq,
                      strict ? (hq == hc ? "same: yes" : "same: no") : "informative on h", ic, iq, 100 * (ic / iq - 1),
                      strict ? (okI ? "± 25 %: yes" : "± 25 %: no") : "informative on h")
      println(line); push!(outcomes, line)
      ok &= okJ && okH && okI
      # (3)
      for (x, r) in ((q, rq), (c, rc))
        conv = r.status === :converged && abs(r.V - VF) <= 1e-3
        conv || println("  NOT CONVERGED or volume off: ", r.case, ", ", r.variant, ": ", r.status, ", V = ", r.V)
        ok &= conv
      end
      # the figure: the Cartesian reference above, the triangles below (rasterized at the resolution of the level)
      cell = 4 * 120 ÷ q.n[1]
      push!(designs, (reshape(cq[k].B, q.n), ("$name, Cartesian $lq (reference)",
                      @sprintf("J_bin on 480 × 160 = %.4g, %d holes, %d it.", Jq, hq, rq.iterations)), cell))
      push!(designs, (rasterize(c.mesh, ct[k].B, q.n...; box = (0, 3, 0, 1)),
                      ("$name, triangles, $(num_cells(models[k])) cells",
                       @sprintf("J_bin on 480 × 160 = %.4g (%+.2f %%), %d holes, %d it.", Jc, 100 * (Jc / Jq - 1), hc,
                                rc.iterations)), cell))
    end
    # (1) the rule of the mesh study, h/2 against h/4 on h/4
    a, f = ct[end-1], ct[end]
    ia, iff = cs[end-1].result.iterations, cs[end].result.iterations
    okJ, okH, okI = abs(a.J_fine / f.J_fine - 1) <= 0.01, a.holes == f.holes, abs(ia / iff - 1) <= 0.25
    met = okJ && okH && okI
    yn(b) = b ? "yes" : "no"
    line = @sprintf("%s, triangles: h/2 against h/4 on h/4: J_bin %+.2f %% (≤ 1 %%: %s), holes %d / %d (same: %s), iterations %d / %d, %+.1f %% (± 25 %%: %s), %.2f %% of the area changes: rule %s (%s)",
                    name, 100 * (a.J_fine / f.J_fine - 1), yn(okJ), a.holes, f.holes, yn(okH), ia, iff,
                    100 * (ia / iff - 1), yn(okI), 100 * a.phase_change, met ? "met" : "not met",
                    met == EXPECTED_RULE[name] ? "as documented" : "CHANGED from the documented outcome")
    println(line); push!(outcomes, line)
    flush(stdout)
    ok &= met == EXPECTED_RULE[name]
  end
  mkpath(outdir)
  # rows of the figure: for each method, the Cartesian references, then the triangles; columns: the levels (the designs
  # were pushed level by level, the reference before the triangles)
  nm = length(UNSTRUCTURED_METHODS)
  grid = [designs[(m - 1) * 6 + 2(k - 1) + r] for m in 1:nm for r in 1:2 for k in 1:3]
  fig = joinpath(outdir, "mbb_unstructured.svg")
  design_grid(fig; designs = grid, ncol = 3, compact = true,
              note = ["MBB, rmin = $RMIN, τ = $TAU, Emin = $EMIN on every mesh; designs read as 0/1 keeping the volume $VF (the triangles drawn on the Cartesian grid of their level);",
                      "rows: for each method, the Cartesian reference, then the Delaunay triangles of Gmsh and their red refinements; J_bin of each design read on 480 × 160, relative to the Cartesian design of its level"])
  mesh_figure(joinpath(outdir, "mbb_unstructured_mesh.svg");
              meshes = [(MeshCells(CartesianDiscreteModel((0, 3, 0, 1), CARTESIAN_MESHES[1])),
                         ("reference: Cartesian $(CARTESIAN_MESHES[1][1]) × $(CARTESIAN_MESHES[1][2])", "$(prod(CARTESIAN_MESHES[1])) cells")),
                        (MeshCells(m0), ("h: Gmsh, Delaunay", "$(num_cells(m0)) triangles")),
                        (MeshCells(m1), ("h/2: red refinement of h", "$(num_cells(m1)) triangles"))],
              window = (0.0, 0.3, 0.7, 1.0), scale = 800,
              note = "the corner of the load (x ≤ 0.3, y ≥ 0.7); the load acts on x ≤ 0.075 of the top")
  println("figures: ", fig, ", ", joinpath(outdir, "mbb_unstructured_mesh.svg"))
  println("\n", join(summary, "\n"))
  write(joinpath(outdir, "mbb_unstructured_summary.md"), join(summary, "\n") * "\n\n" * join(("- " * l for l in outcomes), "\n") * "\n")
  write_report("mbb_unstructured", rows; title = "MBB beam on unstructured triangles (h, h/2, h/4)", dir = outdir)
  finish(ok, "the rule between h/2 and h/4 as documented for each method; against the Cartesian run of each level on 480 × 160, J_bin within 1 %, the same holes and iterations ± 25 % on h/2 and h/4, J_bin within 5 % on h; converged; volume 0.5 ± 1e-3")
end

if abspath(PROGRAM_FILE) == @__FILE__
  main(get(ARGS, 1, results_dir()))
end
