# The problems of the validation cases (shared by the scripts of validation/ and by test/Validation; included by
# common.jl, not a library). Each problem has a `build_*` function, which builds it (spaces, weak forms, functionals,
# the `Optimization`) with its evaluators (`cells()`, `jbin`, …) without optimising, and `run_case(b, method)` optimises
# it; the short functions below do both, as the scripts of the existing cases use them.
#
#   build_mbb, mbb(; case = :top88 | :simpl, …)   half MBB beam, SIMP, against top88 (Andreassen et al. 2011, data/top88)
#                                                  and against SiMPL (Kim, Lazarov, Surowiec, Keith, arXiv:2411.19421)
#   build_cantilever3d, cantilever3d(; …)          3D cantilever (close to top3d), no published value
#   build_bridge, bridge(; …)                      the bridge of Takezawa et al. (2010) with the double well
#                                                  (ReactionDiffusion + DoubleWell): J = 23.3 published at 100 iterations
#   build_cantilever_dw, cantilever_dw(; …)        the cantilever 2 × 1 with the double well from hole_seed
#   build_compliance(; problem, design, …)         the compliance benchmarks with physical parameters (MBB beam with
#                                                  every method, the first stage of Kim et al. 2020, the mesh study):
#                                                  one problem (compliance_geometry), several blocks of design
#                                                  variables (design_block, BENCH_METHODS, bench_case)
#   build_mechanism(; problem, design, …)          compliant mechanisms with springs at the ports (the force inverter):
#                                                  mechanism_geometry, a linear objective that is not the compliance
#   build_heat(; problem, design, …)               steady heat conduction (a flux on the boundary, H0 of GridapTopOpt
#                                                  and the trident; a uniform source, the volume-to-point problem):
#                                                  heat_geometry; vtp_reference reads data/vtp
#
# Every build_* returns at least problem, C, Vol, z, θ, dΩ, cells (a function), jbin, monitors, n, hcell, vf, dofs.
#
# A run returns a named tuple with the result of `solve!`, the cell means of the physical field and what the fixed
# report table needs (`cells`, `n`, `hcell`, `vf`, `jbin`: see report.jl and measures.jl).
# tag the vertices and edges whose vertices all satisfy `pred` (a roller on part of an edge)
function tag_faces!(model, name, pred)
  labels = get_face_labeling(model)
  topo = get_grid_topology(model)
  coords = Gridap.Geometry.get_vertex_coordinates(topo)
  ent = Gridap.Geometry.num_entities(labels) + 1
  for d in 0:1
    f2v = Gridap.Geometry.get_faces(topo, d, 0)
    for f in 1:length(f2v)
      all(v -> pred(coords[v]), f2v[f]) && (labels.d_to_dface_to_entity[d+1][f] = ent)
    end
  end
  add_tag!(labels, name, [ent])
end

# Helmholtz filter with radius rmin (r = rmin / (2√3), Lazarov and Sigmund 2011) and, with `cellmean`, the cell mean
# of the filtered field (the xPhys of top88)
function density_chain(dΩ, rmin; cellmean = false)
  filter = HelmholtzFilter(dΩ; rmin, ls = LUSolver())
  cellmean ? CellMean(dΩ) ∘ filter : filter
end

density_map(dΩ, rmin, cellmean, ::Nothing) = density_chain(dΩ, rmin; cellmean)
density_map(dΩ, rmin, cellmean, projection) = projection ∘ density_chain(dΩ, rmin; cellmean)

design_space(model, order) = order == 0 ? TestFESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2) :
                                          TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)

"""
    build_mbb(; case, nx, ny, order = 0, vf, rmin, Emin, cellmean = false, sensitivity = :exact, init = vf)

Builds the half MBB beam with SIMP (p = 3, ν = 0.3), Helmholtz filter, no projection, volume of the physical density,
without optimising (`run_case` optimises it).
- `case = :top88`: (0, nx)×(0, ny), h = 1, plane stress, unit point load at the top-left node (the traction dual to the
  corner shape function on the first top edge), roller at the bottom-right node. With `cellmean = true` the
  formulation is that of top88 with the PDE filter.
- `case = :simpl`: (0, 3)×(0, 1), plane strain, body force (0, −1) in the disc of radius 0.05 at (0, 1), roller on the
  bottom edge for x > 3 − 1/32 (the MBB2 problem of the authors' code).
`sensitivity = :authors` replaces the exact derivative of the compliance by the one of the SiMPL code
(dohyun-cse/mfem, `topopt.cpp`), which halves the shear term: `λ tr(ε)² + μ ε:ε` instead of `λ tr(ε)² + 2μ ε:ε`.
`init`: a number or a function of the design space giving the initial values.
Returns the problem and its evaluators: `problem`, `C`, `Vol`, `θ`, `dΩ`, `cells()` (the cell means of the physical
density at the current design), `jbin` (`J_bin` of a design given by its cells, measures.jl), `jdens` (the objective
of a design given by one density per cell), `method(opt)` (the `DensityMethod` of the case), `monitors` and what the
report table needs (`n`, `hcell`, `vf`).
"""
function build_mbb(; case, nx, ny, order = 0, vf, rmin, Emin, cellmean = false, sensitivity = :exact, init = vf)
  Lx, Ly = case === :top88 ? (Float64(nx), Float64(ny)) : (3.0, 1.0)
  h = Lx / nx
  model = CartesianDiscreteModel((0, Lx, 0, Ly), (nx, ny))
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "sym", [1, 3, 7])
  add_tag_from_tags!(labels, "top", [3, 6])
  case === :top88 ? add_tag_from_tags!(labels, "roller", [2]) :
                    tag_faces!(model, "roller", x -> x[2] < 1e-9 && x[1] > 3 - 1 / 32 - 1e-9)
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2)
  Γ = BoundaryTriangulation(model; tags = "top")
  dΓ = Measure(Γ, 2)
  Vρ = design_space(model, order)
  init isa Function && (init = init(Vρ))
  z, x, θ = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init, map = density_chain(dΩ, rmin; cellmean))
  ν = 0.3
  λ = case === :top88 ? ν / (1 - ν^2) : ν / ((1 + ν) * (1 - 2ν))
  μ = 1 / (2(1 + ν))
  E(ρ) = Emin + ρ^3 * (1 - Emin)
  dE(ρ) = 3ρ^2 * (1 - Emin)
  σ(ε) = λ * tr(ε) * one(ε) + 2μ * ε
  sensitivity in (:exact, :authors) || throw(ArgumentError("mbb: sensitivity must be :exact or :authors"))
  σd = sensitivity === :exact ? σ : (ε -> λ * tr(ε) * one(ε) + μ * ε)     # :authors halves the shear term
  bc = BoundaryConditions(BoundaryCondition("sym", VectorValue(0.0, 0.0); mask = (true, false)),
                          BoundaryCondition("roller", VectorValue(0.0, 0.0); mask = (false, true)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  a(u, v) = ∫((E ∘ θ.ρ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  # point load: the traction dual to the corner shape function on the first top edge (∫ t N₀ = 1, ∫ t N₁ = 0)
  tp(x) = VectorValue(0.0, x[1] < h ? -(4 - 6 * x[1] / h) / h : 0.0)
  fb(x) = VectorValue(0.0, x[1]^2 + (x[2] - 1)^2 < 0.05^2 ? -1.0 : 0.0)
  l = case === :top88 ? (v -> ∫(tp ⋅ v)dΓ) : (v -> ∫(fb ⋅ v)dΩ)
  J = case === :top88 ? ((u, θ) -> ∫(tp ⋅ u)dΓ) : ((u, θ) -> ∫(fb ⋅ u)dΩ)
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((dE ∘ θ.ρ) * (ε(p) ⊙ (σd ∘ ε(u))) * δ)dΩ)))
  C = Functional(J, S; dJdu = SelfAdjoint(), scale = 1.0)
  Vol = Volume(θ, dΩ; max_fraction = vf)
  problem = Optimization(z; objective = C, constraints = (volume = Vol,))
  form = (Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  V0 = design_space(model, 0)
  jbin = binary_evaluator(form, l, U, V, V0; Emin)
  jdens = density_evaluator(form, l, U, V, V0; Emin)          # J of a design given by one density per cell
  cells = () -> cell_means(θ, dΩ, h * Ly / ny)    # the filtered field is current after solve! (no refresh needed)
  method = opt -> DensityMethod(opt; metric = LumpedMass(dΩ))     # OC uses it only for the stationarity measure
  (; problem, C, Vol, z, θ, dΩ, cells, jbin, jdens, method, monitors = (grey = Grey(θ, dΩ),), nx, ny, n = (nx, ny),
     hcell = (h, Ly / ny), vf, dofs = num_free_dofs(U))
end

"""
    run_case(b, method; maxiter, verbose = 0, stop = :default, monitors = b.monitors, kwargs...)

Optimises the problem `b.problem` of a case built by a `build_*` function with `method` (`stop = :default`: the
default criteria of `solve!`; other keywords go to `solve!`). Returns `b` with `result`, `time` (seconds of `solve!`)
and `cells` (the cell means of the physical field at the final design, a vector) in place of the function.
"""
function run_case(b, method; maxiter, verbose = 0, stop = :default, monitors = b.monitors, kwargs...)
  kw = stop === :default ? (;) : (; stop)
  t = @elapsed r = solve!(b.problem, method; maxiter, verbose, monitors, kw..., kwargs...)
  merge(b, (; result = r, time = t, cells = b.cells()))
end

"""
    mbb(; case, nx, ny, order = 0, opt = OC(), vf, rmin, Emin, maxiter = 2000, stop = :default, cellmean = false,
        sensitivity = :exact, check = false, verbose = 0)

`build_mbb` and `run_case` with `DensityMethod(opt)`; the cell means are also in `ρ`. With `check = true` returns
the report of `check_consistency` (from a non-uniform design) instead of optimising.
"""
function mbb(; case, nx, ny, order = 0, opt = OC(), vf, rmin, Emin, maxiter = 2000, stop = :default, cellmean = false,
             sensitivity = :exact, check = false, verbose = 0)
  init = check ? (V -> [0.2 + 0.3 * abs(sin(2.3i)) for i in 1:num_free_dofs(V)]) : vf
  b = build_mbb(; case, nx, ny, order, vf, rmin, Emin, cellmean, sensitivity, init)
  check && return check_consistency(b.C, b.Vol)
  c = run_case(b, b.method(opt); maxiter, verbose, stop)
  merge(c, (; ρ = c.cells))
end

"""
    vtp_reference(n)

The reference of `data/vtp` (the volume-to-point problem on `n × n` cells solved by the reference driver in Octave,
the formulation of the row "P0, cell mean, OC as top88"): the history `J` (the objective of the design before the
update of each iteration), its iterations, the final physical design `xPhys` as cell values in Gridap's order (x
fastest, y upwards), the filter radius `rmin` of the run and `Jfinal`, the J of the final design printed by the
driver (the history ends with the J before the last update). See `data/vtp/README.md`.
"""
function vtp_reference(n)
  haskey(VTP_REFERENCE, n) ||
    throw(ArgumentError("vtp_reference: data/vtp has the meshes $(join(sort!(collect(keys(VTP_REFERENCE))), ", ")), not $n"))
  dir = joinpath(@__DIR__, "..", "data", "vtp")
  rows = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(dir, "vtp_$(n)x$(n)_hist.csv"))[2:end]]
  x = parse.(Float64, readlines(joinpath(dir, "vtp_$(n)x$(n)_xPhys.csv")))
  (; J = [r[2] for r in rows], iterations = length(rows), xPhys = x, VTP_REFERENCE[n]...)
end
"the runs of data/vtp: filter radius (domain units, 2 cells) and the J of the final design printed by the driver (README)"
const VTP_REFERENCE = Dict(40 => (; rmin = 0.05, Jfinal = 3.6577841351), 100 => (; rmin = 0.02, Jfinal = 3.2604216988))

"""
    top88_reference(nx, ny)

The reference of `data/top88` (top88.m of Andreassen et al. 2011 run in Octave, density filter ft = 2): the history
`c` printed by the code, its iterations and the final physical design `xPhys` as cell values in Gridap's order
(x fastest, y upwards). See `data/top88/README.md`.
"""
function top88_reference(nx, ny)
  dir = joinpath(@__DIR__, "..", "data", "top88")
  rows = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(dir, "top88_$(nx)x$(ny)_hist.csv"))[2:end]]
  x = parse.(Float64, readlines(joinpath(dir, "top88_$(nx)x$(ny)_xPhys.csv")))
  # the array of top88 is nely × nelx, column-major, row 1 at the top
  (; c = [r[2] for r in rows], iterations = length(rows), xPhys = vec(permutedims(reverse(reshape(x, ny, nx), dims = 1))))
end

"""
    build_cantilever3d(; n = (24, 12, 12), order = 0, vf = 0.3, init = vf)

3D cantilever (0, 2)×(0, 1)×(0, 1), clamped at x = 0, downward traction on the bottom strip (z < h) of the face x = 2
(a strip of height h, close to top3d); SIMP p = 3, Emin = 1e-9, ν = 0.3, Helmholtz filter with rmin = 2.5h, no
projection, volume fraction `vf`. Builds the problem without optimising; returns what `build_mbb` returns (no
`jdens`).
"""
function build_cantilever3d(; n = (24, 12, 12), order = 0, vf = 0.3, init = vf)
  model = CartesianDiscreteModel((0, 2, 0, 1, 0, 1), n)
  h = 2 / n[1]
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "clamp", [1, 3, 5, 7, 13, 15, 17, 19, 25])
  add_tag_from_tags!(labels, "load", [26])
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2)
  Γ = BoundaryTriangulation(model; tags = "load")
  dΓ = Measure(Γ, 2)
  Vρ = design_space(model, order)
  init isa Function && (init = init(Vρ))
  z, x, θ = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init, map = density_chain(dΩ, 2.5h))
  Emin, ν = 1e-9, 0.3
  λ, μ = ν / ((1 + ν) * (1 - 2ν)), 1 / (2(1 + ν))
  E(ρ) = Emin + ρ^3 * (1 - Emin)
  dE(ρ) = 3ρ^2 * (1 - Emin)
  σ(ε) = λ * tr(ε) * one(ε) + 2μ * ε
  t(x) = VectorValue(0.0, 0.0, x[3] < h ? -1.0 : 0.0)
  bc = BoundaryConditions(BoundaryCondition("clamp", VectorValue(0.0, 0.0, 0.0)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{3,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  a(u, v) = ∫((E ∘ θ.ρ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  l(v) = ∫(t ⋅ v)dΓ
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((dE ∘ θ.ρ) * (ε(p) ⊙ (σ ∘ ε(u))) * δ)dΩ)))
  C = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = 1.0)
  Vol = Volume(θ, dΩ; max_fraction = vf)
  problem = Optimization(z; objective = C, constraints = (volume = Vol,))
  jbin = binary_evaluator((Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ, l, U, V, design_space(model, 0); Emin)
  cells = () -> cell_means(θ, dΩ, h^3)
  method = opt -> DensityMethod(opt; metric = LumpedMass(dΩ))     # OC uses it only for the stationarity measure
  (; problem, C, Vol, z, θ, dΩ, cells, jbin, method, monitors = (grey = Grey(θ, dΩ),), dofs = num_free_dofs(U), n,
     hcell = (h, h, h), vf)
end

"""
    cantilever3d(; n = (24, 12, 12), order = 0, opt = OC(), vf = 0.3, maxiter = 300, stop = :default, check = false,
                 verbose = 0)

`build_cantilever3d` and `run_case` with `DensityMethod(opt)`; also returns the cell means as an array `ρ` and the
asymmetry in y. With `check = true` returns the report of `check_consistency` instead of optimising.
"""
function cantilever3d(; n = (24, 12, 12), order = 0, opt = OC(), vf = 0.3, maxiter = 300, stop = :default,
                      check = false, verbose = 0)
  init = check ? (V -> [0.2 + 0.3 * abs(sin(2.3i)) for i in 1:num_free_dofs(V)]) : vf
  b = build_cantilever3d(; n, order, vf, init)
  check && return check_consistency(b.C, b.Vol)
  c = run_case(b, b.method(opt); maxiter, verbose, stop)
  ρ = reshape(c.cells, n)
  merge(c, (; ρ, asymmetry = maximum(abs, ρ .- reverse(ρ, dims = 2))))
end

# The seed of Takezawa et al. (2010) for the bridge (their Fig. 9a): rows of rectangular holes 0.2 × 0.1, every 1/6 in
# height, 0.4 apart, alternate rows shifted by 0.2 (values 0 in the holes, 1 elsewhere)
function takezawa_bridge_seed(V)
  f(x) = begin
    k = round(Int, x[2] * 6)
    abs(x[2] - k / 6) <= 0.05 + 1e-9 || return 1.0
    xs = isodd(k) ? x[1] - 0.2 : x[1]
    abs(xs - 0.4 * round(xs / 0.4)) <= 0.1 + 1e-9 ? 0.0 : 1.0
  end
  collect(get_free_dof_values(interpolate(f, V)))
end

"""
    build_bridge(; nx = 200, ny = nx ÷ 2, seed = :hex)

The bridge of Takezawa, Nishiwaki and Kitamura (2010, Section 5.2), built without optimising: domain 2 × 1, roller at
(0, 0), pin at (2, 0), unit point load downwards at (1, 0), plane stress (E = 1, ν = 0.3), volume fraction 0.3,
`k(φ) = max(φ³, 1e-5)`, a density φ ∈ [0, 1] from `seed`: `:hex` (`hole_seed(…; radius = 0.1, spacing = 0.4)`, the
default pattern) or `:takezawa` (their rectangles, `takezawa_bridge_seed`). Returns the problem, `cells()`, `jbin` and
what the report table needs.
"""
function build_bridge(; nx = 200, ny = nx ÷ 2, seed = :hex)
  h = 2 / nx
  model = CartesianDiscreteModel((0, 2, 0, 1), (nx, ny))
  labels = get_face_labeling(model)
  add_tag_from_tags!(labels, "roller", [1])
  add_tag_from_tags!(labels, "pin", [2])
  add_tag_from_tags!(labels, "bottom", [1, 2, 5])
  add_tag_from_vertex_filter!(labels, "load", model, x -> abs(x[1] - 1) < 1e-9 && x[2] < 1e-9)
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 4)
  dΓ = Measure(BoundaryTriangulation(model; tags = "bottom"), 2)
  bc = BoundaryConditions(BoundaryCondition("roller", VectorValue(0.0, 0.0); mask = (false, true)),
                          BoundaryCondition("pin", VectorValue(0.0, 0.0)))
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
  tags = ("roller", "pin", "load")
  φ0 = seed === :takezawa ? takezawa_bridge_seed(Vφ) :
       seed === :hex ? hole_seed(Vφ; bounds = (0.0, 1.0), radius = 0.1, spacing = 0.4, exclude = tags, connect = tags,
                                 width = 2h) : throw(ArgumentError("bridge: seed must be :takezawa or :hex"))
  z = OptVariables(φ = FieldVariable(Vφ; bounds = (0.0, 1.0), init = φ0))
  x = DesignFields(z)
  θ = PhysicalFields(x; χ = :φ)
  ν = 0.3
  λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
  σ(e) = λ * tr(e) * one(e) + 2μ * e
  k(φ) = max(φ^3, 1e-5)
  dk(φ) = φ^3 > 1e-5 ? 3φ^2 : 0.0
  # unit point load at (1, 0) as in Takezawa et al. (it reproduces their J = 23.3 on 200 × 100, so it is kept here;
  # examples/bridge_dw.jl spreads the load over a fixed width instead): the traction dual to the shape function of
  # that node on the edge [1, 1 + h]
  t(x) = VectorValue(0.0, (1 - 1e-12 <= x[1] <= 1 + h + 1e-12) ? -(4 - 6 * (x[1] - 1) / h) / h : 0.0)
  a(u, v) = ∫((k ∘ θ.χ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  S = StateOperator(StaticLinearModel(v -> ∫(t ⋅ v)dΓ, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((dk ∘ θ.χ) * (ε(p) ⊙ (σ ∘ ε(u))) * δ)dΩ)))
  C = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = 1.0)
  Vol = Volume(θ, dΩ; max_fraction = 0.3)
  problem = Optimization(z; objective = C, constraints = (volume = Vol,))
  V0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
  # the refresh of the fields with the internal update_fields! (kept: the snapshots call it during the optimisation, where
  # evaluating the volume, as build_compliance does, would touch its counters; the references were measured with it)
  cells = () -> (HyperShape.update_fields!(θ, problem.ctx); collect(assemble_vector(v -> ∫(θ.χ * v)dΩ, V0)) ./ (h * h))
  jbin = binary_evaluator((Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ, v -> ∫(t ⋅ v)dΓ, U, V, V0; Emin = 1e-5)
  (; problem, C, Vol, z, θ, dΩ, cells, jbin, monitors = (;), nx, ny, n = (nx, ny), hcell = (h, 1 / ny), vf = 0.3,
     dofs = num_free_dofs(U))
end

"""
    bridge(; nx = 200, ny = nx ÷ 2, seed = :hex, method = :default, κ = 1e-5, maxiter = 100,
           stop = nothing, snapshots = (), verbose = 0)

`build_bridge` and `run_case` with the double well. Published: J = 23.3 at 100 iterations with κ = 1e-5 on their
200 × 100 grid.
- `seed`: `:hex` or `:takezawa` (only for the comparison with the published 23.3 on 200 × 100).
- `method`: `:default` (`ReactionDiffusion(; τ, reaction = DoubleWell())`, scheme (c)) or `:takezawa2010` (the
  settings of the paper, `ReactionDiffusion(; τ, TAKEZAWA2010...)`, presets.jl).
- `κ`: the diffusion `τ ℓ²` (`τ = κ/|D|`), a physical parameter (the same on every mesh). With a point load the
  compliance grows like `log(1/h)`: values on different meshes are not comparable.
`snapshots`: iterations whose cell means are kept (`snaps[k]`); other keywords go to the method (`ReactionDiffusion`),
`solve_kwargs` to `solve!`. Returns the result, the cell means, the interior holes,
the asymmetry `maxᵢ |χ − mirror(χ)|` of the cell means about x = 1, the fraction of cells whose phase (χ ≥ ½) differs
from the mirror one (`asymmetry_phase`; rounding breaks the symmetry and the evolution amplifies it: the designs are
symmetric up to a few cells, not to rounding) and the time.
"""
function bridge(; nx = 200, ny = nx ÷ 2, seed = :hex, method = :default, κ = 1e-5, maxiter = 100,
                stop = nothing, snapshots = (), verbose = 0, solve_kwargs = (;), kwargs...)
  b = build_bridge(; nx, ny, seed)
  τ = κ / 2                  # ℓ² = |D| = 2 (τ, not κ = …: the references were measured with this τ, bit for bit)
  m = method === :default ? ReactionDiffusion(; τ, merge((; reaction = DoubleWell()), kwargs)...) :
      method === :takezawa2010 ? ReactionDiffusion(; τ, TAKEZAWA2010..., kwargs...) :
      throw(ArgumentError("bridge: method must be :default or :takezawa2010"))
  snaps = Dict{Int,Vector{Float64}}()
  0 in snapshots && (snaps[0] = b.cells())
  mon = isempty(snapshots) ? (;) : (snap = _Snapshots(Set{Int}(snapshots), snaps, b.cells, Ref(0)),)
  c = run_case(b, m; maxiter, verbose, stop, monitors = mon, solve_kwargs...)
  χ = c.cells
  M = reshape(χ, nx, ny)
  P = M .>= 0.5
  merge(c, (; χ, holes = interior_holes(χ, nx, ny), asymmetry = maximum(abs, M .- reverse(M, dims = 1)),
              asymmetry_phase = count(P .!= reverse(P, dims = 1)) / length(P), volume = sum(χ) / (nx * ny), snaps))
end

"""
    build_cantilever_dw(; nx = 200, ny = nx ÷ 2)

The cantilever 2 × 1 with the double well, built without optimising: clamped at x = 0, a unit traction downwards on
x = 2, |y − ½| ≤ 0.1, plane stress (E = 1, ν = 0.3), volume fraction 0.5, `k(φ) = max(φ³, 1e-5)`, a density
φ ∈ [0, 1] from `hole_seed(…; radius = 0.1, spacing = 0.4)` (`:hex`).
"""
function build_cantilever_dw(; nx = 200, ny = nx ÷ 2)
  h = 2 / nx
  (; model, Ω, dΓ, bc) = compliance_geometry(:cantilever, nx, ny)        # the cantilever of the bank (its geometry)
  dΩ = Measure(Ω, 4)
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
  tags = ("clamp", "load")
  φ0 = hole_seed(Vφ; bounds = (0.0, 1.0), radius = 0.1, spacing = 0.4, exclude = tags, connect = tags, width = 2h)
  z = OptVariables(φ = FieldVariable(Vφ; bounds = (0.0, 1.0), init = φ0))
  θ = PhysicalFields(DesignFields(z); χ = :φ)
  ν = 0.3
  λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
  σ(e) = λ * tr(e) * one(e) + 2μ * e
  k(φ) = max(φ^3, 1e-5)
  dk(φ) = φ^3 > 1e-5 ? 3φ^2 : 0.0
  t = VectorValue(0.0, -1.0)
  a(u, v) = ∫((k ∘ θ.χ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  S = StateOperator(StaticLinearModel(v -> ∫(t ⋅ v)dΓ, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((dk ∘ θ.χ) * (ε(p) ⊙ (σ ∘ ε(u))) * δ)dΩ)))
  C = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = 1.0)
  Vol = Volume(θ, dΩ; max_fraction = 0.5)
  problem = Optimization(z; objective = C, constraints = (volume = Vol,))
  V0 = FESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
  cells = () -> (HyperShape.update_fields!(θ, problem.ctx); collect(assemble_vector(v -> ∫(θ.χ * v)dΩ, V0)) ./ (h * h))
  jbin = binary_evaluator((Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ, v -> ∫(t ⋅ v)dΓ, U, V, V0; Emin = 1e-5)
  (; problem, C, Vol, z, θ, dΩ, cells, jbin, monitors = (;), nx, ny, n = (nx, ny), hcell = (h, 1 / ny), vf = 0.5,
     dofs = num_free_dofs(U))
end

"""
    cantilever_dw(; nx = 200, ny = nx ÷ 2, κ = 1e-5, maxiter = 300, stop = :default, verbose = 0, io = stdout, kwargs...)

`build_cantilever_dw` and `run_case` with `ReactionDiffusion(; τ = κ/|D|, reaction = DoubleWell(; kwargs...))`
(`T = 25` per iteration by default). `κ` is physical: the case of the study of mesh independence
(`validation/mesh_double_well.jl`). Returns the result, the cell means, the interior holes, the volume and the time.
"""
function cantilever_dw(; nx = 200, ny = nx ÷ 2, κ = 1e-5, maxiter = 300, stop = :default, verbose = 0, io = stdout, kwargs...)
  b = build_cantilever_dw(; nx, ny)
  m = ReactionDiffusion(; τ = κ / 2, reaction = DoubleWell(; kwargs...))          # ℓ² = |D| = 2
  c = run_case(b, m; maxiter, verbose, stop, io)
  χ = c.cells
  merge(c, (; χ, holes = interior_holes(χ, nx, ny), volume = sum(χ) / (nx * ny)))
end

# a monitor that keeps the cell means at the iterations asked
struct _Snapshots{F}
  at::Set{Int}
  snaps::Dict{Int,Vector{Float64}}
  cells::F
  k::Base.RefValue{Int}
end
function HyperShape.Methods.monitor_value(s::_Snapshots)
  s.k[] += 1
  s.k[] in s.at && (s.snaps[s.k[]] = s.cells())
  0.0
end

# ---------------------------------------------------------------------------------------------------------------------
# The compliance benchmarks of the bank (MBB beam with every method, the first stage of Kim et al. 2020, the mesh
# study): one problem with physical parameters, several blocks of design variables. Only the block of variables and
# the method change between the runs of a problem; the geometry, the loads, the mesh, the volume and the lengths (the
# filter radius, τ) are those of the problem.

"""
    compliance_geometry(problem, nx, ny)
    compliance_geometry(problem, model)

The geometry, supports and load of a compliance benchmark (E = 1 in the solid), with the load and the supports spread
over widths that are physical (the same on every mesh, a multiple of the cell size: checked), on the Cartesian mesh of
`nx × ny` cells or on a 2D `model` of the domain with any cells (unstructured triangles: it needs vertices at the ends
of the load and of the supports; the tags are set by coordinates, once per model):
- `:mbb`: half MBB beam (0, 3)×(0, 1), plane stress, ν = 0.3, symmetry u₁ = 0 on x = 0, roller u₂ = 0 on the bottom for
  x ≥ 3 − 0.075, a total force (0, −1) spread over the top for x ≤ 0.075; volume fraction 0.5.
- `:cantilever`: (0, 2)×(0, 1), plane stress, ν = 0.3, clamped on x = 0, a unit traction (0, −1) on x = 2 for
  |y − ½| ≤ 0.1; volume fraction 0.5 (the cantilever of `cantilever_dw`).
- `:kim2020`: the half MBB beam of Kim, Kim, Choi and Yoon (2020, Struct. Multidiscip. Optim. 62:439, Listings 4 and
  5): (0, 3)×(0, 1), plane strain (λ = Eν/((1 + ν)(1 − 2ν))), ν = 0.33, u₁ = 0 on x = 0, u₂ = 0 on the bottom for
  x ≥ 3 − 3/160, a traction (0, −1) on the top for x ≤ 3/160 (their 1e4 with E₀ = 2e11: their compliance is this one
  times f²/E₀ = 5e-4); volume fraction 0.45.
Returns the model, the triangulation, the boundary conditions, the load measure and traction, the Lamé constants, the
volume fraction, the size of the domain, the width of the load and the mesh `n` (`nothing` on a model).
"""
function compliance_geometry(problem, nx::Integer, ny::Integer)
  L = _compliance_size(problem)
  model = L == (3.0, 1.0) ? CartesianDiscreteModel((0, 3, 0, 1), (nx, ny)) : CartesianDiscreteModel((0, 2, 0, 1), (nx, ny))
  merge(_compliance_geometry(problem, model, "$(nx)×$(ny)"), (; n = (nx, ny)))
end
function compliance_geometry(problem, model::DiscreteModel)
  L = _compliance_size(problem)
  X = Gridap.Geometry.get_vertex_coordinates(get_grid_topology(model))
  box = (extrema(x -> x[1], X)..., extrema(x -> x[2], X)...)
  all(abs.(box .- (0, L[1], 0, L[2])) .<= 1e-9) ||
    throw(ArgumentError("compliance_geometry: the model of $problem must cover (0, $(L[1])) × (0, $(L[2])), it covers $box"))
  merge(_compliance_geometry(problem, model, "a mesh of $(num_cells(model)) cells"), (; n = nothing))
end

function _compliance_size(problem)
  problem in (:mbb, :kim2020) && return (3.0, 1.0)
  problem === :cantilever && return (2.0, 1.0)
  throw(ArgumentError("compliance_geometry: problem must be :mbb, :cantilever or :kim2020, got $problem"))
end

# tag the vertices (and the faces between them) of the model that satisfy each predicate, unless the model has the tag
# (a model of Gmsh is built once and used by several problems; Gridap cannot merge a tag twice)
function _tag_once!(model, tags)
  labels = get_face_labeling(model)
  for (name, f) in tags
    name in labels.tag_to_name || add_tag_from_vertex_filter!(labels, name, model, f)
  end
end

function _compliance_geometry(problem, model, mesh)
  L = _compliance_size(problem)
  if problem === :mbb || problem === :kim2020
    w = problem === :mbb ? 0.075 : 3 / 160
    ν, vf, plane = problem === :mbb ? (0.3, 0.5, :stress) : (0.33, 0.45, :strain)
    _tag_once!(model, ("load" => (x -> x[2] > 1 - 1e-9 && x[1] < w + 1e-9),
                       "roller" => (x -> x[2] < 1e-9 && x[1] > 3 - w - 1e-9), "sym" => (x -> x[1] < 1e-9)))
    bc = BoundaryConditions(BoundaryCondition("sym", VectorValue(0.0, 0.0); mask = (true, false)),
                            BoundaryCondition("roller", VectorValue(0.0, 0.0); mask = (false, true)))
    t = VectorValue(0.0, problem === :mbb ? -1 / w : -1.0)
  else
    w, ν, vf, plane = 0.2, 0.3, 0.5, :stress
    _tag_once!(model, ("clamp" => (x -> x[1] < 1e-9), "load" => (x -> x[1] > 2 - 1e-9 && abs(x[2] - 0.5) <= 0.1 + 1e-9)))
    bc = BoundaryConditions(BoundaryCondition("clamp", VectorValue(0.0, 0.0)))
    t = VectorValue(0.0, -1.0)
  end
  Ω = Triangulation(model)
  dΓ = Measure(BoundaryTriangulation(model; tags = "load"), 2)
  # a load on a width that is not a multiple of the cell size would act on a different width (or on none)
  abs(sum(∫(1.0)dΓ) - w) <= 1e-9 * w ||
    throw(ArgumentError("compliance_geometry: the load of $problem on $mesh acts on $(sum(∫(1.0)dΓ)), not on $w"))
  λ = plane === :stress ? ν / (1 - ν^2) : ν / ((1 + ν) * (1 - 2ν))
  μ = 1 / (2(1 + ν))
  (; model, Ω, bc, dΓ, t, λ, μ, vf, L, w)
end

"""
    design_block(model, design; vf, order = nothing, rmin = nothing, Emin, init = nothing, volume_scale = nothing,
                 cellmean = false, projection = nothing)

A block of design variables on `model` with its material law and its volume constraint, independent of the physics:
- `design = :density`: a density (P0 with `order = 0`, the default, P1 with `order = 1`) in [0, 1], the Helmholtz
  filter of radius `rmin` (domain units, required), SIMP `E = Emin + (1 − Emin) ρ³`; for `DensityMethod(OC())` and
  `DensityMethod(SiMPL())`.
- `design = :levelset`: a level set φ ∈ [−1, 1] (P1, solid start) read through `Ersatz()`, `E = Emin + (1 − Emin) χ`;
  for `ReactionDiffusion` (the reaction–diffusion level set).
- `design = :rd_density`: a density φ ∈ [0, 1] (P1, start `init`, default the volume fraction) read as it is, SIMP;
  for `ReactionDiffusion` (the reaction–diffusion density).
`order`, `rmin` and `cellmean` are only for `:density` (an error elsewhere: they would be ignored). With
`cellmean = true` the physical density is the cell mean of the filtered field (`CellMean(dΩ) ∘ HelmholtzFilter`, the
`xPhys` of top88 and of the reference code of the volume-to-point problem). `volume_scale`: the scale of the `Volume`
(default: its own, the target volume `vf |Ω|`). `projection`: a map applied after the filter (and the cell mean),
such as a `TanhProjection` whose β a `Continuation` raises (only for `:density`). Returns `z`, `θ`, `dΩ` (the measure of the weak forms),
`E`, `dE` (the law of the material `θ.χ` and its derivative), `Vol` and `vscale`.
"""
function design_block(model, design; vf, order = nothing, rmin = nothing, Emin, init = nothing, volume_scale = nothing,
                      cellmean = false, projection = nothing)
  Ω = Triangulation(model)
  design === :density || (order === nothing && rmin === nothing && !cellmean && projection === nothing) ||
    throw(ArgumentError("design_block: order, rmin, cellmean and projection are only for design = :density (got design = $design)"))
  vkw = volume_scale === nothing ? (;) : (; scale = volume_scale)
  simp = (ρ -> Emin + ρ^3 * (1 - Emin)), (ρ -> 3ρ^2 * (1 - Emin))
  if design === :density
    rmin === nothing && throw(ArgumentError("design_block: design = :density needs the filter radius rmin"))
    dΩ = Measure(Ω, 2)
    z, x, θ = single_field_design(:χ, design_space(model, something(order, 0)); bounds = (0.0, 1.0),
                                  init = something(init, vf), map = density_map(dΩ, rmin, cellmean, projection))
    E, dE = simp
    Vol = Volume(θ, dΩ; max_fraction = vf, vkw...)
  elseif design === :levelset
    z = OptVariables(φ = FieldVariable(design_space(model, 1); bounds = (-1.0, 1.0), init = something(init, 1.0)))
    θ = PhysicalFields(DesignFields(z); χ = :φ => Ersatz())
    dm = design_measures(θ; degree = 4)
    dΩ = dm.domain
    E, dE = (χ -> Emin + χ * (1 - Emin)), (χ -> 1 - Emin)
    Vol = Volume(θ, dm; max_fraction = vf, vkw...)
  elseif design === :rd_density
    z = OptVariables(φ = FieldVariable(design_space(model, 1); bounds = (0.0, 1.0), init = something(init, vf)))
    θ = PhysicalFields(DesignFields(z); χ = :φ)
    dΩ = Measure(Ω, 4)
    E, dE = simp
    Vol = Volume(θ, dΩ; max_fraction = vf, vkw...)
  else
    throw(ArgumentError("design_block: design must be :density, :levelset or :rd_density, got $design"))
  end
  vscale = volume_scale === nothing ? vf * sum(∫(1.0)Measure(Ω, 2)) : Float64(volume_scale)
  (; z, θ, dΩ, E, dE, Vol, vscale)
end

"""
    build_compliance(; problem, design, nx, ny, Emin = 1e-3, design_kwargs...)
    build_compliance(; problem, design, model, Emin = 1e-3, design_kwargs...)

A compliance benchmark: the geometry, supports and load of `compliance_geometry(problem, nx, ny)` (a Cartesian mesh)
or `compliance_geometry(problem, model)` (a 2D model of the domain with any cells), plane elasticity with `E = 1` in
the solid, and the block of design variables `design_block(model, design; Emin, design_kwargs...)` (`order`, `rmin`,
`init`, `volume_scale`), built without optimising (`run_case(b, method)` optimises it). Returns the keys common to
every `build_*` (`problem`, `C`, `Vol`, `z`, `θ`, `dΩ`, `cells()`: the cell means of the physical field at the current
design, `jbin`: `J_bin` of a design given by its cells, measures.jl, `monitors`: the grey of the physical field, `n`,
`hcell`, `vf`, `dofs`) and the geometry, `kind`, `design` and `vscale`. On a `model`, `n` and `hcell` are `nothing`
and `mesh` holds its cells (`MeshCells`: areas and neighbours, for the measures weighted by area).
"""
function build_compliance(; problem, design, nx = nothing, ny = nothing, model = nothing, Emin = 1e-3, design_kwargs...)
  (model === nothing) == (nx !== nothing && ny !== nothing) ||
    throw(ArgumentError("build_compliance: give either nx and ny (a Cartesian mesh) or a model"))
  g = model === nothing ? compliance_geometry(problem, nx, ny) : compliance_geometry(problem, model)
  (; Ω, bc, dΓ, t, λ, μ, vf) = g
  (; z, θ, dΩ, E, dE, Vol, vscale) = design_block(g.model, design; vf, Emin, design_kwargs...)
  σ = e -> λ * tr(e) * one(e) + 2μ * e
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  a = (u, v) -> ∫((E ∘ θ.χ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ
  l = v -> ∫(t ⋅ v)dΓ
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, q) -> (δ -> ∫((dE ∘ θ.χ) * (ε(q) ⊙ (σ ∘ ε(u))) * δ)dΩ)))
  C = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = 1.0)
  prob = Optimization(z; objective = C, constraints = (volume = Vol,))
  V0 = design_space(g.model, 0)
  dΩ2, dΩ4 = Measure(Ω, 2), Measure(Ω, 4)
  # the cell areas: one number on a Cartesian mesh (as before), the area of each cell on a model
  hcell = model === nothing ? g.L ./ g.n : nothing
  mesh = model === nothing ? nothing : MeshCells(g.model)
  area = model === nothing ? prod(hcell) : mesh.area
  # the cell means of the physical field at the current design (the volume refreshes the fields: public API)
  cells = () -> (functional_value(Vol, prob.ctx); collect(assemble_vector(v -> ∫(θ.χ * v)dΩ4, V0)) ./ area)
  jbin = binary_evaluator((Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ2, l, U, V, V0; Emin)
  (; g..., problem = prob, C, Vol, z, θ, dΩ, cells, jbin, monitors = (grey = Grey(θ, dΩ),), hcell, kind = problem,
     design, vscale, dofs = num_free_dofs(U), (model === nothing ? (;) : (; mesh))...)
end

"the volume fraction that the constraint of a run of `build_compliance`, `build_mechanism` or `build_heat` sees (any scale of the volume)"
volume_fraction(c) = c.vf + c.result.history.constraints.volume[end] * c.vscale / prod(c.L)   # g = (V − vf)|Ω|/s

# ---------------------------------------------------------------------------------------------------------------------
# Compliant mechanisms: a unit input force on a port, springs on the input and output ports, and the objective the mean
# displacement of the output port along a direction (negative: the mechanism inverts the motion). The force inverter
# today. A gripper (Amstutz and Andrä 2006 on the geometry of Swan) will need more than another case of
# mechanism_geometry: its notch between the jaws is either not meshed (then `cells()`, `hcell`, the reshapes of the
# report, `volume_fraction`, `prolong` and the figures, which assume the whole Cartesian grid, need the active cells)
# or a frozen void zone of the design (which `design_block` does not have); to be decided with the gripper.

"""
    mechanism_geometry(problem, nx, ny)

The geometry, supports and ports of a compliant mechanism (E = 1 in the solid, plane stress, ν = 0.3), with the ports
and supports on physical widths (a multiple of the cell size: checked):
- `:inverter`: the force inverter on the upper half of the unit square, (0, 1) × (0, ½), symmetry u₂ = 0 on y = 0,
  clamped on x = 0 for y ≥ 0.45; input port x = 0, y ≤ 0.05 (force along +x), output port x = 1, y ≤ 0.05 (the
  displacement along +x is measured); volume fraction 0.3.
Returns the model, the triangulation, the boundary conditions, the measures of the ports `dΓin`, `dΓout`, the
directions of the input force and of the measured displacement `din`, `dout`, the widths of the ports `win`, `wout`,
the Lamé constants, the volume fraction, the size of the domain and the mesh.
"""
function mechanism_geometry(problem, nx, ny)
  problem === :inverter || throw(ArgumentError("mechanism_geometry: problem must be :inverter, got $problem"))
  L, w, ν, vf = (1.0, 0.5), 0.05, 0.3, 0.3
  model = CartesianDiscreteModel((0, 1, 0, 0.5), (nx, ny))
  labels = get_face_labeling(model)
  add_tag_from_vertex_filter!(labels, "in", model, x -> x[1] < 1e-9 && x[2] < w + 1e-9)
  add_tag_from_vertex_filter!(labels, "out", model, x -> x[1] > 1 - 1e-9 && x[2] < w + 1e-9)
  add_tag_from_vertex_filter!(labels, "clamp", model, x -> x[1] < 1e-9 && x[2] > 0.5 - w - 1e-9)
  add_tag_from_vertex_filter!(labels, "sym", model, x -> x[2] < 1e-9)
  bc = BoundaryConditions(BoundaryCondition("sym", VectorValue(0.0, 0.0); mask = (false, true)),
                          BoundaryCondition("clamp", VectorValue(0.0, 0.0)))
  Ω = Triangulation(model)
  dΓin = Measure(BoundaryTriangulation(model; tags = "in"), 2)
  dΓout = Measure(BoundaryTriangulation(model; tags = "out"), 2)
  for (name, dΓ) in (("input port", dΓin), ("output port", dΓout),
                     ("clamp", Measure(BoundaryTriangulation(model; tags = "clamp"), 2)))
    abs(sum(∫(1.0)dΓ) - w) <= 1e-9 * w ||
      throw(ArgumentError("mechanism_geometry: the $name of $problem on $(nx)×$(ny) is $(sum(∫(1.0)dΓ)) wide, not $w"))
  end
  λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
  e1 = VectorValue(1.0, 0.0)
  (; model, Ω, bc, dΓin, dΓout, din = e1, dout = e1, win = w, wout = w, λ, μ, vf, L, n = (nx, ny))
end

"""
    build_mechanism(; problem = :inverter, design, nx, ny, kin = 0.1, kout = 0.1, Emin = 1e-3, design_kwargs...)

A compliant mechanism: the geometry of `mechanism_geometry(problem, nx, ny)`, a unit input force spread over the
input port, springs of total stiffness `kin` and `kout` spread over the input and output ports (terms of the bilinear
form), and the objective `J = (1/wout) ∫ u ⋅ dout dΓout`, the mean displacement of the output port (minimised:
negative when the mechanism inverts the motion). Its adjoint is not the state: `AdjointProblem(SymmetricState(); …)`
(the operator is symmetric, the factorisation is reused) and `dJdu = LinearInState()`. The block of design variables
is `design_block(model, design; Emin, design_kwargs...)`. Built without optimising; returns the keys common to every
`build_*`, the geometry, `kind`, `design`, `vscale`, `kin` and `kout`; `jbin` evaluates `J` on a 0/1 design.
"""
function build_mechanism(; problem = :inverter, design, nx, ny, kin = 0.1, kout = 0.1, Emin = 1e-3, design_kwargs...)
  g = mechanism_geometry(problem, nx, ny)
  (; model, Ω, bc, dΓin, dΓout, din, dout, win, wout, λ, μ, vf) = g
  (; z, θ, dΩ, E, dE, Vol, vscale) = design_block(model, design; vf, Emin, design_kwargs...)
  σ = e -> λ * tr(e) * one(e) + 2μ * e
  V = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  ki, ko, fi, mo = kin / win, kout / wout, 1 / win, 1 / wout
  springs = (u, v) -> ∫(ki * (u ⋅ din) * (v ⋅ din))dΓin + ∫(ko * (u ⋅ dout) * (v ⋅ dout))dΓout
  a = (u, v) -> ∫((E ∘ θ.χ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ + springs(u, v)
  l = v -> ∫(fi * (v ⋅ din))dΓin
  jout = u -> ∫(mo * (u ⋅ dout))dΓout
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(SymmetricState(); sensitivity = (u, q) -> (δ -> ∫((dE ∘ θ.χ) * (ε(q) ⊙ (σ ∘ ε(u))) * δ)dΩ)))
  C = Functional((u, θ) -> jout(u), S; dJdu = LinearInState(), scale = 1.0)
  prob = Optimization(z; objective = C, constraints = (volume = Vol,))
  V0 = design_space(model, 0)
  dΩ2, dΩ4 = Measure(Ω, 2), Measure(Ω, 4)
  hcell = g.L ./ g.n
  cells = () -> (functional_value(Vol, prob.ctx); collect(assemble_vector(v -> ∫(θ.χ * v)dΩ4, V0)) ./ prod(hcell))
  jbin = binary_evaluator((Eh, u, v) -> ∫(Eh * (ε(v) ⊙ (σ ∘ ε(u))))dΩ2 + springs(u, v), l, U, V, V0; Emin, objective = jout)
  (; g..., problem = prob, C, Vol, z, θ, dΩ, cells, jbin, monitors = (grey = Grey(θ, dΩ),), hcell, kind = problem,
     design, vscale, dofs = num_free_dofs(U), kin, kout)
end

# ---------------------------------------------------------------------------------------------------------------------
# Steady heat conduction: k = kmin + (1 − kmin) ρ³ (densities) or kmin + (1 − kmin) χ (level set), T = 0 on a sink,
# J = ∫ q T, the thermal compliance (self-adjoint).

"""
    heat_geometry(problem, nx, ny)

The geometry, sink and heat load of a heat conduction benchmark on the unit square (conductivity 1 in the solid),
with the sink and the flux on physical widths (a multiple of the cell size: checked):
- `:heat_flux` (H0, the thermal problem of GridapTopOpt, Wegert et al. 2024): T = 0 on x = 0 for y ≤ 0.2 and y ≥ 0.8,
  a flux density q = 1 entering on x = 1 for |y − ½| ≤ 0.1 (total 0.2); kmin = 1e-3; volume fraction 0.4.
- `:heat_trident` (H3): T = 0 on x = 0 for |y − ½| ≤ 0.05, a total flux 1 entering through three patches of width 0.2
  at the middle of the other three sides (q = 1/0.6); kmin = 1e-3; volume fraction 0.4.
- `:heat_vtp` (volume-to-point, Bejan 1997): a uniform heat generation q = 1 in the domain (total 1), T = 0 on y = 0
  for |x − ½| ≤ 0.05, the rest insulated; a second conductor k0 = 1e-2 (contrast 100); volume fraction 0.2. With
  q = 1 on the unit square, J is the mean temperature.
Returns the model, the triangulation, the boundary conditions, the measure `dq` and the density `q` of the heat load
(`source`: `:boundary` or `:domain`), `Emin` (the conductivity outside the conductor: the void `kmin` of H0 and H3,
the second conductor `k0` of the volume-to-point problem; the name of the bank for the void, as in `design_block`),
the volume fraction, the size of the domain and the mesh.
"""
function heat_geometry(problem, nx, ny)
  T = 1e-9
  near(v, c, hw) = abs(v - c) <= hw + T
  model = CartesianDiscreteModel((0, 1, 0, 1), (nx, ny))
  labels = get_face_labeling(model)
  if problem === :heat_flux
    sink, wsink = x -> x[1] < T && (x[2] <= 0.2 + T || x[2] >= 0.8 - T), 0.4
    flux, wflux = x -> x[1] > 1 - T && near(x[2], 0.5, 0.1), 0.2
    q, kmin, vf = 1.0, 1e-3, 0.4
  elseif problem === :heat_trident
    sink, wsink = x -> x[1] < T && near(x[2], 0.5, 0.05), 0.1
    flux, wflux = x -> (x[1] > 1 - T && near(x[2], 0.5, 0.1)) || ((x[2] > 1 - T || x[2] < T) && near(x[1], 0.5, 0.1)), 0.6
    q, kmin, vf = 1 / 0.6, 1e-3, 0.4
  elseif problem === :heat_vtp
    sink, wsink = x -> x[2] < T && near(x[1], 0.5, 0.05), 0.1
    flux, wflux = nothing, nothing
    q, kmin, vf = 1.0, 1e-2, 0.2
  else
    throw(ArgumentError("heat_geometry: problem must be :heat_flux, :heat_trident or :heat_vtp, got $problem"))
  end
  flux === nothing || add_tag_from_vertex_filter!(labels, "flux", model, flux)
  add_tag_from_vertex_filter!(labels, "sink", model, sink)
  bc = BoundaryConditions(BoundaryCondition("sink", 0.0))
  Ω = Triangulation(model)
  dq = flux === nothing ? Measure(Ω, 2) : Measure(BoundaryTriangulation(model; tags = "flux"), 2)
  checks = (("sink", Measure(BoundaryTriangulation(model; tags = "sink"), 2), wsink),
            (flux === nothing ? () : (("flux", dq, wflux),))...)
  for (name, dΓ, w) in checks
    abs(sum(∫(1.0)dΓ) - w) <= 1e-9 * w ||
      throw(ArgumentError("heat_geometry: the $name of $problem on $(nx)×$(ny) is $(sum(∫(1.0)dΓ)) wide, not $w"))
  end
  (; model, Ω, bc, dq, q, source = flux === nothing ? :domain : :boundary, Emin = kmin, vf, L = (1.0, 1.0), n = (nx, ny))
end

"""
    build_heat(; problem, design, nx, ny, Emin = nothing, design_kwargs...)

A heat conduction benchmark: the geometry and load of `heat_geometry(problem, nx, ny)`, steady conduction with the
conductivity of the block of design variables `design_block(model, design; Emin, design_kwargs...)` (its `E` is the
conductivity; `Emin` is the conductivity of the void, or of the second conductor, by default the `Emin` of the
problem) and the thermal compliance `J = ∫ q T` (self-adjoint). Built without optimising; returns the keys common to
every `build_*`, the geometry (with the `Emin` used), `kind`, `design`, `vscale` and `jdens` (the objective of a design given by one
density per cell, SIMP p = 3: the `xPhys` of the reference code of the volume-to-point problem).
"""
function build_heat(; problem, design, nx, ny, Emin = nothing, design_kwargs...)
  g0 = heat_geometry(problem, nx, ny)
  g = merge(g0, (; Emin = something(Emin, g0.Emin)))
  (; model, Ω, bc, dq, q, vf) = g
  kmin = g.Emin
  (; z, θ, dΩ, E, dE, Vol, vscale) = design_block(model, design; vf, Emin = kmin, design_kwargs...)
  V = TestFESpace(Ω, ReferenceFE(lagrangian, Float64, 1), bc; conformity = :H1)
  U = TrialFESpace(V, bc, 1.0)
  a = (u, v) -> ∫((E ∘ θ.χ) * (∇(u) ⋅ ∇(v)))dΩ
  l = v -> ∫(q * v)dq
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
        adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((dE ∘ θ.χ) * (∇(u) ⋅ ∇(p)) * δ)dΩ)))
  C = Functional((u, θ) -> ∫(q * u)dq, S; dJdu = SelfAdjoint(), scale = 1.0)
  prob = Optimization(z; objective = C, constraints = (volume = Vol,))
  V0 = design_space(model, 0)
  dΩ2, dΩ4 = Measure(Ω, 2), Measure(Ω, 4)
  hcell = g.L ./ g.n
  cells = () -> (functional_value(Vol, prob.ctx); collect(assemble_vector(v -> ∫(θ.χ * v)dΩ4, V0)) ./ prod(hcell))
  form = (Eh, u, v) -> ∫(Eh * (∇(u) ⋅ ∇(v)))dΩ2
  jbin = binary_evaluator(form, l, U, V, V0; Emin = kmin)
  jdens = density_evaluator(form, l, U, V, V0; Emin = kmin)
  (; g..., problem = prob, C, Vol, z, θ, dΩ, cells, jbin, jdens, monitors = (grey = Grey(θ, dΩ),), hcell, kind = problem,
     design, vscale, dofs = num_free_dofs(U))
end

"""
    BENCH_METHODS

The methods of the bank on a compliance problem of `build_compliance`: tuples `(name, design, method)` with the
keywords of the block of design variables and the method of a built problem `b` with the diffusion `τ`,
`method(b, τ)`. Only these two change between the runs of a problem.
"""
const BENCH_METHODS = (
  ("density OC, P0", (; design = :density, order = 0), (b, τ) -> DensityMethod(OC())),
  ("density OC, P1", (; design = :density, order = 1), (b, τ) -> DensityMethod(OC())),
  ("density SiMPL, P0", (; design = :density, order = 0), (b, τ) -> DensityMethod(SiMPL())),
  ("density SiMPL, P1", (; design = :density, order = 1), (b, τ) -> DensityMethod(SiMPL())),
  ("reaction–diffusion level set, Ersatz()", (; design = :levelset), (b, τ) -> ReactionDiffusion(; τ)),
  ("reaction–diffusion density", (; design = :rd_density), (b, τ) -> ReactionDiffusion(; τ)))

"the entry of `BENCH_METHODS` whose name starts with `name`"
bench_method(name) = only(m for m in BENCH_METHODS if startswith(m[1], name))

const COMPLIANCE_PROBLEMS = (:mbb, :cantilever, :kim2020)
const MECHANISM_PROBLEMS = (:inverter,)
const HEAT_PROBLEMS = (:heat_flux, :heat_trident, :heat_vtp)

"""
    bench_case(problem, entry; nx, ny, rmin, Emin = nothing, kwargs...)
    bench_case(problem, entry; model, rmin, Emin = nothing, kwargs...)

The problem `problem` built for an entry `(name, design, method)` of `BENCH_METHODS` (or of a list written like it),
on the Cartesian mesh `nx × ny` or on a 2D `model` of the domain with any cells (compliance problems only):
`build_compliance` for `:mbb`, `:cantilever` and `:kim2020`, `build_mechanism` for `:inverter`, `build_heat` for
`:heat_flux`, `:heat_trident` and `:heat_vtp`. The filter radius `rmin` goes only to the density designs (the other
blocks have no filter); `Emin` (the void, or the second conductor of a heat problem), when given, replaces the default
of the builder; other keywords go to the builder (`cellmean`, `init`, the springs `kin`, `kout`, …).
"""
function bench_case(problem, entry; nx = nothing, ny = nothing, model = nothing, rmin, Emin = nothing, kwargs...)
  model === nothing || problem in COMPLIANCE_PROBLEMS ||
    throw(ArgumentError("bench_case: a model (a mesh that is not Cartesian) only for the compliance problems, not $problem"))
  mesh = model === nothing ? (; nx, ny) : (; model)
  kw = (; mesh..., entry[2]..., (entry[2].design === :density ? (; rmin) : (;))...,
        (Emin === nothing ? (;) : (; Emin))..., kwargs...)
  problem in COMPLIANCE_PROBLEMS && return build_compliance(; problem, kw...)
  problem in MECHANISM_PROBLEMS && return build_mechanism(; problem, kw...)
  problem in HEAT_PROBLEMS && return build_heat(; problem, kw...)
  throw(ArgumentError("bench_case: unknown problem $problem; the problems are " *
                      join((COMPLIANCE_PROBLEMS..., MECHANISM_PROBLEMS..., HEAT_PROBLEMS...), ", ")))
end

"""
    mesh_comparison(runs, vf; min_area, parents = nothing)

The designs of a mesh study (`runs`: the runs of `build_compliance` on nested meshes, coarse to fine, each a refinement
of the previous one) compared on the finest mesh: each design is read as 0/1 keeping the volume (`volume_threshold`),
prolonged exactly to the finest mesh (`prolong`) and evaluated there. On Cartesian meshes each one refines the
previous one by 2; on models of any cells (`build_compliance(; model)`), `parents[k]` gives the cell of the mesh `k`
that contains each cell of the mesh `k + 1` (`Gridap.Adaptivity.refine`), and the measures are weighted by the cell
areas. Returns, per run, the 0/1 design, `J_bin` on its own mesh and on the finest one, the fraction of the finest
mesh (cells, or area) whose phase differs from the finest design and the interior holes of at least the physical area
`min_area`.
"""
function mesh_comparison(runs, vf; min_area, parents = nothing)
  fine = runs[end]
  m = length(runs)
  if parents === nothing
    return map(enumerate(runs)) do (k, c)
      B = reshape(volume_threshold(c.cells, vf), c.n)
      Bf = prolong(B, 2^(m - k))
      (; B, J_own = c.jbin(vec(B)), J_fine = fine.jbin(vec(Bf)),
         phase_change = phase_change(Bf, volume_threshold(fine.cells, vf)),
         holes = interior_holes(B; min_cells = min_hole_cells(min_area, c.hcell)))
    end
  end
  length(parents) == m - 1 || throw(ArgumentError("mesh_comparison: $(m - 1) maps of parents for $m runs, got $(length(parents))"))
  Bfine = volume_threshold(fine.cells, vf, fine.mesh.area)
  map(enumerate(runs)) do (k, c)
    B = volume_threshold(c.cells, vf, c.mesh.area)
    Bf = foldl(prolong, parents[k:end]; init = B)
    (; B, J_own = c.jbin(B), J_fine = fine.jbin(Bf), phase_change = phase_change(Bf, Bfine, fine.mesh.area),
       holes = interior_holes(B, c.mesh; min_area))
  end
end
