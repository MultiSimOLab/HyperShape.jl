# Shared by the two parts of the methods tests (part1.jl, part2.jl): imports, optimisers and methods of the test,
# the half MBB of the factories and the helpers.
using Gridap
using Gridap.FESpaces
using HyperFEM
using HyperShape
using HyperShape.Variables: get_values, set_values!, set_beta!
using HyperShape.Operators: num_solves
using HyperShape.Optimizers: FunctionOracle, OC, SiMPL, init, step!, shrink!
using HyperShape.Methods: FunctionalOracle, _setup_constraint!, OptHistory, _record!, _stop_reason, _stop_check
using LinearAlgebra
using Test

# an optimiser that does not compute the stationarity measure: SiMPL reporting NaN
struct NoStatOpt <: HyperShape.Optimizers.Optimizer end
const _NS = HyperShape.Optimizers
_NS.init(::NoStatOpt, z, oracle) = _NS.init(SiMPL(), z, oracle)
function _NS.step!(::NoStatOpt, state, z, oracle, ctx)
  i = _NS.step!(SiMPL(), state, z, oracle, ctx)
  _NS.StepInfo(i.accepted, i.f, i.f_new, i.kkt, i.change, i.step, _NS.violation(i), i.evaluations, i.multipliers[1], NaN)
end
_NS.shrink!(::NoStatOpt, state, f) = _NS.shrink!(SiMPL(), state, f)
_NS.reset!(::NoStatOpt, state) = _NS.reset!(SiMPL(), state)
_NS.constraint_tol(::NoStatOpt) = _NS.constraint_tol(SiMPL())
_NS.handles(::NoStatOpt, c::_NS.ConstraintInfo) = _NS.handles(SiMPL(), c)     # a third-party optimiser declares them
_NS.max_native(::NoStatOpt) = 1
# a method of the user: a projected gradient step with the volume as a native linear constraint (by bisection)
struct _GradStep <: HyperShape.Optimizers.Optimizer end
_NS.handles(::_GradStep, c::_NS.ConstraintInfo) = c.linear && c.hi == 0 && _NS.is_upper(c)
_NS.max_native(::_GradStep) = 1
_NS.init(::_GradStep, z, oracle) = (dF = similar(z), z0 = similar(z))
_NS.reset!(::_GradStep, s) = s
_NS.shrink!(::_GradStep, s, f) = s
_NS.computes_kkt(::_GradStep) = false
function _NS.step!(::_GradStep, s, z, oracle, ctx)
  f = _NS.objective(oracle, z)
  _NS.gradient!(s.dF, oracle, z)
  lb, ub = _NS.bounds(oracle)
  a, V = _NS.linear_constraint(oracle, 1)
  copyto!(s.z0, z)
  α = 0.05 / maximum(abs, s.dF)
  zc(λ) = clamp.(s.z0 .- α .* (s.dF .+ λ .* a), lb, ub)
  lo, hi = 0.0, 1e6
  for _ in 1:200
    mid = (lo + hi) / 2
    dot(a, zc(mid)) > V ? (lo = mid) : (hi = mid)
  end
  z .= zc(hi)
  _NS.StepInfo(true, f, NaN, NaN, maximum(abs, z .- s.z0), α, 0.0, 1, hi, NaN)
end
Base.@kwdef struct _GradMethod <: HyperShape.Methods.AbstractMethod
  bad::Bool = false
end
HyperShape.Methods.stepper(::_GradMethod) = _GradStep()
HyperShape.Methods.build_oracle(::_GradMethod, problem) = FunctionalOracle(problem, Euclidean())
HyperShape.Methods.augmented_lagrangian(::_GradMethod) = AugmentedLagrangian()
HyperShape.Methods.check_problem(m::_GradMethod, problem) = m.bad ? throw(ArgumentError("bad problem")) : nothing

# a step of the user that counts linear solves of its own (step_solves): OC with 2 per step and 1 per shrink
struct _CountStep <: HyperShape.Optimizers.Optimizer end
const _COC = OC()
_NS.handles(::_CountStep, c::_NS.ConstraintInfo) = _NS.handles(_COC, c)
_NS.max_native(::_CountStep) = _NS.max_native(_COC)
_NS.constraint_tol(::_CountStep) = _NS.constraint_tol(_COC)
_NS.init(::_CountStep, z, oracle) = (inner = _NS.init(_COC, z, oracle), n = Ref(0))
_NS.reset!(::_CountStep, s) = (_NS.reset!(_COC, s.inner); s)
_NS.objective_changed!(::_CountStep, s) = s
_NS.shrink!(::_CountStep, s, f) = (s.n[] += 1; _NS.shrink!(_COC, s.inner, f); s)
_NS.step!(::_CountStep, s, z, oracle, ctx) = (s.n[] += 2; _NS.step!(_COC, s.inner, z, oracle, ctx))
HyperShape.step_solves(::_CountStep, s) = s.n[]
struct _CountMethod <: HyperShape.Methods.AbstractMethod end
HyperShape.Methods.stepper(::_CountMethod) = _CountStep()
HyperShape.Methods.build_oracle(::_CountMethod, problem) = FunctionalOracle(problem, Euclidean())
HyperShape.Methods.augmented_lagrangian(::_CountMethod) = AugmentedLagrangian()

# an optimiser of the user that does not declare handles/max_native
struct PlainOpt <: HyperShape.Optimizers.Optimizer end
_NS.init(::PlainOpt, z, oracle) = _NS.init(SiMPL(), z, oracle)
_NS.step!(::PlainOpt, state, z, oracle, ctx) = _NS.step!(SiMPL(), state, z, oracle, ctx)

# a monitor of the user
struct _CountMonitor
  n::Base.RefValue{Int}
end
HyperShape.monitor_value(m::_CountMonitor) = (m.n[] += 1; Float64(m.n[]))
struct _UserMetric
  w::Vector{Float64}
end
HyperShape.metric_weights(m::_UserMetric, z) = m.w
struct _StopAt
  n::Int
end
(s::_StopAt)(info, h, ctx) = h.n >= s.n
struct _TypedMetric
  w::Vector{Float64}
end
HyperShape.metric_weights(m::_TypedMetric, z::OptVariables) = m.w
struct _VecMonitor end
HyperShape.monitor_value(::_VecMonitor) = [1.0, 2.0]
struct _BadMonitor
  at::Int
  n::Base.RefValue{Int}
end
HyperShape.monitor_value(m::_BadMonitor) = (m.n[] += 1; m.n[] == m.at ? error("boom") : 1)   # an Int: converted


nonincreasing(v) = all(i -> v[i+1] <= v[i] + 1e-12 * abs(v[i]), 1:length(v)-1)

# MBB written with the two factories of Optimization(model; design_setup, physics_setup) (PR 3b): `proj` is created
# outside, `load` scales the load at each call of physics_setup (a stale capture on purpose when it changes)
function mbb_model(nx, ny)
  model  = CartesianDiscreteModel((0, nx, 0, ny), (nx, ny))
  labels = get_face_labeling(model)
  add_tag_from_vertex_filter!(labels, "sym", model, x -> x[1] ≈ 0)
  add_tag_from_vertex_filter!(labels, "roller", model, x -> x[1] ≈ nx && x[2] ≈ 0)
  add_tag_from_vertex_filter!(labels, "load", model, x -> x[2] ≈ ny && x[1] <= 1)
  add_tag_from_vertex_filter!(labels, "solid", model, x -> x[1] >= nx - 2 - 1e-9 && x[2] <= 2 + 1e-9)
  model
end

function mbb_factories(; order = 0, linear = false, al = false, frozen = false, proj = TanhProjection(β = 1.0, η = 0.5),
                         load = () -> 1.0, output = true, monitors = true)
  function design_setup(model)
    reffe = ReferenceFE(lagrangian, Float64, order)
    conf = order == 0 ? :L2 : :H1
    Vρ = frozen ? TestFESpace(model, reffe; conformity = conf, dirichlet_tags = "solid") : TestFESpace(model, reffe; conformity = conf)
    z = OptVariables(ρ = FieldVariable(Vρ; bounds = (0.0, 1.0), init = 0.5, frozen = frozen ? 1.0 : nothing))
    x = DesignFields(z; ρ = Identity())
    (; z, x)
  end
  function physics_setup(model, x)
    Ω, Γ   = Triangulation(model), BoundaryTriangulation(model; tags = "load")
    dΩ, dΓ = Measure(Ω, 2), Measure(Γ, 2)
    bc = BoundaryConditions(BoundaryCondition("sym", VectorValue(0.0, 0.0); mask = (true, false)),
                            BoundaryCondition("roller", VectorValue(0.0, 0.0); mask = (false, true)))
    V  = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
    U  = TrialFESpace(V, bc, 1.0)
    filt = HelmholtzFilter(dΩ; rmin = 1.5, ls = LUSolver())
    θ  = PhysicalFields(x; ρ = linear ? filt : proj ∘ filt)
    ν, Emin = 0.3, 1e-9
    λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
    _, _, ∂²Ψ, _, _, ∂²Ψ_∂ρ = EnergyInterpolationScheme(LinearElasticity2D(λ = λ, μ = μ),
                                                         LinearElasticity2D(λ = Emin * λ, μ = Emin * μ); p = 3.0)()
    F, _, _ = get_Kinematics(Kinematics(Mechano, Solid))
    c = load()
    t(x) = VectorValue(0.0, -c * (4 - 6x[1]))
    a(u, v) = ∫(∇(v)' ⊙ ((∂²Ψ ∘ (θ.ρ, F ∘ ∇(u)')) ⊙ ∇(u)'))dΩ
    S = StateOperator(StaticLinearModel(v -> ∫(t ⋅ v)dΓ, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
          adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((∇(p)' ⊙ ((∂²Ψ_∂ρ ∘ (θ.ρ, F ∘ ∇(u)')) ⊙ ∇(u)')) * δ)dΩ)))
    C = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = :initial)
    Vol = Volume(θ, dΩ; max_fraction = 0.5)
    cons = al ? (volume = Vol, tight = Volume(θ, dΩ; max_fraction = 0.45)) : (volume = Vol,)
    r = (; objective = C, constraints = cons, θ, S, Ω, dΩ)
    monitors && (r = (; r..., monitors = (grey = Grey(θ, dΩ),)))
    output && (r = (; r..., output = (post, ctx) -> write_step(post, Ω, "rho" => θ.ρ, "u" => get_state(S))))
    r
  end
  design_setup, physics_setup
end

# a discretisation of the user: one rebuild at `at`, keeping the design or not
struct _KeepDesign <: HyperShape.Methods.Discretization
  at::Int
  what::Symbol
end
HyperShape.Methods.due(d::_KeepDesign, k, info, history, ctx) = (@assert history.n == k; k == d.at)
HyperShape.Methods.rediscretize(d::_KeepDesign, problem, state, ctx) =
  (@assert ctx.phase === :setup; HyperShape.Methods.rebuild(problem; what = d.what))

# every column of the history but the counts of solves
const _SAME_COLS = (:iteration, :objective, :kkt, :stationarity, :change, :step, :attempts)
same_history(a, b) = all(isequal(getproperty(a, c), getproperty(b, c)) for c in _SAME_COLS) &&
  isequal(a.constraints, b.constraints) && isequal(a.multipliers, b.multipliers) && isequal(a.violations, b.violations) &&
  isequal(a.penalties, b.penalties) && isequal(a.monitors, b.monitors) && isequal(a.continuation, b.continuation)

# The problem of the audit of the API (half MBB 30 × 10, SIMP p = 3, a Helmholtz filter), used by robustness.jl and
# output.jl
using Gridap, HyperFEM, HyperShape, Test
using HyperShape.Methods: FunctionalOracle, OptHistory, _record!, _suspicions

function _rb_build(; nx = 30, ny = 10, sens_sign = 1.0, load = Ref(1.0), frac = 0.5, rmin = 0.04nx, bounds = (0.0, 1.0),
                   init = 0.5, proj = nothing, objective = :compliance, affine = false, loadw = 1.0, scale = :initial,
                   nonsym = 0.0, vscale = nothing, e2 = VectorValue(0.0, -1.0), prm = nothing, prm_where = :depends)
  model  = CartesianDiscreteModel((0, nx, 0, ny), (nx, ny))
  labels = get_face_labeling(model)
  add_tag_from_vertex_filter!(labels, "sym", model, x -> x[1] ≈ 0)
  add_tag_from_vertex_filter!(labels, "roller", model, x -> x[1] ≈ nx && x[2] ≈ 0)
  add_tag_from_vertex_filter!(labels, "load", model, x -> x[2] ≈ ny && x[1] <= loadw)
  add_tag_from_vertex_filter!(labels, "other", model, x -> x[2] ≈ ny && x[1] >= nx - 2)
  Ω = Triangulation(model)
  dΩ = Measure(Ω, 2)
  dΓ = Measure(BoundaryTriangulation(model; tags = "load"), 2)
  dΓ2 = Measure(BoundaryTriangulation(model; tags = "other"), 2)
  bc = BoundaryConditions(BoundaryCondition("sym", VectorValue(0.0, 0.0); mask = (true, false)),
                          BoundaryCondition("roller", VectorValue(0.0, 0.0); mask = (false, true)))
  V  = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
  U  = TrialFESpace(V, bc, 1.0)
  Vρ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
  flt = HelmholtzFilter(dΩ; rmin, ls = LUSolver())
  map = affine ? PointwiseMap(x -> (x + 1) / 2, x -> 0.5) ∘ flt : proj === nothing ? flt : proj ∘ flt
  prm !== nothing && prm_where === :map && (map = PointwiseMap(x -> x, x -> 1.0; parameters = (prm,)) ∘ map)
  z, x, θ = single_field_design(:ρ, Vρ; bounds, init, map)
  ν, Emin = 0.3, 1e-9
  λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
  σ(ε) = λ * tr(ε) * one(ε) + 2μ * ε
  E(ρ)  = Emin + ρ^3 * (1 - Emin)
  dE(ρ) = sens_sign * 3ρ^2 * (1 - Emin)
  t(x) = VectorValue(0.0, -load[])
  a(u, v) = ∫((E ∘ θ.ρ) * (ε(v) ⊙ (σ ∘ ε(u))) + (nonsym * (E ∘ θ.ρ)) * ((v ⋅ e2) * (∇ ⋅ u)))dΩ
  l(v) = ∫(t ⋅ v)dΓ
  adjp = prm !== nothing && prm_where === :depends ? (θ, prm) : θ
  slv = prm !== nothing && prm_where === :solve ? ((m, ctx) -> (prm[]; HyperFEM.solve!(m; Assembly = true))) :
        HyperShape.Operators.default_solve(StateOperator, StaticLinearModel(l, a, U, V, bc; ls = LUSolver()))
  S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled); depends = adjp, solve = slv,
        adjoint = AdjointProblem(SymmetricState();
                                 sensitivity = (u, p) -> (δ -> ∫((dE ∘ θ.ρ) * ((ε(p) ⊙ (σ ∘ ε(u))) + nonsym * ((p ⋅ e2) * (∇ ⋅ u))) * δ)dΩ)))
  C = if objective === :compliance
    Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale)
  elseif objective === :wrong_selfadjoint      # J is not the load of the state, declared SelfAdjoint()
    Functional((u, θ) -> ∫(e2 ⋅ u)dΓ2, S; dJdu = SelfAdjoint(), scale = 1.0)
  elseif objective === :other                  # the same J, declared correctly
    Functional((u, θ) -> ∫(e2 ⋅ u)dΓ2, S; dJdu = LinearInState(), scale = 1.0)
  elseif objective === :weighted               # the compliance plus a term of the design: ∂J/∂u is still the load
    Functional((u, θ) -> ∫(t ⋅ u)dΓ + ∫(5.0 * θ.ρ)dΩ, S; dJdu = SelfAdjoint(), dJdθ = (u, θ) -> (δ -> ∫(5.0 * δ)dΩ), scale = :initial)
  elseif objective === :nan
    Functional((u, θ) -> NaN * sum(∫(t ⋅ u)dΓ), S; dJdu = SelfAdjoint(), scale = 1.0)
  end
  Vol = Volume(θ, dΩ; max_fraction = frac, scale = vscale)
  (; model, Ω, dΩ, z, x, θ, S, C, Vol, load)
end
_rb_problem(p) = Optimization(objective = p.C, constraints = (volume = p.Vol,))
_rb_simpl() = DensityMethod(SiMPL(); metric = LumpedMass())
function _rb_out(f)
  io = IOBuffer()
  r = f(io)
  r, String(take!(io))
end
