# Robustness of the API: errors on setups that cannot work, a ⚠ closing line on suspicious runs, the derivatives line
# of the banner, resume and repeated solve!, check_consistency at a design on its bounds. The cases are those of the
# audit of the API (half MBB 30 × 10, SIMP p = 3, a Helmholtz filter), switched on one by one.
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

@testset "Robustness of the API" begin
  @testset "Errors at setup" begin
    # OC with a design below zero (audit T8): its update is multiplicative; SiMPL takes the same problem
    p = _rb_build(; bounds = (-1.0, 1.0), init = 0.0, affine = true)
    @test_throws r"multiplicative update: it needs lower bounds lb ≥ 0 \(got -1.0\)" solve!(_rb_problem(p), DensityMethod(OC());
                                                                                         maxiter = 2, verbose = 0)
    @test solve!(_rb_problem(_rb_build(; bounds = (-1.0, 1.0), init = 0.0, affine = true)), _rb_simpl();
                 maxiter = 2, verbose = 0, stop = nothing).iterations == 2
    # the volume of a field that can be negative: a level set read without an interface map (audit, user 9b), a
    # projection of it (audit B4); with Ersatz(), Step() or a PointwiseMap it is accepted
    model = CartesianDiscreteModel((0, 2, 0, 1), (8, 4))
    Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
    dΩ = Measure(Triangulation(model), 2)
    z = OptVariables(φ = FieldVariable(Vφ; bounds = (-1.0, 1.0), init = 1.0))
    x = DesignFields(z)
    @test_throws r"Volume: the physical field χ can be negative: it comes from the design field φ \(bounds \(-1.0, 1.0\)\)" Volume(PhysicalFields(x; χ = :φ), dΩ; max_fraction = 0.5)
    @test_throws r"can be negative" Volume(PhysicalFields(x; χ = :φ => TanhProjection(β = 2.0, η = 0.5)), dΩ; max_fraction = 0.5)
    @test_throws r"can be negative" Volume(x, dΩ; max_fraction = 0.5)
    for m in (Ersatz(), Step(), PointwiseMap(φ -> (φ + 1) / 2, φ -> 0.5))
      @test Volume(PhysicalFields(x; χ = :φ => m), dΩ; max_fraction = 0.5) isa Functional
    end
    # a load on a tag without faces (audit T10, U3): the derivative of the objective is zero at the start
    for m in (DensityMethod(OC()), _rb_simpl())
      @test_throws r"derivative of the objective is zero at the starting design" solve!(_rb_problem(_rb_build(; loadw = 0.5, scale = 1.0)),
                                                                                        m; maxiter = 8, verbose = 0)
    end
    # scale = :initial at a value at the level of rounding (audit T4: ∫(ρ − 0.3) at ρ ≡ 0.3)
    p = _rb_build(; init = 0.3)
    θ, dΩ = p.θ, p.dΩ
    F = Functional(θ -> ∫(θ.ρ - 0.3)dΩ, θ; dJdθ = θ -> (δ -> ∫(δ)dΩ), scale = :initial)
    pF = Optimization(objective = F, constraints = (volume = p.Vol,))
    @test_throws r"scale = :initial took the first value, .* level of rounding" solve!(pF, _rb_simpl(); maxiter = 2, verbose = 0)
    @test_throws r"level of rounding" solve!(pF, _rb_simpl(); maxiter = 2, verbose = 0)       # again (review A1)
    # as a constraint, checked when the constraint is set up
    p = _rb_build(; init = 0.3)
    θ, dΩ = p.θ, p.dΩ
    G = Functional(θ -> ∫(θ.ρ - 0.3)dΩ, θ; dJdθ = θ -> (δ -> ∫(δ)dΩ), scale = :initial, linear = true)
    @test_throws r"level of rounding" solve!(Optimization(objective = p.C, constraints = (g = G,)), _rb_simpl(); maxiter = 2, verbose = 0)
    # SelfAdjoint() is not checked by solve! (decision of Jesús): the compliance plus a term of the design is valid,
    # and check_consistency confirms it
    pw = _rb_build(; objective = :weighted)
    @test check_consistency(_rb_problem(pw)).passed
    @test solve!(_rb_problem(pw), DensityMethod(OC()); maxiter = 2, verbose = 0, stop = nothing).iterations == 2
    # SymmetricState() with a bilinear form that is not symmetric (audit U1), again at a second solve! (review A1);
    # with a symmetric one the run goes on; with a solve function of the user it is not checked
    pn = _rb_problem(_rb_build(; objective = :other, nonsym = 0.3))
    @test_throws r"SymmetricState\(\) declares a symmetric forward matrix.*not symmetric" solve!(pn, _rb_simpl(); maxiter = 2, verbose = 0)
    @test_throws r"not symmetric" solve!(pn, _rb_simpl(); maxiter = 2, verbose = 0)
    @test solve!(_rb_problem(_rb_build(; objective = :other, nonsym = 0.3, prm = Parameter(1.0), prm_where = :solve)), _rb_simpl();
                 maxiter = 1, verbose = 0, stop = nothing).iterations == 1
    @test solve!(_rb_problem(_rb_build(; objective = :other)), _rb_simpl(); maxiter = 2, verbose = 0, stop = nothing).iterations == 2
    # check_consistency is not interrupted by these checks: it reports
    q = _rb_build(; objective = :wrong_selfadjoint)
    @test !check_consistency((objective = q.C,)).passed
    # a continued Parameter that nothing declares (audit M5); one declared in a Functional is accepted
    prm = Parameter(1.0)
    @test_throws r"the Parameter continued as w is not a dependency" solve!(_rb_problem(_rb_build()), DensityMethod(OC());
      maxiter = 4, verbose = 0, continuation = Continuation(w = prm => [1.0, 2.0]; every = 2))
    # declared in the depends of the state, in a PointwiseMap, captured by the solve of the user, read by a monitor or
    # by the method: accepted
    cont = Continuation(w = prm => [1.0, 2.0]; every = 2)
    for wh in (:depends, :map, :solve)
      @test HyperShape.Methods._check_continued(_rb_problem(_rb_build(; prm, prm_where = wh)), DensityMethod(OC()), cont) === nothing
    end
    q = _rb_build()
    Fm = Functional(θ -> prm[] * sum(∫(θ.ρ)q.dΩ), q.θ; dJdθ = θ -> (δ -> ∫(prm[] * δ)q.dΩ), scale = 1.0, parameters = (prm,))
    @test HyperShape.Methods._check_continued(_rb_problem(q), DensityMethod(OC()), cont, (m = Fm,)) === nothing
    @test HyperShape.Methods._check_continued(_rb_problem(q), ReactionDiffusion(; τ = prm), cont) === nothing
    # constant values: a schedule of stages only, accepted
    @test HyperShape.Methods._check_continued(_rb_problem(q), DensityMethod(OC()), Continuation(w = prm => [1.0, 1.0]; every = 2)) === nothing
    p = _rb_build()
    Fw = Functional(θ -> prm[] * sum(∫(θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(prm[] * δ)p.dΩ), scale = 1.0, parameters = (prm,))
    r = solve!(Optimization(objective = p.C, constraints = (volume = p.Vol, w = Constraint(Fw; max = 100.0))), _rb_simpl();
               maxiter = 4, verbose = 0, stop = nothing, continuation = Continuation(w = prm => [1.0, 2.0]; every = 2))
    @test r.history.continuation.w == [1.0, 1.0, 2.0, 2.0]
    # a functional that returns NaN with a converged state (audit T11): the message says so
    p = _rb_build(; objective = :nan)
    e = try
      solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 3, verbose = 0); nothing
    catch err
      err
    end
    @test e isa OptimizationFailure && occursin("although its forward state converged: a functional returned NaN or Inf", e.msg) &&
          occursin("not finite at the last accepted design either", e.msg) && is_converged(p.S)
    # a constraint that is not finite at the start: an error before the first step
    p = _rb_build()
    Fn = Functional(θ -> NaN * sum(∫(θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(δ)p.dΩ), scale = 1.0)
    @test_throws r"the constraint is not finite at the starting design" solve!(Optimization(objective = p.C, constraints = (g = Fn,)),
                                                                             DensityMethod(OC()); maxiter = 2, verbose = 0)
  end

  @testset "Suspicious closings" begin
    # the sign of the sensitivity wrong (audit T2): OC converges by the objective range, the closing line is ⚠
    r, out = _rb_out(io -> solve!(_rb_problem(_rb_build(; sens_sign = -1.0)), DensityMethod(OC()); maxiter = 25, verbose = 1, io))
    @test r.status === :converged && r.reason === :objective_range        # the status is unchanged
    @test occursin("  ⚠ converged: relative range of the objective", out) && !occursin("✓", out)
    @test occursin(r"⚠ suspicious result: the objective ended above its first value .*every design variable is at its lower bound.* · check the derivatives: check_consistency\(problem\)", out)
    # the reasons one by one, from histories written by hand
    p = _rb_build()
    pb = _rb_problem(p)
    o = FunctionalOracle(pb, Euclidean())
    zk = copy(get_values(p.z))
    pr = (tols = [1e-3],)
    function hist(fs, ch)
      h = OptHistory(length(fs); constraints = (:volume,))
      for (k, (f, c)) in enumerate(zip(fs, ch))
        _record!(h, (k, f, NaN, NaN, c, 0.1, 1, 1, 1, 2), (0.0,), (1.0,), (), (), (0.0,), (NaN,))
      end
      h
    end
    stop = StopCriteria(objective_range = 1e-3)
    dm = DensityMethod(OC())
    sus(h, z = zk; run = nothing, schedule = nothing, method = dm) = _suspicions(pb, method, nothing, nothing, h, run, z, o, stop, schedule, pr)
    @test isempty(sus(hist([1.0, 0.8, 0.7], [0.1, 0.1, 0.1])))
    @test only(sus(hist(zeros(12), fill(0.1, 12)))) == "the objective is exactly zero over the last 10 iterations (does it read the state? a load on a tag without faces?)"
    @test only(sus(hist([2.0; fill(1.0, 11)], fill(0.1, 12)))) == "the objective did not change over the last 10 iterations while the design did"
    @test isempty(sus(hist([2.0; fill(1.0, 11)], [0.1; zeros(11)])))     # a design that stopped: converged
    @test only(sus(hist([1.0, 1.5], [0.1, 0.1]))) == "the objective ended above its first value (1.500e+00 against 1.000e+00)"
    @test isempty(sus(hist([1.0, 1.0005], [0.1, 0.1])))                   # within 0.1 %
    @test only(sus(hist([1.0, 0.8], [0.1, 0.1]), zero(zk))) == "every design variable is at its lower bound"
    @test only(sus(hist([1.0, 0.8], [0.1, 0.1]), one.(zk))) == "every design variable is at its upper bound"
    # an infeasible start (review B4): the rise is not suspicious
    @test isempty(sus(hist([1.0, 1.5], [0.1, 0.1]); run = (stage_start = 0, start_feasible = false)))
    # with a continuation: from the first row of the last stage (here row 3)
    cont = Continuation(β = TanhProjection(β = 1.0, η = 0.5) => [1, 2]; every = 2)
    @test only(sus(hist([1.0, 0.5, 0.6, 0.7], fill(0.1, 4)); run = (stage_start = 2, start_feasible = true), schedule = cont)) ==
          "the objective ended above its first value in the last stage (7.000e-01 against 6.000e-01)"
    @test isempty(sus(hist([1.0, 0.5, 0.7, 0.6], fill(0.1, 4)); run = (stage_start = 2, start_feasible = true), schedule = cont))
    # ReactionDiffusion: an objective zero on purpose (diffusion or the well alone, review M5) is not flagged
    @test isempty(sus(hist(zeros(12), fill(0.1, 12)); method = ReactionDiffusion(; τ = 2e-4)))
    # OC on an objective that is not monotone in the density (the upward displacement of another point): it drops
    # the positive part of the derivative
    p = _rb_build(; objective = :other, e2 = VectorValue(0.0, 1.0))
    r, out = _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 3, verbose = 1, io, stop = nothing))
    @test r.state.clip > 0.05
    @test occursin(r"· OC drops \d+ % of the derivative at its first step", out) && occursin(r"OC dropped \d+ % of the derivative", out)
    # the compliance drops nothing
    r, out = _rb_out(io -> solve!(_rb_problem(_rb_build()), DensityMethod(OC()); maxiter = 3, verbose = 1, io, stop = nothing))
    @test r.state.clip < 1e-12 && !occursin("OC drop", out) && !occursin("suspicious", out)
    # the same share with a nonlinear volume (projected density): the step with the linearised constraint
    p = _rb_build(; objective = :other, e2 = VectorValue(0.0, 1.0), proj = TanhProjection(β = 2.0, η = 0.5))
    @test solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 2, verbose = 0, stop = nothing).state.clip > 0.05
    # a continuation that maxiter cuts (audit T9): announced in the banner and at the end
    proj = TanhProjection(β = 1.0, η = 0.5)
    r, out = _rb_out(io -> solve!(_rb_problem(_rb_build(; proj)), DensityMethod(OC()); maxiter = 12, verbose = 1, io,
                                  continuation = Continuation(β = proj => [1, 2, 4, 8]; every = 10)))
    @test occursin("· maxiter 12 ends before the last stage of the continuation: stage 4 starts at iteration 31", out)
    @test occursin("⚠ maxiter cut the continuation in stage 2 of 4 (β = 2): the last stage was not reached", out)
  end

  @testset "Derivatives line, repeated solve!, resume" begin
    p = _rb_build()
    pb = _rb_problem(p)
    _, out = _rb_out(io -> solve!(pb, DensityMethod(OC()); maxiter = 2, verbose = 1, io, stop = nothing))
    @test occursin("  derivatives: not checked (check them with check_consistency(problem))", out)
    # a second solve! (audit T5): what it inherits, in the banner
    @test occursin(r"· solve! ran before on this problem \(it ended at iteration 2\): z starts from its last design; scale = :initial fixed then: objective [\d.e+-]+ \(resume",
                   _rb_out(io -> solve!(pb, DensityMethod(OC()); maxiter = 1, verbose = 1, io, stop = nothing))[2])
    p = _rb_build()
    pb = _rb_problem(p)
    @test check_consistency(pb).passed
    _, out = _rb_out(io -> solve!(pb, DensityMethod(OC()); maxiter = 2, verbose = 1, io, stop = nothing))
    @test occursin("  derivatives: check_consistency passed", out) && !occursin("solve! ran before", out)
    # the check of the functionals themselves counts too (examples/mbb.jl); a functional not checked: not checked
    p = _rb_build()
    check_consistency((objective = p.C, volume = p.Vol))
    @test occursin("  derivatives: check_consistency passed",
                   _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 1, verbose = 1, io, stop = nothing))[2])
    p = _rb_build()
    check_consistency((objective = p.C,))
    @test occursin("  derivatives: not checked",
                   _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 1, verbose = 1, io, stop = nothing))[2])
    q = _rb_build(; sens_sign = -1.0)
    @test !check_consistency(_rb_problem(q)).passed
    pq = _rb_problem(q)
    check_consistency(pq)
    @test occursin("derivatives: check_consistency did not pass",
                   _rb_out(io -> solve!(pq, _rb_simpl(); maxiter = 1, verbose = 1, io, stop = nothing))[2])
    # solve! twice with a continued β (audit T5)
    proj = TanhProjection(β = 1.0, η = 0.5)
    p = _rb_build(; proj)
    pb = _rb_problem(p)
    solve!(pb, _rb_simpl(); maxiter = 6, stop = nothing, verbose = 0, continuation = Continuation(β = proj => [1, 4]; every = 3))
    _, out = _rb_out(io -> solve!(pb, _rb_simpl(); maxiter = 2, stop = nothing, verbose = 1, io))
    @test occursin(r"· solve! ran before on this problem \(it ended at iteration 6\): z starts from its last design; scale = :initial fixed then: objective [\d.e+-]+; continued then and left at their last values: β = 4", out)
    # resume with the script changed (audit T6): each difference and the objective at the resumed design
    dir = mktempdir()
    pA = _rb_build(; frac = 0.5)
    solve!(_rb_problem(pA), _rb_simpl(); maxiter = 6, stop = nothing, checkpoint = Checkpoint(filepath = dir, every = 3), verbose = 0)
    pB = _rb_build(; frac = 0.3, rmin = 3.0, load = Ref(5.0))
    _, out = _rb_out(io -> solve!(_rb_problem(pB), _rb_simpl(); maxiter = 8, stop = nothing, resume = dir, verbose = 1, io))
    @test occursin(r"· changed since the checkpoint \(its constraint volume\): in \[-Inf, 0.0\], linear, Vmax 150.0, scale 150.0 → in \[-Inf, 0.0\], linear, Vmax 90.0, scale 90.0", out)
    @test occursin(r"· the objective at the resumed design is [\d.e+-]+; the checkpoint recorded [\d.e+-]+ \(relative difference [\d.e+-]+\): the problem has changed since the checkpoint", out)
    # a volume with a fixed scale: its offset changes, and the event says so
    dir2 = mktempdir()
    solve!(_rb_problem(_rb_build(; vscale = 150.0)), _rb_simpl(); maxiter = 6, stop = nothing,
           checkpoint = Checkpoint(filepath = dir2, every = 3), verbose = 0)
    _, out = _rb_out(io -> solve!(_rb_problem(_rb_build(; frac = 0.3, vscale = 150.0)), _rb_simpl(); maxiter = 8, stop = nothing,
                                  resume = dir2, verbose = 1, io))
    @test occursin("· the linear constraint volume changed since the checkpoint: its offset was 1.0, now 0.6", out) &&
          occursin(r"\(its constraint volume\): .*Vmax 150.0, scale 150.0 → .*Vmax 90.0, scale 150.0", out)
    # the parameters of the method (review M3): OC(move = 0.05, damping = 0.3) instead of OC()
    dir3 = mktempdir()
    solve!(_rb_problem(_rb_build()), DensityMethod(OC()); maxiter = 4, stop = nothing, checkpoint = Checkpoint(filepath = dir3, every = 2), verbose = 0)
    _, out = _rb_out(io -> solve!(_rb_problem(_rb_build()), DensityMethod(OC(move = 0.05, damping = 0.3)); maxiter = 6, stop = nothing,
                                  resume = dir3, verbose = 1, io))
    @test occursin(r"· changed since the checkpoint \(its method\): DensityMethod\(OC\) OC\(move = 0.2, damping = 0.5, .*→ DensityMethod\(OC\) OC\(move = 0.05, damping = 0.3", out)
    # a checkpoint without a fingerprint (written before it existed): nothing compared, no event
    t = joinpath(dir3, "checkpoint.toml")
    TOMLm = HyperShape.Methods.TOML
    meta = TOMLm.parsefile(t)
    @test haskey(meta, "fingerprint")
    delete!(meta, "fingerprint")
    open(io -> TOMLm.print(io, meta), t, "w")
    _, out = _rb_out(io -> solve!(_rb_problem(_rb_build()), DensityMethod(OC(move = 0.05)); maxiter = 6, stop = nothing,
                                  resume = dir3, verbose = 1, io))
    @test !occursin("changed since the checkpoint (its", out)
    # resume = problem.state[] with the same problem: nothing to report
    pb = _rb_problem(_rb_build())
    solve!(pb, _rb_simpl(); maxiter = 3, stop = nothing, verbose = 0)
    _, out = _rb_out(io -> solve!(pb, _rb_simpl(); maxiter = 5, stop = nothing, resume = pb.state[], verbose = 1, io))
    @test !occursin("changed since", out) && !occursin("objective at the resumed design", out) && !occursin("ran before", out)
    # the same script: nothing to report, and the run is the uninterrupted one
    pC = _rb_build(; frac = 0.5)
    rC, out = _rb_out(io -> solve!(_rb_problem(pC), _rb_simpl(); maxiter = 8, stop = nothing, resume = dir, verbose = 1, io))
    @test !occursin("changed since", out) && !occursin("objective at the resumed design", out)
    rD = solve!(_rb_problem(_rb_build(; frac = 0.5)), _rb_simpl(); maxiter = 8, stop = nothing, verbose = 0)
    @test rC.history.objective == rD.history.objective
  end

  @testset "check_consistency at a design on its bounds" begin
    # the solid start of a level set (audit U2): a probe design inside the bounds, said in a note
    nx, ny = 30, 15
    model  = CartesianDiscreteModel((0, 2, 0, 1), (nx, ny))
    labels = get_face_labeling(model)
    add_tag_from_vertex_filter!(labels, "clamp", model, x -> x[1] ≈ 0)
    add_tag_from_vertex_filter!(labels, "load", model, x -> x[1] ≈ 2 && abs(x[2] - 0.5) <= 0.1 + 1e-9)
    Ω = Triangulation(model)
    dΓ = Measure(BoundaryTriangulation(model; tags = "load"), 2)
    bc = BoundaryConditions(BoundaryCondition("clamp", VectorValue(0.0, 0.0)))
    V  = TestFESpace(Ω, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1), bc; conformity = :H1)
    U  = TrialFESpace(V, bc, 1.0)
    Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
    for sgn in (1.0, -1.0)
      z  = OptVariables(φ = FieldVariable(Vφ; bounds = (-1.0, 1.0), init = 1.0))
      θ  = PhysicalFields(DesignFields(z); χ = :φ => Ersatz())
      dΩ = design_measures(θ; degree = 4)
      ν, Emin = 0.3, 1e-3
      λ, μ = ν / (1 - ν^2), 1 / (2(1 + ν))
      σ(ε) = λ * tr(ε) * one(ε) + 2μ * ε
      E(χ) = Emin + χ * (1 - Emin)
      t = VectorValue(0.0, -1.0)
      a(u, v) = ∫((E ∘ θ.χ) * (ε(v) ⊙ (σ ∘ ε(u))))dΩ.domain
      l(v) = ∫(t ⋅ v)dΓ
      S = StateOperator(StaticLinearModel(l, a, U, V, bc; ls = LUSolver(), backend = :compiled), θ;
            adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫(sgn * (1 - Emin) * (ε(p) ⊙ (σ ∘ ε(u))) * δ)dΩ.domain)))
      C   = Functional((u, θ) -> ∫(t ⋅ u)dΓ, S; dJdu = SelfAdjoint(), scale = :initial)
      Vol = Volume(θ, dΩ; max_fraction = 0.5)
      z0 = copy(get_values(z))
      rep = check_consistency((compliance = C, volume = Vol))
      @test get_values(z) == z0 && all(==(1.0), z0)
      @test occursin("checked at a probe design inside the bounds", only(rep.notes))
      @test occursin("note: checked at a probe design", sprint(show, MIME("text/plain"), rep))
      g = only(x for x in rep.results if x.label == "gradient of compliance")
      @test g.passed == (sgn == 1.0)
    end
    # through Step() no gradient can be tested (review M4): the banner says "not checked", not "passed"
    z  = OptVariables(φ = FieldVariable(Vφ; bounds = (-1.0, 1.0), init = 1.0))
    θ  = PhysicalFields(DesignFields(z); χ = :φ => Step())
    dΩ = design_measures(θ; degree = 4)
    Ez(χ) = 1e-3 + χ * (1 - 1e-3)
    σz(ε) = 0.3 / (1 - 0.09) * tr(ε) * one(ε) + 2 / (2 * 1.3) * ε
    tz = VectorValue(0.0, -1.0)
    Sz = StateOperator(StaticLinearModel(v -> ∫(tz ⋅ v)dΓ, (u, v) -> ∫((Ez ∘ θ.χ) * (ε(v) ⊙ (σz ∘ ε(u))))dΩ.domain, U, V, bc;
                                         ls = LUSolver()), θ;
          adjoint = AdjointProblem(sensitivity = (u, p) -> (δ -> ∫((1 - 1e-3) * (ε(p) ⊙ (σz ∘ ε(u))) * δ)dΩ.domain)))
    Cz = Functional((u, θ) -> ∫(tz ⋅ u)dΓ, Sz; dJdu = SelfAdjoint(), scale = :initial)
    Vz = Volume(θ, dΩ; max_fraction = 0.5)
    pz = Optimization(z; objective = Cz, constraints = (volume = Vz,))
    rz = check_consistency(pz)
    @test rz.passed && !any(x -> startswith(x.label, "gradient of") && x.applicable, rz.results)
    _, out = _rb_out(io -> solve!(pz, ReactionDiffusion(; τ = 2e-4); maxiter = 1, verbose = 1, io, stop = nothing))
    @test occursin("  derivatives: not checked", out)
    # a direction given by the user is used as it is: zero is still an error
    z  = OptVariables(φ = FieldVariable(Vφ; bounds = (-1.0, 1.0), init = 1.0))
    θ  = PhysicalFields(DesignFields(z); χ = :φ => Ersatz())
    Vol = Volume(θ, Measure(Ω, 2); max_fraction = 0.5)
    @test_throws r"the direction is zero" check_consistency((volume = Vol,); direction = zeros(length(z)))
  end
end
