# Methods, part 2 (group methods2): checkpoint with a nonlinear constraint, volume, stopping, defaults, extension
# points, screen output, resume, factories and rebuilds, the solves of the step

@testset "Methods (part 2)" begin
  @testset "Checkpoint and resume with a nonlinear constraint" begin
    dir = mktempdir()
    vol = 1.0
    run(q, maxiter; kwargs...) = solve!(Optimization(q.z; objective = q.C, constraints = (volume = Volume(q.θ, q.dΩ; max_fraction = 0.4),)),
                                        DensityMethod(OC()); maxiter, verbose = 0, stop = nothing, kwargs...)
    qa = compliance_problem()
    ra = run(qa, 8)
    qb = compliance_problem()
    run(qb, 4; checkpoint = Checkpoint(filepath = dir, every = 2))
    qc = compliance_problem()
    rc = run(qc, 8; resume = load_checkpoint(dir))
    @test rc.history.iteration == 1:8 && rc.history.objective[1:4] == ra.history.objective[1:4]
    @test abs(rc.history.constraints.volume[end]) <= 1e-4
    # move limits and correction shift are saved: the resumed run is the uninterrupted one
    @test rc.history.objective == ra.history.objective
  end

  @testset "Volume of the projected density: Taylor test (P1)" begin
    q = compliance_problem(; design = :P1)
    @test check_consistency(Volume(q.θ, q.dΩ; max_fraction = 0.4)).passed
  end

  @testset "Volume: infeasible start, linear volume of the design, errors" begin
    q = compliance_problem(; init = 0.9)
    vol = sum(∫(1.0)q.dΩ)
    V = Volume(q.θ, q.dΩ; max_fraction = 0.4)
    r = solve!(Optimization(q.z; objective = q.C, constraints = (volume = V,)), DensityMethod(SiMPL(); metric = LumpedMass(q.dΩ));
               maxiter = 3, verbose = 0, stop = nothing)
    @test r.start_scaling !== nothing && 0 < r.start_scaling < 1
    @test all(<=(0), r.history.constraints.volume)
    # the volume of the design is linear: the same run as the hand-written linear functional
    runs = map((:volume, :hand)) do kind
      q = compliance_problem()
      C = kind === :volume ? Volume(q.x, q.dΩ; max_fraction = 0.4) : q.Vol
      solve!(Optimization(q.z; objective = q.C, constraints = (volume = C,)), DensityMethod(OC()); maxiter = 6, verbose = 0, stop = nothing)
    end
    @test runs[1].history.objective ≈ runs[2].history.objective rtol = 1e-12
    @test_throws ArgumentError Volume(q.θ, q.dΩ; max_fraction = -1.0)
    @test_throws ArgumentError Volume(q.θ, q.dΩ; max_fraction = 1.5)
    @test_throws ArgumentError Volume(q.θ, q.dΩ; max_fraction = 0.5, field = :E)
    @test_throws ArgumentError Optimization(q.z; objective = q.C, constraints = (a = V, b = V))
  end

  @testset "Stopping: range of the objective, kkt_rtol, the grey monitor" begin
    h = OptHistory(30, ())
    rec!(f; kkt = NaN) = _record!(h, (h.n + 1, f, kkt, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    info(kkt = NaN) = HyperShape.Optimizers.StepInfo(true, 1.0, 1.0, kkt, 0.1, 0.1, 0.0, 1, NaN, NaN)
    st = StopCriteria(objective_range = 1e-3, window = 4)
    for f in (1.0, 1.01, 1.0, 1.01, 1.0)          # an oscillation: the ends of the window agree, the range does not
      rec!(f)
    end
    @test _stop_reason(st, info(), h, 0) === nothing
    @test _stop_reason(st, info(), h, 2) === nothing   # only 3 iterations of the stage
    for f in (0.9, 0.9004, 0.9002, 0.9001)
      rec!(f)
    end
    @test _stop_reason(st, info(), h, 0) === :objective_range
    # an objective tending to zero: the range relative to the window does not stop it (no floor from the first
    # objective); objective_atol does
    h0 = OptHistory(10, ())
    for f in (1.0, 1e-6, 0.8e-6, 0.6e-6, 0.5e-6)
      _record!(h0, (h0.n + 1, f, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    end
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 4), info(), h0, 0) === nothing
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 4, objective_atol = 1e-6), info(), h0, 0) === :objective_range
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 4, objective_atol = 1e-7), info(), h0, 0) === nothing
    # a window of zeros meets the relative range (no division)
    hz = OptHistory(10, ())
    for f in (1.0, 0.0, 0.0, 0.0, 0.0)
      _record!(hz, (hz.n + 1, f, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    end
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 4), info(), hz, 0) === :objective_range
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 5), info(), hz, 0) === nothing   # 1.0 in the window
    # a huge first objective does not hide a range of 3.5e-3 above the tolerance (the false stop of the double well
    # from the seed of Takezawa on 400 × 200, caused by the former floor 1e-3 |f₁|)
    hb = OptHistory(20, ())
    for f in (3.16e5, (25.0 .+ 0.0875 .* (0:9) ./ 9)...)
      _record!(hb, (hb.n + 1, f, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    end
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 10), info(), hb, 0) === nothing
    @test _stop_reason(StopCriteria(objective_range = 4e-3, window = 10), info(), hb, 0) === :objective_range
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 10, objective_atol = 0.1), info(), hb, 0) === :objective_range
    # the same with combine = :all (the windows with the constraints met: streak)
    sall = StopCriteria(objective_range = 1e-3, window = 10, combine = :all)
    @test _stop_check(sall, info(), hb, 0, nothing, nothing, 10) === nothing
    @test _stop_check(StopCriteria(objective_range = 4e-3, window = 10, combine = :all), info(), hb, 0, nothing, nothing, 10) === :all
    @test _stop_check(StopCriteria(objective_range = 1e-3, window = 10, combine = :all, objective_atol = 0.1),
                      info(), hb, 0, nothing, nothing, 10) === :all
    @test _stop_check(StopCriteria(objective_range = 1e-3, window = 10, combine = :all, objective_atol = 0.1),
                      info(), hb, 0, nothing, nothing, 9) === nothing                           # streak shorter than the window
    @test _stop_check(StopCriteria(objective_range = 1e-3, window = 4, combine = :all), info(), hz, 0, nothing, nothing, 4) === :all
    # objective_atol: positive, only with objective_range; the positional forms of before
    @test_throws ArgumentError StopCriteria(objective_range = 1e-3, objective_atol = 0.0)
    @test_throws ArgumentError StopCriteria(objective_range = 1e-3, objective_atol = -1.0)
    @test_throws ArgumentError StopCriteria(objective_atol = 1e-6)
    @test_throws ArgumentError StopCriteria(kkt_tol = 1e-3, objective_atol = 1e-6)
    @test_throws ArgumentError StopCriteria(objective_range = 1e-3, objective_atol = Inf)
    @test_throws ArgumentError StopCriteria(objective_range = 1e-3, objective_atol = NaN)
    s14 = StopCriteria(1e-3, 10, nothing, nothing, nothing, nothing, nothing, nothing, nothing, 5, 1e-2, 5, :all, nothing)
    @test s14 isa StopCriteria && s14.objective_atol === nothing && s14.material_tol == 1e-2 && s14.combine === :all
    s15 = StopCriteria(1e-3, 10, nothing, nothing, nothing, nothing, nothing, nothing, nothing, 5, nothing, 5, :any, nothing, 1e-8)
    @test s15.objective_atol === 1e-8
    @test HyperShape.Methods._without_material(StopCriteria(objective_range = 1e-3, material_tol = 1e-2, objective_atol = 1e-8)).objective_atol === 1e-8
    # the banner
    @test HyperShape.Methods._describe_stop(StopCriteria(objective_range = 1e-3)) ==
          "relative objective range ≤ 0.001 over 10 iterations"
    @test HyperShape.Methods._describe_stop(StopCriteria(objective_range = 1e-3, objective_atol = 1e-8)) ==
          "relative objective range ≤ 0.001 or < 1.0e-8 absolute over 10 iterations"
    hn = OptHistory(10, ())
    for f in (-1.0, -2.0, -2.0005, -2.0004)
      _record!(hn, (hn.n + 1, f, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    end
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 3), info(), hn, 0) === :objective_range
    @test _stop_reason(StopCriteria(objective_range = 1e-3, window = 4), info(), hn, 0) === nothing
    # kkt relative to the first iteration
    hk = OptHistory(10, ())
    # stationarity_rtol: reference = first finite value (NaN rows are skipped)
    hs = OptHistory(10, ())
    for (k, sv) in enumerate((NaN, NaN, 1.0, 0.5, 0.05))
      _record!(hs, (k, 1.0, NaN, sv, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    end
    sinfo(S) = HyperShape.Optimizers.StepInfo(true, 1.0, 1.0, NaN, 0.1, 0.1, 0.0, 1, NaN, S)
    @test _stop_reason(StopCriteria(stationarity_rtol = 0.1), sinfo(0.05), hs, 0) === :stationarity_rtol
    @test _stop_reason(StopCriteria(stationarity_rtol = 0.01), sinfo(0.05), hs, 0) === nothing
    @test _stop_reason(StopCriteria(stationarity_tol = 0.1), sinfo(0.05), hs, 0) === :stationarity_tol
    @test _stop_reason(StopCriteria(stationarity_tol = 0.1), sinfo(0.05), hs, hs.n - 1) === nothing   # first of a stage
    hn2 = OptHistory(10, ())
    _record!(hn2, (1, 1.0, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    _record!(hn2, (2, 1.0, NaN, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    @test _stop_reason(StopCriteria(stationarity_rtol = 0.1), sinfo(NaN), hn2, 0) === nothing
    _record!(hk, (1, 1.0, 10.0, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    _record!(hk, (2, 1.0, 0.05, NaN, 0.1, 0.1, 1, 1, 0, 1), (), (), (), ())
    @test _stop_reason(StopCriteria(kkt_rtol = 1e-2), info(0.05), hk, 0) === :kkt_rtol
    @test _stop_reason(StopCriteria(kkt_rtol = 1e-2), info(0.05), hk, 1) === nothing   # first iteration of a stage
    @test _stop_reason(StopCriteria(kkt_rtol = 1e-3), info(0.05), hk, 0) === nothing
    # the default criterion is reached on the small problem
    for (mk, lumped) in ((() -> SiMPL(), true), (() -> OC(), false))
      q = compliance_problem()
      method = lumped ? DensityMethod(mk(); metric = LumpedMass(q.dΩ)) : DensityMethod(mk())
      r = solve!(q.problem, method; maxiter = 300, verbose = 0)
      @test r.status === :converged && r.reason === :objective_range && r.iterations < 300
    end
    # grey monitor: history, table and closing line
    q = compliance_problem()
    io = IOBuffer()
    r = solve!(q.problem, DensityMethod(SiMPL(); metric = LumpedMass(q.dΩ)); maxiter = 4, stop = nothing, io,
               monitors = (grey = Grey(q.θ, q.dΩ),))
    out = String(take!(io))
    ρ = q.θ.ρ
    @test r.history.monitors.grey[end] ≈ 4 * sum(∫(ρ * (1 - ρ))q.dΩ) / sum(∫(1.0)q.dΩ)
    @test all(g -> 0 <= g <= 1, r.history.monitors.grey)
    @test occursin("grey", out) && occursin(", grey ", out)
    @test (solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 2, verbose = 0, stop = nothing).history.monitors |> isempty)
    @test_throws ArgumentError solve!(q.problem, DensityMethod(OC()); maxiter = 2, verbose = 0, monitors = (grey = q.θ,))
    θ2 = PhysicalFields(q.x; ρ = Identity(), E = :ρ => Identity())
    @test_throws ArgumentError Grey(θ2, q.dΩ)
    @test Grey(θ2, q.dΩ; field = :E).field === :E
    @test_throws MethodError Grey(q.x, q.dΩ)
    @test_throws r"give the measure of the domain, Grey\(θ, dΩ\)" Grey(θ2)
    @test_throws ArgumentError Continuation(kkt = q.H => [1.0, 2.0]; every = 2)   # a history column
    # grey through a checkpoint, P1 design
    dir = mktempdir()
    q1 = compliance_problem(; design = :P1)
    r1 = solve!(q1.problem, DensityMethod(OC()); maxiter = 3, verbose = 0, stop = nothing, monitors = (grey = Grey(q1.θ, q1.dΩ),),
                checkpoint = Checkpoint(filepath = dir, every = 3))
    @test all(isfinite, r1.history.monitors.grey) && load_checkpoint(dir).history.monitors.grey == r1.history.monitors.grey
    # banner: no "last stage only" without criteria
    io = IOBuffer()
    solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 1, io, verbose = 1, stop = StopCriteria(),
           continuation = Continuation(β = q.H => [1.0, 2.0]; every = 2))
    @test !occursin("last stage only", String(take!(io)))
  end

  @testset "Stopping: objective_atol and the warning at maxiter, end to end" begin
    srun(maxiter, stop; kw...) = (q = compliance_problem();
                                 solve!(q.problem, DensityMethod(SiMPL(); metric = LumpedMass(q.dΩ)); maxiter, stop, kw...))
    h = srun(8, nothing; verbose = 0).history.objective
    ranges = [maximum(view(h, k-2:k)) - minimum(view(h, k-2:k)) for k in 3:8]
    atol = 1.01 * ranges[end]
    kstop = 2 + findfirst(<(atol), ranges)             # the first iteration whose window of 3 is below atol
    io = IOBuffer()
    r = srun(20, StopCriteria(objective_range = 1e-12, window = 3, objective_atol = atol); verbose = 2, io)
    out = String(take!(io))
    @test r.status === :converged && r.reason === :objective_range && r.iterations == kstop
    @test r.history.objective == h[1:kstop]
    @test occursin("relative objective range ≤ 1.0e-12 or < $(atol) absolute over 3 iterations", out)
    @test !occursin("objective range not met", out)
    # objective_range never met: the run ends at maxiter and says so (with the hint of objective_atol)
    io = IOBuffer()
    r = srun(8, StopCriteria(objective_range = 1e-12, window = 3); verbose = 1, io)
    out = String(take!(io))
    @test r.status === :maxiter && r.history.objective == h
    @test occursin("maxiter with the objective range not met", out) && occursin("give objective_atol", out)
    io = IOBuffer()
    r = srun(8, StopCriteria(objective_range = 1e-12, window = 3, objective_atol = 1e-30); verbose = 1, io)
    out = String(take!(io))
    @test r.status === :maxiter && occursin("maxiter with the objective range not met", out) &&
          occursin("objective_atol 1e-30", out)
    io = IOBuffer()                                    # no warning without objective_range
    srun(8, StopCriteria(change_tol = 1e-30); verbose = 1, io)
    @test !occursin("objective range not met", String(take!(io)))
  end

  @testset "Defaults: metric of OC, stopping criteria, failure handling and the banner" begin
    default_stop = HyperShape.Methods.default_stop
    @test DensityMethod(OC()).default_metric && !DensityMethod(OC(); metric = Euclidean()).default_metric
    @test RejectStep() === RejectStep(shrink = 0.5, max_attempts = 5)
    for o in (OC(), SiMPL())
      d = default_stop(o)
      @test d.objective_range == 1e-3 && d.window == 10 && d.kkt_tol === nothing && d.kkt_rtol === nothing && d.change_tol === nothing
    end
    # the defaults give the same run as the same values written explicitly
    for (mkopt, lumped) in ((() -> OC(), false), (() -> SiMPL(), true))
      runs = map((true, false)) do dflt
        q = compliance_problem()
        method = lumped ? DensityMethod(mkopt(); metric = LumpedMass(q.dΩ)) : DensityMethod(mkopt())
        io = IOBuffer()
        r = dflt ? solve!(q.problem, method; maxiter = 8, io, verbose = 1) :
                   solve!(q.problem, method; maxiter = 8, io, verbose = 1, on_failure = RejectStep(shrink = 0.5, max_attempts = 5),
                          stop = default_stop(mkopt()))
        (r, String(take!(io)))
      end
      (r1, o1), (r2, o2) = runs
      @test r1.status == r2.status && r1.iterations == r2.iterations && r1.objective == r2.objective
      name = nameof(typeof(mkopt()))
      @test occursin("over 10 iterations (default)", o1) && !occursin("iterations (default)", o2)
      @test occursin("at most 5 attempts (default)", o1) && occursin("at most 5 attempts\n", o2)
    end
    io = IOBuffer()
    solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 2, io, verbose = 1, stop = nothing)
    out = String(take!(io))
    @test occursin("metric: Euclidean (default) (OC: only for the stationarity measure)", out) && occursin("stop: maxiter only · maxiter 2", out)
  end

  @testset "Extension points: Parameter, metric of the user, stop function" begin
    # a Parameter as a dependency of a state: solved again only when it changes
    q = compliance_problem()
    prm = Parameter(1.0)
    S2 = StateOperator(StaticLinearModel(q.l, q.a, q.U, q.V, q.bc; ls = LUSolver()), (q.θ, prm))
    HyperShape.Operators.apply!(S2, nothing)
    n0 = HyperShape.Operators.num_solves(S2)
    HyperShape.Operators.apply!(S2, nothing)
    @test HyperShape.Operators.num_solves(S2) == n0
    prm[] = 2.0
    HyperShape.Operators.apply!(S2, nothing)
    @test HyperShape.Operators.num_solves(S2) == n0 + 1
    # continued by Continuation: a Parameter that nothing of the problem declares is an error (nothing would notice
    # its change); declared by the objective (its parameters), it is continued
    prm[] = 1.0
    @test_throws r"the Parameter continued as p is not a dependency" solve!(q.problem, DensityMethod(OC()); maxiter = 6,
      verbose = 0, stop = nothing, continuation = Continuation(p = prm => [1.0, 2.0, 3.0]; every = 2))
    fq, dΩq = q.f, q.dΩ
    Cq = Functional((u, θ) -> ∫(fq * u)dΩq, q.S; dJdu = SelfAdjoint(), fields = q.θ, scale = :initial, parameters = (prm,))
    r = solve!(Optimization(q.z; objective = Cq, constraints = (volume = q.Vol,)), DensityMethod(OC()); maxiter = 6,
               verbose = 0, stop = nothing, continuation = Continuation(p = prm => [1.0, 2.0, 3.0]; every = 2))
    @test r.history.continuation.p == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0] && prm[] == 3.0
    @test_throws ArgumentError Continuation(p = prm => [1.0, NaN]; every = 2)
    # metric: a vector of weights or an object with metric_weights gives the same run as LumpedMass
    qm0 = compliance_problem()
    m = HyperShape.Methods.FunctionalOracle(qm0.problem, LumpedMass(qm0.dΩ)).metric
    runs = map((qq -> LumpedMass(qq.dΩ), qq -> copy(m), qq -> _UserMetric(m))) do mk
      qq = compliance_problem()
      solve!(qq.problem, DensityMethod(SiMPL(); metric = mk(qq)); maxiter = 4, verbose = 0, stop = nothing).history.objective
    end
    @test runs[1] == runs[2] == runs[3]
    @test_throws ArgumentError DensityMethod(SiMPL(); metric = :lumped)
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(SiMPL(); metric = ones(3)); maxiter = 2, verbose = 0)
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(SiMPL(); metric = -copy(m)); maxiter = 2, verbose = 0)
    io = IOBuffer()
    solve!(compliance_problem().problem, DensityMethod(SiMPL(); metric = _UserMetric(m)); maxiter = 1, verbose = 1, io, stop = nothing)
    @test occursin("metric: _UserMetric", String(take!(io)))
    # stop as a function of the user
    io = IOBuffer()
    r = solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 10, io, verbose = 1,
               stop = (info, h, ctx) -> h.n >= 3 && ctx.iteration == 3)
    out = String(take!(io))
    @test r.status === :converged && r.reason === :custom && r.iterations == 3
    @test occursin("stop: function of the user", out) && occursin("criterion of the user met", out)
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 2, verbose = 0, stop = 1e-3)
    # the history the function receives is trimmed to the iterations done; a non-Bool result is an error
    seen = Int[]
    r = solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 6, verbose = 0,
               stop = (info, h, ctx) -> (push!(seen, length(h.objective) - h.n); all(isfinite, h.objective) && h.n >= 2))
    @test r.reason === :custom && r.iterations == 2 && all(==(0), seen)
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 3, verbose = 0,
                                      stop = (info, h, ctx) -> 1)
    # a callable object
    r = solve!(compliance_problem().problem, DensityMethod(OC()); maxiter = 6, verbose = 0, stop = _StopAt(3))
    @test r.reason === :custom && r.iterations == 3
    # metric_weights with a typed z
    qt = compliance_problem()
    rt = solve!(qt.problem, DensityMethod(SiMPL(); metric = _TypedMetric(copy(m))); maxiter = 2, verbose = 0, stop = nothing)
    @test rt.iterations == 2
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(SiMPL(); metric = _StopAt(1)); maxiter = 2, verbose = 0)
    # the same object continued under two names
    @test_throws ArgumentError Continuation(a = prm => [1.0, 2.0], b = prm => [3.0, 4.0]; every = 2)
    # a Parameter read by the functional only: declared in its parameters, the value follows it
    qw = compliance_problem()
    w = Parameter(1.0)
    dΩw = qw.dΩ
    Fw = Functional(θ -> w[] * sum(∫(θ.ρ)dΩw), qw.θ; dJdθ = θ -> (δ -> ∫(w[] * δ)dΩw), scale = 1.0, parameters = (w,))
    Fn = Functional(θ -> w[] * sum(∫(θ.ρ)dΩw), qw.θ; dJdθ = θ -> (δ -> ∫(w[] * δ)dΩw), scale = 1.0)
    ctxw = OptContext(:optimization)
    v1, n1 = functional_value(Fw, ctxw), functional_value(Fn, ctxw)
    w[] = 2.0
    @test functional_value(Fw, ctxw) ≈ 2 * v1 && functional_value(Fn, ctxw) == n1   # without parameters: stale
    @test_throws ArgumentError Functional(θ -> 0.0, qw.θ; dJdθ = θ -> (δ -> ∫(δ)dΩw), scale = 1.0, parameters = (1.0,))
  end

  @testset "Screen output" begin
    io = IOBuffer()
    q = compliance_problem(; init = 0.6)
    cnt = Ref(0)
    r = solve!(q.problem, DensityMethod(SiMPL(); metric = LumpedMass(q.dΩ)); maxiter = 6, io,
               stop = StopCriteria(kkt_tol = 1e-12), continuation = Continuation(β = q.H => [1.0, 2.0]; every = 3),
               on_failure = RejectStep(shrink = 0.5, max_attempts = 3))
    out = String(take!(io))
    @test occursin("HyperShape · DensityMethod(SiMPL)", out) && occursin("continuation β: 1 → 2", out)
    @test occursin("scaled towards the lower bound", out)
    @test occursin("objective", out) && occursin(" f/F ", out) && !occursin("f/a/F", out)     # a self-adjoint compliance
    @test count(l -> occursin(r"^\s+\d+\s+\d\.\d{6}e[+-]\d\d", l), split(out, '\n')) == 6   # one row per iteration
    @test occursin("→ β = 2 (stage 2 of 2)", out)
    @test occursin("⚠ maximum number of iterations (6)", out) && occursin("solves: forward", out)
    # level 1: no rows
    io = IOBuffer()
    q = compliance_problem()
    solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 3, verbose = 1, io, stop = StopCriteria(change_tol = 1.0),
           on_failure = RejectStep(shrink = 0.5, max_attempts = 3))
    out = String(take!(io))
    @test occursin("✓ converged", out) && !occursin("f/F", out)
    # a rejected step and a failure
    io = IOBuffer()
    cnt[] = 0
    q = compliance_problem(; solve_flag = () -> (cnt[] += 1; cnt[] != 3 && cnt[] < 6))
    @test_throws OptimizationFailure solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 6, io,
                                            on_failure = RejectStep(shrink = 0.5, max_attempts = 2), stop = nothing)
    out = String(take!(io))
    @test occursin("✗ iteration 2: the forward problem did not converge", out) && occursin("(2 attempts)", out)
    @test occursin("✗ failed after", out)
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 2,
                                      verbose = 5, on_failure = RejectStep(shrink = 0.5, max_attempts = 3), stop = nothing)
  end

  @testset "Resume: changed bound, memory of the step, state after an exception, SiMPL with AL" begin
    # a linear constraint whose bound is changed on resume follows the new bound (the saved offset is not used)
    mk(frac) = begin
      q = compliance_problem()
      dΩ = q.dΩ
      q = (; q..., vol = sum(∫(1.0)dΩ))
      Vraw = Functional(θ -> sum(∫(θ.ρ)dΩ), q.θv; dJdθ = θ -> (δ -> ∫(δ)dΩ), scale = 1.0, linear = true)
      (q, Optimization(q.z; objective = q.C, constraints = (volume = Constraint(Vraw; max = frac * q.vol),)), Vraw)
    end
    dir = mktempdir()
    q, pb, _ = mk(0.4)
    solve!(pb, DensityMethod(OC()); maxiter = 4, verbose = 0, stop = nothing, checkpoint = Checkpoint(filepath = dir, every = 4))
    q, pb, Vraw = mk(0.3)
    solve!(pb, DensityMethod(OC()); maxiter = 30, verbose = 0, stop = nothing, resume = dir)
    @test functional_value(Vraw, nothing) / q.vol <= 0.3 + 1e-3

    # the memory of the step: copied in its order, numbers as Float64; wrong entries fail when captured
    cm = HyperShape.Methods._capture_memory
    v = Float32[1, 2, 3, 4]
    m = cm((v = v, k = 3, flag = true), 4, OC())
    @test keys(m) == (:v, :k, :flag) && m.v isa Vector{Float64} && m.v == v && m.k === 3.0 && m.flag === 1.0
    v[1] = 9
    @test m.v[1] == 1.0
    @test_throws ArgumentError cm((w = [1.0, 2.0],), 4, OC())
    @test_throws ArgumentError cm((t = (1.0, 2.0),), 4, OC())
    @test_throws ArgumentError cm((n = nothing,), 4, OC())
    @test_throws ArgumentError cm([1.0], 4, OC())
    st = OptState(1, 0, 1, collect(1.0:4), [:ρ], Dict(:ρ => 0), Symbol[], (objective = 1.0,), OptHistory(2), "M", "X",
                  (v = [1.0, 2, 3, 4], k = 3.0, w = [4.0, 3, 2, 1]), Dict{Symbol,Symbol}(), nothing, Dict{Symbol,Float64}(),
                  "FixedMesh", 0)
    d2 = mktempdir()
    HyperShape.Methods._write_checkpoint(Checkpoint(filepath = d2, every = 1), st)
    @test isequal(load_checkpoint(d2).memory, st.memory)
    write(joinpath(d2, "memory_1.bin"), zeros(3))
    @test_throws ArgumentError load_checkpoint(d2)

    # SiMPL with an augmented Lagrangian (μ growing): resumed from a file, twice, and from problem.state[]
    mkal() = begin
      p = state_problem(; n = 16, init = fill(0.4, 256))
      B0 = functional_value(p.boundary(scale = 1.0), nothing)
      pb = Optimization(objective = p.compliance(scale = :initial),
                        constraints = (volume = Volume(p.θ, p.dΩ; max_fraction = 0.4),
                                       boundary = Constraint(p.boundary(scale = :bound); min = 0.5B0)))
      p, pb
    end
    lag = AugmentedLagrangian(Bertsekas(μ0 = 0.5, growth = 1.5, window = 3, progress = Inf, μmax = 50.0))
    run(p, pb, maxiter; kw...) = solve!(pb, DensityMethod(SiMPL(); metric = LumpedMass(), lagrangian = lag); maxiter,
                                        verbose = 0, stop = nothing, kw...)
    p, pb = mkal(); ra = run(p, pb, 12); za = copy(get_values(pb.z))
    d3 = mktempdir()
    p, pb = mkal(); run(p, pb, 4; checkpoint = Checkpoint(filepath = d3, every = 4)); st4 = pb.state[]
    # the state in memory and the one read from the file are the same, field by field
    ck = load_checkpoint(d3)
    for f in fieldnames(OptState)
      f === :history || @test isequal(getfield(ck, f), getfield(st4, f))
    end
    @test isequal(ck.history.objective, st4.history.objective) && isequal(ck.history.penalty_values, st4.history.penalty_values)
    p, pb = mkal(); rb = run(p, pb, 12; resume = d3)
    @test get_values(pb.z) == za && rb.history.objective == ra.history.objective
    @test isequal(rb.history.multipliers.boundary, ra.history.multipliers.boundary) && rb.multipliers == ra.multipliers
    p, pb = mkal(); run(p, pb, 8; resume = st4, checkpoint = Checkpoint(filepath = d3, every = 4))
    p, pb = mkal(); run(p, pb, 12; resume = d3)
    @test get_values(pb.z) == za

    # after an exception: the state of the last accepted iteration, without the memory of the step, and no
    # message about a checkpoint when there is none; it can be resumed
    q = compliance_problem()
    buf = IOBuffer()
    @test_throws ErrorException solve!(q.problem, DensityMethod(SiMPL(); metric = LumpedMass()); maxiter = 8, verbose = 1,
                                       io = buf, stop = (info, h, ctx) -> h.n >= 4 ? error("boom") : false)
    st = q.problem.state[]
    @test st isa OptState && st.memory === nothing && st.iteration == length(st.history) && st.iteration in (3, 4)
    @test !occursin("checkpoint", String(take!(buf)))
    r = solve!(q.problem, DensityMethod(SiMPL(); metric = LumpedMass()); maxiter = 8, verbose = 0, stop = nothing, resume = st)
    @test length(r.history) == 8
  end

  @testset "Factories and rebuilds: Optimization(model; design_setup, physics_setup), RebuildCheck" begin
    RC = HyperShape.Methods.RebuildCheck
    model = mbb_model(24, 8)
    method(opt) = DensityMethod(opt === :OC ? OC() : SiMPL(); metric = LumpedMass())
    # a run of 24 iterations, β = 1, 2, 4 every 8 (a jump after iterations 8 and 16)
    function run(; opt = :SiMPL, order = 0, linear = false, al = false, frozen = false, maxiter = 24, verbose = 0, kw...)
      proj = TanhProjection(β = 1.0, η = 0.5)
      ds, ps = mbb_factories(; order, linear, al, frozen, proj, output = false)
      pb = Optimization(model; design_setup = ds, physics_setup = ps)
      r = solve!(pb, method(opt); maxiter, verbose, stop = nothing,
                 continuation = linear ? nothing : Continuation(β = proj => [1.0, 2.0, 4.0]; every = 8), kw...)
      pb, r
    end

    # the problem built by the factories: names kept, the same run as the problem built from its functionals
    pb, r = run(; maxiter = 6)
    @test r.problem === pb && pb.setup !== nothing
    @test haskey(pb.physics, :θ) && pb.physics.θ isa PhysicalFields && pb.design.x isa DesignFields
    proj = TanhProjection(β = 1.0, η = 0.5)
    ds, ps = mbb_factories(; proj, output = false)
    d = ds(model)
    p = ps(model, d.x)
    plain = Optimization(d.z; objective = p.objective, constraints = p.constraints)
    rp = solve!(plain, method(:SiMPL); maxiter = 6, verbose = 0, stop = nothing, monitors = p.monitors,
                continuation = Continuation(β = proj => [1.0, 2.0, 4.0]; every = 8))
    @test same_history(rp.history, r.history) && get_values(rp.z) == get_values(r.z)
    @test rp.problem === plain && plain.setup === nothing && plain.physics.objective === p.objective
    rep = check_consistency(pb)
    @test rep.passed && length(rep.results) >= 2

    # RebuildCheck gives the run of FixedMesh bit for bit (solve counts aside): SiMPL, P0 and projected volume before a
    # jump and in the middle of a stage, both factories or the physics only, several events; OC with P1 and linear
    # volume, and the augmented Lagrangian with a frozen zone, with several events (three cases: each run compiles)
    cases = [(; opt = :SiMPL) => (RC(at = 8), RC(at = 11), RC(at = 11, what = :physics), RC(every = 5)),
             (; opt = :OC, order = 1, linear = true) => (RC(every = 5),),
             (; opt = :SiMPL, al = true, frozen = true) => (RC(every = 5),)]
    for (c, ds) in cases
      _, ref = run(; c...)
      for d in ds
        pbe, re = run(; c..., discretization = d)
        ok = same_history(re.history, ref.history) && get_values(re.z) == get_values(ref.z)
        ok || @info "RebuildCheck differs" c d
        @test ok
        @test re.problem !== pbe                           # the last problem, built by the last rebuild
        @test pbe.state[].events == (d.every > 0 ? 4 : 1)
        @test (d.what === :physics) == (re.problem.z === pbe.z)
        @test sum(re.history.forward) == sum(ref.history.forward)     # the solves of a rebuild are not in the rows
        @test pbe.state[] === re.problem.state[]
      end
    end

    # banner, event line and summary; a factory that captures something that changes gives "differs"
    buf = IOBuffer()
    run(; maxiter = 10, discretization = RC(at = 5), verbose = 1, io = buf)
    s = String(take!(buf))
    @test occursin("discretization: RebuildCheck, design and physics rebuilt at iteration 5 (same mesh)", s)
    @test occursin("problem from design_setup/physics_setup", s)
    @test occursin("iteration 5: design and physics rebuilt", s) && occursin("objective at the rebuilt problem: identical", s)
    @test occursin("1 rebuild event", s)
    buf = IOBuffer()
    run(; maxiter = 4, verbose = 1, io = buf)
    @test occursin("discretization: fixed mesh (default)", String(take!(buf)))
    ncalls = Ref(0)
    ds, ps = mbb_factories(; proj = TanhProjection(β = 1.0, η = 0.5), output = false, load = () -> (ncalls[] += 1; 1.0 + 0.1 * (ncalls[] - 1)))
    pb = Optimization(model; design_setup = ds, physics_setup = ps)
    buf = IOBuffer()
    solve!(pb, method(:SiMPL); maxiter = 6, verbose = 1, io = buf, stop = nothing, discretization = RC(at = 3))
    @test occursin(r"objective at the rebuilt problem: differs by [0-9.e-]+ \(relative\)", String(take!(buf)))

    # the contract: due allocates nothing, labels, errors of RebuildCheck
    d = RC(every = 3)
    HyperShape.Methods.due(d, 6, nothing, nothing, nothing)
    @test @allocated(HyperShape.Methods.due(d, 6, nothing, nothing, nothing)) == 0
    @test HyperShape.Methods.due(RC(at = [3, 9]), 9, nothing, nothing, nothing) && !HyperShape.Methods.due(RC(at = 3), 4, nothing, nothing, nothing)
    @test !HyperShape.Methods.needs_setup(FixedMesh()) && HyperShape.Methods.needs_setup(d)
    @test_throws ArgumentError RC()
    @test_throws ArgumentError RC(at = 3, every = 2)
    @test_throws ArgumentError RC(every = 0)
    @test_throws ArgumentError RC(at = 3, what = :mesh)

    # errors when the problem is built
    ds0, ps0 = mbb_factories(; output = false)
    @test_throws ArgumentError Optimization(model; design_setup = m -> (; z = ds0(m).z), physics_setup = ps0)
    @test_throws ArgumentError Optimization(model; design_setup = ds0, physics_setup = (m, x) -> (; C = 1))
    @test_throws ArgumentError Optimization(model; design_setup = ds0,
                                            physics_setup = (m, x) -> (r = ps0(m, x); (; objective = r.objective, monitor = r.monitors)))
    other = mbb_model(24, 8)
    @test_throws ArgumentError Optimization(model; design_setup = m -> ds0(other), physics_setup = ps0)
    dz = ds0(model)
    @test_throws ArgumentError Optimization(model; design_setup = m -> dz, physics_setup = (m, x) -> ps0(m, ds0(m).x))

    # errors of solve!: discretisation without factories, monitors or driver given twice or tied to the old problem,
    # metric tied to the mesh, factories that capture the variables, the functionals or a continued projection
    q = compliance_problem()
    @test_throws ArgumentError solve!(q.problem, method(:SiMPL); maxiter = 3, verbose = 0, discretization = RC(at = 1))
    ds, ps = mbb_factories(; output = true)
    pb = Optimization(model; design_setup = ds, physics_setup = ps)
    grey = Grey(pb.physics.θ, pb.physics.dΩ)
    @test_throws ArgumentError solve!(pb, method(:SiMPL); maxiter = 3, verbose = 0, monitors = (g2 = grey,))
    post0 = OptPostProcessor(every = 1)
    postd = OptPostProcessor((post, ctx) -> nothing; every = 1)
    @test_throws ArgumentError solve!(pb, method(:SiMPL); maxiter = 3, verbose = 0, post = postd)
    dsn, psn = mbb_factories(; output = false, monitors = false)
    pbn = Optimization(model; design_setup = dsn, physics_setup = psn)
    @test_throws ArgumentError solve!(pbn, method(:SiMPL); maxiter = 3, verbose = 0, post = post0)
    @test_throws ArgumentError solve!(pbn, method(:SiMPL); maxiter = 3, verbose = 0, post = postd, discretization = RC(at = 1))
    @test_throws ArgumentError solve!(pbn, method(:SiMPL); maxiter = 3, verbose = 0, monitors = (grey = Grey(pbn.physics.θ, pbn.physics.dΩ),),
                                      discretization = RC(at = 1))
    @test_throws ArgumentError solve!(pbn, DensityMethod(SiMPL(); metric = LumpedMass(pbn.physics.dΩ)); maxiter = 3, verbose = 0,
                                      discretization = RC(at = 1))
    r = solve!(pbn, method(:SiMPL); maxiter = 3, verbose = 0, stop = nothing,
               monitors = (grey = Grey(pbn.physics.θ, pbn.physics.dΩ),))           # without factory monitors, FixedMesh: allowed
    @test haskey(r.history.monitors, :grey)
    dsx, psx = mbb_factories(; output = false)
    dfix = dsx(model)
    pbx = Optimization(model; design_setup = m -> dfix, physics_setup = psx)
    # a design_setup that returns the same design is a rebuild of the physics only (on the same mesh it is harmless;
    # on another mesh its spaces are not on the new model, an error when the problem is built)
    rx = solve!(pbx, method(:SiMPL); maxiter = 4, verbose = 0, stop = nothing, discretization = RC(at = 2))
    @test rx.problem.z === pbx.z
    dsy, psy = mbb_factories(; output = false)
    pfix = Ref{Any}(nothing)
    psfix = (m, x) -> (pfix[] === nothing && (pfix[] = psy(m, x)); pfix[])
    pby = Optimization(model; design_setup = dsy, physics_setup = psfix)
    @test_throws r"same objective" solve!(pby, method(:SiMPL); maxiter = 4, verbose = 0, stop = nothing,
                                          discretization = RC(at = 2, what = :physics))
    proj = TanhProjection(β = 1.0, η = 0.5)
    ncalls = Ref(0)
    psp = (m, x) -> (ncalls[] += 1; mbb_factories(; output = false, proj = ncalls[] == 1 ? proj : TanhProjection(β = 1.0, η = 0.5))[2](m, x))
    pbp = Optimization(model; design_setup = mbb_factories()[1], physics_setup = psp)
    @test_throws r"TanhProjection continued as β" solve!(pbp, method(:SiMPL); maxiter = 4, verbose = 0, stop = nothing,
                                                         continuation = Continuation(β = proj => [1.0, 2.0]; every = 2),
                                                         discretization = RC(at = 2))
    ncalls[] = 0
    psc = (m, x) -> (ncalls[] += 1; mbb_factories(; output = false, al = ncalls[] > 1)[2](m, x))
    pbc = Optimization(model; design_setup = mbb_factories()[1], physics_setup = psc)
    @test_throws r"the constraints changed" solve!(pbc, method(:SiMPL); maxiter = 4, verbose = 0, stop = nothing,
                                                   discretization = RC(at = 2))

    # output: the same files and the same collection with and without rebuilds; a checkpoint after a rebuild resumes
    function out_run(d, dir; maxiter = 12, output = true, kw...)
      proj = TanhProjection(β = 1.0, η = 0.5)
      ds, ps = mbb_factories(; proj, output)
      pb = Optimization(model; design_setup = ds, physics_setup = ps)
      post = output ? OptPostProcessor(every = 2, filepath = joinpath(dir, "vtk"), async = false) : nothing
      r = solve!(pb, method(:SiMPL); maxiter, verbose = 0, stop = nothing, post, discretization = d,
                 continuation = Continuation(β = proj => [1.0, 2.0, 4.0]; every = 8),
                 checkpoint = Checkpoint(filepath = joinpath(dir, "ck"), every = 3), kw...)
      pb, r
    end
    da, db = mktempdir(), mktempdir()
    _, ra = out_run(FixedMesh(), da)
    _, rb = out_run(RC(every = 4), db)
    @test same_history(ra.history, rb.history)
    fa, fb = sort(readdir(joinpath(da, "vtk"))), sort(readdir(joinpath(db, "vtk")))
    @test fa == fb && "optimization.pvd" in fa && length(fa) >= 6
    @test read(joinpath(da, "vtk", "optimization.pvd"), String) == read(joinpath(db, "vtk", "optimization.pvd"), String)
    for f in fa
      endswith(f, ".vtu") && @test read(joinpath(da, "vtk", f)) == read(joinpath(db, "vtk", f))
    end
    ck = load_checkpoint(joinpath(db, "ck"))
    @test ck.discretization == "RebuildCheck" && ck.events == 2 && ck.iteration == 12
    # a checkpoint written right after a rebuild (iteration 9 of every = 3, a rebuild at 8): resume it with FixedMesh
    dc = mktempdir()
    out_run(RC(at = 8), dc; maxiter = 9)
    ck = load_checkpoint(joinpath(dc, "ck"))
    @test ck.events == 1 && ck.iteration == 9 && ck.memory !== nothing
    dd = mktempdir()
    _, rd = out_run(FixedMesh(), dd; output = false, resume = joinpath(dc, "ck"))
    @test same_history(rd.history, ra.history) && get_values(rd.z) == get_values(ra.z)
    @test load_checkpoint(joinpath(dd, "ck")).events == 1
    # an exception in a factory at a rebuild: checkpoint from the state of the event (with the memory), then rethrown
    ncalls[] = 0
    psb = (m, x) -> (ncalls[] += 1; ncalls[] > 1 && error("boom in physics_setup"); mbb_factories(; output = false)[2](m, x))
    pbb = Optimization(model; design_setup = mbb_factories()[1], physics_setup = psb)
    de = mktempdir()
    @test_throws ErrorException solve!(pbb, method(:SiMPL); maxiter = 6, verbose = 0, stop = nothing,
                                       discretization = RC(at = 4), checkpoint = Checkpoint(filepath = de, every = 5))
    cke = load_checkpoint(de)
    @test cke.iteration == 4 && cke.memory !== nothing
    # the same when the check after the rebuild fails (factories that change the constraints)
    ncalls[] = 0
    pbc = Optimization(model; design_setup = mbb_factories()[1], physics_setup = psc)
    dg = mktempdir()
    @test_throws r"the constraints changed" solve!(pbc, method(:SiMPL); maxiter = 6, verbose = 0, stop = nothing,
                                                   discretization = RC(at = 4), checkpoint = Checkpoint(filepath = dg, every = 3))
    ckg = load_checkpoint(dg)
    @test ckg.iteration == 4 && ckg.memory !== nothing && pbc.state[].iteration == 4

    # review fixes: the scaled start survives rebuilds; an output with typed arguments; a discretisation of the user
    # that keeps the design (rebuild(…; what = :physics)); OC with its move continued; a resume at an iteration of a rebuild
    function scaled(d)
      ds, ps = mbb_factories(; linear = true, output = false)
      pb = Optimization(model; design_setup = ds, physics_setup = ps)
      set_values!(pb.z, fill(0.8, length(pb.z)))
      solve!(pb, method(:SiMPL); maxiter = 6, verbose = 0, stop = nothing, discretization = d)
    end
    r0, r1 = scaled(FixedMesh()), scaled(RC(at = 3))
    @test r0.start_scaling !== nothing && r1.start_scaling == r0.start_scaling && same_history(r0.history, r1.history)
    dsT, psT = mbb_factories(; output = false)
    psTyped = (m, x) -> (r = psT(m, x); (; r..., output = (post::OptPostProcessor, ctx) -> nothing))
    @test Optimization(model; design_setup = dsT, physics_setup = psTyped) isa Optimization
    @test_throws ArgumentError Optimization(model; design_setup = dsT, physics_setup = (m, x) -> (; psT(m, x)..., output = 1))
    @test_throws ArgumentError Optimization(model; design_setup = dsT)
    @test_throws ArgumentError Optimization(pb.design.x; objective = pb.objective)
    _, ref = run(; maxiter = 10)
    for what in (:physics, :design)
      buf = IOBuffer()
      pbk, rk = run(; maxiter = 10, discretization = _KeepDesign(4, what), verbose = 1, io = buf)
      s = String(take!(buf))
      @test same_history(rk.history, ref.history) && (rk.problem.z === pbk.z) == (what === :physics)
      @test occursin("discretization: _KeepDesign", s) && occursin("iteration 4: " * (what === :physics ? "physics" : "design and physics") * " rebuilt", s)
    end
    @test_throws ArgumentError HyperShape.Methods.rebuild(pb; what = :physics, model = mbb_model(24, 8))
    pbm = HyperShape.Methods.rebuild(pb; model = mbb_model(24, 8))
    @test pbm.setup.model !== pb.setup.model && pbm.state === pb.state
    function oc_run(d)
      proj = TanhProjection(β = 1.0, η = 0.5)
      ds, ps = mbb_factories(; proj, output = false)
      pb = Optimization(model; design_setup = ds, physics_setup = ps)
      opt = OC(move = 0.2)
      r = solve!(pb, DensityMethod(opt; metric = LumpedMass()); maxiter = 12, verbose = 0, stop = nothing, discretization = d,
                 continuation = Continuation(β = proj => [1.0, 2.0, 4.0], move = opt => [0.2, 0.1, 0.05]; every = 4))
      r, opt
    end
    (ra, oa), (rb, ob) = oc_run(FixedMesh()), oc_run(RC(every = 3))
    @test same_history(ra.history, rb.history) && get_values(ra.z) == get_values(rb.z) && oa.move == ob.move == 0.2
    dr = mktempdir()
    pbr, _ = run(; maxiter = 8, discretization = RC(every = 4), checkpoint = Checkpoint(filepath = dr, every = 4))
    @test pbr.state[].events == 1                   # at 4; none at 8, the last iteration
    pbs, rs = run(; maxiter = 16, discretization = RC(every = 4), resume = dr)
    _, rf = run(; maxiter = 16, discretization = RC(every = 4))
    @test same_history(rs.history, rf.history) && get_values(rs.z) == get_values(rf.z)
    @test pbs.state[].events == 2 && rf.problem.state[].events == 3   # resumed at 8: no rebuild at 8 (4 and 12 only)
    buf = IOBuffer()
    run(; maxiter = 4, discretization = RC(at = 9), verbose = 1, io = buf)
    @test occursin("no rebuild before maxiter", String(take!(buf)))
  end

  @testset "Solves of the step (step_solves): none for density methods, the hook of a step of the user" begin
    @test HyperShape.step_solves === HyperShape.Methods.step_solves
    @test Base.ispublic(HyperShape, :step_solves) && !Base.isexported(HyperShape, :step_solves)
    @test :step_solves in propertynames(OptHistory(1)) && OptHistory(3).step_solves == zeros(Int, 3)
    # OC and SiMPL: 0 in every row; no counter s in the table, no step in the summary
    for opt in (OC(), SiMPL())
      io = IOBuffer()
      q = compliance_problem()
      r = solve!(q.problem, DensityMethod(opt; metric = LumpedMass(q.dΩ)); maxiter = 4, stop = nothing, io)
      out = String(take!(io))
      @test r.history.step_solves == zeros(Int, 4)
      @test occursin(" f/F ", out) && !occursin("f/F/s", out) && !occursin(", step ", out)
      @test occursin(r"solves: forward \d+, adjoint \d+, filter \d+ · time", out)
      @test HyperShape.step_solves(HyperShape.Methods.stepper(DensityMethod(opt; metric = Euclidean())), nothing) === nothing
    end
    # a step of the user without the hook: zeros, no column
    io = IOBuffer()
    r = solve!(compliance_problem().problem, _GradMethod(); maxiter = 3, stop = nothing, io)
    @test r.history.step_solves == zeros(Int, 3) && !occursin("f/F/s", String(take!(io)))
    # with the hook: the loop differences it per iteration, rejected attempts and shrink! in the row of the iteration
    cnt = Ref(0)
    q = compliance_problem(; solve_flag = () -> (cnt[] += 1; cnt[] != 4))
    io = IOBuffer()
    r = solve!(q.problem, _CountMethod(); maxiter = 6, stop = nothing, io, on_failure = RejectStep(shrink = 0.5, max_attempts = 3))
    out = String(take!(io))
    h = r.history
    @test count(>(1), h.attempts) == 1
    @test h.step_solves == [2a + (a - 1) for a in h.attempts]     # 2 per attempt, 1 per shrink!
    @test sum(h.step_solves) == r.state.n[]
    @test occursin(" f/F/s ", out) && occursin(", step $(r.state.n[]) · time", out)
    kr = findfirst(>(1), h.attempts)
    @test occursin(Regex("\\s\\d+/\\d+/$(h.step_solves[kr])\\s"), out)      # the row with the rejected attempts
    # a checkpoint keeps the column; a resumed run gives the same history
    dir = mktempdir()
    r1 = solve!(compliance_problem().problem, _CountMethod(); maxiter = 3, stop = nothing, verbose = 0,
                checkpoint = Checkpoint(filepath = dir, every = 3))
    r2 = solve!(compliance_problem().problem, _CountMethod(); maxiter = 5, stop = nothing, verbose = 0, resume = dir)
    @test load_checkpoint(dir).history.step_solves == r1.history.step_solves == fill(2, 3)
    @test r2.history.step_solves == fill(2, 5)
    # a failure prints the step solves in its summary
    io = IOBuffer()
    cnt[] = 0
    q = compliance_problem(; solve_flag = () -> (cnt[] += 1; cnt[] < 4))
    @test_throws OptimizationFailure solve!(q.problem, _CountMethod(); maxiter = 6, stop = nothing, io,
                                            on_failure = RejectStep(shrink = 0.5, max_attempts = 2))
    @test occursin(r"solves: forward \d+, adjoint \d+, filter \d+, step \d+ · time", String(take!(io)))
  end
end
