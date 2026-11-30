# The limit cycle of ReactionDiffusion with the linear reaction: the detector on synthetic sequences, and a run that
# cycles (the warning at maxiter and reason = :limit_cycle) against the same run with a smaller Δt (no warning)

@testset "Limit cycle of ReactionDiffusion" begin
  @testset "the detector on synthetic sequences; no allocation" begin
    a, b, d = rand(200), rand(200), rand(200)
    drift = 1e-3 .* rand(200)
    m = ones(200)
    function run(seq; n = 40)
      c = RDM._CycleMeter(200)
      z = zeros(200)
      for k in 1:n
        z .= seq(k)
        RDM._cycle_record!(c, z, m)
      end
      RDM._limit_cycle(c, 1.0)
    end
    s2 = run(k -> isodd(k) ? a : b)
    @test s2 !== nothing && s2.period == 2 && s2.ratio < 1e-12
    s3 = run(k -> (a, b, d)[mod1(k, 3)])
    @test s3 !== nothing && s3.period == 3 && s3.ratio < 1e-12
    s3d = run(k -> (a, b, d)[mod1(k, 3)] .+ k .* drift)
    @test s3d !== nothing && s3d.period == 3
    @test run(k -> a .* (1 - 0.9^k)) === nothing                  # converging: the design does not come back
    @test run(k -> isodd(k) ? a : b; n = 12) === nothing         # the window is not full
    c = RDM._CycleMeter(200)
    for k in 1:20
      RDM._cycle_record!(c, isodd(k) ? a : b, m)
    end
    @test (@allocated RDM._cycle_record!(c, a, m)) == 0
    @test (@allocated RDM._limit_cycle(c, 1.0)) == 0
  end

  # J = ∫(χ − 0.3)² on a nodal density, no state: the step moves every node by about Δt whatever its distance to the
  # optimum, so with the default Δt = 0.4 the design alternates between two designs
  function quadratic_density()
    model = CartesianDiscreteModel((0, 2, 0, 1), (20, 10))
    dΩ = Measure(Triangulation(model), 2)
    Vφ = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
    z = OptVariables(φ = FieldVariable(Vφ; bounds = (0.0, 1.0), init = 0.5))
    θ = PhysicalFields(DesignFields(z); χ = :φ)
    J = Functional(θ -> sum(∫((θ.χ - 0.3) * (θ.χ - 0.3))dΩ), θ; dJdθ = θ -> (χ = δ -> ∫(2.0 * (θ.χ - 0.3) * δ)dΩ,),
                   scale = 1.0)
    Optimization(z; objective = J, constraints = (volume = Volume(θ, dΩ; max_fraction = 0.5),))
  end
  @testset "a run in a limit cycle: the warning and the reason" begin
    io = IOBuffer()
    r = solve!(quadratic_density(), rd(); maxiter = 30, verbose = 1, io)
    out = String(take!(io))
    @test r.status === :maxiter && r.reason === :limit_cycle
    @test occursin("⚠ maxiter in a limit cycle: the design comes back every 2 iterations", out)
    @test occursin("reduce Δt (now 0.4, try 0.2)", out)
    @test occursin("OptResult(:maxiter (limit_cycle)", sprint(show, r))
    io = IOBuffer()
    r0 = solve!(quadratic_density(), rd(); maxiter = 30, verbose = 0, io)
    @test r0.reason === :limit_cycle && isempty(String(take!(io)))
    r1 = solve!(quadratic_density(), rd(); maxiter = 30, stop = nothing, verbose = 0)
    @test r1.status === :maxiter && r1.reason === nothing        # maxiter asked for: nothing said
  end
  @testset "the same run with a small Δt: still approaching, no warning" begin
    io = IOBuffer()
    r = solve!(quadratic_density(), rd(; Δt = 0.005); maxiter = 30, verbose = 1, io)
    out = String(take!(io))
    @test r.status === :maxiter && r.reason === nothing
    @test !occursin("limit cycle", out)
  end
end
