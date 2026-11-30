# Part 2 of test/Validation (group validation2): the force inverter and heat conduction (inverter.jl, heat_flux.jl,
# heat_vtp.jl). The builders without optimising, Taylor tests (the inverter is the first case of the bank whose adjoint
# is not the state), short runs checked by invariants and by the rules of the bank, the volume-to-point problem against
# the reference driver in Octave (data/vtp, 1 % on J) and the facts documented on the Benchmarks pages (a change makes
# the test fail: update the page).
@testset "Validation: mechanisms and heat conduction" begin

  @testset "Benchmark helpers: mechanisms and heat conduction" begin
    for d in (:density, :levelset, :rd_density)
      b = build_mechanism(; design = d, nx = 40, ny = 20, (d === :density ? (; rmin = 0.05) : (;))...)
      @test all(k -> haskey(b, k), KEYS) && b.n == (40, 20) && b.hcell == (0.025, 0.025) && b.vf == 0.3 && b.kind === :inverter
      @test all(≈(d === :levelset ? 1.0 : 0.3), b.cells())                   # the start: solid level set, uniform density
      @test b.jbin(trues(800)) > 0 && b.jbin(falses(800)) > 0                # solid or void, the output port follows the force
      # J_bin of the solid design is the objective of the solid start: the same springs and the same output functional
      d === :levelset && @test functional_value(b.C, b.problem.ctx) ≈ b.jbin(trues(800)) rtol = 1e-10
    end
    @test_throws ArgumentError build_mechanism(; design = :levelset, nx = 40, ny = 25)    # ports of 2.5 cells
    @test_throws ArgumentError mechanism_geometry(:gripper, 40, 20)
    for p in HEAT_PROBLEMS, d in (:density, :levelset, :rd_density)
      b = build_heat(; problem = p, design = d, nx = 20, ny = 20, (d === :density ? (; rmin = 0.1) : (;))...)
      @test all(k -> haskey(b, k), KEYS) && b.kind === p && b.Emin == (p === :heat_vtp ? 1e-2 : 1e-3)
      @test b.vf == (p === :heat_vtp ? 0.2 : 0.4) && b.source === (p === :heat_vtp ? :domain : :boundary)
      @test sum(∫(b.q)b.dq) ≈ (p === :heat_flux ? 0.2 : 1.0) rtol = 1e-12   # the heat load: flux density 1 on 0.2, total 1, source 1
      @test all(≈(d === :levelset ? 1.0 : b.vf), b.cells())
      @test b.jbin(trues(400)) < b.jbin(falses(400))
      @test b.jdens(ones(400)) ≈ b.jbin(trues(400)) rtol = 1e-12
      @test b.jbin(falses(400)) ≈ b.jbin(trues(400)) / b.Emin rtol = 1e-8    # a uniform conductivity: J ∝ 1/k
      d === :levelset && @test functional_value(b.C, b.problem.ctx) ≈ b.jbin(trues(400)) rtol = 1e-10
    end
    @test build_heat(; problem = :heat_flux, design = :levelset, nx = 20, ny = 20, Emin = 1e-2).Emin == 1e-2
    @test_throws ArgumentError build_heat(; problem = :heat_vtp, design = :levelset, nx = 50, ny = 50)     # the sink is not on nodes
    @test_throws ArgumentError build_heat(; problem = :heat_flux, design = :levelset, nx = 32, ny = 32)
    @test_throws ArgumentError build_heat(; problem = :heat_trident, design = :levelset, nx = 30, ny = 30)
    @test_throws ArgumentError build_heat(; problem = :heat_cube, design = :levelset, nx = 20, ny = 20)
    @test_throws ArgumentError build_heat(; problem = :heat_vtp, design = :rd_density, nx = 20, ny = 20, cellmean = true)
    @test_throws ArgumentError build_heat(; problem = :heat_vtp, design = :levelset, nx = 20, ny = 20, projection = TanhProjection(β = 1.0, η = 0.5))
    # bench_case chooses the builder; Emin and other keywords go to it
    @test bench_case(:inverter, bench_method("density SiMPL, P0"); nx = 40, ny = 20, rmin = 0.05).kind === :inverter
    @test bench_case(:heat_vtp, bench_method("reaction–diffusion density"); nx = 20, ny = 20, rmin = 0.1).Emin == 1e-2
    @test bench_case(:heat_flux, bench_method("density OC, P1"); nx = 20, ny = 20, rmin = 0.1, Emin = 1e-2).Emin == 1e-2
    @test bench_case(:inverter, bench_method("density SiMPL, P0"); nx = 40, ny = 20, rmin = 0.05, kin = 1.0).kin == 1.0
    @test_throws ArgumentError bench_case(:gripper, bench_method("density SiMPL, P0"); nx = 40, ny = 20, rmin = 0.05)
    # binary_evaluator with an objective linear in the state: a bar (0, 2)×(0, 1) clamped at x = 0, unit traction on
    # x = 2, ν = 0, all solid: the mean displacement of the loaded end is 2, the end displacement times 3 is 6
    model = CartesianDiscreteModel((0, 2, 0, 1), (4, 2))
    labels = get_face_labeling(model)
    add_tag_from_vertex_filter!(labels, "left", model, x -> x[1] < 1e-9)
    add_tag_from_vertex_filter!(labels, "right", model, x -> x[1] > 2 - 1e-9)
    dΩ = Measure(Triangulation(model), 2)
    dΓ = Measure(BoundaryTriangulation(model; tags = "right"), 2)
    Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); conformity = :H1, dirichlet_tags = "left")
    Uu = TrialFESpace(Vu, VectorValue(0.0, 0.0))
    e1 = VectorValue(1.0, 0.0)
    jb3 = binary_evaluator((E, u, v) -> ∫(E * (ε(v) ⊙ ε(u)))dΩ, v -> ∫(e1 ⋅ v)dΓ, Uu, Vu, design_space(model, 0); Emin = 1e-3,
                           objective = u -> ∫(3.0 * (e1 ⋅ u))dΓ)
    @test jb3(ones(8)) ≈ 6 rtol = 1e-10
    # the deviation from a negative reference (a mechanism): +1 % is a better (more negative) objective
    @test _vs(-1.01, -1.0) ≈ 0.01 && _vs(-0.95, -1.0) ≈ -0.05
    # the reference of the volume-to-point problem (data/vtp): the design of the driver evaluated with the formulation
    # of its row (the cell mean) gives the J the driver printed
    for n in (40, 100)
      ref = vtp_reference(n)
      @test length(ref.xPhys) == n^2 && length(ref.J) == ref.iterations
      @test sum(ref.xPhys) / n^2 ≈ 0.2 atol = 1e-5
      b = build_heat(; problem = :heat_vtp, design = :density, nx = n, ny = n, rmin = ref.rmin, cellmean = true)
      @test b.jdens(ref.xPhys) ≈ ref.Jfinal rtol = 1e-9
    end
    @test vtp_reference(40).iterations == 232 && vtp_reference(100).iterations == 490
    @test_throws ArgumentError vtp_reference(80)
    # mirror_y: a half-domain completed by symmetry about its bottom side
    @test mirror_y([true false; false false]) == [false true true false; false false false false]
  end

  @testset "projection in design_block: the field, Taylor test and continuation" begin
    p = TanhProjection(β = 1.0, η = 0.5)
    b = build_heat(; problem = :heat_vtp, design = :density, nx = 20, ny = 20, rmin = 0.1, projection = p)
    tp(x, β) = (tanh(β * 0.5) + tanh(β * (x - 0.5))) / (tanh(β * 0.5) + tanh(β * 0.5))
    @test all(≈(tp(0.2, 1.0)), b.cells())                                    # the uniform start, projected
    @test check_consistency(b.C, b.Vol).passed
    c = run_case(b, DensityMethod(SiMPL()); maxiter = 4, stop = nothing, continuation = Continuation(β = p => [1, 2]; every = 2))
    @test c.result.iterations == 4 && p.β == 2.0
  end

  @testset "Taylor tests: the inverter (adjoint not the state) and heat conduction" begin
    for (d, kw) in ((:density, (; rmin = 0.05)), (:rd_density, (;)), (:levelset, (;)))
      b = build_mechanism(; design = d, nx = 40, ny = 20, kw...)
      @test check_consistency(b.C, b.Vol; (d === :levelset ? (; h0 = 1e-3) : (;))...).passed
    end
    for (p, d, kw) in ((:heat_flux, :density, (; rmin = 0.1)), (:heat_flux, :levelset, (;)),
                       (:heat_trident, :density, (; rmin = 0.1)), (:heat_trident, :levelset, (;)),
                       (:heat_vtp, :density, (; rmin = 0.1)), (:heat_vtp, :density, (; rmin = 0.1, cellmean = true)),
                       (:heat_vtp, :rd_density, (;)))
      b = build_heat(; problem = p, design = d, nx = 20, ny = 20, kw...)
      @test check_consistency(b.C, b.Vol; (d === :levelset ? (; h0 = 1e-3) : (;))...).passed
    end
  end

  @testset "Force inverter 80×40: the rule between methods" begin
    run_inv(entry, method) = (b = bench_case(:inverter, entry; nx = 80, ny = 40, rmin = 0.025); run_case(b, method; maxiter = 600))
    cs = run_inv(bench_method("density SiMPL, P0"), DensityMethod(SiMPL()))
    cl = run_inv(bench_method("reaction–diffusion level set"), ReactionDiffusion(; τ = 2e-4, Δt = 0.1))
    cr = run_inv(bench_method("reaction–diffusion density"), ReactionDiffusion(; τ = 2e-4, Δt = 0.1))
    Jb = Dict(k => c.jbin(volume_threshold(c.cells, 0.3)) for (k, c) in (:s => cs, :l => cl, :r => cr))
    for c in (cs, cl, cr)
      @test c.result.status === :converged       # the reaction–diffusion density converges with Δt = 0.1
      @test volume_fraction(c) ≈ 0.3 atol = 1e-3
      @test c.result.objective < 0               # it inverts the motion
    end
    @test Jb[:l] ≈ Jb[:s] rtol = 0.05
    @test Jb[:r] ≈ Jb[:s] rtol = 0.05
    # the report row of a negative objective: vs ref is J_bin/ref − 1, positive when the mechanism is better
    r = report_row("inverter 80×40", "level set", cl; ref = Jb[:s], basis = :J_bin, binary = volume_threshold(cl.cells, 0.3))
    @test r.vs_ref ≈ Jb[:l] / Jb[:s] - 1 && (r.vs_ref > 0) == (Jb[:l] < Jb[:s])
  end

  @testset "Heat H0 40×40: the rule between methods; mesh comparison with 80×80" begin
    runs = Dict(entry[1] => run_case(b, entry[3](b, 2e-4); maxiter = 500)
                for entry in (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"))
                for b in (bench_case(:heat_flux, entry; nx = 40, ny = 40, rmin = 0.04),))
    Jb = Dict(k => c.jbin(volume_threshold(c.cells, 0.4)) for (k, c) in runs)
    for (name, c) in runs
      @test c.result.status === :converged
      @test volume_fraction(c) ≈ 0.4 atol = 1e-3
      @test Jb[name] ≈ Jb["density SiMPL, P0"] rtol = 0.05
    end
    entry = bench_method("density SiMPL, P0")
    b2 = bench_case(:heat_flux, entry; nx = 80, ny = 80, rmin = 0.04)
    c2 = run_case(b2, entry[3](b2, 2e-4); maxiter = 500)
    m = mesh_comparison([runs["density SiMPL, P0"], c2], 0.4; min_area = π * 0.02^2)
    @test m[1].J_fine ≈ m[2].J_fine rtol = 0.02
    @test m[1].phase_change < 0.05
  end

  @testset "Volume-to-point against the reference driver in Octave (data/vtp) and between methods" begin
    # 40 × 40: the row "P0, cell mean, OC as top88" against the driver (the rule against another code: J within 1 %)
    oc_as_ref(n, rmin) = run_case(build_heat(; problem = :heat_vtp, design = :density, nx = n, ny = n, rmin, cellmean = true),
                                  DensityMethod(OC(adapt = nothing)); maxiter = 2000, stop = StopCriteria(change_tol = 0.01))
    ref = vtp_reference(40)
    c = oc_as_ref(40, ref.rmin)
    @test c.result.status === :converged
    @test c.result.objective ≈ ref.Jfinal rtol = 0.01
    @test abs(c.result.iterations / ref.iterations - 1) <= 0.1
    @test volume_fraction(c) ≈ 0.2 atol = 1e-3
    # 100 × 100, the mesh of the Benchmarks page (on 40 × 40 neither fact holds: SiMPL is 9.3 % better than the OC of the
    # reference formulation and the reaction–diffusion density 5.6 % above SiMPL; measured 2026-11-30): density SiMPL P0
    # is better than the OC of the reference formulation by more than 10 % in J_bin (the documented fact), and the
    # reaction–diffusion density with Δt = 0.1 converges within 5 % of it (the rule between methods)
    c100 = oc_as_ref(100, 0.02)
    @test c100.result.objective ≈ vtp_reference(100).Jfinal rtol = 0.01
    bs = bench_case(:heat_vtp, bench_method("density SiMPL, P0"); nx = 100, ny = 100, rmin = 0.02)
    cs = run_case(bs, DensityMethod(SiMPL()); maxiter = 600)
    br = bench_case(:heat_vtp, bench_method("reaction–diffusion density"); nx = 100, ny = 100, rmin = 0.02)
    cr = run_case(br, ReactionDiffusion(; τ = 2e-4, Δt = 0.1); maxiter = 600)
    Jb = Dict(k => c.jbin(volume_threshold(c.cells, 0.2)) for (k, c) in (:oc => c100, :s => cs, :r => cr))
    @test cs.result.status === :converged && cr.result.status === :converged
    @test volume_fraction(cs) ≈ 0.2 atol = 1e-3
    @test volume_fraction(cr) ≈ 0.2 atol = 1e-3
    @test Jb[:s] < 0.9 * Jb[:oc]
    @test Jb[:r] ≈ Jb[:s] rtol = 0.05
  end
end
