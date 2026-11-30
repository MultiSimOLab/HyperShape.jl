# Fast validation cases (the long ones are in validation/, outside CI): linear elasticity, the MBB beam of top88
# (the compliances published in Andreassen et al. 2011 and the design of top88.m run in Octave, validation/data/top88);
# Taylor tests of elasticity in 2D and 3D; a small 3D cantilever; the helpers of validation/common and run_all.jl; the
# benchmarks (their helpers, short runs checked by invariants and rules, Kim et al. 2020 against the paper); the force
# inverter and heat conduction (Taylor tests, short runs, the volume-to-point problem against the reference driver in
# Octave, validation/data/vtp, and the facts documented on the Benchmarks page).
using Test
isdefined(@__MODULE__, :report_row) || include(joinpath(@__DIR__, "..", "..", "validation", "common", "common.jl"))
isdefined(@__MODULE__, :run_all) || include(joinpath(@__DIR__, "..", "..", "validation", "run_all.jl"))

@testset "Validation" begin

  @testset "top88 in Octave (data/top88): the finite elements of the MBB problem" begin
    ref = top88_reference(60, 20)
    @test ref.iterations == 144 && length(ref.xPhys) == 1200
    @test sum(ref.xPhys) / 1200 ≈ 0.5 atol = 1e-5
    c = build_mbb(; case = :top88, nx = 60, ny = 20, vf = 0.5, rmin = 2.4, Emin = 1e-9)     # the evaluators, no optimisation
    # the final design of top88 evaluated here: 233.7132006834 with the finite elements of top88 (measured with a
    # plain-Julia transcription of them, 2026-11-27); top88 prints 233.71457 for the design before its last update
    @test c.jdens(ref.xPhys) ≈ 233.7132006834 rtol = 1e-9
    @test c.jdens(ref.xPhys) ≈ ref.c[end] rtol = 1e-4
    # the run of Octave reproduces Fig. 3 of Andreassen et al. (2011), density filter: 233.71 and 235.73
    @test round(ref.c[end], digits = 2) == 233.71
    ref150 = top88_reference(150, 50)
    @test ref150.iterations == 362 && length(ref150.xPhys) == 7500 && round(ref150.c[end], digits = 2) == 235.73
  end

  base = (; case = :top88, nx = 60, ny = 20, vf = 0.5, rmin = 2.4, Emin = 1e-9)
  c88 = 233.7132006834                                       # the final design of top88.m (ft = 2), see above
  t88 = (; opt = OC(adapt = nothing), stop = StopCriteria(change_tol = 0.01))

  # 237.60: the compliance of top88 with the PDE density filter of section 4.2 on 60×20, published in Fig. 4 of
  # Andreassen et al. (2011): HyperShape's formulation with the cell mean is that one (1 % rule; measured +0.00 %)
  @testset "MBB 60×20 against top88 with the PDE filter (237.60)" begin
    r = mbb(; base..., t88..., cellmean = true)              # the formulation of top88: cell mean of the filtered density
    @test r.result.status === :converged && r.result.iterations <= 150
    @test r.result.objective ≈ 237.60 rtol = 1e-3
    @test sum(r.ρ) / length(r.ρ) ≈ 0.5 atol = 1e-4
    # the cell means of the design as a P0 density give the same compliance (the formulation of top88)
    @test r.jdens(r.ρ) ≈ r.result.objective rtol = 1e-8
    @test r.result.objective ≈ c88 rtol = 0.02              # top88.m with its convolution filter: +1.67 % (the radius equivalence)
    @test r.jbin(r.ρ) ≈ r.jbin(top88_reference(60, 20).xPhys) rtol = 0.05     # the rule between methods, on J_bin
    for order in (0, 1)                                       # density at the Gauss points (the usual use of HyperShape)
      g = mbb(; base..., t88..., order)
      @test g.result.status === :converged
      @test g.result.objective ≈ 237.60 rtol = 2e-2
    end
  end

  @testset "Default optimisers ($(nameof(typeof(opt))), P$order)" for opt in (OC(), SiMPL()), order in (0, 1)
    r = mbb(; base..., opt, order, maxiter = 400)
    @test r.result.status === :converged
    @test r.result.objective ≈ 237.60 rtol = 2e-2
  end

  @testset "Taylor tests of elasticity (P$order)" for order in (0, 1)
    @test mbb(; base..., nx = 12, ny = 4, rmin = 1.5, order, check = true).passed
    @test mbb(; base..., nx = 12, ny = 4, rmin = 1.5, order, check = true, cellmean = true).passed
    @test cantilever3d(; n = (8, 4, 4), order, check = true).passed
  end

  @testset "Taylor test of the SiMPL setup (plane strain, body force, partial roller)" begin
    @test mbb(; case = :simpl, nx = 48, ny = 16, vf = 0.3, rmin = 0.1, Emin = 1e-6, check = true).passed
  end

  @testset "SiMPL with the authors' sensitivity: first iterate of their code (192×64)" begin
    # log SiMPL-B-MBB2-6-0.csv of dohyun-cse/mfem (rmin 0.05): S₀ 6.96277500e-2, step 1.25394956, F₁ 1.24728893e-2
    r = mbb(; case = :simpl, nx = 192, ny = 64, vf = 0.3, rmin = 0.05, Emin = 1e-6, opt = SiMPL(), sensitivity = :authors,
            maxiter = 1, stop = nothing)
    h = r.result.history
    @test h.stationarity[1] ≈ 6.962775e-2 rtol = 1e-6
    @test h.step[1] ≈ 1.2539496 rtol = 1e-6
    @test h.objective[1] ≈ 1.2472889e-2 rtol = 1e-6
    @test_throws ArgumentError mbb(; case = :simpl, nx = 12, ny = 4, vf = 0.3, rmin = 0.1, Emin = 1e-6, sensitivity = :half)
  end

  @testset "Helpers of validation/common: measures and report" begin
    # J_bin: a bar (0, 2)×(0, 1) clamped at x = 0, unit traction on x = 2, ν = 0: uniaxial and exact with Q1, so the
    # compliance of cells in series along x is Σ Lᵢ/Eᵢ (all solid: 2; left half solid, right half void: 1 + 1/Emin)
    model = CartesianDiscreteModel((0, 2, 0, 1), (4, 2))
    labels = get_face_labeling(model)
    add_tag_from_vertex_filter!(labels, "left", model, x -> x[1] < 1e-9)
    add_tag_from_vertex_filter!(labels, "right", model, x -> x[1] > 2 - 1e-9)
    Ω = Triangulation(model)
    dΩ = Measure(Ω, 2)
    dΓ = Measure(BoundaryTriangulation(model; tags = "right"), 2)
    Vu = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); conformity = :H1, dirichlet_tags = "left")
    Uu = TrialFESpace(Vu, VectorValue(0.0, 0.0))
    σ0(e) = e                                                # E = 1, ν = 0: λ = 0, 2μ = 1
    jbin = binary_evaluator((E, u, v) -> ∫(E * (ε(v) ⊙ (σ0 ∘ ε(u))))dΩ, v -> ∫(VectorValue(1.0, 0.0) ⋅ v)dΓ, Uu, Vu,
                            design_space(model, 0); Emin = 1e-3)
    @test jbin(ones(8)) ≈ 2 rtol = 1e-10
    @test jbin(fill(0.5, 8)) ≈ 2 rtol = 1e-10                 # χ ≥ ½ is solid
    left = [i <= 2 ? 0.9 : 0.49 for j in 1:2 for i in 1:4]   # x fastest
    @test jbin(left) ≈ 1 + 1e3 rtol = 1e-10
    @test jbin(left .>= 0.5) ≈ 1 + 1e3 rtol = 1e-10           # a Bool per cell
    # binary volume, grey, perimeter
    @test binary_volume([0.2, 0.5, 0.7, 1.0]) == 0.75
    @test grey([0.0, 1.0, 0.5, 0.5]) ≈ 0.5
    one_cell = [i == 2 && j == 2 ? 1.0 : 0.0 for j in 1:3 for i in 1:3]
    @test perimeter(one_cell, (3, 3), (0.5, 1.0)) ≈ 2 * 1.0 + 2 * 0.5
    @test perimeter(vec([i == j == k == 2 ? 1.0 : 0.0 for i in 1:3, j in 1:3, k in 1:3]), (3, 3, 3), (1.0, 1.0, 1.0)) ≈ 6
    @test perimeter(ones(9), (3, 3), (1.0, 1.0)) == 0
    # interior holes: by faces, not touching the boundary, at least min_cells cells
    S = ones(7, 5)
    S[2, 2] = 0                                              # a hole of one cell
    S[4:5, 3] .= 0                                           # a hole of two cells
    S[7, 4] = 0                                              # void on the boundary: not a hole
    S[3, 3] = 0.3; S[3, 2] = 1                               # (3, 3) joins the two-cell hole by a face
    @test interior_holes(S) == 2
    @test interior_holes(vec(S), 7, 5) == 2
    @test interior_holes(S; min_cells = 2) == 1
    @test interior_holes(S .>= 0.5) == 2                     # a Bool design, true = solid
    D = ones(5, 5); D[2, 2] = 0; D[3, 3] = 0                 # touching by a corner only: two holes
    @test interior_holes(D) == 2
    C = ones(3, 3, 3); C[2, 2, 2] = 0                        # a closed cavity in 3D
    @test interior_holes(C) == 1
    C[2, 2, 3] = 0                                           # opened to the boundary
    @test interior_holes(C) == 0
    # the fixed report table
    c = mbb(; case = :top88, nx = 12, ny = 4, vf = 0.5, rmin = 1.5, Emin = 1e-9, maxiter = 5, stop = nothing)
    r = report_row("MBB 12×4", "P0, OC()", c; ref = 1.1 * c.result.objective)
    @test r.vs_ref ≈ 1 / 1.1 - 1 && r.basis === :J
    @test r.V ≈ 0.5 atol = 1e-3                             # the bisection of OC after 5 iterations
    @test r.forward >= 5 && r.adjoint == 0 && r.filter >= 5 && r.step == 0
    @test r.J_bin > 0 && 0 <= r.grey <= 1 && r.iterations == 5 && r.time_per_forward ≈ r.time / r.forward
    q = reference_row("MBB 12×4", "reference"; J = 1.0)
    @test q.J_bin === missing && q.holes === missing
    # a reference with its design: the measures of its cells; a given J_bin and ref recompute vs_ref
    q2 = reference_row("MBB 12×4", "design"; J = 2.0, cells = c.cells, n = c.n, hcell = c.hcell, jbin = c.jbin)
    @test q2.J_bin ≈ c.jbin(c.cells) && q2.V_bin == binary_volume(c.cells) && q2.holes == interior_holes(reshape(c.cells, c.n))
    r2 = report_row("MBB 12×4", "P0, OC()", c; ref = 2.0, basis = :J_bin, J_bin = 1.5)
    @test r2.vs_ref ≈ -0.25
    @test occursin("-25.00 % (J_bin)", markdown_table([r2]))
    dir = mktempdir()
    write_report("t", [q, r]; dir, io = devnull)
    lines = readlines(joinpath(dir, "t.csv"))
    @test length(lines) == 3 && startswith(lines[1], join(string.(REPORT_COLUMNS), ","))
    md = read(joinpath(dir, "t.md"), String)
    @test occursin("| case | variant | J | J_bin |", md) && occursin("| MBB 12×4 | P0, OC() |", md)
    # density_evaluator on the bar: a uniform density ρ gives E = Emin + (1 − Emin) ρ³ and J = 2/E
    jd = density_evaluator((E, u, v) -> ∫(E * (ε(v) ⊙ (σ0 ∘ ε(u))))dΩ, v -> ∫(VectorValue(1.0, 0.0) ⋅ v)dΓ, Uu, Vu,
                           design_space(model, 0); Emin = 1e-3)
    @test jd(fill(0.5, 8)) ≈ 2 / (1e-3 + (1 - 1e-3) * 0.125) rtol = 1e-10
    # the SVG figure: two designs and two curves
    f = joinpath(dir, "f.svg")
    design_figure(f; designs = [(trues(3, 2), ("a", "b")), (falses(3, 2), ("c", "d"))],
                  curves = [(; x = 1:3, y = [3.0, 2.0, 1.0], color = "black", dash = nothing, label = "one"),
                            (; x = 1:3, y = [1.0, 1.0, 1.0], color = "blue", dash = "5,3", label = "two")],
                  vlines = [(2, "black")], ylabel = "J", xlabel = "it", xmax = 3, xticks = (1, 3), ystep = 1, stack = true)
    svg = read(f, String)
    @test startswith(svg, "<svg") && endswith(svg, "</svg>\n") && count("<polyline", svg) == 2 && count("fill=\"black\"/>", svg) == 2
  end

  @testset "run_all.jl: a case that succeeds and one whose check fails" begin
    scripts, out = mktempdir(), mktempdir()
    write(joinpath(scripts, "good.jl"), "foreach(i -> println(\"line \", i), 1:50); @warn \"to stderr\"; println(\"end\")\n" *
          "write(joinpath(ENV[\"HYPERSHAPE_RESULTS\"], \"good.csv\"), \"case\\nx\\n\"); write(joinpath(ENV[\"HYPERSHAPE_RESULTS\"], \"good.md\"), \"table\\n\")\n")
    write(joinpath(scripts, "bad.jl"), "println(\"checks\"); exit(1)\n")
    failed = run_all(["good", "bad"]; dir = out, scripts, project = scripts, known = ["good", "bad"], io = devnull)
    @test failed == ["bad"]
    log = readlines(joinpath(out, "good.log"))
    @test all("line $i" in log for i in 1:50) && "end" in log && any(occursin("to stderr", l) for l in log)   # nothing overwritten
    @test readlines(joinpath(out, "report.csv")) == ["case", "x"] && occursin("Failed: bad", read(joinpath(out, "report.md"), String))
    @test_throws ArgumentError run_all(["good", "nope"]; dir = out, scripts, project = scripts, known = ["good", "bad"], io = devnull)
  end

  # The benchmarks of validation/ (mbb_methods.jl, mbb_kim2020.jl, mesh_study.jl): their helpers without optimising,
  # and short runs on meshes that resolve the lengths (rmin = 0.06 is 2.4 cells of 120 × 40), checked by invariants and
  # by the rules of the bank, not by values of one machine (the trajectories change with the platform). Kim et al.
  # (2020) is checked against the published value (5 %).
  KEYS = (:problem, :C, :Vol, :z, :θ, :dΩ, :cells, :jbin, :monitors, :n, :hcell, :vf, :dofs)
  @testset "Benchmark helpers: build without optimising, the load on a physical width, measures" begin
    b = build_compliance(; problem = :mbb, design = :density, nx = 40, ny = 10, rmin = 0.06)
    @test b.n == (40, 10) && b.hcell == (0.075, 0.1) && b.vf == 0.5 && b.vscale ≈ 1.5
    @test length(b.cells()) == 400 && all(≈(0.5), b.cells())                # the uniform start, not optimised
    @test b.jbin(trues(400)) < b.jbin(falses(400))
    bl = build_compliance(; problem = :mbb, design = :levelset, nx = 40, ny = 10)
    @test all(≈(1.0), bl.cells())                                           # the solid start through Ersatz()
    br = build_compliance(; problem = :kim2020, design = :rd_density, nx = 160, ny = 53, Emin = 1e-9, init = 0.5,
                          volume_scale = 3.0)
    @test all(≈(0.5), br.cells()) && br.vscale == 3.0 && br.vf == 0.45 && br.w ≈ 3 / 160
    @test volume_fraction((; vf = 0.45, vscale = 3.0, L = (3.0, 1.0), result = (; history = (; constraints = (; volume = [0.01]))))) ≈ 0.46
    @test volume_fraction((; vf = 0.5, vscale = 1.5, L = (3.0, 1.0), result = (; history = (; constraints = (; volume = [-0.02]))))) ≈ 0.49
    # every build_* has the same keys
    for c in (b, bl, br, build_mbb(; case = :top88, nx = 12, ny = 4, vf = 0.5, rmin = 1.5, Emin = 1e-9),
              build_cantilever3d(; n = (4, 2, 2)), build_bridge(; nx = 40), build_cantilever_dw(; nx = 40),
              build_mechanism(; design = :levelset, nx = 40, ny = 20), build_heat(; problem = :heat_vtp, design = :levelset, nx = 20, ny = 20))
      @test all(k -> haskey(c, k), KEYS)
      @test length(c.cells()) == prod(c.n)
    end
    @test all(≈(0.3), build_cantilever3d(; n = (4, 2, 2)).cells())
    # loads on widths that are not multiples of the cell size, and arguments that a block would ignore: errors
    @test_throws ArgumentError build_compliance(; problem = :mbb, design = :density, nx = 60, ny = 20, rmin = 0.06)   # 1.5 cells
    @test_throws ArgumentError build_compliance(; problem = :kim2020, design = :rd_density, nx = 100, ny = 33)
    @test_throws ArgumentError build_compliance(; problem = :cantilever, design = :levelset, nx = 40, ny = 12)       # 0.4 is 4.8 cells
    @test_throws ArgumentError build_compliance(; problem = :beam, design = :density, nx = 40, ny = 10, rmin = 0.06)
    @test_throws ArgumentError build_compliance(; problem = :mbb, design = :p0, nx = 40, ny = 10)
    @test_throws ArgumentError build_compliance(; problem = :mbb, design = :density, nx = 40, ny = 10)             # no rmin
    @test_throws ArgumentError build_compliance(; problem = :mbb, design = :levelset, nx = 40, ny = 10, rmin = 0.06)
    @test_throws ArgumentError build_compliance(; problem = :mbb, design = :rd_density, nx = 40, ny = 10, order = 1)
    @test bench_method("density SiMPL, P0")[2] == (; design = :density, order = 0)
    @test bench_case(:mbb, bench_method("reaction–diffusion level set"); nx = 40, ny = 10, rmin = 0.06).design === :levelset
    # binarisation keeping the volume, prolongation, phase change, holes of a physical size
    @test volume_threshold([0.1, 0.9, 0.5, 0.7], 0.5) == [false, true, false, true]
    @test count(volume_threshold(collect(range(0, 1; length = 101)), 0.3)) == 30
    @test prolong([true false; false true], 2) == [true true false false; true true false false; false false true true; false false true true]
    @test size(prolong(trues(2, 1), 2)) == (4, 2)
    @test phase_change([true, false, true, true], [true, true, true, false]) == 0.5
    @test min_hole_cells(π * 0.03^2, (0.0125, 0.0125)) == 19 && min_hole_cells(1e-9, (0.1, 0.1)) == 1
    # mesh_comparison on two nested meshes: the same design gives the same J_bin on the fine mesh and no phase change
    jb = B -> count(B) / length(B) + B[1]
    c1 = (; cells = [0.9, 0.2, 0.8, 0.1], n = (2, 2), hcell = (1.0, 1.0), jbin = jb)
    c2 = (; cells = vec(prolong(reshape([0.9, 0.2, 0.8, 0.1], 2, 2), 2)), n = (4, 4), hcell = (0.5, 0.5), jbin = jb)
    m = mesh_comparison([c1, c2], 0.5; min_area = 0.1)
    @test m[1].J_fine == m[2].J_fine && m[1].phase_change == 0 && m[2].phase_change == 0 && vec(m[1].B) == [true, false, true, false]
    # design_figure: legend under the plot and ticks that are not integers
    f = joinpath(mktempdir(), "k.svg")
    design_figure(f; designs = [(trues(3, 2), ("a", "b"))],
                  curves = [(; x = 1:3, y = [3.2, 3.6, 3.4], color = "black", dash = nothing, label = "one")],
                  ylabel = "J", xlabel = "it", xmax = 3, xticks = (1, 3), ystep = 0.5, legend_below = true, note = "n")
    svg = read(f, String)
    @test occursin(">3.5</text>", svg) && occursin(">one</text>", svg) && count("<polyline", svg) == 1
    # the scripts of the benchmarks parse (they run in validation/run_all.jl, outside CI)
    for script in ("mbb_methods.jl", "mbb_kim2020.jl", "mesh_study.jl", "inverter.jl", "heat_flux.jl", "heat_vtp.jl")
      ex = Meta.parseall(read(joinpath(@__DIR__, "..", "..", "validation", script), String))
      @test !any(e -> e isa Expr && e.head in (:error, :incomplete), ex.args)
    end
  end

  @testset "Six methods of BENCH_METHODS: build and two iterations (MBB 40×10)" begin
    for entry in BENCH_METHODS
      b = bench_case(:mbb, entry; nx = 40, ny = 10, rmin = 0.06)
      c = run_case(b, entry[3](b, 2e-4); maxiter = 2, stop = nothing)
      @test c.result.iterations == 2 && isfinite(c.result.objective) && length(c.cells) == 400
    end
  end

  @testset "MBB 120×40, one method per block of variables; mesh comparison with 240×80" begin
    runs = Dict(entry[1] => run_case(b, entry[3](b, 2e-4); maxiter = 400)
                for entry in (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"),
                              bench_method("reaction–diffusion density"))
                for b in (bench_case(:mbb, entry; nx = 120, ny = 40, rmin = 0.06),))
    Jb = Dict(k => c.jbin(volume_threshold(c.cells, 0.5)) for (k, c) in runs)
    J0 = Jb["density SiMPL, P0"]
    for (name, c) in runs
      @test c.result.status === :converged
      @test volume_fraction(c) ≈ 0.5 atol = 1e-3
      @test Jb[name] ≈ J0 rtol = 0.05                           # the rule between methods (a sanity check)
      @test count(volume_threshold(c.cells, 0.5)) == 2400       # the volume kept
    end
    entry = bench_method("density SiMPL, P0")
    b2 = bench_case(:mbb, entry; nx = 240, ny = 80, rmin = 0.06)
    c2 = run_case(b2, entry[3](b2, 2e-4); maxiter = 400)
    m = mesh_comparison([runs["density SiMPL, P0"], c2], 0.5; min_area = π * 0.03^2)
    @test m[1].J_fine ≈ m[2].J_fine rtol = 0.05
    @test m[1].phase_change < 0.1 && m[2].phase_change == 0
    @test m[2].J_fine == m[2].J_own                             # the finest design on its own mesh
  end

  @testset "Kim et al. (2020), half MBB, loop 1, 160×53 (mbb_kim2020.jl)" begin
    b = build_compliance(; problem = :kim2020, design = :rd_density, nx = 160, ny = 53, Emin = 1e-9, init = 0.5,
                         volume_scale = 3.0)
    c = run_case(b, ReactionDiffusion(; τ = 1e-3, KIM2020...); maxiter = 400, stop = StopCriteria(change_tol = 0.01))
    @test c.result.status === :converged && 100 <= c.result.iterations <= 160
    @test volume_fraction(c) ≈ 0.45 atol = 1e-3
    @test 5e-4 * c.result.objective ≈ 3.49e-5 rtol = 0.05     # table 4 of the paper, in its units (f²/E₀ = 5e-4)
  end


  # The force inverter and heat conduction (inverter.jl, heat_flux.jl, heat_vtp.jl): the builders without optimising,
  # Taylor tests (the inverter is the first case of the bank whose adjoint is not the state), short runs checked by
  # invariants and by the rules of the bank, the volume-to-point problem against the reference driver in Octave
  # (data/vtp, 1 % on J) and the facts documented on the Benchmarks page (a change makes the test fail: update the page).
  @testset "Benchmark helpers: mechanisms and heat conduction" begin
    for d in (:density, :levelset, :rd_density)
      b = build_mechanism(; design = d, nx = 40, ny = 20, (d === :density ? (; rmin = 0.05) : (;))...)
      @test all(k -> haskey(b, k), KEYS) && b.n == (40, 20) && b.hcell == (0.025, 0.025) && b.vf == 0.3 && b.kind === :inverter
      @test all(≈(d === :levelset ? 1.0 : 0.3), b.cells())                   # the start: solid level set, uniform density
      @test b.jbin(trues(800)) > 0 && b.jbin(falses(800)) > 0                # solid or void, the output port follows the force
    end
    @test_throws ArgumentError build_mechanism(; design = :levelset, nx = 40, ny = 25)    # ports of 2.5 cells
    @test_throws ArgumentError mechanism_geometry(:gripper, 40, 20)
    for p in HEAT_PROBLEMS, d in (:density, :levelset, :rd_density)
      b = build_heat(; problem = p, design = d, nx = 20, ny = 20, (d === :density ? (; rmin = 0.1) : (;))...)
      @test all(k -> haskey(b, k), KEYS) && b.kind === p && b.Emin == (p === :heat_vtp ? 1e-2 : 1e-3)
      @test b.vf == (p === :heat_vtp ? 0.2 : 0.4) && b.source === (p === :heat_vtp ? :domain : :boundary)
      @test all(≈(d === :levelset ? 1.0 : b.vf), b.cells())
      @test b.jbin(trues(400)) < b.jbin(falses(400))
      @test b.jdens(ones(400)) ≈ b.jbin(trues(400)) rtol = 1e-12
      @test b.jbin(falses(400)) ≈ b.jbin(trues(400)) / b.Emin rtol = 1e-8    # a uniform conductivity: J ∝ 1/k
    end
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
    # the reference of the volume-to-point problem (data/vtp) and the formulation of its driver (cell mean)
    ref = vtp_reference(40)
    @test ref.iterations == 232 && length(ref.xPhys) == 1600 && ref.rmin == 0.05 && length(ref.J) == 232
    @test sum(ref.xPhys) / 1600 ≈ 0.2 atol = 1e-5
    b = build_heat(; problem = :heat_vtp, design = :density, nx = 40, ny = 40, rmin = ref.rmin, cellmean = true)
    @test b.jdens(ref.xPhys) ≈ 3.6577841351 rtol = 1e-10     # the J of its final design printed by the driver
    @test all(≈(0.2), b.cells())
    # mirror_y: a half-domain completed by symmetry about its bottom side
    @test mirror_y([true false; false false]) == [false true true false; false false false false]
  end

  @testset "Taylor tests: the inverter (adjoint not the state) and heat conduction" begin
    for (d, kw) in ((:density, (; order = 0, rmin = 0.05)), (:density, (; order = 1, rmin = 0.05)), (:rd_density, (;)), (:levelset, (;)))
      b = build_mechanism(; design = d, nx = 40, ny = 20, kw...)
      @test check_consistency(b.C, b.Vol; (d === :levelset ? (; h0 = 1e-3) : (;))...).passed
    end
    for (p, d, kw) in ((:heat_flux, :density, (; rmin = 0.1)), (:heat_flux, :levelset, (;)),
                       (:heat_vtp, :density, (; rmin = 0.1)), (:heat_vtp, :density, (; order = 1, rmin = 0.1)),
                       (:heat_vtp, :density, (; rmin = 0.1, cellmean = true)), (:heat_vtp, :rd_density, (;)))
      b = build_heat(; problem = p, design = d, nx = 20, ny = 20, kw...)
      @test check_consistency(b.C, b.Vol; (d === :levelset ? (; h0 = 1e-3) : (;))...).passed
    end
  end

  @testset "Force inverter 80×40: the rule between methods, the documented facts" begin
    run_inv(entry, method) = (b = bench_case(:inverter, entry; nx = 80, ny = 40, rmin = 0.025); run_case(b, method; maxiter = 600))
    cs = run_inv(bench_method("density SiMPL, P0"), DensityMethod(SiMPL()))
    cl = run_inv(bench_method("reaction–diffusion level set"), ReactionDiffusion(; τ = 2e-4, Δt = 0.1))
    cr = run_inv(bench_method("reaction–diffusion density"), ReactionDiffusion(; τ = 2e-4, Δt = 0.1))
    Jb = Dict(k => c.jbin(volume_threshold(c.cells, 0.3)) for (k, c) in (:s => cs, :l => cl, :r => cr))
    for c in (cs, cl, cr)
      @test c.result.status === :converged       # the reaction–diffusion density converges with Δt = 0.1 (a limit cycle with 0.4)
      @test volume_fraction(c) ≈ 0.3 atol = 1e-3
      @test c.result.objective < 0               # it inverts the motion
    end
    @test Jb[:l] ≈ Jb[:s] rtol = 0.05
    @test Jb[:r] ≈ Jb[:s] rtol = 0.05
    # OC with the step of the mechanism codes empties the input port and does not invert (the documented failure)
    co = run_inv(bench_method("density OC, P0"), DensityMethod(OC(adapt = nothing, move = 0.1, damping = 0.3)))
    @test co.jbin(volume_threshold(co.cells, 0.3)) > -0.2
  end

  @testset "Heat H0 40×40: the rule between methods; mesh comparison with 80×80" begin
    runs = Dict(entry[1] => run_case(b, entry[3](b, 2e-4); maxiter = 500)
                for entry in (bench_method("density SiMPL, P0"), bench_method("reaction–diffusion level set"),
                              bench_method("reaction–diffusion density"))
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

  @testset "Volume-to-point 40×40 against the reference driver in Octave (data/vtp)" begin
    ref = vtp_reference(40)
    b = build_heat(; problem = :heat_vtp, design = :density, nx = 40, ny = 40, rmin = ref.rmin, cellmean = true)
    Jref = b.jdens(ref.xPhys)
    c = run_case(b, DensityMethod(OC(adapt = nothing)); maxiter = 2000, stop = StopCriteria(change_tol = 0.01))
    @test c.result.status === :converged
    @test c.result.objective ≈ Jref rtol = 0.01                               # the rule against another code (1 %)
    @test abs(c.result.iterations / ref.iterations - 1) <= 0.1
    # documented: SiMPL finds a better tree than the OC of the reference formulation
    bs = build_heat(; problem = :heat_vtp, design = :density, nx = 40, ny = 40, rmin = ref.rmin, cellmean = true)
    cs = run_case(bs, DensityMethod(SiMPL()); maxiter = 600)
    @test cs.result.status === :converged && cs.result.objective < 0.98 * Jref
    # the reaction–diffusion density with Δt = 0.1 converges on 60 × 60 (with its default step it does not stop)
    br = bench_case(:heat_vtp, bench_method("reaction–diffusion density"); nx = 60, ny = 60, rmin = 0.04)
    cr = run_case(br, ReactionDiffusion(; τ = 2e-4, Δt = 0.1); maxiter = 600)
    bp = bench_case(:heat_vtp, bench_method("density SiMPL, P0"); nx = 60, ny = 60, rmin = 0.04)
    cp0 = run_case(bp, DensityMethod(SiMPL()); maxiter = 600)
    @test cr.result.status === :converged
    @test volume_fraction(cr) ≈ 0.2 atol = 1e-3
    @test cr.jbin(volume_threshold(cr.cells, 0.2)) ≈ cp0.jbin(volume_threshold(cp0.cells, 0.2)) rtol = 0.1
  end

  @testset "3D cantilever 8×4×4" begin
    r = cantilever3d(; n = (8, 4, 4), opt = SiMPL(), maxiter = 10, stop = nothing)
    h = r.result.history
    @test r.result.iterations == 10 && all(i -> h.objective[i+1] <= h.objective[i] * (1 + 1e-12), 1:9)
    @test all(<=(1e-6), h.constraints.volume) && r.asymmetry < 1e-8
  end
end
