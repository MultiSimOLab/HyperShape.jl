# The writer is HyperFEM's (tested there): here, extend_field through HyperFEM's extension point for fields and
# write_step with the writers of OptPostProcessor.
using Gridap
using Gridap.FESpaces
using HyperFEM
using HyperShape
using HDF5
using Test
using HyperShape.PostProcess: _ExtNode, _cell_map
const CM = HyperFEM.ComputationalModels

@testset "FieldWriters" begin

  @testset "extend_field by the fast path" begin
    model = CartesianDiscreteModel((0, 3, 0, 1), (12, 4))
    Ω = Triangulation(model)
    xc = [sum(c)[1] / length(c) for c in get_cell_coordinates(Ω)]
    Ωd = Triangulation(model, 1.0 .< xc .< 2.0)
    Vd = FESpace(Ωd, ReferenceFE(lagrangian, Float64, 1); conformity = :H1)
    Vd0 = FESpace(Ωd, ReferenceFE(lagrangian, Float64, 0); conformity = :L2)
    Vv = FESpace(Ωd, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1); conformity = :H1)
    fd, fd0 = interpolate_everywhere(x -> x[1], Vd), interpolate_everywhere(x -> x[1], Vd0)
    fv = interpolate_everywhere(x -> VectorValue(x[1], 2x[2]), Vv)
    cmap = _cell_map(Ωd, Ω)
    w = FieldWriter(Ω, joinpath(mktempdir(), "w"))
    for (h, out) in ((fd, 1.0), (fd0, 0.5), (fv, 0.0))
      e = extend_field(h, Ω; outside = out)
      @test_logs write_fields(w, 0, "e" => e, "op" => 2 * e)                # no warning: fast path, also in an operation
      node = CM.plan_field(w, e)
      @test node isa _ExtNode
      @test CM.field_key(extend_field(h, Ω; outside = out)) == CM.field_key(e)   # rebuilt each call: plan reused
      v = collect(CM.node_values!(node))
      z = out isa Real && eltype(v) <: VectorValue ? zero(eltype(v)) : out
      @test count(==(z), v) > 0 && count(!=(z), v) > 0
      if h === fd0                                                         # cell values: exact inside and outside
        @test v == [m > 0 ? get_free_dof_values(fd0)[m] : 0.5 for m in cmap]
      end
    end
    close(w)
  end

  @testset "write_step with the writers of the post-processor ($(format))" for format in (:vtu, :vtkhdf)
    q = compliance_problem()
    Ω = get_triangulation(q.uh)
    dir = mktempdir()
    post = OptPostProcessor(every = 2, filepath = dir, format = format, async = true) do p, ctx
      write_step(p, Ω, "rho" => q.θ.ρ, "x" => q.x.ρ, "u" => q.uh)
    end
    solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 5, verbose = 0, stop = nothing, post)
    @test isempty(post.writers)                                        # closed by solve!
    if format === :vtu
      @test first(pvd_entries(joinpath(dir, "optimization.pvd"))) == [0, 2, 4, 5]
    else
      @test !isfile(joinpath(dir, "optimization.pvd"))
      @test h5open(h -> read(h["VTKHDF/Steps/Values"]), joinpath(dir, "optimization.vtkhdf")) == [0.0, 2.0, 4.0, 5.0]
      # resume from a checkpoint at 4: the steps after it are dropped
      ck = mktempdir()
      q = compliance_problem()
      solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 4, verbose = 0, stop = nothing, checkpoint = Checkpoint(filepath = ck, every = 2))
      Ω2 = get_triangulation(q.uh)
      post2 = OptPostProcessor(every = 3, filepath = dir, format = :vtkhdf) do p, ctx
        write_step(p, Ω2, "rho" => q.θ.ρ, "x" => q.x.ρ, "u" => q.uh)
      end
      solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 7, verbose = 0, stop = nothing, post = post2,
             resume = load_checkpoint(ck))
      @test h5open(h -> read(h["VTKHDF/Steps/Values"]), joinpath(dir, "optimization.vtkhdf")) == [0.0, 2.0, 4.0, 6.0, 7.0]
    end
    @test_throws ArgumentError OptPostProcessor((p, c) -> nothing; every = 1, format = :xdmf)
  end

  @testset "write_step: a name per triangulation; options go to OptPostProcessor" begin
    q = compliance_problem()
    Ωq = get_triangulation(q.uh)
    Ωh = Triangulation(get_background_model(Ωq), [isodd(i) for i in 1:num_cells(Ωq)])
    bad = OptPostProcessor(every = 1, filepath = mktempdir(), async = false) do p, ctx
      write_step(p, Ωq, "rho" => q.θ.ρ)
      write_step(p, Ωh, "x" => q.x.ρ)
    end
    @test_throws ArgumentError solve!(q.problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 1, verbose = 0, stop = nothing, post = bad)
    opts = OptPostProcessor((p, ctx) -> write_step(p, Ωq, "rho" => q.θ.ρ; compress = true); every = 1, filepath = mktempdir())
    @test_throws ArgumentError solve!(compliance_problem().problem, DensityMethod(OC(); metric = Euclidean()); maxiter = 1, verbose = 0,
                                      stop = nothing, post = opts)
    @test_throws ArgumentError OptPostProcessor((p, c) -> nothing; every = 1, maxpending = 0)
  end

  @testset "A write that fails at the end does not lose the result" begin
    q = compliance_problem()
    Ωq = get_triangulation(q.uh)
    out = joinpath(mktempdir(), "gone")
    post = OptPostProcessor(every = 1, filepath = out, async = true, format = :vtkhdf, history = false) do p, ctx
      ctx.iteration == 3 && rm(out; recursive = true)          # the folder disappears before the last write
      write_step(p, Ωq, "rho" => q.θ.ρ)
    end
    r = @test_logs (:error, r"a write failed") match_mode = :any solve!(q.problem, DensityMethod(OC(); metric = Euclidean());
                                                                       maxiter = 3, verbose = 0, stop = nothing, post)
    @test r isa OptResult && r.iterations == 3
  end
end
