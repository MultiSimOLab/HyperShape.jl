# Screen output of ReactionDiffusion: no kkt and no S columns, the counters f/s, the maps and the scales in the banner,
# the volume at the end in its units; the common cases fit in 100 columns
using Printf

_rd_header(out) = first(filter(l -> occursin(r"^\s+it\s+objective", l), split(out, '\n')))
_rd_rows(out) = filter(l -> occursin(r"^\s+\d+\s+-?\d\.\d{6}e[+-]\d\d", l), split(out, '\n'))

@testset "Screen output of ReactionDiffusion" begin
  cases = (("level set, Ersatz()", () -> rd_cantilever(; nx = 20, ny = 10), rd(), "θ.χ = Ersatz() ∘ x.φ"),
           ("density, KIM2020", () -> rd_cantilever(; nx = 20, ny = 10, design = :density),
            ReactionDiffusion(; τ = 5e-4, KIM2020...), "θ.χ = x.φ"),
           ("double well", () -> dw_cantilever(; nx = 20, ny = 10), dw(), "θ.χ = x.φ"))
  for (name, build, m, maps) in cases
    @testset "$name" begin
      c = build()
      io = IOBuffer()
      r = solve!(c.problem, m; maxiter = 3, stop = nothing, verbose = 2, io)
      out = String(take!(io))
      h = _rd_header(out)
      @test !occursin("kkt", h) && !occursin(" S ", h) && occursin(" f/s ", h) && occursin(" volume ", h)
      @test textwidth(h) <= 100 && length(_rd_rows(out)) == 3 && all(l -> textwidth(l) <= 100, _rd_rows(out))
      @test all(l -> occursin(r"\s\d+/\d+\s+\d+\.\d{3}$", l), _rd_rows(out))
      # the legend is the last line of the banner; the volume has scale Vmax = 1 here, so only the objective is scaled
      @test occursin("  derivatives: not checked (check them with check_consistency(problem))\n" *
                     "  f/s: forward/step solves of the iteration · objective scaled (see scales)\n", out)
      @test textwidth(first(split(out, '\n'))) == textwidth(h)        # the title bar as wide as the table
      @test occursin("  maps: $maps\n", out)
      @test occursin("  scales: objective :initial (its first value) · volume 1 (Vmax, default)\n", out)
      g = r.history.constraints.volume[end]
      @test occursin("  constraint at the last design: volume " * @sprintf("%.6g", g + 1) * " ≤ 1 (fraction " *
                     @sprintf("%.4f", (g + 1) / 2) * " ≤ 0.5), scaled violation ", out)
      @test occursin(" unscaled, scale :initial ", out)
    end
  end
  @testset "an objective without a state: the counter s alone" begin
    c = rd_cantilever(; nx = 20, ny = 10, design = :density)
    dΩ = c.dΩ.domain
    J = Functional(θ -> sum(∫((θ.χ - 0.3) * (θ.χ - 0.3))dΩ), c.θ; dJdθ = θ -> (χ = δ -> ∫(2.0 * (θ.χ - 0.3) * δ)dΩ,), scale = 1.0)
    io = IOBuffer()
    solve!(Optimization(c.z; objective = J, constraints = (volume = c.Vol,)), rd(); maxiter = 2, stop = nothing, verbose = 2, io)
    out = String(take!(io))
    h = _rd_header(out)
    @test occursin(" s ", h) && !occursin("f/", h) && occursin("  s: step solves of the iteration\n", out)
    @test all(l -> textwidth(l) == textwidth(h), _rd_rows(out))
  end
end
