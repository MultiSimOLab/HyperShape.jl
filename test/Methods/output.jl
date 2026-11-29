# Screen output: the columns of the table that each method fills, the legend, the banner lines of the maps, the
# scales and the optimiser, and the values in the units of the user at the end (the problems of robustness.jl)
using Gridap, HyperFEM, HyperShape, Test
using Printf
using HyperShape.Methods: _scale_label
using HyperShape.Functionals: get_scale

_lines(out) = split(out, '\n')
_table_header(out) = first(filter(l -> occursin(r"^\s+it\s+objective", l), _lines(out)))
_rows(out) = filter(l -> occursin(r"^\s+\d+\s+-?\d\.\d{6}e[+-]\d\d", l), _lines(out))

@testset "Screen output" begin
  @testset "OC: columns, legend, banner lines, values in units" begin
    p = _rb_build()
    r, out = _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 3, stop = nothing, io,
                                  monitors = (grey = Grey(p.θ, p.dΩ),)))
    h = _table_header(out)
    # OC computes no kkt; a self-adjoint compliance solves no adjoint
    @test !occursin("kkt", h) && occursin(" S ", h) && occursin(" volume ", h) && occursin(" λ ", h)
    @test occursin(" f/F ", h) && !occursin("f/a/F", h) && occursin(" grey ", h)
    @test textwidth(h) <= 100 && all(l -> textwidth(l) <= 100, _rows(out)) && length(_rows(out)) == 3
    @test occursin("  f/F: forward/filter solves of the iteration · objective and volume scaled (see scales)\n", out)
    @test count("solves of the iteration", out) == 1            # the legend once
    @test occursin("  maps: θ.ρ = HelmholtzFilter(rmin = 1.2, LUSolver) ∘ x.ρ\n", out)
    @test occursin("  scales: objective :initial (its first value) · volume 150 (Vmax, default)\n", out)
    @test occursin("  OC: move 0.2 · adaptive per entry ×0.7/×1.2, floor 0.001 · damping 0.5 · bisection tol 1e-03, ≤ 200 · " *
                   "≤ 8 corrections of a nonlinear constraint (default)\n", out)
    # the closing line: the objective scaled and unscaled, with the scale taken at the start
    s = get_scale(p.C)
    @test occursin("objective " * @sprintf("%.6e", r.objective) * " (" * @sprintf("%.6e", r.objective * s) *
                   " unscaled, scale :initial $(HyperShape.Methods._n4(s)))", out)
    # the constraint at the last design, in the units of the volume and as a fraction of the domain
    g = r.history.constraints.volume[end]
    V = g * 150 + 150
    @test occursin("  constraint at the last design: volume " * @sprintf("%.6g", V) * " ≤ 150 (fraction " *
                   @sprintf("%.4f", V / 300) * " ≤ 0.5), scaled violation ", out)
    @test occursin(@sprintf("%.6e", r.objective * s) * " unscaled", sprint(show, r))
    # a given scale and an OC of the user
    p = _rb_build(; scale = 2.0, vscale = 75.0)
    _, out = _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC(move = 0.1, damping = 0.3)); maxiter = 2, stop = nothing, io))
    @test occursin("  scales: objective 2 (given) · volume 75 (given)\n", out)
    @test occursin(" (given: move, damping)\n", out) && !occursin(" unscaled, scale", out)
  end

  @testset "SiMPL with a projection and a continuation" begin
    proj = TanhProjection(β = 1.0, η = 0.5)
    p = _rb_build(; proj)
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 4, stop = nothing, io,
                                  continuation = Continuation(β = proj => [1, 2]; every = 2)))
    h = _table_header(out)
    @test occursin(" kkt ", h) && occursin(" S ", h) && occursin(" f/F ", h) && occursin(r"\s{3}β\s", h)
    @test textwidth(h) <= 100
    @test occursin("  maps: θ.ρ = TanhProjection(β = 1, η = 0.5) ∘ HelmholtzFilter(rmin = 1.2, LUSolver) ∘ x.ρ\n", out)
    @test occursin("  SiMPL: armijo line search, c1 1e-04, ≤ 30 halvings · growth ≤ ×10 · root tol 1e-12, ≤ 100 · " *
                   "≤ 8 corrections of a nonlinear constraint (default)\n", out)
    @test count(l -> occursin(r"^\s+it\s+objective", l), _lines(out)) == 2      # the header again after the jump
    @test count("solves of the iteration", out) == 1
    # given parameters of SiMPL, and a second solve!: the scale :initial of the first run is shown
    q = _rb_problem(p)
    solve!(q, _rb_simpl(); maxiter = 1, stop = nothing, verbose = 0)
    _, out = _rb_out(io -> solve!(q, DensityMethod(SiMPL(c1 = 1e-3, max_growth = 4.0); metric = LumpedMass());
                                  maxiter = 1, stop = nothing, io))
    @test occursin(" (given: c1, max_growth)\n", out)
    @test occursin("objective $(HyperShape.Methods._n4(get_scale(p.C))) (:initial, set before this run)", out)
  end

  @testset "the counters of solves that can happen" begin
    # an objective that is not self-adjoint solves adjoints: f/a/F
    p = _rb_build(; objective = :other)
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 2, stop = nothing, io))
    @test occursin(" f/a/F ", _table_header(out)) && occursin("f/a/F: forward/adjoint/filter solves", out)
    @test all(l -> occursin(r"\s\d+/\d+/\d+\s", l), _rows(out))
    # no constraint: no constraint, multiplier and constraint line; scale 1 is shown as not scaled
    p = _rb_build(; objective = :other)
    _, out = _rb_out(io -> solve!(Optimization(objective = p.C), _rb_simpl(); maxiter = 2, stop = nothing, io))
    h = _table_header(out)
    @test !occursin("constraint", h) && !occursin("λ", h) && !occursin("at the last design", out)
    @test occursin("  scales: objective 1 (not scaled)\n", out) && !occursin("unscaled", out)
    @test occursin("objective scaled (see scales)", out)
    # verbose = 1: no legend, no table; the values are there
    p = _rb_build()
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 2, stop = nothing, verbose = 1, io))
    @test !occursin("solves of the iteration", out) && !occursin(r"^\s+it\s+objective"m, out)
    @test occursin("  constraint at the last design: volume ", out) && occursin(" unscaled, scale :initial", out)
  end

  @testset "several constraints, a Constraint with bounds, and the labels of the filter" begin
    p = _rb_build()
    M = Functional(θ -> sum(∫(θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(δ)p.dΩ), scale = 100.0, linear = true)
    q = Optimization(objective = p.C, constraints = (volume = p.Vol, mass = Constraint(M; max = 200.0)))
    r, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 2, stop = nothing, io))
    @test occursin(" max viol ", _table_header(out)) && occursin(" max |λ| ", _table_header(out))
    @test occursin("max viol: the largest scaled violation", out)
    @test occursin("  scales: objective :initial (its first value) · volume 150 (Vmax, default) · mass 100 (given)\n", out)
    gm = r.history.constraints.mass[end]
    @test occursin("  constraints at the last design: volume ", out) &&
          occursin(" · mass " * @sprintf("%.6g", gm * 100 + 200) * " ≤ 200, scaled violation ", out)
    @test _scale_label(Constraint(Functional(θ -> sum(∫(θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(δ)p.dΩ), scale = :bound,
                                             linear = true); max = 40.0).F) == "40 (:bound)"
    # the filter: its solver by default, a solve function of the user, the general form
    lab(θ) = only(HyperShape.Variables.chain_labels(θ))
    Vρ = p.z.blocks[1].space
    _, _, θ1 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5, map = HelmholtzFilter(p.dΩ; rmin = 2.5))
    @test lab(θ1) == "θ.ρ = HelmholtzFilter(rmin = 2.5, LUSolver (default)) ∘ x.ρ"
    us = (m, b, ctx, stale) -> solve!(m, b; Assembly = stale)
    _, _, θ2 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5,
                                   map = HelmholtzFilter(p.dΩ; rmin = 2.5, solve = us) ∘ CellMean(p.dΩ))
    @test lab(θ2) == "θ.ρ = HelmholtzFilter(rmin = 2.5, solve function of the user) ∘ CellMean() ∘ x.ρ"
    _, _, θ3 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5,
                                   map = PointwiseMap(x -> x, x -> 1.0) ∘ HelmholtzFilter(p.dΩ; rmin = 2.5, ls = LUSolver()))
    @test lab(θ3) == "θ.ρ = PointwiseMap ∘ HelmholtzFilter(rmin = 2.5, LUSolver) ∘ x.ρ"
    @test lab(state_problem().θ) == "θ.ρ = TanhProjection(β = 3, η = 0.5) ∘ HelmholtzFilter(operator of the user) ∘ x.ρ"
    _, _, θ4 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5, map = Identity())
    @test lab(θ4) == "θ.ρ = x.ρ"
  end
end
