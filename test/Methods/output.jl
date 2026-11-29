# Screen output: the columns of the table that each method fills, the legend, the banner lines of the maps, the
# scales and the optimiser, and the values in the units of the user at the end (the problems of robustness.jl)
using Gridap, HyperFEM, HyperShape, Test
using Printf
using HyperShape.Methods: _scale_label, _Printer, _set_columns!, _print_row, _header, _record!
using HyperShape.Functionals: get_scale, _raw_value

_lines(out) = split(out, '\n')
_table_header(out) = first(filter(l -> occursin(r"^\s+it\s+objective", l), _lines(out)))
_rows(out) = filter(l -> occursin(r"^\s+\d+\s+-?\d\.\d{4,6}e[+-]\d\d", l), _lines(out))
_lin(p, s; scale) = Functional(θ -> sum(∫(s * θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(s * δ)p.dΩ), scale, linear = true)
_quad(p; scale) = Functional(θ -> sum(∫(θ.ρ * θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(2.0 * θ.ρ * δ)p.dΩ), scale)
# the number after `prefix` in the output (a value in the units of the user)
_num(out, prefix) = parse(Float64, match(Regex(prefix * raw"(-?[0-9.]+(?:e[+-]?\d+)?)"), out).captures[1])
_last(out) = first(filter(l -> occursin("at the last design:", l), _lines(out)))
struct _OutMonitor; v::Float64; end
HyperShape.Methods.monitor_value(m::_OutMonitor) = m.v
struct _OutMapStage end

@testset "Screen output" begin
  @testset "OC: columns, legend, banner lines, values in units" begin
    p = _rb_build()
    r, out = _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC()); maxiter = 3, stop = nothing, io,
                                  monitors = (grey = Grey(p.θ, p.dΩ),)))
    h = _table_header(out)
    # OC computes no kkt; a self-adjoint compliance solves no adjoint
    @test !occursin("kkt", h) && occursin(" S ", h) && occursin(" volume ", h) && occursin(" λ ", h)
    @test occursin(" f/F ", h) && !occursin("f/a/F", h) && occursin(" grey ", h)
    @test textwidth(h) <= 100 && all(l -> textwidth(l) == textwidth(h), _rows(out)) && length(_rows(out)) == 3
    @test textwidth(first(_lines(out))) == textwidth(h)                         # the title bar as wide as the table
    # the legend is the last line of the banner
    @test occursin("  derivatives: not checked (check them with check_consistency(problem))\n" *
                   "  f/F: forward/filter solves of the iteration · objective and volume scaled (see scales)\n  ─", out)
    @test count("solves of the iteration", out) == 1
    @test occursin("  maps: θ.ρ = HelmholtzFilter(rmin = 1.2, LUSolver) ∘ x.ρ\n", out)
    @test occursin("  scales: objective :initial (its first value) · volume 150 (Vmax, default)\n", out)
    @test occursin("  OC: move 0.2 · adaptive per entry ×0.7/×1.2, floor 0.001 · damping 0.5 · bisection tol 1e-03, ≤ 200 · " *
                   "≤ 8 corrections of a nonlinear constraint (default)\n", out)
    # the closing line: the objective scaled and unscaled (the value of the functional), with the scale taken at the start
    s = get_scale(p.C)
    @test occursin("objective " * @sprintf("%.6e", r.objective) * " (" * @sprintf("%.6e", r.objective * s) *
                   " unscaled, scale :initial $(HyperShape.Methods._n4(s)))", out)
    # the constraint at the last design, in the units of the volume and as a fraction of the domain
    g = r.history.constraints.volume[end]
    V = g * 150 + 150
    @test occursin("  constraint at the last design: volume " * @sprintf("%.6g", V) * " ≤ 150 (fraction " *
                   @sprintf("%.4f", V / 300) * " ≤ 0.5), scaled violation ", out)
    @test occursin(@sprintf("%.6e", r.objective * s) * " unscaled", sprint(show, r))
    # a given scale (equal to Vmax for the volume: given, not default) and an OC of the user
    p = _rb_build(; scale = 2.0, vscale = 150.0)
    _, out = _rb_out(io -> solve!(_rb_problem(p), DensityMethod(OC(move = 0.1, damping = 0.3)); maxiter = 2, stop = nothing, io))
    @test occursin("  scales: objective 2 (given) · volume 150 (given)\n", out)
    @test occursin(" (given: move, damping)\n", out) && !occursin(" unscaled, scale", out)
    # verbose = 0: nothing
    _, out = _rb_out(io -> solve!(_rb_problem(_rb_build()), DensityMethod(OC()); maxiter = 2, stop = nothing, verbose = 0, io))
    @test isempty(out)
  end

  @testset "SiMPL with a projection and a continuation: no column for β" begin
    proj = TanhProjection(β = 1.0, η = 0.5)
    p = _rb_build(; proj)
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 4, stop = nothing, io,
                                  continuation = Continuation(β = proj => [1, 2]; every = 2)))
    h = _table_header(out)
    @test occursin(" kkt ", h) && occursin(" S ", h) && occursin(" f/F ", h) && !occursin("β", h)
    @test textwidth(h) <= 100 && all(l -> textwidth(l) == textwidth(h), _rows(out))
    @test occursin("  maps: θ.ρ = TanhProjection(β = 1, η = 0.5) ∘ HelmholtzFilter(rmin = 1.2, LUSolver) ∘ x.ρ\n", out)
    @test occursin("  SiMPL: armijo line search, c1 1e-04, ≤ 30 halvings · growth ≤ ×10 · root tol 1e-12, ≤ 100 · " *
                   "≤ 8 corrections of a nonlinear constraint (default)\n", out)
    @test occursin("→ β = 2 (stage 2 of 2)", out)
    @test count(l -> occursin(r"^\s+it\s+objective", l), _lines(out)) == 2      # the header again after the jump
    @test count("solves of the iteration", out) == 1
    # given parameters of SiMPL, and a second solve!: the scale :initial of the first run is shown
    q = _rb_problem(p)
    solve!(q, _rb_simpl(); maxiter = 1, stop = nothing, verbose = 0)
    _, out = _rb_out(io -> solve!(q, DensityMethod(SiMPL(c1 = 1e-3, max_growth = 4.0); metric = LumpedMass());
                                  maxiter = 1, stop = nothing, io))
    @test occursin(" (given: c1, max_growth)\n", out)
    @test occursin("objective $(HyperShape.Methods._n4(get_scale(p.C))) (:initial, set before this run)", out)
    # the move of OC continued: marked, not given
    q = compliance_problem()
    oc = OC()
    _, out = _rb_out(io -> solve!(q.problem, DensityMethod(oc); maxiter = 1, stop = nothing, io, verbose = 1,
                                  continuation = Continuation(move = oc => [0.1, 0.05]; every = 2)))
    @test occursin("OC: move 0.1 (continued) ·", out) && occursin("of a nonlinear constraint (default)\n", out)
  end

  @testset "the counters of solves that can happen; widths" begin
    # an objective that is not self-adjoint solves adjoints: f/a/F; maxiter ≥ 100 (3 digits) still in 100 columns
    p = _rb_build(; objective = :other)
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 150, stop = (info, h, ctx) -> h.n >= 2, io))
    h = _table_header(out)
    @test occursin(" f/a/F ", h) && occursin("f/a/F: forward/adjoint/filter solves", out) && startswith(h, "   it ")
    @test textwidth(h) <= 100 && all(l -> occursin(r"\s\d+/\d+/\d+\s", l) && textwidth(l) == textwidth(h), _rows(out))
    # no constraint: no constraint, multiplier and constraint line; scale 1 is not scaled (the legend agrees)
    p = _rb_build(; objective = :other)
    _, out = _rb_out(io -> solve!(Optimization(objective = p.C), _rb_simpl(); maxiter = 2, stop = nothing, io))
    h = _table_header(out)
    @test !occursin("constraint", h) && !occursin("λ", h) && !occursin("at the last design", out)
    @test occursin("  scales: objective 1 (not scaled)\n", out) && !occursin("unscaled", out)
    @test occursin("  f/a/F: forward/adjoint/filter solves of the iteration\n", out) && !occursin("(see scales)", out)
    # design only (no state): the counter F alone
    p = _rb_build()
    _, out = _rb_out(io -> solve!(Optimization(objective = _lin(p, 1.0; scale = 1.0), constraints = (volume = p.Vol,)),
                                  _rb_simpl(); maxiter = 2, stop = nothing, io))
    @test occursin("  F: filter solves of the iteration · volume scaled (see scales)\n", out) && occursin(" F ", _table_header(out))
    # verbose = 1: no legend, no table; the values are there
    p = _rb_build()
    _, out = _rb_out(io -> solve!(_rb_problem(p), _rb_simpl(); maxiter = 2, stop = nothing, verbose = 1, io))
    @test !occursin("solves of the iteration", out) && !occursin(r"^\s+it\s+objective"m, out)
    @test occursin("  constraint at the last design: volume ", out) && occursin(" unscaled, scale :initial", out)
    # a lower bound and an equality: negative multipliers keep the rows aligned
    for c in (Constraint(_lin(_rb_build(), 1.0; scale = 100.0); min = 120.0), nothing)
      p = _rb_build()
      obj, con = c === nothing ? (_lin(p, -1.0; scale = 1.0), Constraint(_lin(p, 1.0; scale = 100.0); equal = 120.0)) :
                                 (_lin(p, 1.0; scale = 1.0), Constraint(_lin(p, 1.0; scale = 100.0); min = 120.0))
      _, out = _rb_out(io -> solve!(Optimization(objective = obj, constraints = (m = con,)), _rb_simpl(); maxiter = 4,
                                    stop = nothing, io))
      @test all(l -> textwidth(l) == textwidth(_table_header(out)), _rows(out))
    end
    # a long constraint name: cut in the table, whole in the scales
    p = _rb_build()
    q = Optimization(objective = p.C, constraints = (minimum_material_mass_of_the_part = Constraint(_lin(p, 1.0; scale = 100.0); max = 120.0),))
    _, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 2, stop = nothing, io))
    @test occursin(" minimum_mat… ", _table_header(out)) && occursin("minimum_material_mass_of_the_part 100 (given)", out)
    @test occursin("objective and minimum_mat… scaled", out) && all(l -> textwidth(l) == textwidth(_table_header(out)), _rows(out))
  end

  @testset "rows: an iteration of 100 s or more, 3-digit exponents, monitors of any size" begin
    p = _rb_build()
    q = _rb_problem(p)
    pr = _Printer(IOBuffer(), 2, nothing, (:tiny, :big), false)
    _set_columns!(pr, q, SiMPL(), 10)
    pr.header = true
    h = HyperShape.Methods.OptHistory(3, (); constraints = (:volume,), monitors = (:tiny, :big))
    for (k, (f, kkt, dt)) in enumerate(((1.5e-296, 1e-300, 123.4), (-2.0e150, 3.0, 12345.6), (1.0, -1e-200, 0.01)))
      _record!(h, (k, f, kkt, 1e-120, 0.1, 0.2, 1, 1, 0, 2), (-1e-150,), (-2e+200,), (1.234567e-5, -123456.789), Float64[])
      pr.tlast = time() - dt
      _print_row(pr, h)
    end
    out = String(take!(pr.io))
    hd = _table_header(out)
    rows = filter(l -> occursin(r"^\s+\d\s", l), _lines(out))
    @test length(rows) == 3 && all(l -> textwidth(l) == textwidth(hd), rows)
    @test occursin(" 123.4", rows[1]) && occursin(" 12346", rows[2]) && occursin("e-296", rows[1])
  end

  @testset "constraints in their units: max, min, equal, range, a Volume with min, a Volume as objective, resume" begin
    p = _rb_build()
    q = Optimization(objective = p.C, constraints = (volume = p.Vol,
          mass = Constraint(_lin(p, 1.0; scale = 100.0); max = 200.0),
          low = Constraint(_quad(p; scale = :bound); min = 30.0),
          eq = Constraint(_lin(p, 2.0; scale = :initial); equal = 280.0),
          rng = Constraint(_quad(p; scale = 50.0); min = 20.0, max = 90.0)))
    r, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 4, stop = nothing, io))
    @test occursin(" max viol ", _table_header(out)) && occursin(" max |λ| ", _table_header(out))
    @test occursin("max viol: the largest scaled violation", out)
    @test occursin("  scales: objective :initial (its first value) · volume 150 (Vmax, default) · mass 100 (given) · low 30 (:bound) · " *
                   "eq :initial (its first value) · rng 50 (given)\n", out)
    raw(n) = _raw_value(getproperty(q.constraints, n).F, q.ctx)
    @test occursin("  constraints at the last design: volume ", out)
    @test isapprox(_num(_last(out), "volume "), raw(:volume) + 150; rtol = 1e-5)
    @test occursin(r" · mass \S+ ≤ 200, scaled violation ", out) && isapprox(_num(_last(out), " · mass "), raw(:mass); rtol = 1e-5)
    @test occursin(r" · low \S+ ≥ 30, scaled violation ", out) && isapprox(_num(_last(out), " · low "), raw(:low); rtol = 1e-5)
    @test occursin(r" · eq \S+ \(target 280\), scaled violation ", out) && isapprox(_num(_last(out), " · eq "), raw(:eq); rtol = 1e-5)
    @test occursin(r" · rng \S+ in \[20, 90\], scaled violation ", out) && isapprox(_num(_last(out), " · rng "), raw(:rng); rtol = 1e-5)
    @test isapprox(_num(out, "objective \\S+ \\("), _raw_value(p.C, q.ctx); rtol = 1e-6)
    # a Volume with a lower bound: the volume and its bound, not V − Vmax
    p = _rb_build()
    q = Optimization(objective = p.C, constraints = (vmin = Constraint(p.Vol; min = -100.0),))
    _, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 2, stop = nothing, verbose = 1, io))
    @test occursin(r"vmin \S+ ≥ 50 \(fraction \S+ ≥ 0.166667\)", out) && isapprox(_num(_last(out), "vmin "), _raw_value(p.Vol, q.ctx) + 150; rtol = 1e-5)
    # a Volume as the objective: its volume
    p = _rb_build()
    q = Optimization(objective = p.Vol, constraints = (c = Constraint(_lin(p, 1.0; scale = 100.0); min = 100.0),))
    _, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 2, stop = nothing, verbose = 1, io))
    @test occursin(r"objective \S+ \(volume ", out) && isapprox(_num(out, "\\(volume "), _raw_value(p.Vol, q.ctx) + 150; rtol = 1e-6)
    # resume from a checkpoint: the scale :initial is restored and shown, the unscaled objective uses it
    dir = mktempdir()
    p = _rb_build()
    solve!(_rb_problem(p), _rb_simpl(); maxiter = 3, stop = nothing, verbose = 0, checkpoint = Checkpoint(filepath = dir, every = 3))
    s1 = get_scale(p.C)
    p2 = _rb_build()
    q2 = _rb_problem(p2)
    r, out = _rb_out(io -> solve!(q2, _rb_simpl(); maxiter = 5, stop = nothing, io, resume = dir))
    @test occursin("objective $(HyperShape.Methods._n4(s1)) (:initial, set before this run)", out)
    @test occursin(@sprintf("%.6e", r.objective * s1) * " unscaled", out)
  end

  @testset "maps: two PhysicalFields, several fields, the labels of the filter, a map of the user" begin
    p = _rb_build()
    q = Optimization(objective = p.C, constraints = (volume = Volume(p.x, p.dΩ; max_fraction = 0.5),))
    _, out = _rb_out(io -> solve!(q, _rb_simpl(); maxiter = 1, stop = nothing, verbose = 1, io))
    @test occursin("  maps: objective: θ.ρ = HelmholtzFilter(rmin = 1.2, LUSolver) ∘ x.ρ · volume: θ.ρ = x.ρ\n", out)
    lab(θ) = only(HyperShape.Variables.chain_labels(θ))
    θ2 = PhysicalFields(p.x; ρ = HelmholtzFilter(p.dΩ; rmin = 2.5, ls = LUSolver()), E = :ρ)
    @test HyperShape.Variables.chain_labels(θ2) == ("θ.ρ = HelmholtzFilter(rmin = 2.5, LUSolver) ∘ x.ρ", "θ.E = x.ρ")
    Vρ = p.z.blocks[1].space
    # without ls: LUSolver() given by HyperShape (the solver of the model is an LU factorisation)
    flt = HelmholtzFilter(p.dΩ; rmin = 2.5)
    _, _, θ1 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5, map = flt)
    @test lab(θ1) == "θ.ρ = HelmholtzFilter(rmin = 2.5, LUSolver (default)) ∘ x.ρ"
    @test occursin("LU", string(nameof(typeof(flt.op.model.caches.ns))))
    us = (m, b, ctx, stale) -> solve!(m, b; Assembly = stale)
    _, _, θ2 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5,
                                   map = HelmholtzFilter(p.dΩ; rmin = 2.5, solve = us) ∘ CellMean(p.dΩ))
    @test lab(θ2) == "θ.ρ = HelmholtzFilter(rmin = 2.5, solve function of the user, ls LUSolver (default)) ∘ CellMean() ∘ x.ρ"
    _, _, θ2 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5,
                                   map = HelmholtzFilter(p.dΩ; rmin = 2.5, solve = us, ls = LUSolver()))
    @test lab(θ2) == "θ.ρ = HelmholtzFilter(rmin = 2.5, solve function of the user, ls LUSolver) ∘ x.ρ"
    _, _, θ3 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5,
                                   map = PointwiseMap(x -> x, x -> 1.0) ∘ HelmholtzFilter(p.dΩ; rmin = 123456.789, ls = LUSolver()))
    @test lab(θ3) == "θ.ρ = PointwiseMap ∘ HelmholtzFilter(rmin = 123457, LUSolver) ∘ x.ρ"
    @test lab(state_problem().θ) == "θ.ρ = TanhProjection(β = 3, η = 0.5) ∘ HelmholtzFilter(operator of the user) ∘ x.ρ"
    _, _, θ4 = single_field_design(:ρ, Vρ; bounds = (0.0, 1.0), init = 0.5, map = Identity())
    @test lab(θ4) == "θ.ρ = x.ρ"
    @test HyperShape.Variables.stage_label(_OutMapStage()) == "_OutMap()"     # a map of the user: its name
    @test _scale_label(Constraint(Functional(θ -> sum(∫(θ.ρ)p.dΩ), p.θ; dJdθ = θ -> (δ -> ∫(δ)p.dΩ), scale = :bound,
                                             linear = true); max = 40.0).F) == "40 (:bound)"
  end
end
