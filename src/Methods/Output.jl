# Screen output of the optimisation loop, in the style of HyperFEM's Newton log: a banner, a row per iteration,
# events (continuation jumps, rejected steps, stalls) as indented coloured lines, a closing ✓/⚠/✗ line and a summary.
# Levels: 0 silent; 1 banner, events, closing line and summary; 2 (default) also a row per iteration.
# Colours only on a terminal (`printstyled` writes plain text to files and buffers).

mutable struct _Printer{IO_}
  io::IO_
  level::Int
  t0::Float64
  tlast::Float64
  header::Bool          # the column header is pending: printed before the next row
  widths::Vector{Int}   # widths of the continuation columns
  red::Float64          # a constraint value above this is shown in red
  monitors::Vector{Symbol}   # one column per monitor
  multi::Bool           # several constraints: the largest violation and multiplier
  tols::Vector{Float64} # a constraint violated beyond its tolerance is shown in red
  step::Bool            # the step counts its own solves (step_solves): counter s and `step` in the summary
  # the columns that the problem and the method can fill, set when the run starts (_set_columns!)
  itw::Int              # width of the iteration column (the digits of maxiter)
  kkt::Bool             # the optimiser computes the optimality measure (computes_kkt)
  stat::Bool            # the optimiser reports the stationarity measure
  cname::String         # header of the constraint column: its name, "max viol" with several, "" with none
  λw::Int               # width of the multiplier column: 8 when it cannot be negative (upper bounds only), else 9
  solves::NTuple{3,Bool}     # forward, adjoint and filter solves can happen in this problem
  legend::Bool          # the legend of the table is pending (printed once, above the first header)
end

_verbose_level(v::Bool) = v ? 2 : 0
_verbose_level(v::Integer) = (0 <= v <= 2 || throw(ArgumentError("solve!: verbose must be 0, 1, 2 or a Bool")); Int(v))
_verbose_level(v) = throw(ArgumentError("solve!: verbose must be 0, 1, 2 or a Bool"))

function _Printer(io, verbose, schedule, monitors = (), multi = false)
  widths = schedule === nothing ? Int[] :
           [max(3, textwidth(string(n)), maximum(x -> textwidth(_g(x)), v)) for (n, v) in zip(schedule.names, schedule.values)]
  _Printer(io, _verbose_level(verbose), time(), time(), false, widths, _RED_CONSTRAINT, collect(Symbol, monitors), multi,
           Float64[], false, 3, true, true, multi ? "max viol" : "constraint", 9, (true, true, true), false)
end

# the columns of the table for this problem and method: none that the method never fills (kkt with OC and
# ReactionDiffusion, S with ReactionDiffusion), no constraint and multiplier without constraints, and only the counters
# of solves that can happen (no adjoint when every functional with a state is SelfAdjoint, no filter without filters)
function _set_columns!(p::_Printer, problem, opt, maxiter)
  p.itw = max(2, ndigits(maxiter))
  p.kkt = computes_kkt(opt)
  p.stat = reports_stationarity(opt)
  nc = length(problem.constraints)
  p.cname = nc == 0 ? "" : nc > 1 ? "max viol" : string(only(keys(problem.constraints)))
  p.λw = (nc > 1 || all(c -> c.lo == -Inf, problem.constraints)) ? 8 : 9
  fwd, _, filters = _counters(problem)
  Fs = (problem.objective, (c.F for c in problem.constraints)...)
  p.solves = (!isempty(fwd), any(_solves_adjoint, Fs), !isempty(filters))
  p.legend = true
  p
end

# whether the stationarity measure is reported by the optimiser (the column S); ReactionDiffusion does not
reports_stationarity(::Optimizer) = true
# whether evaluating the derivative of F can solve an adjoint (a functional with a state that is not SelfAdjoint)
_solves_adjoint(F::Functional) = F.S !== nothing && !(F.dJdu isa SelfAdjoint)
_solves_adjoint(F::AbstractFunctional) = !isempty(responses(F))

_mwidth(n) = max(7, textwidth(string(n)))

# a constraint value above this (scaled) is shown in red; OC meets the constraint only to its bisection tolerance
const _RED_CONSTRAINT = 1e-3

_styled(p::_Printer, s, color = :normal; bold = false) = printstyled(p.io, s; color, bold)

_e(x, w) = _pad(isfinite(x) ? @sprintf("%.2e", x) : "—", w)

_pad(s, w) = " "^max(0, w - textwidth(s)) * s

# widths: the constraint column (its name, at least 9), the counters of solves (two digits each, three for the step)
_cw(p::_Printer) = max(9, textwidth(p.cname))
_nsolves(p::_Printer) = count(p.solves) + p.step
_sw(p::_Printer) = max(3, 3 * _nsolves(p) - 1 + p.step)
function _solves_label(p::_Printer)
  l = String[c for (c, on) in zip(("f", "a", "F"), p.solves) if on]
  p.step && push!(l, "s")
  join(l, "/")
end

function _header(p::_Printer, names)
  s = "  " * _pad("it", p.itw) * " " * _pad("objective", 13) * " " * _pad("Δobj", 8)
  isempty(p.cname) || (s *= " " * _pad(p.cname, _cw(p)))
  p.kkt && (s *= " " * _pad("kkt", 8))
  p.stat && (s *= " " * _pad("S", 8))
  s *= " " * _pad("change", 8) * " " * _pad("step", 8)
  isempty(p.cname) || (s *= " " * _pad(p.multi ? "max |λ|" : "λ", p.λw))
  s *= join((" " * _pad(string(n), w) for (n, w) in zip(names, p.widths)))
  s *= join((" " * _pad(string(n), _mwidth(n)) for n in p.monitors))
  _nsolves(p) > 0 && (s *= " " * _pad(_solves_label(p), _sw(p)))
  s * " " * _pad("t[s]", 6)
end

# one line above the first header: what the counters of solves are and that the values are scaled
function _print_legend(p::_Printer)
  parts = String[]
  if _nsolves(p) > 0
    w = String[n for (n, on) in zip(("forward", "adjoint", "filter"), p.solves) if on]
    p.step && push!(w, "step")
    push!(parts, _solves_label(p) * ": " * join(w, "/") * " solves of the iteration")
  end
  push!(parts, isempty(p.cname) ? "objective scaled (see scales)" :
               p.multi ? "objective scaled (see scales), max viol: the largest scaled violation" :
                         "objective and $(p.cname) scaled (see scales)")
  _styled(p, "  " * join(parts, " · ") * "\n", :light_black)
end

_rule(p::_Printer) = _styled(p, "  " * "─"^(textwidth(_header(p, ntuple(_ -> "", length(p.widths)))) - 2) * "\n", :light_black)

function _describe_stop(stop)
  stop === nothing && return "maxiter only"
  stop isa StopCriteria || return "function of the user"
  parts = String[]
  stop.objective_range !== nothing &&
    push!(parts, "relative objective range ≤ $(stop.objective_range)" *
                 (stop.objective_atol === nothing ? "" : " or < $(stop.objective_atol) absolute") *
                 " over $(stop.window) iterations")
  stop.kkt_tol !== nothing && push!(parts, "kkt < $(stop.kkt_tol)")
  stop.kkt_rtol !== nothing && push!(parts, "kkt/kkt₁ < $(stop.kkt_rtol)")
  stop.stationarity_tol !== nothing && push!(parts, "S < $(stop.stationarity_tol)")
  stop.stationarity_rtol !== nothing && push!(parts, "S/S₁ < $(stop.stationarity_rtol)")
  stop.change_tol !== nothing && push!(parts, "change < $(stop.change_tol)")
  stop.rate_tol !== nothing && push!(parts, "change/step < $(stop.rate_tol)")
  stop.phase_tol !== nothing && push!(parts, "phase change < $(stop.phase_tol) |D| over $(stop.phase_window) iterations")
  stop.material_tol !== nothing && push!(parts, "material change < $(stop.material_tol) over $(stop.material_window) iterations")
  stop.grey_tol !== nothing && push!(parts, "grey < $(stop.grey_tol)")
  isempty(parts) ? "maxiter only" : stop.combine === :all ?
    join(parts, " and ") * ", with the constraints met in the windows" : join(parts, " or ")
end

_active(stop::StopCriteria) = any(x -> x !== nothing, (stop.objective_range, stop.kkt_tol, stop.kkt_rtol, stop.stationarity_tol,
                                         stop.stationarity_rtol, stop.change_tol, stop.rate_tol, stop.phase_tol,
                                         stop.material_tol, stop.grey_tol))
_active(stop) = true                     # a function of the user
_stage_rule(stop, schedule) = (stop === nothing || schedule === nothing || !_active(stop)) ? "" :
                              schedule.close_early ? " · every stage (close_early)" : " · last stage only"

_metric_name(m::Euclidean) = "Euclidean"
_constraint_label(problem, opt, native = 1:length(problem.constraints), tol = NaN) =
  join((string(n) * _bounds_label(c) * ", " * (is_linear(c.F) ? "linear" : "nonlinear") *
        (i in native ? (is_linear(c.F) ? "" : " (tol $(_g_or_e(constraint_tol(opt))))") * (length(native) < length(problem.constraints) ? ", native" : "") :
                       ", augmented Lagrangian (tol $(_g_or_e(tol)))")
        for (i, (n, c)) in enumerate(pairs(problem.constraints))), "; ")
_bounds_label(c) = (c.lo == -Inf && c.hi == 0) ? "" : c.lo == c.hi ? " = $(_sig(c.hi))" :
                   c.lo == -Inf ? " ≤ $(_sig(c.hi))" : c.hi == Inf ? " ≥ $(_sig(c.lo))" :
                   " in [$(_sig(c.lo)), $(_sig(c.hi))]"
_sig(x) = string(round(x; sigdigits = 4))
_g_or_e(x) = isfinite(x) ? @sprintf("%.0e", x) : "—"
metric_label(method::DensityMethod) = _metric_name(method.metric) * (method.default_metric ? " (default)" : "") *
                                      (method.optimizer isa OC ? " (OC: only for the stationarity measure)" : "")
_metric_name(m::LumpedMass) = "lumped mass"
_metric_name(m::LumpedMass{Nothing}) = "lumped mass of the design space"
_metric_name(m::AbstractVector) = "weights of the user"
_metric_name(m) = string(nameof(typeof(m)))
_metric_name(m::NamedTuple) = join(("$k: $(_metric_name(v))" for (k, v) in pairs(m)), ", ")

function _print_banner(p::_Printer, problem, method, maxiter, stop, on_failure, defaults, schedule, resume,
                       native = 1:length(problem.constraints), discretization = FixedMesh(); derivatives = nothing)
  p.level >= 1 || return
  opt = stepper(method)
  z = problem.z
  title = " HyperShape · $(method_label(method)) "
  W = textwidth(_header(p, ntuple(_ -> "", length(p.widths))))   # as wide as the table
  _styled(p, "━━" * title * "━"^max(3, W - 2 - textwidth(title)) * "\n", :cyan; bold = true)
  blocks = join(("$n ($(length(r))" * (b.zone === nothing ? "" : ", $(b.zone.ncells) frozen cells") * ")"
                 for (n, r, b) in zip(z.names, z.ranges, z.blocks)), ", ")
  nc = length(problem.constraints)
  lag = augmented_lagrangian(method)
  ml = metric_label(method)
  println(p.io, "  design variables $(length(z)): $blocks · constraint", nc > 1 ? "s" : "", ": ",
          nc == 0 ? "none" : _constraint_label(problem, opt, native, lag.constraint_tol), ml === nothing ? "" : " · metric: " * ml)
  println(p.io, "  maps: ", _maps_label(problem))
  println(p.io, "  scales: ", join(("$n $(_scale_label(F))" for (n, F) in _named_functionals(problem)), " · "))
  if length(native) < nc
    println(p.io, "  augmented Lagrangian: ", lag.update, (method isa DensityMethod && method.default_lagrangian) ? " (default)" : "",
            ", multipliers updated every iteration")
    opt isa OC && _styled(p, "  OC is heuristic for an augmented Lagrangian (an objective of mixed sign): SiMPL is the safe choice\n", :yellow)
  end
  if schedule !== nothing
    for (n, v) in zip(schedule.names, schedule.values)
      println(p.io, "  continuation $n: ", join((_g(x) for x in v), " → "), " (every $(schedule.every) iterations)")
    end
  end
  println(p.io, "  stop: ", _describe_stop(stop), defaults.stop ? " (default)" : "", _stage_rule(stop, schedule),
          " · maxiter $maxiter", resume === nothing ? "" : " · resumed at iteration $(resume.iteration)")
  println(p.io, "  on failure: reject step, shrink $(_g(on_failure.shrink)), at most $(on_failure.max_attempts) attempts",
          defaults.on_failure ? " (default)" : "")
  println(p.io, "  discretization: ", discretization_label(discretization),
          get(defaults, :discretization, false) ? " (default)" : "",
          problem.setup === nothing ? "" : " · problem from design_setup/physics_setup")
  for (line, color) in banner_lines(method, problem)
    _styled(p, "  " * line * "\n", color)
  end
  # the derivatives written by the user are checked only when the user asks (decision of Jesús, 2026-11-28)
  derivatives === nothing ? println(p.io, "  derivatives: not checked (check them with check_consistency(problem))") :
  derivatives ? println(p.io, "  derivatives: check_consistency passed") :
                _styled(p, "  derivatives: check_consistency did not pass\n", :yellow)
  _print_columns(p, schedule)
end

_g(x) = x == round(x) && abs(x) < 1e6 ? string(Int(x)) : @sprintf("%.3g", x)

_named_functionals(problem) = ((:objective, problem.objective), ((n, c.F) for (n, c) in pairs(problem.constraints))...)

# the chains of maps of the physical fields that the functionals read, grouped by their PhysicalFields
function _maps_label(problem)
  groups = Tuple{Any,Vector{Symbol}}[]
  for (n, F) in _named_functionals(problem)
    θ = physical_fields(F)
    i = findfirst(g -> g[1] === θ, groups)
    i === nothing ? push!(groups, (θ, [n])) : push!(groups[i][2], n)
  end
  text(θ) = θ isa PhysicalFields ? join(chain_labels(θ), "; ") : string(θ)
  length(groups) == 1 ? text(groups[1][1]) : join((join(g[2], ", ") * ": " * text(g[1]) for g in groups), " · ")
end

# 4 significant digits, an integer without decimals
_n4(x) = (r = round(x; sigdigits = 4); isinteger(r) && abs(r) < 1e6 ? string(Int(r)) : string(r))

# the scale of a functional and where it comes from
function _scale_label(F)
  s = get_scale(F)
  F isa Functional || return isfinite(s) ? _n4(s) : "of the functional"
  F.scale_mode === :initial && return isnan(s) ? ":initial (its first value)" : "$(_n4(s)) (:initial, set before this run)"
  F.scale_mode === :bound && return "$(_n4(s)) (:bound)"
  is_volume(F) && s == F.J.vmax && return "$(_n4(s)) (Vmax, default)"
  s == 1 ? "1 (not scaled)" : "$(_n4(s)) (given)"
end

# a value in the units of the user
_u(x) = isfinite(x) ? @sprintf("%.6g", x) : string(x)

# the value of constraint c in the units of its functional, from its scaled value g = (F - r)/s, with its bounds; a
# Volume as a volume and a fraction of its domain
function _unscaled_label(c, g)
  isfinite(g) || return "—"
  F = c.F
  raw = g * get_scale(F) + _reference(c)
  if is_volume(F) && c.lo == -Inf && c.hi == 0
    vmax = F.J.vmax
    V = raw + vmax
    Ω = sum(∫(1.0)F.J.dΩ)
    return "$(_u(V)) ≤ $(_u(vmax)) (fraction " * @sprintf("%.4f", V / Ω) * " ≤ $(_u(vmax / Ω)))"
  end
  _u(raw) * (c.lo == c.hi ? " (target $(_u(c.hi)))" : c.lo == -Inf ? " ≤ $(_u(c.hi))" : c.hi == Inf ? " ≥ $(_u(c.lo))" :
             " in [$(_u(c.lo)), $(_u(c.hi))]")
end

# the constraints at the last accepted design, in the units of the user, with their scaled violation
function _print_values(p::_Printer, problem, hist::OptHistory)
  (p.level >= 1 && hist.n >= 1 && !isempty(problem.constraints)) || return
  k = hist.n
  parts = String[]
  for (j, (n, c)) in enumerate(pairs(problem.constraints))
    v = hist.violation_values[j, k]
    push!(parts, "$n " * _unscaled_label(c, hist.constraint_values[j, k]) * ", scaled violation " *
                 (v == 0 ? "0" : @sprintf("%.2e", v)))
  end
  println(p.io, "  constraint", length(parts) > 1 ? "s" : "", " at the last design: ", join(parts, " · "))
end

_print_columns(p::_Printer, schedule) = (p.level >= 2 && (p.header = true); nothing)

function _flush_columns(p::_Printer, names)
  p.header || return
  p.header = false
  p.legend && (p.legend = false; _print_legend(p))
  _rule(p)
  _styled(p, _header(p, names) * "\n"; bold = true)
  _rule(p)
end

function _print_row(p::_Printer, hist::OptHistory)
  p.level >= 2 || return nothing
  _flush_columns(p, hist.continuation_names)
  k = hist.n
  t = time()
  dt = t - p.tlast
  p.tlast = t
  f = hist.objective[k]
  fp = k > 1 ? hist.objective[k-1] : NaN
  df = fp != 0 ? (f - fp) / abs(fp) : NaN
  if p.multi
    g = maximum(view(hist.violation_values, :, k))
    μ = maximum(x -> isfinite(x) ? abs(x) : -Inf, view(hist.multiplier_values, :, k))
  else
    g = size(hist.constraint_values, 1) == 0 ? NaN : hist.constraint_values[1, k]
    μ = size(hist.multiplier_values, 1) == 0 ? NaN : hist.multiplier_values[1, k]
  end
  print(p.io, "  ", _pad(string(hist.iteration[k]), p.itw), " ", @sprintf("%13.6e", f), " ",
        _pad(isfinite(df) ? @sprintf("%+.1e", df) : "—", 8))
  if !isempty(p.cname)
    # red: a constraint violated beyond its tolerance (its violation, so a lower bound that holds is not red)
    bad = isempty(p.tols) ? g > p.red :
          any(j -> hist.violation_values[j, k] > p.tols[j], eachindex(p.tols))
    print(p.io, " ")
    isfinite(g) ? _styled(p, _pad(@sprintf("%.2e", g), _cw(p)), bad ? :red : :normal) : print(p.io, _pad("—", _cw(p)))
  end
  p.kkt && print(p.io, " ", _e(hist.kkt[k], 8))
  p.stat && print(p.io, " ", _e(hist.stationarity[k], 8))
  print(p.io, " ", _e(hist.change[k], 8), " ", _e(hist.step[k], 8))
  isempty(p.cname) || print(p.io, " ", _e(μ, p.λw))
  for j in axes(hist.continuation_values, 1)
    print(p.io, " ", _pad(_g(hist.continuation_values[j, k]), p.widths[j]))
  end
  for (j, n) in enumerate(p.monitors)
    v = hist.monitor_values[j, k]
    print(p.io, " ", _pad(isfinite(v) ? @sprintf("%.4g", v) : "—", _mwidth(n)))
  end
  if _nsolves(p) > 0
    c = (hist.forward[k], hist.adjoint[k], hist.filter[k])
    l = String[string(c[i]) for i in 1:3 if p.solves[i]]
    p.step && push!(l, string(hist.step_solves[k]))
    print(p.io, " ", _pad(join(l, "/"), _sw(p)))
  end
  print(p.io, " ", _pad(@sprintf("%.3f", dt), 6))
  hist.attempts[k] > 1 && _styled(p, "  ($(hist.attempts[k]) attempts)", :yellow)
  println(p.io)
  nothing
end

function _print_event(p::_Printer, msg, color)
  p.level >= 1 || return
  _styled(p, "        " * msg * "\n", color)
end

function _print_jump(p::_Printer, schedule, stage)
  p.level >= 1 || return
  vals = join(("$n = $(_g(v[stage]))" for (n, v) in zip(schedule.names, schedule.values)), ", ")
  _print_event(p, "→ $vals (stage $stage of $(schedule.nstages))", :cyan)
  _print_columns(p, schedule)
end

const _STOP_TEXT = Dict(:change_tol => "change of z below the tolerance",
                        :rate_tol => "rate of change of z (change/step) below the tolerance",
                        :phase_tol => "fraction of the domain that changes phase below the tolerance over the window",
                        :material_tol => "change of the material below the tolerance over the window",
                        :grey_tol => "measure of grey of the design below the tolerance",
                        :all => "all the stopping criteria met", :kkt_tol => "optimality measure below the tolerance",
                        :kkt_rtol => "optimality measure below the tolerance relative to the first iteration",
                        :stationarity_tol => "stationarity measure below the tolerance",
                        :stationarity_rtol => "stationarity measure below the tolerance relative to the first iteration",
                        :objective_range => "relative range of the objective below the tolerance over the window",
                        :custom => "criterion of the user met")

function _print_end(p::_Printer, status, reason, k, f, monitors = NamedTuple(); suspicious = false, objective = nothing)
  p.level >= 1 || return
  p.level >= 2 && (p.header = false; _rule(p))
  if status === :converged
    suspicious ? _styled(p, "  ⚠ ", :yellow; bold = true) : _styled(p, "  ✓ ", :green; bold = true)
    print(p.io, "converged: ", get(_STOP_TEXT, reason, string(reason)), " after $k iterations, objective ",
          @sprintf("%.6e", f))
  elseif status === :maxiter
    _styled(p, "  ⚠ ", :yellow; bold = true)
    print(p.io, "maximum number of iterations ($k), objective ", @sprintf("%.6e", f))
  else
    _styled(p, "  ⚠ ", :yellow; bold = true)
    print(p.io, "stalled: no acceptable step after $k iterations, objective ", @sprintf("%.6e", f))
  end
  objective === nothing || print(p.io, _unscaled_objective(objective, f))
  for (n, v) in pairs(monitors)
    isfinite(v) && print(p.io, ", $n ", @sprintf("%.4g", v))
  end
  println(p.io)
end

# the objective in the units of the user, after its scaled value f: " (2.163363e+02 unscaled)"; the scale itself when
# it was taken as the first value (the banner could not show it)
function _unscaled_objective(F, f)
  s = get_scale(F)
  (isfinite(f) && isfinite(s) && s != 1) || return ""
  " (" * @sprintf("%.6e", f * s) * " unscaled" *
    (F isa Functional && F.scale_mode === :initial ? ", scale :initial $(_n4(s))" : "") * ")"
end

function _print_failure(p::_Printer, msg, k)
  p.level >= 1 || return
  p.level >= 2 && (p.header = false; _rule(p))
  _styled(p, "  ✗ ", :red; bold = true)
  println(p.io, "failed after $k accepted iterations: ", msg)
end

# solves: (forward, adjoint, filter, step) solved in this call, the setup and the final synchronisation included (the
# step only when it counts its solves); `note`: a line of the step (ReactionDiffusion: its factorisations)
function _print_summary(p::_Printer, solves, iterations, events = 0, note = "")
  p.level >= 1 || return
  t = time() - p.t0
  println(p.io, @sprintf("  solves: forward %d, adjoint %d, filter %d", solves[1], solves[2], solves[3]),
          p.step ? @sprintf(", step %d", solves[4]) : "", @sprintf(" · time %.2f s (%.3f s per iteration)", t, t / max(iterations, 1)),
          events == 0 ? "" : " · $events rebuild event" * (events == 1 ? "" : "s"))
  isempty(note) || println(p.io, note)
end

# the parameters of OC and SiMPL, with "(default)" or the names of those given
function banner_lines(m::DensityMethod, problem)
  o = m.optimizer
  o isa Union{OC,SiMPL} || return Tuple{String,Symbol}[]
  [(_optimizer_line(o), :normal)]
end

function _given_label(o, d, fields)
  given = [string(f) for f in fields if getfield(o, f) != getfield(d, f)]
  isempty(given) ? " (default)" : " (given: " * join(given, ", ") * ")"
end

_optimizer_line(o::OC) =
  "OC: move $(_g(o.move)) · " *
  (o.adapt === nothing ? "fixed (top88)" : "adaptive per entry ×$(_g(o.adapt[1]))/×$(_g(o.adapt[2])), floor $(_g(o.move_min))") *
  " · damping $(_g(o.damping)) · bisection tol $(_g_or_e(o.bisection_tol)), ≤ $(o.max_bisections) · ≤ $(o.max_corrections) " *
  "corrections of a nonlinear constraint" *
  _given_label(o, OC(), (:move, :adapt, (o.adapt === nothing ? () : (:move_min,))..., :damping, :bisection_tol,
                         :max_bisections, :max_corrections))

_optimizer_line(o::SiMPL) =
  "SiMPL: $(o.linesearch) line search, c1 $(_g_or_e(o.c1)), ≤ $(o.max_backtracks) halvings · growth ≤ ×$(_g(o.max_growth)) · " *
  "root tol $(_g_or_e(o.root_tol)), ≤ $(o.max_root_iterations) · ≤ $(o.max_corrections) corrections of a nonlinear constraint" *
  _given_label(o, SiMPL(), (:linesearch, :c1, :max_backtracks, :max_growth, :root_tol, :max_root_iterations, :max_corrections))
