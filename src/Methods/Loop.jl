# The common optimisation loop: continuation, step rejection, stopping, history, checkpoint.

"""
    RejectStep(; shrink = 0.5, max_attempts = 5)

What to do when the forward problem does not converge at the design proposed by the optimiser: go back to the
previous design, call `shrink!` on the optimiser with `shrink` (`0 < shrink < 1`: OC multiplies its move limit) and
try again, at most `max_attempts` attempts per iteration; then throw [`OptimizationFailure`](@ref). `RejectStep()` is the
default of [`solve!`](@ref) (with the defaults, the step can go down to 1/16 of the first one).

Optimisers that evaluate their trials (SiMPL) handle failures inside their line search, so for them this only
applies if a step is accepted at a design that cannot be evaluated again.
"""
struct RejectStep
  shrink::Float64
  max_attempts::Int
  function RejectStep(shrink::Real, max_attempts::Integer)
    0 < shrink < 1 || throw(ArgumentError("RejectStep: shrink must be in (0, 1)"))
    max_attempts >= 1 || throw(ArgumentError("RejectStep: max_attempts must be at least 1"))
    new(Float64(shrink), Int(max_attempts))
  end
end

RejectStep(; shrink = 0.5, max_attempts = 5) = RejectStep(shrink, max_attempts)

"""
    StopCriteria(; objective_range = nothing, window = 10, kkt_tol = nothing, kkt_rtol = nothing,
                 stationarity_tol = nothing, stationarity_rtol = nothing, change_tol = nothing, rate_tol = nothing,
                 phase_tol = nothing, phase_window = 5, material_tol = nothing, material_window = 5, combine = :any,
                 grey_tol = nothing, objective_atol = nothing)

Convergence criteria; each one is off unless given, and the first one met stops the optimisation (the reason in
[`OptResult`](@ref) is the name of the keyword). With a [`Continuation`](@ref) they only act in the last stage, unless
it was built with `close_early = true` (then a criterion met in an earlier stage ends that stage).

- `objective_range`: range of the objective over the last `window` iterations of the current stage, `(max - min)`,
  relative to the largest `|f|` in the window, below this value: `max - min <= objective_range * maximum(abs, window)`
  (no division: a window of zeros meets it). A range, not the difference between the ends of the window, so an
  oscillation does not pass for convergence. The reference is the window alone, not the first objective of the run:
  a run whose first objective is much larger than the final one (a seed with holes over the supports) is not stopped
  early. An objective that tends to zero may never meet a relative range: give `objective_atol` too.
- `objective_atol`: only together with `objective_range`: the criterion is also met when the range of the window is
  below this absolute value (units of the scaled objective; positive and finite), for objectives that tend to zero.
  Off by default. A run that ends at `maxiter` with the objective range not met says so.
- `kkt_tol`: optimality measure of the optimiser below this value (absolute: units of the scaled objective).
  `kkt_rtol`: the same, relative to the one of the first iteration of the run (off if that one is not a positive
  number). Only with optimisers that compute it (SiMPL; with OC `solve!` throws before the first iteration).
- `stationarity_tol`: the stationarity measure of the paper of SiMPL, `S = ‖z − P(z − g)‖_M`
  ([`stationarity!`](@ref HyperShape.Optimizers.stationarity!), computed by OC and SiMPL at the design before the step,
  so the run stops one iteration after it is met), below this value (absolute: it depends on `scale` and on the
  metric; with `Euclidean()` it depends on the mesh, use `LumpedMass()`). `stationarity_rtol`: relative to the first
  finite value of the run. With a nonlinear constraint the projection uses the constraint linearised at `z`. OC
  computes it with the metric of [`DensityMethod`](@ref) (its step does not use it): give `LumpedMass()` for a value
  independent of the mesh, comparable with SiMPL.
- `change_tol`: `maximum(abs, Δz)` of the step below this value. With a tanh projection it is rarely reached.
- `rate_tol`: the rate of change, `maximum(abs, Δz)` divided by the `step` of the step (the pseudo-time step `Δt` of
  [`ReactionDiffusion`](@ref), the one of the accepted step), below this value: a step shrunk after a rejection does
  not meet it by being short (measured: the iteration at which it stops still depends on `Δt`).
- `phase_tol`: the fraction of the design domain that changes phase in an iteration below this value in each of the
  last `phase_window` iterations (default 5) of the run: the lumped mass of the nodes where the level set changes
  sign, over `|D|` (`phase_change` of the method). Only for a method whose design goes through an interface map
  (`ReactionDiffusion` with `Step()` or `Ersatz()`); `solve!` throws otherwise. The windows of `phase_tol` and
  `material_tol` are saved in the checkpoint: a resumed run stops where the uninterrupted one does.
- `material_tol`: the material changed in an iteration, `M_k = ∫|χ_k − χ_{k−1}| dΩ / ∫χ_k dΩ` (`material_change` of
  the method: `χ` is the physical field read by the `Volume` constraint, cell by cell), below this value in each of
  the last `material_window` iterations (default 5) with the constraints met (the window starts again whenever a
  constraint is violated: it does not count the descent of the volume). For `ReactionDiffusion` (the step computes
  `M_k` from the nodal values, without solves or allocations, when the `Volume` integrates over the design domain
  through `Identity()`, `Step()` or `Ersatz()`); given without such a meter `solve!` throws, while the default stop of
  `ReactionDiffusion` drops it (an event and a line of the banner say so). A run that ends at `maxiter` with the
  material still changing says so.
- `grey_tol`: the measure of grey of the design below this value, `M_nd = Σᵢ mᵢ 4φ̂ᵢ(1 − φ̂ᵢ) / |D|` (`φ̂` the design
  scaled to `[0, 1]` by its bounds, `mᵢ` the lumped mass of the free values; nodal, without allocations; Kim et al.
  2020). For `ReactionDiffusion` (`grey_measure` of the method); with other methods `solve!` throws before the first
  iteration (for a physical density use the monitor [`Grey`](@ref)).
- `combine`: `:any` (default) stops when the first criterion given is met; `:all` when all of them are met in the
  same iteration, and then the window of `objective_range` also counts only iterations with the constraints met
  (the reason is `:all`). The default of `ReactionDiffusion` is
  `StopCriteria(material_tol = 2e-3, objective_range = 1e-3, combine = :all)`.

The tolerances are not checked at the first iteration of a stage (after a continuation jump the first step restores
feasibility and its measures say little); `objective_range` needs `window` iterations of the stage. A window given
without its criterion (`window` without `objective_range`, `phase_window` without `phase_tol`, `material_window` without
`material_tol`) is an error: it would have no effect.
"""
struct StopCriteria
  objective_range::Union{Nothing,Float64}
  window::Int
  kkt_tol::Union{Nothing,Float64}
  kkt_rtol::Union{Nothing,Float64}
  stationarity_tol::Union{Nothing,Float64}
  stationarity_rtol::Union{Nothing,Float64}
  change_tol::Union{Nothing,Float64}
  rate_tol::Union{Nothing,Float64}
  phase_tol::Union{Nothing,Float64}
  phase_window::Int
  material_tol::Union{Nothing,Float64}
  material_window::Int
  combine::Symbol
  grey_tol::Union{Nothing,Float64}
  objective_atol::Union{Nothing,Float64}
  function StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol,
                        rate_tol, phase_tol, phase_window, material_tol, material_window, combine, grey_tol, objective_atol)
    for (k, v) in ((:objective_range, objective_range), (:kkt_tol, kkt_tol), (:kkt_rtol, kkt_rtol),
                   (:stationarity_tol, stationarity_tol), (:stationarity_rtol, stationarity_rtol), (:change_tol, change_tol),
                   (:rate_tol, rate_tol), (:phase_tol, phase_tol), (:material_tol, material_tol), (:grey_tol, grey_tol),
                   (:objective_atol, objective_atol))
      v === nothing || v > 0 || throw(ArgumentError("StopCriteria: $k must be positive"))
    end
    objective_atol === nothing || isfinite(objective_atol) ||
      throw(ArgumentError("StopCriteria: objective_atol must be finite"))
    objective_atol === nothing || objective_range !== nothing ||
      throw(ArgumentError("StopCriteria: objective_atol only acts together with objective_range"))
    window >= 2 || throw(ArgumentError("StopCriteria: window must be at least 2"))
    phase_window >= 1 || throw(ArgumentError("StopCriteria: phase_window must be at least 1"))
    material_window >= 1 || throw(ArgumentError("StopCriteria: material_window must be at least 1"))
    combine in (:any, :all) || throw(ArgumentError("StopCriteria: combine must be :any or :all"))
    f(v) = v === nothing ? nothing : Float64(v)
    new(f(objective_range), Int(window), f(kkt_tol), f(kkt_rtol), f(stationarity_tol), f(stationarity_rtol), f(change_tol),
        f(rate_tol), f(phase_tol), Int(phase_window), f(material_tol), Int(material_window), combine, f(grey_tol),
        f(objective_atol))
  end
end

# the positional form of the fourteen criteria of before (without objective_atol)
StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol, rate_tol,
             phase_tol, phase_window, material_tol, material_window, combine, grey_tol) =
  StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol, rate_tol,
               phase_tol, phase_window, material_tol, material_window, combine, grey_tol, nothing)

# the positional form of the thirteen criteria of before (without grey_tol)
StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol, rate_tol,
             phase_tol, phase_window, material_tol, material_window, combine) =
  StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol, rate_tol,
               phase_tol, phase_window, material_tol, material_window, combine, nothing)

# the positional form of the seven criteria of before
StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol) =
  StopCriteria(objective_range, window, kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol, nothing, nothing, 5,
               nothing, 5, :any)

function StopCriteria(; objective_range = nothing, window = nothing, kkt_tol = nothing, kkt_rtol = nothing,
                      stationarity_tol = nothing, stationarity_rtol = nothing, change_tol = nothing, rate_tol = nothing,
                      phase_tol = nothing, phase_window = nothing, material_tol = nothing, material_window = nothing,
                      combine = :any, grey_tol = nothing, objective_atol = nothing)
  # a window without its criterion has no effect
  for (w, wv, c, cv) in ((:window, window, :objective_range, objective_range), (:phase_window, phase_window, :phase_tol, phase_tol),
                         (:material_window, material_window, :material_tol, material_tol))
    wv === nothing || cv !== nothing ||
      throw(ArgumentError("StopCriteria: $w only acts together with $c (it is the window of that criterion): give $c, or leave $w out"))
  end
  StopCriteria(objective_range, something(window, 10), kkt_tol, kkt_rtol, stationarity_tol, stationarity_rtol, change_tol,
               rate_tol, phase_tol, something(phase_window, 5), material_tol, something(material_window, 5), combine,
               grey_tol, objective_atol)
end

"""
    material_change(opt::Optimizer, state) -> Float64

The material changed in the last accepted step, `∫|χ_k − χ_{k−1}| / ∫χ_k` (see `StopCriteria(material_tol)`);
`NaN` (the default) when the step does not compute it.
"""
material_change(::Optimizer, state) = NaN
material_available(::Optimizer, state) = false

# the measure of grey of the design of the step (see `StopCriteria(grey_tol)`); NaN when the step does not compute it
grey_measure(::Optimizer, state) = NaN

# events of the step after each accepted iteration `k` (with `met` the constraints met and `f` the objective): nothing
# or a vector of (message, color); a step may change its own state here (ReactionDiffusion with DoubleWell settles)
iteration_events!(::Optimizer, state, k, maxiter, met, f) = nothing

# a note of the step when the run ends at maxiter with a stop criterion: nothing or (reason, message), the reason for
# `OptResult.reason` and the message for a warning after the others (ReactionDiffusion: `:limit_cycle`)
maxiter_note(::Optimizer, state) = nothing

# events of the step once its state is set up (after init and, for a resumed run, its memory restored): nothing or a
# vector of (message, color) (ReactionDiffusion with DoubleWell gives its substeps and Δt, which need the matrices);
# `first` is false at the segments after a rebuild of the discretisation, where the loop prints only the messages that
# differ from those of the previous segment (a rebuild on the same mesh repeats none)
setup_events(::Optimizer, state, first::Bool) = nothing

# whether the default stop may end the run at the accepted iteration `k` (ReactionDiffusion with DoubleWell holds it
# until the iteration after the settling); a stop given to solve! is not held
stop_allowed(::Optimizer, state, k) = true

# the default stop without the change of the material (no meter): the constraints and the objective range
_without_material(s::StopCriteria) =
  StopCriteria(s.objective_range, s.window, s.kkt_tol, s.kkt_rtol, s.stationarity_tol, s.stationarity_rtol, s.change_tol,
               s.rate_tol, s.phase_tol, s.phase_window, nothing, s.material_window, s.combine, s.grey_tol, s.objective_atol)

"""
    phase_change(opt::Optimizer, state) -> Float64

The fraction of the design domain whose phase changed in the last step (see `StopCriteria(phase_tol)`); `NaN` (the
default) when the step has no phases (a density).
"""
phase_change(::Optimizer, state) = NaN

"""
    step_solves(opt::Optimizer, state) -> Union{Nothing,Int}

Linear solves done so far by the step itself, with its own operator (not those of the state, the adjoint or the
filter), counted from `init`; `nothing` (the default) for a step that has none. The loop records the difference over
each iteration in `history.step_solves` (rejected attempts and `shrink!` included) and, when it is not `nothing`, shows
it in the table (the counter `s` of the column of solves) and in the summary (`step`). [`ReactionDiffusion`](@ref): the solves with its diffusion
operator (one per step, one per implicit substep of a [`DoubleWell`](@ref), none with `scheme = :explicit`, and the
unit response `φ̌` of the exact volume when it is solved at a factorisation inside an iteration). What `init` solves
(the `φ̌` of the start, of a resume and of each rebuild) is in no row: only the summary counts it. A step of the user
defines it on its own types:
`HyperShape.step_solves(::MyStep, s::MyState) = s.nsolves`.
"""
step_solves(::Optimizer, state) = nothing

# the count of the step as an Int (0 for a step that has none)
_step_count(opt, state) = (n = step_solves(opt, state); n === nothing ? 0 : Int(n))

"""
    default_stop(optimizer) -> Union{StopCriteria,Nothing}

Stopping criteria of [`solve!`](@ref) when `stop` is not given: `StopCriteria(objective_range = 1e-3)` (range of
the objective below 0.1 % over the last 10 iterations of the last stage), for OC and SiMPL. With a projection,
`kkt_tol` and `change_tol` are rarely reached; the objective settles. [`ReactionDiffusion`](@ref):
`StopCriteria(material_tol = 2e-3, objective_range = 1e-3, combine = :all)`, with `material_tol = 1e-2` when the
reaction is a [`DoubleWell`](@ref).
"""
default_stop(::Optimizer) = StopCriteria(objective_range = 1e-3)

# `stop` and `on_failure` not given (`stop = nothing` means maxiter only; `on_failure` must be a RejectStep)
struct _DefaultStop end
struct _DefaultFailure end

const HISTORY_COLUMNS = (:iteration, :objective, :kkt, :stationarity, :change, :step, :attempts, :forward, :adjoint,
                         :filter, :step_solves)
# the base columns of a history written with checkpoint format version 3 (before step_solves)
const _HISTORY_COLUMNS_V3 = HISTORY_COLUMNS[1:10]

"""
    Continuation(; every, close_early = false, name = object => values, …)

Continuation of parameters in stages: `Continuation(β = proj => [1, 2, 4, 8, 16, 32]; every = 40)` (with `proj` a `TanhProjection`) uses `β = 1` in the
first stage, `2` in the second, and so on. A stage ends after `every` iterations, or when the optimiser finds no
acceptable step; with `close_early = true`, also when the [`StopCriteria`](@ref) are met (by default they only act in
the last stage: early stages can look converged on a grey plateau before the topology forms). The optimisation can
only stop in the last stage. At each jump the memory of the
optimiser is forgotten (`reset!`), which costs one more forward solve. All value lists have the same length (the
number of stages). Supported objects: [`Parameter`](@ref) (any number of the user: the penalty of the interpolation,
a load factor), [`TanhProjection`](@ref) (β, through `set_beta!`) and `OC` (its move limit, through
`set_move!`: `Continuation(β = proj => [1, 2, 4, 8, 16], move = oc => [0.2, 0.2, 0.1, 0.05, 0.025]; every = 50)`, the
same `oc` given to `DensityMethod`).
"""
struct Continuation{N,O<:Tuple,V<:Tuple}
  names::NTuple{N,Symbol}
  objects::O
  values::V
  every::Int
  nstages::Int
  close_early::Bool
end

function Continuation(; every::Integer, close_early::Bool = false, kwargs...)
  isempty(kwargs) && throw(ArgumentError("Continuation: give at least one parameter, for example β = proj => [1, 2, 4]"))
  every >= 1 || throw(ArgumentError("Continuation: every must be at least 1"))
  names = Tuple(keys(kwargs))
  pairs_ = Tuple(values(kwargs))
  all(p -> p isa Pair, pairs_) || throw(ArgumentError("Continuation: each parameter is object => values"))
  objects = Tuple(p.first for p in pairs_)
  vals = Tuple(Float64.(collect(p.second)) for p in pairs_)
  for o in objects
    applicable(_set_parameter!, o, 1.0) || throw(ArgumentError("Continuation: cannot continue a parameter of $(typeof(o))"))
  end
  for n in names
    n in HISTORY_COLUMNS && throw(ArgumentError("Continuation: $n is the name of a history column; choose another name"))
  end
  allunique(objectid.(objects)) || throw(ArgumentError("Continuation: the same object is continued under two names"))
  for (o, v) in zip(objects, vals), x in v
    _valid_parameter(o, x) || throw(ArgumentError("Continuation: value $x not valid for $(typeof(o))"))
  end
  n = length(first(vals))
  n >= 1 && all(v -> length(v) == n, vals) ||
    throw(ArgumentError("Continuation: every parameter needs the same number of values (stages)"))
  Continuation(names, objects, vals, Int(every), n, close_early)
end

_set_parameter!(h::TanhProjection, v) = set_beta!(h, v)
_valid_parameter(h::TanhProjection, v) = isfinite(v) && v > 0
_set_parameter!(o::OC, v) = set_move!(o, v)
_set_parameter!(p::Parameter, v) = (p[] = v; p)
_valid_parameter(p::Parameter, v) = isfinite(v)
_valid_parameter(o::OC, v) = _valid_move(o, v)

Base.show(io::IO, c::Continuation) =
  print(io, "Continuation(", join(c.names, ", "), "; ", c.nstages, " stages, every ", c.every, ")")

function _apply_stage!(c::Continuation, s, buf)
  foreach((o, v) -> _set_parameter!(o, v[s]), c.objects, c.values)
  for (j, v) in enumerate(c.values)
    buf[j] = v[s]
  end
  NamedTuple{c.names}(Tuple(v[s] for v in c.values))
end

"""
    Checkpoint(; filepath, every)

Writes the state of the optimisation to the folder `filepath` every `every` accepted iterations, and also when the
optimisation stops or fails: `checkpoint.toml` (format version 4, with the column `step_solves` in the history;
[`load_checkpoint`](@ref) also reads version 3: iteration, continuation stage, scales of the
functionals by name, who treats each constraint and the multipliers and penalties of the augmented Lagrangian by
name, the offsets of the linear constraints, the method and the optimiser, sizes and the names of the other files;
the discretisation and its number of rebuilds), `z_<iteration>.bin` (the design, raw `Float64`), `history_<iteration>.csv`
and, for optimisers that save one, `memory_<iteration>.bin` (see [`memory`](@ref HyperShape.Optimizers.memory): its numbers and then its vectors, raw
`Float64`). These are the fields of an [`OptState`](@ref).
The data files are written first and `checkpoint.toml` last, under a temporary name and then renamed, so they always
belong to the same iteration; older files are then deleted. Resume with `solve!(…; resume = filepath)` (or the
result of [`load_checkpoint`](@ref)).
"""
struct Checkpoint
  filepath::String
  every::Int
  function Checkpoint(filepath::AbstractString, every::Integer)
    every >= 1 || throw(ArgumentError("Checkpoint: every must be at least 1"))
    new(String(filepath), Int(every))
  end
end

Checkpoint(; filepath::AbstractString, every::Integer) = Checkpoint(filepath, every)
Base.show(io::IO, c::Checkpoint) = print(io, "Checkpoint(filepath = ", repr(c.filepath), ", every = ", c.every, ")")

"""
    Grey(θ::PhysicalFields, dΩ; field = nothing)

Monitor of the measure of grey of a physical density, `M_nd = 4/|Ω| ∫ ρ (1 - ρ) dΩ` (Sigmund 2007): 0 for a 0/1
design, 1 for a uniform 0.5. Pass it to `solve!(…; monitors = (grey = Grey(θ, dΩ),))` to add it to the history, the
table and the closing line; it is not a stopping criterion. `field` is mandatory when θ has several fields. Costs one integral per
iteration (about 90 kB of memory, independent of the mesh).
"""
struct Grey{T,M}
  θ::T
  field::Symbol
  measure::M
  volume::Float64
end

Grey(θ::PhysicalFields, dΩ::DesignMeasures; kwargs...) = Grey(θ, dΩ.domain; kwargs...)
Grey(θ; kwargs...) = throw(ArgumentError("Grey: give the measure of the domain, Grey(θ, dΩ)"))

function Grey(θ::PhysicalFields, dΩ; field = nothing)
  names = propertynames(θ)
  f = field === nothing ?
      (length(names) == 1 ? names[1] : throw(ArgumentError("Grey: several fields ($(join(names, ", "))); give field = …"))) :
      field
  f in names || throw(ArgumentError("Grey: no field named $f"))
  Grey(θ, f, dΩ, Float64(sum(∫(1.0)dΩ)))
end

grey_value(g::Grey) = (ρ = getproperty(g.θ, g.field); 4 * sum(∫(ρ * (1 - ρ))g.measure) / g.volume)

"""
    monitor_value(m) -> Real

Value of a monitor of [`solve!`](@ref) (`monitors = (name = m, …)`) at the accepted design, called once per accepted
iteration after the forward solve (the closing line shows the last value recorded). It must return a real number; an
exception ends the optimisation as an [`OptimizationFailure`](@ref) with the history and the checkpoint written.
Defined for [`Grey`](@ref).
"""
monitor_value(g::Grey) = grey_value(g)

Base.show(io::IO, g::Grey) = print(io, "Grey(", g.field, ")")

function _monitor(n, m)
  v = monitor_value(m)
  v isa Real || throw(ArgumentError("monitor $n returned a $(typeof(v)), not a number"))
  Float64(v)
end

_last_monitors(hist, monitors) =
  NamedTuple{keys(monitors)}(Tuple(hist.n == 0 ? NaN : hist.monitor_values[j, hist.n] for j in 1:length(monitors)))

"""
    OptHistory

History of an optimisation, one entry per accepted iteration (vectors): `iteration`, `objective` (scaled value at
the accepted design), `kkt` (optimality measure, `NaN` if the optimiser does not compute it), `stationarity`
(stationarity measure of the design before the step, see [`StopCriteria`](@ref); `NaN` if the optimiser does not
compute it), `change` (`maximum(abs, Δz)`), `step` (step size or move limit, the mean over the entries with adaptive
limits), `attempts`, `forward`, `adjoint`, `filter` (solves in the iteration), `step_solves` (linear solves of the
method's own step in the iteration, see [`step_solves`](@ref HyperShape.Methods.step_solves): for [`ReactionDiffusion`](@ref)
the solves with its diffusion operator, one per step or one per implicit substep of a [`DoubleWell`](@ref); `0` for a
method that has none, such as [`DensityMethod`](@ref); like `forward`, it includes the rejected attempts of the
iteration; the solves of `init`, at the start, a resume or a rebuild, are only in the summary of `solve!`);
`constraints`, `violations`,
`multipliers` and `penalties` (named tuples of vectors, one per constraint of the [`Optimization`](@ref): scaled value
and violation at the accepted design, multiplier, and penalty of the augmented Lagrangian; the multiplier of a
constraint the optimiser treats is the one it reports and its penalty is `NaN`, the multiplier of one in the augmented
Lagrangian is its `λ` before the update at the end of the iteration), `monitors` (named tuple of vectors, one per monitor of `solve!`) and
`continuation` (named tuple of vectors, one per continued parameter: its value at each iteration).
"""
mutable struct OptHistory
  n::Int
  iteration::Vector{Int}
  objective::Vector{Float64}
  kkt::Vector{Float64}
  stationarity::Vector{Float64}
  change::Vector{Float64}
  step::Vector{Float64}
  attempts::Vector{Int}
  forward::Vector{Int}
  adjoint::Vector{Int}
  filter::Vector{Int}
  step_solves::Vector{Int}
  constraint_names::Vector{Symbol}
  constraint_values::Matrix{Float64}    # one row per constraint
  multiplier_values::Matrix{Float64}
  violation_values::Matrix{Float64}
  penalty_values::Matrix{Float64}
  monitor_names::Vector{Symbol}
  monitor_values::Matrix{Float64}       # one row per monitor
  continuation_names::Vector{Symbol}    # continued parameters
  continuation_values::Matrix{Float64}  # one row per continued parameter
end

function OptHistory(cap::Integer, names = (); constraints = (), monitors = ())
  f() = fill(NaN, cap)
  i() = zeros(Int, cap)
  m(k) = fill(NaN, length(k), cap)
  OptHistory(0, i(), f(), f(), f(), f(), f(), i(), i(), i(), i(), i(), collect(Symbol, constraints), m(constraints),
             m(constraints), m(constraints), m(constraints), collect(Symbol, monitors), m(monitors), collect(Symbol, names),
             m(names))
end

Base.length(h::OptHistory) = h.n

_rows(names, M, n) = NamedTuple{Tuple(names)}(Tuple(M[j, 1:n] for j in eachindex(names)))

function Base.getproperty(h::OptHistory, s::Symbol)
  s === :constraints && return _rows(getfield(h, :constraint_names), getfield(h, :constraint_values), getfield(h, :n))
  s === :multipliers && return _rows(getfield(h, :constraint_names), getfield(h, :multiplier_values), getfield(h, :n))
  s === :violations && return _rows(getfield(h, :constraint_names), getfield(h, :violation_values), getfield(h, :n))
  s === :penalties && return _rows(getfield(h, :constraint_names), getfield(h, :penalty_values), getfield(h, :n))
  s === :monitors && return _rows(getfield(h, :monitor_names), getfield(h, :monitor_values), getfield(h, :n))
  s === :continuation && return _rows(getfield(h, :continuation_names), getfield(h, :continuation_values), getfield(h, :n))
  getfield(h, s)
end
Base.propertynames(h::OptHistory) =
  (HISTORY_COLUMNS..., :constraints, :violations, :multipliers, :penalties, :monitors, :continuation)

Base.show(io::IO, h::OptHistory) =
  print(io, "OptHistory(", h.n, " iterations; constraints: ", join(h.constraint_names, ", "), "; monitors: ",
        join(h.monitor_names, ", "), ")")

# row = (iteration, objective, kkt, stationarity, change, step, attempts, forward, adjoint, filter); cons, mults, mons
# and cont: one value per constraint, constraint, monitor and continued parameter; viols and pens: one per constraint
# (empty: NaN); nstep: the solves of the step in the iteration (history.step_solves)
function _record!(h::OptHistory, row, cons, mults, mons, cont, viols = (), pens = (), nstep::Int = 0)
  k = h.n += 1
  h.iteration[k], h.objective[k], h.kkt[k], h.stationarity[k], h.change[k], h.step[k], h.attempts[k], h.forward[k],
    h.adjoint[k], h.filter[k] = row
  h.step_solves[k] = nstep
  for (j, v) in enumerate(cons)
    h.constraint_values[j, k] = v
  end
  for (j, v) in enumerate(mults)
    h.multiplier_values[j, k] = v
  end
  for (j, v) in enumerate(viols)
    h.violation_values[j, k] = v
  end
  for (j, v) in enumerate(pens)
    h.penalty_values[j, k] = v
  end
  for (j, v) in enumerate(mons)
    h.monitor_values[j, k] = v
  end
  for (j, v) in enumerate(cont)
    h.continuation_values[j, k] = v
  end
  h
end

# a copy of the first h.n iterations (the capacity is not copied)
function _history_copy(h::OptHistory)
  n = h.n
  OptHistory((f === :n ? n : f in HISTORY_COLUMNS ? getfield(h, f)[1:n] :
              getfield(h, f) isa Matrix ? getfield(h, f)[:, 1:n] : copy(getfield(h, f)) for f in fieldnames(OptHistory))...)
end

function _trim!(h::OptHistory)
  n = h.n
  for f in HISTORY_COLUMNS
    resize!(getfield(h, f), n)
  end
  h.constraint_values = h.constraint_values[:, 1:n]
  h.multiplier_values = h.multiplier_values[:, 1:n]
  h.violation_values = h.violation_values[:, 1:n]
  h.penalty_values = h.penalty_values[:, 1:n]
  h.monitor_values = h.monitor_values[:, 1:n]
  h.continuation_values = h.continuation_values[:, 1:n]
  h
end

"""
    OptimizationFailure(msg)

Thrown by [`solve!`](@ref) when the optimisation cannot continue: the forward problem does not converge at the
current design (first iteration or right after a continuation jump), every attempt of a step was rejected, or a
gradient is not finite (failed adjoint). `z`, the fields and the states are left at the last accepted design, and
the checkpoint (if any) is written first. `history` holds the [`OptHistory`](@ref) up to the last accepted
iteration and `iterations` its number (`nothing` and `0` when thrown outside the loop).
"""
struct OptimizationFailure <: Exception
  msg::String
  history::Union{Nothing,OptHistory}
  iterations::Int
end
OptimizationFailure(msg::AbstractString) = OptimizationFailure(String(msg), nothing, 0)
Base.showerror(io::IO, e::OptimizationFailure) = print(io, "OptimizationFailure: ", e.msg)

"""
    OptResult

Result of [`solve!`](@ref): `status` (`:converged`, `:maxiter` or `:stalled`, the last when the optimiser found no
acceptable step in the last continuation stage; in an earlier stage this ends the stage), `reason` (the criterion
met: the name of its keyword in [`StopCriteria`](@ref), `:custom` for a stop function, or `nothing`; with `status =
:maxiter`, `:limit_cycle` when a [`ReactionDiffusion`](@ref) run ended going back and forth between two or three
designs, otherwise `nothing`), `iterations`, `objective` (scaled, at the final
design), `z` (the [`OptVariables`](@ref) of the problem, at the final design, with the fields and the forward state in
sync with it: `get_values(result.z)`), `history` ([`OptHistory`](@ref)), `time` (seconds of the call), `state` (the
state of the optimiser, for advanced use) and `start_scaling` (the factor `t` by which an infeasible starting design
was scaled towards the lower bound, `nothing` if it was not) and `multipliers` (named tuple, one per constraint: the
last multiplier reported by the optimiser for a native constraint, the final `λ` of the augmented Lagrangian, after
its last update, for the others) and `problem` (the [`Optimization`](@ref) of the last stretch of the run: the problem
given to `solve!`, or the last one built by a rebuild of the `discretization`). The full state of the run is in
`problem.state[]` ([`OptState`](@ref)). `show(result)` gives the objective also unscaled (with the scale of the
objective of `problem`).
"""
struct OptResult{Z,S}
  status::Symbol
  reason::Union{Nothing,Symbol}
  iterations::Int
  objective::Float64
  z::Z
  history::OptHistory
  time::Float64
  state::S
  start_scaling::Union{Nothing,Float64}
  multipliers::NamedTuple
  problem::Any
end

Base.show(io::IO, r::OptResult) =
  print(io, "OptResult(:", r.status, r.reason === nothing ? "" : " ($(r.reason))", ", ", r.iterations,
        " iterations, objective ", @sprintf("%.6e", r.objective),
        r.problem isa Optimization ? _unscaled_objective(r.problem.objective, r.objective) : "", ", ",
        @sprintf("%.2f", r.time), " s)")

# ---------------------------------------------------------------------------------------------------------------
# Checkpoint files

function _atomic_write(f, file)
  tmp = file * ".tmp"
  open(f, tmp, "w")
  mv(tmp, file; force = true)
end

# the history as CSV: the base columns, then `constraint:<name>`, `multiplier:<name>`, `monitor:<name>`, one column per
# continued parameter, `violation:<name>` and `penalty:<name>`
function _write_history(io, hist::OptHistory)
  cn = hist.constraint_names
  head = vcat(String[String(c) for c in HISTORY_COLUMNS], ["constraint:$c" for c in cn], ["multiplier:$c" for c in cn],
              ["monitor:$m" for m in hist.monitor_names], String[String(c) for c in hist.continuation_names],
              ["violation:$c" for c in cn], ["penalty:$c" for c in cn])
  println(io, join(head, ","))
  for j in 1:hist.n
    row = Any[getfield(hist, f)[j] for f in HISTORY_COLUMNS]
    append!(row, view(hist.constraint_values, :, j))
    append!(row, view(hist.multiplier_values, :, j))
    append!(row, view(hist.monitor_values, :, j))
    append!(row, view(hist.continuation_values, :, j))
    append!(row, view(hist.violation_values, :, j))
    append!(row, view(hist.penalty_values, :, j))
    println(io, join(string.(row), ","))
  end
end

# version: the format of the checkpoint (3: without the column step_solves, whose rows are then 0)
function _read_history(file, version = _CHECKPOINT_VERSION)
  base = version == 3 ? _HISTORY_COLUMNS_V3 : HISTORY_COLUMNS
  lines = readlines(file)
  header = split(first(lines), ",")
  rows = [parse.(Float64, split(l, ",")) for l in lines[2:end]]
  n = length(rows)
  col(j) = [r[j] for r in rows]
  pre(p) = [(j, Symbol(h[length(p)+1:end])) for (j, h) in enumerate(header) if startswith(h, p)]
  cons, mults, mons = pre("constraint:"), pre("multiplier:"), pre("monitor:")
  viols, pens = pre("violation:"), pre("penalty:")
  nbase = length(base)
  conts = [(j, Symbol(header[j])) for j in nbase+1:length(header) if !occursin(':', header[j])]
  version == 3 && "step_solves" in header &&
    throw(ArgumentError("load_checkpoint: the checkpoint has format version 3 and its history has a column step_solves " *
                        "(written by format version 4): the files do not belong together"))
  length(header) >= nbase && Tuple(Symbol.(header[1:nbase])) == base ||
    throw(ArgumentError("load_checkpoint: the history has columns $(join(header[1:min(nbase, length(header))], ", ")); " *
                        "format version $version has $(join(base, ", "))"))
  h = OptHistory(n, last.(conts); constraints = last.(cons), monitors = last.(mons))
  for k in 1:n
    r = rows[k]
    _record!(h, (Int(r[1]), r[2], r[3], r[4], r[5], r[6], Int(r[7]), Int(r[8]), Int(r[9]), Int(r[10])),
             (r[j] for (j, _) in cons), (r[j] for (j, _) in mults), (r[j] for (j, _) in mons), (r[j] for (j, _) in conts),
             (r[j] for (j, _) in viols), (r[j] for (j, _) in pens), version == 3 ? 0 : Int(r[11]))
  end
  h
end

# a call of the post-processor at the loop's design (synced if a trial or a constraint correction left other values)
function _postprocess!(post::OptPostProcessor, oracle, hist)
  ctx = oracle.ctx
  get_values(oracle.z) == oracle.zk || _sync!(oracle)
  set_context!(ctx, :phase, :optimization)
  _post_call!(post, ctx)
  post.filepath !== nothing && post.history &&
    _atomic_write(io -> _write_history(io, hist), joinpath(post.filepath, "history.csv"))
  nothing
end

"""
    OptState

The state of an optimisation by name, what a [`Checkpoint`](@ref) writes and `resume` reads (also kept in
`problem.state[]` by `solve!`, so `resume = problem.state[]` continues without files): `iteration`, `stage`,
`stage_iterations`, `z` (the last accepted design), `blocks` and `frozen_cells` (by block), `continuation` (names),
`scales` (named tuple: `objective` and one per constraint), `history` ([`OptHistory`](@ref)), `method` and `optimizer`
(names), `memory` (of the step, see [`memory`](@ref HyperShape.Optimizers.memory); `nothing` after a failure or an
exception: a run resumed from such a state starts the optimiser again from `init` and is not the uninterrupted one),
`handled` (for each constraint, `:native` or `:lagrangian`), `lagrangian` (`nothing`, or the multipliers, penalties,
penalty references and number of updates of the augmented Lagrangian, by name), `linear_offsets` (the offset `V`
of each linear constraint, kept so that a resumed run uses the same bits), `discretization` (the name of the
discretisation of the run) and `events` (its rebuilds so far). A rebuild of the problem during `solve!` goes through
this state, as a resume does. A checkpoint also keeps a description of the problem (a fingerprint, see `solve!`),
which a resume compares with the problem it is given. Nothing in it is tied to the mesh except
the vectors of the design (`z` and those of `memory`).
"""
struct OptState
  iteration::Int
  stage::Int
  stage_iterations::Int
  z::Vector{Float64}
  blocks::Vector{Symbol}
  frozen_cells::Dict{Symbol,Int}
  continuation::Vector{Symbol}
  scales::NamedTuple
  history::OptHistory
  method::String
  optimizer::String
  memory::Union{Nothing,NamedTuple}
  handled::Dict{Symbol,Symbol}
  lagrangian::Union{Nothing,NamedTuple}
  linear_offsets::Dict{Symbol,Float64}
  discretization::String
  events::Int
  windows::NamedTuple     # the windows of the stopping criteria: phase, material (vectors) and streak
end

const _NO_WINDOWS = (phase = Float64[], material = Float64[], streak = 0)
# the form without the windows of the stopping criteria (a resumed run then fills them again)
OptState(iteration, stage, stage_iterations, z, blocks, frozen_cells, continuation, scales, history, method, optimizer,
         memory, handled, lagrangian, linear_offsets, discretization, events) =
  OptState(iteration, stage, stage_iterations, z, blocks, frozen_cells, continuation, scales, history, method, optimizer,
           memory, handled, lagrangian, linear_offsets, discretization, events, _NO_WINDOWS)

Base.show(io::IO, s::OptState) =
  print(io, "OptState(iteration ", s.iteration, ", stage ", s.stage, ", ", length(s.z), " variables, ", s.method, ")")

# `opt_state === nothing` (a failure): the memory of the optimiser is not kept, a resumed run starts from `init`
function _capture(problem, method, opt, opt_state, zk, hist, run, cont_names, oracle)
  k, stage, stage_iters = run.k, run.stage, run.stage_iters
  names = collect(keys(problem.constraints))
  al = oracle isa AugmentedLagrangianOracle ? oracle : nothing
  fo = _fo(oracle)
  mem = opt_state === nothing ? nothing : memory(opt, opt_state, zk)
  scn = (:objective, names...)
  scales = NamedTuple{scn}((get_scale(problem.objective), (get_scale(c.F) for c in problem.constraints)...))
  OptState(k, stage, stage_iters, _gather_vec(zk), collect(problem.z.names),
           Dict{Symbol,Int}(n => (b.zone === nothing ? 0 : b.zone.ncells) for (n, b) in zip(problem.z.names, problem.z.blocks)),
           collect(Symbol, cont_names), scales, _history_copy(hist), method_label(method), string(nameof(typeof(opt))),
           _capture_memory(mem, length(zk), opt),
           Dict{Symbol,Symbol}(n => (al === nothing || i in al.native ? :native : :lagrangian) for (i, n) in enumerate(names)),
           al === nothing ? nothing :
             (multipliers = Dict{Symbol,Float64}(n => al.λ[i] for (i, n) in enumerate(names)),
              penalties = Dict{Symbol,Float64}(n => al.μ[i] for (i, n) in enumerate(names)),
              penalty_reference = Dict{Symbol,Float64}(n => al.vref[i] for (i, n) in enumerate(names)),
              updates = al.updates),
           Dict{Symbol,Float64}(n => fo.V[i] for (i, n) in enumerate(names) if fo.a[i] !== nothing),
           run.kind, run.events, (phase = copy(run.phase), material = copy(run.material), streak = run.streak))
end
_gather_vec(x) = copyto!(Vector{Float64}(undef, length(x)), x)

# the memory of the optimiser copied, in its order: numbers as Float64, vectors of length(z) as Vector{Float64}
_capture_memory(::Nothing, n, opt) = nothing
_capture_memory(mem::NamedTuple, n, opt) =
  NamedTuple{keys(mem)}(Tuple(_memory_entry(k, v, n, opt) for (k, v) in pairs(mem)))
_capture_memory(mem, n, opt) =
  throw(ArgumentError("memory($(nameof(typeof(opt))), …) must return a named tuple or nothing, got a $(typeof(mem))"))
_memory_entry(k, v::Real, n, opt) = Float64(v)
_memory_entry(k, v::AbstractVector{<:Real}, n, opt) = length(v) == n ? _gather_vec(v) :
  throw(ArgumentError("memory($(nameof(typeof(opt))), …): the entry $k has $(length(v)) values, z has $n"))
_memory_entry(k, v, n, opt) =
  throw(ArgumentError("memory($(nameof(typeof(opt))), …): the entry $k is a $(typeof(v)); it must be a real number " *
                      "or a vector with one value per entry of z"))

function _write_checkpoint(c::Checkpoint, st::OptState)
  mkpath(c.filepath)
  k = st.iteration
  zfile, hfile, mfile = "z_$k.bin", "history_$k.csv", "memory_$k.bin"
  _atomic_write(io -> write(io, st.z), joinpath(c.filepath, zfile))
  _atomic_write(io -> _write_history(io, st.history), joinpath(c.filepath, hfile))
  meta = Dict{String,Any}(
    "hypershape_checkpoint" => _CHECKPOINT_VERSION,
    "iteration" => k,
    "stage" => st.stage,
    "stage_iterations" => st.stage_iterations,
    "length" => length(st.z),
    "blocks" => String.(st.blocks),
    "frozen_cells" => Dict{String,Any}(String(n) => v for (n, v) in st.frozen_cells),
    "continuation" => String.(st.continuation),
    "scales" => Dict{String,Any}(String(n) => v for (n, v) in pairs(st.scales)),
    "scale_names" => [String(n) for n in keys(st.scales)],
    "z_file" => zfile,
    "history_file" => hfile,
    "method" => st.method,
    "optimizer" => st.optimizer,
    "handled" => Dict{String,Any}(String(n) => String(v) for (n, v) in st.handled),
    "linear_offsets" => Dict{String,Any}(String(n) => v for (n, v) in st.linear_offsets))
  if st.memory !== nothing
    # the scalars (Float64, in this order) and then the vectors, each of `length` values: NaN and Inf stay exact
    sc = [String(n) for (n, v) in pairs(st.memory) if v isa Real]
    vs = [String(n) for (n, v) in pairs(st.memory) if !(v isa Real)]
    _atomic_write(joinpath(c.filepath, mfile)) do io
      for n in sc; write(io, Float64(st.memory[Symbol(n)])); end
      for n in vs; write(io, st.memory[Symbol(n)]); end
    end
    meta["memory"] = Dict{String,Any}("file" => mfile, "scalars" => sc, "vectors" => vs,
                                      "names" => [String(n) for n in keys(st.memory)])
  end
  if st.lagrangian !== nothing
    meta["multipliers"] = Dict{String,Any}(String(n) => v for (n, v) in st.lagrangian.multipliers)
    meta["penalties"] = Dict{String,Any}(String(n) => v for (n, v) in st.lagrangian.penalties)
    meta["penalty_reference"] = Dict{String,Any}(String(n) => v for (n, v) in st.lagrangian.penalty_reference)
    meta["lagrangian_updates"] = st.lagrangian.updates
  end
  meta["discretization"] = Dict{String,Any}("kind" => st.discretization, "events" => st.events)
  # the windows of the stopping criteria (NaN, a step without phases, written as -1: phases and changes are ≥ 0)
  meta["stop_windows"] = Dict{String,Any}("phase" => [isnan(x) ? -1.0 : x for x in st.windows.phase],
                                          "material" => [isnan(x) ? -1.0 : x for x in st.windows.material],
                                          "streak" => st.windows.streak)
  fp = _fingerprint_of(st)
  isempty(fp) || (meta["fingerprint"] = Dict{String,Any}(k => v for (k, v) in fp))
  _atomic_write(io -> TOML.print(io, meta), joinpath(c.filepath, "checkpoint.toml"))
  for f in readdir(c.filepath)
    (occursin(r"^(z|memory)_\d+\.bin$", f) || occursin(r"^history_\d+\.csv$", f)) && f ∉ (zfile, hfile, mfile) &&
      rm(joinpath(c.filepath, f); force = true)
  end
end

const _CHECKPOINT_VERSION = 4
const _CHECKPOINT_READS = (3, 4)   # version 3: the history has no column step_solves (read as 0)
const _OFFSET_RTOL = 1e-9    # saved and recomputed offsets of a linear constraint closer than this are the same

# the state of the run into problem.state[] and, with a checkpoint, to its files
function _save_state!(checkpoint, problem, method, opt, opt_state, zk, hist, run, cont_names, oracle)
  st = _capture(problem, method, opt, opt_state, zk, hist, run, cont_names, oracle)
  _FINGERPRINTS[st.history] = copy(run.fingerprint)
  problem.state[] = st
  checkpoint === nothing || _write_checkpoint(checkpoint, st)
  st
end

"""
    load_checkpoint(filepath) -> OptState

Reads a checkpoint written by [`Checkpoint`](@ref) into an [`OptState`](@ref); `solve!(…; resume = filepath)` calls
it. OC (adaptive move limits, correction shift) and SiMPL (latent variable, Barzilai–Borwein memory, multiplier,
correction shift) save their memory, so a resumed run continues as the uninterrupted one; a checkpoint written after
a failure does not save the memory. Reads format versions 4 and 3; other versions are refused. A checkpoint of
version 3 has no column `step_solves` in its history: its rows are read as 0 and the run resumed from it says so once;
the zeros are not marked, so a later checkpoint or a second resume keeps them as 0 without a notice (the sum of the
column then undercounts the solves of the step of those iterations).
"""
function load_checkpoint(filepath::AbstractString)
  file = joinpath(filepath, "checkpoint.toml")
  isfile(file) || throw(ArgumentError("load_checkpoint: no checkpoint.toml in $filepath"))
  meta = TOML.parsefile(file)
  v = get(meta, "hypershape_checkpoint", nothing)
  v in _CHECKPOINT_READS ||
    throw(ArgumentError("load_checkpoint: $filepath has the format $(v === nothing ? "of no version" : "version $v"); " *
                        "this version of HyperShape reads versions $(join(_CHECKPOINT_READS, " and "))"))
  n = meta["length"]
  z = Vector{Float64}(undef, n)
  open(io -> read!(io, z), joinpath(filepath, meta["z_file"]))
  mem = nothing
  if haskey(meta, "memory")
    m = meta["memory"]
    sc, vs = Symbol.(m["scalars"]), Symbol.(m["vectors"])
    mpath = joinpath(filepath, m["file"])
    filesize(mpath) == 8 * (length(sc) + n * length(vs)) ||
      throw(ArgumentError("load_checkpoint: $mpath has $(filesize(mpath)) bytes, expected " *
                          "$(8 * (length(sc) + n * length(vs))) ($(length(sc)) numbers and $(length(vs)) vectors of $n values)"))
    vals = open(mpath) do io
      (Tuple(read(io, Float64) for _ in sc)..., Tuple(read!(io, Vector{Float64}(undef, n)) for _ in vs)...)
    end
    mem = NamedTuple{(sc..., vs...)}(vals)
    order = Tuple(Symbol.(m["names"]))
    mem = NamedTuple{order}(Tuple(mem[x] for x in order))
  end
  sc = meta["scales"]
  names = Tuple(Symbol.(meta["scale_names"]))
  scales = NamedTuple{names}(Tuple(Float64(sc[String(k)]) for k in names))
  st = OptState(Int(meta["iteration"]), Int(meta["stage"]), Int(meta["stage_iterations"]), z, Symbol.(meta["blocks"]),
           Dict{Symbol,Int}(Symbol(k) => Int(v) for (k, v) in get(meta, "frozen_cells", Dict())),
           Symbol.(meta["continuation"]), scales, _read_history(joinpath(filepath, meta["history_file"]), v),
           get(meta, "method", ""), get(meta, "optimizer", ""), mem,
           Dict{Symbol,Symbol}(Symbol(k) => Symbol(v) for (k, v) in get(meta, "handled", Dict())),
           haskey(meta, "multipliers") ?
             (multipliers = _by_name(meta["multipliers"]), penalties = _by_name(meta["penalties"]),
              penalty_reference = _by_name(meta["penalty_reference"]), updates = Int(meta["lagrangian_updates"])) : nothing,
           _by_name(get(meta, "linear_offsets", Dict())),
           String(get(get(meta, "discretization", Dict()), "kind", "FixedMesh")),
           Int(get(get(meta, "discretization", Dict()), "events", 0)),
           _read_windows(get(meta, "stop_windows", nothing)))
  v == 3 && (_UNRECORDED[st.history] = nothing)
  haskey(meta, "fingerprint") &&
    (_FINGERPRINTS[st.history] = Dict{String,String}(String(k) => String(x) for (k, x) in meta["fingerprint"]))
  st
end

# the histories read from a checkpoint of format version 3 (their step solves were not recorded): a resume from one of
# them says so; nothing is stored in the state (a weak reference: the entry goes with the history)
const _UNRECORDED = WeakKeyDict{OptHistory,Nothing}()
_unrecorded(st::OptState) = haskey(_UNRECORDED, st.history)

# the fingerprint of the problem of a state (see solve!), kept beside it by its history, as _UNRECORDED: OptState
# keeps its fields; a checkpoint writes it and load_checkpoint reads it (empty: a state without one, or an older file)
const _FINGERPRINTS = WeakKeyDict{OptHistory,Dict{String,String}}()
_fingerprint_of(st::OptState) = get(_FINGERPRINTS, st.history, Dict{String,String}())

_by_name(d) = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in d)
_read_windows(::Nothing) = _NO_WINDOWS
_read_windows(w) = (phase = Float64[x < 0 ? NaN : Float64(x) for x in w["phase"]],
                    material = Float64[x < 0 ? NaN : Float64(x) for x in w["material"]], streak = Int(w["streak"]))

# the rows of a loaded history into the history of the run (same constraints; a monitor not in the checkpoint is NaN)
function _prefill!(hist::OptHistory, old::OptHistory)
  mon = [findfirst(==(m), old.monitor_names) for m in hist.monitor_names]
  for k in 1:old.n
    row = (old.iteration[k], old.objective[k], old.kkt[k], old.stationarity[k], old.change[k], old.step[k],
           old.attempts[k], old.forward[k], old.adjoint[k], old.filter[k])
    _record!(hist, row, view(old.constraint_values, :, k), view(old.multiplier_values, :, k),
             (j === nothing ? NaN : old.monitor_values[j, k] for j in mon), view(old.continuation_values, :, k),
             view(old.violation_values, :, k), view(old.penalty_values, :, k), old.step_solves[k])
  end
  hist
end

# ---------------------------------------------------------------------------------------------------------------
# Solve counters

function _counters(problem)
  Fs = (problem.objective, (c.F for c in problem.constraints)...)
  fwd, filters = Any[], Any[]
  for F in Fs
    for S in responses(F)
      any(o -> o === S, fwd) || push!(fwd, S)
    end
    for op in filter_operators(physical_fields(F))
      any(o -> o === op, filters) || push!(filters, op)
    end
  end
  Tuple(fwd), Tuple(S.adjoint for S in fwd), Tuple(filters)
end

_count(ops) = sum(num_solves, ops; init = 0)
# (forward, adjoint, filter, step) solved so far (`state === nothing`: before init, no solve of the step)
_totals(ops, opt, state) = (map(_count, ops)..., state === nothing ? 0 : _step_count(opt, state))

# ---------------------------------------------------------------------------------------------------------------
# The loop

# the criteria of a StopCriteria at this iteration; `phase` and `material` are the windows of phase_change and
# material_change (nothing: not available), `streak` the iterations in a row with the constraints met
_stop_reason(stop::StopCriteria, info::StepInfo, hist::OptHistory, stage_start) =
  _stop_check(stop, info, hist, stage_start, nothing, nothing, typemax(Int))
function _stop_check(stop::StopCriteria, info::StepInfo, hist::OptHistory, stage_start, phase, material, streak, grey = NaN)
  stop.combine === :all && return _stop_all(stop, info, hist, stage_start, phase, material, streak, grey)
  if stop.objective_range !== nothing && hist.n - stage_start >= stop.window
    _objective_steady(stop, hist) && return :objective_range
  end
  hist.n - stage_start >= 2 || return nothing   # the first iteration of a stage (restoration after a jump)
  stop.kkt_tol !== nothing && info.kkt < stop.kkt_tol && return :kkt_tol
  stop.stationarity_tol !== nothing && info.stationarity < stop.stationarity_tol && return :stationarity_tol
  if stop.stationarity_rtol !== nothing
    s1 = _first_finite(hist.stationarity, hist.n)
    isfinite(s1) && s1 > 0 && info.stationarity < stop.stationarity_rtol * s1 && return :stationarity_rtol
  end
  if stop.kkt_rtol !== nothing
    k1 = hist.kkt[1]
    isfinite(k1) && k1 > 0 && info.kkt < stop.kkt_rtol * k1 && return :kkt_rtol
  end
  stop.change_tol !== nothing && info.change < stop.change_tol && return :change_tol
  stop.rate_tol !== nothing && info.change / info.step < stop.rate_tol && return :rate_tol
  stop.phase_tol !== nothing && _window_below(phase, stop.phase_window, stop.phase_tol) && return :phase_tol
  stop.material_tol !== nothing && _window_below(material, stop.material_window, stop.material_tol) && return :material_tol
  stop.grey_tol !== nothing && grey < stop.grey_tol && return :grey_tol
  nothing
end
_stop_reason(::Nothing, info, hist, stage_start) = nothing
_stop_check(::Nothing, info, hist, stage_start, phase, material, streak, grey = NaN) = nothing

# objective_range: the range of the last `window` objectives relative to their largest |f| (no division: a window of
# zeros meets it), or below objective_atol when given
function _objective_steady(stop::StopCriteria, hist::OptHistory)
  w = view(hist.objective, hist.n-stop.window+1:hist.n)
  lo, hi = extrema(w)
  r = hi - lo
  r <= stop.objective_range * maximum(abs, w) || (stop.objective_atol !== nothing && r < stop.objective_atol)
end

# the last w values of v (a window) all below tol
_window_below(v, w, tol) = v !== nothing && length(v) >= w && all(<(tol), view(v, length(v)-w+1:length(v)))

# combine = :all: every criterion given is met at this iteration (windows of objective_range counted with the
# constraints met, `streak` iterations in a row)
function _stop_all(stop::StopCriteria, info, hist, stage_start, phase, material, streak, grey = NaN)
  hist.n - stage_start >= 2 || return nothing
  if stop.objective_range !== nothing
    (hist.n - stage_start >= stop.window && streak >= stop.window) || return nothing
    _objective_steady(stop, hist) || return nothing
  end
  stop.kkt_tol === nothing || info.kkt < stop.kkt_tol || return nothing
  stop.stationarity_tol === nothing || info.stationarity < stop.stationarity_tol || return nothing
  if stop.stationarity_rtol !== nothing
    s1 = _first_finite(hist.stationarity, hist.n)
    (isfinite(s1) && s1 > 0 && info.stationarity < stop.stationarity_rtol * s1) || return nothing
  end
  if stop.kkt_rtol !== nothing
    k1 = hist.kkt[1]
    (isfinite(k1) && k1 > 0 && info.kkt < stop.kkt_rtol * k1) || return nothing
  end
  stop.change_tol === nothing || info.change < stop.change_tol || return nothing
  stop.rate_tol === nothing || info.change / info.step < stop.rate_tol || return nothing
  stop.phase_tol === nothing || _window_below(phase, stop.phase_window, stop.phase_tol) || return nothing
  stop.material_tol === nothing || _window_below(material, stop.material_window, stop.material_tol) || return nothing
  stop.grey_tol === nothing || grey < stop.grey_tol || return nothing
  _active(stop) ? :all : nothing
end
# a function of the user: (info, history, ctx) -> Bool, checked after every accepted iteration (also the first of a
# stage; with a continuation, only in the last stage unless close_early); the reason is :custom
function _stop_decision(stop, info, hist, stage_start, ctx, phase, material, streak, grey = NaN)
  r = stop(info, _history_copy(hist), ctx)        # the history up to this iteration (a copy: O(iterations))
  r isa Bool || throw(ArgumentError("solve!: the stop function must return true or false, got $(repr(r))"))
  r ? :custom : nothing
end
_stop_decision(stop::Union{Nothing,StopCriteria}, info, hist, stage_start, ctx, phase, material, streak, grey = NaN) =
  _stop_check(stop, info, hist, stage_start, phase, material, streak, grey)

"""
    solve!(problem::Optimization, method::AbstractMethod; maxiter, on_failure = RejectStep(),
           stop = default_stop(optimizer), continuation = nothing, checkpoint = nothing, post = nothing,
           monitors = (;), resume = nothing, discretization = FixedMesh(), verbose = 2, io = stdout) -> OptResult

Runs the optimisation from the current values of `z`. Mandatory: `maxiter` (total iterations, resumed ones included).
Optional: `on_failure` ([`RejectStep`](@ref), default `RejectStep(shrink = 0.5, max_attempts = 5)`), `stop`
([`StopCriteria`](@ref); default [`default_stop`](@ref): range of the objective below 0.1 % over 10 iterations of
the last stage, or for [`ReactionDiffusion`](@ref) the material and the objective steady with the constraints met; `stop = nothing` runs `maxiter` iterations; or a function (or callable object)
`(info, history, ctx) -> Bool` of the user, checked after every accepted iteration, with the
[`StepInfo`](@ref HyperShape.Optimizers.StepInfo) of the step (`info.f` is the objective before it), the
[`OptHistory`](@ref) up to this iteration (a copy) and the context: `true` stops with reason `:custom`, under the
same rules as `StopCriteria` (only in the last stage of a `Continuation` unless `close_early`; with a nonlinear
constraint, only when it holds to the tolerance of the optimiser)), `continuation` ([`Continuation`](@ref)), `checkpoint`
([`Checkpoint`](@ref)), `post` (an
[`OptPostProcessor`](@ref HyperShape.PostProcess.OptPostProcessor): its driver is called at the starting design, at the
accepted iterations that are multiples of `every`, at the end and after a failure, with the fields and the forward state at the accepted
design) and
`monitors` (a named tuple of monitors, such as `(grey = Grey(θ, dΩ),)`: their values, see `monitor_value`, go to the
history, the table and the closing line), `resume` (the folder of a [`Checkpoint`](@ref), the result of
[`load_checkpoint`](@ref) or `problem.state[]`, an [`OptState`](@ref)), `verbose` and `io`. An `OC` whose `move` is continued by `continuation` gets its own
`move` back when `solve!` returns or throws; the other continued parameters keep the values of the last stage.

`discretization` ([`FixedMesh`](@ref)`()` by default: the problem is not built again) says when the problem is built
again during the run, which needs a problem built with `Optimization(model; design_setup, physics_setup)`:
`HyperShape.Methods.RebuildCheck` calls its factories again on the same mesh (a check of the factories before a
change of mesh). The run continues from the state captured at the rebuild (as a resume), with the same history,
checkpoint and post-processor; the result carries the last problem (`result.problem`). With factories, `monitors`
and the driver of the post-processor come from `physics_setup` (`monitors`, `output`; the post-processor is then built
without a driver, `OptPostProcessor(; every, filepath)`); with a discretisation that rebuilds, they cannot be given
here, nor a metric fixed on the mesh (`LumpedMass(dΩ)`; use `LumpedMass()`).

Screen output (`verbose`, default `2`, printed to `io`): `0` nothing; `1` a banner (variables, constraints, metric,
the maps of the physical fields with their parameters, the scale of each functional and where it comes from, the
parameters of the optimiser, continuation, stopping criteria and failure handling, each marked when it is a default),
the events (continuation jumps, rejected steps, stalls, a scaled start), a closing ✓/⚠/✗ line with the objective
also in the units of the user (unscaled), a line with each constraint at the last design in its units (a `Volume` also
as a fraction of its domain) and its scaled violation, and a summary of solves and time (the values in the units of the
user are printed, not returned: `result.objective` and `history` are scaled); `2` also a row per iteration, with a
legend as the last line of the banner: iteration, objective (scaled), its relative change, the constraint
(scaled; `max viol` with several; its name cut to 12 characters; red beyond its tolerance), optimality measure `kkt`,
stationarity measure `S`, change of z, step, multiplier, monitors, the solves of the iteration and time (the
continued parameters have no column: each jump is an event, after which the header is printed again). Only the
columns that the method fills are shown: no `kkt` when the optimiser does not compute it (OC, `ReactionDiffusion`),
no `S` with `ReactionDiffusion`, no constraint and multiplier without constraints, and only the counters of solves
that can happen (`f` forward, `a` adjoint, `F` filter, `s` the solves of the step for a method that counts them, see
[`step_solves`](@ref HyperShape.Methods.step_solves): [`ReactionDiffusion`](@ref)); `history` keeps every column.
`true` is `2`, `false` is `0`. The summary counts every solve of the call (those of rejected or stalled trials,
the setup and the final synchronisation included; `step` for a method that counts them).

With a `checkpoint`, an exception that is not an [`OptimizationFailure`](@ref) (an error in a solve, post or monitor
function of the user, an interruption) writes a checkpoint at the last accepted design (history included) and is then
rethrown; an `OptimizationFailure` writes its own.

If the starting design (not a resumed one) violates the constraint, it is scaled towards the lower bound,
`z = lb + t (z − lb)` on the entries the constraint acts on (a linear constraint: so that it holds with equality; a
nonlinear one: with `t` found by regula falsi so that `-1e-6 ≤ g ≤ 0`); `t` is returned in `result.start_scaling`
and reported as an event when `verbose ≥ 1`. At a continuation jump the design is not touched: an optimiser that
finds it infeasible restores feasibility in its next step.

Each iteration: the optimiser takes a step from the current design; the loop evaluates the new design (no solve when
the optimiser already did, as SiMPL); if the forward problem does not converge there, the design is restored, the
step shrunk and tried again. Solves per iteration: OC one filter, one forward, one adjoint (none for a self-adjoint
functional) and one transposed filter; SiMPL one filter and one forward per trial of its line search (usually one),
one adjoint and one transposed filter; one more forward after each continuation jump. A linear constraint costs
nothing in the loop (its vector is computed once at the start); a nonlinear one costs, per step, one transposed filter
for its derivative and one filter per correction (see `OC` and `SiMPL`), and no forward solve. With a nonlinear
constraint the run only converges when the constraint also holds to the `constraint_tol` of the optimiser.

With several constraints, or one the optimiser does not treat itself, the method's augmented Lagrangian
([`DensityMethod`](@ref)`(…; lagrangian)`) takes the others: the banner says who treats each one, the table shows the
largest violation and the largest `|λ|`, the multipliers are updated after every accepted iteration (no solve: the
values at the accepted design are cached) and the run converges only when every constraint holds to its tolerance (a
run that ends otherwise says which constraints do not). The scaled start acts on the native constraint only. A
`stop` function receives the `StepInfo` of the optimiser, whose `f` is then the augmented objective; the history
keeps the objective of the problem. Per iteration, the constraints of the augmented Lagrangian add no forward solve
and, with their states, one adjoint solve per state in the same reverse sweep as the objective.

**Checks.** The derivatives written by the user are checked only by [`check_consistency`](@ref), when the user calls
it; the banner says whether every functional of the problem had its gradient checked and passed (`derivatives:`).
Errors before the first step: a continued `Parameter` (with values that change) that nothing declares; at the first
derivative of each run, an objective whose derivative is identically zero (a `DensityMethod`; `ReactionDiffusion`
takes it as diffusion alone), a `scale = :initial` taken at a value at the level of rounding, a `SymmetricState()`
whose matrix is not symmetric (see `Volume` and `OC` for theirs). They are checked again by every `solve!` (a resumed
or repeated run too). The closing line is ⚠, not ✓, with the reasons, when the result is suspicious: the objective
ended above its first value (from a feasible start; with a continuation, the first value of the last stage), it is
exactly zero (not with `ReactionDiffusion`, where a zero sensitivity is diffusion alone) or did not change over the
last window while the design did, every design variable is at one bound, or `OC` dropped more than 5 % of the
derivative at its first step; `status` and `reason` are unchanged and nothing is added to the result, so with
`verbose = 0` these reasons are not shown: in a batch, compare `result.objective` with `result.history.objective[1]`
and look for `get_values(result.z)` at a bound. A [`ReactionDiffusion`](@ref) run that ends at `maxiter` in a limit
cycle (the design comes back every two or three iterations: the step is too long for the problem) says so with a
smaller `Δt` to try, and its `reason` is `:limit_cycle`. A continuation that `maxiter` cuts before its last stage is announced
in the banner and at the end. A second `solve!` on the same problem (without `resume`) says what it inherits from the
previous run (the design, scales fixed by `:initial`, continued values left at the last stage). A checkpoint keeps a
fingerprint of the problem (the method and the parameters of its step and of its augmented Lagrangian, the metric, the
bounds of the blocks, the bounds, `Vmax` and scales of the functionals, the continuation, the projections): a resumed
run reports each difference, a changed offset of a linear constraint, and an objective at the restored design that
differs from the last row of its history.
"""
function solve!(problem::Optimization, method::AbstractMethod; maxiter = nothing, on_failure = _DefaultFailure(),
                stop = _DefaultStop(), continuation = nothing, checkpoint = nothing, post = nothing, monitors = (;),
                resume = nothing, discretization = FixedMesh(), verbose = 2, io::IO = stdout)
  maxiter isa Integer ||
    throw(ArgumentError(maxiter === nothing ?
      "solve!: maxiter is mandatory (the total number of iterations, resumed ones included), for example maxiter = 300" :
      "solve!: maxiter must be an integer, got $(repr(maxiter))"))
  t_call = time()
  schedule = continuation
  z, ctx, opt = problem.z, problem.ctx, stepper(method)
  discretization isa Discretization ||
    throw(ArgumentError("solve!: discretization must be a Discretization, such as FixedMesh() (the default)"))
  needs_setup(discretization) && problem.setup === nothing &&
    throw(ArgumentError("solve!: discretization = $(discretization_label(discretization)) builds the problem again: " *
                        "build it with Optimization(model; design_setup, physics_setup)"))
  monitors isa NamedTuple || throw(ArgumentError("solve!: monitors must be a named tuple, (grey = Grey(θ, dΩ),)"))
  monitors = _run_monitors(problem, monitors, discretization)
  for (n, m) in pairs(monitors)
    applicable(monitor_value, m) || throw(ArgumentError("solve!: monitor $n: no monitor_value method for $(typeof(m))"))
  end
  resume isa AbstractString && (resume = load_checkpoint(resume))
  resume === nothing || resume isa OptState ||
    throw(ArgumentError("solve!: resume must be the folder of a Checkpoint, the result of load_checkpoint or problem.state[]"))
  defaults = (stop = stop isa _DefaultStop, on_failure = on_failure isa _DefaultFailure,
              discretization = discretization isa FixedMesh)
  defaults.stop && (stop = default_stop(opt))
  defaults.on_failure && (on_failure = RejectStep())
  on_failure isa RejectStep || throw(ArgumentError("solve!: on_failure must be a RejectStep"))
  stop === nothing || stop isa StopCriteria || !isempty(methods(stop)) ||
    throw(ArgumentError("solve!: stop must be a StopCriteria, nothing or a function (info, history, ctx) -> Bool"))
  schedule === nothing || schedule isa Continuation || throw(ArgumentError("solve!: continuation must be a Continuation"))
  schedule === nothing || all(o -> !(o isa Optimizer) || o === opt, schedule.objects) ||
    throw(ArgumentError("solve!: a Continuation of an optimiser must act on the one of the method"))
  checkpoint === nothing || checkpoint isa Checkpoint || throw(ArgumentError("solve!: checkpoint must be a Checkpoint"))
  post === nothing || post isa OptPostProcessor ||
    throw(ArgumentError("solve!: post must be an OptPostProcessor, for example OptPostProcessor((post, ctx) -> …; every = 1)"))
  _check_output(problem, post, discretization)
  needs_setup(discretization) && _tied_to_mesh(method) &&
    throw(ArgumentError("solve!: the metric of the method is tied to the mesh and discretization = " *
                        "$(discretization_label(discretization)) builds the problem again: use LumpedMass(), Euclidean() " *
                        "or an object with a metric_weights(m, z) method"))
  maxiter >= 1 || throw(ArgumentError("solve!: maxiter must be at least 1"))
  if stop isa StopCriteria && (stop.kkt_tol !== nothing || stop.kkt_rtol !== nothing) && !computes_kkt(opt)
    throw(ArgumentError("StopCriteria: kkt needs an optimiser that computes an optimality measure ($(nameof(typeof(opt))) does not)"))
  end
  taken = (HISTORY_COLUMNS..., :constraint, :μ, :λ, :S, (schedule === nothing ? () : schedule.names)...)
  for n in keys(monitors)
    n in taken && throw(ArgumentError("solve!: $n is the name of a column of the table or a continued parameter; " *
                                      "choose another name for the monitor"))
  end
  schedule === nothing || _check_continued(problem, method, schedule, monitors)
  _reset_checks!(problem)                      # the checks of the first derivative and adjoint, once per run
  check_problem(method, problem)
  start_design!(method, problem)               # before any evaluation and any scale :initial
  native = _native_split(problem, opt, augmented_lagrangian(method))
  pr = _Printer(io, verbose, schedule, keys(monitors), length(problem.constraints) > 1)
  pr.level >= 1 && _set_columns!(pr, problem, opt, maxiter)     # (what the screen shows: nothing at verbose = 0)
  cont_names = schedule === nothing ? () : schedule.names

  k0, stage, stage_iters = 0, schedule === nothing ? 0 : 1, 0
  cnames = keys(problem.constraints)
  hist = OptHistory(maxiter, cont_names; constraints = cnames, monitors = keys(monitors))
  if resume !== nothing
    _restore!(problem, resume, schedule, cont_names, maxiter)
    k0, stage, stage_iters = resume.iteration, resume.stage, resume.stage_iterations
    _prefill!(hist, resume.history)
    dropped = setdiff(resume.history.monitor_names, collect(keys(monitors)))
    isempty(dropped) || _print_event(pr, "· monitors of the checkpoint not given now (their columns are dropped): " *
                                         join(dropped, ", "), :yellow)
  end
  run = _LoopState(k0, stage, stage_iters, hist.n - stage_iters, (0, 0, 0, 0), k0, Float64[], (0, 0, 0, 0),
                   resume === nothing ? 0 : resume.events, string(nameof(typeof(discretization))), false, 0.0, nothing,
                   resume === nothing ? Float64[] : copy(resume.windows.phase),
                   resume === nothing ? Float64[] : copy(resume.windows.material), resume === nothing ? 0 : resume.windows.streak,
                   defaults.stop, String[], _fingerprint(problem, method, schedule), true)

  # an optimiser whose parameters the schedule continues gets them back at the end (the stages change them)
  restore_opt = _restorer(opt)
  try
    # the parameters of the first stage are applied before the banner, which shows them
    cont_buf = zeros(length(cont_names))
    set_context!(ctx, :continuation, schedule === nothing ? NamedTuple() : _apply_stage!(schedule, stage, cont_buf))
    inherited = resume === nothing && problem.state[] isa OptState ? problem.state[] : nothing
    _print_banner(pr, problem, method, maxiter, stop, on_failure, defaults, schedule, resume, native, discretization;
                  derivatives = _verdict(problem))
    inherited === nothing || _print_event(pr, _inherited_text(problem, inherited, cont_names), :yellow)
    schedule === nothing || _announce_cut(pr, schedule, run, maxiter)
    post === nothing && problem.setup !== nothing && haskey(problem.physics, :output) &&
      _print_event(pr, "· physics_setup returns an output but no post-processor is given: it is not called", :yellow)
    discretization isa RebuildCheck && discretization.every == 0 && first(discretization.at) >= maxiter &&
      _print_event(pr, "· RebuildCheck: no rebuild before maxiter = $maxiter (at = $(discretization.at))", :yellow)
    set_context!(ctx, :iteration, k0)
    set_context!(ctx, :attempt, 0)
    set_context!(ctx, :trial, 0)
    st = resume
    isfirst = true
    while true
      # a function barrier: the types of the problem can change at a rebuild
      out = try
        _segment!(problem, method, opt, st, isfirst, run, hist, ctx, cont_buf, cont_names, maxiter, on_failure, stop,
                  schedule, checkpoint, post, monitors, discretization, pr, t_call)
      catch e
        # an error after a rebuild and before its first accepted iteration (setting up the rebuilt problem, the forward
        # solve there): the state of the rebuild, with the memory of the optimiser, is the one to keep
        !isfirst && run.k == st.iteration && !(e isa OptimizationFailure) && _keep_event_state!(problem, st, checkpoint, pr, run, e)
        rethrow()
      end
      out isa OptResult && return out
      st = out
      problem = _rediscretize!(discretization, problem, st, run, post, schedule, checkpoint, pr)
      monitors = _run_monitors(problem, (;), discretization)
      for (n, m) in pairs(monitors)
        applicable(monitor_value, m) || throw(ArgumentError("solve!: monitor $n: no monitor_value method for $(typeof(m))"))
      end
      _restore!(problem, st, schedule, cont_names, maxiter)
      isfirst = false
    end
  finally
    restore_opt()
    post isa OptPostProcessor && _post_close!(post; quiet = true)   # failure or interruption: finish the writes
  end
end

# the monitors of a run: those of physics_setup, or those given to solve! (D2: one source)
function _run_monitors(problem, given, d)
  fm = problem.setup === nothing ? nothing : get(problem.physics, :monitors, nothing)
  if fm !== nothing
    fm isa NamedTuple || throw(ArgumentError("solve!: the monitors returned by physics_setup must be a named tuple"))
    isempty(given) || throw(ArgumentError("solve!: the monitors are given twice: returned by physics_setup and given to " *
                                          "solve!; give them in one place"))
    return fm
  end
  needs_setup(d) && !isempty(given) &&
    throw(ArgumentError("solve!: discretization = $(discretization_label(d)) builds the problem again and the monitors " *
                        "read fields of the old one: return them from physics_setup (monitors = (grey = Grey(θ, dΩ),))"))
  given
end

# the driver of the post-processor: its own, or the output of physics_setup
function _check_output(problem, post, d)
  post === nothing && return nothing
  out = problem.setup === nothing ? nothing : get(problem.physics, :output, nothing)
  if post.driver isa _SetupDriver
    out === nothing && throw(ArgumentError("solve!: the OptPostProcessor has no driver and the problem gives no output: " *
                                           "give the driver to OptPostProcessor, or return output = (post, ctx) -> … " *
                                           "from physics_setup"))
  else
    out === nothing || throw(ArgumentError("solve!: the output is given twice: the driver of the OptPostProcessor and the " *
                                           "output of physics_setup; build the post-processor with OptPostProcessor(; every, filepath)"))
    needs_setup(d) && throw(ArgumentError("solve!: discretization = $(discretization_label(d)) builds the problem again " *
                                          "and the driver reads fields of the old one: return it from physics_setup " *
                                          "(output = (post, ctx) -> …) and use OptPostProcessor(; every, filepath)"))
  end
  nothing
end

_set_output!(post, problem) =
  (post !== nothing && post.driver isa _SetupDriver && (post.driver.f = problem.physics.output); nothing)

# a metric fixed on the mesh (a measure, a vector of weights) does not follow a rebuild
_tied_to_mesh(m) = false
_tied_to_mesh(m::DensityMethod) = _tied_metric(m.metric)
_tied_metric(m) = (m isa LumpedMass && m.measure !== nothing) || m isa AbstractVector
_tied_metric(m::NamedTuple) = any(_tied_metric, values(m))

# the problem brought to a captured state: checks, values of z, scales fixed by :initial
function _restore!(problem, st, schedule, cont_names, maxiter)
  z = problem.z
  cnames = keys(problem.constraints)
  Fs = (problem.objective, (c.F for c in problem.constraints)...)
  length(st.z) == length(z) || throw(ArgumentError("solve!: the checkpoint has $(length(st.z)) values, z has $(length(z))"))
  st.blocks == collect(z.names) || throw(ArgumentError("solve!: the checkpoint has blocks $(st.blocks), z has $(collect(z.names))"))
  for (n, b) in zip(z.names, z.blocks)
    nc = b.zone === nothing ? 0 : b.zone.ncells
    get(st.frozen_cells, n, nc) == nc || throw(ArgumentError("solve!: the checkpoint has $(st.frozen_cells[n]) " *
                                                             "frozen cells in $n, z has $nc"))
  end
  st.continuation == collect(cont_names) ||
    throw(ArgumentError("solve!: the checkpoint continues $(st.continuation), the continuation $(collect(cont_names))"))
  nst = schedule === nothing ? 0 : schedule.nstages
  (schedule === nothing ? st.stage == 0 : 1 <= st.stage <= nst) ||
    throw(ArgumentError("solve!: the checkpoint is at stage $(st.stage); the continuation has $nst stages"))
  Set(keys(st.scales)) == Set((:objective, cnames...)) ||
    throw(ArgumentError("solve!: the checkpoint has functionals $(join(keys(st.scales), ", ")); the problem has " *
                        join((:objective, cnames...), ", ")))
  st.iteration < maxiter || throw(ArgumentError("solve!: the checkpoint is already at iteration $(st.iteration) ≥ maxiter"))
  set_values!(z, st.z)
  # a scale fixed by :initial is restored; a scale given by the user stays
  foreach((F, n) -> (F.scale_mode === :initial && (F.scale[] = getproperty(st.scales, n))), Fs, (:objective, cnames...))
  nothing
end

# One stretch of the run on one problem: from the start (or the state `resume`) to the end of the run, or to a
# rebuild, when it returns the state captured there.
function _segment!(problem, method, opt, resume, isfirst, run, hist, ctx, cont_buf, cont_names, maxiter, on_failure, stop,
                   schedule, checkpoint, post, monitors, discretization, pr, t_call)
  z = problem.z
  cnames = keys(problem.constraints)
  k0 = run.k
  native = _native_split(problem, opt, augmented_lagrangian(method))
  isfirst || (check_problem(method, problem); start_design!(method, problem))
  fo = build_oracle(method, problem)
  fo isa FunctionalOracle && !needs_gradient(method) && (fo.checked = true)   # a zero derivative is a valid step there
  ops = _counters(problem)
  run.cstart = _totals(ops, opt, nothing)
  for i in 1:num_constraints(fo)
    _is_linear(fo, i) && _setup_constraint!(fo, i, ctx)
  end
  # the offsets of the linear constraints of the run that is resumed: computed again they could differ in the last
  # bits; a bound or scale changed by the user changes V beyond rounding, and then the new one is kept
  if resume !== nothing
    for (i, n) in enumerate(cnames)
      (fo.a[i] === nothing || !haskey(resume.linear_offsets, n)) && continue
      Vs = resume.linear_offsets[n]
      if abs(fo.V[i] - Vs) <= _OFFSET_RTOL * max(abs(fo.V[i]), abs(Vs), 1.0)
        fo.V[i] = Vs
      elseif isfirst
        _print_event(pr, "· the linear constraint $n changed since the checkpoint: its offset was $(_g4(Vs)), now " *
                         "$(_g4(fo.V[i])) (a bound, a scale or the domain changed); the new one is used", :yellow)
      end
    end
  end
  set_context!(ctx, :phase, :optimization)
  zk = fo.zk
  copyto!(zk, get_values(z))
  resume === nothing || _check_handled(native, resume, cnames)
  if resume === nothing && feasible_start(method)   # a resumed design is the one the run left
    t_start = isempty(native) ? nothing : _make_feasible!(fo, zk, native[1])
    run.start_scaling = t_start
    # a start feasible up to rounding (t within 1e-6 of 1) is not worth an event
    (t_start === nothing || t_start > 1 - 1e-6) || _print_event(pr, "· the starting design violated the constraint; it was scaled " *
                                            "towards the lower bound by $(round(t_start, sigdigits = 4)) to meet it", :yellow)
  elseif resume === nothing
    run.start_scaling = nothing
    if !isempty(native)                        # the method lowers it (ReactionDiffusion)
      constraint_info(fo, native[1])
      g = constraint(fo, native[1], zk)
      run.start_feasible = !(g > 0)
      g > 0 && _print_event(pr, "· the starting design violates the constraint $(cnames[native[1]]) by $(@sprintf("%.3g", g)) " *
                                "(scaled); it is not made feasible: $(method_label(method)) brings it down", :yellow)
    end
  end
  # after the feasible start: a scale = :initial of a constraint is taken at the design the run starts from
  oracle = length(native) == num_constraints(fo) ? fo : AugmentedLagrangianOracle(fo, augmented_lagrangian(method), native, zk)
  oracle isa AugmentedLagrangianOracle && resume !== nothing && _restore_lagrangian!(oracle, resume, cnames)
  zprev = similar(zk)
  state = init(opt, zk, oracle)
  if stop isa StopCriteria && stop.material_tol !== nothing && !material_available(opt, state)
    stop == default_stop(opt) ||
      throw(ArgumentError("StopCriteria: material_tol needs a method that computes the change of the material " *
                          "(ReactionDiffusion with a Volume constraint over the design domain read through Identity(), " *
                          "Step() or Ersatz()); $(method_label(method)) does not here"))
    stop = _without_material(stop)
    _print_event(pr, "· no change of the material in this problem (no Volume over the design domain read through " *
                     "Identity(), Step() or Ersatz()): the default stop uses the constraints and the objective range", :yellow)
  end
  # after init: the tolerance of a step may depend on the problem (ReactionDiffusion converts it with the scale)
  pr.tols = [i in native ? (is_linear(problem.constraints[i].F) ? _RED_CONSTRAINT : min(_RED_CONSTRAINT, constraint_tol(opt))) :
             augmented_lagrangian(method).constraint_tol for i in 1:length(problem.constraints)]
  if resume !== nothing && resume.memory !== nothing
    if resume.optimizer == string(nameof(typeof(opt)))
      restore_memory!(opt, state, zk, resume.memory)
    else
      _print_event(pr, "· the memory of the optimiser was not restored (checkpoint written by $(resume.optimizer))", :yellow)
    end
  end
  if stop isa StopCriteria && stop.grey_tol !== nothing && isnan(grey_measure(opt, state))
    throw(ArgumentError("StopCriteria: grey_tol needs a method that computes the measure of grey of the design " *
                        "(ReactionDiffusion); $(method_label(method)) does not (use the monitor Grey)"))
  end
  pr.step = step_solves(opt, state) !== nothing
  isfirst && pr.step && resume !== nothing && _unrecorded(resume) &&
    _print_event(pr, "· checkpoint of format version 3: the step solves of its iterations were not recorded (0 in the " *
                     "history)", :yellow)
  evs = setup_events(opt, state, isfirst)
  if evs !== nothing
    foreach(e -> (isfirst || !(e[1] in run.setup)) && _print_event(pr, e[1], e[2]), evs)
    run.setup = String[e[1] for e in evs]
  end
  _set_output!(post, problem)
  isfirst && resume !== nothing && _check_resumed(pr, resume, run, oracle, hist, schedule)
  if !isfirst
    # a rebuild: the forward solve of the next iteration, done now, gives the objective at the rebuilt problem
    post === nothing || (post.problem = problem)
    f = _sync!(oracle)
    fh = hist.objective[hist.n]
    same = isequal(f, fh) ? "identical" : "differs by " * _g(abs(f - fh) / max(abs(fh), floatmin())) * " (relative)"
    _print_event(pr, "· iteration $k0: " * (run.physics_only ? "physics" : "design and physics") * " rebuilt (" * @sprintf("%.2f s", time() - run.tevent) *
                     "); objective at the rebuilt problem: $same", isequal(f, fh) ? :cyan : :yellow)
    pr.tlast = time()                          # the time of the rebuild is not charged to the next row
  elseif post !== nothing
    _post_start!(post, problem, k0, resume !== nothing)
    # a resumed run that starts with a continuation jump: the design of k0 is the one of the previous stage, and
    # solving it now would cost one more forward solve (the first iteration solves it again at the new stage)
    jump_first = schedule !== nothing && run.stage < schedule.nstages && run.stage_iters >= schedule.every
    if post.initial && post.last != k0 && !jump_first
      # a resumed run writes k0 again: files without a collection entry (VTKHDF) keep only the steps before it
      resume !== nothing && (post.resume_upto = k0 - 1)
      # the forward solve of the first iteration, done now (the first step takes it from the value cache)
      if isfinite(_sync!(oracle))
        _postprocess!(post, oracle, hist)
      else
        post.resume_upto = resume === nothing ? nothing : k0      # k0 is not written again: keep it
        _print_event(pr, "· the forward problem does not converge at the starting design: it is not post-processed", :yellow)
      end
    end
  end
  fwd, adj, filters = ops
  resize!(run.zacc, length(zk))
  copyto!(run.zacc, zk)                        # what a failure needs
  status, reason = try
    _iterate!(problem, method, opt, oracle, state, zk, zprev, hist, run, ctx, cont_buf, cont_names, maxiter, on_failure, stop,
              schedule, checkpoint, post, monitors, fwd, adj, filters, pr, discretization)
  catch e
    # OptimizationFailure has written its checkpoint; any other exception (an error in a solve or post function of
    # the user, an interruption) gets one at the last accepted design before it is rethrown
    if !(e isa OptimizationFailure)
      try
        _save_state!(checkpoint, problem, method, opt, nothing, run.zacc, hist, run, cont_names, oracle)
        checkpoint === nothing ||
          _print_event(pr, "✗ $(nameof(typeof(e))) after $(run.k) accepted iterations: checkpoint written at iteration " *
                           "$(run.k) in $(checkpoint.filepath)", :red)
      catch e2
        e2 isa InterruptException || _print_event(pr, checkpoint === nothing ?
          "✗ the state could not be captured after the exception" :
          "✗ the checkpoint could not be written after the exception", :red)
      end
    end
    rethrow()
  end
  if status === :rediscretize                  # the state at the event, memory of the optimiser included
    run.acc = run.acc .+ (_totals(ops, opt, state) .- run.cstart)
    return _save_state!(nothing, problem, method, opt, state, zk, hist, run, cont_names, oracle)
  end

  note = status === :maxiter && stop !== nothing ? maxiter_note(opt, state) : nothing
  note === nothing || (reason = note[1])
  f_final = _sync!(oracle)                     # fields and forward state at the final design
  why = _suspicions(problem, method, opt, state, hist, run, zk, oracle, stop, schedule, pr)
  hint = !all(startswith("OC "), why) && _verdict(problem) !== true      # a real pass of check_consistency: no advice
  _print_end(pr, status, reason, run.k, f_final, _last_monitors(hist, monitors); suspicious = !isempty(why),
             objective = problem.objective)
  _print_values(pr, problem, hist)
  isempty(why) || _print_event(pr, "⚠ suspicious result: " * join(why, "; ") *
                                   (hint ? " · check the derivatives: check_consistency(problem)" : ""),
                               :yellow)
  if status === :maxiter && schedule !== nothing && run.stage < schedule.nstages
    _print_event(pr, "⚠ maxiter cut the continuation in stage $(run.stage) of $(schedule.nstages) (" *
                     join(("$n = $(_g(v[run.stage]))" for (n, v) in zip(schedule.names, schedule.values)), ", ") *
                     "): the last stage was not reached", :yellow)
  end
  status === :converged || _warn_unmet(pr, hist, cnames)
  if status === :maxiter && stop isa StopCriteria && stop.material_tol !== nothing && !isempty(run.material) &&
     maximum(view(run.material, max(1, length(run.material)-stop.material_window+1):length(run.material))) >= stop.material_tol
    _print_event(pr, "⚠ maxiter with the material still changing: M = " * @sprintf("%.2e", run.material[end]) *
                     " (material_tol $(_g_or_e(stop.material_tol))); the design has not settled", :yellow)
  end
  if status === :maxiter && stop isa StopCriteria && stop.objective_range !== nothing && hist.n >= stop.window &&
     !_objective_steady(stop, hist)
    w = view(hist.objective, hist.n-stop.window+1:hist.n)
    _print_event(pr, "⚠ maxiter with the objective range not met: " * @sprintf("%.2e", maximum(w) - minimum(w)) *
                     " over the last $(stop.window) iterations, relative " * @sprintf("%.2e", (maximum(w) - minimum(w)) / maximum(abs, w)) *
                     " (objective_range $(_g_or_e(stop.objective_range))" *
                     (stop.objective_atol === nothing ? "; for an objective that tends to zero give objective_atol)" :
                      ", objective_atol $(_g_or_e(stop.objective_atol)))"), :yellow)
  end
  note === nothing || _print_event(pr, "⚠ " * note[2], :yellow)
  _print_summary(pr, _totals(ops, opt, state) .- run.cstart .+ run.acc, run.k - run.k0, run.events, summary_note(opt, state))
  final = _save_state!(checkpoint, problem, method, opt, state, zk, hist, run, cont_names, oracle)
  if post !== nothing && post.last != run.k && isfinite(f_final)
    set_context!(ctx, :iteration, run.k)       # after a stall, the iteration tried was run.k + 1
    _postprocess!(post, oracle, hist)
  end
  # pending writes finished; a write that fails now is reported, not thrown: the optimisation has finished and its
  # result is returned (decided by Claude, delegated by Jesús, 2026-11-16)
  post === nothing || _post_close!(post; quiet = true)
  lastm(j) = hist.n == 0 ? NaN : hist.multiplier_values[j, hist.n]
  mults = NamedTuple{Tuple(cnames)}(Tuple(final.lagrangian !== nothing && final.handled[n] === :lagrangian ?
                                          final.lagrangian.multipliers[n] : lastm(j) for (j, n) in enumerate(cnames)))
  OptResult(status, reason, run.k, f_final, z, _trim!(hist), time() - t_call, state, run.start_scaling, mults, problem)
end

# A rebuild after the accepted iteration run.k: the writers are closed, the factories called, the new problem checked
function _rediscretize!(d, problem, st, run, post, schedule, checkpoint, pr)
  run.tevent = time()
  ctx = problem.ctx
  new = try
    if post !== nothing
      _post_close!(post)                       # the writers hold the spaces of the old problem
      # the files of this run keep their steps up to k (nothing written yet: an old file is overwritten, as without
      # a rebuild)
      post.resume_upto = (post.last >= 0 || post.resume_upto !== nothing) ? run.k : nothing
    end
    set_context!(ctx, :phase, :setup)
    new = rediscretize(d, problem, st, ctx)
    new isa Optimization || throw(ArgumentError("solve!: rediscretize must return an Optimization"))
    _check_rebuilt(problem, new, d, schedule, run.k)
    new
  catch e
    _keep_event_state!(problem, st, checkpoint, pr, run, e)
    rethrow()
  end
  run.physics_only = new.design === problem.design
  run.events += 1
  new
end

# an error at a rebuild: the state captured there (with the memory of the optimiser) is kept in problem.state[] and,
# with a checkpoint, written, so that a resume continues exactly
function _keep_event_state!(problem, st, checkpoint, pr, run, e)
  problem.state[] = st
  checkpoint === nothing && return nothing
  try
    _write_checkpoint(checkpoint, st)
    _print_event(pr, "✗ $(nameof(typeof(e))) at the rebuild of iteration $(run.k): checkpoint written at iteration " *
                     "$(run.k) in $(checkpoint.filepath)", :red)
  catch e2
    e2 isa InterruptException || _print_event(pr, "✗ the checkpoint could not be written after the exception", :red)
  end
  nothing
end

function _check_rebuilt(old, new, d, schedule, k)
  pre = "solve!: after the rebuild at iteration $k: "
  # a rebuild of the physics only keeps the design of the old problem (rebuild(…; what = :physics))
  if new.design !== old.design
    new.z === old.z && throw(ArgumentError(pre * "design_setup returned the same variables as before: create the spaces " *
                                           "and the variables inside it"))
  end
  new.objective === old.objective && throw(ArgumentError(pre * "physics_setup returned the same objective as before: " *
                                                         "create the functionals inside it"))
  collect(new.z.names) == collect(old.z.names) ||
    throw(ArgumentError(pre * "the blocks of z changed: $(collect(old.z.names)) → $(collect(new.z.names))"))
  length(new.z) == length(old.z) || throw(ArgumentError(pre * "z has $(length(new.z)) values, it had $(length(old.z))"))
  for (n, b, c) in zip(new.z.names, new.z.blocks, old.z.blocks)
    nb, nc = b.zone === nothing ? 0 : b.zone.ncells, c.zone === nothing ? 0 : c.zone.ncells
    nb == nc || throw(ArgumentError(pre * "$n has $nb frozen cells, it had $nc"))
  end
  keys(new.constraints) == keys(old.constraints) ||
    throw(ArgumentError(pre * "the constraints changed: ($(join(keys(old.constraints), ", "))) → " *
                        "($(join(keys(new.constraints), ", "))); the factories must return the same names in the same order"))
  for n in keys(new.constraints)
    a, b = old.constraints[n], new.constraints[n]
    b.F === a.F && throw(ArgumentError(pre * "physics_setup returned the same constraint $n as before: create the " *
                                       "functionals inside it"))
    (isequal(a.lo, b.lo) && isequal(a.hi, b.hi)) || throw(ArgumentError(pre * "the bounds of the constraint $n changed"))
    is_linear(a.F) == is_linear(b.F) || throw(ArgumentError(pre * "the constraint $n changed between linear and nonlinear"))
    _scale_mode(a.F) === _scale_mode(b.F) || throw(ArgumentError(pre * "the scale of the constraint $n changed its kind"))
  end
  _scale_mode(old.objective) === _scale_mode(new.objective) ||
    throw(ArgumentError(pre * "the scale of the objective changed its kind"))
  m(p) = keys(get(p.physics, :monitors, (;)))
  m(new) == m(old) || throw(ArgumentError(pre * "the monitors changed: ($(join(m(old), ", "))) → ($(join(m(new), ", ")))"))
  haskey(new.physics, :output) == haskey(old.physics, :output) ||
    throw(ArgumentError(pre * "physics_setup " * (haskey(old.physics, :output) ? "no longer returns" : "now returns") * " output"))
  if schedule !== nothing
    projs = _projections(new)
    for (n, o) in zip(schedule.names, schedule.objects)
      o isa TanhProjection && !any(p -> p === o, projs) &&
        throw(ArgumentError(pre * "the TanhProjection continued as $n is not in the maps of the rebuilt physical fields: " *
                            "create it once, outside physics_setup, and use that object inside"))
    end
  end
  nothing
end

_scale_mode(F::Functional) = F.scale_mode
_scale_mode(F) = nothing

# the projections in the chains x → θ of the functionals of a problem
function _projections(p)
  out = TanhProjection[]
  for F in (p.objective, (c.F for c in p.constraints)...)
    θ = try
      physical_fields(F)
    catch
      continue
    end
    θ isa PhysicalFields || continue
    for ch in getfield(θ, :chains), s in ch
      s isa TanhStage && push!(out, s.h)
    end
  end
  out
end

# the optimiser's own continued parameters, given back when solve! returns or throws
_restorer(opt) = () -> nothing
_restorer(opt::OC) = (move0 = opt.move; () -> set_move!(opt, move0))

# The constraints the optimiser treats itself (native, see `handles`): `lag.native = :auto` takes, in the order of the
# problem, the first ones it handles (up to `max_native`); a tuple of names takes those. The others go to the augmented
# Lagrangian. Decided before anything is solved: whether a constraint is handled does not depend on its scale.
function _native_split(problem, opt, lag)
  infos = map(problem.constraints) do c
    r = _reference(c)
    ConstraintInfo(c.lo - r, c.hi - r; linear = is_linear(c.F), design_only = is_design_only(c.F))
  end
  names = collect(keys(problem.constraints))
  native = Int[]
  if lag.native === :auto
    native = _auto_native(opt, problem, infos, names)
  else
    allunique(lag.native) || throw(ArgumentError("AugmentedLagrangian: native repeats a name"))
    for n in lag.native
      i = findfirst(==(n), names)
      i === nothing && throw(ArgumentError("AugmentedLagrangian: native names $n, which is not a constraint of the problem"))
      handles(opt, infos[i]) || throw(ArgumentError("AugmentedLagrangian: $(nameof(typeof(opt))) does not treat the " *
        "constraint $n itself (see HyperShape.Optimizers.handles)"))
      push!(native, i)
    end
    length(native) <= max_native(opt) ||
      throw(ArgumentError("AugmentedLagrangian: $(nameof(typeof(opt))) treats at most $(max_native(opt)) constraint(s) itself"))
  end
  requires_native(opt) && !isempty(names) && isempty(native) &&
    throw(ArgumentError("solve!: $(nameof(typeof(opt))) needs one constraint F ≤ max that solves no state (the volume) of its own; " *
                        "use SiMPL, or keep that constraint native"))
  native
end

# the constraints the optimiser takes when `native = :auto`: in the order of the problem, the first ones it handles
function _auto_native(opt, problem, infos, names)
  native = Int[]
  for (i, info) in enumerate(infos)
    length(native) < max_native(opt) && handles(opt, info) && push!(native, i)
  end
  native
end

# a run that ends (maxiter, stall) with a constraint violated beyond its tolerance says which
function _warn_unmet(pr, hist, cnames)
  (hist.n == 0 || isempty(pr.tols)) && return nothing
  bad = [string(n) for (j, n) in enumerate(cnames) if hist.violation_values[j, hist.n] > pr.tols[j]]
  isempty(bad) || _print_event(pr, "⚠ constraints not met to their tolerance at the last design: " * join(bad, ", "), :yellow)
  nothing
end

# The augmented Lagrangian over the FunctionalOracle: what the loop asks of the oracle of the problem
_fo(o::FunctionalOracle) = o
_fo(al::AugmentedLagrangianOracle) = al.inner
_sync!(al::AugmentedLagrangianOracle) = _sync!(al.inner)
_invalidate_snapshot!(al::AugmentedLagrangianOracle) = (al.snap_valid = false; _invalidate_snapshot!(al.inner); al)
_postprocess!(post::OptPostProcessor, al::AugmentedLagrangianOracle, hist) = _postprocess!(post, al.inner, hist)
_constraint_values(al::AugmentedLagrangianOracle, zk) = _constraint_values(al.inner, zk)
# the objective of the problem at the last objective call (the augmented one adds the terms of the constraints)
_problem_objective(::FunctionalOracle, f) = f
_problem_objective(al::AugmentedLagrangianOracle, f) = al.f
# the multipliers of the native constraints from the optimiser, λ of the others
_multipliers(al::AugmentedLagrangianOracle{O}, info) where {O<:FunctionalOracle{J,C}} where {J,C} =
  ntuple(i -> (j = findfirst(==(i), al.native); j === nothing ? al.λ[i] :
               j <= length(info.multipliers) ? info.multipliers[j] : NaN), Val(fieldcount(C)))
_penalties(o::FunctionalOracle{J,C}) where {J,C} = ntuple(_ -> NaN, Val(fieldcount(C)))
_penalties(al::AugmentedLagrangianOracle{O}) where {O<:FunctionalOracle{J,C}} where {J,C} = ntuple(i -> al.μ[i], Val(fieldcount(C)))
_violations(o, vals) = ntuple(i -> violation(constraint_info(_fo(o), i), vals[i]), length(vals))
_violations(al::AugmentedLagrangianOracle, vals) = ntuple(i -> violation(al.infos[i], vals[i]), length(vals))

# with a nonlinear native constraint, convergence needs it met to the tolerance of the optimiser; the constraints of
# the augmented Lagrangian, to its tolerance
# (OC and SiMPL meet a linear native constraint at every step; a step that may leave it violated on purpose, as
# ReactionDiffusion with a target lowered per iteration, says so with `_checks_linear_native`)
_checks_linear_native(::Optimizer) = false
_constraints_met(o::FunctionalOracle, info, opt, viols) =
  (!_checks_linear_native(opt) && !any(i -> o.a[i] === nothing, 1:num_constraints(o))) || violation(info) <= constraint_tol(opt)
function _constraints_met(al::AugmentedLagrangianOracle, info, opt, viols)
  fo = al.inner
  (_checks_linear_native(opt) || any(i -> fo.a[i] === nothing, al.native)) && violation(info) > constraint_tol(opt) && return false
  all(i -> viols[i] <= al.tol, al.absorbed)
end

# multipliers and penalties of a checkpoint, by name; the split native/augmented Lagrangian must be the same
function _check_handled(native, resume, cnames)
  handled = resume.handled
  for (i, n) in enumerate(cnames)
    want = i in native ? :native : :lagrangian
    get(handled, n, want) == want || throw(ArgumentError("solve!: the checkpoint treats the constraint $n as " *
      "$(handled[n]); now it would be $want (change native in AugmentedLagrangian to match)"))
  end
end

function _restore_lagrangian!(al::AugmentedLagrangianOracle, resume, cnames)
  r = resume.lagrangian
  r === nothing && return al
  for i in al.absorbed
    n = cnames[i]
    haskey(r.multipliers, n) || throw(ArgumentError("solve!: the checkpoint has no multiplier for the constraint $n"))
    al.λ[i] = r.multipliers[n]
    al.μ[i] = r.penalties[n]
    al.vref[i] = r.penalty_reference[n]
  end
  al.updates = r.updates
  al
end

# A start that violates the constraint is scaled towards the lower bound, z = lb + t (z - lb), so that it holds (with
# equality for a linear constraint, -1e-6 ≤ g ≤ 0 for a nonlinear one): the pattern of the design is kept, the bounds
# hold, and optimisers that need a feasible start (SiMPL) can start.
function _make_feasible!(o, zk, i = 1)
  num_constraints(o) == 0 && return nothing
  o.a[i] === nothing && return _make_feasible_nonlinear!(o, zk, i)
  a, V = o.a[i], o.V[i]
  az = dot(a, zk)
  az - V <= 1e-12 * max(abs(V), 1.0) && return nothing
  alb = dot(a, o.lb)
  (all(>=(0), a) && alb < V) ||
    throw(ArgumentError("Optimization: the linear constraint cannot be met within the bounds (aᵀlb ≥ V or a has negative entries)" *
                        _zone_hint(o)))
  t = (V - alb) / (az - alb)
  @. zk = ifelse(a > 0, o.lb + t * (zk - o.lb), zk)     # entries outside the constraint are left as they are
  set_values!(o.z, zk)
  t
end

# t by regula falsi (Illinois) on g(lb + t (z - lb)) = -tol/2 in (0, 1], on the entries the constraint depends on (a
# nonzero derivative at the start); each evaluation costs the filter solves
function _make_feasible_nonlinear!(o, zk, i = 1; tol = 1e-6, maxit = 60)
  g1 = constraint(o, i, zk)
  isfinite(g1) || throw(ArgumentError("Optimization: the constraint is not finite at the starting design"))
  g1 <= 0 && return nothing
  # entries the constraint depends on: nonzero derivative at the start or at the middle of the bounds (a saturated
  # projection gives exact zeros where the constraint still depends on the entry)
  acts = constraint_gradient!(similar(zk), o, i, zk) .!= 0
  zmid = (o.lb .+ o.ub) ./ 2
  constraint(o, i, zmid)
  acts .|= constraint_gradient!(similar(zk), o, i, zmid) .!= 0
  constraint(o, i, zk)
  z0 = copy(zk)
  zt = similar(zk)
  gt(t) = (@. zt = ifelse(acts, o.lb + t * (z0 - o.lb), z0); constraint(o, i, zt) + tol / 2)
  t0, t1 = 0.0, 1.0
  h0, h1 = gt(t0), g1 + tol / 2
  h0 < 0 || throw(ArgumentError("Optimization: the constraint cannot be met within the bounds (it is violated at the lower bound)" *
                                _zone_hint(o)))
  t, side = t0, 0
  for _ in 1:maxit
    t = (t0 * h1 - t1 * h0) / (h1 - h0)
    h = gt(t)
    abs(h) <= tol / 2 && break
    if h > 0
      t1, h1 = t, h
      side == -1 && (h0 /= 2)
      side = -1
    else
      t0, h0 = t, h
      side == 1 && (h1 /= 2)
      side = 1
    end
  end
  constraint(o, i, zt) <= 0 || (t = t0; @. zt = ifelse(acts, o.lb + t * (z0 - o.lb), z0))   # end on the feasible side
  copyto!(zk, zt)
  set_values!(o.z, zk)
  t
end

_zone_hint(o) = any(b -> b.zone !== nothing, o.z.blocks) ?
  "; the frozen zones count as material: is their volume above the bound?" : ""

mutable struct _LoopState
  k::Int
  stage::Int
  stage_iters::Int
  stage_start::Int    # history length when the current stage started
  cstart::NTuple{4,Int}   # solve counters (forward, adjoint, filter, step) at the start of the current problem (a rebuild starts again)
  k0::Int                 # iterations done before the call (resume)
  zacc::Vector{Float64}   # the last accepted design (for a checkpoint after an unexpected exception)
  acc::NTuple{4,Int}      # solves of the problems replaced by rebuilds
  events::Int             # rebuilds of the run (those of a resumed checkpoint included)
  kind::String            # the discretisation, for the checkpoint
  physics_only::Bool      # the last rebuild kept the design
  tevent::Float64         # time the current rebuild started
  start_scaling::Union{Nothing,Float64}   # the factor of a scaled start (first stretch)
  phase::Vector{Float64}  # phase_change of the accepted iterations of the current stage of this call
  material::Vector{Float64}   # material_change of the accepted iterations in a row with the constraints met
  streak::Int             # accepted iterations in a row with the constraints met (in this stage)
  default_stop::Bool      # the stop is the default one (stop_allowed of the optimiser applies)
  setup::Vector{String}   # the setup events of the optimiser at the last segment (a rebuild prints only new ones)
  fingerprint::Dict{String,String}   # the problem described by name, at the start of the call (see _FINGERPRINTS)
  start_feasible::Bool    # the starting design of the call met the native constraint (as given, or once scaled)
end

function _fail(msg, problem, method, opt, state, oracle, zk, hist, run, cont_names, checkpoint, pr, ops, post)
  synced = try
    isfinite(_sync!(oracle))                   # fields and forward state at the last accepted design
  catch e
    e isa InterruptException && rethrow()
    false
  end
  synced || (msg *= _states_status(ops[1]) === :ok ? " (the objective is not finite at the last accepted design either)" :
                                                       " (the forward state could not be solved again at the last accepted design)")
  _print_failure(pr, msg, run.k)
  _print_summary(pr, _totals(ops, opt, state) .- run.cstart .+ run.acc, run.k - run.k0, run.events)
  _save_state!(checkpoint, problem, method, opt, nothing, zk, hist, run, cont_names, oracle)
  if synced && post !== nothing && post.last != run.k
    set_context!(problem.ctx, :iteration, run.k)
    try
      _postprocess!(post, oracle, hist)
    catch e
      e isa InterruptException && rethrow()
      _print_event(pr, "✗ the post-processing of the last accepted design threw: " * first(sprint(showerror, e), 300), :red)
    end
  end
  throw(OptimizationFailure(msg, _history_copy(hist), run.k))
end

function _iterate!(problem, method, opt, oracle, state, zk, zprev, hist, run, ctx, cont_buf, cont_names, maxiter, on_failure,
                   stop, schedule, checkpoint, post, monitors, fwd, adj, filters, pr, discretization)
  fail(msg) = _fail(msg, problem, method, opt, state, oracle, zk, hist, run, cont_names, checkpoint, pr, (fwd, adj, filters), post)
  while run.k < maxiter
    k = run.k + 1
    set_context!(ctx, :iteration, k)
    set_context!(ctx, :attempt, 1)
    set_context!(ctx, :trial, 0)
    jumped = false
    if schedule !== nothing && run.stage < schedule.nstages && run.stage_iters >= schedule.every
      jumped = true
      set_context!(ctx, :continuation, _apply_stage!(schedule, run.stage + 1, cont_buf))
      _invalidate_snapshot!(oracle)
      reset!(opt, state)
      _print_jump(pr, schedule, run.stage + 1)
    end
    copyto!(zprev, zk)
    c0 = (_count(fwd), _count(adj), _count(filters))
    s0 = _step_count(opt, state)
    info = nothing
    f_acc = NaN
    stalled = false
    while true
      info = try
        step!(opt, state, zk, oracle, ctx)
      catch e
        e isa OptimizationFailure || rethrow()
        jumped && _undo_jump!(schedule, run, ctx, cont_buf, opt, state, oracle)
        fail(e.msg)
      end
      if !info.accepted
        if !isfinite(info.f)
          jumped && _undo_jump!(schedule, run, ctx, cont_buf, opt, state, oracle)
          where = k == 1 ? " (first iteration)" : jumped ? " (right after a continuation jump)" : ""
          fail(_nonfinite_text(fwd, "the objective is not finite at the current design", where))
        elseif isfinite(info.f_new)
          stalled = true
          break
        else
          jumped && _undo_jump!(schedule, run, ctx, cont_buf, opt, state, oracle)
          fail(_states_status(fwd) === :ok ?
               "the optimiser found no step: a functional (the objective or a constraint) is not finite at the designs " *
               "it tried although the forward states converged" :
               "the optimiser found no step at which the forward problem converges")
        end
      end
      f_acc = objective(oracle, zk)
      isfinite(f_acc) && (f_acc = _problem_objective(oracle, f_acc); break)
      copyto!(zk, zprev)
      if ctx.attempt >= on_failure.max_attempts
        jumped && _undo_jump!(schedule, run, ctx, cont_buf, opt, state, oracle)
        fail("the forward problem did not converge at the $(on_failure.max_attempts) designs proposed in iteration $k")
      end
      shrink!(opt, state, on_failure.shrink)
      set_context!(ctx, :attempt, ctx.attempt + 1)
      _print_event(pr, "✗ iteration $k: the forward problem did not converge at the proposed design; step shrunk by " *
                       "$(on_failure.shrink), attempt $(ctx.attempt) of $(on_failure.max_attempts)", :red)
    end
    if stalled
      jumped && (run.stage += 1; run.stage_iters = 0; run.stage_start = hist.n)
      # no step at this β: the stage has converged; go to the next one, or stop in the last
      (schedule === nothing || run.stage == schedule.nstages) && return :stalled, nothing
      _print_event(pr, "· no acceptable step in stage $(run.stage): the stage ends", :yellow)
      pr.tlast = time()                        # the time of the stalled trial is not charged to the next row
      run.stage_iters = schedule.every
      continue
    end
    if jumped
      run.stage += 1
      run.stage_iters = 0
      run.stage_start = hist.n
      empty!(run.phase)
      empty!(run.material)
      run.streak = 0
    end
    if stop isa StopCriteria && (stop.kkt_tol !== nothing || stop.kkt_rtol !== nothing) && isnan(info.kkt)
      throw(ArgumentError("StopCriteria: kkt needs an optimiser that computes an optimality measure ($(nameof(typeof(opt))) does not)"))
    end
    if stop isa StopCriteria && (stop.stationarity_tol !== nothing || stop.stationarity_rtol !== nothing) && isnan(info.stationarity)
      throw(ArgumentError("StopCriteria: stationarity needs an optimiser that computes it ($(nameof(typeof(opt))) " *
                          "returned NaN: it does not compute it, or its gradient is not finite)"))
    end
    pc = phase_change(opt, state)
    if stop isa StopCriteria && stop.phase_tol !== nothing && isnan(pc)
      throw(ArgumentError("StopCriteria: phase_tol needs a method whose design goes through an interface map " *
                          "(ReactionDiffusion with Step() or Ersatz()); $(method_label(method)) has no phases here"))
    end
    push!(run.phase, pc)
    mc = material_change(opt, state)
    if stop isa StopCriteria && stop.material_tol !== nothing && isnan(mc)
      throw(ArgumentError("StopCriteria: material_tol needs a method that computes the change of the material " *
                          "(ReactionDiffusion with a Volume constraint read through Identity(), Step() or Ersatz()); " *
                          "$(method_label(method)) does not here"))
    end
    run.k = k
    copyto!(run.zacc, zk)                      # with run.k: a checkpoint after an exception matches them
    run.stage_iters += 1
    c1 = (_count(fwd), _count(adj), _count(filters))
    ns = _step_count(opt, state) - s0
    row = (k, f_acc, info.kkt, info.stationarity, info.change, info.step, ctx.attempt, c1[1] - c0[1], c1[2] - c0[2],
           c1[3] - c0[3])
    cvals = _constraint_values(oracle, zk)
    viols = _violations(oracle, cvals)
    mults, pens = _multipliers(oracle, info), _penalties(oracle)      # those of the step, before the update
    # the multipliers of the augmented Lagrangian, from the accepted design (before anything of the user can throw,
    # so that a checkpoint written after a failure has them); the optimiser keeps its step size
    end_iteration!(oracle, zk) && objective_changed!(opt, state)
    mvals = try
      map(_monitor, keys(monitors), values(monitors))
    catch e
      e isa InterruptException && rethrow()
      _record!(hist, row, cvals, mults, map(_ -> NaN, values(monitors)), cont_buf, viols, pens, ns)
      fail("a monitor threw at iteration $k: " * first(sprint(showerror, e), 300))
    end
    _record!(hist, row, cvals, mults, mvals, cont_buf, viols, pens, ns)
    _print_row(pr, hist)
    met = _constraints_met(oracle, info, opt, viols)
    run.streak = met ? run.streak + 1 : 0
    met ? push!(run.material, mc) : empty!(run.material)
    evs = iteration_events!(opt, state, k, maxiter, met, f_acc)
    evs === nothing || foreach(e -> _print_event(pr, e[1], e[2]), evs)
    gr = (stop isa StopCriteria && stop.grey_tol !== nothing) ? grey_measure(opt, state) : NaN
    r = _stop_decision(stop, info, hist, run.stage_start, ctx, run.phase, run.material, run.streak, gr)
    # convergence also needs the constraints met to their tolerances
    (r !== nothing && !_constraints_met(oracle, info, opt, viols)) && (r = nothing)
    (r !== nothing && run.default_stop && !stop_allowed(opt, state, k)) && (r = nothing)
    done = false
    if r !== nothing
      if schedule === nothing || run.stage == schedule.nstages
        done = true
      elseif schedule.close_early
        run.stage_iters = schedule.every       # end of the stage: jump at the next iteration
      end
    end
    checkpoint === nothing || k % checkpoint.every == 0 &&
      _save_state!(checkpoint, problem, method, opt, state, zk, hist, run, cont_names, oracle)
    # after the checkpoint: an error of the driver does not lose it
    post !== nothing && _post_due(post, k) && _postprocess!(post, oracle, hist)
    done && return :converged, r
    # a rebuild of the problem after this iteration (never after the last one)
    k < maxiter && due(discretization, k, info, hist, ctx) && return :rediscretize, nothing
  end
  :maxiter, nothing
end

# a jump whose first design fails: back to the previous stage, so the checkpoint and β match the last accepted design
function _undo_jump!(schedule, run, ctx, cont_buf, opt, state, oracle)
  set_context!(ctx, :continuation, _apply_stage!(schedule, run.stage, cont_buf))
  _invalidate_snapshot!(oracle)
  reset!(opt, state)
  nothing
end

# first finite entry of v[1:n] (NaN if none): the reference of the relative criteria
function _first_finite(v, n)
  for i in 1:n
    isfinite(v[i]) && return v[i]
  end
  NaN
end

# ---------------------------------------------------------------------------------------------------------------
# Checks of the setup and of the result (robustness): errors on setups that cannot work, events and a ⚠ closing
# line on runs whose result is suspicious. None of them changes a result.

_g4(x) = isfinite(x) ? string(round(x; sigdigits = 4)) : string(x)

# A continued Parameter must be read through a declared dependency (`depends` of an operator, `parameters` of a
# PointwiseMap or of a Functional), by the method itself (ReactionDiffusion(; τ = p)), by a monitor or by a solve
# function of the user that captures it (it then reads it itself): otherwise nothing notices its
# change and the states, fields or values stay those of the previous stage (values that do not change are accepted:
# a schedule used only for its stages)
function _check_continued(problem, method, schedule, monitors = (;))
  for (n, o, v) in zip(schedule.names, schedule.objects, schedule.values)
    (o isa Parameter && !allequal(v)) || continue        # constant values (a schedule of stages only) change nothing
    (_declared_in(problem, o, values(monitors)) || _reads(method, o, 4)) && continue
    throw(ArgumentError("solve!: the Parameter continued as $n is not a dependency of any operator, map, functional or " *
                        "monitor of the problem, nor a parameter of the method or captured by a solve function: nothing " *
                        "would notice its change. Declare it where it is read: StateOperator(model, (θ, $n)) (or depends " *
                        "of a LinearOperator or an AdjointProblem) when a weak form reads it, PointwiseMap(f, df; " *
                        "parameters = ($n,)) for a map, Functional(…; parameters = ($n,)) for a functional"))
  end
  nothing
end

function _declared_in(problem, p, extra = ())
  seen = Any[]
  stack = Any[problem.objective, (c.F for c in problem.constraints)..., extra...]
  while !isempty(stack)
    o = pop!(stack)
    o === p && return true
    any(x -> x === o, seen) && continue
    push!(seen, o)
    if o isa Functional
      append!(stack, o.parameters)
      push!(stack, o.θ)
      o.S === nothing || push!(stack, o.S)
    elseif o isa StateOperator
      append!(stack, o.depends)
      _reads(o.solve, p, 2) && return true                  # a solve function of the user that captures it
      o.adjoint === nothing || o.adjoint.op isa LinearOperator && push!(stack, o.adjoint.op)
    elseif o isa LinearOperator
      append!(stack, o.depends)
      _reads(o.solve, p, 2) && return true
    elseif o isa PhysicalFields
      for ch in getfield(o, :chains), st in ch
        st isa PointwiseStage && append!(stack, st.map.parameters)
        st isa FilterStage && push!(stack, st.op)
      end
    elseif !(o isa Parameter)
      _reads(o, p, 3) && return true                        # a monitor of the user (or another object) that holds it
    end
  end
  false
end

# whether the object (a method and its fields, a few levels down) holds p
_reads(x, p, depth) = x === p || (depth > 0 && _reads_fields(x, p, depth))
function _reads_fields(x, p, depth)
  (x isa Union{Number,AbstractString,Symbol,Module,AbstractArray,AbstractDict} || x === nothing) && return false
  x isa Union{Tuple,NamedTuple} && return any(y -> _reads(y, p, depth - 1), x)
  isstructtype(typeof(x)) || return false
  for i in 1:nfields(x)
    isdefined(x, i) && _reads(getfield(x, i), p, depth - 1) && return true
  end
  false
end

# The problem described by name, as text (see OptState): what a resume compares with the problem it is given. The
# values of a continuation and of the projections it continues depend on the stage, so only the schedule is kept.
function _fingerprint(problem, method, schedule)
  fp = Dict{String,String}()
  fp["method"] = method_label(method) * " " * _describe(stepper(method), 2)
  fp["augmented Lagrangian"] = _describe(augmented_lagrangian(method), 2)
  ml = metric_label(method)
  ml === nothing || (fp["metric"] = ml)
  for (n, b) in zip(problem.z.names, problem.z.blocks)
    fp["bounds of $n"] = "($(_g4(b.lb)), $(_g4(b.ub)))"
  end
  sc(F) = !(F isa Functional) ? "" : F.scale_mode === :initial ? "scale :initial" : "scale $(_g4(get_scale(F)))"
  fp["objective"] = sc(problem.objective)
  for (n, c) in pairs(problem.constraints)
    fp["constraint $n"] = "in [$(_g4(c.lo)), $(_g4(c.hi))], " * (is_linear(c.F) ? "linear" : "nonlinear") *
                          (is_volume(c.F) ? ", Vmax $(_g4(c.F.J.vmax))" : "") * ", " * sc(c.F)
  end
  if schedule !== nothing
    for (n, v) in zip(schedule.names, schedule.values)
      fp["continuation $n"] = join((_g(x) for x in v), " → ") * " every $(schedule.every)"
    end
  end
  continued = schedule === nothing ? () : schedule.objects
  projs = [p for p in unique(objectid, _projections(problem)) if !any(o -> o === p, continued)]
  isempty(projs) || (fp["projections"] = join(("TanhProjection(β = $(_g4(p.β)), η = $(_g4(p.η)))" for p in projs), ", "))
  fp
end

# the parameters of an object (a step, an augmented Lagrangian) as text: numbers, symbols, Parameters and small
# objects of numbers, `depth` levels down; functions, references, arrays and the rest by their type alone
function _describe(x, depth)
  x === nothing && return "nothing"
  x isa Bool && return string(x)
  x isa Real && return _g4(Float64(x))
  x isa Symbol && return repr(x)
  x isa AbstractString && return repr(x)
  x isa Parameter && return "Parameter($(_g4(x[])))"
  x isa Tuple && return "(" * join((_describe(y, depth - 1) for y in x), ", ") * ")"
  (x isa Union{Function,Base.RefValue,AbstractArray,AbstractDict,Module} || depth <= 0 || !isstructtype(typeof(x))) &&
    return string(nameof(typeof(x)))
  parts = String[]
  for f in fieldnames(typeof(x))
    isdefined(x, f) || continue
    v = getfield(x, f)
    v isa Union{Function,Base.RefValue,AbstractArray,AbstractDict} && continue
    push!(parts, "$f = $(_describe(v, depth - 1))")
  end
  string(nameof(typeof(x))) * "(" * join(parts, ", ") * ")"
end

# A run resumed from a checkpoint (or problem.state[]): each difference of the fingerprint, and the objective at the
# restored design against the last row of the history (the forward solve of the first iteration, done now: the step
# takes it from the value cache; not when the run resumes with a continuation jump, whose first design is solved at
# the next stage)
function _check_resumed(pr, st, run, oracle, hist, schedule)
  old, new = _fingerprint_of(st), run.fingerprint
  if !isempty(old)
    for k in sort!(collect(union(keys(old), keys(new))))
      a, b = get(old, k, "—"), get(new, k, "—")
      a == b || _print_event(pr, "· changed since the checkpoint (its $k): $a → $b", :yellow)
    end
  end
  hist.n == 0 && return nothing
  schedule !== nothing && run.stage < schedule.nstages && run.stage_iters >= schedule.every && return nothing
  f = _sync!(oracle)
  fh = hist.objective[hist.n]
  (isfinite(f) && isfinite(fh)) || return nothing
  d = abs(f - fh) / max(abs(fh), floatmin())
  d > 1e-6 && _print_event(pr, "· the objective at the resumed design is " * @sprintf("%.6e", f) * "; the checkpoint " *
                               "recorded " * @sprintf("%.6e", fh) * " (relative difference " * @sprintf("%.1e", d) *
                               "): the problem has changed since the checkpoint", :yellow)
  nothing
end

# A second solve! on a problem: what it inherits from the previous run
function _inherited_text(problem, st, cont_names)
  parts = String[]
  same = length(st.z) == length(problem.z) && get_values(problem.z) == st.z
  push!(parts, same ? "z starts from its last design" : "z was changed since")
  Fs = (objective = problem.objective, map(c -> c.F, problem.constraints)...)
  sc = ["$n $(_g4(get_scale(F)))" for (n, F) in pairs(Fs) if F isa Functional && F.scale_mode === :initial && isfinite(get_scale(F))]
  isempty(sc) || push!(parts, "scale = :initial fixed then: " * join(sc, ", "))
  h = st.history
  if h.n > 0
    left = ["$n = $(_g(h.continuation_values[j, h.n]))" for (j, n) in enumerate(st.continuation) if !(n in cont_names)]
    isempty(left) || push!(parts, "continued then and left at their last values: " * join(left, ", "))
  end
  "· solve! ran before on this problem (it ended at iteration $(st.iteration)): " * join(parts, "; ") *
    " (resume = problem.state[] continues that run instead)"
end

# maxiter that ends before the last stage of the continuation (stages of `every` iterations; earlier only if a stage
# ends early)
function _announce_cut(pr, schedule, run, maxiter)
  first_last = run.k + schedule.every * (schedule.nstages - run.stage) - run.stage_iters + 1
  first_last > maxiter && schedule.nstages > run.stage &&
    _print_event(pr, "· maxiter $maxiter ends before the last stage of the continuation: stage $(schedule.nstages) starts " *
                     "at iteration $first_last (earlier only if a stage ends early)", :yellow)
  nothing
end

# the share of the derivative that OC dropped at its first step (NaN for other optimisers)
_clipped(opt, state) = NaN
_clipped(::OC, s::OCState) = s.clip
const _OC_CLIPPED = 0.05

function iteration_events!(::OC, s::OCState, k, maxiter, met, f)
  (s.told || !(s.clip > _OC_CLIPPED)) && return nothing
  s.told = true
  [("· OC drops $(round(Int, 100 * s.clip)) % of the derivative at its first step (its positive part: the objective " *
    "is not monotone); OC is a heuristic for monotone objectives (compliance) and its result may not be stationary: " *
    "SiMPL is the safe choice", :yellow)]
end

# Reasons to distrust a finished run (cost: one pass over z and the history). Each is a short text; the closing line
# is ⚠ when there is one.
function _suspicions(problem, method, opt, state, hist, run, zk, oracle, stop, schedule, pr)
  out = String[]
  n = hist.n
  n == 0 && return out
  f = hist.objective
  # the objective ended above its first value (from a feasible starting design, and the first row feasible too; with a
  # continuation, the first value of the last stage: the objective changes with the stage)
  i0 = schedule === nothing ? 1 : run.stage_start + 1
  if i0 <= n && isfinite(f[i0]) && isfinite(f[n]) && f[n] - f[i0] > 1e-3 * abs(f[i0]) &&
     (i0 > 1 || run === nothing || run.start_feasible) &&
     all(j -> hist.violation_values[j, i0] <= pr.tols[j], eachindex(pr.tols))
    push!(out, "the objective ended above its first value" * (i0 == 1 ? "" : " in the last stage") * " (" *
               @sprintf("%.3e", f[n]) * " against " * @sprintf("%.3e", f[i0]) * ")")
  end
  # an objective exactly zero, or constant while the design changes (not through Step(), which is piecewise constant)
  w = min(n, stop isa StopCriteria ? stop.window : 10)
  if w >= 2
    win = view(f, n-w+1:n)
    if all(iszero, win)
      # ReactionDiffusion takes a zero sensitivity as diffusion (or the well) alone: an objective zero on purpose
      needs_gradient(method) && push!(out, "the objective is exactly zero over the last $w iterations (does it read the state? a load on a tag " *
                 "without faces?)")
    elseif all(==(win[1]), win) && any(c -> !(c == 0), view(hist.change, n-w+2:n)) && _differentiable(problem)
      push!(out, "the objective did not change over the last $w iterations while the design did")
    end
  end
  # the whole design at one bound: never the optimum of a problem with a constraint
  if !isempty(problem.constraints)
    lb, ub = bounds(oracle)
    bc = Broadcast.broadcasted
    if all(Broadcast.instantiate(bc((x, l, u) -> x <= l + 1e-9 * (u - l), zk, lb, ub)))
      push!(out, "every design variable is at its lower bound")
    elseif all(Broadcast.instantiate(bc((x, l, u) -> x >= u - 1e-9 * (u - l), zk, lb, ub)))
      push!(out, "every design variable is at its upper bound")
    end
  end
  c = _clipped(opt, state)
  c > _OC_CLIPPED && push!(out, "OC dropped $(round(Int, 100 * c)) % of the derivative at its first step (the objective " *
                                "is not monotone): its result may not be stationary; SiMPL is the safe choice")
  out
end

_differentiable(problem) =
  all(F -> (θ = physical_fields(F); !(θ isa PhysicalFields) || is_differentiable(θ)),
      (problem.objective, (c.F for c in problem.constraints)...))

# The forward states after a non-finite objective: :ok (converged with finite values: the functional itself returned
# NaN or Inf), :nonfinite (converged, as a linear state always is, but with values that are not finite: a linear solve
# that failed) or :failed (a state did not converge)
function _states_status(fwd)
  all(is_converged, fwd) || return :failed
  all(S -> _finite_state(S), fwd) ? :ok : :nonfinite
end
_finite_state(S) = (v = try get_free_dof_values(get_state(S)) catch; nothing end; v === nothing || all(isfinite, v))
function _nonfinite_text(fwd, what, where)
  st = _states_status(fwd)
  st === :ok ? what * " although its forward state converged: a functional returned NaN or Inf" * where :
  st === :nonfinite ? what * ": the forward state has values that are not finite (a linear solve failed?)" * where :
                      "the forward problem does not converge at the current design" * where
end

# the checks done once per run (scale = :initial at rounding level, the symmetry of SymmetricState()) start again:
# a resumed run and a second solve! check again
function _reset_checks!(problem)
  for F in (problem.objective, (c.F for c in problem.constraints)...)
    F isa Functional && (F.checked[] = false)
    for S in responses(F)
      S isa StateOperator && S.adjoint !== nothing && (S.adjoint.symmetry_checked = false)
    end
  end
  nothing
end
