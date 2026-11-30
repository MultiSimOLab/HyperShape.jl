# Reaction–diffusion method: an implicit step of a reaction–diffusion equation for a level set (or a density), with
# the volume met exactly at every step by a scalar multiplier (Choi et al. 2011, Yamada et al. 2010, Otomori et al.
# 2015, Kim et al. 2020, Cui et al. 2023 for the exact multiplier).

# ---------------------------------------------------------------------------------------------------------------
# Normalisation of the sensitivity

"""
    L1Mean(c = 1.0)

Normalisation of the sensitivity of [`ReactionDiffusion`](@ref) (its default): `C = c |D| / Σᵢ |gᵢ|`, with `gᵢ` the
derivative of the objective with respect to the nodal value `i` (a dual vector) and `|D|` the measure of the design
domain. The normalised sensitivity density `C gᵢ / mᵢ` (`mᵢ` the lumped mass) then has mean absolute value `c` over
the domain, whatever the mesh. `c` scales the reaction against the diffusion `τ`.
"""
struct L1Mean
  c::Float64
  function L1Mean(c::Real = 1.0)
    (isfinite(c) && c > 0) || throw(ArgumentError("L1Mean: c must be positive and finite, got $c"))
    new(Float64(c))
  end
end

"""
    L2Norm()

Normalisation of the sensitivity of [`ReactionDiffusion`](@ref): `C = |D| / (Σᵢ gᵢ² / mᵢ)^½`, the normalisation of
Kim et al. (2020) with the measure `|D|` of the domain in place of `|D|^½` (so that `τ` keeps the same meaning as with
[`L1Mean`](@ref)).
"""
struct L2Norm end

"""
    MaxAbs()

Normalisation of the sensitivity of [`ReactionDiffusion`](@ref): `C = 1 / maxᵢ |gᵢ / mᵢ|` (the largest normalised
sensitivity density is one). It depends on the mesh: a singular sensitivity (at a point load) grows when the mesh is
refined.
"""
struct MaxAbs end

# no allocation: reductions over lazy broadcasts
(n::L1Mean)(g, m, area) = n.c * area / sum(abs, g)
(::L2Norm)(g, m, area) = area / sqrt(sum(Broadcast.instantiate(Broadcast.broadcasted((a, b) -> a^2 / b, g, m))))
(::MaxAbs)(g, m, area) = 1 / maximum(Broadcast.instantiate(Broadcast.broadcasted((a, b) -> abs(a) / b, g, m)))

Base.show(io::IO, n::L1Mean) = print(io, "L1Mean(", _g(n.c), ")")
Base.show(io::IO, ::L2Norm) = print(io, "L2Norm()")
Base.show(io::IO, ::MaxAbs) = print(io, "MaxAbs()")

# The normalisation of Takezawa et al. (2010), `C = 1 / (Σᵢ gᵢ² / mᵢ)^½` (the L² norm without |D|), for the deprecated
# preset :takezawa2010 (internal: the same function (g, m, area) -> C written in a script replaces it, as in
# validation/common/presets.jl)
struct _TakezawaNorm end
(::_TakezawaNorm)(g, m, area) = 1 / sqrt(sum(Broadcast.instantiate(Broadcast.broadcasted((a, b) -> a^2 / b, g, m))))
Base.show(io::IO, ::_TakezawaNorm) = print(io, "L² norm without |D| (Takezawa et al. 2010)")

# ---------------------------------------------------------------------------------------------------------------
# Exact volume

"""
    ExactVolume(; max_step = :auto, tol = 1e-4, maxiter = 50)

How [`ReactionDiffusion`](@ref) treats the volume (its default): natively, with a scalar multiplier `λ` found at
every step so that the clipped design `z = clamp(φ* − λ φ̌, lb, ub)` meets the constraint (`φ*` the design after the
reaction–diffusion step, `φ̌ = A⁻¹ m` the response of the step to a uniform unit source). It takes the constraint
built with [`Volume`](@ref HyperShape.Functionals.Volume) (`g ≤ 0`), wherever it is in the problem; with none or with
several, `solve!` throws: name the one to take in the augmented Lagrangian of the method,
`lagrangian = AugmentedLagrangian(native = (:name,))` (any inequality `g ≤ 0` evaluated without a state, linear or not;
the only place where the constraint of the step is named). The other constraints go to the augmented Lagrangian.
`ExactVolume(; constraint = :name)` still names it, deprecated (a warning): use `native`.

- `max_step`: how much the target may go down per iteration, as a fraction of the measure `|D|` of the design
  domain: the target of iteration `k` is `max(V_obj, V_{k−1} − max_step |D|)`, met with equality while it goes down;
  at `V_obj` the constraint is `g ≤ 0` with `λ ≥ 0`. `:auto` (default): `0.02` when the constraint reads the
  material through an interface map (`Step()`, `Ersatz()`), `nothing` otherwise (a density: the target from the
  first iteration). `nothing`: the target from the first iteration. A number in `(0, 1]`.
- `tol`: tolerance of the root as a fraction of `|D|`, like `max_step` (`1e-4`: the volume within `1e-4 |D|` of its
  target), converted to the units of the scaled constraint with its scale; the loop converges only with the
  constraint met to it.
- `maxiter`: evaluations of the constraint per step at most.

The root of `G(λ) = g(clamp(φ* − λ φ̌)) − g_k` (non-increasing in λ) starts from the previous `λ`, inside the bracket
given by the bounds (all values at the upper or at the lower bound): a linear constraint (a density) by Newton on the
clipped vector (only vectors, no solve; the algorithm of Cui et al. 2023); a nonlinear one with a derivative
(`Ersatz()`) by Newton with the derivative of the constraint, guarded by the bracket; `Step()` by regula falsi
(Illinois) on the volume computed by the material meter of the step (the same quadrature as the `Volume`, from the
nodal values: exact, cheap and without allocations), until at most one quadrature point changes side inside the
bracket; it ends on its feasible side (the volume of `Step()` is piecewise constant, and on coarse meshes the jump of
one point can be larger than `tol`). Without the meter (a `Volume` over part of the domain, another constraint) the
evaluations of `Step()` go through the constraint, until the trials differ by less than 1e-9. If the evaluations run out before a feasible trial is seen, the step takes the bound of the bracket
where every value is at its lower bound. Each evaluation of a nonlinear constraint updates the maps and integrates
(no state is solved, but the integral reserves memory: about 70 kB per evaluation and 130 kB per derivative with
`Ersatz()`, independent of the mesh); a linear one costs vector operations only, without allocations.
"""
struct ExactVolume
  max_step::Union{Symbol,Nothing,Float64}
  tol::Float64
  maxiter::Int
  constraint::Union{Nothing,Symbol}
  function ExactVolume(; max_step = :auto, tol::Real = 1e-4, maxiter::Integer = 50, constraint::Union{Nothing,Symbol} = nothing)
    constraint === nothing ||
      Base.depwarn("ExactVolume(; constraint = $(repr(constraint))) is deprecated: name the constraint the step treats in " *
                   "the augmented Lagrangian of the method, ReactionDiffusion(…; lagrangian = AugmentedLagrangian(native = " *
                   "($(repr(constraint)),)))", :ExactVolume)
    (max_step === :auto || max_step === nothing || (max_step isa Real && 0 < max_step <= 1)) ||
      throw(ArgumentError("ExactVolume: max_step must be :auto, nothing or a fraction of |D| in (0, 1], got $(repr(max_step))"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("ExactVolume: tol must be positive, got $tol"))
    maxiter >= 2 || throw(ArgumentError("ExactVolume: maxiter must be at least 2, got $maxiter"))
    new(max_step isa Real ? Float64(max_step) : max_step, Float64(tol), Int(maxiter), constraint)
  end
end

Base.show(io::IO, v::ExactVolume) =
  print(io, "ExactVolume(max_step = ", repr(v.max_step), ", tol = ", v.tol, ", maxiter = ", v.maxiter,
        v.constraint === nothing ? "" : ", constraint = $(repr(v.constraint))", ")")

# ---------------------------------------------------------------------------------------------------------------
# The double-well reaction

"""
    DoubleWell(; W = 0.25, η = 10.0, T = 25.0, cfl = :auto, scheme = :implicit, settle = true, substeps = nothing)

The double-well reaction of [`ReactionDiffusion`](@ref) (Takezawa, Nishiwaki and Kitamura 2010; Kim et al. 2020, loop
2), given as `ReactionDiffusion(; κ, reaction = DoubleWell())` (or `τ = κ/ℓ²`). The design is a density `φ ∈ [lb, ub]`
(normally `bounds = (0.0, 1.0)`, read through `Identity()` and an interpolation in the weak forms) that evolves by

    ∂φ̂/∂t = τ ℓ² Δφ̂ − W w′(φ̂) − 30 w(φ̂) (η C g/m + λ),     w(φ̂) = φ̂² (1 − φ̂)²,   φ̂ = (φ − lb)/(ub − lb),

with `C` the normalisation of the method (`normalize`, [`L2Norm`](@ref)`()` by default with the well), `g/m` the
sensitivity density and `λ` the multiplier of the volume, found exactly at every substep ([`ExactVolume`](@ref)).
Both the sensitivity and the multiplier are weighted by `30 w(φ̂)`, which vanishes at `0` and `1`: the reaction only
moves the interface and holes are not nucleated, so the start needs one (built with
[`hole_seed`](@ref HyperShape.Variables.hole_seed)`(Vφ; bounds = (0.0, 1.0), …)`). The well keeps the design close to
0/1 with an interface of width `ξ = √(κ / 2W)`. `κ = τ ℓ²` is a physical parameter, the same on every mesh: on a
coarse mesh the interface is thinner than a cell. With the well `κ` (or `τ`) is a number: the substeps are set from
it once at the start, so a `Continuation` of `τ` (or of `Δt`) is refused.

- `W`: height of the well (barrier `W/16`). `η`: gain of the sensitivity. Takezawa et al. use `W = 1/4` and `η = 20` with
  `g/‖g‖_L²`; `η = 10` with `L2Norm()` (`|D| g/‖g‖_L²`) is the same on their domain of measure 2.
- `T`: the time of the evolution per iteration (one forward solve, one sensitivity), split into
  `n = ⌈T / (cfl Δt_lim)⌉` substeps of `Δt = T/n`, with the bound of Gershgorin `Δt_lim = 2 / maxᵢ(κ Σⱼ|Kᵢⱼ| / mᵢ)`
  of the explicit diffusion, from the assembled `K` and lumped mass `m` once at the start (`0.375 h²/κ` on a
  uniform mesh of squares; it holds on any mesh). `T` is physical: the evolution per iteration does not depend on the
  mesh, and the number of substeps grows like `(h₀/h)²` (the pointwise reaction needs `√(κ Δt) ≲ 0.7 h`; more than
  10⁶ substeps per iteration is refused). The method keeps `Δt = :auto`. An event after the setup gives `T`, `n`,
  `Δt`, `Δt_lim` and `ξ` in mean cell sizes `h̄ = (|D|/cells)^(1/d)`.
- `cfl`: the substep relative to `Δt_lim`; `:auto` is `4/3` with `:implicit` and `1/3` with `:explicit` (`h²/(8κ)`,
  the step of Takezawa et al.).
- `scheme = :implicit` (default): each substep diffuses implicitly, `(m/Δt + κK) ψ = m φ/Δt` with the operator
  factorised once (the one of the step), and then applies the semi-implicit pointwise reaction of Takezawa et al.
  (their Eqs. 44–45) to `ψ`, with `λ` inside the tilt term, by a root on vectors. `scheme = :explicit`: the explicit
  substeps of Takezawa et al. (`ψ = φ − Δt κ m⁻¹ K φ`, no linear system and no factorisation), the scheme of the preset
  `:takezawa2010`.
- `substeps = n` (an integer): `n` substeps of the `Δt` of the method per iteration, instead of `T` (giving both is an
  error: `T` would have no effect); `Δt = :auto`
  of the method is then `cfl Δt_lim` and a number replaces it (with `:explicit`, `Δt ≤ Δt_lim` is checked). With
  `substeps = nothing` (default) a number `Δt` of the method is refused.
- `settle`: with the substeps frozen on one sensitivity the interface overshoots and comes back, and a few per cent of
  the material changes phase at every iteration. `settle = true` (that is `settle = (window = 10, tol = 1e-3)`) goes
  to one substep (of the same `Δt`) per iteration once the constraints are met and the relative range of the
  objective over the last `window` iterations is below `tol` (an event says so); a continuation jump starts the
  substeps and the window again. The default stop is only checked from the iteration after the settling (or from the
  start when `n = 1`). `settle = (window = w, tol = t)` changes the window and the tolerance (either can be left
  out). `settle = false` keeps the substeps and does not hold the default stop (give `stop` and `maxiter` yourself).
- The default stop with the well (`default_stop`): the constraints met, the material changed less than `1e-2` in each
  of the last 5 iterations and the relative range of the objective over the last 10 below `1e-3`
  (`StopCriteria(material_tol = 1e-2, objective_range = 1e-3, combine = :all)`; `2e-3` without the well: the interface
  of the well keeps a cycle of a few per mille of the material per iteration), after the settling. `solve!(…; stop)`
  replaces it (and is not held until the settling).

Mesh: with `κ` and `T` fixed, the compliance of the cantilever 2 × 1 (κ = 1e-5, `T = 25`, seed `:hex`) is the same
within about 3 % on 100 × 50, 200 × 100 and 400 × 200 (with 2, 5 and 20 substeps), but the topology depends on the
seed and on the mesh (the double well does not nucleate holes, and the seed is resolved differently on each mesh). The
bridge of Takezawa et al. (a point load) is not comparable across meshes: its compliance grows like `log(1/h)`.

With the well the sensitivity is the exact derivative (`void_weight` is refused), `normalize` defaults to `L2Norm()` and `ExactVolume(max_step = :auto)` lowers the target `1 %` of `|D|` per iteration
(spread over the substeps). Not with an interface map (`Ersatz()`, `Step()`). Per iteration: one forward solve, one
adjoint, `n` back-substitutions (`:implicit`; none with `:explicit`) and `n` roots on vectors, no factorisation.
"""
struct DoubleWell
  W::Float64
  η::Float64
  T::Float64
  substeps::Int           # 0: from T
  cfl::Float64            # NaN: :auto
  scheme::Symbol
  settle::Bool
  settle_window::Int      # the settling: the window of the objective and its relative range
  settle_tol::Float64
  function DoubleWell(; W::Real = 0.25, η::Real = 10.0, T::Union{Nothing,Real} = nothing, cfl = :auto, scheme::Symbol = :implicit,
                      settle::Union{Bool,NamedTuple} = true, substeps::Union{Nothing,Integer} = nothing)
    T === nothing || substeps === nothing ||
      throw(ArgumentError("DoubleWell: give T (the time per iteration, split into n = ⌈T/(cfl Δt_lim)⌉ substeps) or " *
                          "substeps = n, not both: with substeps, T has no effect"))
    T = something(T, 25.0)
    (isfinite(W) && W > 0) || throw(ArgumentError("DoubleWell: W must be positive and finite, got $W"))
    (isfinite(η) && η > 0) || throw(ArgumentError("DoubleWell: η must be positive and finite, got $η"))
    (isfinite(T) && T > 0) || throw(ArgumentError("DoubleWell: T must be positive and finite, got $T"))
    scheme in (:implicit, :explicit) || throw(ArgumentError("DoubleWell: scheme must be :implicit or :explicit, got $(repr(scheme))"))
    substeps === nothing || substeps >= 1 || throw(ArgumentError("DoubleWell: substeps must be nothing or at least 1, got $substeps"))
    (cfl === :auto || (cfl isa Real && isfinite(cfl) && cfl > 0)) ||
      throw(ArgumentError("DoubleWell: cfl must be :auto or a positive number, got $(repr(cfl))"))
    scheme === :explicit && cfl isa Real && cfl > 1 &&
      throw(ArgumentError("DoubleWell: with scheme = :explicit cfl must be ≤ 1 (the bound of stability), got $cfl"))
    on, w, tol = _settle_args(settle)
    new(Float64(W), Float64(η), Float64(T), substeps === nothing ? 0 : Int(substeps), cfl === :auto ? NaN : Float64(cfl),
        scheme, on, w, tol)
  end
end

const _SETTLE_DEFAULT = (window = 10, tol = 1e-3)

# settle = true / false / (window = w, tol = t) → (on, window, tol)
_settle_args(on::Bool) = (on, _SETTLE_DEFAULT.window, _SETTLE_DEFAULT.tol)
function _settle_args(nt::NamedTuple)
  for k in keys(nt)
    k in (:window, :tol) || throw(ArgumentError("DoubleWell: settle takes window and tol, as settle = (window = 10, tol = 1e-3); got $k"))
  end
  w = get(nt, :window, _SETTLE_DEFAULT.window)
  tol = get(nt, :tol, _SETTLE_DEFAULT.tol)
  (w isa Integer && w >= 2) || throw(ArgumentError("DoubleWell: settle window must be an integer ≥ 2, got $(repr(w))"))
  (tol isa Real && isfinite(tol) && tol > 0) || throw(ArgumentError("DoubleWell: settle tol must be a positive number, got $(repr(tol))"))
  (true, Int(w), Float64(tol))
end

# the factor of Δt_lim with Δt = :auto
_cfl(d::DoubleWell) = isnan(d.cfl) ? (d.scheme === :explicit ? 1 / 3 : 4 / 3) : d.cfl

_settle_text(d::DoubleWell) = !d.settle ? "false" :
  (d.settle_window == _SETTLE_DEFAULT.window && d.settle_tol == _SETTLE_DEFAULT.tol) ? "true" :
  "(window = $(d.settle_window), tol = $(_g(d.settle_tol)))"

Base.show(io::IO, d::DoubleWell) =
  print(io, "DoubleWell(W = ", _g(d.W), ", η = ", _g(d.η), d.substeps == 0 ? ", T = $(_g(d.T))" : ", substeps = $(d.substeps)",
        ", cfl = ", isnan(d.cfl) ? ":auto" : _g(d.cfl), ", scheme = ", repr(d.scheme), ", settle = ", _settle_text(d), ")")

# more substeps per iteration than this is refused (T far too large for the mesh and κ)
const _DW_MAX_SUBSTEPS = 10^6

# the substeps of an iteration from T: n = ⌈T/(cfl Δt_lim)⌉ and Δt = T/n (the relative tolerance keeps n when
# T/(cfl Δt_lim) is an integer up to rounding); with substeps given, those
function _dw_substeps(d::DoubleWell, Δtlim)
  d.substeps > 0 && return d.substeps
  x = d.T / (_cfl(d) * Δtlim) * (1 - 1e-12)
  x <= _DW_MAX_SUBSTEPS ||
    throw(ArgumentError("DoubleWell: T = $(_g(d.T)) per iteration needs ⌈T/(cfl Δt_lim)⌉ = $(_g(x)) substeps " *
                        "(cfl $(_g(_cfl(d))), Δt_lim = $(_g(Δtlim))), more than $(_DW_MAX_SUBSTEPS): lower T, or give " *
                        "DoubleWell(substeps = n)"))
  max(1, ceil(Int, x))
end

# ---------------------------------------------------------------------------------------------------------------
# The step

# The values held by phi_bc (ReactionDiffusion(…; phi_bc)) in one design space: their indices in z, their values, how
# many nodes of the boundary or of the tags are frozen values of a zone (the zone wins: they are not in z), and the
# values of z held per tag (one entry for :zero_boundary)
struct _Pins
  space::UInt                   # objectid of the design space they were computed for
  idx::Vector{Int}
  val::Vector{Float64}
  nfrozen::Int
  pertag::Vector{Int}
end
const _NO_PINS = _Pins(UInt(0), Int[], Float64[], 0, Int[])

# The optimiser of ReactionDiffusion (internal): the implicit step, the operator and the multiplier.
struct RDStep{T,D,N,V,LS,S,F,R} <: Optimizer
  τ::T                  # a number or a Parameter
  Δt::D                 # a number, a Parameter or :auto
  sensitivity::Base.RefValue{Symbol}   # :physical or :design: deduced from the design chain when the run starts
  normalize::N
  volume::V             # ExactVolume or nothing
  mass::Symbol
  void_weight::Float64
  ls::LS
  solve::S              # nothing or (A, b, x, ctx, stale) -> x
  diffusion::F          # nothing or (φ, v) -> ∫(…)dΩ
  degree::Int
  gtol::Base.RefValue{Float64}   # the tolerance of the volume in units of the scaled constraint (set per problem)
  Δt_auto::Base.RefValue{Float64}  # Δt = :auto resolved for the problem (0.2 with an interface map, 0.4 without;
                                   # cfl Δt_lim with DoubleWell, set by init)
  reaction::R           # nothing or DoubleWell
  κgiven::Bool          # the field τ holds κ = τ ℓ² (given as κ): τ = κ/ℓ² once ℓ² is known
  phi_bc::Union{Symbol,Vector{Pair{String,Float64}}}   # :neumann, :zero_boundary or "tag" => value pairs
  pins::Base.RefValue{_Pins}    # the values held by phi_bc in the problem (set by check_problem; read at the setup only)
end

# the step with the double-well reaction
const _DWStep = RDStep{<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,<:Any,DoubleWell}

_value(x::Real) = Float64(x)
_value(p::Parameter) = p[]
# the dimensionless τ (from κ = τ ℓ² when κ was given)
_τ(opt::RDStep, ℓ2) = opt.κgiven ? _value(opt.τ) / ℓ2 : _value(opt.τ)
# the coefficient of the diffusion in the operator, κ = τ ℓ²: κ as given (no round trip through τ), or τ ℓ²
_coef(opt::RDStep, ℓ2) = opt.κgiven ? _value(opt.τ) : _value(opt.τ) * ℓ2

# The limit cycle of the step with the linear reaction. Too long a Δt for the problem makes the nodes whose optimum is
# not at a bound jump about ±Δt (C g has mean 1: the step does not shorten near the optimum) and the design comes back
# every 2 or 3 iterations. After each accepted iteration the meter keeps, over a ring of _CYCLE_WINDOW iterations,
# ‖z_k − z_{k−p}‖∞ and Σᵢ mᵢ (z_k − z_{k−p})ᵢ² for p = 1, 2, 3; the design comes back every p iterations when, summed
# over the window, the change over p iterations is at most _CYCLE_RATIO of the change over one, in the L∞ or in the
# L2 measure (the minimum of the two: L∞ alone misses cycles spread over the design, L2 alone a few hinges that cycle
# while the rest drifts), and the mean largest change is above _CYCLE_FLOOR (ub − lb). Progress, fast or slow, gives
# ratios near 2 and 3. Not detected: periods other than 2 and 3, irregular or intermittent oscillations. The
# constants only decide whether `solve!` reports the cycle at maxiter (internal, like _OC_CLIPPED).
const _CYCLE_WINDOW = 10
const _CYCLE_RATIO = 0.3
const _CYCLE_FLOOR = 1e-3

mutable struct _CycleMeter
  z1::Vector{Float64}           # the last three accepted designs (rotated, not copied)
  z2::Vector{Float64}
  z3::Vector{Float64}
  e::Matrix{Float64}            # 3 × _CYCLE_WINDOW: ‖z_k − z_{k−p}‖∞
  q::Matrix{Float64}            # 3 × _CYCLE_WINDOW: Σ m (z_k − z_{k−p})²
  n::Int                        # accepted iterations recorded since the last reset
end
_CycleMeter(n::Integer) = _CycleMeter(zeros(n), zeros(n), zeros(n), zeros(3, _CYCLE_WINDOW), zeros(3, _CYCLE_WINDOW), 0)

_cycle_linf(a, b) = maximum(Broadcast.instantiate(Broadcast.broadcasted((x, y) -> abs(x - y), a, b)))
_cycle_l2(a, b, m) = sum(Broadcast.instantiate(Broadcast.broadcasted((x, y, w) -> w * abs2(x - y), a, b, m)))

# records the accepted design z (no allocation)
function _cycle_record!(c::_CycleMeter, z, m)
  c.n += 1
  j = mod1(c.n, _CYCLE_WINDOW)
  @inbounds begin
    c.e[1, j] = c.n > 1 ? _cycle_linf(z, c.z1) : NaN
    c.q[1, j] = c.n > 1 ? _cycle_l2(z, c.z1, m) : NaN
    c.e[2, j] = c.n > 2 ? _cycle_linf(z, c.z2) : NaN
    c.q[2, j] = c.n > 2 ? _cycle_l2(z, c.z2, m) : NaN
    c.e[3, j] = c.n > 3 ? _cycle_linf(z, c.z3) : NaN
    c.q[3, j] = c.n > 3 ? _cycle_l2(z, c.z3, m) : NaN
  end
  t = c.z3
  c.z3 = c.z2
  c.z2 = c.z1
  c.z1 = t
  copyto!(c.z1, z)
  c
end

# (period, ratio, change): the design comes back every `period` (2 or 3) iterations over the window, with `change` the
# mean ‖Δz‖∞ per iteration; nothing when the window is not full, the change is at the floor or the design does not
# come back (no allocation)
function _limit_cycle(c::_CycleMeter, width)
  c.n >= _CYCLE_WINDOW + 3 || return nothing
  e1 = sum(view(c.e, 1, :))
  q1 = sum(view(c.q, 1, :))
  e1 > _CYCLE_WINDOW * _CYCLE_FLOOR * width || return nothing
  period, ratio = 0, Inf
  for p in 2:3
    r = min(sum(view(c.e, p, :)) / e1, sqrt(sum(view(c.q, p, :)) / q1))
    r < ratio && ((period, ratio) = (p, r))
  end
  ratio <= _CYCLE_RATIO ? (period = period, ratio = ratio, change = e1 / _CYCLE_WINDOW) : nothing
end

mutable struct RDState{NS,C,MT,MM,ME}
  m::Vector{Float64}            # lumped mass (free rows)
  K::MT                         # diffusion matrix (free × free)
  M::MM                         # consistent mass, or nothing
  A::MT                         # operator of the step, mass/Δt + τ ℓ² K
  Kmap::Vector{Int}             # positions of the entries of K, M and the diagonal in A.nzval
  Mmap::Vector{Int}
  Dmap::Vector{Int}
  kd::Vector{Float64}           # K_fd φ_d: the frozen values in the free rows
  area::Float64                 # |D|
  ℓ2::Float64                   # |D|^(2/d)
  unit::Bool                    # φ̌ = Δt (no Dirichlet values and the default diffusion)
  nfrozen::Int
  τ::Float64
  c::Float64                    # κ = τ ℓ², the coefficient of K in the operator (κ as given, or τ ℓ²)
  Δt::Float64                   # current (reduced after a rejected step)
  Δt_nom::Float64               # nominal
  ns::NS                        # numerical setup of ls (nothing with a solve of the user)
  stale::Bool                   # the matrix changed since the last call to the solve of the user
  φc::Vector{Float64}           # φ̌ = A⁻¹ m
  g::Vector{Float64}
  r::Vector{Float64}
  δ::Vector{Float64}
  φs::Vector{Float64}
  zt::Vector{Float64}
  zold::Vector{Float64}
  gv::Vector{Float64}
  λ::Float64
  shrunk::Bool
  kind::Symbol                  # :none, :linear, :newton or :illinois
  interface::Bool               # the objective reads the design through an interface map (phases)
  phase::Float64                # fraction of |D| whose phase changed in the last step (NaN without phases)
  meter::ME                     # the material read by the Volume, cell by cell (nothing if not available)
  zref::Vector{Float64}         # the design vector of the loop (the one given to init)
  dg::Float64                   # descent of the target per iteration (scaled units; Inf: none)
  ctx::C
  nsolves::Int
  nfactor::Int
  nvol::Int
  nmeter::Int                   # evaluations of the volume by the material meter (Step())
  vref::Float64                 # V_max + r of the native Volume (its value from the meter: (∫χ − vref)/vscale)
  vscale::Float64
  lb::Float64                   # the bounds of the design field (the grey measure, the double well)
  ub::Float64
  # the double well (empty or unused without it)
  gn::Vector{Float64}           # η C g/m
  substeps::Int                 # current substeps (1 once settled)
  nsub::Int                     # the substeps of an iteration before the settling (from T, or given)
  settled::Bool
  settle_iter::Int              # the iteration at which it settled (0: not yet)
  fwin::Vector{Float64}         # the last objectives with the constraints met (oldest first; the window of settle)
  nwin::Int
  Δtlim::Float64                # the bound of Gershgorin of the explicit diffusion, 2/maxᵢ(τℓ² Σⱼ|Kᵢⱼ|/mᵢ)
  hmean::Float64                # the mean cell size (|D|/cells)^(1/d) (the width of the interface in the event)
  # phi_bc: the values of z held fixed by the step (all empty with phi_bc = :neumann)
  pin::Vector{Int}              # their indices in z
  pinned::Vector{Bool}          # mask over z (empty without pins)
  mp::Vector{Float64}           # the lumped mass with zeros at the pins: the source of φ̌
  cycle::_CycleMeter            # the limit cycle of the linear reaction (empty with the double well)
end

# the union of the patterns of the matrices and the diagonal, with zero values
function _union_pattern(K, mats...)
  n = size(K, 1)
  colptr = Vector{Int}(undef, n + 1)
  rowval = Int[]
  colptr[1] = 1
  buf = Int[]
  for j in 1:n
    empty!(buf)
    push!(buf, j)
    for B in (K, mats...)
      for p in B.colptr[j]:(B.colptr[j+1]-1)
        push!(buf, B.rowval[p])
      end
    end
    sort!(buf)
    unique!(buf)
    append!(rowval, buf)
    colptr[j+1] = length(rowval) + 1
  end
  typeof(K)(n, n, colptr, rowval, zeros(length(rowval)))
end

# for each stored entry of B, its position in A.nzval (A has a larger pattern)
function _positions(A, B)
  pos = Vector{Int}(undef, length(B.nzval))
  for j in 1:size(B, 2)
    lo, hi = A.colptr[j], A.colptr[j+1] - 1
    for p in B.colptr[j]:(B.colptr[j+1]-1)
      q = searchsortedfirst(view(A.rowval, lo:hi), B.rowval[p]) + lo - 1
      pos[p] = q
    end
  end
  pos
end

_diagonal_positions(A) = [searchsortedfirst(view(A.rowval, A.colptr[j]:(A.colptr[j+1]-1)), j) + A.colptr[j] - 1
                          for j in 1:size(A, 2)]

_test_space(U) = U isa TrialFESpace ? U.space : U

function Optimizers.init(opt::RDStep, z, oracle)
  fo = _fo(oracle)
  fo isa FunctionalOracle ||
    throw(ArgumentError("ReactionDiffusion: the step works on the oracle of an Optimization (it assembles on the design space)"))
  zv = fo.z
  length(zv.blocks) == 1 || throw(ArgumentError("ReactionDiffusion: one design field (one block of z)"))
  U = zv.blocks[1].space
  V = _test_space(U)
  U0 = TrialFESpace(V)
  Ω = get_triangulation(U)
  d = num_cell_dims(Ω)
  dΩ = Measure(Ω, opt.degree)
  area = sum(∫(1.0)dΩ)
  m = collect(Float64, assemble_vector(v -> ∫(v)dΩ, V))
  dform = opt.diffusion === nothing ? ((u, v) -> ∫(∇(u) ⋅ ∇(v))dΩ) : opt.diffusion
  K = assemble_matrix(dform, U0, V)
  M = opt.mass === :consistent ? assemble_matrix((u, v) -> ∫(u * v)dΩ, U0, V) : nothing
  n = length(m)
  nd = num_dirichlet_dofs(U)
  kd = nd == 0 ? zeros(n) : collect(Float64, assemble_vector(v -> dform(FEFunction(U, zeros(num_free_dofs(U))), v), V))
  A = M === nothing ? _union_pattern(K) : _union_pattern(K, M)
  Kmap, Dmap = _positions(A, K), _diagonal_positions(A)
  Mmap = M === nothing ? Int[] : _positions(A, M)
  _resolve_Δt!(opt, (fo.J, (c.F for c in fo.cons)...))
  # the sensitivity (check_problem deduced it already in solve!; here for a step started without the loop)
  opt.sensitivity[] = first(_deduced_sensitivity(opt, _differentiated(oracle, fo)))
  ℓ2 = area^(2 / d)
  Δtlim, nsub = opt.reaction === nothing ? (NaN, 0) : _dw_resolve_Δt!(opt, K, m, ℓ2)
  τ, Δt = _check_τΔt(opt, ℓ2)
  c = _coef(opt, ℓ2)
  ns = nothing
  pins = _pins_for(opt, U, Float64(zv.blocks[1].lb), Float64(zv.blocks[1].ub))
  pin = pins.idx
  pinned = isempty(pin) ? Bool[] : (b = fill(false, n); b[pin] .= true; b)
  mp = isempty(pin) ? Float64[] : (w = copy(m); w[pin] .= 0.0; w)
  for (i, v) in zip(pin, pins.val)                # the held values (the loop wrote them already: start_design!)
    z[i] = v
  end
  if opt.solve === nothing && _factorizes(opt)
    _fill_operator!(A, K, M, m, Kmap, Mmap, Dmap, c, Δt)
    isempty(pin) || _pin_operator!(A, pinned)
    ns = numerical_setup(symbolic_setup(opt.ls, A), A)
  end
  v() = zeros(n)
  dw = opt.reaction
  blk = zv.blocks[1]
  s = RDState(m, K, M, A, Kmap, Mmap, Dmap, kd, area, ℓ2, nd == 0 && opt.diffusion === nothing && isempty(pin), nd, τ, c, Δt, Δt,
              ns, true, v(), v(), v(), v(), v(), v(), v(), v(), 0.0, false, :none,
              _has_interface_map(physical_fields(fo.J)), NaN, _material_meter(fo, z), z, Inf, fo.ctx, 0, 0, 0, 0, NaN, NaN,
              Float64(blk.lb), Float64(blk.ub), dw === nothing ? Float64[] : v(), nsub, nsub,
              false, 0, dw === nothing ? Float64[] : fill(NaN, dw.settle_window), 0, Δtlim, (area / num_cells(Ω))^(1 / d),
              pin, pinned, mp, _CycleMeter(dw === nothing ? n : 0))
  if dw === nothing
    if opt.solve === nothing
      s.nfactor += 1
      _unit_response!(opt, s)
    else
      _rebuild!(opt, s)
    end
  elseif _factorizes(opt)
    opt.solve === nothing ? (s.nfactor += 1) : _rebuild!(opt, s)
  end
  _rd_constraint!(opt, s, oracle, fo)
  s
end

# Δt = :auto: 0.2 when a functional reads the design through an interface map, 0.4 otherwise (decision of Jesús,
# 2026-11-24, from the study of the stopping iterations on the cantilever)
function _resolve_Δt!(opt::RDStep, Fs)
  opt.Δt === :auto || return opt
  opt.Δt_auto[] = any(F -> _has_interface_map(physical_fields(F)), Fs) ? 0.2 : 0.4
  opt
end
_resolve_Δt!(opt::_DWStep, Fs) = opt                 # from K and m, in init (_dw_resolve_Δt!)

# The bound of Gershgorin of the explicit diffusion, Δt_lim = 2/maxᵢ(τℓ² Σⱼ|Kᵢⱼ|/mᵢ) (K symmetric: the sums of the
# columns)
function _gershgorin_Δt(K, m, c)
  rmax = 0.0
  @inbounds for j in 1:size(K, 2)
    a = 0.0
    for p in K.colptr[j]:(K.colptr[j+1]-1)
      a += abs(K.nzval[p])
    end
    rmax = max(rmax, a / m[j])
  end
  c * rmax > 0 ? 2 / (c * rmax) : Inf
end

# Δt_lim, the substeps n of an iteration and Δt = :auto: T/n with n = ⌈T/(cfl Δt_lim)⌉, or cfl Δt_lim with the substeps
# given; with scheme = :explicit a Δt above Δt_lim is refused
function _dw_resolve_Δt!(opt::_DWStep, K, m, ℓ2)
  dw = opt.reaction
  Δtlim = _gershgorin_Δt(K, m, _coef(opt, ℓ2))
  if opt.Δt === :auto
    isfinite(Δtlim) || throw(ArgumentError("ReactionDiffusion: with DoubleWell the substep comes from Δt_lim of the " *
                                           "diffusion, which needs τ > 0: give τ > 0 (or substeps = n and a number Δt)"))
  end
  n = isfinite(Δtlim) ? _dw_substeps(dw, Δtlim) : dw.substeps
  opt.Δt === :auto && (opt.Δt_auto[] = dw.substeps == 0 ? dw.T / n : _cfl(dw) * Δtlim)
  Δt = _Δt_value(opt)
  dw.scheme === :explicit && Δt > Δtlim * (1 + 1e-12) &&
    throw(ArgumentError("ReactionDiffusion: DoubleWell(scheme = :explicit) with Δt = $(_g(Δt)) above the bound of " *
                        "stability of the explicit diffusion, Δt_lim = $(_g(Δtlim)): use Δt ≤ Δt_lim (or Δt = :auto)"))
  Δtlim, n
end
_Δt_value(opt::RDStep) = opt.Δt === :auto ? opt.Δt_auto[] : _value(opt.Δt)

function _check_τΔt(opt, ℓ2)
  τ, Δt = _τ(opt, ℓ2), _Δt_value(opt)
  (isfinite(τ) && τ >= 0) || throw(ArgumentError("ReactionDiffusion: τ must be ≥ 0, got $τ"))
  (isfinite(Δt) && Δt > 0) || throw(ArgumentError("ReactionDiffusion: Δt must be positive, got $Δt"))
  τ, Δt
end

function _fill_operator!(A, K, M, m, Kmap, Mmap, Dmap, c, Δt)
  nz = A.nzval
  fill!(nz, 0.0)
  Kv = K.nzval
  @inbounds for k in eachindex(Kmap)
    nz[Kmap[k]] += c * Kv[k]
  end
  if M === nothing
    @inbounds for i in eachindex(Dmap)
      nz[Dmap[i]] += m[i] / Δt
    end
  else
    Mv = M.nzval
    @inbounds for k in eachindex(Mmap)
      nz[Mmap[k]] += Mv[k] / Δt
    end
  end
  A
end

# the double well with :explicit has no linear system (nothing to factorise)
_factorizes(::RDStep) = true
_factorizes(opt::_DWStep) = opt.reaction.scheme === :implicit

# the operator for the current τ and Δt, factorised again, and φ̌
function _rebuild!(opt::RDStep, s::RDState)
  _fill_operator!(s.A, s.K, s.M, s.m, s.Kmap, s.Mmap, s.Dmap, s.c, s.Δt)
  isempty(s.pin) || _pin_operator!(s.A, s.pinned)
  if opt.solve === nothing
    numerical_setup!(s.ns, s.A)
  else
    s.stale = true
  end
  s.nfactor += 1
  _unit_response!(opt, s)
  s
end

# with the double well: the operator only with :implicit, and no φ̌ (the multiplier acts inside the reaction)
function _rebuild!(opt::_DWStep, s::RDState)
  _factorizes(opt) || return s
  _fill_operator!(s.A, s.K, s.M, s.m, s.Kmap, s.Mmap, s.Dmap, s.c, s.Δt)
  if opt.solve === nothing
    numerical_setup!(s.ns, s.A)
  else
    s.stale = true
  end
  s.nfactor += 1
  s
end

function _unit_response!(opt::RDStep, s::RDState)
  if s.unit
    fill!(s.φc, s.Δt)                           # A (Δt 1) = m exactly: no solve
  elseif isempty(s.pin)
    _rd_solve!(s.φc, opt, s, s.m)
  else
    _rd_solve!(s.φc, opt, s, s.mp)              # no source at the held values: φ̌ = 0 there
    _zero_pins!(s.φc, s.pin)
  end
  all(isfinite, s.φc) ||
    throw(OptimizationFailure("ReactionDiffusion: the solve of the step gave values that are not finite (the response φ̌ to a uniform source)"))
  φmin = _free_minimum(s.φc, s.pinned)
  φmin > 0 || throw(ArgumentError("ReactionDiffusion: the response of the step to a uniform source has " *
                                  "non-positive values (minimum $(φmin)); use mass = :lumped"))
  s
end

# the minimum of φ̌ over the values that are not held (all of them without phi_bc)
_free_minimum(φc, pinned) = isempty(pinned) ? minimum(φc) :
  minimum(Broadcast.instantiate(Broadcast.broadcasted((c, q) -> q ? Inf : c, φc, pinned)))

function _zero_pins!(x, pin)
  @inbounds for i in pin
    x[i] = 0.0
  end
  x
end

function _rd_solve!(x, opt::RDStep, s::RDState, b)
  s.nsolves += 1
  if opt.solve === nothing
    solve!(x, s.ns, b)
  else
    y = opt.solve(s.A, b, x, s.ctx, s.stale)
    s.stale = false
    y === x || copyto!(x, y)
  end
  x
end

# the kind of root and the descent of the target, for the native constraint (if any)
function _rd_constraint!(opt::RDStep, s::RDState, oracle, fo)
  nc = num_constraints(oracle)
  nc == 0 && return s
  nc == 1 || throw(ArgumentError("ReactionDiffusion: the step treats one constraint; the oracle passes $nc"))
  info = constraint_info(oracle, 1)          # sets the scale
  handles(opt, info) ||
    throw(ArgumentError("ReactionDiffusion: the step treats one inequality g ≤ 0 that solves no state (the volume)"))
  i = oracle isa AugmentedLagrangianOracle ? oracle.native[1] : 1
  F = fo.cons[i].F
  θ = physical_fields(F)
  interface = _has_interface_map(θ)
  s.kind = linear_constraint(oracle, 1) !== nothing ? :linear :
           (θ isa PhysicalFields && !is_differentiable(θ)) ? :illinois : :newton
  # Step() with the Volume of the meter: the root evaluates the volume with the meter (exact, no allocation), so it
  # can bracket the jump of a single quadrature point
  me = s.meter
  if s.kind === :illinois && me !== nothing && me.kind === :step && me.fid == objectid(F)
    s.kind = :meter
    s.vref = F.J.vmax + _reference(fo.cons[i])
    s.vscale = get_scale(F)
  end
  ms = _max_step(opt, interface)
  s.dg = ms === nothing ? Inf : ms * s.area / get_scale(F)
  opt.gtol[] = opt.volume.tol * s.area / get_scale(F)
  s
end

# max_step = :auto: 0.02 with an interface map, 0.01 with the double well (decision of Jesús, 2026-11-25), none for a
# density
_max_step(opt::RDStep, interface) =
  opt.volume.max_step !== :auto ? opt.volume.max_step : opt.reaction !== nothing ? 0.01 : interface ? 0.02 : nothing

_has_interface_map(θ) = θ isa PhysicalFields && has_interface_map(θ)
_has_step(θ) = θ isa PhysicalFields && !is_differentiable(θ)

# The material that the Volume constraint reads, cell by cell, from the nodal values of the design (no solve, no
# allocation): ∫_K χ dΩ with the quadrature of the measure of the Volume for Identity() (a density) and Step(), and
# |K| times the fraction of Ersatz(). The frozen zones are their nodal values (the image of the frozen value). Only
# when the Volume integrates over the cells of the design space, in their order, with one reference cell; the shape
# functions are those of the reference cell at its quadrature points (one matrix), the weights times |det J| one
# vector per cell (Identity() and Step(); Ersatz() keeps only the cell measures).
mutable struct _MaterialMeter{S}
  kind::Symbol                  # :identity, :step or :ersatz
  fid::UInt                     # objectid of the Volume measured
  stage::S                      # the ErsatzStage (nothing otherwise)
  data::Vector{Int32}           # cell dof ids of the design field (flat): positive free, negative Dirichlet
  ptrs::Vector{Int32}
  dv::Vector{Float64}           # the Dirichlet (frozen) values
  N::Matrix{Float64}            # shape functions of the reference cell at the quadrature points, q × a (empty: Ersatz)
  w::Matrix{Float64}            # quadrature weights times |det J|, q × cell (empty: Ersatz)
  W::Vector{Float64}            # cell measures
  cur::Vector{Float64}
  prev::Vector{Float64}
end

# the cells of Ωv are those of ΩU, in the same order
function _same_cells(Ωv, ΩU)
  Ωv === ΩU && return true
  num_cells(Ωv) == num_cells(ΩU) || return false
  try
    D = num_cell_dims(ΩU)
    collect(Gridap.Geometry.get_glue(Ωv, Val(D)).tface_to_mface) == collect(Gridap.Geometry.get_glue(ΩU, Val(D)).tface_to_mface) &&
      get_background_model(Ωv) === get_background_model(ΩU)
  catch
    false
  end
end

# the kind of meter of the Volume F (:identity, :step, :ersatz) and the Ersatz stage, or (:none, nothing)
function _meter_kind(F)
  θ = F.θ
  j = findfirst(==(F.J.field), getfield(θ, :names))
  chain = Tuple(st for st in getfield(θ, :chains)[j] if !(st isa MaskStage))
  core = Tuple(st for st in chain if !(st isa IdentityStage))
  isempty(core) && return :identity, nothing
  length(core) == 1 && core[1] isa StepStage && return :step, nothing
  length(core) == 1 && core[1] isa ErsatzStage && return :ersatz, core[1]
  :none, nothing
end

# the Volume of the meter among the functionals of a problem (exactly one, over the design domain), or nothing
function _meter_volume(Fs, U)
  vols = [F for F in Fs if is_volume(F)]
  length(vols) == 1 || return nothing
  F = vols[1]
  first(_meter_kind(F)) === :none && return nothing
  _same_cells(F.J.dΩ.quad.trian, get_triangulation(U)) || return nothing
  length(unique(Gridap.Geometry.get_cell_type(get_triangulation(U)))) == 1 || return nothing
  F
end

# the meter of the problem of `fo` (nothing when its Volume cannot be measured this way: see _meter_volume)
function _material_meter(fo, z)
  U = fo.z.blocks[1].space
  F = _meter_volume(Tuple(c.F for c in fo.cons), U)
  F === nothing && return nothing
  kind, stage = _meter_kind(F)
  ids = Gridap.Arrays.Table(get_cell_dof_ids(U))
  quad = F.J.dΩ.quad
  Ω = get_triangulation(U)
  nc = length(ids)
  x = Gridap.CellData.get_cell_points(quad)
  Jc = Gridap.Arrays.lazy_map(Gridap.Arrays.evaluate, Gridap.Arrays.lazy_map(∇, Gridap.Geometry.get_cell_map(Ω)),
                              Gridap.CellData.get_data(x))
  wq = quad.cell_weight
  W = [sum(wq[c] .* Gridap.TensorValues.meas.(Jc[c])) for c in 1:nc]
  if kind === :ersatz
    N, w = zeros(0, 0), zeros(0, 0)
  else
    N = Matrix{Float64}(get_fe_basis(_test_space(U))(x)[1])     # the same reference cell everywhere
    w = Matrix{Float64}(undef, size(N, 1), nc)
    for c in 1:nc
      w[:, c] .= wq[c] .* Gridap.TensorValues.meas.(Jc[c])
    end
  end
  me = _MaterialMeter(kind, objectid(F), stage, Vector{Int32}(ids.data), Vector{Int32}(ids.ptrs),
                      collect(Float64, get_dirichlet_dof_values(U)), N, w, W, zeros(nc), zeros(nc))
  _cell_material!(me.prev, me, z)                 # the material of the starting design
  me
end

@inline _nodal(data, z, dv, j) = (d = data[j]; d > 0 ? z[d] : dv[-d])

function _cell_material!(out, me::_MaterialMeter, z)
  data, ptrs, N, w = me.data, me.ptrs, me.N, me.w
  nq, na = size(N, 1), size(N, 2)
  @inbounds for c in eachindex(out)
    if me.kind === :ersatz
      st = me.stage
      out[c] = me.W[c] * _fraction(st, _cell_values(st, z, me.dv, c), c)[1]
      continue
    end
    p = ptrs[c]
    acc = 0.0
    for q in 1:nq
      φq = 0.0
      for a in 1:na
        φq += N[q, a] * _nodal(data, z, me.dv, p + a - 1)
      end
      acc += w[q, c] * (me.kind === :step ? (φq >= 0 ? 1.0 : 0.0) : φq)
    end
    out[c] = acc
  end
  out
end

# M_k = Σ_K |∫_K χ_k − ∫_K χ_{k−1}| / ∫ χ_k, and χ_k becomes the previous one
_material_change!(::Nothing, z) = NaN
function _material_change!(me::_MaterialMeter, z)
  _cell_material!(me.cur, me, z)
  num = sum(Broadcast.instantiate(Broadcast.broadcasted((a, b) -> abs(a - b), me.cur, me.prev)))
  den = sum(me.cur)
  copyto!(me.prev, me.cur)
  den > 0 ? num / den : NaN
end

# τ or Δt continued (Parameter), a rejected step, or the nominal Δt back after one
function _sync_parameters!(opt::RDStep, s::RDState, retry::Bool)
  τ, Δt = _check_τΔt(opt, s.ℓ2)
  c = _coef(opt, s.ℓ2)
  changed = c != s.c || Δt != s.Δt_nom
  s.τ, s.c, s.Δt_nom = τ, c, Δt
  if changed || (!retry && s.Δt != Δt)
    retry || (s.Δt = Δt)
    _rebuild!(opt, s)
  end
  s
end

# the sensitivity of the step, with respect to the physical field (:physical) or to the design
function _rd_gradient!(g, opt::RDStep, s::RDState, oracle, z)
  ctx = s.ctx
  (opt.sensitivity[] === :physical && ctx isa OptContext) || return gradient!(g, oracle, z)
  # setfield! with constant names: no allocation (set_context! converts to the type of a field found at run time)
  setfield!(ctx, :void_weight, opt.void_weight)
  setfield!(ctx, :sensitivity, :physical)
  try
    gradient!(g, oracle, z)
  finally
    setfield!(ctx, :sensitivity, :design)
  end
end

# the normalisation C of the sensitivity: 0 only for a zero sensitivity (diffusion alone); not finite otherwise: a failure
function _normalization(opt::RDStep, s::RDState)
  C = opt.normalize(s.g, s.m, s.area)
  isfinite(C) && return Float64(C)
  all(iszero, s.g) && return 0.0
  throw(OptimizationFailure("ReactionDiffusion: the normalisation of the sensitivity (" *
                            (opt.normalize isa Function ? "function of the user" : string(opt.normalize)) * ") returned $C"))
end

# r = −τℓ²(K z + k_d) − C g, φ* = z + A⁻¹ r (the arithmetic of the step, without allocations, and one solve)
function _rd_rhs!(s::RDState, z, C)
  mul!(s.r, s.K, z)
  c = s.c
  @. s.r = -c * (s.r + s.kd) - C * s.g
  s
end

function Optimizers.step!(opt::RDStep, s::RDState, z, oracle, ctx)
  retry = s.shrunk
  s.shrunk = false
  _sync_parameters!(opt, s, retry)
  f = objective(oracle, z)
  isfinite(f) || return StepInfo{1}(false, f, NaN, NaN, 0.0, s.Δt, 1, NaN, (0.0,), (NaN,))
  _rd_gradient!(s.g, opt, s, oracle, z)
  g0 = s.kind === :none ? 0.0 : constraint(oracle, 1, z)
  C = _normalization(opt, s)
  _rd_rhs!(s, z, C)
  _zero_pins!(s.r, s.pin)                       # phi_bc: identity rows, no increment at the held values
  _rd_solve!(s.δ, opt, s, s.r)
  _zero_pins!(s.δ, s.pin)
  @. s.φs = z + s.δ
  all(isfinite, s.φs) ||
    throw(OptimizationFailure("ReactionDiffusion: the solve of the step gave values that are not finite"))
  copyto!(s.zold, z)
  lb, ub = bounds(oracle)
  if s.kind === :none
    @. z = clamp(s.φs, lb, ub)
    λ, viol = NaN, 0.0
  else
    # the target, lowered at most dg; a step shrunk after a rejection lowers it in proportion to Δt
    gk = isfinite(s.dg) ? max(0.0, g0 - s.dg * s.Δt / s.Δt_nom) : 0.0
    λ, Gλ = _multiplier!(opt, s, oracle, gk, lb, ub)
    @. z = clamp(s.φs - λ * s.φc, lb, ub)
    s.λ = λ
    viol = max(0.0, Gλ + gk)
  end
  @. s.δ = z - s.zold
  # the fraction of the domain that changed phase (the lumped mass of the nodes where φ changed sign)
  s.phase = s.interface ?
    sum(Broadcast.instantiate(Broadcast.broadcasted((a, b, w) -> ((a >= 0) != (b >= 0)) ? w : 0.0, s.zold, z, s.m))) / s.area : NaN
  StepInfo{1}(true, f, NaN, NaN, maximum(abs, s.δ), s.Δt, 1, NaN, (viol,), (λ,))
end

# ---------------------------------------------------------------------------------------------------------------
# The step with the double well: `substeps` times diffusion (implicit with the factorised operator, or explicit) and
# then the semi-implicit pointwise reaction of Takezawa et al. (2010, Eqs. 44–45) with the multiplier λ of the volume
# inside the tilt term, found by a root on vectors at every substep

# The pointwise reaction of a value φ diffused to ψ, with the tilt G = η C g/m + λ, on φ̂ = (φ − lb)/(ub − lb):
# ∂φ̂/∂t = φ̂(1 − φ̂) r with r = 4W(φ̂ − ½) − 30 G φ̂(1 − φ̂), integrated semi-implicitly so that the result stays in
# [0, 1] for any Δt (the factor that would leave it is taken implicitly). Non-increasing in G; 0 and 1 are fixed points.
@inline function _dw_point(φ, ψ, G, Δt, W, lb, ub)
  w = ub - lb
  p = (φ - lb) / w
  a = clamp((ψ - lb) / w, 0.0, 1.0)
  r = 4W * (p - 0.5) - 30 * G * p * (1 - p)
  v = r <= 0 ? a / (1 - Δt * (1 - p) * r) : (a + Δt * p * r) / (1 + Δt * p * r)
  lb + w * clamp(v, 0.0, 1.0)
end

# the reaction of every free value for the multiplier λ into out (out may be z itself)
function _dw_react!(out, z, s::RDState, λ, W, lb, ub)
  φs, gn, Δt = s.φs, s.gn, s.Δt
  @inbounds for i in eachindex(out)
    out[i] = _dw_point(z[i], φs[i], gn[i] + λ, Δt, W, _bound(lb, i), _bound(ub, i))
  end
  out
end

# the diffusion of a substep, ψ into s.φs: implicit (m/Δt + τℓ²K) ψ = m z/Δt − τℓ² k_d (one back-substitution), or
# explicit ψ = z − Δt τℓ² (K z + k_d)/m
function _dw_diffuse!(opt::_DWStep, s::RDState, z)
  c = s.c
  if opt.reaction.scheme === :explicit
    mul!(s.r, s.K, z)
    @. s.φs = z - s.Δt * c * (s.r + s.kd) / s.m
  else
    if s.M === nothing
      @. s.r = s.m * z / s.Δt - c * s.kd
    else
      mul!(s.r, s.M, z)
      @. s.r = s.r / s.Δt - c * s.kd
    end
    _rd_solve!(s.φs, opt, s, s.r)
  end
  all(isfinite, s.φs) ||
    throw(OptimizationFailure("ReactionDiffusion: the diffusion of a substep of the double well gave values that are not finite"))
  s
end

# G(λ) = g(R(z, ψ; η C g/m + λ)) − g_j: a linear constraint (vectors only) or one evaluated by the oracle
struct _DWLinearG{A,Z,L,U,S}
  a::A
  V::Float64
  z::Z
  s::S
  lb::L
  ub::U
  W::Float64
  gk::Float64
end
function (G::_DWLinearG)(λ)
  s = G.s
  _dw_react!(s.zt, G.z, s, λ, G.W, G.lb, G.ub)
  s.nvol += 1
  dot(G.a, s.zt) - G.V - G.gk
end

struct _DWOracleG{O,Z,L,U,S}
  oracle::O
  z::Z
  s::S
  lb::L
  ub::U
  W::Float64
  gk::Float64
end
function (G::_DWOracleG)(λ)
  s = G.s
  _dw_react!(s.zt, G.z, s, λ, G.W, G.lb, G.ub)
  s.nvol += 1
  constraint(G.oracle, 1, s.zt) - G.gk
end

# the multiplier of a substep: G is non-increasing in λ (the reaction is); the bracket ±Λ is wide enough to saturate
# the reaction at the interface. A target out of reach in this substep (it cannot remove or add that much material
# at the interface) takes the end of the bracket: the next substeps and iterations catch up (the violation is reported)
function _dw_multiplier!(opt::_DWStep, s::RDState, oracle, z, gj, lb, ub)
  W = opt.reaction.W
  sc = 1 + maximum(abs, s.gn)
  Λ = 1e3 * sc
  lo = gj > 0 ? -Λ : 0.0                       # descending target: equality; at the final one: λ ≥ 0
  maxit = max(opt.volume.maxiter, 100)
  λ, Gλ, status = if s.kind === :linear
    a, V = linear_constraint(oracle, 1)
    _root(_DWLinearG(a, V, z, s, lb, ub, W, gj), nothing, s.λ, lo, Λ, 0.1 * sc, opt.gtol[], maxit)
  else
    _root(_DWOracleG(oracle, z, s, lb, ub, W, gj), nothing, s.λ, lo, Λ, 0.1 * sc, opt.gtol[], maxit)
  end
  status === :nonfinite &&
    throw(OptimizationFailure("ReactionDiffusion: the constraint is not finite at a trial design of the multiplier"))
  λ, Gλ
end

function Optimizers.step!(opt::_DWStep, s::RDState, z, oracle, ctx)
  retry = s.shrunk
  s.shrunk = false
  _sync_parameters!(opt, s, retry)
  f = objective(oracle, z)
  isfinite(f) || return StepInfo{1}(false, f, NaN, NaN, 0.0, s.Δt, 1, NaN, (0.0,), (NaN,))
  _rd_gradient!(s.g, opt, s, oracle, z)
  g0 = s.kind === :none ? 0.0 : constraint(oracle, 1, z)
  C = _normalization(opt, s)
  dw = opt.reaction
  η = dw.η
  @. s.gn = η * C * s.g / s.m
  copyto!(s.zold, z)
  lb, ub = bounds(oracle)
  # the target of the iteration, lowered at most dg (in proportion to Δt after a rejection), reached linearly over
  # the substeps
  gk = (s.kind === :none || !isfinite(s.dg)) ? 0.0 : max(0.0, g0 - s.dg * s.Δt / s.Δt_nom)
  n = s.substeps
  λ = s.kind === :none ? NaN : s.λ
  viol = 0.0
  for j in 1:n
    _dw_diffuse!(opt, s, z)
    if s.kind === :none
      _dw_react!(z, z, s, 0.0, dw.W, lb, ub)
    else
      gj = g0 > gk ? gk + (g0 - gk) * (n - j) / n : gk
      λ, Gλ = _dw_multiplier!(opt, s, oracle, z, gj, lb, ub)
      s.λ = λ
      _dw_react!(z, z, s, λ, dw.W, lb, ub)
      viol = max(0.0, Gλ + gj)
    end
  end
  @. s.δ = z - s.zold
  StepInfo{1}(true, f, NaN, NaN, maximum(abs, s.δ), s.Δt, 1, NaN, (viol,), (λ,))
end

# grey measure of the design, M_nd = Σᵢ mᵢ 4φ̂ᵢ(1 − φ̂ᵢ)/|D| (nodal, the free values; frozen values are 0 or 1)
function grey_measure(::RDStep, s::RDState)
  lb, w = s.lb, s.ub - s.lb
  4 * sum(Broadcast.instantiate(Broadcast.broadcasted((z, m) -> (p = (z - lb) / w; m * p * (1 - p)), s.zref, s.m))) / s.area
end

# The events of the double well once the state is set up (init, and the memory of a resumed run restored): T, the
# substeps, Δt, Δt_lim and the width of the interface in mean cell sizes
function setup_events(opt::_DWStep, s::RDState, first::Bool)
  dw = opt.reaction
  c = s.c
  wtxt = c > 0 ? ", width of the interface ξ = √(τℓ²/2W) = $(_g(sqrt(c / (2dw.W)) / s.hmean)) h̄ (h̄ = (|D|/cells)^(1/d) = " *
                 "$(_g(s.hmean)), the mean cell size)" : ", no diffusion (τ = 0): no width of the interface"
  ev = [("· double well: " * _dw_time_text(dw, s) * " (Δt_lim = $(_g(s.Δtlim)))" * wtxt, :cyan)]
  first && s.settled && push!(ev, ("· double well settled at iteration $(s.settle_iter) (resumed): one substep per iteration", :cyan))
  ev
end

# the linear reaction records the accepted design for the limit cycle (no events, no allocation)
iteration_events!(opt::RDStep, s::RDState, k, maxiter, met, f) = (_cycle_record!(s.cycle, s.zref, s.m); nothing)

# a run at maxiter in a limit cycle: the reason and the line of solve!
function maxiter_note(::RDStep, s::RDState)
  c = _limit_cycle(s.cycle, s.ub - s.lb)
  c === nothing && return nothing
  :limit_cycle, "maxiter in a limit cycle: the design comes back every $(c.period) iterations (change " *
                @sprintf("%.2e", c.change) * " per iteration over the last $(_CYCLE_WINDOW)); the step is too long for " *
                "this problem: reduce Δt (now $(_g(s.Δt_nom)), try $(_g(s.Δt_nom / 2)))"
end
maxiter_note(::_DWStep, s::RDState) = nothing

# The settling of the double well, after each accepted iteration: with settle, one substep from the iteration where the
# constraints are met and the relative range of the objective over the window is below its tolerance (no events and
# no allocation otherwise)
function iteration_events!(opt::_DWStep, s::RDState, k, maxiter, met, f)
  dw = opt.reaction
  (dw.settle && !s.settled && s.substeps > 1) || return nothing
  if met && isfinite(f)
    _push_window!(s, f)
  else
    fill!(s.fwin, NaN)
    s.nwin = 0
  end
  (s.nwin >= dw.settle_window && _window_range(s.fwin) <= dw.settle_tol) || return nothing
  s.substeps = 1
  s.settled = true
  s.settle_iter = k
  [("· double well settled at iteration $k (constraints met and objective range below $(_g(dw.settle_tol)) over " *
    "$(dw.settle_window) iterations): one substep per iteration from now on", :cyan)]
end

# T = n × Δt per iteration (the nominal substeps)
_dw_time_text(dw::DoubleWell, s::RDState) =
  "T = $(_g(s.nsub * s.Δt_nom)) per iteration = $(s.nsub) substep" * (s.nsub == 1 ? "" : "s") * " × Δt = $(_g(s.Δt_nom))" *
  (dw.substeps == 0 ? "" : " (substeps given)")

# the default stop is held until the iteration after the settling (with settle and more than one substep): before it
# the frozen substeps keep a cycle of the interface and the material and objective windows can be met while the
# design is still changing
stop_allowed(opt::_DWStep, s::RDState, k) = !opt.reaction.settle || s.nsub == 1 || (s.settled && s.settle_iter < k)

# a continuation jump: the substeps and the window of the settling start again (the stage changes the problem)
function _restart_settling!(s::RDState)
  s.substeps = s.nsub
  s.settled = false
  s.settle_iter = 0
  fill!(s.fwin, NaN)
  s.nwin = 0
  s
end

function _push_window!(s::RDState, f)
  w = s.fwin
  @inbounds for i in 1:length(w)-1
    w[i] = w[i+1]
  end
  w[end] = f
  s.nwin = min(s.nwin + 1, length(w))
  s
end
function _window_range(w)
  lo, hi = extrema(w)
  (hi - lo) / maximum(abs, w)
end

# G(λ) = g(clamp(φ* − λ φ̌)) − g_k: a linear constraint (vectors only) or one evaluated by the oracle
struct _LinearG{A,L,U,S}
  a::A
  V::Float64
  s::S
  lb::L
  ub::U
  gk::Float64
end
function (G::_LinearG)(λ)
  s = G.s
  @. s.zt = clamp(s.φs - λ * s.φc, G.lb, G.ub)
  s.nvol += 1
  dot(G.a, s.zt) - G.V - G.gk
end

struct _OracleG{O,L,U,S}
  oracle::O
  s::S
  lb::L
  ub::U
  gk::Float64
end
function (G::_OracleG)(λ)
  s = G.s
  @. s.zt = clamp(s.φs - λ * s.φc, G.lb, G.ub)
  s.nvol += 1
  constraint(G.oracle, 1, s.zt) - G.gk
end

# G of Step() from the material meter: the volume of the clipped trial, quadrature point by quadrature point (the cell
# materials go to me.cur, which material_change recomputes)
struct _MeterG{M,L,U,S}
  me::M
  s::S
  lb::L
  ub::U
  gk::Float64
end
function (G::_MeterG)(λ)
  s = G.s
  @. s.zt = clamp(s.φs - λ * s.φc, G.lb, G.ub)
  s.nmeter += 1
  (sum(_cell_material!(G.me.cur, G.me, s.zt)) - s.vref) / s.vscale - G.gk
end

# the bracket [a, b] of Step() is closed when at most one quadrature point of the Volume changes side between the trials
# of a and b (the jump of G is then that of one point: b is the feasible end), or when the trials differ by less than
# 1e-12 (several points that change side at the same λ)
struct _QuadClosed{M,L,U,S}
  me::M
  s::S
  lb::L
  ub::U
end
function (c::_QuadClosed)(a, b)
  me, s = c.me, c.s
  (b - a) * maximum(s.φc) <= 1e-12 && return true
  crossings = 0
  data, ptrs, N = me.data, me.ptrs, me.N
  nq, na = size(N, 1), size(N, 2)
  @inbounds for k in 1:length(ptrs)-1               # ptrs has one entry more than the cells
    p = ptrs[k]
    for q in 1:nq
      φa = 0.0
      φb = 0.0
      for i in 1:na
        d = data[p+i-1]
        if d > 0
          φa += N[q, i] * clamp(s.φs[d] - a * s.φc[d], _bound(c.lb, d), _bound(c.ub, d))
          φb += N[q, i] * clamp(s.φs[d] - b * s.φc[d], _bound(c.lb, d), _bound(c.ub, d))
        else
          φa += N[q, i] * me.dv[-d]
          φb += N[q, i] * me.dv[-d]
        end
      end
      ((φa >= 0) != (φb >= 0)) && (crossings += 1) > 1 && return false
    end
  end
  true
end
_bound(b::Real, d) = b
_bound(b::AbstractVector, d) = b[d]

# −Σ aᵢ φ̌ᵢ over the values not clipped at the last trial
_clipped_slope(a, s::RDState, lb, ub) =
  -sum(Broadcast.instantiate(Broadcast.broadcasted((ai, c, t, l, u) -> (l < t < u) ? ai * c : 0.0, a, s.φc, s.zt, lb, ub)))

struct _LinearDG{A,L,U,S}
  a::A
  s::S
  lb::L
  ub::U
end
(D::_LinearDG)(λ) = _clipped_slope(D.a, D.s, D.lb, D.ub)

struct _OracleDG{O,L,U,S}
  oracle::O
  s::S
  lb::L
  ub::U
end
function (D::_OracleDG)(λ)
  constraint_gradient!(D.s.gv, D.oracle, 1, D.s.zt)      # at the last trial (the last call to constraint)
  _clipped_slope(D.s.gv, D.s, D.lb, D.ub)
end

function _multiplier!(opt::RDStep, s::RDState, oracle, gk, lb, ub)
  vol = opt.volume
  # bracket from the bounds: below λlo every value is at its upper bound, above λhi at its lower bound
  # (the values held by phi_bc have φ̌ = 0 and do not move with λ: left out, or a held value at a bound gives 0/0)
  λlo, λhi = if isempty(s.pinned)
    (minimum(Broadcast.instantiate(Broadcast.broadcasted((p, u, c) -> (p - u) / c, s.φs, ub, s.φc))),
     maximum(Broadcast.instantiate(Broadcast.broadcasted((p, l, c) -> (p - l) / c, s.φs, lb, s.φc))))
  else
    (minimum(Broadcast.instantiate(Broadcast.broadcasted((p, u, c, q) -> q ? Inf : (p - u) / c, s.φs, ub, s.φc, s.pinned))),
     maximum(Broadcast.instantiate(Broadcast.broadcasted((p, l, c, q) -> q ? -Inf : (p - l) / c, s.φs, lb, s.φc, s.pinned))))
  end
  lo = gk > 0 ? λlo : 0.0                       # descending target: equality; at the final one: λ ≥ 0
  hi = max(λhi, lo)
  s0 = 0.02 / s.Δt                              # a shift of 0.02 of φ
  λ, Gλ, status = if s.kind === :linear
    a, V = linear_constraint(oracle, 1)
    _root(_LinearG(a, V, s, lb, ub, gk), _LinearDG(a, s, lb, ub), s.λ, lo, hi, s0, opt.gtol[], vol.maxiter, _Closed(s, lb, ub))
  elseif s.kind === :newton
    _root(_OracleG(oracle, s, lb, ub, gk), _OracleDG(oracle, s, lb, ub), s.λ, lo, hi, s0, opt.gtol[], vol.maxiter, _Closed(s, lb, ub))
  elseif s.kind === :meter
    # cheap and exact evaluations: as many as needed to bracket one quadrature point (at most 200)
    _root(_MeterG(s.meter, s, lb, ub, gk), nothing, s.λ, lo, hi, s0, opt.gtol[], max(vol.maxiter, 200),
          _QuadClosed(s.meter, s, lb, ub))
  else
    # Step() without the meter (a Volume over part of the domain, or another constraint): the width of the bracket
    _root(_OracleG(oracle, s, lb, ub, gk), nothing, s.λ, lo, hi, s0, opt.gtol[], vol.maxiter,
          (a, b) -> (b - a) * maximum(s.φc) <= 1e-9)
  end
  status === :nonfinite &&
    throw(OptimizationFailure("ReactionDiffusion: the constraint is not finite at a trial design of the multiplier"))
  status === :infeasible &&
    throw(ArgumentError("ReactionDiffusion: the constraint cannot be met within the bounds: with every free value at " *
                        "its lower bound it is still violated by $(@sprintf("%.3g", Gλ + gk)) (scaled)" *
                        _zone_hint(_fo(oracle)) *
                        (isempty(s.pin) ? "" : "; the $(length(s.pin)) values held by phi_bc count as they are: is " *
                                                "their material above the bound?")))
  λ, Gλ
end

# When the bracket [a, b] of the multiplier is closed. For a continuous G (linear, Ersatz()) a safeguard: the trial
# designs differ by less than 1e-12 of the range of the bounds. For Step(), see _QuadClosed.
struct _Closed{S}
  s::S
  range::Float64
end
_Closed(s, lb, ub) = _Closed(s, Float64(minimum(Broadcast.instantiate(Broadcast.broadcasted(-, ub, lb)))))
(c::_Closed)(a, b) = (b - a) * maximum(c.s.φc) <= 1e-12 * c.range

# _root(G, dG, x0, lo, hi, s0, tol, maxit, closed) -> (x, G(x), status)
# Root of a non-increasing `G` on `[lo, hi]` from `x0`: Newton with `dG` (if not `nothing`) while it stays inside the
# bracket, regula falsi (Illinois) otherwise; while only one side of the root is known, steps of `s0`, doubled each
# time, towards the other one (at most to `lo` or `hi`). Ends when `|G| ≤ tol`, after `maxit` evaluations, or when
# `closed(a, b)`; a tolerance that is not met ends on the feasible side (`G ≤ 0`; the bound `hi`, where every value is
# at its lower bound, if no feasible trial was seen). `status`: `:ok`; `:infeasible` when `G(hi) > tol`; `:upper`
# when `G(lo) < -tol` (then `x = lo`); `:nonfinite` when `G` is not finite.
function _root(G, dG, x0, lo, hi, s0, tol, maxit, closed = (a, b) -> b - a <= 1e-14 * max(1.0, abs(a), abs(b)))
  x = clamp(x0, lo, hi)
  gx = G(x)
  nev = 1
  isfinite(gx) || return x, gx, :nonfinite
  abs(gx) <= tol && return x, gx, :ok
  a, fa, b, fb = gx > 0 ? (x, gx, hi, NaN) : (lo, NaN, x, gx)
  st = s0
  side = 0
  while nev < maxit
    if gx > 0 && x >= hi
      return x, gx, :infeasible
    elseif gx < 0 && x <= lo
      return x, gx, (lo == 0 ? :ok : :upper)    # λ = 0: the inequality is inactive
    end
    newton = false
    xn = NaN
    if dG !== nothing
      d = dG(x)
      if d < 0
        xn = x - gx / d
        newton = a < xn < b
      end
    end
    if !newton
      if isnan(fb)
        xn = min(x + st, b)
        st *= 2
      elseif isnan(fa)
        xn = max(x - st, a)
        st *= 2
      else
        xn = (a * fb - b * fa) / (fb - fa)
        (a < xn < b) || (xn = (a + b) / 2)
      end
    end
    x = xn
    gx = G(x)
    nev += 1
    isfinite(gx) || return x, gx, :nonfinite
    abs(gx) <= tol && return x, gx, :ok
    if gx > 0
      a, fa = x, gx
      (!newton && side == 1 && !isnan(fb)) && (fb /= 2)     # Illinois: the end kept twice is halved
      side = 1
    else
      b, fb = x, gx
      (!newton && side == -1 && !isnan(fa)) && (fa /= 2)
      side = -1
    end
    (!isnan(fa) && !isnan(fb) && closed(a, b)) && break
  end
  gx > 0 && x >= hi && return x, gx, :infeasible
  if gx > tol                                  # end on the feasible side (b = hi if no feasible trial was seen)
    x = b
    gx = G(x)
    isfinite(gx) || return x, gx, :nonfinite
    gx > tol && return x, gx, :infeasible
  end
  x, gx, :ok
end

function Optimizers.shrink!(opt::RDStep, s::RDState, factor)
  s.Δt *= factor
  s.shrunk = true
  _rebuild!(opt, s)
  s
end

Optimizers.reset!(opt::RDStep, s::RDState) = (s.shrunk = false; s.cycle.n = 0; s)   # the window of the cycle starts again
Optimizers.reset!(opt::_DWStep, s::RDState) = (s.shrunk = false; _restart_settling!(s))
Optimizers.objective_changed!(::RDStep, s::RDState) = s
Optimizers.handles(opt::RDStep, c::ConstraintInfo) =
  opt.volume !== nothing && is_upper(c) && c.hi == 0 && c.design_only && !c.field
Optimizers.max_native(opt::RDStep) = opt.volume === nothing ? 0 : 1
Optimizers.constraint_tol(opt::RDStep) = opt.volume === nothing ? Inf : isnan(opt.gtol[]) ? opt.volume.tol : opt.gtol[]
phase_change(::RDStep, s::RDState) = s.phase
material_change(::RDStep, s::RDState) = _material_change!(s.meter, s.zref)
material_available(::RDStep, s::RDState) = s.meter !== nothing
# the solves with the operator of the step (history.step_solves): the step, the implicit substeps of the double well
# and the unit response φ̌ of the exact volume when it is solved (at each factorisation, with held values); the φ̌ of
# init (start, resume, rebuild) is counted from init, so the loop puts it in the summary and in no row
step_solves(::RDStep, s::RDState) = s.nsolves

# the native constraint of ExactVolume: the one named, or the one built with Volume (exactly one)
function _auto_native(opt::RDStep, problem, infos, names)
  opt.volume === nothing && return Int[]
  want = opt.volume.constraint
  if want !== nothing
    i = findfirst(==(want), names)
    i === nothing && throw(ArgumentError("ExactVolume: constraint = $(repr(want)) is not a constraint of the problem " *
                                         "(its constraints: $(join(names, ", ")))"))
    handles(opt, infos[i]) || throw(ArgumentError("ExactVolume: the constraint $want is not an inequality g ≤ 0 " *
                                                  "evaluated without a state"))
    return [i]
  end
  cand = [i for (i, c) in enumerate(values(problem.constraints)) if is_volume(c.F) && handles(opt, infos[i])]
  length(cand) == 1 && return cand
  isempty(cand) && throw(ArgumentError("ReactionDiffusion: ExactVolume (the default of volume) treats the constraint " *
    "built with Volume(…) (g ≤ 0), and the problem has none. To go on: add a Volume constraint; or name another " *
    "constraint g ≤ 0 with ReactionDiffusion(…; lagrangian = AugmentedLagrangian(native = (:name,))); or, for a problem " *
    "without a volume (or without constraints), use ReactionDiffusion(…; volume = nothing)"))
  throw(ArgumentError("ReactionDiffusion: the problem has $(length(cand)) constraints built with Volume(…) " *
    "($(join(names[cand], ", "))): choose the one the step treats with ReactionDiffusion(…; lagrangian = " *
    "AugmentedLagrangian(native = (:name,)))"))
end
Optimizers.computes_kkt(::RDStep) = false
reports_stationarity(::RDStep) = false
_checks_linear_native(::RDStep) = true          # the step may leave a linear volume violated on purpose (max_step)
Optimizers.memory(::RDStep, s::RDState, z) = (λ = s.λ,)
function Optimizers.restore_memory!(::RDStep, s::RDState, z, v::NamedTuple)
  keys(v) == (:λ,) || throw(ArgumentError("ReactionDiffusion: the saved memory has entries $(keys(v)), expected (:λ,)"))
  s.λ = v.λ
  s
end
# with the double well: also the settling and the window of the objective that decides it (the substeps follow: 1
# once settled, those of the current setup otherwise)
_dw_memory_keys(w) = (:λ, :settled, :settle_iter, :nwin, ntuple(i -> Symbol("f", i), w)...)
Optimizers.memory(::_DWStep, s::RDState, z) =
  NamedTuple{_dw_memory_keys(length(s.fwin))}((s.λ, Float64(s.settled), Float64(s.settle_iter), Float64(s.nwin),
                                               ntuple(i -> s.fwin[i], length(s.fwin))...))
function Optimizers.restore_memory!(::_DWStep, s::RDState, z, v::NamedTuple)
  keys(v) == _dw_memory_keys(length(s.fwin)) ||
    throw(ArgumentError("ReactionDiffusion: the saved memory has entries $(keys(v)), expected " *
                        "$(_dw_memory_keys(length(s.fwin))) (DoubleWell with a settle window of $(length(s.fwin)))"))
  s.λ = v.λ
  s.settled = v.settled != 0
  s.substeps = s.settled ? 1 : s.nsub
  s.settle_iter = Int(v.settle_iter)
  s.nwin = Int(v.nwin)
  for i in eachindex(s.fwin)
    s.fwin[i] = v[Symbol("f", i)]
  end
  s
end

# ReactionDiffusion stops when the constraints are met, the material changes less than 2e-3 (relative) in each of the
# last 5 iterations and the objective varies less than 1e-3 (relative range) over the last 10, the windows counted with
# the constraints met (decision of Jesús, 2026-11-24, from the study of stopping criteria on the cantilever)
default_stop(::RDStep) = StopCriteria(material_tol = 2e-3, material_window = 5, objective_range = 1e-3, window = 10,
                                      combine = :all)
# with the double well the interface keeps a small cycle (1–2 % of the material per iteration before settling, a few
# per mille after it): material_tol = 1e-2, the rest the same (decision of Jesús, 2026-11-25)
default_stop(::_DWStep) = StopCriteria(material_tol = 1e-2, material_window = 5, objective_range = 1e-3, window = 10,
                                       combine = :all)

summary_note(::Optimizer, state) = ""
summary_note(::RDStep, s::RDState) =
  "  reaction–diffusion: $(s.nfactor) factorisation" * (s.nfactor == 1 ? "" : "s") *
  ", $(s.nvol) evaluations of the constraint" * (s.nmeter == 0 ? "" : ", $(s.nmeter) of the volume by the material meter") *
  _dw_note(s)
_dw_note(s::RDState) = isempty(s.gn) ? "" :
  "; double well: $(s.nsub) substep" * (s.nsub == 1 ? "" : "s") * " of Δt = $(_g(s.Δt_nom)) per iteration (Δt_lim $(_g(s.Δtlim)))" *
  (s.settled ? ", 1 from iteration $(s.settle_iter + 1) (settled)" : "")

Base.show(io::IO, ::RDStep) = print(io, "RDStep")

# ---------------------------------------------------------------------------------------------------------------
# phi_bc: values of the design field held fixed by the step (Otomori et al. 2015: φ = 0 on ∂D; Yamada et al. 2010,
# Cui et al. 2023: φ = 1 on the boundary where the load acts)

# phi_bc as given → :neumann, :zero_boundary or a vector of "tag" => value
function _phi_bc_arg(x)
  x isa Symbol && (x in (:neumann, :zero_boundary) ? (return x) :
    throw(ArgumentError("ReactionDiffusion: phi_bc must be :neumann, :zero_boundary or \"tag\" => value pairs, got $(repr(x))")))
  pairs_ = x isa Pair ? (x,) : x
  ok = (pairs_ isa Tuple || pairs_ isa AbstractVector) && !isempty(pairs_) &&
       all(q -> q isa Pair && q.first isa AbstractString && q.second isa Real && isfinite(q.second), pairs_)
  ok || throw(ArgumentError("ReactionDiffusion: phi_bc must be :neumann, :zero_boundary or \"tag\" => value pairs " *
                            "(a pair or a tuple of pairs, the tag a String and the value a finite number), got $(repr(x))"))
  v = Pair{String,Float64}[String(q.first) => Float64(q.second) for q in pairs_]
  allunique(first.(v)) || throw(ArgumentError("ReactionDiffusion: phi_bc gives a tag more than once: " *
                                              join(unique(filter(t -> count(==(t), first.(v)) > 1, first.(v))), ", ")))
  v
end

_phi_bc_text(x::Symbol) = repr(x)
_phi_bc_text(x::Vector) = "(" * join(("\"$(q.first)\" => $(_g(q.second))" for q in x), ", ") * (length(x) == 1 ? ",)" : ")")


# the vertices of the background model on the boundary of the design domain Ω: those of the facets of exactly one
# cell of Ω (its topology, not a tag)
function _boundary_vertex_mask(Ω, topo, cells, D)
  mask = fill(false, Gridap.Geometry.num_faces(topo, 0))
  active = fill(false, Gridap.Geometry.num_faces(topo, D))
  active[cells] .= true
  f2c = Gridap.Geometry.get_faces(topo, D - 1, D)
  f2v = Gridap.Geometry.get_faces(topo, D - 1, 0)
  for f in 1:length(f2c)
    count(c -> active[c], f2c[f]) == 1 || continue
    for v in f2v[f]
      mask[v] = true
    end
  end
  mask
end

function _phi_bc_nodes(spec, U, lb, ub)
  spec === :neumann && return _NO_PINS
  Ω = get_triangulation(U)
  D = num_cell_dims(Ω)
  items = spec === :zero_boundary ? [("", 0.0)] : [(q.first, q.second) for q in spec]
  for (tag, x) in items
    lb <= x <= ub || throw(ArgumentError(spec === :zero_boundary ?
      "ReactionDiffusion: phi_bc = :zero_boundary holds 0, outside the bounds [$(_g(lb)), $(_g(ub))] of the design field" :
      "ReactionDiffusion: phi_bc: the value $(_g(x)) of \"$tag\" is outside the bounds [$(_g(lb)), $(_g(ub))] of the design field"))
  end
  model = get_background_model(Ω)
  topo = Gridap.Geometry.get_grid_topology(model)
  c2v = Gridap.Geometry.get_faces(topo, D, 0)
  cells = Gridap.Geometry.get_glue(Ω, Val(D)).tface_to_mface
  labels = get_face_labeling(model)
  ids = get_cell_dof_ids(U)
  nfree = num_free_dofs(U)
  dval = fill(NaN, nfree)                       # the value held at each value of z (NaN: none)
  dtag = zeros(Int, nfree)                      # the tag that gave it
  seen = zeros(Int, nfree)                      # the last tag that counted it
  frozen = Set{Int}()
  pertag = zeros(Int, length(items))
  for (k, (tag, x)) in enumerate(items)
    vmask = if spec === :zero_boundary
      _boundary_vertex_mask(Ω, topo, cells, D)
    else
      # the vertices of the tag: those that Gridap makes Dirichlet with dirichlet_tags = tag (a P1 field)
      tag in labels.tag_to_name ||
        throw(ArgumentError("ReactionDiffusion: phi_bc: \"$tag\" is not a tag of the model of the design field"))
      Gridap.Geometry.get_face_mask(labels, tag, 0)
    end
    nfro = 0
    for t in eachindex(cells)
      vs = c2v[cells[t]]
      dofs = ids[t]
      for a in eachindex(vs)                    # P1: the local dofs follow the local vertices
        vmask[vs[a]] || continue
        d = dofs[a]
        if d < 0                                # a frozen value of a zone: the zone wins
          push!(frozen, d)
          nfro += 1
        else
          if dtag[d] == 0
            dval[d], dtag[d] = x, k
          elseif dval[d] != x                   # only values of z: a frozen node shared by two tags is no conflict
            throw(ArgumentError("ReactionDiffusion: phi_bc gives two values to a node shared by two tags " *
                                "(\"$(items[dtag[d]][1])\" => $(_g(dval[d])) and \"$tag\" => $(_g(x)))"))
          end
          seen[d] == k || (seen[d] = k; pertag[k] += 1)
        end
      end
    end
    spec === :zero_boundary || pertag[k] > 0 || nfro > 0 ||
      throw(ArgumentError("ReactionDiffusion: phi_bc: the tag \"$tag\" has no node in the design domain"))
  end
  idx = findall(!isnan, dval)
  length(idx) == nfree && throw(ArgumentError("ReactionDiffusion: phi_bc holds every value of the design field: nothing to optimise"))
  _Pins(objectid(U), idx, dval[idx], length(frozen), pertag)
end

# the pins of the design space U: those check_problem computed for it, or computed now
function _pins_for(opt::RDStep, U, lb, ub)
  opt.phi_bc === :neumann && return _NO_PINS
  p = opt.pins[]
  p.space == objectid(U) && return p
  _phi_bc_nodes(opt.phi_bc, U, lb, ub)
end

# identity rows and columns of the operator at the held values (their increment is 0, and they leave the free rows)
function _pin_operator!(A, pinned)
  nz, rv = A.nzval, A.rowval
  @inbounds for j in 1:size(A, 2)
    for p in A.colptr[j]:(A.colptr[j+1]-1)
      i = rv[p]
      (pinned[i] || pinned[j]) && (nz[p] = i == j ? 1.0 : 0.0)
    end
  end
  A
end

# ---------------------------------------------------------------------------------------------------------------
# The method

const _RD_DEFAULTS = (Δt = :auto, normalize = L1Mean(), volume = ExactVolume(), mass = :lumped, void_weight = 1e-3,
                      ls = LUSolver(), solve = nothing, diffusion = nothing, degree = 2, lagrangian = AugmentedLagrangian(),
                      reaction = nothing, phi_bc = :neumann)

const _RD_PRESETS = Dict{Symbol,NamedTuple}(
  :kim2020 => (Δt = 0.1, normalize = L2Norm(), mass = :consistent, volume = nothing,
               lagrangian = AugmentedLagrangian(Bertsekas(μ0 = 0.2, growth = 1.025, window = 1, progress = Inf, μmax = 2.0);
                                                native = ())),
  :takezawa2010 => (reaction = DoubleWell(W = 0.25, η = 20.0, scheme = :explicit, substeps = 20, settle = false),
                    normalize = _TakezawaNorm(), volume = ExactVolume(max_step = 0.01)))

"""
    ReactionDiffusion(; τ, Δt = :auto, normalize = L1Mean(), volume = ExactVolume(), mass = :lumped,
                      void_weight = 1e-3, ls = LUSolver(), solve = nothing, diffusion = nothing, degree = 2,
                      lagrangian = AugmentedLagrangian(), reaction = nothing, phi_bc = :neumann)
    ReactionDiffusion(; κ, reaction = DoubleWell(), kwargs...)

Reaction–diffusion method (Yamada et al. 2010, Choi et al. 2011, Otomori et al. 2015, Kim et al. 2020): the design
field `φ` (one nodal P1 field, `φ ∈ [lb, ub]`) evolves by an implicit step of

    ∂φ/∂t = −C g − λ + τ ℓ² Δφ,

that is `(mass/Δt + τ ℓ² K) δ = −τ ℓ² K z − C g` (`K` the diffusion matrix, `ℓ² = |D|^(2/d)` with `|D|` the measure of
the design domain, so `τ` is dimensionless), `φ* = z + δ`, and then `z = clamp(φ* − λ φ̌, lb, ub)` with the multiplier
`λ` of the volume found exactly at every step ([`ExactVolume`](@ref)). `g` is the derivative of the objective
(plus the terms of the augmented Lagrangian of the other constraints) and `C` its normalisation (`normalize`).

The material is read through the maps of the user: a level set (`bounds = (-1.0, 1.0)`, solid start `init = 1.0`) through
an interface map, `χ = :φ => Ersatz()` or `Step()`; or a density (`bounds = (0.0, 1.0)`) through
`Identity()` and a SIMP interpolation in the weak forms. Frozen zones of the design space (`FieldVariable(…; frozen)`)
are not variables: the step leaves them as they are.

Mandatory (modelling decisions):
- `τ`: diffusion coefficient (dimensionless; a number or a [`Parameter`](@ref HyperShape.Operators.Parameter), which a
  `Continuation` can change, not with `DoubleWell`); larger values give simpler designs with thicker members. Or
  `κ = τ ℓ²` instead (exactly one of the two): the same diffusion as a physical length squared, `τ = κ/ℓ²` with
  `ℓ² = |D|^(2/d)` computed on the mesh (the banner shows both). The operator takes `κ` as given; with `τ` it takes
  `τ ℓ²`, so `τ = κ/ℓ²` with that `ℓ²` gives the run of `κ` bit for bit, while `τ = κ/2` on a domain of measure 2
  can differ in the last bits (the measure is a sum of quadratures, not exactly 2).

The sensitivity of the step is deduced from the design chain when `solve!` starts (the banner says which and why):
- a functional that the step differentiates (the objective, the constraints of the augmented Lagrangian) reads a
  field through an interface map (`Step()`, `Ersatz()`): the derivative with respect to the material, the interface
  map taken as the identity weighted by the material, `(w₀ + (1 − w₀) χ) ∂j/∂χ` (`w₀ = void_weight`): it nucleates
  holes, and the exact derivative through the map would refill the void (its value there is large: weak material,
  large strains); the exact derivative with an interface map is not a method (it lives on the cut cells and nothing
  holds the plateaus);
- a density (no interface map; filters and projections allowed) and `reaction = DoubleWell(…)`: the exact derivative
  with respect to φ.
The variant that only moves the boundary, from a start with holes ([`hole_seed`](@ref HyperShape.Variables.hole_seed)),
is a density with `reaction = DoubleWell(…)`. `hole_seed` also gives perforated starts with an interface map (studies
of the dependence on the start). The keyword `sensitivity = :physical | :design` of earlier versions is still
accepted with a deprecation warning (a value that contradicts the deduced one is an error).
[`check_consistency`](@ref HyperShape.Checks.check_consistency) always checks the
exact derivative; with `Ersatz()` give it steps smaller than the default (`h0 = 1e-3`): larger ones cross the
kinks of the cell fractions (a node changing sign) and the observed rates fall below 2 for a correct derivative.

Optional (each one replaceable, shown in the banner):
- `Δt`: pseudo-time step (number or `Parameter`); `:auto` (default) is `0.2` when the problem reads the design through
  an interface map and `0.4` otherwise (shown in the banner). With a smaller `Δt` the topology depends on the path: the
  design passes through metastable plateaus and the diffusion keeps merging holes long after it looks converged; halved by `RejectStep` when the forward problem does
  not converge at the new design, back to its value at the next step. The defaults were calibrated on compliance: too
  long a step for the problem (a mechanism, a heat conductor) ends in a limit cycle, the design coming back every two
  or three iterations, which `solve!` reports at `maxiter` with a smaller `Δt` to try (the user sets it).
- `normalize`: [`L1Mean`](@ref)`(c)` (default `c = 1`), [`L2Norm`](@ref)`()`, [`MaxAbs`](@ref)`()`, or a function
  `(g, m, area) -> C` (`g` the derivative, `m` the lumped mass, `area` = `|D|`), for example the normalisation of
  Takezawa et al. (2010) without `|D|`, `(g, m, area) -> 1 / sqrt(sum(g .^ 2 ./ m))` (a reduction over a lazy
  broadcast avoids the allocation: `validation/common/presets.jl`).
- `volume`: [`ExactVolume`](@ref)`(; max_step, tol, maxiter)`, or `nothing` (every constraint to the augmented
  Lagrangian). The constraint the step treats is the one built with `Volume`, or the one named in
  `lagrangian = AugmentedLagrangian(native = (:name,))`; giving `native` with `volume = nothing`, or `native = ()` with
  `volume = ExactVolume(…)` written, is an error; `native = ()` with the default `volume` is the same run as
  `volume = nothing` (deprecated: write `volume = nothing`).
- `mass`: `:lumped` (default; the response `φ̌` is positive and `G(λ)` monotone on non-obtuse meshes) or `:consistent`.
- `void_weight`: `w₀` of the sensitivity through an interface map, default `1e-3`; giving it when the sensitivity is
  the exact derivative (a density, `DoubleWell`) is an error (it would have no effect).
- `ls`: the linear solver of the step (a Gridap `LinearSolver`), default `LUSolver()`: the operator is assembled once
  by HyperShape (Gridap's assembler, on the design space), factorised once and again only when `Δt` or `τ` change.
  `solve = (A, b, x, ctx, stale) -> x` replaces it (PETSc, an iterative solver of the user): `A` the operator, `b` the
  right-hand side, `x` the output, `stale` whether `A` changed since the last call. Give one of the two (with `solve`,
  `ls` is not used: an error); neither with `DoubleWell(scheme = :explicit)`, which solves no linear system (nor
  `mass = :consistent`: its substeps use the lumped mass).
- `diffusion = (φ, v) -> ∫(…)dΩ`: the bilinear form of the diffusion (default `∫(∇(φ) ⋅ ∇(v))dΩ` with a quadrature of
  degree `degree`), for an anisotropic diffusion or a Robin term.
- `degree` (default 2): the degree of the quadrature of the design domain, for the default diffusion and also for the
  measure `|D|`, the lumped mass and the consistent mass (so it acts with a `diffusion` of the user too).
- `lagrangian`: the [`AugmentedLagrangian`](@ref HyperShape.Optimizers.AugmentedLagrangian) of the constraints the
  step does not treat (everything but the volume).
- `reaction`: `nothing` (default: the linear reaction `−C g − λ` above) or [`DoubleWell`](@ref)`(…)`, the double-well
  reaction of Takezawa et al. (2010) for a density that only moves its interface, from a start with holes: then
  the sensitivity is the exact derivative, `normalize` defaults to `L2Norm()`, `Δt = :auto` is `T/n` per substep (the time `T` of
  the well per iteration in `n` substeps) and the
  multiplier of `ExactVolume` acts inside the tilt term of the well (its `max_step = :auto` is `0.01`). See its
  docstring for the scheme, the substeps and the settling.
- `phi_bc`: the condition of the design field on the boundary. `:neumann` (default): none, the natural condition of
  the diffusion. `:zero_boundary`: `φ = 0` held on every node of the boundary of the design domain (from the
  topology of its cells, not from a tag; Otomori et al. 2015). `"tag" => value`, or a tuple of such pairs: `φ` held at
  `value` on the nodes of each tag of the model (the nodes that `dirichlet_tags = tag` would make Dirichlet in a P1
  space; Yamada et al. 2010 and Cui et al. 2023 hold `φ = 1` where the load acts), for example
  `phi_bc = ("load" => 1.0,)`. The values must be inside the bounds. They are written into the design when `solve!`
  starts (before the first evaluation) and the step keeps them: identity rows of its operator, no increment and
  `φ̌ = 0` there, so the multiplier of the volume does not move them. They are still values of `z` (their derivative
  is computed, enters the normalisation `C` and is not used). Not a frozen zone: a frozen zone is a set of cells of
  material, not a line of nodes; where a tag touches the frozen values of a zone, the zone wins (the banner says how
  many); a tag with no node in the design domain, a tag given twice and two values on a node of `z` shared by two
  tags are errors. With held values `φ̌` needs one more back-substitution per factorisation. Not with `DoubleWell`.
  A run resumed from a checkpoint starts from the design of the checkpoint (the held values are written into it
  again) and keeps its `scale = :initial` values: those of the design it was started from, with or without
  `phi_bc`.

The settings of papers are keywords like any other: `validation/common/presets.jl` writes those of Kim et al. (2020,
a density: `Δt = 0.1, normalize = L2Norm(), mass = :consistent, volume = nothing, lagrangian =
AugmentedLagrangian(Bertsekas(μ0 = 0.2, growth = 1.025, window = 1, progress = Inf, μmax = 2.0))`) and of Takezawa,
Nishiwaki and Kitamura (2010, the double well: `reaction = DoubleWell(W = 0.25, η = 20, scheme = :explicit,
substeps = 20, settle = false)`, the normalisation `1/‖g‖_L²` without `|D|` and `volume = ExactVolume(max_step = 0.01)`)
as named tuples, `ReactionDiffusion(; τ, KIM2020...)`. The positional presets of earlier versions,
`ReactionDiffusion(:kim2020; τ)` and `(:takezawa2010; τ)`, still work with a deprecation warning. Julia shows
deprecation warnings only with `julia --depwarn=yes` (off by default; on in `Pkg.test()`).

Per iteration: one forward solve, one adjoint (none with `SelfAdjoint()`), one assembly of the sensitivity, one
product `K z` and one solve of the step (no factorisation); the volume costs a few evaluations of the constraint per
step (vectors only for a density; the map and an integral each with an interface map, plus one derivative per Newton
iteration with `Ersatz()`; the summary of `solve!` counts them). The solves of the step are in `history.step_solves`
(with the unit response `φ̌` of the exact volume, solved at each factorisation inside an iteration when values are
held; the `φ̌` of `init`, at the start, a resume or a rebuild, is only in the summary of `solve!`). The default stop
([`default_stop`](@ref)) needs the constraints met, the change of the material `∫|χ_k − χ_{k−1}| / ∫χ_k` below `2e-3`
(`1e-2` with [`DoubleWell`](@ref)) in each of the last 5 iterations and the relative range of the objective below `1e-3` over the last 10, the windows
counted with the constraints met; `StopCriteria(rate_tol)`, `change_tol` and `phase_tol` are options. `√(τ|D|)` is the
length of the diffusion (a perimeter energy), not a minimum thickness: bars of one or two cells can remain. Neither the interface map nor the
stopping criterion is a recommendation: the choice will be validated with more cases. The starting design is not made feasible (the volume goes down from a solid start, `max_step` of `|D|` per
iteration). Checkpoints save the multiplier and the windows of the stop (a resumed run is the uninterrupted one, also
with a larger `maxiter`).
`gtol` and the resolved `Δt` live in the method: one method object serves one `solve!` at a time (not concurrent
runs).
"""
struct ReactionDiffusion{S<:RDStep,L<:AugmentedLagrangian} <: AbstractMethod
  step::S
  lagrangian::L
  preset::Union{Nothing,Symbol}    # the deprecated positional preset, if given
  sources::Dict{Symbol,Symbol}     # :default, :preset or :given, per keyword with a default
  sensitivity::Union{Nothing,Symbol}   # the deprecated keyword sensitivity, if given (checked against the deduced one)
end

needs_gradient(::ReactionDiffusion) = false   # a zero sensitivity is diffusion alone (C = 0)

# the keywords of the deprecated presets, as the warning writes them
const _RD_PRESET_TEXT = Dict{Symbol,String}(
  :kim2020 => "Δt = 0.1, normalize = L2Norm(), mass = :consistent, volume = nothing, lagrangian = " *
              "AugmentedLagrangian(Bertsekas(μ0 = 0.2, growth = 1.025, window = 1, progress = Inf, μmax = 2.0))",
  :takezawa2010 => "reaction = DoubleWell(W = 0.25, η = 20.0, scheme = :explicit, substeps = 20, settle = false), " *
                   "normalize = (g, m, area) -> 1 / sqrt(sum(g .^ 2 ./ m)), volume = ExactVolume(max_step = 0.01)")

ReactionDiffusion(; kwargs...) = _reaction_diffusion(nothing; kwargs...)
ReactionDiffusion(preset::Symbol; kwargs...) = _reaction_diffusion(preset; kwargs...)

function _reaction_diffusion(preset; kwargs...)
  allowed = (:τ, :κ, :sensitivity, keys(_RD_DEFAULTS)...)
  for k in keys(kwargs)
    k in allowed || throw(ArgumentError("ReactionDiffusion: unknown keyword $k; the keywords are $(join(allowed, ", "))"))
  end
  haskey(kwargs, :τ) && haskey(kwargs, :κ) &&
    throw(ArgumentError("ReactionDiffusion: give τ or κ = τ ℓ² (ℓ² = |D|^(2/d)), not both"))
  (haskey(kwargs, :τ) || haskey(kwargs, :κ)) ||
    throw(ArgumentError("ReactionDiffusion: τ is mandatory (the diffusion, dimensionless; for example τ = 2e-4), or give " *
                        "κ = τ ℓ² instead (ℓ² = |D|^(2/d), a physical length squared; for example κ = 1e-5)"))
  κgiven = haskey(kwargs, :κ)
  dname = κgiven ? :κ : :τ
  p = if preset === nothing
    (;)
  else
    haskey(_RD_PRESETS, preset) ||
      throw(ArgumentError("ReactionDiffusion: unknown preset $(repr(preset)); the presets are " *
                          join(repr.(sort!(collect(keys(_RD_PRESETS)))), ", ")))
    Base.depwarn("ReactionDiffusion($(repr(preset)); …) is deprecated (the presets of papers are not part of the API): " *
                 "write its keywords, ReactionDiffusion(; $dname, $(_RD_PRESET_TEXT[preset]), …), or splat a named tuple " *
                 "of them (validation/common/presets.jl)", :ReactionDiffusion)
    _RD_PRESETS[preset]
  end
  sources = Dict{Symbol,Symbol}(k => (haskey(kwargs, k) ? :given : haskey(p, k) ? :preset : :default) for k in keys(_RD_DEFAULTS))
  val(k) = haskey(kwargs, k) ? kwargs[k] : haskey(p, k) ? p[k] : _RD_DEFAULTS[k]
  rx = val(:reaction)
  rx === nothing || rx isa DoubleWell ||
    throw(ArgumentError("ReactionDiffusion: reaction must be nothing or DoubleWell(…), got $(repr(rx))"))
  # sensitivity is deduced from the design chain (decision of Jesús, 2026-11-28); the keyword is deprecated
  sgiven = haskey(kwargs, :sensitivity) ? kwargs[:sensitivity] : nothing
  if sgiven !== nothing
    sgiven in (:physical, :design) ||
      throw(ArgumentError("ReactionDiffusion: sensitivity must be :physical or :design, got $(repr(sgiven)) (and it can be " *
                          "left out: it is deduced from the design chain)"))
    rx !== nothing && sgiven === :physical &&
      throw(ArgumentError("ReactionDiffusion: sensitivity = :physical is not offered with DoubleWell: the double well " *
                          "already confines the reaction to the interface; leave sensitivity out (the exact derivative)"))
    Base.depwarn("ReactionDiffusion: the keyword sensitivity is deprecated, it is deduced from the design chain " *
                 "(:physical when a functional reads a field through Step() or Ersatz(), the exact derivative otherwise " *
                 "and with DoubleWell; the banner says which and why): remove sensitivity = $(repr(sgiven))", :ReactionDiffusion)
  end
  τ, Δt = kwargs[dname], val(:Δt)
  for (n, x, pos) in ((dname, τ, false), (:Δt, Δt, true))
    (x isa Parameter || (n === :Δt && x === :auto)) && continue
    (x isa Real && isfinite(x) && (pos ? x > 0 : x >= 0)) ||
      throw(ArgumentError("ReactionDiffusion: $n must be a number $(pos ? "> 0" : "≥ 0") or a Parameter, got $(repr(x))"))
  end
  # the substeps and Δt are set once from Δt_lim(τ) at the start: a continued τ or Δt would leave them stale
  rx isa DoubleWell && (τ isa Parameter || Δt isa Parameter) &&
    throw(ArgumentError("ReactionDiffusion: with DoubleWell, $(τ isa Parameter ? dname : :Δt) must be a number, not a " *
                        "Parameter: the substeps n and Δt are set once at the start from Δt_lim of the diffusion, and a " *
                        "Continuation would leave them stale (above the bound of stability with :explicit)"))
  rx isa DoubleWell && rx.substeps == 0 && Δt !== :auto &&
    throw(ArgumentError("ReactionDiffusion: with DoubleWell the substep is T/n (the time per iteration T of the well, " *
                        "n = ⌈T/(cfl Δt_lim)⌉): leave Δt out, or give DoubleWell(substeps = n) to set Δt per substep"))
  # with the double well the default normalisation is L2Norm() (decision of Jesús, 2026-11-25)
  norm = (rx !== nothing && sources[:normalize] === :default) ? L2Norm() : val(:normalize)
  (norm isa Union{L1Mean,L2Norm,MaxAbs,_TakezawaNorm} || norm isa Function) ||
    throw(ArgumentError("ReactionDiffusion: normalize must be L1Mean(c), L2Norm(), MaxAbs() or a function (g, m, area) -> C"))
  vol = val(:volume)
  vol === nothing || vol isa ExactVolume || throw(ArgumentError("ReactionDiffusion: volume must be ExactVolume(…) or nothing"))
  mass = val(:mass)
  mass in (:lumped, :consistent) || throw(ArgumentError("ReactionDiffusion: mass must be :lumped or :consistent, got $(repr(mass))"))
  w0 = val(:void_weight)
  (w0 isa Real && 0 <= w0 <= 1) || throw(ArgumentError("ReactionDiffusion: void_weight must be in [0, 1], got $(repr(w0))"))
  rx !== nothing && sources[:void_weight] === :given &&
    throw(ArgumentError("ReactionDiffusion: void_weight has no effect with DoubleWell: it weights the sensitivity " *
                        "through an interface map (Step(), Ersatz()), and with the double well the sensitivity is the " *
                        "exact derivative; leave void_weight out"))
  ls = val(:ls)
  ls isa LinearSolver || throw(ArgumentError("ReactionDiffusion: ls must be a Gridap LinearSolver (LUSolver(), …); for any other solver give solve = (A, b, x, ctx, stale) -> x"))
  solvef, diff = val(:solve), val(:diffusion)
  solvef === nothing || solvef isa Function || throw(ArgumentError("ReactionDiffusion: solve must be a function (A, b, x, ctx, stale) -> x"))
  diff === nothing || diff isa Function || throw(ArgumentError("ReactionDiffusion: diffusion must be a function (φ, v) -> ∫(…)dΩ"))
  # keywords that would have no effect (every keyword a real decision)
  sources[:ls] === :given && solvef !== nothing &&
    throw(ArgumentError("ReactionDiffusion: give ls (a Gridap LinearSolver) or solve (a function of the user), not both: " *
                        "with solve, ls is not used"))
  if rx isa DoubleWell && rx.scheme === :explicit
    for k in (:ls, :solve)
      sources[k] === :given &&
        throw(ArgumentError("ReactionDiffusion: $k has no effect with DoubleWell(scheme = :explicit): the explicit " *
                            "substeps solve no linear system; leave $k out"))
    end
    val(:mass) === :consistent &&
      throw(ArgumentError("ReactionDiffusion: mass = :consistent has no effect with DoubleWell(scheme = :explicit): the " *
                          "explicit substeps use the lumped mass; leave mass out"))
  end
  deg = val(:degree)
  (deg isa Integer && deg >= 1) || throw(ArgumentError("ReactionDiffusion: degree must be an integer ≥ 1"))
  lag = val(:lagrangian)
  lag isa AugmentedLagrangian || throw(ArgumentError("ReactionDiffusion: lagrangian must be an AugmentedLagrangian"))
  # the constraint of the step is named in one place: native of the augmented Lagrangian (volume = nothing: none)
  vol === nothing && !(lag.native === :auto || lag.native === ()) &&
    throw(ArgumentError("ReactionDiffusion: volume = nothing gives every constraint to the augmented Lagrangian, and " *
                        "lagrangian = AugmentedLagrangian(…; native = $(repr(lag.native))) asks the step to treat one: " *
                        "leave native out with volume = nothing, or keep the default volume = ExactVolume()"))
  # (a native = () that comes from the deprecated preset :kim2020 is not given: a volume given replaces the preset's
  # volume = nothing and the run is the one of earlier versions, every constraint in the augmented Lagrangian)
  if vol isa ExactVolume && lag.native === () && sources[:lagrangian] === :given
    sources[:volume] === :given &&
      throw(ArgumentError("ReactionDiffusion: volume = ExactVolume(…) and lagrangian = AugmentedLagrangian(…; native = ()) " *
                          "contradict each other (the step treats the volume / no constraint is native): for every " *
                          "constraint in the augmented Lagrangian give volume = nothing (and no native)"))
    Base.depwarn("ReactionDiffusion: lagrangian = AugmentedLagrangian(…; native = ()) with the default volume is " *
                 "deprecated: write volume = nothing (every constraint in the augmented Lagrangian; the same run) and " *
                 "leave native out", :ReactionDiffusion)
  end
  vol isa ExactVolume && vol.constraint !== nothing && lag.native !== :auto && lag.native != (vol.constraint,) &&
    throw(ArgumentError("ReactionDiffusion: ExactVolume(; constraint = $(repr(vol.constraint))) and lagrangian = " *
                        "AugmentedLagrangian(…; native = $(repr(lag.native))) name different constraints for the step: " *
                        "name it once, with native"))
  pbc = _phi_bc_arg(val(:phi_bc))
  rx isa DoubleWell && pbc !== :neumann &&
    throw(ArgumentError("ReactionDiffusion: phi_bc = $(_phi_bc_text(pbc)) is not offered with DoubleWell (the diffusion " *
                        "of the well is not incremental and its reaction would have to skip the held values): leave " *
                        "phi_bc out (:neumann)"))
  step = RDStep(τ, Δt, Ref(:design), norm, vol, mass, Float64(w0), ls, solvef, diff, Int(deg), Ref(NaN), Ref(NaN), rx, κgiven,
                pbc, Ref(_NO_PINS))
  ReactionDiffusion(step, lag, preset, sources, sgiven)
end

stepper(m::ReactionDiffusion) = m.step
build_oracle(::ReactionDiffusion, problem) = FunctionalOracle(problem, LumpedMass())
augmented_lagrangian(m::ReactionDiffusion) = m.lagrangian
method_label(m::ReactionDiffusion) = m.preset === nothing ? "ReactionDiffusion" : "ReactionDiffusion($(repr(m.preset)))"
feasible_start(::ReactionDiffusion) = false
Base.show(io::IO, m::ReactionDiffusion) = print(io, method_label(m), m.step.κgiven ? "(κ = " : "(τ = ", m.step.τ,
                                                m.step.reaction === nothing ? "" : ", reaction = $(m.step.reaction)", ")")

# The sensitivity of the step, deduced from the design chain (decision of Jesús, 2026-11-28): the exact derivative
# with DoubleWell; `:physical` (the interface map taken as the identity weighted by the material) when a functional
# that the step differentiates (the objective and the constraints of the augmented Lagrangian; the native one is only
# evaluated) reads a field through an interface map, `Step()` or `Ersatz()`; the exact derivative otherwise (a
# density, with filters and projections). Returns the mode and why, for the banner.
function _deduced_sensitivity(opt::RDStep, Fs)
  opt.reaction === nothing || return (:design, "DoubleWell")
  labels = String[]
  for F in Fs
    θ = physical_fields(F)
    _has_interface_map(θ) && append!(labels, interface_labels(θ))
  end
  isempty(labels) && return (:design, "density field")
  (:physical, join(sort!(unique!(labels); rev = true), ", ") * " in the chain")
end
# the functionals the step differentiates: the objective and the constraints that are not native
_differentiated(problem, native) =
  (problem.objective, (c.F for (j, c) in enumerate(problem.constraints) if !(j in native))...)
_differentiated(oracle, fo::FunctionalOracle) =
  oracle isa AugmentedLagrangianOracle ? (fo.J, (fo.cons[i].F for i in oracle.absorbed)...) : (fo.J,)

# a nodal P1 scalar field (H¹): one value per vertex of each cell, shared between cells
function _is_nodal_p1(U)
  Ω = get_triangulation(U)
  ncells = num_cells(Ω)
  ncells == 0 && return false
  nv = length(first(get_cell_coordinates(Ω)))
  all(c -> length(c) == nv, get_cell_dof_ids(U)) || return false
  num_free_dofs(U) + num_dirichlet_dofs(U) <= length(Gridap.Geometry.get_node_coordinates(Ω))
end

# the starting design changes sign (a level set with an interface; used by the tests of hole_seed)
function _has_interface(z)
  U = z.blocks[1].space
  v, dv = get_values(z), get_dirichlet_dof_values(U)
  (any(<(0), v) || any(<(0), dv)) && (any(>=(0), v) || any(>=(0), dv))
end

function check_problem(m::ReactionDiffusion, problem)
  z = problem.z
  length(z.blocks) == 1 ||
    throw(ArgumentError("ReactionDiffusion: one design field (one block of z); the problem has $(length(z.blocks)): $(join(z.names, ", "))"))
  b = z.blocks[1]
  _is_nodal_p1(b.space) ||
    throw(ArgumentError("ReactionDiffusion: the design field must be a nodal P1 scalar field (ReferenceFE(lagrangian, " *
                        "Float64, 1), conformity = :H1)"))
  (isfinite(b.lb) && isfinite(b.ub)) || throw(ArgumentError("ReactionDiffusion: the bounds of z must be finite"))
  m.step.pins[] = _phi_bc_nodes(m.step.phi_bc, b.space, Float64(b.lb), Float64(b.ub))
  native = _native_split(problem, m.step, m.lagrangian)
  _set_tolerance!(m.step, problem, native)
  _resolve_Δt!(m.step, (problem.objective, (c.F for c in problem.constraints)...))
  sens, why = _deduced_sensitivity(m.step, _differentiated(problem, native))
  m.step.sensitivity[] = sens
  m.step.reaction === nothing || return _check_double_well(m, problem)
  # the deprecated keyword: a value that contradicts the deduced one keeps the errors of before
  if m.sensitivity === :design && sens === :physical
    for (j, (n, F)) in enumerate(pairs((objective = problem.objective, map(c -> c.F, problem.constraints)...)))
      j > 1 && (j - 1) in native && continue      # the native constraint is only evaluated (the root), never differentiated
      θ = physical_fields(F)
      who = n === :objective ? "the objective" : "the constraint $n"
      _has_step(θ) &&
        throw(ArgumentError("ReactionDiffusion: $who reads a field through Step(), which has no derivative with respect " *
                            "to the design: leave sensitivity out (it is then :physical), or use Ersatz()"))
      # decision of Jesús (2026-11-25): :design with an interface map and without the double well is not a method
      _has_interface_map(θ) &&
        throw(ArgumentError("ReactionDiffusion: sensitivity = :design with an interface map is not a method of " *
                            "ReactionDiffusion: the exact derivative lives on the cut cells and nothing holds the plateaus. " *
                            "To move only the boundary from a start with holes use a density field (bounds = (0.0, 1.0), " *
                            "no interface map) with reaction = DoubleWell(…) and hole_seed; to nucleate holes leave " *
                            "sensitivity out (it is then :physical)"))
    end
  end
  sens === :design && m.sources[:void_weight] === :given &&
    throw(ArgumentError("ReactionDiffusion: void_weight has no effect here: it weights the sensitivity through an " *
                        "interface map (Step(), Ersatz()), and no functional that the step differentiates reads one " *
                        "(the sensitivity is the exact derivative: $why); leave void_weight out"))
  nothing
end

# Writes the held values into the design before anything is evaluated (the loop calls it right after check_problem,
# before the scales :initial and the first evaluation)
function start_design!(m::ReactionDiffusion, problem)
  p = m.step.pins[]
  isempty(p.idx) && return nothing
  v = get_values(problem.z)
  all(i -> v[p.idx[i]] == p.val[i], eachindex(p.idx)) && return nothing
  for (i, x) in zip(p.idx, p.val)
    v[i] = x
  end
  set_values!(problem.z, v)
  nothing
end

# DoubleWell: a density (no interface map in any functional) whose start has an interface (values on both sides of
# the middle of the bounds)
function _check_double_well(m::ReactionDiffusion, problem)
  for (n, F) in pairs((objective = problem.objective, map(c -> c.F, problem.constraints)...))
    who = n === :objective ? "the objective" : "the constraint $n"
    _has_interface_map(physical_fields(F)) &&
      throw(ArgumentError("ReactionDiffusion: $who reads the design through an interface map (Ersatz() or Step()): the " *
                          "double well with an interface map is not offered. Use a density field (bounds = (0.0, 1.0), " *
                          "Identity()) with an interpolation of the material in the weak forms (for example max(φ^3, 1e-5))"))
  end
  b = problem.z.blocks[1]
  mid = (b.lb + b.ub) / 2
  v, dv = get_values(problem.z), get_dirichlet_dof_values(b.space)
  ((any(<(mid), v) || any(<(mid), dv)) && (any(>=(mid), v) || any(>=(mid), dv))) ||
    throw(ArgumentError("ReactionDiffusion: the double well only moves the interface (its reaction vanishes at the bounds) " *
                        "and the starting design has none (all its values on one side of $(_g(mid))): start from a design " *
                        "with holes, hole_seed(Vφ; bounds = ($(b.lb), $(b.ub)), radius, spacing, …)"))
  nothing
end

# the tolerance of the volume in units of the scaled constraint, as soon as its scale is known (the banner shows it)
function _set_tolerance!(opt::RDStep, problem, native)
  opt.gtol[] = NaN
  (opt.volume === nothing || isempty(native)) && return opt
  s = get_scale(problem.constraints[native[1]].F)
  isfinite(s) || return opt                    # scale = :initial: set when the step starts
  Ω = get_triangulation(problem.z.blocks[1].space)
  opt.gtol[] = opt.volume.tol * sum(∫(1.0)Measure(Ω, 1)) / s
  opt
end

_rd_value(x::Real) = _g(x)
_rd_value(p::Parameter) = "Parameter(" * _g(p[]) * ")"

function banner_lines(m::ReactionDiffusion, problem)
  opt = m.step
  src = m.sources
  mark(k) = src[k] === :default ? " (default)" : src[k] === :preset ? " ($(repr(m.preset)))" :
            (m.preset !== nothing && haskey(_RD_PRESETS[m.preset], k)) ? " (given, replaces $(repr(m.preset)))" : ""
  z = problem.z
  b = z.blocks[1]
  Ω = get_triangulation(b.space)
  area = sum(∫(1.0)Measure(Ω, 1))
  ℓ2 = area^(2 / num_cell_dims(Ω))
  lines = Tuple{String,Symbol}[]
  smode, why = _deduced_sensitivity(opt, _differentiated(problem, _native_split(problem, opt, m.lagrangian)))
  sens = smode === :physical ? "physical ($why, void weight $(_g(opt.void_weight))$(mark(:void_weight)))" : "exact ($why)"
  dw = opt.reaction
  # with the double well n and Δt need K and m: the event after the setup gives them
  Δtl = dw !== nothing && opt.Δt === :auto ? (dw.substeps == 0 ?
                                                ":auto = T/n = $(_g(dw.T))/n per substep (n = ⌈T/(cfl Δt_lim)⌉, cfl $(_g(_cfl(dw))))" :
                                                ":auto = $(_g(_cfl(dw))) Δt_lim per substep") * mark(:Δt) :
        opt.Δt === :auto ? _g(opt.Δt_auto[]) * " (default: " * (opt.Δt_auto[] == 0.2 ? "interface map)" : "no interface map)") :
        _rd_value(opt.Δt) * mark(:Δt) * (dw === nothing ? "" : " per substep")
  dtext = opt.κgiven ? "κ = $(_rd_value(opt.τ)) (τ = κ/ℓ² = $(_g(_value(opt.τ) / ℓ2)), ℓ² = $(_g(ℓ2)))" :
                       "τ = $(_rd_value(opt.τ)) (κ = τℓ² = $(_g(_value(opt.τ) * ℓ2)), ℓ² = $(_g(ℓ2)))"
  push!(lines, ("method: sensitivity: $sens · Δt = $Δtl · $dtext · clip [$(_g(b.lb)), $(_g(b.ub))]", :normal))
  if dw !== nothing
    push!(lines, ("reaction: $dw$(mark(:reaction)) · " * (dw.scheme === :implicit ? "implicit diffusion" : "explicit diffusion") *
                  " and semi-implicit reaction, multiplier inside the tilt · " *
                  (dw.settle ? "settles to 1 substep when the constraints are met and the objective range over " *
                               "$(dw.settle_window) iterations is below $(_g(dw.settle_tol)) (the default stop of the " *
                               "method is held until then; a stop given to solve! is not)" :
                               "no settling"), :normal))
  end
  solver = opt.solve === nothing ? "$(nameof(typeof(opt.ls)))$(mark(:ls))" : "solve function of the user"
  nfrozen = b.zone === nothing ? 0 : b.zone.ndofs
  push!(lines, ("step operator: $(opt.mass) mass$(mark(:mass)) + " *
                (opt.diffusion === nothing ? "∇φ⋅∇v" : "diffusion of the user") * " · $solver" *
                (nfrozen == 0 ? "" : " · $nfrozen frozen values"), :normal))
  if opt.phi_bc !== :neumann
    pins = _pins_for(opt, b.space, Float64(b.lb), Float64(b.ub))
    held = opt.phi_bc === :zero_boundary ? "at 0 on the boundary of the design domain" :
           "on the tags (" * join(("\"$(q.first)\" at $(_g(q.second)): $(n) value$(n == 1 ? "" : "s")"
                                    for (q, n) in zip(opt.phi_bc, pins.pertag)), ", ") * ")"
    push!(lines, ("phi_bc = $(_phi_bc_text(opt.phi_bc))$(mark(:phi_bc)): $(length(pins.idx)) nodal values held $held" *
                  (pins.nfrozen == 0 ? "" : "; $(pins.nfrozen) nodes there are frozen values of a zone (the zone wins)"), :normal))
  end
  U = b.space
  if _meter_volume((problem.objective, (c.F for c in problem.constraints)...), U) === nothing
    push!(lines, ("material meter: none (no Volume over the design domain read through Identity(), Step() or Ersatz()): " *
                  "the default stop uses the constraints and the objective range", :normal))
  end
  push!(lines, ("normalize: " * (opt.normalize isa Function ? "function of the user" : string(opt.normalize)) * mark(:normalize), :normal))
  if opt.volume === nothing
    push!(lines, ("volume: not treated by the step (volume = nothing$(mark(:volume))): every constraint goes to the " *
                  "augmented Lagrangian", :normal))
  else
    native = _native_split(problem, opt, m.lagrangian)
    if isempty(native)
      push!(lines, ("volume: not treated by the step (native = ()$(src[:lagrangian] === :preset ? " ($(repr(m.preset)))" : "")): " *
                    "every constraint goes to the augmented Lagrangian", :normal))
    else
      n = keys(problem.constraints)[native[1]]
      F = problem.constraints[native[1]].F
      θ = physical_fields(F)
      kind = is_linear(F) ? "Newton on the clipped vector" : _has_step(θ) ? "Illinois" : "Newton"
      ms = _max_step(opt, _has_interface_map(θ))
      opt.reaction === nothing || (kind = "inside the tilt of the double well, Illinois on " *
                                          (is_linear(F) ? "vectors" : "the constraint"))
      push!(lines, ("$n: native" * (opt.volume.constraint === nothing && m.lagrangian.native === :auto ? " (the Volume)" : " (named)") *
                    ", exact multiplier ($kind, tol $(_g_or_e(opt.volume.tol)) |D|), " *
                    (ms === nothing ? "target from the first iteration" : "target lowered $(_g(100 * ms)) % of |D| per iteration") *
                    mark(:volume), :normal))
    end
  end
  lines
end
