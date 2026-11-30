# Fast validation cases (the long ones are in validation/, outside CI), in two parts run as two CI jobs
# (HYPERSHAPE_TEST_GROUP = validation | validation2, see ../runtests.jl; the group all runs both):
# - part1.jl: linear elasticity, the MBB beam of top88 (the compliances published in Andreassen et al. 2011 and the
#   design of top88.m run in Octave, validation/data/top88); Taylor tests of elasticity in 2D and 3D; a small 3D
#   cantilever; the helpers of validation/common and run_all.jl; the compliance benchmarks (their helpers, short runs
#   checked by invariants and rules, Kim et al. 2020 against the paper);
# - part2.jl: the force inverter and heat conduction (Taylor tests, short runs, the volume-to-point problem against the
#   reference driver in Octave, validation/data/vtp, and the facts documented on the Benchmarks pages).
using Test
isdefined(@__MODULE__, :report_row) || include(joinpath(@__DIR__, "..", "..", "validation", "common", "common.jl"))
isdefined(@__MODULE__, :run_all) || include(joinpath(@__DIR__, "..", "..", "validation", "run_all.jl"))
isdefined(@__MODULE__, :GROUP) || (const GROUP = get(ENV, "HYPERSHAPE_TEST_GROUP", "all"))

# the keys common to every build_* of validation/common
const KEYS = (:problem, :C, :Vol, :z, :θ, :dΩ, :cells, :jbin, :monitors, :n, :hcell, :vf, :dofs)
GROUP in ("all", "validation") && include("part1.jl")
GROUP in ("all", "validation2") && include("part2.jl")
