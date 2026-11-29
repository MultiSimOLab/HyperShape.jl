# The methods tests in two parts, run as two CI jobs (HYPERSHAPE_TEST_GROUP = methods | methods2, see ../runtests.jl);
# the group all runs both. setup.jl is shared by the two parts.
include("setup.jl")
if GROUP in ("all", "methods")
  include("part1.jl")
  include("robustness.jl")
end
if GROUP in ("all", "methods2")
  include("part2.jl")
  include("output.jl")
end
