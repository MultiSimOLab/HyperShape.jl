# Measures of a design for the validation cases and the fixed report table (plain Gridap and the public API of
# HyperShape; not a library). A design is read through its cell means χ on a Cartesian mesh of n = (nx, ny[, nz])
# cells of size hcell (Gridap's order: x fastest); "solid" means χ ≥ ½. On a 2D mesh of any cells (unstructured
# triangles), the same measures take the cells of the mesh (`MeshCells`) and weight each cell by its area (end of the
# file); on a uniform mesh they give the same values as the Cartesian ones.

# cell means of the physical density
cell_means(θ, dΩ, vol) = collect(Gridap.get_array(∫(θ.ρ)dΩ)) ./ vol

_solid(c::Bool) = c
_solid(c::Real) = c >= 0.5

"""
    binary_evaluator(form, l, U, V, V0; Emin, objective = l)

The objective of a design read as 0/1 per cell (`J_bin`): a function `χ -> J` that solves `form(E, u, v) = l(v)` on
the spaces `U`, `V` with the cell-wise modulus `E = Emin + (1 − Emin) χ_bin` (`χ_bin = χ ≥ ½`, or a `Bool` per cell;
`V0` the P0 space of the cells) and returns `objective(u)`, a functional linear in the state (by default `l(u)`, the
compliance; the force inverter measures the mean displacement of its output port). Plain Gridap: it does not use the
state of HyperShape, so it is the common evaluation of any method on the same mesh and loads.
"""
binary_evaluator(form, l, U, V, V0; Emin, objective = l) = χ -> begin
  Eh = FEFunction(V0, [Emin + (_solid(c) ? 1 - Emin : 0.0) for c in vec(χ)])
  uh = solve(AffineFEOperator((u, v) -> form(Eh, u, v), l, U, V))
  sum(objective(uh))
end

"""
    density_evaluator(form, l, U, V, V0; Emin, p = 3)

The objective of a design given by one density per cell (a design of another code, such as `xPhys` of top88): a
function `ρ -> J` that solves `form(E, u, v) = l(v)` with the cell-wise SIMP modulus `E = Emin + (1 − Emin) ρᵖ` and
returns `l(u)`. Plain Gridap, like `binary_evaluator`.
"""
density_evaluator(form, l, U, V, V0; Emin, p = 3) = ρ -> begin
  Eh = FEFunction(V0, [Emin + (1 - Emin) * c^p for c in vec(ρ)])
  uh = solve(AffineFEOperator((u, v) -> form(Eh, u, v), l, U, V))
  sum(l(uh))
end

"fraction of cells with χ ≥ ½ (uniform mesh)"
binary_volume(χ) = count(_solid, χ) / length(χ)

"Sigmund's measure of grey of the cell means, `mean(4χ(1 − χ))` (0 for a 0/1 design, 1 for χ = ½ everywhere)"
grey(χ) = sum(c -> 4c * (1 - c), χ) / length(χ)

"""
    perimeter(χ, n, hcell)

Perimeter (area in 3D) of the 0/1 design in domain units: the interior faces between a solid and a void cell times
their measure. A staircase measure: comparable between methods on the same mesh; under refinement it tends to the ℓ¹
length of the boundary, not to the Euclidean one.
"""
function perimeter(χ, n::Tuple, hcell::Tuple)
  S = reshape(map(_solid, vec(χ)), n)
  P = 0.0
  for d in 1:length(n)
    face = prod(hcell) / hcell[d]
    a = selectdim(S, d, 1:n[d]-1)
    b = selectdim(S, d, 2:n[d])
    P += count(a .!= b) * face
  end
  P
end

"""
    interior_holes(χ, nx, ny; min_cells = 1)
    interior_holes(χ::AbstractArray; min_cells = 1)

Interior holes of a design given by its cell means (or a `Bool` array, `true` = solid) on a Cartesian mesh: the
connected components (by faces) of the cells below ½ that do not touch the boundary and have at least `min_cells`
cells. Works in 2D and 3D (in 3D it counts closed cavities).
"""
interior_holes(χ, nx, ny; min_cells = 1) = interior_holes(reshape(χ, nx, ny); min_cells)
function interior_holes(χ::AbstractArray; min_cells = 1)
  void = map(c -> !_solid(c), χ)
  seen = falses(size(void))
  nb = [CartesianIndex(ntuple(k -> k == d ? s : 0, ndims(void))) for d in 1:ndims(void) for s in (1, -1)]
  n = 0
  for I in CartesianIndices(void)
    (void[I] && !seen[I]) || continue
    stack = [I]
    seen[I] = true
    inner = true
    size_ = 0
    while !isempty(stack)
      J = pop!(stack)
      size_ += 1
      for d in nb
        K = J + d
        checkbounds(Bool, void, K) || (inner = false; continue)
        (void[K] && !seen[K]) || continue
        seen[K] = true
        push!(stack, K)
      end
    end
    inner && size_ >= min_cells && (n += 1)
  end
  n
end

"""
    volume_threshold(χ, vf)

The 0/1 design that keeps the target volume: `true` (solid) on the `round(vf · n)` cells with the largest values of
`χ` (ties in the order of the cells), `false` elsewhere. With uniform cells its fraction of solid cells is `vf` up to
one cell. The binarisation of the comparisons between methods and between meshes (the threshold ½ does not keep the
volume: a method with more grey material gets more or less solid); the comparisons with top88 keep the threshold ½.
"""
function volume_threshold(χ, vf)
  c = vec(χ)
  n = round(Int, vf * length(c))
  s = falses(length(c))
  s[sortperm(c; rev = true)[1:n]] .= true
  s
end

"""
    prolong(A, k)

A 0/1 design `A` (an array of cells, x first) on the mesh refined `k` times in each direction (nested Cartesian
meshes): each cell becomes `k^d` cells of the same phase. Exact: the design is the same set.
"""
prolong(A::AbstractArray, k::Integer) = repeat(A, inner = ntuple(_ -> k, ndims(A)))

"the fraction of cells of two 0/1 designs on the same mesh whose phase differs"
phase_change(A, B) = count(map(_solid, vec(A)) .!= map(_solid, vec(B))) / length(A)

"""
    min_hole_cells(area, hcell)

The number of cells of a hole of physical area `area` (domain units) on cells of size `hcell`, at least 1: the
`min_cells` of `interior_holes` that counts the same holes on every mesh.
"""
min_hole_cells(area, hcell) = max(1, ceil(Int, area / prod(hcell) - 1e-9))

# ---------------------------------------------------------------------------------------------------------------------
# Measures on a 2D mesh of any cells (unstructured triangles, their refinements; Cartesian quadrilaterals too): the
# cells, their areas and their neighbours through edges, from the topology of the model.

"""
    MeshCells(model)

The cells of a 2D model of straight-sided triangles or quadrilaterals (Gridap's vertex order) for the measures of a
design given by one value per cell on a mesh that is not Cartesian: the vertex coordinates `X`, the triangles that
cover each cell (`tris`, one for a triangle, two for a quadrilateral), the cell areas `area`, the interior edges
`edges` (pairs of cells and the length of the edge between them) and, for each cell, its neighbours through edges and
whether it has an edge on the boundary.
"""
struct MeshCells
  X::Vector{NTuple{2,Float64}}
  tris::Vector{Vector{NTuple{3,Int}}}
  area::Vector{Float64}
  edges::Vector{Tuple{Int,Int,Float64}}
  neighbours::Vector{Vector{Int}}
  boundary::BitVector
end

function MeshCells(model)
  topo = get_grid_topology(model)
  num_cell_dims(topo) == 2 || throw(ArgumentError("MeshCells: a 2D model, got $(num_cell_dims(topo))D"))
  X = [(x[1], x[2]) for x in Gridap.Geometry.get_vertex_coordinates(topo)]
  c2v = Gridap.Geometry.get_faces(topo, 2, 0)
  e2c = Gridap.Geometry.get_faces(topo, 1, 2)
  e2v = Gridap.Geometry.get_faces(topo, 1, 0)
  tri_area((a, b, c)) = abs((X[b][1] - X[a][1]) * (X[c][2] - X[a][2]) - (X[c][1] - X[a][1]) * (X[b][2] - X[a][2])) / 2
  tris = map(1:length(c2v)) do k
    v = c2v[k]
    length(v) == 3 ? [(v[1], v[2], v[3])] :
    length(v) == 4 ? [(v[1], v[2], v[4]), (v[1], v[4], v[3])] :          # Gridap's quadrilateral: 1 2 / 3 4
    throw(ArgumentError("MeshCells: cells of 3 or 4 vertices, got $(length(v))"))
  end
  area = [sum(tri_area, t) for t in tris]
  neighbours = [Int[] for _ in 1:length(c2v)]
  boundary = falses(length(c2v))
  edges = Tuple{Int,Int,Float64}[]
  for e in 1:length(e2c)
    c = e2c[e]
    if length(c) == 1
      boundary[c[1]] = true
    else
      a, b = X[e2v[e][1]], X[e2v[e][2]]
      push!(edges, (c[1], c[2], hypot(b[1] - a[1], b[2] - a[2])))
      push!(neighbours[c[1]], c[2]); push!(neighbours[c[2]], c[1])
    end
  end
  MeshCells(X, tris, area, edges, neighbours, boundary)
end

"""
    volume_threshold(χ, vf, area)

The 0/1 design that keeps the target volume on cells of different areas: `true` (solid) on the cells with the
largest values of `χ` until their area reaches `vf` times the total (a cell enters while it brings the solid area
closer to the target; ties in the order of the cells). Its solid fraction is `vf` up to half the largest cell.
"""
function volume_threshold(χ, vf, area::AbstractVector)
  c = vec(χ)
  length(c) == length(area) || throw(DimensionMismatch("volume_threshold: $(length(c)) values, $(length(area)) areas"))
  s = falses(length(c))
  target, acc = vf * sum(area), 0.0
  for k in sortperm(c; rev = true)
    acc + area[k] / 2 > target && break
    s[k] = true
    acc += area[k]
  end
  s
end

"the solid fraction of the area (cells with χ ≥ ½, or `true`)"
binary_volume(χ, area::AbstractVector) = sum(area[k] for k in eachindex(area) if _solid(χ[k]); init = 0.0) / sum(area)

"Sigmund's measure of grey weighted by the cell areas, `Σ 4χ(1 − χ) area / Σ area`"
grey(χ, area::AbstractVector) = sum(4χ[k] * (1 - χ[k]) * area[k] for k in eachindex(area)) / sum(area)

"""
    perimeter(χ, m::MeshCells)

Perimeter of the 0/1 design on the cells `m` in domain units: the length of the interior edges between a solid and a
void cell. Comparable only on meshes of the same kind (on triangles the boundary is a zigzag of edges).
"""
perimeter(χ, m::MeshCells) = sum(l for (a, b, l) in m.edges if _solid(χ[a]) != _solid(χ[b]); init = 0.0)

"""
    interior_holes(χ, m::MeshCells; min_area = 0)

Interior holes of a design on the cells `m`: the connected components (through edges) of the cells below ½ (or
`false`) that have no edge on the boundary and an area of at least `min_area` (domain units).
"""
function interior_holes(χ, m::MeshCells; min_area = 0)
  void = [!_solid(c) for c in vec(χ)]
  seen = falses(length(void))
  n = 0
  for c0 in eachindex(void)
    (void[c0] && !seen[c0]) || continue
    stack = [c0]
    seen[c0] = true
    inner, A = true, 0.0
    while !isempty(stack)
      c = pop!(stack)
      A += m.area[c]
      m.boundary[c] && (inner = false)
      for d in m.neighbours[c]
        (void[d] && !seen[d]) || continue
        seen[d] = true
        push!(stack, d)
      end
    end
    inner && A >= min_area - 1e-12 && (n += 1)
  end
  n
end

"the fraction of the area where two 0/1 designs on the same cells differ in phase"
phase_change(A, B, area::AbstractVector) =
  sum(area[k] for k in eachindex(area) if _solid(A[k]) != _solid(B[k]); init = 0.0) / sum(area)

"""
    prolong(A, parents)

A design `A` (one value per cell) on a nested refinement of its mesh, `parents[k]` the cell of the coarse mesh that
contains the cell `k` of the fine one (`Gridap.Adaptivity.refine`): each fine cell takes the value of its parent.
Exact: the design is the same set.
"""
prolong(A::AbstractVector, parents::AbstractVector{<:Integer}) = A[parents]

"""
    rasterize(m::MeshCells, values, nx, ny; box = bounding box of the vertices)

A design given by one value per cell of `m` on the `nx × ny` cells of a Cartesian grid of `box = (x0, x1, y0, y1)`:
each grid cell takes the value of the cell of `m` that contains its centre (a matrix `nx × ny`, `i` along x, `j` along
y from the bottom: the order of the Cartesian designs and of `design_grid`). For figures and for comparing designs of
different meshes on a common Cartesian mesh; on a Cartesian mesh, a grid of the same cells returns the values, and a
grid `k` times finer the design prolonged `k` times.
"""
function rasterize(m::MeshCells, values, nx, ny; box = nothing)
  length(values) == length(m.tris) || throw(DimensionMismatch("rasterize: $(length(values)) values, $(length(m.tris)) cells"))
  x0, x1, y0, y1 = box === nothing ? (extrema(first, m.X)..., extrema(last, m.X)...) : box
  dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
  owner = zeros(Int, nx, ny)
  tol = 1e-10 * max(dx, dy)^2
  for (c, ts) in enumerate(m.tris), (a, b, d) in ts
    A, B, D = m.X[a], m.X[b], m.X[d]
    det = (B[1] - A[1]) * (D[2] - A[2]) - (D[1] - A[1]) * (B[2] - A[2])
    s = sign(det)
    i0 = max(1, floor(Int, (min(A[1], B[1], D[1]) - x0) / dx + 0.5))
    i1 = min(nx, ceil(Int, (max(A[1], B[1], D[1]) - x0) / dx + 0.5))
    j0 = max(1, floor(Int, (min(A[2], B[2], D[2]) - y0) / dy + 0.5))
    j1 = min(ny, ceil(Int, (max(A[2], B[2], D[2]) - y0) / dy + 0.5))
    for j in j0:j1, i in i0:i1
      owner[i, j] == 0 || continue
      px, py = x0 + (i - 0.5) * dx, y0 + (j - 0.5) * dy
      # the centre is inside (or on an edge of) the triangle: the three signed areas have the sign of the triangle
      w1 = s * ((B[1] - A[1]) * (py - A[2]) - (px - A[1]) * (B[2] - A[2]))
      w2 = s * ((D[1] - B[1]) * (py - B[2]) - (px - B[1]) * (D[2] - B[2]))
      w3 = s * ((A[1] - D[1]) * (py - D[2]) - (px - D[1]) * (A[2] - D[2]))
      (w1 >= -tol && w2 >= -tol && w3 >= -tol) && (owner[i, j] = c)
    end
  end
  all(>(0), owner) || throw(ArgumentError("rasterize: $(count(==(0), owner)) centres of the grid are outside the mesh"))
  [values[owner[i, j]] for i in 1:nx, j in 1:ny]
end
