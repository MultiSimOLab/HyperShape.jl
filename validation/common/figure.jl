# SVG figures without a plotting package: 0/1 designs side by side (the reference first) and histories of the
# objective (`design_figure`), and grids of 0/1 designs (`design_grid`; `mirror_y` completes a half-domain with
# symmetry). Every figure of the bank shows its reference.

# the label of a tick of the y axis: an integer as before, other values with %g
_tick(J) = isinteger(J) ? string(Int(J)) : @sprintf("%g", J)

# the solid cells of a 0/1 design as runs of material along each row, the top-left corner of the design at (x0, ytop)
function _svg_runs!(io, x0, ytop, str, cell)
  NX, NY = size(str)
  for j in 1:NY
    y = ytop + (NY - j) * cell
    i = 1
    while i <= NX
      str[i, j] || (i += 1; continue)
      i0 = i
      while i <= NX && str[i, j]
        i += 1
      end
      # a slight overlap with the next row: no gaps between rows
      println(io, """<rect x="$(x0 + (i0 - 1) * cell)" y="$y" width="$((i - i0) * cell)" height="$(cell + 0.5)" fill="black"/>""")
    end
  end
end

# the same runs as one path (`compact` grids): integer coordinates when the cell is an integer
function _svg_runs_path!(io, x0, ytop, str, cell)
  NX, NY = size(str)
  f(v) = isinteger(v) ? string(Int(v)) : @sprintf("%.2f", v)
  print(io, "<path fill=\"black\" d=\"")
  for j in 1:NY
    y = ytop + (NY - j) * cell
    i = 1
    while i <= NX
      str[i, j] || (i += 1; continue)
      i0 = i
      while i <= NX && str[i, j]
        i += 1
      end
      print(io, "M", f(x0 + (i0 - 1) * cell), " ", f(y), "h", f((i - i0) * cell), "v", f(cell + 0.5), "h", f(-(i - i0) * cell), "z")
    end
  end
  println(io, "\"/>")
end

"""
    design_figure(path; designs, curves, vlines = (), ylabel, xlabel, note = "", xmax = 200,
                  xticks = (1, 50, 100, 150, 200), ystep = 50, cell = 4, stack = false, yfrom = 1, legend_top = false,
                  legend_below = false)

Writes an SVG with the 0/1 designs of `designs` (pairs `(str, (title1, title2))`, `str[i, j]` true where cell `(i, j)`
is solid, `i` along x, `j` along y from the bottom; the reference goes first) and a plot of `curves`
(`(; x, y, color, dash, label)`, `dash` `nothing` or an SVG dash pattern) with vertical dashed lines `vlines`
(`(x, color)`), the x axis from 1 to `xmax`. With `stack = true` the designs go one above the other (for wide
domains) and the plot beside them has their height. The range of the y axis is that of the points with `x ≥ yfrom`
(the first iterations, far above the rest, are clipped at the top). The legend goes at the bottom of the plot, or at
the top with `legend_top = true`, or under the plot, outside it, with `legend_below = true`.
"""
function design_figure(path; designs, curves, vlines = (), ylabel, xlabel, note = "", xmax = 200,
                       xticks = (1, 50, 100, 150, 200), ystep = 50, cell = 4, stack = false, yfrom = 1, legend_top = false,
                       legend_below = false)
  W0 = 20
  NX, NY = size(first(designs)[1])
  nd = length(designs)
  pw, ph = NX * cell, NY * cell
  io = IOBuffer()
  ncol = stack ? 1 : nd
  dh = stack ? nd * (ph + 40) + (nd - 1) * 10 : ph + 40          # bottom of the designs
  gh = dh - 70
  W, H = (ncol + 1) * W0 + ncol * pw + 560, dh + 50
  legend_below && (H += 20 * length(curves) + 10)
  println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" font-family="sans-serif" font-size="13" shape-rendering="crispEdges">""")
  println(io, """<rect width="$W" height="$H" fill="white"/>""")
  function design(x0, str, title, yo = 0)
    println(io, """<text x="$x0" y="$(15 + yo)">$(title[1])</text><text x="$x0" y="$(31 + yo)">$(title[2])</text>""")
    println(io, """<rect x="$x0" y="$(40 + yo)" width="$pw" height="$ph" fill="none" stroke="#999"/>""")
    _svg_runs!(io, x0, 40 + yo, str, cell)
  end
  for (k, (str, title)) in enumerate(designs)
    stack ? design(W0, str, title, (k - 1) * (ph + 50)) : design(k * W0 + (k - 1) * pw, str, title)
  end
  x0, y0, gw = (ncol + 1) * W0 + ncol * pw + 100, 40, 420
  Jmin = minimum(minimum(y for (x, y) in zip(c.x, c.y) if x >= yfrom) for c in curves)
  Jmax = maximum(maximum(y for (x, y) in zip(c.x, c.y) if x >= yfrom) for c in curves)
  lo, hi = ystep * floor(Jmin / ystep), ystep * ceil(Jmax / ystep)
  hi == lo && (hi = lo + ystep)                                  # flat curves on a multiple of ystep
  X(it) = x0 + gw * (it - 1) / (xmax - 1)
  Y(J) = y0 + gh * (hi - J) / (hi - lo)
  println(io, """<text x="$x0" y="22">$ylabel</text>""")
  println(io, """<rect x="$x0" y="$y0" width="$gw" height="$gh" fill="none" stroke="#999"/>""")
  for J in lo:ystep:hi
    println(io, """<line x1="$(x0 - 4)" x2="$x0" y1="$(Y(J))" y2="$(Y(J))" stroke="#999"/><text x="$(x0 - 8)" y="$(Y(J) + 4)" text-anchor="end">$(_tick(J))</text>""")
  end
  for it in xticks
    println(io, """<line x1="$(X(it))" x2="$(X(it))" y1="$(y0 + gh)" y2="$(y0 + gh + 4)" stroke="#999"/><text x="$(X(it))" y="$(y0 + gh + 18)" text-anchor="middle">$it</text>""")
  end
  println(io, """<text x="$(x0 + gw / 2)" y="$(y0 + gh + 36)" text-anchor="middle">$xlabel</text>""")
  pts(xs, ys) = join((@sprintf("%.1f,%.1f", X(a), Y(min(b, hi))) for (a, b) in zip(xs, ys)), " ")
  dash(c) = c.dash === nothing ? "" : " stroke-dasharray=\"$(c.dash)\""
  for c in curves
    println(io, """<polyline fill="none" stroke="$(c.color)" stroke-width="1.5"$(dash(c)) points="$(pts(c.x, c.y))"/>""")
  end
  for (x, color) in vlines
    println(io, """<line x1="$(X(x))" x2="$(X(x))" y1="$y0" y2="$(y0 + gh)" stroke="$color" stroke-dasharray="3,3"/>""")
  end
  nc = length(curves)
  for (k, c) in enumerate(curves)
    yl = legend_below ? y0 + gh + 52 + 20k : legend_top ? y0 + 20k : y0 + gh - 20 * (nc - k + 1)
    xl = legend_below ? x0 - 190 : x0
    println(io, """<line x1="$(xl + 190)" x2="$(xl + 215)" y1="$yl" y2="$yl" stroke="$(c.color)" stroke-width="1.5"$(dash(c))/><text x="$(xl + 220)" y="$(yl + 4)">$(c.label)</text>""")
  end
  isempty(note) || println(io, """<text x="$x0" y="$(y0 + gh + 52)" font-size="11">$note</text>""")
  println(io, "</svg>")
  write(path, take!(io))
end

"""
    design_grid(path; designs, ncol = length(designs), note = "", gap = 20, compact = false)

Writes an SVG with the 0/1 designs of `designs` in a grid of `ncol` columns, row by row: tuples
`(str, (title1, title2), cell)`, `str[i, j]` true where cell `(i, j)` is solid (`i` along x, `j` along y from the
bottom), drawn with `cell` pixels per cell (so that designs on different meshes have the same physical size). The
title of the reference says so (first in a comparison of methods, last in a mesh study). `note` is a line under the
grid, or a vector of lines (a long note is split so that it is not cut at the width of the figure). With
`compact = true` the solid runs of each design are one SVG path instead of one rectangle per run (the same picture in
about a third of the bytes, for grids of fine designs).
"""
function design_grid(path; designs, ncol = length(designs), note = "", gap = 20, compact = false)
  nrow = cld(length(designs), ncol)
  pw(d) = size(d[1], 1) * d[3]
  ph(d) = size(d[1], 2) * d[3]
  colw = [maximum(pw(designs[k]) for k in c:ncol:length(designs)) for c in 1:min(ncol, length(designs))]
  rowh = [maximum(ph(designs[k]) for k in (r-1)*ncol+1:min(r * ncol, length(designs))) + 40 for r in 1:nrow]
  W = sum(colw) + (length(colw) + 1) * gap
  lines = note isa AbstractString ? (isempty(note) ? String[] : [note]) : collect(note)
  H = sum(rowh) + (nrow + 1) * gap + 16 * length(lines) + (isempty(lines) ? 0 : 4)
  io = IOBuffer()
  println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$W" height="$H" font-family="sans-serif" font-size="13" shape-rendering="crispEdges">""")
  println(io, """<rect width="$W" height="$H" fill="white"/>""")
  for (k, (str, title, cell)) in enumerate(designs)
    r, c = divrem(k - 1, ncol) .+ 1
    x0 = gap * c + sum(colw[1:c-1]; init = 0)
    y0 = gap * r + sum(rowh[1:r-1]; init = 0)
    NX, NY = size(str)
    println(io, """<text x="$x0" y="$(y0 + 13)">$(title[1])</text><text x="$x0" y="$(y0 + 29)">$(title[2])</text>""")
    println(io, """<rect x="$x0" y="$(y0 + 38)" width="$(NX * cell)" height="$(NY * cell)" fill="none" stroke="#999"/>""")
    compact ? _svg_runs_path!(io, x0, y0 + 38, str, cell) : _svg_runs!(io, x0, y0 + 38, str, cell)
  end
  for (k, line) in enumerate(lines)
    println(io, """<text x="$gap" y="$(H - 10 - 16 * (length(lines) - k))" font-size="11">$line</text>""")
  end
  println(io, "</svg>")
  write(path, take!(io))
end

"""
    mirror_y(B)

The whole design of a half-domain with symmetry about its bottom side (`B[i, j]`, `j` along y from the axis): the
mirror image below it and `B` above, a design of twice the height (for the figures of the force inverter).
"""
mirror_y(B::AbstractMatrix) = hcat(reverse(B; dims = 2), B)

"""
    mesh_figure(path; meshes, window, scale = 400, gap = 20, note = "")

Writes an SVG with the edges of the cells of each mesh of `meshes` (pairs `(m, title)`, `m` a `MeshCells`) inside
`window = (x0, x1, y0, y1)` (domain units), side by side, `scale` pixels per unit of length: a view of the meshes
(the whole of a fine mesh would be several MB). An edge is drawn when one of its ends is inside the window.
"""
function mesh_figure(path; meshes, window, scale = 400, gap = 20, note = "")
  x0, x1, y0, y1 = window
  pw, ph = (x1 - x0) * scale, (y1 - y0) * scale
  n = length(meshes)
  W, H = n * pw + (n + 1) * gap, ph + 40 + 2gap + (isempty(note) ? 0 : 16)
  inside(p) = x0 - 1e-12 <= p[1] <= x1 + 1e-12 && y0 - 1e-12 <= p[2] <= y1 + 1e-12
  io = IOBuffer()
  println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$(round(Int, W))" height="$(round(Int, H))" font-family="sans-serif" font-size="13">""")
  println(io, """<rect width="100%" height="100%" fill="white"/>""")
  for (k, (m, title)) in enumerate(meshes)
    ox, oy = gap + (k - 1) * (pw + gap), gap + 40
    println(io, """<text x="$ox" y="$(gap + 13)">$(title[1])</text><text x="$ox" y="$(gap + 29)">$(title[2])</text>""")
    println(io, """<svg x="$ox" y="$oy" width="$pw" height="$ph" viewBox="0 0 $pw $ph">""")
    seen = Set{Tuple{Int,Int}}()
    d = IOBuffer()
    P(p) = @sprintf("%.0f %.0f", (p[1] - x0) * scale, (y1 - p[2]) * scale)
    for ts in m.tris
      # the edges of the cell: those of its triangles that only one of them has (not the diagonal of a quadrilateral)
      es = [minmax(a, b) for t in ts for (a, b) in ((t[1], t[2]), (t[2], t[3]), (t[3], t[1]))]
      for e in es
        (count(==(e), es) == 1 && !(e in seen) && (inside(m.X[e[1]]) || inside(m.X[e[2]]))) || continue
        push!(seen, e)
        print(d, "M", P(m.X[e[1]]), "L", P(m.X[e[2]]))
      end
    end
    println(io, """<path d="$(String(take!(d)))" fill="none" stroke="black" stroke-width="0.6"/></svg>""")
    println(io, """<rect x="$ox" y="$oy" width="$pw" height="$ph" fill="none" stroke="#999"/>""")
  end
  isempty(note) || println(io, """<text x="$gap" y="$(H - 8)" font-size="11">$note</text>""")
  println(io, "</svg>")
  write(path, take!(io))
end
