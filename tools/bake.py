#!/usr/bin/env python3
"""Turn an OBJ file into the JSON that sim/solid.gpu loads.

    pip install numpy trimesh fast-simplification scipy
    python tools/bake.py models/male_head1.obj site/assets/models/head.json --faces 20000

The mesh is centered and scaled to fit -1..1. The output holds fewer triangles
for drawing, and signed distances to the full surface for collisions. All
numbers are integers: positions in 1/10000 and distances in 1/2000 units.
"""
import argparse, json
import numpy as np, trimesh, fast_simplification
from scipy.spatial import cKDTree
from scipy.ndimage import label

ap = argparse.ArgumentParser()
ap.add_argument("source"); ap.add_argument("output")
ap.add_argument("--faces", type=int, default=20000)
ap.add_argument("--cells", type=int, default=64, help="samples along the longest side")
ap.add_argument("--padding", type=float, default=.1)
a = ap.parse_args()

v, f = [], []
for line in open(a.source):
    p = line.split()
    if not p: continue
    if p[0] == "v": v.append([float(x) for x in p[1:4]])
    if p[0] == "f":
        c = [int(x.split("/")[0]) for x in p[1:]]
        c = [x-1 if x > 0 else len(v)+x for x in c]
        f += [(c[0], c[i], c[i+1]) for i in range(1, len(c)-1)]
v = np.array(v); f = np.array(f)
lo, hi = v.min(0), v.max(0)
v = (v-(lo+hi)/2)/((hi-lo).max()/2)
mesh = trimesh.Trimesh(v, f, process=True)

out_v, out_f = mesh.vertices, mesh.faces
if len(out_f) > a.faces:
    out_v, out_f = fast_simplification.simplify(out_v.astype(np.float32), out_f.astype(np.int32), 1-a.faces/len(out_f))

lo, hi = v.min(0)-a.padding, v.max(0)+a.padding
cell = (hi-lo).max()/(a.cells-1)
dims = np.ceil((hi-lo)/cell).astype(int)+1
z, y, x = np.meshgrid(*[np.arange(n) for n in dims[::-1]], indexing="ij")
points = lo+cell*np.stack([x, y, z], -1).reshape(-1, 3)
# The nearest triangle is one of those with the nearest centers: the triangles
# of both models are small and even.
tree, field, K = cKDTree(mesh.triangles_center), [], 24
for part in np.array_split(points, max(1, len(points)//20000)):
    tri = tree.query(part, K)[1].ravel()
    p = np.repeat(part, K, 0)
    near = trimesh.triangles.closest_point(mesh.triangles[tri], p)
    far = np.linalg.norm(p-near, axis=1).reshape(-1, K)
    best = far.argmin(1)+K*np.arange(len(part))
    far, near, tri = far.ravel()[best], near[best], tri[best]
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[tri], near)
    # The sign follows the averaged normal, which is also right at edges.
    n = (np.nan_to_num(bary)[:, :, None]*mesh.vertex_normals[mesh.faces[tri]]).sum(1)
    field.append(np.where(((part-near)*n).sum(1) < 0, -far, far))
field = np.concatenate(field).reshape(dims[::-1])
# Hollow models have surfaces on the inside too. Everything that the outside
# cannot reach without crossing the shell counts as inside.
shell = np.abs(field) < .9*cell
regions, _ = label(~shell)
outside = regions == regions[-1, -1, -1]
distance = np.abs(field)
field = np.where(shell, field, np.where(outside, distance, -distance)).ravel()
json.dump(dict(positions=np.round(out_v*10000).astype(int).ravel().tolist(), index=np.asarray(out_f).ravel().tolist(),
               low=np.round(lo, 6).tolist(), cell=round(float(cell), 8), size=dims.tolist(),
               field=np.round(field*2000).astype(int).tolist()), open(a.output, "w"), separators=(",", ":"))
print(a.output, len(out_v), "vertices", len(out_f), "faces", dims.tolist(), "samples")
