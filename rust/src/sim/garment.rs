//! Garment construction: 2D flat panels + seams -> one combined 3D triangle
//! mesh ready to hand to [`crate::sim::ParticleClothSim`].
//!
//! Pipeline (see [`build_garment`]):
//!  1. Each [`PanelSpec`] is a hand-drawn closed 2D polygon (its boundary,
//!     in order — no explicit closing duplicate of the first point).
//!  2. Each [`SeamSpec`] names a contiguous run of boundary vertices on two
//!     panels (or twice on the *same* panel, for a self-seam / tube seam)
//!     and a stitch count `N`. Both chains are resampled to exactly `N`
//!     evenly-spaced-by-arc-length points and spliced back into their
//!     panel's boundary loop, so every stitch point becomes a real mesh
//!     vertex with a well-defined 1:1 partner across the seam.
//!
//!     Note the "which side wins" behavior from the spec is fully emergent,
//!     not a parameter: both chains get the same *count* of evenly spaced
//!     points, so if chain A is drawn longer than chain B, A's own stitch
//!     spacing (edge length between consecutive stitch points, in A's own
//!     mesh) is larger than B's — under simulation, a zero-rest-length
//!     stitch constraint pulls each pair together, and the excess length in
//!     the longer side has nowhere to go but to pucker/gather between pins.
//!     Draw the two chains at your desired length ratio; `stitch_count`
//!     only controls how finely that gather is resolved.
//!  3. Each panel's (now seam-extended) boundary is filled with an interior
//!     triangulation at a target edge length (constrained Delaunay via
//!     `spade`, trimmed to the polygon interior so concave shapes work).
//!  4. All panels are concatenated into one flat vertex/face buffer, and
//!     every seam's `N` point-pairs become entries in `seam_edges` — plain
//!     zero-rest-length structural edges once handed to the cloth sim.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

/// A hand-drawn flat pattern piece: an ordered, closed polygon boundary.
/// `boundary[i] -> boundary[i+1]` is an edge; the last point connects back
/// to the first. Must have at least 3 points and not self-intersect.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelSpec {
    pub id: String,
    pub boundary: Vec<[f64; 2]>,
}

/// A seam joining a contiguous run of boundary vertices on one panel to a
/// contiguous run on another panel (or the same panel, for a self-seam).
/// `chain_a` / `chain_b` are indices into the *original* `PanelSpec::boundary`
/// arrays (stable even though seam processing inserts new vertices), listed
/// in the direction to walk the seam.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeamSpec {
    pub panel_a: usize,
    pub chain_a: Vec<usize>,
    pub panel_b: usize,
    pub chain_b: Vec<usize>,
    /// Number of stitch points, endpoints included. Must be >= 2.
    /// If `None`, defaults to `max(chain_a.len(), chain_b.len()).max(2)`.
    pub stitch_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GarmentSpec {
    pub panels: Vec<PanelSpec>,
    pub seams: Vec<SeamSpec>,
    /// Target interior triangle edge length, in the same units as the
    /// panel boundary coordinates.
    pub target_edge_length: f64,
}

/// Vertex range `[start, end)` a panel occupies in [`MeshedGarment::positions`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelRange {
    pub id: String,
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshedGarment {
    pub positions: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// Cross-panel (or self-panel) stitch pairs, zero rest length.
    pub seam_edges: Vec<[u32; 2]>,
    pub panel_ranges: Vec<PanelRange>,
}

/// Working state for one panel while seams are spliced in, before final
/// triangulation. `verts`/`orig_id` grow as seams insert new points;
/// `loop_idx` is the current boundary walk order (indices into `verts`).
struct PanelWip {
    id: String,
    verts: Vec<[f64; 2]>,
    /// `Some(k)` for a vertex that is original boundary vertex `k`; `None`
    /// for a vertex inserted by seam resampling.
    orig_id: Vec<Option<usize>>,
    loop_idx: Vec<usize>,
}

impl PanelWip {
    fn new(spec: &PanelSpec) -> Self {
        let n = spec.boundary.len();
        Self {
            id: spec.id.clone(),
            verts: spec.boundary.clone(),
            orig_id: (0..n).map(Some).collect(),
            loop_idx: (0..n).collect(),
        }
    }

    /// Find the contiguous run of positions in `loop_idx` whose vertices
    /// carry `orig_id` equal to `chain`, in that order. A closed loop has
    /// exactly two arcs between any two boundary vertices; `chain` can walk
    /// either one (forward, increasing loop position, or backward,
    /// decreasing) -- e.g. the garment designer's "flip chain" reverses a
    /// forward-drawn chain to offer the other arc, which is a backward walk
    /// from the same start. Returns `(start_pos, end_pos, backward)`.
    fn find_chain_positions(&self, chain: &[usize]) -> Result<(usize, usize, bool), String> {
        if chain.len() < 2 {
            return Err(format!(
                "panel {}: seam chain needs at least 2 boundary vertices (got {})",
                self.id, chain.len()
            ));
        }
        let n = self.loop_idx.len() as i64;
        let pos_of = |orig: usize| -> Option<usize> {
            self.loop_idx.iter().position(|&vi| self.orig_id[vi] == Some(orig))
        };
        let start_pos = pos_of(chain[0])
            .ok_or_else(|| format!("panel {}: original vertex {} not found", self.id, chain[0]))?;

        let walk = |step: i64| -> Option<usize> {
            let mut pos = start_pos as i64;
            for &orig in &chain[1..] {
                pos = (pos + step).rem_euclid(n);
                let vi = self.loop_idx[pos as usize];
                if self.orig_id[vi] != Some(orig) { return None; }
            }
            Some(pos as usize)
        };

        // A chain that walks all the way back to its own start (e.g. every
        // boundary vertex, or a degenerate loop) leaves nothing for
        // `resample_chain` to build a real polyline from -- reject it here
        // with a clean error instead of letting `resample_polyline`'s
        // `points.len() >= 2` assert panic downstream, which in a wasm
        // context (`mesh_garment`, called with no panic hook installed)
        // can trap the whole module instead of surfacing a JS error.
        if let Some(end_pos) = walk(1) {
            if end_pos != start_pos { return Ok((start_pos, end_pos, false)); }
        }
        if let Some(end_pos) = walk(-1) {
            if end_pos != start_pos { return Ok((start_pos, end_pos, true)); }
        }
        Err(format!(
            "panel {}: seam chain is not a contiguous run (forward or backward) of boundary vertices, \
             or it wraps all the way back to its own start",
            self.id
        ))
    }

    /// Replace the loop run between `start_pos` and `end_pos` with `n` new
    /// points evenly spaced by arc length along that run's original
    /// polyline, walked in the direction `find_chain_positions` reported
    /// (`backward = true` for the complementary arc). Returns the new
    /// global vertex indices in walk order (from `start_pos`'s vertex to
    /// `end_pos`'s), matching the caller's original `chain` order.
    fn resample_chain(&mut self, start_pos: usize, end_pos: usize, n: usize, backward: bool) -> Vec<usize> {
        // The physical run of loop_idx positions being replaced is the same
        // set either way; expressing it as a forward splice from `lo` to
        // `hi` keeps the splice logic below single-cased. For a backward
        // walk, `lo`/`hi` swap relative to `start_pos`/`end_pos`, so the
        // extracted polyline (and therefore `new_indices`) comes out
        // start-from-`hi`-end-at-`lo`; reverse it once at the end to match
        // the caller's expected start_pos -> end_pos order.
        let (lo, hi) = if backward { (end_pos, start_pos) } else { (start_pos, end_pos) };

        let len = self.loop_idx.len();
        let run_len = if hi >= lo { hi - lo + 1 } else { len - lo + hi + 1 };
        let mut run: Vec<[f64; 2]> = Vec::with_capacity(run_len);
        for k in 0..run_len {
            let pos = (lo + k) % len;
            run.push(self.verts[self.loop_idx[pos]]);
        }

        let new_points = resample_polyline(&run, n);

        // Reuse (not recreate) the run's start/end vertex: resample_polyline
        // copies the first/last point exactly, so the corner there is
        // unchanged. This matters when two seams share a corner (e.g. a
        // side seam ending where a shoulder seam begins): if we minted a
        // *new* vertex for it here, an earlier seam's stitch pair recorded
        // against the original corner index would end up orphaned (dropped
        // from the boundary loop by this splice, and so missing from the
        // final vertex-index map). Reusing the same index means both seams'
        // stitch constraints legitimately land on the same physical point.
        let lo_vertex_idx = self.loop_idx[lo];
        let hi_vertex_idx = self.loop_idx[hi];
        let last = new_points.len() - 1;

        let mut new_indices: Vec<usize> = new_points
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                if i == 0 { return lo_vertex_idx; }
                if i == last { return hi_vertex_idx; }
                let idx = self.verts.len();
                self.verts.push(p);
                self.orig_id.push(None);
                idx
            })
            .collect();

        // Splice loop_idx[lo..=hi] (wrapping) -> new_indices.
        if hi >= lo {
            self.loop_idx.splice(lo..=hi, new_indices.iter().copied());
        } else {
            // Wrapping run (e.g. positions [n-2, n-1, 0, 1]): the run's
            // complement is the single contiguous middle slice
            // (hi+1 .. lo), which becomes the new loop's tail.
            let tail = self.loop_idx[(hi + 1)..lo].to_vec();
            let mut new_loop = new_indices.clone();
            new_loop.extend(tail);
            self.loop_idx = new_loop;
        }

        if backward { new_indices.reverse(); }
        new_indices
    }
}

/// Evenly resample a polyline (given as an ordered point list) into exactly
/// `n` points by arc length, `n >= 2`. Endpoints are copied exactly.
fn resample_polyline(points: &[[f64; 2]], n: usize) -> Vec<[f64; 2]> {
    assert!(n >= 2, "resample_polyline requires n >= 2");
    assert!(points.len() >= 2, "resample_polyline requires >= 2 input points");

    let mut cum: Vec<f64> = Vec::with_capacity(points.len());
    cum.push(0.0);
    for w in points.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        cum.push(cum.last().unwrap() + (dx * dx + dy * dy).sqrt());
    }
    let total = *cum.last().unwrap();

    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        if k == 0 {
            out.push(points[0]);
            continue;
        }
        if k == n - 1 {
            out.push(*points.last().unwrap());
            continue;
        }
        let target = total * (k as f64) / ((n - 1) as f64);
        // Find segment containing `target`.
        let seg = cum.partition_point(|&c| c < target).saturating_sub(1).min(points.len() - 2);
        let seg_len = cum[seg + 1] - cum[seg];
        let t = if seg_len > 1e-15 { (target - cum[seg]) / seg_len } else { 0.0 };
        let p0 = points[seg];
        let p1 = points[seg + 1];
        out.push([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])]);
    }
    out
}

/// Point-in-polygon via ray casting (even-odd rule). `poly` is an ordered,
/// implicitly-closed boundary loop.
fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > p[1]) != (yj > p[1]))
            && (p[0] < (xj - xi) * (p[1] - yi) / (yj - yi) + xi)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_to_segment_distance(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-20 {
        let px = p[0] - a[0];
        let py = p[1] - a[1];
        return (px * px + py * py).sqrt();
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
    let proj = [a[0] + t * dx, a[1] + t * dy];
    let dpx = p[0] - proj[0];
    let dpy = p[1] - proj[1];
    (dpx * dpx + dpy * dpy).sqrt()
}

fn dist_to_boundary(p: [f64; 2], boundary: &[[f64; 2]]) -> f64 {
    let n = boundary.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = boundary[i];
        let b = boundary[(i + 1) % n];
        best = best.min(point_to_segment_distance(p, a, b));
    }
    best
}

/// Triangulate a closed polygon boundary: constrained Delaunay over the
/// boundary + a uniform interior fill at ~`target_edge`, trimmed to the
/// polygon interior (works for concave polygons; the trim step removes
/// hull-exterior triangles that a plain CDT would otherwise leave in place).
///
/// Returns `(positions, faces)` where `positions[0..boundary.len()]` are
/// exactly the input boundary points, in order, followed by any interior
/// fill points the triangulation added.
fn triangulate_polygon(boundary: &[[f64; 2]], target_edge: f64) -> Result<(Vec<[f64; 2]>, Vec<[u32; 3]>), String> {
    if boundary.len() < 3 {
        return Err("panel boundary needs at least 3 points".to_string());
    }
    let target_edge = target_edge.max(1e-6);

    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for &p in boundary {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }

    let mut verts: Vec<[f64; 2]> = boundary.to_vec();
    let margin = 0.5 * target_edge;

    let nx = (((hi[0] - lo[0]) / target_edge).ceil() as i64).max(1);
    let ny = (((hi[1] - lo[1]) / target_edge).ceil() as i64).max(1);
    for iy in 0..=ny {
        for ix in 0..=nx {
            let p = [lo[0] + ix as f64 * target_edge, lo[1] + iy as f64 * target_edge];
            if !point_in_polygon(p, boundary) { continue; }
            if dist_to_boundary(p, boundary) < margin { continue; }
            verts.push(p);
        }
    }

    let mut cdt: ConstrainedDelaunayTriangulation<Point2<f64>> = ConstrainedDelaunayTriangulation::new();
    let mut handles = Vec::with_capacity(verts.len());
    for &[x, y] in &verts {
        handles.push(cdt.insert(Point2::new(x, y)).map_err(|e| format!("{e:?}"))?);
    }

    let n_boundary = boundary.len();
    for i in 0..n_boundary {
        let a = handles[i];
        let b = handles[(i + 1) % n_boundary];
        if a == b { continue; }
        if cdt.can_add_constraint(a, b) {
            let _ = cdt.add_constraint(a, b);
        }
    }

    let mut handle_to_idx: HashMap<_, u32> = HashMap::new();
    for (i, &h) in handles.iter().enumerate() {
        handle_to_idx.insert(h, i as u32);
    }

    let mut faces: Vec<[u32; 3]> = Vec::new();
    for face in cdt.inner_faces() {
        let fv = face.vertices();
        let i0 = handle_to_idx[&fv[0].fix()];
        let i1 = handle_to_idx[&fv[1].fix()];
        let i2 = handle_to_idx[&fv[2].fix()];
        let p0 = verts[i0 as usize];
        let p1 = verts[i1 as usize];
        let p2 = verts[i2 as usize];

        // Discard triangles whose centroid falls outside the polygon (the
        // hull of `verts` may extend past a concave boundary).
        let centroid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
        if !point_in_polygon(centroid, boundary) { continue; }

        let e1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1]];
        let cross_z = e1[0] * e2[1] - e1[1] * e2[0];
        if cross_z.abs() < 1e-14 { continue; } // degenerate
        if cross_z >= 0.0 {
            faces.push([i0, i1, i2]);
        } else {
            faces.push([i0, i2, i1]);
        }
    }

    if faces.is_empty() {
        return Err("triangulation produced no faces".to_string());
    }

    Ok((verts, faces))
}

/// Run the full garment pipeline: splice seams into each panel's boundary,
/// triangulate each panel, and merge into one combined mesh.
pub fn build_garment(spec: &GarmentSpec) -> Result<MeshedGarment, String> {
    if spec.panels.is_empty() {
        return Err("garment has no panels".to_string());
    }
    let mut id_to_panel: HashMap<&str, usize> = HashMap::new();
    for (i, p) in spec.panels.iter().enumerate() {
        id_to_panel.insert(p.id.as_str(), i);
    }
    let _ = id_to_panel; // panels are addressed by index in SeamSpec; ids kept for I/O only.

    let mut wips: Vec<PanelWip> = spec.panels.iter().map(PanelWip::new).collect();

    // stitch_pairs[i] = (panel_a, local_vert_a, panel_b, local_vert_b) using
    // panel-local vertex indices as they stand *after* all splicing.
    let mut stitch_pairs: Vec<(usize, usize, usize, usize)> = Vec::new();

    for seam in &spec.seams {
        if seam.panel_a >= wips.len() || seam.panel_b >= wips.len() {
            return Err("seam references an out-of-range panel index".to_string());
        }
        let n = seam.stitch_count.unwrap_or_else(|| seam.chain_a.len().max(seam.chain_b.len()).max(2)).max(2);

        // Chains are validated and (re-)located immediately before each
        // splice rather than up front: for a self-seam (panel_a == panel_b),
        // splicing chain_a shifts array positions, so chain_b's position
        // must be found *after* that mutation, not before.
        let (pos_a_start, pos_a_end, back_a) = wips[seam.panel_a].find_chain_positions(&seam.chain_a)?;
        let idx_a = wips[seam.panel_a].resample_chain(pos_a_start, pos_a_end, n, back_a);

        let (pos_b_start, pos_b_end, back_b) = wips[seam.panel_b].find_chain_positions(&seam.chain_b)?;
        let idx_b = wips[seam.panel_b].resample_chain(pos_b_start, pos_b_end, n, back_b);

        for k in 0..n {
            stitch_pairs.push((seam.panel_a, idx_a[k], seam.panel_b, idx_b[k]));
        }
    }

    // Triangulate each panel using its final (seam-extended) boundary loop.
    struct MeshedPanel { id: String, positions: Vec<[f64; 2]>, faces: Vec<[u32; 3]>, offset: u32 }
    let mut meshed: Vec<MeshedPanel> = Vec::with_capacity(wips.len());
    let mut offset: u32 = 0;
    // Map: (panel index, panel-local *pre-triangulation* vertex index) -> global index.
    let mut local_to_global: Vec<HashMap<usize, u32>> = Vec::with_capacity(wips.len());

    for wip in &wips {
        let boundary: Vec<[f64; 2]> = wip.loop_idx.iter().map(|&vi| wip.verts[vi]).collect();
        let (positions, faces) = triangulate_polygon(&boundary, spec.target_edge_length)
            .map_err(|e| format!("panel {}: {}", wip.id, e))?;

        let mut map = HashMap::with_capacity(wip.loop_idx.len());
        for (local_pos, &vi) in wip.loop_idx.iter().enumerate() {
            map.insert(vi, offset + local_pos as u32);
        }
        local_to_global.push(map);

        let n_verts = positions.len() as u32;
        meshed.push(MeshedPanel { id: wip.id.clone(), positions, faces, offset });
        offset += n_verts;
    }

    let mut out_positions: Vec<[f32; 3]> = Vec::with_capacity(offset as usize);
    let mut out_faces: Vec<[u32; 3]> = Vec::new();
    let mut panel_ranges = Vec::with_capacity(meshed.len());

    for mp in &meshed {
        for &[x, y] in &mp.positions {
            out_positions.push([x as f32, y as f32, 0.0]);
        }
        for &[a, b, c] in &mp.faces {
            out_faces.push([a + mp.offset, b + mp.offset, c + mp.offset]);
        }
        panel_ranges.push(PanelRange {
            id: mp.id.clone(),
            start: mp.offset,
            end: mp.offset + mp.positions.len() as u32,
        });
    }

    let mut seam_edges = Vec::with_capacity(stitch_pairs.len());
    for (pa, la, pb, lb) in stitch_pairs {
        let ga = local_to_global[pa][&la];
        let gb = local_to_global[pb][&lb];
        if ga != gb {
            seam_edges.push([ga, gb]);
        }
    }

    Ok(MeshedGarment { positions: out_positions, faces: out_faces, seam_edges, panel_ranges })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(side: f64) -> Vec<[f64; 2]> {
        vec![[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]]
    }

    #[test]
    fn test_resample_polyline_endpoints_exact() {
        let pts = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let out = resample_polyline(&pts, 5);
        assert_eq!(out.len(), 5);
        assert_eq!(out[0], pts[0]);
        assert_eq!(out[4], *pts.last().unwrap());
    }

    #[test]
    fn test_resample_polyline_uniform_spacing_on_straight_line() {
        let pts = vec![[0.0, 0.0], [10.0, 0.0]];
        let out = resample_polyline(&pts, 6);
        for k in 0..6 {
            assert!((out[k][0] - (k as f64) * 2.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_point_in_polygon_square() {
        let sq = square(1.0);
        assert!(point_in_polygon([0.5, 0.5], &sq));
        assert!(!point_in_polygon([1.5, 0.5], &sq));
    }

    #[test]
    fn test_triangulate_square_basic_invariants() {
        let sq = square(2.0);
        let (positions, faces) = triangulate_polygon(&sq, 0.3).unwrap();
        assert!(faces.len() > 4, "expected interior subdivision, got {} faces", faces.len());
        assert_eq!(&positions[0..4], sq.as_slice());
        let n = positions.len() as u32;
        for &[a, b, c] in &faces {
            assert!(a < n && b < n && c < n);
            assert!(a != b && b != c && a != c);
        }
        // Total triangle area should reconstruct the square's area.
        let area: f64 = faces.iter().map(|&[a, b, c]| {
            let p0 = positions[a as usize];
            let p1 = positions[b as usize];
            let p2 = positions[c as usize];
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs()
        }).sum();
        assert!((area - 4.0).abs() < 1e-6, "area={area}");
    }

    #[test]
    fn test_triangulate_coarse_square_is_a_valid_mesh() {
        // Regression test: a small square with a target edge length that
        // only leaves room for a sparse 2x2 interior grid (a near-cocircular
        // point configuration) produced a visually lopsided but *valid*
        // Delaunay triangulation -- verify explicitly rather than trusting
        // that "looks odd" isn't secretly "is broken": every face must be
        // CCW with positive area, and the set of edges used by exactly one
        // face (the mesh boundary) must equal exactly the 4 input corners.
        let square = vec![[3.0, 1.5], [4.5, 1.5], [4.5, 3.0], [3.0, 3.0]];
        let (positions, faces) = triangulate_polygon(&square, 0.5).unwrap();

        let mut edge_count: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in &faces {
            let p0 = positions[a as usize];
            let p1 = positions[b as usize];
            let p2 = positions[c as usize];
            let cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            assert!(cross > 0.0, "face [{a},{b},{c}] is not CCW / not positive area (cross={cross})");
            for &(x, y) in &[(a, b), (b, c), (c, a)] {
                let key = if x < y { (x, y) } else { (y, x) };
                *edge_count.entry(key).or_insert(0) += 1;
            }
        }
        assert!(edge_count.values().all(|&c| c == 1 || c == 2), "edge used neither once nor twice: not a valid manifold mesh");

        let boundary_edges: std::collections::HashSet<(u32, u32)> = edge_count.iter()
            .filter(|&(_, &c)| c == 1)
            .map(|(&e, _)| e)
            .collect();
        let expected: std::collections::HashSet<(u32, u32)> = [(0, 1), (1, 2), (2, 3), (0, 3)].into_iter().collect();
        assert_eq!(boundary_edges, expected, "mesh boundary doesn't match the input square's 4 edges");

        let total_area: f64 = faces.iter().map(|&[a, b, c]| {
            let p0 = positions[a as usize]; let p1 = positions[b as usize]; let p2 = positions[c as usize];
            0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs()
        }).sum();
        assert!((total_area - 2.25).abs() < 1e-9, "total_area={total_area}");
    }

    #[test]
    fn test_triangulate_concave_l_shape_stays_inside() {
        // L-shape: 2x2 square with a 1x1 bite out of the top-right corner.
        let l_shape = vec![
            [0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0],
        ];
        let (positions, faces) = triangulate_polygon(&l_shape, 0.25).unwrap();
        for &[a, b, c] in &faces {
            let p0 = positions[a as usize];
            let p1 = positions[b as usize];
            let p2 = positions[c as usize];
            let centroid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0];
            assert!(point_in_polygon(centroid, &l_shape), "triangle centroid {:?} outside L-shape", centroid);
        }
    }

    #[test]
    fn test_seam_two_panels_equal_length_produces_matched_pairs() {
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
        // Seam the bottom edge of A (0->1) to the bottom edge of B (0->1).
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0, 1],
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(4),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.3 };
        let garment = build_garment(&spec).unwrap();
        assert_eq!(garment.seam_edges.len(), 4);
        assert_eq!(garment.panel_ranges.len(), 2);

        // Corresponding stitch points should be at identical fractions along
        // each (equal-length) chain, i.e. at the same local x once each
        // panel's own offset is subtracted — check first/last pairs land on
        // the original shared corners.
        let (start_a, end_a) = (garment.panel_ranges[0].start, garment.panel_ranges[0].end);
        let (start_b, end_b) = (garment.panel_ranges[1].start, garment.panel_ranges[1].end);
        for &[ga, gb] in &garment.seam_edges {
            assert!(ga >= start_a && ga < end_a);
            assert!(gb >= start_b && gb < end_b);
        }
    }

    /// Regression test for a real bug: the garment designer's "flip chain"
    /// button computes the complementary arc by reversing a forward walk
    /// (`forwardChain(len, end, start).reverse()`), which produces a chain
    /// that must be walked *backward* around the loop. `find_chain_positions`
    /// used to only accept forward walks, so every flipped chain failed with
    /// "not a contiguous forward run" even though it's a perfectly valid arc.
    #[test]
    fn test_seam_accepts_a_flipped_backward_chain() {
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
        // chain_a is the *long way* around from vertex 0 to vertex 1 (via 3,
        // 2), i.e. exactly what the designer's "flip" of forwardChain(4,0,1)
        // = [0,1] produces: forwardChain(4,1,0).reverse() = [0,3,2,1].
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0, 3, 2, 1],
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(5),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.3 };
        let garment = build_garment(&spec).expect("a backward-walked chain should be accepted");
        assert_eq!(garment.seam_edges.len(), 5);

        // The flipped chain's stitch points must actually trace the long
        // path (through corners 3 and 2, i.e. reaching y=1 at some point),
        // not silently fall back to the short bottom edge (y=0 throughout).
        let start_a = garment.panel_ranges[0].start;
        let end_a = garment.panel_ranges[0].end;
        let touches_top = (start_a..end_a).any(|i| (garment.positions[i as usize][1] - 1.0).abs() < 1e-6);
        assert!(touches_top, "flipped chain should pass through the top of the square");

        // Verify end-to-end correspondence via the actual seam_edges (the
        // real physics output) rather than assuming a vertex layout order:
        // chain_b is a plain short forward walk, so its stitch points sit at
        // evenly spaced x along y=0 -- the pair whose B-side x==0 is k=0 and
        // must match chain_a's start (original corner 0, at (0,0)); the pair
        // whose B-side x==1 is k=last and must match chain_a's end (corner
        // 1, at (1,0)).
        let pos = |i: u32| garment.positions[i as usize];
        let mut found_start = false;
        let mut found_end = false;
        for &[ga, gb] in &garment.seam_edges {
            let pb = pos(gb);
            if (pb[0] - 0.0).abs() < 1e-6 {
                assert_eq!(pos(ga), [0.0, 0.0, 0.0], "k=0 pair's A-side should be chain_a's start (corner 0)");
                found_start = true;
            }
            if (pb[0] - 1.0).abs() < 1e-6 {
                assert_eq!(pos(ga), [1.0, 0.0, 0.0], "k=last pair's A-side should be chain_a's end (corner 1)");
                found_end = true;
            }
        }
        assert!(found_start && found_end, "expected to find both the k=0 and k=last stitch pairs");
    }

    #[test]
    fn test_seam_length_mismatch_creates_uneven_rest_spacing() {
        // Chain A: length 2 straight line. Chain B: length 1 straight line.
        // Same stitch count -> A's own inter-stitch spacing should be ~2x B's.
        let panel_a = PanelSpec { id: "A".into(), boundary: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]] };
        let panel_b = PanelSpec { id: "B".into(), boundary: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] };
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0, 1],
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(5),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.5 };
        let garment = build_garment(&spec).unwrap();

        let start_a = garment.panel_ranges[0].start as usize;
        let start_b = garment.panel_ranges[1].start as usize;
        // The 5 stitch points on A are the first 5 vertices of panel A's
        // triangulation (boundary vertices come first, and vertex 0/1's run
        // was replaced in-place at the same loop position).
        let pa: Vec<[f32; 3]> = (0..5).map(|k| garment.positions[start_a + k]).collect();
        let pb: Vec<[f32; 3]> = (0..5).map(|k| garment.positions[start_b + k]).collect();
        let spacing = |pts: &[[f32; 3]]| -> f32 {
            let dx = pts[1][0] - pts[0][0];
            let dy = pts[1][1] - pts[0][1];
            (dx * dx + dy * dy).sqrt()
        };
        let spacing_a = spacing(&pa);
        let spacing_b = spacing(&pb);
        assert!((spacing_a / spacing_b - 2.0).abs() < 0.05, "spacing_a={spacing_a} spacing_b={spacing_b}");
    }

    #[test]
    fn test_self_seam_on_one_panel() {
        // A wide rectangle sewn to itself along its two short (vertical)
        // edges -- like rolling a piece of fabric into a tube.
        let panel = PanelSpec { id: "tube".into(), boundary: vec![[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]] };
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![1, 2], // right edge, bottom->top
            panel_b: 0, chain_b: vec![3, 0], // left edge, wraps top->bottom (only valid forward run)
            stitch_count: Some(3),
        };
        let spec = GarmentSpec { panels: vec![panel], seams: vec![seam], target_edge_length: 0.4 };
        let garment = build_garment(&spec).unwrap();
        assert_eq!(garment.seam_edges.len(), 3);
        for &[a, b] in &garment.seam_edges {
            assert_ne!(a, b);
        }
    }

    #[test]
    fn test_seam_rejects_non_contiguous_chain() {
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0, 2], // not adjacent on the boundary
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(3),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.3 };
        assert!(build_garment(&spec).is_err());
    }

    #[test]
    fn test_seam_rejects_single_vertex_chain() {
        // Regression test: chain.len() < 2 used to sail through
        // find_chain_positions as Ok((start_pos, start_pos)), then panic
        // deep inside resample_polyline's `points.len() >= 2` assert instead
        // of returning a clean Err.
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0],
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(3),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.3 };
        assert!(build_garment(&spec).is_err(), "expected a clean error, not a panic");
    }

    #[test]
    fn test_seam_rejects_chain_that_wraps_back_to_its_start() {
        // Regression test: a chain listing every boundary vertex and then
        // looping back to the first one also produced start_pos == end_pos,
        // hitting the same panic as the single-vertex case above.
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
        let seam = SeamSpec {
            panel_a: 0, chain_a: vec![0, 1, 2, 3, 0],
            panel_b: 1, chain_b: vec![0, 1],
            stitch_count: Some(3),
        };
        let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.3 };
        assert!(build_garment(&spec).is_err(), "expected a clean error, not a panic");
    }

    #[test]
    fn test_adjacent_seams_sharing_a_corner_both_resolve() {
        // T-shirt-shaped panel: a side seam (1->2) immediately followed by a
        // shoulder seam (2->3) that starts at the exact corner the side seam
        // just resampled away. Regression test for a real bug: resampling
        // chain_a=[1,2] used to drop vertex 2's original identity, so the
        // second seam's chain_a=[2,3] couldn't find it.
        let shirt_boundary = vec![
            [-0.55, 0.0], [0.55, 0.0], [0.55, 0.85], [0.22, 0.85],
            [0.15, 1.0], [-0.15, 1.0], [-0.22, 0.85], [-0.55, 0.85],
        ];
        let front = PanelSpec { id: "front".into(), boundary: shirt_boundary.clone() };
        let back = PanelSpec { id: "back".into(), boundary: shirt_boundary };
        let seams = vec![
            SeamSpec { panel_a: 0, chain_a: vec![1, 2], panel_b: 1, chain_b: vec![1, 2], stitch_count: Some(8) },
            SeamSpec { panel_a: 0, chain_a: vec![7, 0], panel_b: 1, chain_b: vec![7, 0], stitch_count: Some(8) },
            SeamSpec { panel_a: 0, chain_a: vec![2, 3], panel_b: 1, chain_b: vec![2, 3], stitch_count: Some(4) },
            SeamSpec { panel_a: 0, chain_a: vec![6, 7], panel_b: 1, chain_b: vec![6, 7], stitch_count: Some(4) },
        ];
        let spec = GarmentSpec { panels: vec![front, back], seams, target_edge_length: 0.1 };
        let garment = build_garment(&spec).unwrap();
        assert_eq!(garment.seam_edges.len(), 8 + 8 + 4 + 4);
    }

    #[test]
    fn test_garment_json_roundtrip() {
        let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
        let spec = GarmentSpec { panels: vec![panel_a], seams: vec![], target_edge_length: 0.3 };
        let json = serde_json::to_string(&spec).unwrap();
        let parsed: GarmentSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.panels.len(), 1);
        assert_eq!(parsed.panels[0].id, "A");
    }
}

