//! Particle-based cloth + rigid SDF collision under XPBD with substepping.
//!
//! Differences from `ClothSim`:
//!  - Self-collision is particle-vs-particle via a flat-array spatial hash,
//!    not vertex-vs-triangle / edge-vs-edge.
//!  - Rigid contact is sampled from analytic SDFs (sphere / plane / box),
//!    not triangle BVH.
//!  - Stretch and bending are *both* distance constraints (no shape matching).
//!    Bending uses the diamond diagonal `c↔d`.
//!
//! The XPBD loop is the standard Macklin form: many cheap substeps with a
//! single Gauss–Seidel pass each.

use std::collections::HashSet;

use nalgebra as na;

use crate::params::SimParams;

use super::shared::{
    apply_distance_constraint_xpbd,
    build_diamonds, build_edges, build_vertex_neighbors,
    Faces, Positions,
};
use super::particle_hash::ParticleHash;
use super::sdf::SdfObstacle;
use super::traits::MeshSim;

pub struct ParticleClothSim {
    pub q:        Positions,
    pub q_prev:   Positions,
    /// Predicted positions snapshot (after predict, before constraint solve).
    /// Used to extract tangential motion for Coulomb friction.
    pub q_pred:   Positions,
    /// Rest (initial) positions, used to compute pairwise rest distance for
    /// self-contact thresholds (`d_coll = min(2r, d_rest)`).
    pub q_rest:   Positions,
    pub v:        Positions,
    pub w:        na::DVector<f32>,
    /// Per-particle contact radius.
    pub r:        Vec<f32>,
    pub r_max:    f32,

    pub faces:    Faces,
    pub edges:    Vec<[u32; 2]>,
    pub edge_rest:    Vec<f32>,
    /// Diamond `[a, b, c, d]` with bending constraint on `c↔d`.
    pub diamonds: Vec<[u32; 4]>,
    pub diamond_rest: Vec<f32>,

    pub stretch_lambda: Vec<f32>,
    pub bend_lambda:    Vec<f32>,

    /// Garment stitches (see `crate::sim::garment`): kept separate from
    /// `edges` (rather than folded in) so they can be solved independently
    /// of `stretch_enabled` -- e.g. the body-fit setup preview wants
    /// "stitches active, everything else off" via `relax_seams`, and the
    /// real running simulation wants its own compliance (`seam_compliance`)
    /// distinct from fabric stiffness.
    pub seam_edges:  Vec<[u32; 2]>,
    pub seam_lambda: Vec<f32>,

    /// Topological 1-ring per vertex. Used to skip adjacent particles in
    /// self-contact (otherwise structural neighbors would constantly collide).
    pub one_ring:   Vec<HashSet<u32>>,

    pub hash:       ParticleHash,
    pub obstacles:  Vec<SdfObstacle>,

    /// Cloth-cloth contact pairs recorded this substep (i < j). Consumed by
    /// the velocity-averaging damping pass after the velocity update.
    pub contact_pairs: Vec<(u32, u32)>,

    pub clicked_vertex: Option<usize>,
    pub mouse_pos:      [f32; 3],

    /// Resolution of the source grid (for renderer compatibility).
    pub resolution: usize,
}

impl ParticleClothSim {
    pub fn from_grid(resolution: usize, pinned: &[usize]) -> Self {
        let n = resolution;
        let num_verts = n * n;

        let mut q = Positions::zeros(num_verts);
        for row in 0..n {
            for col in 0..n {
                let i = row * n + col;
                let x = (col as f32 / (n - 1) as f32) * 2.0 - 1.0;
                let z = (row as f32 / (n - 1) as f32) * 2.0 - 1.0;
                // Lay the cloth horizontally above the sphere so it drapes under gravity.
                q[(i, 0)] = x * 0.9;
                q[(i, 1)] = 1.5;
                q[(i, 2)] = z * 0.9;
            }
        }
        let q_prev = q.clone();
        let q_pred = q.clone();
        let q_rest = q.clone();
        let v = Positions::zeros(num_verts);

        let mut w = na::DVector::from_element(num_verts, 1.0f32);
        for &idx in pinned {
            if idx < num_verts { w[idx] = 0.0; }
        }

        let num_quads = (n - 1) * (n - 1);
        let mut faces = Faces::zeros(num_quads * 2);
        let mut fi = 0usize;
        for row in 0..(n - 1) {
            for col in 0..(n - 1) {
                let tl = (row * n + col) as u32;
                let tr = tl + 1;
                let bl = ((row + 1) * n + col) as u32;
                let br = bl + 1;
                faces[(fi, 0)] = tl; faces[(fi, 1)] = tr; faces[(fi, 2)] = br; fi += 1;
                faces[(fi, 0)] = tl; faces[(fi, 1)] = br; faces[(fi, 2)] = bl; fi += 1;
            }
        }

        let edges    = build_edges(&faces);
        let diamonds = build_diamonds(&faces);
        let one_ring = build_vertex_neighbors(&faces, num_verts);

        let edge_rest: Vec<f32> = edges.iter()
            .map(|&[a, b]| (q.row(a as usize) - q.row(b as usize)).norm())
            .collect();
        let diamond_rest: Vec<f32> = diamonds.iter()
            .map(|&[_, _, c, d]| (q.row(c as usize) - q.row(d as usize)).norm())
            .collect();

        let avg_edge = if edge_rest.is_empty() { 0.05 } else {
            edge_rest.iter().sum::<f32>() / edge_rest.len() as f32
        };
        // Particle radius = 0.45 * edge so that 1-ring neighbors at rest
        // (distance = edge) are not in contact (2r ≈ 0.9·edge).
        let r_val = 0.45 * avg_edge;
        let r = vec![r_val; num_verts];
        let r_max = r_val;

        let cell_size = 2.0 * r_max;
        let hash = ParticleHash::new(num_verts, cell_size);

        let stretch_lambda = vec![0.0f32; edges.len()];
        let bend_lambda    = vec![0.0f32; diamonds.len()];

        Self {
            q, q_prev, q_pred, q_rest, v, w, r, r_max,
            faces, edges, edge_rest, diamonds, diamond_rest,
            stretch_lambda, bend_lambda, one_ring,
            seam_edges: Vec::new(), seam_lambda: Vec::new(),
            hash, obstacles: Vec::new(),
            contact_pairs: Vec::new(),
            clicked_vertex: None, mouse_pos: [0.0; 3],
            resolution: n,
        }
    }

    /// Build from an arbitrary triangle mesh. `pinned` lists vertices to fix.
    /// `skip_bend_edges` (normalised `(min,max)` pairs) excludes any diamond
    /// whose shared edge matches; the caller (e.g. `ParticlePaperSim`) uses
    /// this to hand bending of fold edges off to a hinge constraint.
    pub fn from_mesh(
        positions: &[[f32; 3]],
        faces_in:  &[[u32; 3]],
        pinned:    &[usize],
        skip_bend_edges: &HashSet<(u32, u32)>,
    ) -> Self {
        Self::from_mesh_with_seams(positions, faces_in, pinned, skip_bend_edges, &[])
    }

    /// Like [`Self::from_mesh`], but additionally welds pairs of vertices
    /// together with a seam constraint (garment stitching: see
    /// [`crate::sim::garment`]). Seam pairs are:
    ///  - kept in their own `seam_edges` array, solved independently of
    ///    `stretch_enabled`/regular fabric edges (see `step` and
    ///    `relax_seams`) via `params.seam_compliance`;
    ///  - excluded from self-collision (`one_ring`), since two freshly-sewn
    ///    coincident particles are not real self-intersection;
    ///  - never given a bending diamond, since `build_diamonds` only looks
    ///    at `faces` and a seam is not a face edge.
    pub fn from_mesh_with_seams(
        positions: &[[f32; 3]],
        faces_in:  &[[u32; 3]],
        pinned:    &[usize],
        skip_bend_edges: &HashSet<(u32, u32)>,
        seam_edges: &[[u32; 2]],
    ) -> Self {
        let num_verts = positions.len();

        let mut q = Positions::zeros(num_verts);
        for (i, p) in positions.iter().enumerate() {
            q[(i, 0)] = p[0]; q[(i, 1)] = p[1]; q[(i, 2)] = p[2];
        }
        let q_prev = q.clone();
        let q_pred = q.clone();
        let q_rest = q.clone();
        let v = Positions::zeros(num_verts);

        let mut w = na::DVector::from_element(num_verts, 1.0f32);
        for &idx in pinned {
            if idx < num_verts { w[idx] = 0.0; }
        }

        let mut faces = Faces::zeros(faces_in.len());
        for (fi, f) in faces_in.iter().enumerate() {
            faces[(fi, 0)] = f[0]; faces[(fi, 1)] = f[1]; faces[(fi, 2)] = f[2];
        }

        let edges = build_edges(&faces);
        let diamonds_all = build_diamonds(&faces);
        let mut one_ring  = build_vertex_neighbors(&faces, num_verts);

        // Drop any diamond whose shared edge is in skip_bend_edges.
        let diamonds: Vec<[u32; 4]> = diamonds_all.into_iter()
            .filter(|&[a, b, _, _]| {
                let key = if a < b { (a, b) } else { (b, a) };
                !skip_bend_edges.contains(&key)
            })
            .collect();

        let edge_rest: Vec<f32> = edges.iter()
            .map(|&[a, b]| (q.row(a as usize) - q.row(b as usize)).norm())
            .collect();
        let avg_edge = if edge_rest.is_empty() { 0.05 } else {
            edge_rest.iter().sum::<f32>() / edge_rest.len() as f32
        };

        // Seams (garment stitches): kept as their own array (not appended to
        // `edges`) so they can be solved independently of `stretch_enabled`.
        // Excluded from self-collision via `one_ring` so the contact solver
        // doesn't fight the seam trying to hold two "overlapping" particles
        // apart.
        let mut clean_seam_edges = Vec::with_capacity(seam_edges.len());
        for &[a, b] in seam_edges {
            let (au, bu) = (a as usize, b as usize);
            if au >= num_verts || bu >= num_verts || au == bu { continue; }
            one_ring[au].insert(b);
            one_ring[bu].insert(a);
            clean_seam_edges.push([a, b]);
        }
        let seam_lambda = vec![0.0f32; clean_seam_edges.len()];

        let diamond_rest: Vec<f32> = diamonds.iter()
            .map(|&[_, _, c, d]| (q.row(c as usize) - q.row(d as usize)).norm())
            .collect();

        let r_val = 0.45 * avg_edge;
        let r = vec![r_val; num_verts];
        let r_max = r_val;

        let cell_size = 2.0 * r_max;
        let hash = ParticleHash::new(num_verts, cell_size);

        let stretch_lambda = vec![0.0f32; edges.len()];
        let bend_lambda    = vec![0.0f32; diamonds.len()];

        Self {
            q, q_prev, q_pred, q_rest, v, w, r, r_max,
            faces, edges, edge_rest, diamonds, diamond_rest,
            stretch_lambda, bend_lambda, one_ring,
            seam_edges: clean_seam_edges, seam_lambda,
            hash, obstacles: Vec::new(),
            contact_pairs: Vec::new(),
            clicked_vertex: None, mouse_pos: [0.0; 3],
            resolution: num_verts,
        }
    }

    pub fn add_obstacle(&mut self, o: SdfObstacle) { self.obstacles.push(o); }

    /// Set (or release) an arbitrary set of vertices as fixed-in-place pins,
    /// independent of the single mouse-drag `clicked_vertex`. Used by the
    /// body-fit page to hold a garment in place around a body before
    /// "running" the simulation releases them. Pinning stores nothing about
    /// *where* — a pinned particle simply stops moving at its current `q`,
    /// same mechanism the XPBD step already uses for `w == 0`.
    pub fn set_pinned(&mut self, indices: &[usize], pinned: bool) {
        let n = self.q.nrows();
        let weight = if pinned { 0.0 } else { 1.0 };
        for &i in indices {
            if i < n { self.w[i] = weight; }
        }
    }

    /// Release every pin (`w = 1.0` everywhere). Does not affect the single
    /// mouse-drag `clicked_vertex` pin, which is controlled separately by
    /// `params.pin_enabled`.
    pub fn release_all_pins(&mut self) {
        for i in 0..self.w.len() { self.w[i] = 1.0; }
    }

    /// Pure positional relaxation: no gravity, no velocity/inertia, no
    /// collision. Used by the body-fit "setup" preview so panels visibly
    /// pull together at their stitches while being positioned, without the
    /// free-floating rigid-body rotation drift that comes from running full
    /// velocity-integrated dynamics on an otherwise entirely unconstrained
    /// system (no gravity, no collision, no pins to anchor it) — sequential
    /// Gauss-Seidel correction on such a system injects a little asymmetric
    /// angular momentum every step, and with nothing (gravity, damping,
    /// collision) to counteract it, that drift accumulates into a visible
    /// spin over hundreds of frames. A pure position relaxation has no
    /// velocity to carry that drift forward, so it converges to a fixed
    /// pose and stops.
    ///
    /// Also solves the *regular* structural edges (stretch) and bending
    /// diamonds at a stiff, near-rigid compliance -- not just the seams.
    /// Solving only seams once looked like "the mesh is severely deformed":
    /// pulling a boundary vertex toward its stitch partner with nothing
    /// holding it to its own panel's un-pulled neighbors tears the fabric
    /// open right at the seam instead of the whole panel following along.
    /// The stiff stretch/bend pass keeps each panel's own shape coherent
    /// (its own edges stay close to their rest length) while the much
    /// softer seam pull gradually draws the stitched boundaries together.
    ///
    /// `seam_rest_length` is the seam's target gap once converged: pass
    /// something small but positive (a few percent of the garment's scale)
    /// for a loose "not sewn shut yet" preview, or `0.0` for fully closed.
    /// `seam_alpha`/`fabric_alpha` are plain XPBD compliances (no timestep
    /// involved, so no `/(h*h)` scaling like `step`'s compliances get) --
    /// larger is softer/slower to converge per call; `fabric_alpha` should
    /// be much smaller (stiffer) than `seam_alpha` so panels keep their
    /// drawn shape while the seam does the (slower, visible) pulling. Call
    /// this every frame instead of `step()` while in setup mode.
    pub fn relax_seams(&mut self, seam_rest_length: f32, seam_alpha: f32, fabric_alpha: f32, iterations: u32) {
        for _ in 0..iterations {
            for (ei, &[a, b]) in self.edges.iter().enumerate() {
                let mut lambda = 0.0f32; // no real timestep here, so nothing to accumulate across calls
                apply_distance_constraint_xpbd(
                    &mut self.q, &self.w,
                    a as usize, b as usize,
                    self.edge_rest[ei], fabric_alpha,
                    &mut lambda,
                );
            }
            for (di, &[_, _, c, d]) in self.diamonds.iter().enumerate() {
                let mut lambda = 0.0f32;
                apply_distance_constraint_xpbd(
                    &mut self.q, &self.w,
                    c as usize, d as usize,
                    self.diamond_rest[di], fabric_alpha,
                    &mut lambda,
                );
            }
            for &[a, b] in &self.seam_edges {
                let mut lambda = 0.0f32;
                apply_distance_constraint_xpbd(
                    &mut self.q, &self.w,
                    a as usize, b as usize,
                    seam_rest_length, seam_alpha,
                    &mut lambda,
                );
            }
        }
        // This relaxation never touches velocity, but a stray `v` left over
        // from a previous Simulating-mode run must not leak back in once
        // setup resumes (predict() would integrate it next time step() runs).
        let n = self.v.nrows();
        for i in 0..n {
            self.v[(i, 0)] = 0.0; self.v[(i, 1)] = 0.0; self.v[(i, 2)] = 0.0;
        }
        self.q_prev.copy_from(&self.q);
        self.q_pred.copy_from(&self.q);
    }

    pub fn step(&mut self, params: &SimParams) {
        let dt = params.time_step as f32;
        let n_sub = params.num_substeps.max(1);
        let h = dt / n_sub as f32;
        let damping = params.damping as f32;
        let g = if params.gravity_enabled { params.gravity_g as f32 } else { 0.0 };

        let alpha_s = if params.stretch_enabled {
            (params.stretch_compliance as f32) / (h * h)
        } else { 1e30 };
        let alpha_b = if params.bending_enabled {
            (params.bend_compliance as f32) / (h * h)
        } else { 1e30 };
        let alpha_seam = if params.seam_enabled {
            (params.seam_compliance as f32) / (h * h)
        } else { 1e30 };
        let alpha_c = 0.0f32; // hard contact

        let mu = if params.friction_enabled { params.friction_mu as f32 } else { 0.0 };
        let cloth_d = if params.cloth_friction_enabled {
            (h * params.cloth_friction_d as f32).clamp(0.0, 1.0)
        } else { 0.0 };

        let n = self.q.nrows();

        for _ in 0..n_sub {
            // Predict
            self.q_prev.copy_from(&self.q);
            for i in 0..n {
                if self.w[i] == 0.0 {
                    self.v[(i, 0)] = 0.0; self.v[(i, 1)] = 0.0; self.v[(i, 2)] = 0.0;
                    continue;
                }
                self.v[(i, 1)] += h * g;
                let d = (1.0 - damping).max(0.0);
                self.v[(i, 0)] *= d; self.v[(i, 1)] *= d; self.v[(i, 2)] *= d;
                self.q[(i, 0)] += h * self.v[(i, 0)];
                self.q[(i, 1)] += h * self.v[(i, 1)];
                self.q[(i, 2)] += h * self.v[(i, 2)];
            }

            // Snapshot predicted positions for tangential-friction extraction.
            self.q_pred.copy_from(&self.q);
            self.contact_pairs.clear();

            for l in self.stretch_lambda.iter_mut() { *l = 0.0; }
            for l in self.bend_lambda.iter_mut()    { *l = 0.0; }
            for l in self.seam_lambda.iter_mut()    { *l = 0.0; }

            // 1) Distance constraints — stretch (edges)
            if params.stretch_enabled {
                for (ei, &[a, b]) in self.edges.iter().enumerate() {
                    apply_distance_constraint_xpbd(
                        &mut self.q, &self.w,
                        a as usize, b as usize,
                        self.edge_rest[ei], alpha_s,
                        &mut self.stretch_lambda[ei],
                    );
                }
            }

            // 2) Distance constraints — bending (diamond diagonals)
            if params.bending_enabled {
                for (di, &[_, _, c, d]) in self.diamonds.iter().enumerate() {
                    apply_distance_constraint_xpbd(
                        &mut self.q, &self.w,
                        c as usize, d as usize,
                        self.diamond_rest[di], alpha_b,
                        &mut self.bend_lambda[di],
                    );
                }
            }

            // 2b) Seams (garment stitches) — independent of stretch_enabled
            // and its own compliance, since a seam isn't fabric.
            if params.seam_enabled {
                for (ei, &[a, b]) in self.seam_edges.iter().enumerate() {
                    apply_distance_constraint_xpbd(
                        &mut self.q, &self.w,
                        a as usize, b as usize,
                        0.0, alpha_seam,
                        &mut self.seam_lambda[ei],
                    );
                }
            }

            // 3) Self-collision via particle hash (inequality)
            if params.self_collision_enabled {
                self.hash.set_cell_size(2.0 * self.r_max);
                self.hash.rebuild(&self.q);
                self.project_self_contact(alpha_c, mu);
            }

            // 4) Rigid SDF contact
            if !self.obstacles.is_empty() {
                self.project_sdf_contact(alpha_c, mu);
            }

            // 5) Pin constraint via mouse drag (snap clicked vertex to mouse_pos)
            if params.pin_enabled {
                if let Some(vi) = self.clicked_vertex {
                    if vi < n {
                        self.q[(vi, 0)] = self.mouse_pos[0];
                        self.q[(vi, 1)] = self.mouse_pos[1];
                        self.q[(vi, 2)] = self.mouse_pos[2];
                    }
                }
                // pinned (w=0) particles are kept at their initial position by predict
                for i in 0..n {
                    if self.w[i] == 0.0 {
                        self.q[(i, 0)] = self.q_prev[(i, 0)];
                        self.q[(i, 1)] = self.q_prev[(i, 1)];
                        self.q[(i, 2)] = self.q_prev[(i, 2)];
                    }
                }
            }

            // 6) Update velocities
            let inv_h = 1.0 / h;
            for i in 0..n {
                if self.w[i] == 0.0 { continue; }
                self.v[(i, 0)] = (self.q[(i, 0)] - self.q_prev[(i, 0)]) * inv_h;
                self.v[(i, 1)] = (self.q[(i, 1)] - self.q_prev[(i, 1)]) * inv_h;
                self.v[(i, 2)] = (self.q[(i, 2)] - self.q_prev[(i, 2)]) * inv_h;
            }

            // 7) Stable cloth-cloth friction: velocity-averaging damping over
            //    contacting pairs. Adjusts both q (so positions stay consistent)
            //    and v. Pinned (w=0) particles act as infinite-mass anchors.
            if cloth_d > 0.0 && !self.contact_pairs.is_empty() {
                for &(iu, ju) in self.contact_pairs.iter() {
                    let i = iu as usize;
                    let j = ju as usize;
                    let wi = self.w[i];
                    let wj = self.w[j];
                    if wi == 0.0 && wj == 0.0 { continue; }
                    let vix = self.v[(i, 0)]; let viy = self.v[(i, 1)]; let viz = self.v[(i, 2)];
                    let vjx = self.v[(j, 0)]; let vjy = self.v[(j, 1)]; let vjz = self.v[(j, 2)];
                    let vax = 0.5 * (vix + vjx);
                    let vay = 0.5 * (viy + vjy);
                    let vaz = 0.5 * (viz + vjz);
                    if wi > 0.0 {
                        let dvx = cloth_d * (vax - vix);
                        let dvy = cloth_d * (vay - viy);
                        let dvz = cloth_d * (vaz - viz);
                        self.q[(i, 0)] += dvx * h;
                        self.q[(i, 1)] += dvy * h;
                        self.q[(i, 2)] += dvz * h;
                        self.v[(i, 0)] += dvx;
                        self.v[(i, 1)] += dvy;
                        self.v[(i, 2)] += dvz;
                    }
                    if wj > 0.0 {
                        let dvx = cloth_d * (vax - vjx);
                        let dvy = cloth_d * (vay - vjy);
                        let dvz = cloth_d * (vaz - vjz);
                        self.q[(j, 0)] += dvx * h;
                        self.q[(j, 1)] += dvy * h;
                        self.q[(j, 2)] += dvz * h;
                        self.v[(j, 0)] += dvx;
                        self.v[(j, 1)] += dvy;
                        self.v[(j, 2)] += dvz;
                    }
                }
            }
        }
    }

    pub(super) fn project_self_contact(&mut self, alpha: f32, mu: f32) {
        let n = self.q.nrows();
        let mut neigh: Vec<u32> = Vec::with_capacity(64);
        for i in 0..n {
            let pi = [self.q[(i, 0)], self.q[(i, 1)], self.q[(i, 2)]];
            let ri = self.r[i];
            neigh.clear();
            self.hash.for_each_neighbor(pi, |j| { neigh.push(j); });
            for &ju in neigh.iter() {
                let j = ju as usize;
                if j <= i { continue; }
                if self.one_ring[i].contains(&(j as u32)) { continue; }
                let dx = self.q[(j, 0)] - self.q[(i, 0)];
                let dy = self.q[(j, 1)] - self.q[(i, 1)];
                let dz = self.q[(j, 2)] - self.q[(i, 2)];
                // d_coll = min(2r, d_rest) so contact threshold never exceeds
                // the pair's rest distance — otherwise distance constraints
                // and contact constraints fight each other.
                let r_sum = ri + self.r[j];
                let rxd = self.q_rest[(j, 0)] - self.q_rest[(i, 0)];
                let ryd = self.q_rest[(j, 1)] - self.q_rest[(i, 1)];
                let rzd = self.q_rest[(j, 2)] - self.q_rest[(i, 2)];
                let d_rest = (rxd * rxd + ryd * ryd + rzd * rzd).sqrt();
                let d_coll = r_sum.min(d_rest);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 >= d_coll * d_coll || d2 < 1e-12 { continue; }
                let d = d2.sqrt();
                let c_val = d - d_coll; // < 0
                let wi = self.w[i]; let wj = self.w[j];
                let denom = wi + wj + alpha;
                if denom < 1e-12 { continue; }
                let dl = -c_val / denom;
                let inv_d = 1.0 / d;
                let nx = dx * inv_d; let ny = dy * inv_d; let nz = dz * inv_d;
                if wi > 0.0 {
                    self.q[(i, 0)] -= wi * dl * nx;
                    self.q[(i, 1)] -= wi * dl * ny;
                    self.q[(i, 2)] -= wi * dl * nz;
                }
                if wj > 0.0 {
                    self.q[(j, 0)] += wj * dl * nx;
                    self.q[(j, 1)] += wj * dl * ny;
                    self.q[(j, 2)] += wj * dl * nz;
                }

                self.contact_pairs.push((i as u32, j as u32));

                // Tangential friction (eq. 11–12). dl is Δλ_n (≥ 0 here).
                if mu > 0.0 {
                    let dax = (self.q[(i, 0)] - self.q_pred[(i, 0)])
                            - (self.q[(j, 0)] - self.q_pred[(j, 0)]);
                    let day = (self.q[(i, 1)] - self.q_pred[(i, 1)])
                            - (self.q[(j, 1)] - self.q_pred[(j, 1)]);
                    let daz = (self.q[(i, 2)] - self.q_pred[(i, 2)])
                            - (self.q[(j, 2)] - self.q_pred[(j, 2)]);
                    let dn = dax * nx + day * ny + daz * nz;
                    let tx = dax - dn * nx;
                    let ty = day - dn * ny;
                    let tz = daz - dn * nz;
                    let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
                    if tlen > 1e-8 {
                        let denom_f = wi + wj;
                        if denom_f > 1e-12 {
                            let mut dlf = tlen / denom_f;
                            let cap = mu * dl;
                            if dlf > cap { dlf = cap; }
                            let inv_t = 1.0 / tlen;
                            let thx = tx * inv_t; let thy = ty * inv_t; let thz = tz * inv_t;
                            if wi > 0.0 {
                                self.q[(i, 0)] -= wi * dlf * thx;
                                self.q[(i, 1)] -= wi * dlf * thy;
                                self.q[(i, 2)] -= wi * dlf * thz;
                            }
                            if wj > 0.0 {
                                self.q[(j, 0)] += wj * dlf * thx;
                                self.q[(j, 1)] += wj * dlf * thy;
                                self.q[(j, 2)] += wj * dlf * thz;
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn project_sdf_contact(&mut self, alpha: f32, mu: f32) {
        let n = self.q.nrows();
        for i in 0..n {
            let wi = self.w[i];
            if wi == 0.0 { continue; }
            for obs in &self.obstacles {
                let pi = na::Vector3::new(self.q[(i, 0)], self.q[(i, 1)], self.q[(i, 2)]);
                let (d, n_world) = obs.query(pi);
                let phi = d - self.r[i];
                if phi >= 0.0 { continue; }
                let denom = wi + alpha;
                if denom < 1e-12 { continue; }
                let dl = -phi / denom;
                self.q[(i, 0)] += wi * dl * n_world.x;
                self.q[(i, 1)] += wi * dl * n_world.y;
                self.q[(i, 2)] += wi * dl * n_world.z;

                // Tangential friction against static SDF (v_obstacle = 0).
                if mu > 0.0 {
                    let dax = self.q[(i, 0)] - self.q_pred[(i, 0)];
                    let day = self.q[(i, 1)] - self.q_pred[(i, 1)];
                    let daz = self.q[(i, 2)] - self.q_pred[(i, 2)];
                    let dn = dax * n_world.x + day * n_world.y + daz * n_world.z;
                    let tx = dax - dn * n_world.x;
                    let ty = day - dn * n_world.y;
                    let tz = daz - dn * n_world.z;
                    let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
                    if tlen > 1e-8 {
                        let mut dlf = tlen / wi;
                        let cap = mu * dl;
                        if dlf > cap { dlf = cap; }
                        let inv_t = 1.0 / tlen;
                        self.q[(i, 0)] -= wi * dlf * tx * inv_t;
                        self.q[(i, 1)] -= wi * dlf * ty * inv_t;
                        self.q[(i, 2)] -= wi * dlf * tz * inv_t;
                    }
                }
            }
        }
    }
}

impl MeshSim for ParticleClothSim {
    fn step(&mut self, params: &SimParams)              { ParticleClothSim::step(self, params); }
    fn positions(&self) -> &Positions                   { &self.q }
    fn set_clicked_vertex(&mut self, vi: Option<usize>) { self.clicked_vertex = vi; }
    fn set_mouse_pos(&mut self, pos: [f32; 3])          { self.mouse_pos = pos; }
}
