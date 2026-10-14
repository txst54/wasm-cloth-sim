//! Analytic signed distance fields for rigid obstacles.
//!
//! Each SDF returns `(distance, outward_normal)` for a query point in body
//! frame. The wrapping `SdfObstacle` carries a rigid-body transform so the
//! particle cloth can collide against rotated / translated shapes.

use std::rc::Rc;

use nalgebra as na;

use super::mesh_sdf::MeshSdfVolume;

#[derive(Clone)]
pub enum SignedDistanceField {
    Sphere  { radius:   f32 },
    Plane   { n: na::Vector3<f32>, d: f32 },
    Box     { half_ext: na::Vector3<f32> },
    Capsule { half_h:   f32, radius: f32 },
    /// Sampled-volume SDF: distance is read from a 3D texture (only the GPU
    /// path actually samples it). On the CPU side we just use the bbox as a
    /// coarse fallback so headless tests don't crash.
    MeshTex { bounds_min: na::Vector3<f32>, bounds_max: na::Vector3<f32> },
    /// Same baked volume as `MeshTex`, but sampled accurately on the CPU via
    /// trilinear interpolation (+ central-difference gradient for the
    /// normal). Used by the native headless harness, which has no GPU
    /// texture path, so body collision in `native garment` tests is a real
    /// surface distance rather than a bounding-box approximation.
    SampledMesh { volume: Rc<MeshSdfVolume> },
}

impl SignedDistanceField {
    /// Returns `(signed_distance, outward_unit_normal)` at body-frame point `p`.
    pub fn sample(&self, p: na::Vector3<f32>) -> (f32, na::Vector3<f32>) {
        match *self {
            SignedDistanceField::Sphere { radius } => {
                let len = p.norm();
                if len < 1e-8 {
                    (-radius, na::Vector3::y())
                } else {
                    (len - radius, p / len)
                }
            }
            SignedDistanceField::Plane { n, d } => {
                let nn = n.normalize();
                (p.dot(&nn) - d, nn)
            }
            SignedDistanceField::Box { half_ext } => {
                let q = p.abs() - half_ext;
                let outside = na::Vector3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0));
                let outside_len = outside.norm();
                let inside_d = q.x.max(q.y.max(q.z)).min(0.0);
                let dist = outside_len + inside_d;
                let n = if outside_len > 1e-8 {
                    // Outside: gradient is the sign-restored direction of `outside`.
                    let signed = na::Vector3::new(
                        outside.x * p.x.signum(),
                        outside.y * p.y.signum(),
                        outside.z * p.z.signum(),
                    );
                    signed.normalize()
                } else {
                    // Inside: pick the axis with the smallest penetration.
                    let (mut nx, mut ny, mut nz) = (0.0, 0.0, 0.0);
                    if q.x >= q.y && q.x >= q.z      { nx = p.x.signum(); }
                    else if q.y >= q.x && q.y >= q.z { ny = p.y.signum(); }
                    else                              { nz = p.z.signum(); }
                    na::Vector3::new(nx, ny, nz)
                };
                (dist, n)
            }
            SignedDistanceField::MeshTex { bounds_min, bounds_max } => {
                // CPU fallback: distance to the bbox. GPU path samples the
                // texture for accurate values.
                let half_ext = 0.5 * (bounds_max - bounds_min);
                let center   = 0.5 * (bounds_max + bounds_min);
                let p_loc = p - center;
                let q = p_loc.abs() - half_ext;
                let outside = na::Vector3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0));
                let outside_len = outside.norm();
                (outside_len, na::Vector3::y())
            }
            SignedDistanceField::SampledMesh { ref volume } => sample_mesh_sdf(volume, p),
            SignedDistanceField::Capsule { half_h, radius } => {
                // Segment along Y axis from -half_h to +half_h.
                let py = p.y.clamp(-half_h, half_h);
                let closest = na::Vector3::new(0.0, py, 0.0);
                let d = p - closest;
                let len = d.norm();
                if len < 1e-8 {
                    (-radius, na::Vector3::y())
                } else {
                    (len - radius, d / len)
                }
            }
        }
    }
}

/// Trilinear-interpolated distance lookup into a baked `MeshSdfVolume`.
fn sample_mesh_sdf_distance(vol: &MeshSdfVolume, p: na::Vector3<f32>) -> f32 {
    let [nx, ny, nz] = vol.dims;
    let bmin = na::Vector3::new(vol.bounds_min[0], vol.bounds_min[1], vol.bounds_min[2]);
    let bmax = na::Vector3::new(vol.bounds_max[0], vol.bounds_max[1], vol.bounds_max[2]);
    let cell = na::Vector3::new(
        if nx > 1 { (bmax.x - bmin.x) / (nx - 1) as f32 } else { 1.0 },
        if ny > 1 { (bmax.y - bmin.y) / (ny - 1) as f32 } else { 1.0 },
        if nz > 1 { (bmax.z - bmin.z) / (nz - 1) as f32 } else { 1.0 },
    );
    let at = |ix: u32, iy: u32, iz: u32| -> f32 {
        vol.data[(iz * ny * nx + iy * nx + ix) as usize]
    };

    let fx = ((p.x - bmin.x) / cell.x.max(1e-9)).clamp(0.0, (nx - 1) as f32);
    let fy = ((p.y - bmin.y) / cell.y.max(1e-9)).clamp(0.0, (ny - 1) as f32);
    let fz = ((p.z - bmin.z) / cell.z.max(1e-9)).clamp(0.0, (nz - 1) as f32);

    let ix0 = (fx.floor() as u32).min(nx - 1);
    let iy0 = (fy.floor() as u32).min(ny - 1);
    let iz0 = (fz.floor() as u32).min(nz - 1);
    let ix1 = (ix0 + 1).min(nx - 1);
    let iy1 = (iy0 + 1).min(ny - 1);
    let iz1 = (iz0 + 1).min(nz - 1);

    let tx = fx - ix0 as f32;
    let ty = fy - iy0 as f32;
    let tz = fz - iz0 as f32;

    let c000 = at(ix0, iy0, iz0); let c100 = at(ix1, iy0, iz0);
    let c010 = at(ix0, iy1, iz0); let c110 = at(ix1, iy1, iz0);
    let c001 = at(ix0, iy0, iz1); let c101 = at(ix1, iy0, iz1);
    let c011 = at(ix0, iy1, iz1); let c111 = at(ix1, iy1, iz1);

    let c00 = c000 * (1.0 - tx) + c100 * tx;
    let c10 = c010 * (1.0 - tx) + c110 * tx;
    let c01 = c001 * (1.0 - tx) + c101 * tx;
    let c11 = c011 * (1.0 - tx) + c111 * tx;

    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;

    c0 * (1.0 - tz) + c1 * tz
}

/// Distance + outward normal (central-difference gradient of the trilinear
/// field) for a baked mesh SDF, sampled on the CPU.
fn sample_mesh_sdf(vol: &MeshSdfVolume, p: na::Vector3<f32>) -> (f32, na::Vector3<f32>) {
    let d = sample_mesh_sdf_distance(vol, p);

    let extent = [
        vol.bounds_max[0] - vol.bounds_min[0],
        vol.bounds_max[1] - vol.bounds_min[1],
        vol.bounds_max[2] - vol.bounds_min[2],
    ];
    let h = 0.5 * (extent[0].min(extent[1]).min(extent[2])) / (vol.dims[0].max(1) as f32);
    let h = h.max(1e-5);

    let gx = sample_mesh_sdf_distance(vol, p + na::Vector3::new(h, 0.0, 0.0))
           - sample_mesh_sdf_distance(vol, p - na::Vector3::new(h, 0.0, 0.0));
    let gy = sample_mesh_sdf_distance(vol, p + na::Vector3::new(0.0, h, 0.0))
           - sample_mesh_sdf_distance(vol, p - na::Vector3::new(0.0, h, 0.0));
    let gz = sample_mesh_sdf_distance(vol, p + na::Vector3::new(0.0, 0.0, h))
           - sample_mesh_sdf_distance(vol, p - na::Vector3::new(0.0, 0.0, h));

    let grad = na::Vector3::new(gx, gy, gz);
    let n = if grad.norm() > 1e-8 { grad.normalize() } else { na::Vector3::y() };
    (d, n)
}

/// Kinematic obstacle: a transform plus an SDF in body frame.
#[derive(Clone)]
pub struct SdfObstacle {
    pub center:   na::Vector3<f32>,
    pub rotation: na::Matrix3<f32>,        // body→world
    pub vel:      na::Vector3<f32>,        // for friction reference
    pub sdf:      SignedDistanceField,
}

impl SdfObstacle {
    pub fn sphere(center: na::Vector3<f32>, radius: f32) -> Self {
        Self {
            center, rotation: na::Matrix3::identity(), vel: na::Vector3::zeros(),
            sdf: SignedDistanceField::Sphere { radius },
        }
    }
    pub fn plane(n: na::Vector3<f32>, d: f32) -> Self {
        Self {
            center: na::Vector3::zeros(), rotation: na::Matrix3::identity(),
            vel: na::Vector3::zeros(),
            sdf: SignedDistanceField::Plane { n, d },
        }
    }
    pub fn boxx(center: na::Vector3<f32>, half_ext: na::Vector3<f32>) -> Self {
        Self {
            center, rotation: na::Matrix3::identity(), vel: na::Vector3::zeros(),
            sdf: SignedDistanceField::Box { half_ext },
        }
    }
    pub fn mesh(center: na::Vector3<f32>, bounds_min: na::Vector3<f32>, bounds_max: na::Vector3<f32>) -> Self {
        Self {
            center, rotation: na::Matrix3::identity(), vel: na::Vector3::zeros(),
            sdf: SignedDistanceField::MeshTex { bounds_min, bounds_max },
        }
    }
    pub fn sampled_mesh(center: na::Vector3<f32>, volume: Rc<MeshSdfVolume>) -> Self {
        Self {
            center, rotation: na::Matrix3::identity(), vel: na::Vector3::zeros(),
            sdf: SignedDistanceField::SampledMesh { volume },
        }
    }

    /// `(signed_distance, world_outward_normal)` at world-space point `p`.
    pub fn query(&self, p_world: na::Vector3<f32>) -> (f32, na::Vector3<f32>) {
        let p_body = self.rotation.transpose() * (p_world - self.center);
        let (d, n_body) = self.sdf.sample(p_body);
        (d, self.rotation * n_body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Volume whose value is exactly `y` everywhere (i.e. signed distance to
    /// the plane y=0) — trilinear interpolation should reproduce it exactly
    /// since it's affine in each axis.
    fn plane_volume() -> MeshSdfVolume {
        let n: u32 = 5;
        let bounds_min = [-1.0, -1.0, -1.0];
        let bounds_max = [1.0, 1.0, 1.0];
        let mut data = vec![0.0f32; (n * n * n) as usize];
        for iz in 0..n {
            for iy in 0..n {
                let y = bounds_min[1] + iy as f32 * (bounds_max[1] - bounds_min[1]) / (n - 1) as f32;
                for ix in 0..n {
                    data[(iz * n * n + iy * n + ix) as usize] = y;
                }
            }
        }
        MeshSdfVolume { data, dims: [n, n, n], bounds_min, bounds_max }
    }

    #[test]
    fn test_sample_mesh_sdf_distance_matches_grid_points_exactly() {
        let vol = plane_volume();
        assert!((sample_mesh_sdf_distance(&vol, na::Vector3::new(0.0, 0.5, 0.0)) - 0.5).abs() < 1e-5);
        assert!((sample_mesh_sdf_distance(&vol, na::Vector3::new(0.7, -1.0, -0.3)) - (-1.0)).abs() < 1e-5);
    }

    #[test]
    fn test_sample_mesh_sdf_distance_interpolates_between_grid_points() {
        let vol = plane_volume();
        // y=0.13 isn't a grid line (spacing is 0.5) — trilinear should still
        // reproduce it exactly since the field is affine in y.
        let d = sample_mesh_sdf_distance(&vol, na::Vector3::new(0.2, 0.13, -0.6));
        assert!((d - 0.13).abs() < 1e-4, "d={d}");
    }

    #[test]
    fn test_sample_mesh_sdf_normal_points_away_from_plane() {
        let vol = plane_volume();
        let (d, n) = sample_mesh_sdf(&vol, na::Vector3::new(0.0, 0.4, 0.0));
        assert!((d - 0.4).abs() < 1e-3);
        assert!(n.y > 0.99, "n={n:?}");
    }

    #[test]
    fn test_sdf_obstacle_sampled_mesh_query_respects_center_offset() {
        let vol = Rc::new(plane_volume());
        let obs = SdfObstacle::sampled_mesh(na::Vector3::new(0.0, 2.0, 0.0), vol);
        // World point at y=2.4 is 0.4 above the obstacle's (shifted) plane.
        let (d, n) = obs.query(na::Vector3::new(0.0, 2.4, 0.0));
        assert!((d - 0.4).abs() < 1e-3);
        assert!(n.y > 0.99);
    }
}
