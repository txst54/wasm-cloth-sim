//! Native debugging harness - headless simulation.

use std::collections::HashSet;
use std::rc::Rc;

use nalgebra as na;

use super::platform::init_platform;
use crate::sim::{ClothSimCore, PaperSim, CreasePattern, Positions};
use crate::sim::garment::{build_garment, GarmentSpec};
use crate::sim::mesh_sdf::bake as bake_mesh_sdf;
use crate::sim::obj_loader::ObjMesh;
use crate::sim::{ParticleClothSim, SdfObstacle};
use crate::params::SimParams;
use crate::platform_log;
use crate::platform_context::PlatformContext;

/// Run a headless cloth simulation for debugging.
pub fn run_cloth_headless(steps: usize, resolution: usize, params: &SimParams) {
    init_platform();

    platform_log!("Starting headless cloth simulation: {} steps, {}x{} grid",
                  steps, resolution, resolution);

    let positions = create_grid_positions(resolution);
    let faces = create_grid_faces(resolution);

    let mut sim = ClothSimCore::from_mesh(&positions, &faces, &[]);

    let start = std::time::Instant::now();

    for step in 0..steps {
        PlatformContext::set_step(step);
        sim.step(params, &HashSet::new());

        if step % 100 == 0 {
            let avg = compute_average_position(&sim.q);
            platform_log!("avg position = ({:.4}, {:.4}, {:.4})",
                         avg[0], avg[1], avg[2]);
        }
    }

    let elapsed = start.elapsed();
    platform_log!("Completed {} steps in {:?} ({:.2} steps/sec)",
                  steps, elapsed, steps as f64 / elapsed.as_secs_f64());
}

/// Run paper simulation from a .cp file (headless).
/// `target_angle`: fold angle in degrees (0-90). Simulation warms up at 0 degrees
/// for `params.warmup_steps`, then applies the target angle.
pub fn run_paper_headless(cp_data: &str, steps: usize, target_angle: f32, params: &SimParams) {
    init_platform();

    let resolution = params.resolution as usize;
    let warmup_steps = params.warmup_steps as usize;
    let cp = CreasePattern::parse(cp_data).expect("Failed to parse crease pattern");
    let (mut sim, positions, faces, _, _) = PaperSim::from_crease_pattern(&cp, resolution);

    platform_log!("Loaded crease pattern: {} vertices, {} faces (resolution: {})",
                  positions.len(), faces.len(), resolution);
    platform_log!("Warmup: {} steps at 0°, then {} steps at {}°",
                  warmup_steps, steps, target_angle);

    let start = std::time::Instant::now();

    // Warmup phase: run at target_angle = 0
    sim.set_fold_angle(0.0);
    for step in 0..warmup_steps {
        PlatformContext::set_step(step);
        sim.step(params);

        if step % 100 == 0 {
            let avg = compute_average_position(&sim.q);
            platform_log!("Warmup: avg position = ({:.4}, {:.4}, {:.4})",
                          avg[0], avg[1], avg[2]);
        }
    }

    if warmup_steps > 0 {
        let warmup_elapsed = start.elapsed();
        platform_log!("Warmup complete in {:?}", warmup_elapsed);
    }

    // Main phase: apply target angle
    sim.set_fold_angle(target_angle);
    let main_start = std::time::Instant::now();

    for step in 0..steps {
        PlatformContext::set_step(warmup_steps + step);
        sim.step(params);

        // if step % 100 == 0 {
        //     let avg = compute_average_position(&sim.q);
        //     platform_log!("avg position = ({:.4}, {:.4}, {:.4})",
        //                   avg[0], avg[1], avg[2]);
        // }
    }

    let main_elapsed = main_start.elapsed();
    let total_elapsed = start.elapsed();
    platform_log!("Completed {} steps in {:?} ({:.2} steps/sec)",
                  steps, main_elapsed, steps as f64 / main_elapsed.as_secs_f64());
    platform_log!("Total time (including warmup): {:?}", total_elapsed);
}

fn create_grid_positions(n: usize) -> Vec<[f32; 3]> {
    let mut positions = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            let x = (col as f32 / (n - 1) as f32) * 2.0 - 1.0;
            let y = (row as f32 / (n - 1) as f32) * 2.0 - 1.0;
            positions.push([x * 0.9, y * 0.9, 0.0]);
        }
    }
    positions
}

fn create_grid_faces(n: usize) -> Vec<[u32; 3]> {
    let mut faces = Vec::new();
    for row in 0..(n - 1) {
        for col in 0..(n - 1) {
            let tl = (row * n + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * n + col) as u32;
            let br = bl + 1;
            faces.push([tl, tr, br]);
            faces.push([tl, br, bl]);
        }
    }
    faces
}

fn compute_average_position(q: &Positions) -> [f32; 3] {
    let n = q.nrows();
    let mut sum = [0.0f32; 3];
    for i in 0..n {
        sum[0] += q[(i, 0)];
        sum[1] += q[(i, 1)];
        sum[2] += q[(i, 2)];
    }
    [sum[0] / n as f32, sum[1] / n as f32, sum[2] / n as f32]
}

fn compute_bounds(q: &Positions) -> ([f32; 3], [f32; 3]) {
    let n = q.nrows();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for i in 0..n {
        for k in 0..3 {
            let v = q[(i, k)];
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    (lo, hi)
}

fn max_seam_pair_distance(q: &Positions, seam_edges: &[[u32; 2]]) -> f32 {
    let mut m = 0.0f32;
    for &[a, b] in seam_edges {
        let (a, b) = (a as usize, b as usize);
        let dx = q[(a, 0)] - q[(b, 0)];
        let dy = q[(a, 1)] - q[(b, 1)];
        let dz = q[(a, 2)] - q[(b, 2)];
        m = m.max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    m
}

/// Run a garment (2D panels + seams, see [`crate::sim::garment`]) headless:
/// build it, optionally drape it over a body OBJ (baked to an accurate
/// CPU-sampled SDF -- see `SdfObstacle::sampled_mesh`), step it under
/// gravity, and print diagnostics. This is the "agentic self-iteration"
/// entry point: run it after changing garment JSON, seam parameters, or
/// solver settings and read the printed RESULT line rather than needing a
/// browser.
///
/// `pinned` are garment-mesh vertex indices (into the combined/merged
/// vertex array `build_garment` produces) held fixed for the whole run --
/// e.g. a neckline or cuff, to see how the rest of the garment drapes
/// around them. Exits the process with status 1 if the simulation produces
/// non-finite positions (a clear, script-friendly "this config is unstable"
/// signal).
pub fn run_garment_headless(
    garment_json: &str,
    body_obj: Option<&str>,
    steps: usize,
    pinned: &[usize],
    panel_offsets: &[(String, [f32; 3])],
    params: &SimParams,
) {
    init_platform();

    let spec: GarmentSpec = serde_json::from_str(garment_json)
        .unwrap_or_else(|e| panic!("failed to parse garment JSON: {e}"));
    let mut garment = build_garment(&spec).unwrap_or_else(|e| panic!("failed to build garment: {e}"));

    platform_log!(
        "Garment: {} panels, {} vertices, {} faces, {} seam pairs",
        garment.panel_ranges.len(), garment.positions.len(), garment.faces.len(), garment.seam_edges.len(),
    );
    for pr in &garment.panel_ranges {
        platform_log!("  panel '{}': vertices [{}, {})", pr.id, pr.start, pr.end);
    }

    // Panels come out of build_garment flat (z=0, at their own local 2D
    // coordinates) -- this is the headless stand-in for the body-fit page's
    // drag/rotate/scale gizmo: rigid-translate a named panel before the sim
    // is built, e.g. `--panel-offset front:0,0.9,0.3 --panel-offset back:0,0.9,-0.3`
    // to place a front/back pair around a body centered near the origin.
    for (id, offset) in panel_offsets {
        let range = garment.panel_ranges.iter().find(|pr| &pr.id == id)
            .unwrap_or_else(|| panic!("--panel-offset: no panel named '{id}' (have: {:?})",
                garment.panel_ranges.iter().map(|p| &p.id).collect::<Vec<_>>()));
        let (start, end) = (range.start as usize, range.end as usize);
        for p in garment.positions[start..end].iter_mut() {
            p[0] += offset[0];
            p[1] += offset[1];
            p[2] += offset[2];
        }
    }

    let mut sim = ParticleClothSim::from_mesh_with_seams(
        &garment.positions, &garment.faces, pinned, &HashSet::new(), &garment.seam_edges,
    );

    if let Some(obj_text) = body_obj {
        let mut mesh = ObjMesh::parse(obj_text).unwrap_or_else(|e| panic!("failed to parse body OBJ: {e}"));
        mesh.recenter_unit();
        let (lo, hi) = mesh.bounds();
        platform_log!(
            "Body OBJ: {} verts / {} faces, bbox [{:.2},{:.2},{:.2}]-[{:.2},{:.2},{:.2}] (recentered to unit scale)",
            mesh.positions.len(), mesh.faces.len(), lo[0], lo[1], lo[2], hi[0], hi[1], hi[2],
        );
        let vol = Rc::new(bake_mesh_sdf(&mesh, 64, 0.10));
        sim.add_obstacle(SdfObstacle::sampled_mesh(na::Vector3::zeros(), vol));
        let ground_y = lo[1] - 0.05;
        sim.add_obstacle(SdfObstacle::plane(na::Vector3::new(0.0, 1.0, 0.0), ground_y));
    }

    let start = std::time::Instant::now();
    let log_every = (steps / 10).max(1);

    for step in 0..steps {
        PlatformContext::set_step(step);
        sim.step(params);

        for i in 0..sim.q.nrows() {
            for k in 0..3 {
                if !sim.q[(i, k)].is_finite() {
                    platform_log!("RESULT: UNSTABLE (non-finite position at vertex {i}, step {step})");
                    std::process::exit(1);
                }
            }
        }

        if step % log_every == 0 {
            let avg = compute_average_position(&sim.q);
            let (lo, hi) = compute_bounds(&sim.q);
            let seam_d = max_seam_pair_distance(&sim.q, &garment.seam_edges);
            platform_log!(
                "step {step}: avg=({:.3},{:.3},{:.3}) bbox=[{:.2},{:.2},{:.2}]-[{:.2},{:.2},{:.2}] max_seam_dist={:.4}",
                avg[0], avg[1], avg[2], lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], seam_d,
            );
        }
    }

    let elapsed = start.elapsed();
    let (lo, hi) = compute_bounds(&sim.q);
    let seam_d = max_seam_pair_distance(&sim.q, &garment.seam_edges);
    platform_log!(
        "Completed {steps} steps in {elapsed:?} ({:.2} steps/sec)",
        steps as f64 / elapsed.as_secs_f64(),
    );
    platform_log!(
        "RESULT: ok bbox=[{:.3},{:.3},{:.3}]-[{:.3},{:.3},{:.3}] max_seam_dist={:.4}",
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], seam_d,
    );
}
