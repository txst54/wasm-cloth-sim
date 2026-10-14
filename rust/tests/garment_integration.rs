//! End-to-end test of the garment pipeline: build_garment() -> ParticleClothSim
//! -> step under gravity, and check the *physical* outcome (seam holds,
//! self-collision doesn't fight it, nothing explodes). This is the kind of
//! macroscopic-outcome check the native `garment` CLI subcommand also prints,
//! kept here as a fast `cargo test` regression rather than a manual run.
//!
//! Note on thresholds: `shared::build_diamonds` collects its output from a
//! `HashMap`, so the bending-diamond processing order (and therefore the
//! exact multi-step trajectory once bending is enabled) is randomized per
//! process — the same pre-existing characteristic the paper-sim tests work
//! around by checking macroscopic outcome rather than exact values. The
//! multi-step tests below use generous margins for that reason; the
//! self-collision-exclusion test instead isolates the mechanism in a single
//! deterministic step (bending/stretch/gravity off) specifically to avoid it.

use my_webgpu_app::sim::garment::{build_garment, GarmentSpec, PanelSpec, SeamSpec};
use my_webgpu_app::sim::ParticleClothSim;
use my_webgpu_app::SimParams;

fn square(side: f64) -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [side, 0.0], [side, side], [0.0, side]]
}

/// A zero-rest-length seam is effectively a near-rigid constraint pulling
/// two initially-separated particles together; with zero damping (the sim's
/// global default) that snap can overshoot and ring indefinitely once
/// combined with self-collision impulses. A little velocity damping is a
/// realistic garment setting anyway (real fabric isn't undamped), and keeps
/// these regression tests about the seam/self-collision *mechanism* rather
/// than needing to hand-tune global solver stiffness.
fn stable_params() -> SimParams {
    SimParams { damping: 0.05, ..SimParams::default() }
}

fn max_position_component(sim: &ParticleClothSim) -> f32 {
    let mut m = 0.0f32;
    for i in 0..sim.q.nrows() {
        for k in 0..3 {
            m = m.max(sim.q[(i, k)].abs());
        }
    }
    m
}

/// Two flat 1x1 panels, sewn along one edge each, dropped from slightly
/// different heights so the seam actually has to pull them together.
fn two_panel_garment() -> my_webgpu_app::sim::garment::MeshedGarment {
    let panel_a = PanelSpec { id: "A".into(), boundary: square(1.0) };
    let panel_b = PanelSpec { id: "B".into(), boundary: square(1.0) };
    let seam = SeamSpec {
        panel_a: 0, chain_a: vec![0, 1],
        panel_b: 1, chain_b: vec![0, 1],
        stitch_count: Some(6),
    };
    let spec = GarmentSpec { panels: vec![panel_a, panel_b], seams: vec![seam], target_edge_length: 0.2 };
    build_garment(&spec).unwrap()
}

fn offset_panel_b(offset: [f32; 3]) -> my_webgpu_app::sim::garment::MeshedGarment {
    let mut garment = two_panel_garment();
    let (start_b, end_b) = (garment.panel_ranges[1].start as usize, garment.panel_ranges[1].end as usize);
    for p in garment.positions[start_b..end_b].iter_mut() {
        p[0] += offset[0];
        p[1] += offset[1];
        p[2] += offset[2];
    }
    garment
}

fn build_sim_with_panel_b_offset(offset: [f32; 3]) -> ParticleClothSim {
    let garment = offset_panel_b(offset);
    ParticleClothSim::from_mesh_with_seams(
        &garment.positions, &garment.faces, &[], &Default::default(), &garment.seam_edges,
    )
}

#[test]
fn seam_pulls_offset_panels_together_and_stays_stable() {
    let mut sim = build_sim_with_panel_b_offset([1.5, 0.4, 0.4]);
    let garment = two_panel_garment();

    // Sanity check the pre-simulation gap is real, before any stepping.
    let [a0, b0] = garment.seam_edges[0];
    let (a0, b0) = (a0 as usize, b0 as usize);
    let dx = sim.q[(a0, 0)] - sim.q[(b0, 0)];
    let dy = sim.q[(a0, 1)] - sim.q[(b0, 1)];
    let dz = sim.q[(a0, 2)] - sim.q[(b0, 2)];
    let initial_gap = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(initial_gap > 0.3, "expected a real initial gap, got {initial_gap}");

    let params = stable_params();
    for _ in 0..600 {
        sim.step(&params);
    }

    assert!(max_position_component(&sim) < 100.0, "simulation exploded");
    for i in 0..sim.q.nrows() {
        for k in 0..3 {
            assert!(sim.q[(i, k)].is_finite(), "NaN/inf at vertex {i}");
        }
    }

    let mut max_seam_dist = 0.0f32;
    for &[a, b] in &garment.seam_edges {
        let (a, b) = (a as usize, b as usize);
        let dx = sim.q[(a, 0)] - sim.q[(b, 0)];
        let dy = sim.q[(a, 1)] - sim.q[(b, 1)];
        let dz = sim.q[(a, 2)] - sim.q[(b, 2)];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        max_seam_dist = max_seam_dist.max(d);
    }
    // Bending-order chaos (see module doc) makes the exact converged value
    // vary run to run (observed ~0.06-0.2 across repeated runs); the bar
    // here is well below the ~0.57 initial gap, which is all this test
    // claims: the seam actually pulls the panels together over time.
    assert!(max_seam_dist < 0.35, "seam did not hold: max pair distance = {max_seam_dist}");
}

/// Isolates the self-collision/seam interaction in a single deterministic
/// step (no gravity, no stretch/bending -- so no dependence on the chaotic
/// bending-diamond order, see module doc) to directly prove the `one_ring`
/// exclusion in `ParticleClothSim::from_mesh_with_seams` is both necessary
/// and effective: a seam pair placed within contact range gets pushed apart
/// by self-collision if *not* registered as a seam, and stays put if it is.
///
/// The test mesh is one real square panel (to establish a realistic contact
/// radius `r`) plus two *loose* vertices (indices 4 and 5) referenced by no
/// face at all -- so they have no real topological neighbors of their own.
/// That matters: reusing a garment's actual seam vertices here would put the
/// moved point in the middle of its own panel's other vertices too, and
/// self-collision correctly acting on *those* (real, unrelated) nearby
/// points would confound the measurement of the one pair under test.
#[test]
fn self_collision_leaves_registered_seam_pairs_alone() {
    let mut positions: Vec<[f32; 3]> = square(1.0).into_iter().map(|[x, y]| [x as f32, y as f32, 0.0]).collect();
    let faces = vec![[0u32, 1, 2], [0, 2, 3]];
    let (a, b) = (positions.len(), positions.len() + 1);
    // Built far apart from each other (and from the panel) so `q_rest`
    // (captured at construction) records a large rest distance for this
    // pair -- otherwise `d_coll = min(2r, d_rest)` would trivially equal
    // the already-close current distance and never flag contact at all,
    // regardless of `one_ring` (see project_self_contact).
    positions.push([100.0, 0.0, 0.0]);
    positions.push([200.0, 0.0, 0.0]);

    let contact_only = SimParams {
        gravity_enabled: false,
        stretch_enabled: false,
        bending_enabled: false,
        seam_enabled: false, // isolate self-collision only; seams are solved independently of stretch_enabled now
        pin_enabled: false,
        self_collision_enabled: true,
        num_substeps: 1,
        ..SimParams::default()
    };

    let mut with_seam = ParticleClothSim::from_mesh_with_seams(
        &positions, &faces, &[], &Default::default(), &[[a as u32, b as u32]],
    );
    let mut without_seam_registration = ParticleClothSim::from_mesh(
        &positions, &faces, &[], &Default::default(),
    );

    let pair_dist = |sim: &ParticleClothSim| -> f32 {
        let dx = sim.q[(a, 0)] - sim.q[(b, 0)];
        let dy = sim.q[(a, 1)] - sim.q[(b, 1)];
        let dz = sim.q[(a, 2)] - sim.q[(b, 2)];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };

    // Move b close to a (well inside 2r ~= 0.9 * 1-unit edge length here),
    // in both sims, without touching q_rest/q_prev.
    for sim in [&mut with_seam, &mut without_seam_registration] {
        sim.q[(b, 0)] = sim.q[(a, 0)] + 0.07;
        sim.q[(b, 1)] = sim.q[(a, 1)];
        sim.q[(b, 2)] = sim.q[(a, 2)];
    }

    let before = pair_dist(&with_seam);
    assert!(before < 2.0 * with_seam.r_max, "test setup: pair should start within contact range, got {before}");

    with_seam.step(&contact_only);
    without_seam_registration.step(&contact_only);

    let after_registered = pair_dist(&with_seam);
    let after_unregistered = pair_dist(&without_seam_registration);

    assert!(
        (after_registered - before).abs() < 1e-4,
        "self-collision moved a registered seam pair: before={before} after={after_registered}"
    );
    assert!(
        after_unregistered > before + 1e-3,
        "expected self-collision to separate an *unregistered* close pair (sanity check on the test itself): before={before} after={after_unregistered}"
    );
}

#[test]
fn self_seam_tube_holds_together_under_gravity() {
    // A wide rectangle sewn to itself into a tube, dropped under gravity —
    // exercises the self-seam (panel_a == panel_b) path end to end.
    let panel = PanelSpec { id: "tube".into(), boundary: vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]] };
    let seam = SeamSpec {
        panel_a: 0, chain_a: vec![1, 2],
        panel_b: 0, chain_b: vec![3, 0],
        stitch_count: Some(6),
    };
    let spec = GarmentSpec { panels: vec![panel], seams: vec![seam], target_edge_length: 0.2 };
    let garment = build_garment(&spec).unwrap();

    let mut sim = ParticleClothSim::from_mesh_with_seams(
        &garment.positions, &garment.faces, &[], &Default::default(), &garment.seam_edges,
    );
    // A single free-falling self-seamed sheet can tumble as it closes into a
    // tube, which amplifies the bending-order chaos (module doc) more than
    // the two-panel tests above; extra damping keeps it from ringing.
    let params = SimParams { damping: 0.15, ..SimParams::default() };
    for _ in 0..600 {
        sim.step(&params);
    }

    for i in 0..sim.q.nrows() {
        for k in 0..3 {
            assert!(sim.q[(i, k)].is_finite(), "NaN/inf at vertex {i}");
        }
    }
    let mut max_seam_dist = 0.0f32;
    for &[a, b] in &garment.seam_edges {
        let (a, b) = (a as usize, b as usize);
        let dx = sim.q[(a, 0)] - sim.q[(b, 0)];
        let dy = sim.q[(a, 1)] - sim.q[(b, 1)];
        let dz = sim.q[(a, 2)] - sim.q[(b, 2)];
        max_seam_dist = max_seam_dist.max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    // See module doc re: run-to-run bending-order chaos; 0.5 is well below
    // the panel's own 1-2 unit scale, so this is still a meaningful check
    // that the tube actually closed rather than flying apart.
    assert!(max_seam_dist < 0.5, "tube seam did not hold: {max_seam_dist}");
}

/// `relax_seams` (the body-fit "setup" preview) is a pure positional
/// relaxation: no gravity, no velocity/inertia, no collision. Verifies the
/// two properties that motivated it over calling `step()` continuously with
/// everything else disabled:
///  1. it converges to (approximately) the requested *non-zero*
///     `seam_rest_length` (a loose "not sewn shut yet" preview), not all the
///     way to 0 -- unlike a real step() sim, where indefinitely repeating a
///     rest=0 constraint with no opposing force eventually closes the gap
///     completely regardless of compliance;
///  2. once converged, further calls leave it essentially motionless --
///     i.e. no free-floating rotation/drift, since there's no velocity to
///     carry any per-call asymmetry forward into the next call.
///
/// Uses a modest initial offset (unlike the "far apart" fixture the other
/// tests reuse): with the stiff fabric stretch/bend pass also running (see
/// `relax_seams` doc -- solving *only* seams tore each panel open at the
/// stitched boundary instead of the panel following along), closing a very
/// large gap would require large fabric deformation that the stiff pass
/// resists, so the seam wouldn't fully reach `seam_rest_length` -- that's
/// correct/desired behavior, just not what this test is checking.
#[test]
fn relax_seams_converges_to_a_loose_gap_and_then_holds_still() {
    let mut sim = build_sim_with_panel_b_offset([0.3, 0.05, 0.05]);
    let garment = two_panel_garment();

    let rest_length = 0.05;
    for _ in 0..2000 {
        sim.relax_seams(rest_length, 4.0, 1e-3, 4);
    }

    let seam_dist = |sim: &ParticleClothSim| -> f32 {
        let mut m = 0.0f32;
        for &[a, b] in &garment.seam_edges {
            let (a, b) = (a as usize, b as usize);
            let dx = sim.q[(a, 0)] - sim.q[(b, 0)];
            let dy = sim.q[(a, 1)] - sim.q[(b, 1)];
            let dz = sim.q[(a, 2)] - sim.q[(b, 2)];
            m = m.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
        m
    };

    let converged = seam_dist(&sim);
    assert!(
        (converged - rest_length).abs() < 0.01,
        "expected convergence near rest_length={rest_length}, got {converged}"
    );

    // This is the actual "keeps rotating" regression check -- but with the
    // fabric stretch/bend pass also running now (more coupled constraints),
    // it can take a little longer to fully settle, so a single "barely
    // moved" snapshot right after the first 300 calls is too strict. What
    // actually distinguishes benign (decaying) settling from the rotation
    // bug (a roughly *constant* per-call displacement that never shrinks,
    // since it's numerical energy injection, not convergence) is whether
    // the drift over a further block of calls is smaller than the drift
    // over the block before it.
    let snapshot = |sim: &ParticleClothSim| -> Vec<[f32; 3]> {
        (0..sim.q.nrows()).map(|i| [sim.q[(i, 0)], sim.q[(i, 1)], sim.q[(i, 2)]]).collect()
    };
    let max_move = |a: &[[f32; 3]], b: &[[f32; 3]]| -> f32 {
        a.iter().zip(b).map(|(p0, p1)| {
            let dx = p1[0] - p0[0]; let dy = p1[1] - p0[1]; let dz = p1[2] - p0[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        }).fold(0.0f32, f32::max)
    };

    let a = snapshot(&sim);
    for _ in 0..500 { sim.relax_seams(rest_length, 4.0, 1e-3, 4); }
    let b = snapshot(&sim);
    for _ in 0..500 { sim.relax_seams(rest_length, 4.0, 1e-3, 4); }
    let c = snapshot(&sim);

    let drift_1 = max_move(&a, &b);
    let drift_2 = max_move(&b, &c);
    // Both small in absolute terms (already well-settled by the 2000-call
    // warmup above) and not growing block-to-block -- a real rotation bug
    // would show roughly constant or *increasing* per-block displacement
    // (steady numerical energy injection), not small and non-increasing.
    assert!(
        drift_1 < 0.005 && drift_2 <= drift_1 + 1e-5,
        "drift isn't settled/decaying (rotation-like sustained motion?): drift_1={drift_1} drift_2={drift_2}"
    );
}
