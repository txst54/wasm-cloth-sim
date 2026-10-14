//! Hand-computed regression tests for the automaton kinematics pipeline
//! (`parse` -> `compile` -> `pose`). Pure Rust, no WASM needed.

use my_webgpu_app::sim::automaton::{compile, export_svg, parse, pose, Part, PartKind};

fn find<'a>(parts: &'a [my_webgpu_app::sim::automaton::PartPose], id: &str) -> &'a my_webgpu_app::sim::automaton::PartPose {
    parts.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no part `{id}` in pose result"))
}

fn find_part<'a>(parts: &'a [Part], id: &str) -> &'a Part {
    parts.iter().find(|p| p.id == id).unwrap_or_else(|| panic!("no part `{id}` in compiled parts"))
}

/// Radius (from the origin) of whichever polygon vertex is angularly
/// nearest `theta` -- used to sample a gear's tooth profile at a specific
/// contact angle without needing access to the private outline generator.
fn nearest_vertex_radius(loop_pts: &[[f64; 2]], theta: f64) -> f64 {
    let mut best_d = f64::INFINITY;
    let mut best_r = 0.0;
    for &[x, y] in loop_pts {
        let a = y.atan2(x);
        let mut d = (a - theta).rem_euclid(std::f64::consts::TAU);
        if d > std::f64::consts::PI {
            d = std::f64::consts::TAU - d;
        }
        if d < best_d {
            best_d = d;
            best_r = (x * x + y * y).sqrt();
        }
    }
    best_r
}

/// Centroid of a polygon loop -- a good approximation of a `circle_loop`'s
/// center (used here to read back a hole's local position without needing a
/// dedicated accessor).
fn polygon_centroid(loop_pts: &[[f64; 2]]) -> [f64; 2] {
    let (mut sx, mut sy) = (0.0, 0.0);
    for &[x, y] in loop_pts {
        sx += x;
        sy += y;
    }
    let n = loop_pts.len() as f64;
    [sx / n, sy / n]
}

/// Mean distance from the centroid -- a good approximation of a
/// `circle_loop`'s radius.
fn polygon_radius(loop_pts: &[[f64; 2]]) -> f64 {
    let [cx, cy] = polygon_centroid(loop_pts);
    let sum: f64 = loop_pts.iter().map(|&[x, y]| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt()).sum();
    sum / loop_pts.len() as f64
}

fn loop_bbox(loop_pts: &[[f64; 2]]) -> ([f64; 2], [f64; 2]) {
    let mut lo = [f64::INFINITY, f64::INFINITY];
    let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &[x, y] in loop_pts {
        lo[0] = lo[0].min(x);
        lo[1] = lo[1].min(y);
        hi[0] = hi[0].max(x);
        hi[1] = hi[1].max(y);
    }
    (lo, hi)
}

// ── Gear trains ──────────────────────────────────────────────────────────────

#[test]
fn two_gear_mesh_halves_speed_and_reverses_direction() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=24 module=4 mesh=a angle=0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(compiled.warnings.is_empty(), "unexpected warnings: {:?}", compiled.warnings);

    let input_angle = std::f64::consts::PI;
    let result = pose(&compiled, input_angle);
    let a = find(&result.parts, "a");
    let b = find(&result.parts, "b");

    assert!((a.rot - input_angle).abs() < 1e-9);
    // Half the teeth -> half the angular speed, and external meshing reverses direction.
    assert!((b.rot - (-0.5 * input_angle)).abs() < 1e-9, "got {}", b.rot);
    // Tangent placement: center distance should be r_a + r_b = 24 + 48 = 72.
    assert!((b.x - 72.0).abs() < 1e-6 && (b.y - 0.0).abs() < 1e-6, "got ({}, {})", b.x, b.y);
}

#[test]
fn unreachable_gear_warns_and_stays_fixed() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=12 module=4 at=500,500 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert_eq!(compiled.warnings.len(), 1);

    let result = pose(&compiled, 1.23);
    let b = find(&result.parts, "b");
    assert_eq!(b.rot, 0.0);
}

#[test]
fn meshing_gear_teeth_are_phase_aligned_tip_into_gap() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=18 module=4 mesh=a angle=0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(compiled.warnings.is_empty(), "unexpected warnings: {:?}", compiled.warnings);

    let gear_a = find_part(&compiled.parts, "a");
    let gear_b = find_part(&compiled.parts, "b");

    // a sits at (0,0), b at (r_a+r_b, 0) -- contact angle is 0 as seen from
    // a, pi as seen from b.
    let r_a_contact = nearest_vertex_radius(&gear_a.loops[0], 0.0);
    let r_b_contact = nearest_vertex_radius(&gear_b.loops[0], std::f64::consts::PI);

    let module = 4.0;
    let feature = |teeth: f64, r_contact: f64| -> &'static str {
        let pitch = teeth * module / 2.0;
        let addendum = pitch + module;
        let dedendum = (pitch - 1.25 * module).max(pitch * 0.5);
        if (r_contact - addendum).abs() < (r_contact - dedendum).abs() { "tip" } else { "gap" }
    };
    let feature_a = feature(12.0, r_a_contact);
    let feature_b = feature(18.0, r_b_contact);
    assert_ne!(
        feature_a, feature_b,
        "expected a tooth tip to point into a gap at the contact point, got a={feature_a} ({r_a_contact:.2}mm) b={feature_b} ({r_b_contact:.2}mm)"
    );
}

#[test]
fn manual_phase_override_is_respected() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input phase=15 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let gear_a = find_part(&compiled.parts, "a");
    // First vertex (root, before the first tooth's leading flank) should sit
    // near phase - root_half, i.e. near 15deg, not near 0.
    let [x, y] = gear_a.loops[0][0];
    let angle_deg = y.atan2(x).to_degrees();
    assert!((5.0..25.0).contains(&angle_deg), "expected the outline rotated toward 15deg, got {angle_deg:.1}deg");
}

#[test]
fn gear_without_explicit_tooth_params_is_a_parse_error() {
    // addendum/dedendum/tip_width/root_width have no implicit defaults --
    // omitting any one of them must fail to parse, not silently fall back.
    let err = parse("gear a teeth=12 module=4 at=0,0 input dedendum=5 tip_width=0.18 root_width=0.55").unwrap_err();
    assert!(err.contains("missing required `addendum=`"), "got: {err}");

    let err = parse("gear a teeth=12 module=4 at=0,0 input addendum=4 tip_width=0.18 root_width=0.55").unwrap_err();
    assert!(err.contains("missing required `dedendum=`"), "got: {err}");

    let err = parse("gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 root_width=0.55").unwrap_err();
    assert!(err.contains("missing required `tip_width=`"), "got: {err}");

    let err = parse("gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18").unwrap_err();
    assert!(err.contains("missing required `root_width=`"), "got: {err}");
}

#[test]
fn addendum_sets_tooth_tip_radius() {
    let text = "gear a teeth=12 module=4 at=0,0 input addendum=10 dedendum=5 tip_width=0.18 root_width=0.55";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let gear_a = find_part(&compiled.parts, "a");
    // pitch_r = 12*4/2 = 24, addendum = 10 -> tip radius 34.
    let max_r = gear_a.loops[0].iter().map(|&[x, y]| (x * x + y * y).sqrt()).fold(0.0, f64::max);
    assert!((max_r - 34.0).abs() < 1e-6, "got {max_r}");
}

#[test]
fn module_mismatch_between_tangent_gears_warns() {
    // r_a = 12*4/2 = 24, r_b = 12*2/2 = 12 -> tangent at distance 36, but
    // their tooth sizes (modules) differ, so they'd never actually mesh.
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=12 module=2 at=36,0 addendum=2 dedendum=2.5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(
        compiled.warnings.iter().any(|w| w.contains("different modules")),
        "got: {:?}", compiled.warnings
    );
}

#[test]
fn overlapping_gears_report_collision_not_mesh() {
    // r_a = r_b = 24, so tangency would need distance 48; placed at 10 they
    // deeply interpenetrate instead.
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=12 module=4 at=10,0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(compiled.warnings.iter().any(|w| w.contains("collide")), "got: {:?}", compiled.warnings);
    assert!(compiled.warnings.iter().any(|w| w.contains("isn't mechanically linked")), "got: {:?}", compiled.warnings);
}

#[test]
fn three_mutually_tangent_equal_gears_report_a_ratio_conflict() {
    // Three equal gears placed as a mutually-tangent equilateral triangle
    // (classic "odd ring of external gears can't turn" case): a drives b and
    // c directly (ratio -1 each), but b and c also touch each other, and
    // that redundant edge implies the opposite sign for whichever one the
    // BFS didn't reach through -- the train disagrees with itself.
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear b teeth=12 module=4 mesh=a angle=0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear c teeth=12 module=4 mesh=a angle=60 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(
        compiled.warnings.iter().any(|w| w.contains("over-constrained") && w.contains('b') && w.contains('c')),
        "expected a ratio-conflict warning between b and c, got: {:?}", compiled.warnings
    );
}

#[test]
fn oversized_teeth_trigger_interference_warning() {
    // Blown-out tip/root widths and almost no dedendum depth leave teeth
    // close to a full disc at addendum radius -- virtually guaranteed to
    // clash with a normally-shaped meshing gear through rotation, even
    // though ratio/phase are both still perfectly consistent.
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=6 dedendum=0.1 tip_width=0.9 root_width=0.95
        gear b teeth=18 module=4 mesh=a angle=0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(
        compiled.warnings.iter().any(|w| w.contains("physically collide")),
        "got: {:?}", compiled.warnings
    );
}

// ── Rods / heads ─────────────────────────────────────────────────────────────

#[test]
fn crank_slider_rod_matches_hand_computed_positions() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let bar = find_part(&compiled.parts, "pump");

    // At angle 0: pin at (10, 0), already on the axis line (y=0), so the
    // far end sits at pin + len = (30, 0). loops[2] is the far-end hole.
    let r0 = pose(&compiled, 0.0);
    let pose0 = find(&r0.parts, "pump");
    let [hx0, hy0] = polygon_centroid(&bar.loops[2]);
    let (c0, s0) = (pose0.rot.cos(), pose0.rot.sin());
    let world0 = [pose0.x + hx0 * c0 - hy0 * s0, pose0.y + hx0 * s0 + hy0 * c0];
    assert!((world0[0] - 30.0).abs() < 1e-6 && world0[1].abs() < 1e-6, "got ({}, {})", world0[0], world0[1]);
    assert!(r0.warnings.is_empty(), "unexpected warnings: {:?}", r0.warnings);

    // At angle 90deg: pin at (0, 10). Far end solved from
    // |far - pin| = 20 along the x-axis: s = sqrt(20^2 - 10^2) = sqrt(300).
    let r90 = pose(&compiled, std::f64::consts::FRAC_PI_2);
    let pose90 = find(&r90.parts, "pump");
    let expected_s = (400.0f64 - 100.0).sqrt();
    let [hx90, hy90] = polygon_centroid(&bar.loops[2]);
    let (c90, s90) = (pose90.rot.cos(), pose90.rot.sin());
    let world90 = [pose90.x + hx90 * c90 - hy90 * s90, pose90.y + hx90 * s90 + hy90 * c90];
    assert!((world90[0] - expected_s).abs() < 1e-6 && world90[1].abs() < 1e-6, "got ({}, {})", world90[0], world90[1]);

    let pin_pos = [0.0, 10.0];
    let dx = world90[0] - pin_pos[0];
    let dy = world90[1] - pin_pos[1];
    let rod_len = (dx * dx + dy * dy).sqrt();
    assert!((rod_len - 20.0).abs() < 1e-6, "rod length drifted: {rod_len}");
}

#[test]
fn rod_pin_hole_matches_gear_pin_hole_in_size_and_position() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0 width=6
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");

    let gear_a = find_part(&compiled.parts, "a");
    let rod = find_part(&compiled.parts, "pump");
    // loops[0] is each part's outer boundary; loops[1] is the gear's one
    // pin hole / the rod's pin-end hole.
    let gear_hole_r = polygon_radius(&gear_a.loops[1]);
    let rod_pin_hole_r = polygon_radius(&rod.loops[1]);
    assert!(
        (gear_hole_r - rod_pin_hole_r).abs() < 1e-9,
        "gear pin-hole radius {gear_hole_r} != rod pin-end hole radius {rod_pin_hole_r}"
    );

    // Position: at input_angle=0, the pin sits at (10, 0). The rod's
    // pin-end hole, mapped through the rod's pose, must land exactly there.
    let posed = pose(&compiled, 0.0);
    let rod_pose = find(&posed.parts, "pump");
    let [hx, hy] = polygon_centroid(&rod.loops[1]);
    let (c, s) = (rod_pose.rot.cos(), rod_pose.rot.sin());
    let world = [rod_pose.x + hx * c - hy * s, rod_pose.y + hx * s + hy * c];
    assert!(
        (world[0] - 10.0).abs() < 1e-6 && world[1].abs() < 1e-6,
        "rod pin-end hole should land on the pin at (10, 0), got ({:.4}, {:.4})", world[0], world[1]
    );
}

#[test]
fn rod_without_head_len_produces_a_single_bar_part() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(compiled.parts.iter().any(|p| p.id == "pump"));
    assert!(!compiled.parts.iter().any(|p| p.id == "pump_head"));
}

#[test]
fn rod_head_block_pose_lands_on_solved_axis_point() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0 width=6 head_len=8
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let head = find_part(&compiled.parts, "pump_head");
    assert_eq!(head.kind, PartKind::Head);

    let r90 = pose(&compiled, std::f64::consts::FRAC_PI_2);
    let head_pose = find(&r90.parts, "pump_head");
    let expected_s = (400.0f64 - 100.0).sqrt();
    assert!(
        (head_pose.x - expected_s).abs() < 1e-6 && head_pose.y.abs() < 1e-6,
        "got ({}, {})", head_pose.x, head_pose.y
    );

    // The bar's own far-end hole should land at the exact same point.
    let bar = find_part(&compiled.parts, "pump");
    let bar_pose = find(&r90.parts, "pump");
    let [hx, hy] = polygon_centroid(&bar.loops[2]);
    let (c, s) = (bar_pose.rot.cos(), bar_pose.rot.sin());
    let world = [bar_pose.x + hx * c - hy * s, bar_pose.y + hx * s + hy * c];
    assert!((world[0] - expected_s).abs() < 1e-6 && world[1].abs() < 1e-6, "got ({:.4}, {:.4})", world[0], world[1]);
}

#[test]
fn head_hole_at_offsets_block_asymmetrically() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0 width=6 head_len=8 hole_at=2
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let head = find_part(&compiled.parts, "pump_head");
    let (lo, hi) = loop_bbox(&head.loops[0]);
    // hole_at=2, head_len=8 -> block spans local x in [-2, 6] (hole at 0).
    assert!((lo[0] - (-2.0)).abs() < 1e-9, "got {}", lo[0]);
    assert!((hi[0] - 6.0).abs() < 1e-9, "got {}", hi[0]);
}

// ── Groups ───────────────────────────────────────────────────────────────────

#[test]
fn group_members_must_already_exist() {
    let err = parse(
        "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        group pump members=a,ghost
    ",
    )
    .unwrap_err();
    assert!(err.contains("unknown part `ghost`"), "got: {err}");
}

#[test]
fn group_with_valid_members_passes_through_to_compiled() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0 head_len=8
        group pump members=pump,pump_head
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert_eq!(compiled.groups.len(), 1);
    assert_eq!(compiled.groups[0].name, "pump");
    assert_eq!(compiled.groups[0].members, vec!["pump".to_string(), "pump_head".to_string()]);
}

// ── Frame constraint slots ───────────────────────────────────────────────────

#[test]
fn frame_slot_for_pin_is_an_annulus_matching_pin_radius_and_hole() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        frame plate rect=60,60 at=0,0 slots=p
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let plate = find_part(&compiled.parts, "plate");
    // loops[0]=outer rect, loops[1]=annulus outer circle, loops[2]=annulus inner circle.
    assert_eq!(plate.loops.len(), 3);
    let outer_r = polygon_radius(&plate.loops[1]);
    let inner_r = polygon_radius(&plate.loops[2]);
    let expected_hole_r = (4.0_f64 * 0.5).clamp(0.6, 1.5);
    assert!((outer_r - (10.0 + expected_hole_r)).abs() < 1e-6, "got {outer_r}");
    assert!((inner_r - (10.0 - expected_hole_r)).abs() < 1e-6, "got {inner_r}");
}

#[test]
fn frame_slot_for_rod_matches_independently_sampled_sweep_range() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        rod pump from=p len=20 axis=0,0,1,0 width=6
        frame plate rect=60,20 at=15,0 slots=pump
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let plate = find_part(&compiled.parts, "plate");
    assert_eq!(plate.loops.len(), 2); // outer rect + one slot loop.
    let (lo, hi) = loop_bbox(&plate.loops[1]);

    // Cross-check compile()'s internal sampler from first principles: the
    // pin orbits radius 10 around the origin, axis is the x-axis through
    // the origin, so s(angle) = px + sqrt(len^2 - py^2).
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for i in 0..3600 {
        let a = std::f64::consts::TAU * i as f64 / 3600.0;
        let (px, py) = (10.0 * a.cos(), 10.0 * a.sin());
        let s = px + (400.0f64 - py * py).sqrt();
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    // plate is centered at (15,0), so its local x = world x - 15. The slot
    // also extends past the bare center-point sweep by the dowel's own
    // radius at each end (pivot_hole_radius(width=6) = 1.5).
    let hole_r = 1.5;
    assert!((lo[0] - (s_min - hole_r - 15.0)).abs() < 0.5, "lo.x {} vs expected {}", lo[0], s_min - hole_r - 15.0);
    assert!((hi[0] - (s_max + hole_r - 15.0)).abs() < 0.5, "hi.x {} vs expected {}", hi[0], s_max + hole_r - 15.0);
}

#[test]
fn frame_slot_for_gear_is_a_static_hole_matching_bore() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input bore=5 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        frame plate rect=20,20 at=0,0 slots=a
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let plate = find_part(&compiled.parts, "plate");
    assert_eq!(plate.loops.len(), 2); // outer rect + one static hole.
    let r = polygon_radius(&plate.loops[1]);
    assert!((r - 2.5).abs() < 1e-6, "got {r}"); // bore=5 -> radius 2.5.
}

#[test]
fn frame_slot_for_gear_without_bore_is_a_parse_error() {
    let err = parse(
        "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        frame plate rect=20,20 at=0,0 slots=a
    ",
    )
    .unwrap_err();
    assert!(err.contains("needs gear `a` to have `bore=` set"), "got: {err}");
}

#[test]
fn slot_outside_frame_bounds_warns() {
    let text = "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin p on=a radius=10 angle=0
        frame tiny rect=5,5 at=0,0 slots=p
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    assert!(
        compiled.warnings.iter().any(|w| w.contains("extends outside the frame's own boundary")),
        "got: {:?}", compiled.warnings
    );
}

#[test]
fn frame_slot_unknown_reference_is_a_parse_error() {
    let err = parse(
        "
        gear a teeth=12 module=4 at=0,0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        frame plate rect=10,10 at=0,0 slots=ghost
    ",
    )
    .unwrap_err();
    assert!(err.contains("unknown pin, rod, or gear `ghost`"), "got: {err}");
}

// ── SVG export / misc errors ──────────────────────────────────────────────────

#[test]
fn export_svg_packs_parts_without_overlap() {
    let text = "
        gear crank teeth=12 module=4 at=0,0 layer=1 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        gear idler teeth=24 module=4 mesh=crank angle=0 layer=1 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
        pin wristpin on=crank radius=10 angle=0 layer=1
        rod pump from=wristpin len=20 axis=0,0,1,0 layer=1 head_len=8
    ";
    let spec = parse(text).expect("parse");
    let compiled = compile(&spec).expect("compile");
    let svg = export_svg(&compiled);
    assert!(svg.starts_with("<svg"));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    // crank, idler, pump, pump_head.
    assert_eq!(svg.matches("<path ").count(), 4);
}

#[test]
fn missing_input_flag_is_a_compile_error() {
    let spec = parse("gear a teeth=12 module=4 at=0,0 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55").expect("parse");
    let err = compile(&spec).unwrap_err();
    assert!(err.contains("exactly one gear"), "got: {err}");
}

#[test]
fn dangling_mesh_reference_is_a_parse_error() {
    let err = parse("gear b teeth=12 module=4 mesh=a angle=0 input addendum=4 dedendum=5 tip_width=0.18 root_width=0.55").unwrap_err();
    assert!(err.contains("line 1"), "got: {err}");
    assert!(err.contains("unknown/not-yet-defined gear `a`"), "got: {err}");
}
