//! Body-fit page: drape a garment (built from `garment::mesh_garment`,
//! rigidly placed per-panel in JS) over a body OBJ.
//!
//! Setup mode deliberately does *not* run the real (velocity-integrated)
//! simulation at all — only `ParticleClothSim::relax_seams` (see its doc):
//! a pure position relaxation of just the seam constraints, targeting a
//! loose (non-zero) gap. An earlier version called the normal `step()` with
//! gravity/collision off instead, which still integrates velocity; with
//! nothing anchoring the garment (no gravity, no collision, no pins) the
//! sequential Gauss-Seidel solve injects a little asymmetric angular
//! momentum every step, and with nothing to damp it out, that accumulates
//! into a visible, unbounded spin over a few seconds. A pure position
//! relaxation has no velocity to carry that drift forward, so it converges
//! to a fixed pose and stops. Select vertices by dragging a marquee
//! (only front-facing, unoccluded ones are picked -- see `is_frontmost`),
//! nudge the selection with arrow keys, then either "Pin" (commit, held in
//! place once the real sim starts) or Escape (revert). Pressing "Run
//! Simulation" turns gravity + collision on, tightens the seams to fully
//! closed, and releases every pin; dragging a single vertex then works the
//! same way the head-cloth page does (click-drag one particle toward the
//! mouse).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use nalgebra as na;
use serde::Deserialize;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, KeyboardEvent, MouseEvent};

use super::{build_basics, get_canvas, run_raf, PARAMS};
use crate::arch::wasm::cloth::Cloth;
use crate::arch::wasm::fps::FpsOverlay;
use crate::arch::wasm::input::{
    apply_camera_keys, install_handlers, ndc_from_mouse, project_to_ndc, vertex_at, PickHost,
};
use crate::arch::wasm::platform::init_platform;
use crate::arch::wasm::scene;
use crate::arch::wasm::Camera;
use crate::params::SimParams;
use crate::sim::mesh_sdf::bake as bake_mesh_sdf;
use crate::sim::obj_loader::ObjMesh;
use crate::sim::shared::{Faces, Positions};
use crate::sim::{ParticleClothSim, SdfObstacle};

const BODY_SDF_RESOLUTION: u32 = 64;
const BODY_SDF_PADDING: f32 = 0.10;
const GARMENT_COLOR: [f32; 3] = [0.85, 0.35, 0.35];
const PIN_COLOR: [f32; 3] = [1.0, 0.9, 0.1];
const SELECT_COLOR: [f32; 3] = [0.3, 1.0, 0.5];
const NUDGE_STEP: f32 = 0.02;
const NUDGE_STEP_FAST: f32 = 0.1;

// `relax_seams` tuning for the setup-mode preview (see module doc): a soft,
// visibly-loose seam pull rather than a hard snap-to-zero, while each
// panel's own fabric stays close to its drawn (rest) shape. Both alphas are
// plain XPBD compliances with no timestep involved -- larger is softer;
// `FABRIC_ALPHA` is far stiffer than `SEAM_ALPHA` so panels don't deform
// away from their placed shape while the seam does the (slow, visible)
// pulling.
const SETUP_SEAM_REST: f32 = 0.04;
const SETUP_SEAM_ALPHA: f32 = 4.0;
const SETUP_FABRIC_ALPHA: f32 = 1e-3;
const SETUP_SEAM_ITERS: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Setup,
    Simulating,
}

#[derive(Deserialize)]
struct PlacedMesh {
    positions: Vec<[f32; 3]>,
    #[serde(default)]
    faces: Vec<[u32; 3]>,
    #[serde(default)]
    seam_edges: Vec<[u32; 2]>,
}

/// Payload for `reposition_garment`: a hard position override for the
/// vertex range `[start, start + positions.len())` -- e.g. one panel's
/// range, so adjusting one panel's placement slider doesn't reset whatever
/// the (continuously-running) setup sim has settled everywhere else.
#[derive(Deserialize)]
struct RepositionRange {
    start: usize,
    positions: Vec<[f32; 3]>,
}

fn face_at(faces: &Faces, fi: usize) -> [u32; 3] {
    [faces[(fi, 0)], faces[(fi, 1)], faces[(fi, 2)]]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm3(v: [f32; 3]) -> f32 { dot3(v, v).sqrt() }

/// Moller-Trumbore ray/triangle intersection. Returns the hit distance
/// along `dir` (`dir` need not be unit length; distances are then in units
/// of `dir`'s length) if it's in front of the ray origin.
fn ray_triangle_hit(orig: [f32; 3], dir: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f32> {
    const EPS: f32 = 1e-7;
    let e1 = sub3(b, a);
    let e2 = sub3(c, a);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det.abs() < EPS { return None; }
    let inv_det = 1.0 / det;
    let s = sub3(orig, a);
    let u = dot3(s, h) * inv_det;
    if !(0.0..=1.0).contains(&u) { return None; }
    let q = cross3(s, e1);
    let v = dot3(dir, q) * inv_det;
    if v < 0.0 || u + v > 1.0 { return None; }
    let t = dot3(e2, q) * inv_det;
    if t > EPS { Some(t) } else { None }
}

/// Is `target` the closest thing to `eye` along the ray toward it, among all
/// garment triangles (except the ones containing `exclude_vi`, so a vertex
/// doesn't occlude itself) and all body triangles? Used to make marquee
/// selection only pick vertices actually visible from the camera, not ones
/// behind the body or another fold of cloth.
fn is_frontmost(
    eye: [f32; 3], target: [f32; 3], exclude_vi: u32,
    garment_q: &Positions, garment_faces: &Faces,
    body_positions: &[[f32; 3]], body_faces: &[[u32; 3]],
) -> bool {
    let to_target = sub3(target, eye);
    let target_dist = norm3(to_target);
    if target_dist < 1e-6 { return true; }
    let dir = [to_target[0] / target_dist, to_target[1] / target_dist, to_target[2] / target_dist];
    const OCCL_EPS: f32 = 1e-3;

    for fi in 0..garment_faces.nrows() {
        let f = face_at(garment_faces, fi);
        if f.contains(&exclude_vi) { continue; }
        let a = vertex_at(garment_q, f[0] as usize);
        let b = vertex_at(garment_q, f[1] as usize);
        let c = vertex_at(garment_q, f[2] as usize);
        if let Some(t) = ray_triangle_hit(eye, dir, a, b, c) {
            if t < target_dist - OCCL_EPS { return false; }
        }
    }
    for f in body_faces {
        let a = body_positions[f[0] as usize];
        let b = body_positions[f[1] as usize];
        let c = body_positions[f[2] as usize];
        if let Some(t) = ray_triangle_hit(eye, dir, a, b, c) {
            if t < target_dist - OCCL_EPS { return false; }
        }
    }
    true
}

struct Marquee {
    start: (f32, f32),
    end: (f32, f32),
    additive: bool,
    subtractive: bool,
}

struct BodyFitAppState {
    ctx: crate::arch::wasm::gpu::GpuContext,
    cloth: Cloth,
    body_cloth: Cloth,
    ground_cloth: Cloth,
    light: crate::arch::wasm::light::Lighting,
    camera: Camera,
    sim: ParticleClothSim,
    params: Rc<RefCell<SimParams>>,
    canvas: HtmlCanvasElement,
    overlay: CanvasRenderingContext2d,
    overlay_w: f64,
    overlay_h: f64,
    keys: [bool; 8],
    mode: Mode,
    pinned: HashSet<usize>,
    selected: HashSet<usize>,
    selected_snapshot: HashMap<usize, [f32; 3]>,
    marquee: Option<Marquee>,
    body_positions: Vec<[f32; 3]>,
    body_faces: Vec<[u32; 3]>,
    /// Stashed while `sim.obstacles` is empty (Setup mode has no collision);
    /// moved back in when `set_body_fit_running(true)` is called.
    body_obstacles: Vec<SdfObstacle>,
}

impl BodyFitAppState {
    fn recolor(&mut self) {
        let n = self.sim.q.nrows();
        let colors: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                if self.selected.contains(&i) { SELECT_COLOR }
                else if self.pinned.contains(&i) { PIN_COLOR }
                else { GARMENT_COLOR }
            })
            .collect();
        self.cloth.colors = Some(colors);
        self.cloth.upload_attrs(&self.ctx);
    }

    fn draw_marquee_overlay(&self) {
        self.overlay.clear_rect(0.0, 0.0, self.overlay_w, self.overlay_h);
        let Some(m) = &self.marquee else { return };
        let to_px = |nx: f32, ny: f32| (
            ((nx + 1.0) * 0.5) as f64 * self.overlay_w,
            ((1.0 - ny) * 0.5) as f64 * self.overlay_h,
        );
        let (x0, y0) = to_px(m.start.0, m.start.1);
        let (x1, y1) = to_px(m.end.0, m.end.1);
        let color = if m.subtractive { "#ff5555" } else if m.additive { "#55ff9d" } else { "#ffffff" };
        self.overlay.set_stroke_style_str(color);
        self.overlay.set_line_width(1.5);
        self.overlay.stroke_rect(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
    }

    /// Freeze (w=0) newly-added vertices so the continuously-running setup
    /// sim can't drag them out from under an in-progress edit; snapshot
    /// their pre-edit position (only once, so repeated selection of the
    /// same vertex doesn't overwrite the "revert to" point) for Escape.
    fn add_to_selection(&mut self, idxs: &[usize]) {
        for &vi in idxs {
            self.selected_snapshot.entry(vi).or_insert_with(|| vertex_at(&self.sim.q, vi));
            self.selected.insert(vi);
        }
        self.sim.set_pinned(idxs, true);
    }

    /// Remove from selection; unfreeze unless it's a permanent pin.
    fn remove_from_selection(&mut self, idxs: &[usize]) {
        let mut to_unfreeze = Vec::new();
        for &vi in idxs {
            self.selected.remove(&vi);
            self.selected_snapshot.remove(&vi);
            if !self.pinned.contains(&vi) { to_unfreeze.push(vi); }
        }
        self.sim.set_pinned(&to_unfreeze, false);
    }

    fn nudge_selected(&mut self, delta: [f32; 3]) {
        for &vi in &self.selected {
            for k in 0..3 {
                self.sim.q[(vi, k)] += delta[k];
                self.sim.q_prev[(vi, k)] += delta[k];
                self.sim.q_pred[(vi, k)] += delta[k];
                self.sim.q_rest[(vi, k)] += delta[k];
            }
        }
    }

    /// Escape: revert every selected vertex to its pre-edit position and
    /// clear the selection, unfreezing anything not permanently pinned.
    fn cancel_selection(&mut self) {
        for (&vi, &pos) in &self.selected_snapshot {
            for k in 0..3 {
                self.sim.q[(vi, k)] = pos[k];
                self.sim.q_prev[(vi, k)] = pos[k];
                self.sim.q_pred[(vi, k)] = pos[k];
                self.sim.q_rest[(vi, k)] = pos[k];
            }
        }
        let to_unfreeze: Vec<usize> = self.selected.iter().copied().filter(|vi| !self.pinned.contains(vi)).collect();
        self.sim.set_pinned(&to_unfreeze, false);
        self.selected.clear();
        self.selected_snapshot.clear();
        self.recolor();
    }

    /// Commit the current selection as permanent pins.
    fn pin_selection(&mut self) {
        for &vi in &self.selected { self.pinned.insert(vi); }
        self.selected.clear();
        self.selected_snapshot.clear();
        self.recolor();
    }

    fn finalize_marquee(&mut self) {
        let Some(m) = self.marquee.take() else { return };
        self.draw_marquee_overlay(); // clears it
        let (xmin, xmax) = (m.start.0.min(m.end.0), m.start.0.max(m.end.0));
        let (ymin, ymax) = (m.start.1.min(m.end.1), m.start.1.max(m.end.1));
        // A true click (no real drag) is treated as an empty marquee -- a
        // stray sub-pixel drag shouldn't accidentally select nothing/everything.
        if (xmax - xmin) < 0.002 && (ymax - ymin) < 0.002 {
            if !m.additive && !m.subtractive {
                let idxs: Vec<usize> = self.selected.iter().copied().collect();
                self.remove_from_selection(&idxs);
            }
            return;
        }

        let n = self.sim.q.nrows();
        let mut hits = Vec::new();
        for i in 0..n {
            let p = vertex_at(&self.sim.q, i);
            let (px, py) = project_to_ndc(p, &self.camera);
            if px < xmin || px > xmax || py < ymin || py > ymax { continue; }
            if is_frontmost(self.camera.eye, p, i as u32, &self.sim.q, &self.sim.faces, &self.body_positions, &self.body_faces) {
                hits.push(i);
            }
        }

        if m.subtractive {
            self.remove_from_selection(&hits);
        } else {
            if !m.additive {
                let idxs: Vec<usize> = self.selected.iter().copied().collect();
                self.remove_from_selection(&idxs);
            }
            self.add_to_selection(&hits);
        }
        self.recolor();
    }
}

impl PickHost for BodyFitAppState {
    fn camera(&self) -> &Camera { &self.camera }
    fn canvas(&self) -> &HtmlCanvasElement { &self.canvas }
    fn keys_mut(&mut self) -> &mut [bool; 8] { &mut self.keys }
    fn positions(&self) -> &Positions { &self.sim.q }
    fn clicked_vertex(&self) -> Option<usize> { self.sim.clicked_vertex }
    fn set_clicked(&mut self, idx: Option<usize>) { self.sim.clicked_vertex = idx; }
    fn set_mouse(&mut self, pos: [f32; 3]) { self.sim.mouse_pos = pos; }
    fn on_extra_key(&mut self, key: &str) -> bool {
        match key {
            "Escape" => { self.cancel_selection(); true }
            "Enter" => { self.pin_selection(); true }
            _ => false,
        }
    }
}

thread_local! {
    static BODY_FIT_APP_STATE: RefCell<Option<Rc<RefCell<BodyFitAppState>>>> = RefCell::new(None);
}

fn with_state(f: impl FnOnce(&mut BodyFitAppState)) {
    BODY_FIT_APP_STATE.with(|a| {
        let Some(state) = a.borrow().clone() else { return };
        f(&mut state.borrow_mut());
    });
}

/// Setup mode doesn't call `step()` at all (see module doc) -- these flags
/// only matter for Simulating mode, but are set defensively in both
/// branches so nothing accidentally runs real dynamics with stale settings.
fn apply_mode(s: &mut BodyFitAppState) {
    let mut p = s.params.borrow_mut();
    match s.mode {
        Mode::Setup => {
            p.gravity_enabled = false;
            p.self_collision_enabled = false;
            p.pin_enabled = false;
            s.sim.obstacles.clear();
        }
        Mode::Simulating => {
            p.gravity_enabled = true;
            p.self_collision_enabled = true;
            p.pin_enabled = true;
            s.sim.obstacles = s.body_obstacles.clone();
        }
    }
}

/// Bootstrap the body-fit scene: bake the body OBJ into an SDF, build the
/// particle-cloth sim from `placed_mesh_json` (a `MeshedGarment`-shaped JSON
/// object whose `positions` are already the caller's rigid per-panel
/// placement — see `garment::mesh_garment`), and start the render loop.
#[wasm_bindgen]
pub async fn run_body_fit(canvas_id: &str, body_obj_text: &str, placed_mesh_json: &str) -> Result<(), JsValue> {
    console_error_panic_hook::set_once();
    init_platform();
    let (window, canvas) = get_canvas(canvas_id)?;
    let (ctx, light, mut camera) = build_basics(canvas.clone()).await?;

    let overlay_el = window.document().unwrap().get_element_by_id("overlay")
        .ok_or_else(|| JsValue::from_str("missing #overlay canvas"))?
        .dyn_into::<HtmlCanvasElement>()?;
    let overlay: CanvasRenderingContext2d = overlay_el.get_context("2d")?
        .ok_or_else(|| JsValue::from_str("2d context unavailable"))?
        .dyn_into()?;
    let (overlay_w, overlay_h) = (overlay_el.width() as f64, overlay_el.height() as f64);

    let mut body_mesh = ObjMesh::parse(body_obj_text).map_err(|e| JsValue::from_str(&e))?;
    body_mesh.recenter_unit();
    let (lo, hi) = body_mesh.bounds();

    let vol = bake_mesh_sdf(&body_mesh, BODY_SDF_RESOLUTION, BODY_SDF_PADDING);
    let placed: PlacedMesh = serde_json::from_str(placed_mesh_json)
        .map_err(|e| JsValue::from_str(&format!("invalid placed-mesh JSON: {e}")))?;

    let sim = ParticleClothSim::from_mesh_with_seams(
        &placed.positions, &placed.faces, &[], &Default::default(), &placed.seam_edges,
    );
    // This page has no GPU compute path, so it always runs collision on the
    // CPU -- use the accurate trilinear-sampled SDF (see
    // `SignedDistanceField::SampledMesh`), not the coarse bounding-box
    // fallback `SdfObstacle::mesh` exists for GPU-path builds.
    let ground_y = lo[1] - 0.05;
    let body_obstacles = vec![
        SdfObstacle::sampled_mesh(na::Vector3::zeros(), std::rc::Rc::new(vol)),
        SdfObstacle::plane(na::Vector3::new(0.0, 1.0, 0.0), ground_y),
    ];

    let n = placed.positions.len();
    let cloth = Cloth::from_mesh(
        &ctx, placed.positions.clone(), placed.faces.clone(),
        vec![GARMENT_COLOR; n], std::collections::HashMap::new(), &light,
    );
    let body_cloth = scene::mesh_cloth(&ctx, &light, body_mesh.positions.clone(), body_mesh.faces.clone(), [0.85, 0.72, 0.62]);
    let half_extent = (hi[0] - lo[0]).abs().max((hi[2] - lo[2]).abs()) * 4.0 + 5.0;
    let ground_cloth = scene::ground_cloth(&ctx, &light, ground_y, half_extent);

    let max_half = ((hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2])) * 0.5;
    camera.dist = max_half * 3.0;
    camera.target = [0.0, 0.5 * (lo[1] + hi[1]), 0.0];
    camera.update(&ctx.queue);

    let body_positions = body_mesh.positions.clone();
    let body_faces = body_mesh.faces.clone();

    let state = Rc::new(RefCell::new(BodyFitAppState {
        ctx, cloth, body_cloth, ground_cloth, light, camera, sim,
        params: PARAMS.with(|p| p.clone()),
        canvas: canvas.clone(),
        overlay, overlay_w, overlay_h,
        keys: [false; 8],
        mode: Mode::Setup,
        pinned: HashSet::new(),
        selected: HashSet::new(),
        selected_snapshot: HashMap::new(),
        marquee: None,
        body_positions, body_faces, body_obstacles,
    }));
    apply_mode(&mut state.borrow_mut());
    BODY_FIT_APP_STATE.with(|a| *a.borrow_mut() = Some(state.clone()));

    install_body_fit_handlers(state.clone(), &canvas, &window)?;
    install_handlers(state.clone(), &canvas, &window)?;

    let mut overlay = FpsOverlay::new(&window);
    let state_inner = state.clone();
    run_raf(&window, move || {
        let mut s = state_inner.borrow_mut();
        let BodyFitAppState { sim, cloth, body_cloth, ground_cloth, ctx, light, camera, params, keys, mode, .. } = &mut *s;

        apply_camera_keys(camera, keys, ctx);
        match mode {
            Mode::Setup => sim.relax_seams(SETUP_SEAM_REST, SETUP_SEAM_ALPHA, SETUP_FABRIC_ALPHA, SETUP_SEAM_ITERS),
            Mode::Simulating => sim.step(&params.borrow()),
        }
        cloth.sync_from_sim(&sim.q, ctx);

        if let Ok((frame, view)) = ctx.begin_frame() {
            light.clear_shadow(ctx);
            cloth.render_shadow(ctx, light);
            body_cloth.render_shadow(ctx, light);
            ground_cloth.render_shadow(ctx, light);
            cloth.render(ctx, &view, light, camera);
            ground_cloth.render_over(ctx, &view, light, camera);
            body_cloth.render_over(ctx, &view, light, camera);
            frame.present();
        }
        overlay.tick();
    })
}

/// Marquee-select + arrow-key-nudge handlers for Setup mode. Registered
/// *before* the generic `install_handlers` (mouse listeners on `canvas`,
/// keyboard on `window`) so `stop_immediate_propagation` here reliably
/// blocks the generic single-vertex-drag / camera-pan handlers on the same
/// target for the same event, without needing to change `input.rs`'s
/// shared, mode-agnostic `PickHost` machinery.
fn install_body_fit_handlers(
    state: Rc<RefCell<BodyFitAppState>>,
    canvas: &HtmlCanvasElement,
    window: &web_sys::Window,
) -> Result<(), JsValue> {
    let s = state.clone();
    let cb = Closure::<dyn FnMut(MouseEvent)>::wrap(Box::new(move |e: MouseEvent| {
        let mut h = s.borrow_mut();
        if h.mode != Mode::Setup { return; }
        let (nx, ny) = ndc_from_mouse(&e, h.canvas());
        h.marquee = Some(Marquee { start: (nx, ny), end: (nx, ny), additive: e.shift_key(), subtractive: e.alt_key() });
        h.draw_marquee_overlay();
        e.stop_immediate_propagation();
    }));
    canvas.add_event_listener_with_callback("mousedown", cb.as_ref().unchecked_ref())?;
    cb.forget();

    let s = state.clone();
    let cb = Closure::<dyn FnMut(MouseEvent)>::wrap(Box::new(move |e: MouseEvent| {
        let mut h = s.borrow_mut();
        if h.mode != Mode::Setup || h.marquee.is_none() { return; }
        let (nx, ny) = ndc_from_mouse(&e, h.canvas());
        if let Some(m) = &mut h.marquee { m.end = (nx, ny); }
        h.draw_marquee_overlay();
        e.stop_immediate_propagation();
    }));
    canvas.add_event_listener_with_callback("mousemove", cb.as_ref().unchecked_ref())?;
    cb.forget();

    let s = state.clone();
    let cb = Closure::<dyn FnMut(MouseEvent)>::wrap(Box::new(move |e: MouseEvent| {
        let mut h = s.borrow_mut();
        if h.mode != Mode::Setup { return; }
        if h.marquee.is_some() {
            h.finalize_marquee();
            e.stop_immediate_propagation();
        }
    }));
    canvas.add_event_listener_with_callback("mouseup", cb.as_ref().unchecked_ref())?;
    cb.forget();

    let s = state.clone();
    let cb = Closure::<dyn FnMut(KeyboardEvent)>::wrap(Box::new(move |e: KeyboardEvent| {
        let mut h = s.borrow_mut();
        if h.mode != Mode::Setup || h.selected.is_empty() { return; }
        let step = if e.shift_key() { NUDGE_STEP_FAST } else { NUDGE_STEP };
        let right = h.camera.right();
        let up = cross3(right, h.camera.forward());
        let delta = match e.key().as_str() {
            "ArrowLeft"  => [-right[0] * step, -right[1] * step, -right[2] * step],
            "ArrowRight" => [ right[0] * step,  right[1] * step,  right[2] * step],
            "ArrowUp"    => [ up[0] * step,     up[1] * step,     up[2] * step],
            "ArrowDown"  => [-up[0] * step,    -up[1] * step,    -up[2] * step],
            _ => return,
        };
        e.prevent_default();
        e.stop_immediate_propagation();
        h.nudge_selected(delta);
    }));
    window.add_event_listener_with_callback("keydown", cb.as_ref().unchecked_ref())?;
    cb.forget();

    Ok(())
}

/// Update garment vertex positions for one contiguous range (typically one
/// panel) in place -- no topology change, called while the user drags a
/// panel-placement or global-resize slider. Leaves every other vertex (in
/// particular anything the continuously-running setup sim has already
/// settled elsewhere) untouched.
#[wasm_bindgen]
pub fn reposition_garment(payload_json: &str) -> Result<(), JsValue> {
    let payload: RepositionRange = serde_json::from_str(payload_json)
        .map_err(|e| JsValue::from_str(&format!("invalid reposition JSON: {e}")))?;
    with_state(|s| {
        let n = s.sim.q.nrows().saturating_sub(payload.start).min(payload.positions.len());
        for k in 0..n {
            let i = payload.start + k;
            let p = payload.positions[k];
            for c in 0..3 {
                s.sim.q[(i, c)] = p[c];
                s.sim.q_prev[(i, c)] = p[c];
                s.sim.q_pred[(i, c)] = p[c];
                s.sim.q_rest[(i, c)] = p[c];
            }
        }
        let BodyFitAppState { sim, cloth, ctx, .. } = s;
        cloth.sync_from_sim(&sim.q, ctx);
    });
    Ok(())
}

/// Toggle between Setup (continuous no-gravity/no-collision sim, marquee
/// select + pin) and Simulating (real physics, single-vertex drag). Entering
/// Simulating releases every pin.
#[wasm_bindgen]
pub fn set_body_fit_running(running: bool) {
    with_state(|s| {
        if running {
            s.sim.release_all_pins();
            s.pinned.clear();
            s.selected.clear();
            s.selected_snapshot.clear();
            s.mode = Mode::Simulating;
        } else {
            s.mode = Mode::Setup;
        }
        apply_mode(s);
        s.recolor();
    });
}

#[wasm_bindgen]
pub fn body_fit_pin_count() -> usize {
    BODY_FIT_APP_STATE.with(|a| a.borrow().as_ref().map(|s| s.borrow().pinned.len()).unwrap_or(0))
}

#[wasm_bindgen]
pub fn body_fit_selected_count() -> usize {
    BODY_FIT_APP_STATE.with(|a| a.borrow().as_ref().map(|s| s.borrow().selected.len()).unwrap_or(0))
}

/// Commit the current selection as permanent pins (same as pressing Enter).
#[wasm_bindgen]
pub fn pin_selected() {
    with_state(|s| s.pin_selection());
}

/// Cancel the current selection, reverting any arrow-key nudge (same as
/// pressing Escape).
#[wasm_bindgen]
pub fn cancel_selection() {
    with_state(|s| s.cancel_selection());
}

/// Clear all pins without changing mode.
#[wasm_bindgen]
pub fn clear_body_fit_pins() {
    with_state(|s| {
        let idxs: Vec<usize> = s.pinned.iter().copied().collect();
        s.sim.set_pinned(&idxs, false);
        s.pinned.clear();
        s.recolor();
    });
}
