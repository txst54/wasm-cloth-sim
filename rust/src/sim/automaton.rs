//! 2D mechanism ("automaton") planner: a hand-typed text DSL -> gear-train +
//! crank-slider kinematics -> per-frame part poses, and a laser-cuttable SVG
//! export. No persistent sim state and no rendering here -- like
//! [`crate::sim::garment`], this is a pure pipeline: `parse` -> `compile` ->
//! `pose`/`export_svg`, all taking/returning plain data so the WASM bindings
//! in `arch::wasm::harness::automaton` can be stateless JSON-in/JSON-out
//! functions driven entirely from JS.
//!
//! ## File format
//!
//! Plain text, one declaration per line, `#` comments, blank lines ignored:
//!
//! ```text
//! unit mm
//! layer 0 "frame"
//! layer 1 "gears"
//! layer 2 "connectors"
//!
//! gear crank teeth=12 module=4 at=0,0 layer=1 input bore=3 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
//! gear idler teeth=24 module=4 mesh=crank angle=0 layer=1 bore=3 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
//!
//! pin wristpin on=crank radius=16 angle=0 layer=1
//!
//! rod pump from=wristpin len=40 axis=40,0,1,0 layer=2 width=10 head_len=20
//!
//! group pump members=pump,pump_head
//!
//! frame plate rect=120,80 at=0,-40 layer=0 slots=wristpin,pump
//! ```
//!
//! - `gear <id> teeth=N module=F addendum=F dedendum=F tip_width=F root_width=F (at=x,y | mesh=<id> angle=deg) [layer=N] [input] [bore=F] [phase=deg]`
//!   -- pitch radius is `teeth*module/2`. `mesh=<id> angle=deg` places this
//!   gear tangent to an already-defined gear at the given angle (in degrees,
//!   0 = +x, counter-clockwise) from that gear's center, so you never have to
//!   compute a center distance by hand. Exactly one gear in the file must
//!   carry the `input` flag -- that's the one the UI spins. Tooth *phase*
//!   (where a tooth sits at rest) is auto-computed along each gear's one
//!   meshing link back toward the input, so teeth interleave correctly
//!   instead of clashing; `phase=deg` overrides that for one gear (useful if
//!   it has more than one meshing neighbor -- only one relationship can be
//!   auto-aligned, same as the ratio-conflict case below).
//!
//!   `addendum`, `dedendum`, `tip_width`, `root_width` are all **required**
//!   (no implicit defaults) -- they control the tooth shape directly enough,
//!   and interact with interference closely enough, that guessing on your
//!   behalf does more harm than good; a reasonable starting point that
//!   clears for most tooth-count combinations is `addendum=module`,
//!   `dedendum=1.25*module`, `tip_width=0.18`, `root_width=0.55` (both
//!   widths are fractions of one angular tooth-step), then tune from there
//!   if `compile` reports a tooth-interference warning (see below).
//!   `addendum` is tooth height above the pitch circle, `dedendum` is gap
//!   depth below it, `tip_width` is how much of one tooth-step the flat tip
//!   occupies, `root_width` is how much it occupies at the base (must be >=
//!   `tip_width`, since a tooth tapers outward from base to tip).
//! - `pin <id> on=<gear_id> radius=F [angle=deg] [layer=N]` -- a crank pin
//!   rigidly attached to a gear's rotating frame, `angle` measured in that
//!   gear's own local frame. Rendered as a hole punched into the gear's own
//!   cut outline (a pin is a dowel through the gear, not a separate part).
//! - `rod <id> from=<pin_id> len=F axis=x,y,dx,dy [width=F] [layer=N] [head_len=F] [head_width=F] [head_layer=N] [hole_at=F]`
//!   -- a rigid bar of length `len` from the pin to a point constrained to
//!   the line through `(x,y)` with direction `(dx,dy)` (closed-form
//!   crank-slider solve). On its own this produces one part, `<id>`: a bar
//!   with a pivot hole at each end. Add `head_len=` to additionally grow the
//!   constrained end into a separate, wider block part `<id>_head` (length
//!   `head_len` along the axis, thickness `head_width` default = `width`,
//!   its own pivot hole `hole_at` from the block's near end, default
//!   centered) -- optionally in its own `head_layer=` (default: same as
//!   `layer=`). There's no separate "head" declaration kind; a head is just
//!   an optional extension of a rod's axis-constrained end.
//! - `group <name> members=<id>,<id>,...` -- purely organizational: labels a
//!   set of existing part ids together (e.g. a rod + its `_head`). No effect
//!   on kinematics or rendering.
//! - `frame <id> rect=w,h at=x,y [layer=N] [slots=<pin_rod_or_gear_id>,...]`
//!   -- a static (non-moving) plate. `slots=` auto-cuts a hole/channel for
//!   each named pin's, rod's, or gear's swept (or fixed) motion (see below)
//!   rather than making you draw a polygon by hand.
//! - `layer <idx> "<name>"` / `unit <mm|cm|in>` -- cosmetic metadata.
//!
//! ## Constraint slots (`frame ... slots=`)
//!
//! A `pin` always sweeps a full circle around its gear's center (gears spin
//! continuously), so its channel is an annulus (ring) from `radius - hole_r`
//! to `radius + hole_r`. A `rod`'s axis-constrained end sweeps a *bounded*
//! segment of its axis (computed by sampling the crank-slider solve over one
//! full rotation of the driving gear), so its channel is a straight slot
//! spanning that range *plus* `hole_r` at each end (the dowel's own radius
//! reaches past the bare center-point sweep at the extremes), width
//! `2 * hole_r`. A `gear`'s own axle doesn't move (only the gear spins
//! around it), so referencing a gear cuts a plain static hole at its center,
//! sized to that gear's `bore=` (which must be set). All three reuse the
//! exact same `hole_r`/`bore` already used for that dowel's hole elsewhere,
//! so the slot always matches the real physical dowel. Note: a full-circle
//! pin slot necessarily leaves the material inside its inner radius
//! disconnected from the rest of that frame piece -- an unavoidable
//! consequence of a static plate admitting a fully rotating dowel, not a
//! bug; that island is typically captured by the gear's own axle/bushing
//! stack rather than needing to stay attached here.
//!
//! ## Known simplifications (deliberate, see the planning discussion)
//!
//! - Gear teeth are a simplified trapezoidal addendum/dedendum profile, not
//!   a true involute curve -- plenty for a laser-cut kinetic-art piece, not
//!   meant for precision-machined gear trains. Because it's not a true
//!   involute, correct ratio/phase alone doesn't guarantee clearance through
//!   a full rotation; `compile` separately samples each meshing pair's solid
//!   profiles across one engagement cycle and warns if they'd overlap --
//!   tune `tip_width`/`dedendum`/`module` to resolve it.
//! - Gear meshing is detected purely by tangency (`|center_i - center_j| ~=
//!   r_i + r_j`); rotation ratio *and* tooth phase are both propagated by a
//!   single BFS from the input gear along a spanning tree, so a redundant
//!   tangency edge that would close a loop is ignored for kinematics/phase
//!   (only the first-found path counts) -- `compile` still reports it as a
//!   ratio-conflict warning when it's inconsistent, which it usually is.
//! - Only crank-slider rods are supported (one end on a fixed axis), not
//!   general four-bar linkages with floating joints -- that needs an
//!   iterative numeric solver instead of closed-form trig and was cut from
//!   v1 scope.
//! - The crank-slider quadratic has two roots; we always take the `+`
//!   (farther-along-the-axis) one. If a rod's motion looks inverted, flip
//!   the sign of its `axis=` direction.

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

// ── Spec types (output of `parse`) ────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerMeta {
    pub index: i32,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GearDef {
    pub id: String,
    pub teeth: u32,
    pub module: f64,
    pub center: [f64; 2],
    pub layer: i32,
    pub input: bool,
    pub bore: f64,
    /// Manual override for tooth phase (degrees, mounting orientation at
    /// rest), taking precedence over the auto-computed meshing alignment.
    /// `None` means auto-compute (see `compile`'s phase pass). Unlike the
    /// tooth-shape fields below, this one *does* have a sensible default
    /// (the auto-computed alignment), so it stays optional.
    pub phase_deg: Option<f64>,
    /// Tooth height above the pitch circle. Required -- no implicit default.
    pub addendum: f64,
    /// Tooth depth below the pitch circle. Required -- no implicit default.
    pub dedendum: f64,
    /// Fraction of one angular tooth-step occupied by the tip. Required.
    pub tip_width: f64,
    /// Fraction of one angular tooth-step occupied at the root. Required.
    pub root_width: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinDef {
    pub id: String,
    pub gear: String,
    pub radius: f64,
    pub angle_deg: f64,
    pub layer: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RodDef {
    pub id: String,
    pub from: String,
    pub len: f64,
    pub axis_point: [f64; 2],
    pub axis_dir: [f64; 2],
    pub layer: i32,
    pub width: f64,
    pub head_len: Option<f64>,
    pub head_width: Option<f64>,
    pub head_layer: Option<i32>,
    pub hole_at: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameDef {
    pub id: String,
    pub w: f64,
    pub h: f64,
    pub center: [f64; 2],
    pub layer: i32,
    /// Pin or rod ids whose swept motion should be auto-cut as a constraint
    /// channel in this frame (see module docs).
    pub slots: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupDef {
    pub name: String,
    pub members: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutomatonSpec {
    pub unit: String,
    pub layers: Vec<LayerMeta>,
    pub gears: Vec<GearDef>,
    pub pins: Vec<PinDef>,
    pub rods: Vec<RodDef>,
    pub frames: Vec<FrameDef>,
    pub groups: Vec<GroupDef>,
}

// ── Compiled types (output of `compile`) ──────────────────────────────────────

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PartKind {
    Gear,
    Rod,
    Head,
    Frame,
}

/// A laser-cuttable flat part in its own local frame (center = origin,
/// angle 0 = +x). `loops[0]` is the outer boundary; any further loops are
/// holes (even-odd fill rule).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Part {
    pub id: String,
    pub kind: PartKind,
    pub layer: i32,
    pub loops: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompiledGear {
    center: [f64; 2],
    ratio: f64,
    part_idx: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompiledPin {
    gear_idx: usize,
    radius: f64,
    angle0_deg: f64,
    /// Radius of the hole punched into the parent gear for this pin -- also
    /// used for the matching hole on any rod that attaches here, so the two
    /// always fit the same physical dowel.
    hole_r: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompiledRod {
    pin_idx: usize,
    rod_len: f64,
    axis_point: [f64; 2],
    axis_dir: [f64; 2],
    rod_part_idx: usize,
    head_part_idx: Option<usize>,
    /// Pivot radius at the axis-constrained end -- shared by the rod's own
    /// end hole, the head block's hole (if any), and `slots=` sizing.
    hole_r: f64,
    /// Range the axis-constrained end's signed position `s` sweeps over one
    /// full rotation of the driving gear -- used by `slots=`.
    s_min: f64,
    s_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompiledFrame {
    center: [f64; 2],
    part_idx: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAutomaton {
    pub parts: Vec<Part>,
    pub layers: Vec<LayerMeta>,
    pub warnings: Vec<String>,
    pub groups: Vec<GroupDef>,
    gears: Vec<CompiledGear>,
    pins: Vec<CompiledPin>,
    rods: Vec<CompiledRod>,
    frames: Vec<CompiledFrame>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartPose {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub rot: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseResult {
    pub parts: Vec<PartPose>,
    pub warnings: Vec<String>,
}

// ── Parsing ────────────────────────────────────────────────────────────────────

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_kv(tokens: &[&str]) -> (HashMap<String, String>, Vec<String>) {
    let mut kv = HashMap::new();
    let mut flags = Vec::new();
    for t in tokens {
        if let Some(eq) = t.find('=') {
            kv.insert(t[..eq].to_string(), t[eq + 1..].to_string());
        } else {
            flags.push(t.to_string());
        }
    }
    (kv, flags)
}

fn req_f64(kv: &HashMap<String, String>, key: &str, ctx: &str, line_no: usize) -> Result<f64, String> {
    let v = kv.get(key).ok_or_else(|| format!("line {line_no}: {ctx} missing required `{key}=`"))?;
    v.parse().map_err(|_| format!("line {line_no}: {ctx} has invalid `{key}={v}`"))
}

fn opt_f64(kv: &HashMap<String, String>, key: &str, default: f64, ctx: &str, line_no: usize) -> Result<f64, String> {
    match kv.get(key) {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| format!("line {line_no}: {ctx} has invalid `{key}={v}`")),
    }
}

fn opt_i32(kv: &HashMap<String, String>, key: &str, default: i32, ctx: &str, line_no: usize) -> Result<i32, String> {
    match kv.get(key) {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| format!("line {line_no}: {ctx} has invalid `{key}={v}`")),
    }
}

fn opt_f64_none(kv: &HashMap<String, String>, key: &str, ctx: &str, line_no: usize) -> Result<Option<f64>, String> {
    match kv.get(key) {
        None => Ok(None),
        Some(v) => v.parse().map(Some).map_err(|_| format!("line {line_no}: {ctx} has invalid `{key}={v}`")),
    }
}

fn opt_i32_none(kv: &HashMap<String, String>, key: &str, ctx: &str, line_no: usize) -> Result<Option<i32>, String> {
    match kv.get(key) {
        None => Ok(None),
        Some(v) => v.parse().map(Some).map_err(|_| format!("line {line_no}: {ctx} has invalid `{key}={v}`")),
    }
}

fn parse_point(s: &str, ctx: &str, line_no: usize) -> Result<[f64; 2], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 2 {
        return Err(format!("line {line_no}: {ctx} expected `x,y`, got `{s}`"));
    }
    let x = parts[0].trim().parse().map_err(|_| format!("line {line_no}: {ctx} bad number in `{s}`"))?;
    let y = parts[1].trim().parse().map_err(|_| format!("line {line_no}: {ctx} bad number in `{s}`"))?;
    Ok([x, y])
}

fn parse_axis(s: &str, ctx: &str, line_no: usize) -> Result<([f64; 2], [f64; 2]), String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("line {line_no}: {ctx} expected `x,y,dx,dy`, got `{s}`"));
    }
    let mut nums = [0.0; 4];
    for (i, p) in parts.iter().enumerate() {
        nums[i] = p.trim().parse().map_err(|_| format!("line {line_no}: {ctx} bad number in `{s}`"))?;
    }
    Ok(([nums[0], nums[1]], [nums[2], nums[3]]))
}

fn parse_id_list(s: &str) -> Vec<String> {
    s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
}

/// Parse a `.auto` DSL file into an [`AutomatonSpec`]. Gear `mesh=` placement
/// is resolved inline (the referenced gear must appear earlier in the file).
pub fn parse(text: &str) -> Result<AutomatonSpec, String> {
    let mut unit = "mm".to_string();
    let mut layers: Vec<LayerMeta> = Vec::new();
    let mut gears: Vec<GearDef> = Vec::new();
    let mut gear_idx: HashMap<String, usize> = HashMap::new();
    let mut pins: Vec<PinDef> = Vec::new();
    let mut pin_ids: HashSet<String> = HashSet::new();
    let mut rods: Vec<RodDef> = Vec::new();
    let mut rod_ids: HashSet<String> = HashSet::new();
    let mut frames: Vec<FrameDef> = Vec::new();
    let mut groups: Vec<GroupDef> = Vec::new();
    let mut used_part_ids: HashSet<String> = HashSet::new();

    for (raw_line_no, raw_line) in text.lines().enumerate() {
        let line_no = raw_line_no + 1;
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if line == "layer" || line.starts_with("layer ") {
            let mut it = line.splitn(3, char::is_whitespace);
            it.next();
            let idx_str = it.next().ok_or_else(|| format!("line {line_no}: `layer` needs an index and a quoted name"))?;
            let idx: i32 = idx_str.trim().parse().map_err(|_| format!("line {line_no}: bad layer index `{idx_str}`"))?;
            let rest = it.next().unwrap_or("").trim();
            let name = rest.trim_matches('"').to_string();
            layers.push(LayerMeta { index: idx, name });
            continue;
        }

        let mut tokens = line.split_whitespace();
        let kw = tokens.next().unwrap();

        match kw {
            "unit" => {
                let u = tokens.next().ok_or_else(|| format!("line {line_no}: `unit` needs a value"))?;
                if !["mm", "cm", "in"].contains(&u) {
                    return Err(format!("line {line_no}: unknown unit `{u}` (expected mm, cm, or in)"));
                }
                unit = u.to_string();
            }

            "gear" => {
                let id = tokens.next().ok_or_else(|| format!("line {line_no}: `gear` needs an id"))?.to_string();
                if !used_part_ids.insert(id.clone()) {
                    return Err(format!("line {line_no}: duplicate part id `{id}`"));
                }
                let rest: Vec<&str> = tokens.collect();
                let (kv, flags) = parse_kv(&rest);
                let ctx = format!("gear `{id}`");

                let teeth: u32 = kv.get("teeth").ok_or_else(|| format!("line {line_no}: {ctx} missing required `teeth=`"))?
                    .parse().map_err(|_| format!("line {line_no}: {ctx} has invalid `teeth=`"))?;
                if teeth < 3 {
                    return Err(format!("line {line_no}: {ctx} needs `teeth` >= 3"));
                }
                let module = req_f64(&kv, "module", &ctx, line_no)?;
                let layer = opt_i32(&kv, "layer", 0, &ctx, line_no)?;
                let bore = opt_f64(&kv, "bore", 0.0, &ctx, line_no)?;
                let input = flags.iter().any(|f| f == "input");
                let phase_deg = opt_f64_none(&kv, "phase", &ctx, line_no)?;
                // No implicit defaults for tooth shape -- see module docs:
                // these interact with interference closely enough that
                // guessing on your behalf does more harm than good.
                let addendum = req_f64(&kv, "addendum", &ctx, line_no)?;
                let dedendum = req_f64(&kv, "dedendum", &ctx, line_no)?;
                let tip_width = req_f64(&kv, "tip_width", &ctx, line_no)?;
                let root_width = req_f64(&kv, "root_width", &ctx, line_no)?;
                if root_width < tip_width {
                    return Err(format!("line {line_no}: {ctx} needs `root_width` ({root_width}) >= `tip_width` ({tip_width})"));
                }

                let center = if let Some(at) = kv.get("at") {
                    parse_point(at, &ctx, line_no)?
                } else if let Some(mesh_id) = kv.get("mesh") {
                    let angle_deg = req_f64(&kv, "angle", &ctx, line_no)?;
                    let &other_i = gear_idx.get(mesh_id.as_str())
                        .ok_or_else(|| format!("line {line_no}: {ctx} meshes with unknown/not-yet-defined gear `{mesh_id}` (it must appear earlier in the file)"))?;
                    let other = &gears[other_i];
                    let r_self = teeth as f64 * module / 2.0;
                    let r_other = other.teeth as f64 * other.module / 2.0;
                    let dist = r_self + r_other;
                    let a = angle_deg.to_radians();
                    [other.center[0] + dist * a.cos(), other.center[1] + dist * a.sin()]
                } else {
                    return Err(format!("line {line_no}: {ctx} needs either `at=x,y` or `mesh=<id> angle=deg`"));
                };

                gear_idx.insert(id.clone(), gears.len());
                gears.push(GearDef { id, teeth, module, center, layer, input, bore, phase_deg, addendum, dedendum, tip_width, root_width });
            }

            "pin" => {
                let id = tokens.next().ok_or_else(|| format!("line {line_no}: `pin` needs an id"))?.to_string();
                if pin_ids.contains(&id) {
                    return Err(format!("line {line_no}: duplicate pin id `{id}`"));
                }
                let rest: Vec<&str> = tokens.collect();
                let (kv, _flags) = parse_kv(&rest);
                let ctx = format!("pin `{id}`");

                let on = kv.get("on").ok_or_else(|| format!("line {line_no}: {ctx} missing required `on=`"))?.clone();
                let &gi = gear_idx.get(on.as_str())
                    .ok_or_else(|| format!("line {line_no}: {ctx} references unknown gear `{on}`"))?;
                let radius = req_f64(&kv, "radius", &ctx, line_no)?;
                let angle_deg = opt_f64(&kv, "angle", 0.0, &ctx, line_no)?;
                let layer = opt_i32(&kv, "layer", gears[gi].layer, &ctx, line_no)?;

                pin_ids.insert(id.clone());
                pins.push(PinDef { id, gear: on, radius, angle_deg, layer });
            }

            "rod" => {
                let id = tokens.next().ok_or_else(|| format!("line {line_no}: `rod` needs an id"))?.to_string();
                if !used_part_ids.insert(id.clone()) {
                    return Err(format!("line {line_no}: duplicate part id `{id}`"));
                }
                let rest: Vec<&str> = tokens.collect();
                let (kv, _flags) = parse_kv(&rest);
                let ctx = format!("rod `{id}`");

                let from = kv.get("from").ok_or_else(|| format!("line {line_no}: {ctx} missing required `from=`"))?.clone();
                if !pin_ids.contains(&from) {
                    return Err(format!("line {line_no}: {ctx} references unknown pin `{from}`"));
                }
                let len = req_f64(&kv, "len", &ctx, line_no)?;
                let axis_str = kv.get("axis").ok_or_else(|| format!("line {line_no}: {ctx} missing required `axis=x,y,dx,dy`"))?;
                let (axis_point, axis_dir) = parse_axis(axis_str, &ctx, line_no)?;
                let layer = opt_i32(&kv, "layer", 0, &ctx, line_no)?;
                let width = opt_f64(&kv, "width", 6.0, &ctx, line_no)?;
                let head_len = opt_f64_none(&kv, "head_len", &ctx, line_no)?;
                let head_width = opt_f64_none(&kv, "head_width", &ctx, line_no)?;
                let head_layer = opt_i32_none(&kv, "head_layer", &ctx, line_no)?;
                let hole_at = opt_f64_none(&kv, "hole_at", &ctx, line_no)?;

                if head_len.is_some() {
                    let head_id = format!("{id}_head");
                    if !used_part_ids.insert(head_id.clone()) {
                        return Err(format!("line {line_no}: duplicate part id `{head_id}` (from rod `{id}`'s head)"));
                    }
                }

                rod_ids.insert(id.clone());
                rods.push(RodDef { id, from, len, axis_point, axis_dir, layer, width, head_len, head_width, head_layer, hole_at });
            }

            "group" => {
                let name = tokens.next().ok_or_else(|| format!("line {line_no}: `group` needs a name"))?.to_string();
                let rest: Vec<&str> = tokens.collect();
                let (kv, _flags) = parse_kv(&rest);
                let ctx = format!("group `{name}`");

                let members_str = kv.get("members").ok_or_else(|| format!("line {line_no}: {ctx} missing required `members=`"))?;
                let members = parse_id_list(members_str);
                if members.is_empty() {
                    return Err(format!("line {line_no}: {ctx} needs at least one member in `members=`"));
                }
                for m in &members {
                    if !used_part_ids.contains(m) {
                        return Err(format!("line {line_no}: {ctx} references unknown part `{m}` (it must be declared earlier in the file)"));
                    }
                }
                groups.push(GroupDef { name, members });
            }

            "frame" => {
                let id = tokens.next().ok_or_else(|| format!("line {line_no}: `frame` needs an id"))?.to_string();
                if !used_part_ids.insert(id.clone()) {
                    return Err(format!("line {line_no}: duplicate part id `{id}`"));
                }
                let rest: Vec<&str> = tokens.collect();
                let (kv, _flags) = parse_kv(&rest);
                let ctx = format!("frame `{id}`");

                let rect_str = kv.get("rect").ok_or_else(|| format!("line {line_no}: {ctx} missing required `rect=w,h`"))?;
                let [w, h] = parse_point(rect_str, &ctx, line_no)?;
                let at_str = kv.get("at").ok_or_else(|| format!("line {line_no}: {ctx} missing required `at=x,y`"))?;
                let center = parse_point(at_str, &ctx, line_no)?;
                let layer = opt_i32(&kv, "layer", 0, &ctx, line_no)?;
                let slots = match kv.get("slots") {
                    None => Vec::new(),
                    Some(s) => parse_id_list(s),
                };
                for s in &slots {
                    if pin_ids.contains(s) || rod_ids.contains(s) {
                        continue;
                    }
                    if let Some(&gi) = gear_idx.get(s.as_str()) {
                        if gears[gi].bore <= 0.0 {
                            return Err(format!("line {line_no}: {ctx} slot `{s}` needs gear `{s}` to have `bore=` set (its axle hole size)"));
                        }
                        continue;
                    }
                    return Err(format!("line {line_no}: {ctx} references unknown pin, rod, or gear `{s}` in `slots=`"));
                }

                frames.push(FrameDef { id, w, h, center, layer, slots });
            }

            other => return Err(format!("line {line_no}: unknown declaration `{other}` (expected gear, pin, rod, frame, group, layer, or unit)")),
        }
    }

    Ok(AutomatonSpec { unit, layers, gears, pins, rods, frames, groups })
}

// ── Local-frame outline generators ────────────────────────────────────────────

fn point_at(r: f64, a: f64) -> [f64; 2] {
    [r * a.cos(), r * a.sin()]
}

/// Simplified trapezoidal-tooth gear outline (not a true involute profile --
/// see module docs). Local frame, center at origin. `phase` (radians) shifts
/// every tooth center by a constant angle -- this is how two meshing gears
/// get their teeth to interleave instead of clash; see `compile`'s phase
/// pass for how it's chosen. `tip_width`/`root_width` are fractions of one
/// angular tooth-step.
fn gear_outline(teeth: u32, phase: f64, addendum_r: f64, dedendum_r: f64, tip_width: f64, root_width: f64) -> Vec<[f64; 2]> {
    let step = TAU / teeth as f64;
    let tip_half = step * tip_width * 0.5;
    let root_half = step * root_width * 0.5;
    let mut pts = Vec::with_capacity(teeth as usize * 4);
    for i in 0..teeth {
        let c = phase + i as f64 * step;
        pts.push(point_at(dedendum_r, c - root_half));
        pts.push(point_at(addendum_r, c - tip_half));
        pts.push(point_at(addendum_r, c + tip_half));
        pts.push(point_at(dedendum_r, c + root_half));
    }
    pts
}

fn transform_loop(loop_pts: &[[f64; 2]], center: [f64; 2], rot: f64) -> Vec<[f64; 2]> {
    let (c, s) = (rot.cos(), rot.sin());
    loop_pts.iter().map(|&[x, y]| [center[0] + x * c - y * s, center[1] + x * s + y * c]).collect()
}

/// Standard ray-casting point-in-polygon test. Used by the interference
/// diagnostic to check whether one gear's tooth actually pokes into the
/// other's solid body -- a real 2D containment check, not just a radius
/// comparison along the line of centers (which misses tooth *corners*
/// clashing slightly off that line, the most common real case).
fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if (yi > p[1]) != (yj > p[1]) {
            let x_cross = (xj - xi) * (p[1] - yi) / (yj - yi) + xi;
            if p[0] < x_cross {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn circle_loop(center: [f64; 2], radius: f64, segments: usize) -> Vec<[f64; 2]> {
    (0..segments)
        .map(|i| {
            let a = TAU * i as f64 / segments as f64;
            [center[0] + radius * a.cos(), center[1] + radius * a.sin()]
        })
        .collect()
}

fn rect_loop(w: f64, h: f64) -> Vec<[f64; 2]> {
    let (hw, hh) = (w * 0.5, h * 0.5);
    vec![[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
}

/// An axis-aligned-in-its-own-frame rectangle already rotated by a unit
/// direction vector `dir` (`dir = (cos, sin)` of the desired angle) and
/// translated to `center` -- i.e. built directly in world coordinates. Used
/// for `slots=`'s oblong channel, which must align with an arbitrary `axis=`
/// direction, not just local +x.
fn oriented_rect_loop(center: [f64; 2], length: f64, width: f64, dir: [f64; 2]) -> Vec<[f64; 2]> {
    let (hx, hy) = (length * 0.5, width * 0.5);
    let local = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]];
    local.iter().map(|&[x, y]| [center[0] + x * dir[0] - y * dir[1], center[1] + x * dir[1] + y * dir[0]]).collect()
}

fn pivot_hole_radius(width: f64) -> f64 {
    (width * 0.25).clamp(0.6, 2.5)
}

/// Connecting-rod outline, local +x axis. The two pivot holes are placed
/// EXACTLY `pivot_span` apart (matching the rigid pin-to-axis distance the
/// kinematic solve enforces), so once posed they land exactly on the pin and
/// the axis-constrained point -- not inset from them. The rod's material
/// extends a bit beyond each hole (`overhang`) purely for structural margin;
/// only the *holes* need to be exactly on-pivot, not the material edge.
/// `pin_hole_r` must match the hole radius punched into the driving gear for
/// the same pin (see `CompiledPin::hole_r`); `far_hole_r` must match the
/// head block's own hole, if any (see `CompiledRod::hole_r`).
fn rod_loops(pivot_span: f64, width: f64, pin_hole_r: f64, far_hole_r: f64) -> Vec<Vec<[f64; 2]>> {
    let overhang = (width * 0.6).max(pin_hole_r.max(far_hole_r) + 1.0);
    let total_len = pivot_span + 2.0 * overhang;
    let outer = rect_loop(total_len, width);
    vec![
        outer,
        circle_loop([-pivot_span * 0.5, 0.0], pin_hole_r, 16),
        circle_loop([pivot_span * 0.5, 0.0], far_hole_r, 16),
    ]
}

/// Head-block outline: local origin = the pivot hole (NOT the block's
/// geometric center) -- posing the resulting part at the solved axis-point
/// world position directly aligns the hole there, regardless of where
/// within the block (`hole_at`, measured from the block's near/inner end)
/// the hole sits. Oriented along local +x (the travel axis). `hole_r` must
/// match the rod's own far-end hole (same physical dowel).
fn head_loops(len: f64, width: f64, hole_at: f64, hole_r: f64) -> Vec<Vec<[f64; 2]>> {
    let (near, far) = (-hole_at, len - hole_at);
    let hw = width * 0.5;
    let outer = vec![[near, -hw], [far, -hw], [far, hw], [near, hw]];
    vec![outer, circle_loop([0.0, 0.0], hole_r, 16)]
}

// ── Crank-slider solve (shared by `compile`'s sweep sampling and `pose`) ──────

fn pin_world_pos(gear_center: [f64; 2], gear_ratio: f64, pin_radius: f64, pin_angle0_deg: f64, input_angle: f64) -> [f64; 2] {
    let a = gear_ratio * input_angle + pin_angle0_deg.to_radians();
    [gear_center[0] + pin_radius * a.cos(), gear_center[1] + pin_radius * a.sin()]
}

/// Solve the axis-constrained point's signed position `s` along
/// `axis_point + s*axis_dir` such that it's exactly `rod_len` from
/// `pin_pos`. Returns `(s, feasible)`; when infeasible (the rod is too short
/// to reach the axis from here), `s` is clamped to the closest approach.
fn solve_slider_s(pin_pos: [f64; 2], rod_len: f64, axis_point: [f64; 2], axis_dir: [f64; 2]) -> (f64, bool) {
    let v = [pin_pos[0] - axis_point[0], pin_pos[1] - axis_point[1]];
    let v_par = v[0] * axis_dir[0] + v[1] * axis_dir[1];
    let v_perp_sq = (v[0] * v[0] + v[1] * v[1] - v_par * v_par).max(0.0);
    let rod2 = rod_len * rod_len;
    if v_perp_sq > rod2 {
        (v_par, false)
    } else {
        (v_par + (rod2 - v_perp_sq).sqrt(), true)
    }
}

/// Sample `s(t)` over one full rotation of the driving gear (`t` = input
/// angle) and return its `(min, max)` -- the range a rod's axis-constrained
/// end actually sweeps, used both to size `slots=`'s channel and (not here,
/// but by the same shape) to lay out the SVG export.
fn sample_s_range(gear_center: [f64; 2], gear_ratio: f64, pin_radius: f64, pin_angle0_deg: f64, rod_len: f64, axis_point: [f64; 2], axis_dir: [f64; 2]) -> (f64, f64) {
    const SAMPLES: usize = 360;
    let period = TAU / gear_ratio.abs().max(1e-9);
    let mut s_min = f64::INFINITY;
    let mut s_max = f64::NEG_INFINITY;
    for i in 0..SAMPLES {
        let t = period * i as f64 / SAMPLES as f64;
        let pin_pos = pin_world_pos(gear_center, gear_ratio, pin_radius, pin_angle0_deg, t);
        let (s, _) = solve_slider_s(pin_pos, rod_len, axis_point, axis_dir);
        s_min = s_min.min(s);
        s_max = s_max.max(s);
    }
    (s_min, s_max)
}

fn loop_bbox(loops: &[Vec<[f64; 2]>]) -> ([f64; 2], [f64; 2]) {
    let mut lo = [f64::INFINITY, f64::INFINITY];
    let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for lp in loops {
        for &[x, y] in lp {
            lo[0] = lo[0].min(x);
            lo[1] = lo[1].min(y);
            hi[0] = hi[0].max(x);
            hi[1] = hi[1].max(y);
        }
    }
    (lo, hi)
}

// ── Compile: spec -> kinematics + static part outlines ────────────────────────

/// Compile an [`AutomatonSpec`] into a [`CompiledAutomaton`]: resolves the
/// gear-mesh graph, rotation ratios, and tooth phase; precomputes every
/// part's static local-frame outline (so per-frame [`pose`] only has to move
/// things, never regenerate geometry); and runs a battery of mechanical
/// sanity diagnostics (reported as `warnings`, not hard failures, so even a
/// flawed file still renders something to look at).
pub fn compile(spec: &AutomatonSpec) -> Result<CompiledAutomaton, String> {
    let input_positions: Vec<usize> = spec.gears.iter().enumerate().filter(|(_, g)| g.input).map(|(i, _)| i).collect();
    if input_positions.len() != 1 {
        return Err(format!(
            "expected exactly one gear marked `input`, found {}",
            input_positions.len()
        ));
    }
    let input_idx = input_positions[0];

    let n = spec.gears.len();
    let mut warnings = Vec::new();
    let pitch_r: Vec<f64> = spec.gears.iter().map(|g| g.teeth as f64 * g.module / 2.0).collect();

    // Effective (post-default/override) tooth geometry per gear, needed by
    // both the outline builder and the interference diagnostic below.
    let mut add_r = vec![0.0; n];
    let mut ded_r = vec![0.0; n];
    let mut tip_w = vec![0.0; n];
    let mut root_w = vec![0.0; n];
    for (i, g) in spec.gears.iter().enumerate() {
        add_r[i] = pitch_r[i] + g.addendum;
        ded_r[i] = (pitch_r[i] - g.dedendum).max(pitch_r[i] * 0.5);
        tip_w[i] = g.tip_width.clamp(0.02, 0.98);
        root_w[i] = g.root_width.clamp(0.02, 0.98);
        if root_w[i] < tip_w[i] {
            return Err(format!("gear `{}`: effective root_width ({:.3}) must be >= tip_width ({:.3})", g.id, root_w[i], tip_w[i]));
        }
    }

    // ── Diagnostics pass 1: geometry -- which gear pairs actually touch, and
    // does that touching make mechanical sense (same module, no interference)?
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut mesh_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = spec.gears[i].center[0] - spec.gears[j].center[0];
            let dy = spec.gears[i].center[1] - spec.gears[j].center[1];
            let d = (dx * dx + dy * dy).sqrt();
            let sum_r = pitch_r[i] + pitch_r[j];
            let tol = sum_r * 0.03 + 0.1;
            if (d - sum_r).abs() <= tol {
                adj[i].push(j);
                adj[j].push(i);
                mesh_pairs.push((i, j));
                if (spec.gears[i].module - spec.gears[j].module).abs() > 1e-6 {
                    warnings.push(format!(
                        "gear `{}` and gear `{}` are tangent but have different modules ({} vs {}) -- their teeth are different sizes and won't actually mesh",
                        spec.gears[i].id, spec.gears[j].id, spec.gears[i].module, spec.gears[j].module
                    ));
                }
            } else if d < sum_r - tol {
                warnings.push(format!(
                    "gear `{}` and gear `{}` overlap by {:.2}mm (their pitch circles interfere) -- they will collide, not mesh",
                    spec.gears[i].id, spec.gears[j].id, sum_r - d
                ));
            }
        }
    }

    // ── Diagnostics pass 2: propagate rotation ratio AND tooth phase from the
    // input gear by BFS over the mesh graph (first path found wins), same as
    // a compiler assigning values via a spanning tree. Phase is each gear's
    // tooth-pattern rest orientation (radians); the input gear's is 0 (or its
    // `phase=` override) as an arbitrary reference, and every other gear's is
    // solved, along its one tree edge, so its teeth interleave with its
    // parent's at the contact point instead of clashing. (A gear's own
    // `phase=` always wins over the auto-solved value.)
    let gear_phase_override = |i: usize| spec.gears[i].phase_deg.map(f64::to_radians);

    let mut ratio = vec![0.0f64; n];
    let mut phase = vec![0.0f64; n];
    let mut visited = vec![false; n];
    ratio[input_idx] = 1.0;
    phase[input_idx] = gear_phase_override(input_idx).unwrap_or(0.0);
    visited[input_idx] = true;
    let mut queue = VecDeque::new();
    queue.push_back(input_idx);
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if visited[v] {
                continue;
            }
            visited[v] = true;
            ratio[v] = -ratio[u] * (spec.gears[u].teeth as f64 / spec.gears[v].teeth as f64);

            phase[v] = gear_phase_override(v).unwrap_or_else(|| {
                let theta_uv = (spec.gears[v].center[1] - spec.gears[u].center[1])
                    .atan2(spec.gears[v].center[0] - spec.gears[u].center[0]);
                let theta_vu = theta_uv + PI;
                let step_u = TAU / spec.gears[u].teeth as f64;
                let step_v = TAU / spec.gears[v].teeth as f64;
                // How far (in units of one tooth step, [0,1)) u's pattern is
                // past its nearest tooth center at the contact angle --
                // 0 = a tooth points straight at v, 0.5 = a gap does.
                let rel_u = (theta_uv - phase[u]) / step_u;
                let frac_u = rel_u - rel_u.floor();
                // v needs the complementary feature (tooth where u has a
                // gap, or vice versa) at the contact angle as seen from v.
                let frac_v_target = (frac_u + 0.5).rem_euclid(1.0);
                theta_vu - step_v * frac_v_target
            });

            queue.push_back(v);
        }
    }

    for i in 0..n {
        if !visited[i] {
            warnings.push(format!(
                "gear `{}` isn't mechanically linked to the input gear by tooth tangency; it will stay fixed",
                spec.gears[i].id
            ));
        }
    }

    // ── Diagnostics pass 3: "does the train actually close?" Every mesh edge
    // not on the BFS spanning tree is a redundant constraint -- if gear train
    // branches rejoin (e.g. an idler loop), the ratio each branch implies for
    // the shared gear must agree, or the real mechanism would bind rather
    // than spin freely. Check every tangent pair's implied ratio against what
    // the train actually assigned; tree edges always pass trivially (the
    // implied ratio is derived from the same algebraic relation that
    // assigned it), so this only flags genuine redundant-edge conflicts.
    let mut ratio_conflict: HashSet<(usize, usize)> = HashSet::new();
    for &(i, j) in &mesh_pairs {
        if !visited[i] || !visited[j] {
            continue;
        }
        let implied_j = -ratio[i] * (spec.gears[i].teeth as f64 / spec.gears[j].teeth as f64);
        if (implied_j - ratio[j]).abs() > 1e-6 {
            ratio_conflict.insert((i, j));
            warnings.push(format!(
                "gear `{}` and gear `{}` mesh, but the train's rotation ratio disagrees between them (via `{}` it should be {:.4}x, but the train assigns `{}` {:.4}x) -- this mechanism is over-constrained and would bind rather than spin freely",
                spec.gears[i].id, spec.gears[j].id, spec.gears[i].id, implied_j, spec.gears[j].id, ratio[j]
            ));
        }
    }

    // ── Diagnostics pass 4: do the simplified trapezoidal teeth actually
    // clear each other through a full engagement cycle, not just at rest?
    // Unlike a true involute profile, ours has no guaranteed clearance, and
    // the most common real collision is a tooth *corner* clipping the other
    // gear slightly off the line of centers -- so this does an actual 2D
    // containment check (is any vertex of one gear's rotated outline inside
    // the other's?), swept across one shared engagement period, not just a
    // radius comparison along a single ray. (Pairs already flagged as a
    // ratio conflict are skipped -- that mechanism doesn't spin at all, so a
    // collision report would just be noise.)
    let local_outline: Vec<Vec<[f64; 2]>> = (0..n)
        .map(|i| gear_outline(spec.gears[i].teeth, phase[i], add_r[i], ded_r[i], tip_w[i], root_w[i]))
        .collect();
    for &(i, j) in &mesh_pairs {
        if !visited[i] || !visited[j] || ratio_conflict.contains(&(i, j)) {
            continue;
        }
        let period = (TAU / spec.gears[i].teeth as f64) / ratio[i].abs().max(1e-9);

        const SAMPLES: usize = 72;
        let mut hit_t: Option<f64> = None;
        'sweep: for s in 0..SAMPLES {
            let t = period * s as f64 / SAMPLES as f64;
            let world_i = transform_loop(&local_outline[i], spec.gears[i].center, ratio[i] * t);
            let world_j = transform_loop(&local_outline[j], spec.gears[j].center, ratio[j] * t);
            for &p in &world_i {
                if point_in_polygon(p, &world_j) {
                    hit_t = Some(t);
                    break 'sweep;
                }
            }
            for &p in &world_j {
                if point_in_polygon(p, &world_i) {
                    hit_t = Some(t);
                    break 'sweep;
                }
            }
        }
        if let Some(t) = hit_t {
            warnings.push(format!(
                "gear `{}` and gear `{}` mesh, but their simplified teeth physically collide during rotation (first seen near input angle {:.0}deg) -- try reducing `addendum`/`tip_width` or narrowing `root_width` on one gear, or increasing `module`",
                spec.gears[i].id, spec.gears[j].id, t.to_degrees()
            ));
        }
    }

    let mut parts: Vec<Part> = Vec::new();
    let mut gears_out: Vec<CompiledGear> = Vec::with_capacity(n);
    for (i, g) in spec.gears.iter().enumerate() {
        let part_idx = parts.len();
        let mut loops = vec![gear_outline(g.teeth, phase[i], add_r[i], ded_r[i], tip_w[i], root_w[i])];
        if g.bore > 0.0 {
            loops.push(circle_loop([0.0, 0.0], g.bore / 2.0, 28));
        }
        parts.push(Part { id: g.id.clone(), kind: PartKind::Gear, layer: g.layer, loops });
        gears_out.push(CompiledGear { center: g.center, ratio: ratio[i], part_idx });
    }

    let gear_id_to_idx: HashMap<&str, usize> = spec.gears.iter().enumerate().map(|(i, g)| (g.id.as_str(), i)).collect();
    let mut pins_out: Vec<CompiledPin> = Vec::with_capacity(spec.pins.len());
    for p in &spec.pins {
        let gi = *gear_id_to_idx.get(p.gear.as_str())
            .ok_or_else(|| format!("pin `{}` references unknown gear `{}`", p.id, p.gear))?;
        let hole_r = (spec.gears[gi].module * 0.5).clamp(0.6, 1.5);
        let local = [p.radius * p.angle_deg.to_radians().cos(), p.radius * p.angle_deg.to_radians().sin()];
        parts[gears_out[gi].part_idx].loops.push(circle_loop(local, hole_r, 16));
        pins_out.push(CompiledPin { gear_idx: gi, radius: p.radius, angle0_deg: p.angle_deg, hole_r });
    }

    let pin_id_to_idx: HashMap<&str, usize> = spec.pins.iter().enumerate().map(|(i, p)| (p.id.as_str(), i)).collect();
    let mut rods_out: Vec<CompiledRod> = Vec::with_capacity(spec.rods.len());
    for rd in &spec.rods {
        let pin_i = *pin_id_to_idx.get(rd.from.as_str())
            .ok_or_else(|| format!("rod `{}` references unknown pin `{}`", rd.id, rd.from))?;
        let dir_len = (rd.axis_dir[0] * rd.axis_dir[0] + rd.axis_dir[1] * rd.axis_dir[1]).sqrt();
        if dir_len < 1e-9 {
            return Err(format!("rod `{}` has a zero-length axis direction", rd.id));
        }
        let axis_dir = [rd.axis_dir[0] / dir_len, rd.axis_dir[1] / dir_len];

        let pin = &pins_out[pin_i];
        let gear = &gears_out[pin.gear_idx];
        let pin_hole_r = pin.hole_r;
        let hole_r = pivot_hole_radius(rd.width);

        let rod_part_idx = parts.len();
        parts.push(Part { id: rd.id.clone(), kind: PartKind::Rod, layer: rd.layer, loops: rod_loops(rd.len, rd.width, pin_hole_r, hole_r) });

        let head_part_idx = rd.head_len.map(|head_len| {
            let head_width = rd.head_width.unwrap_or(rd.width);
            let head_layer = rd.head_layer.unwrap_or(rd.layer);
            let hole_at = rd.hole_at.unwrap_or(head_len * 0.5);
            let idx = parts.len();
            parts.push(Part {
                id: format!("{}_head", rd.id),
                kind: PartKind::Head,
                layer: head_layer,
                loops: head_loops(head_len, head_width, hole_at, hole_r),
            });
            idx
        });

        let (s_min, s_max) = sample_s_range(gear.center, gear.ratio, pin.radius, pin.angle0_deg, rd.len, rd.axis_point, axis_dir);

        rods_out.push(CompiledRod {
            pin_idx: pin_i,
            rod_len: rd.len,
            axis_point: rd.axis_point,
            axis_dir,
            rod_part_idx,
            head_part_idx,
            hole_r,
            s_min,
            s_max,
        });
    }

    let rod_id_to_idx: HashMap<&str, usize> = spec.rods.iter().enumerate().map(|(i, r)| (r.id.as_str(), i)).collect();
    let mut frames_out: Vec<CompiledFrame> = Vec::with_capacity(spec.frames.len());
    for f in &spec.frames {
        let mut loops = vec![rect_loop(f.w, f.h)];
        let (hw, hh) = (f.w * 0.5, f.h * 0.5);

        for slot_ref in &f.slots {
            let (slot_loops, lo, hi): (Vec<Vec<[f64; 2]>>, [f64; 2], [f64; 2]) = if let Some(&pi) = pin_id_to_idx.get(slot_ref.as_str()) {
                let pin = &pins_out[pi];
                let gear = &gears_out[pin.gear_idx];
                let outer_r = pin.radius + pin.hole_r;
                let inner_r = (pin.radius - pin.hole_r).max(0.0);
                let c = [gear.center[0] - f.center[0], gear.center[1] - f.center[1]];
                (
                    vec![circle_loop(c, outer_r, 48), circle_loop(c, inner_r, 48)],
                    [c[0] - outer_r, c[1] - outer_r],
                    [c[0] + outer_r, c[1] + outer_r],
                )
            } else if let Some(&ri) = rod_id_to_idx.get(slot_ref.as_str()) {
                let rod = &rods_out[ri];
                let mid_s = (rod.s_min + rod.s_max) * 0.5;
                let world_c = [rod.axis_point[0] + mid_s * rod.axis_dir[0], rod.axis_point[1] + mid_s * rod.axis_dir[1]];
                let c = [world_c[0] - f.center[0], world_c[1] - f.center[1]];
                // The dowel's own radius extends the channel past the bare
                // center-point sweep at both ends -- at s_min/s_max the
                // *center* is there, but the dowel's edge reaches hole_r
                // further still.
                let length = (rod.s_max - rod.s_min).max(0.0) + 2.0 * rod.hole_r;
                let slot = oriented_rect_loop(c, length, 2.0 * rod.hole_r, rod.axis_dir);
                let (lo, hi) = loop_bbox(&[slot.clone()]);
                (vec![slot], lo, hi)
            } else if let Some(&gi) = gear_id_to_idx.get(slot_ref.as_str()) {
                // A gear's own axle: fixed (the center doesn't move, only the
                // gear rotates around it), so just a plain hole -- sized to
                // match the gear's own bore so the same axle rod fits both.
                let gear = &gears_out[gi];
                let r = spec.gears[gi].bore / 2.0;
                let c = [gear.center[0] - f.center[0], gear.center[1] - f.center[1]];
                (vec![circle_loop(c, r, 28)], [c[0] - r, c[1] - r], [c[0] + r, c[1] + r])
            } else {
                return Err(format!("frame `{}` references unknown pin, rod, or gear `{}` in `slots=`", f.id, slot_ref));
            };

            if lo[0] < -hw || hi[0] > hw || lo[1] < -hh || hi[1] > hh {
                warnings.push(format!(
                    "frame `{}`'s slot for `{}` extends outside the frame's own boundary -- widen `rect=` or reposition the slot",
                    f.id, slot_ref
                ));
            }
            loops.extend(slot_loops);
        }

        let part_idx = parts.len();
        parts.push(Part { id: f.id.clone(), kind: PartKind::Frame, layer: f.layer, loops });
        frames_out.push(CompiledFrame { center: f.center, part_idx });
    }

    Ok(CompiledAutomaton {
        parts,
        layers: spec.layers.clone(),
        warnings,
        groups: spec.groups.clone(),
        gears: gears_out,
        pins: pins_out,
        rods: rods_out,
        frames: frames_out,
    })
}

// ── Pose: compiled + input angle -> per-part world transforms ────────────────

/// Compute every part's world-space pose at a given input-gear angle
/// (radians). Returns a pose for every part in `compiled.parts`, in order,
/// plus any feasibility warnings (e.g. a rod whose axis-constrained end can't
/// reach its axis at this angle -- clamped rather than failing, so a
/// marginal file still renders).
pub fn pose(compiled: &CompiledAutomaton, input_angle: f64) -> PoseResult {
    let mut poses: Vec<Option<PartPose>> = vec![None; compiled.parts.len()];

    for g in &compiled.gears {
        let rot = g.ratio * input_angle;
        poses[g.part_idx] = Some(PartPose { id: compiled.parts[g.part_idx].id.clone(), x: g.center[0], y: g.center[1], rot });
    }
    for f in &compiled.frames {
        poses[f.part_idx] = Some(PartPose { id: compiled.parts[f.part_idx].id.clone(), x: f.center[0], y: f.center[1], rot: 0.0 });
    }

    let mut warnings = compiled.warnings.clone();
    for rd in &compiled.rods {
        let pin = &compiled.pins[rd.pin_idx];
        let gear = &compiled.gears[pin.gear_idx];
        let pin_pos = pin_world_pos(gear.center, gear.ratio, pin.radius, pin.angle0_deg, input_angle);
        let (s, feasible) = solve_slider_s(pin_pos, rd.rod_len, rd.axis_point, rd.axis_dir);
        if !feasible {
            let rod_id = &compiled.parts[rd.rod_part_idx].id;
            warnings.push(format!("rod `{rod_id}`: can't reach its axis at this angle"));
        }
        let far_pos = [rd.axis_point[0] + s * rd.axis_dir[0], rd.axis_point[1] + s * rd.axis_dir[1]];
        let rod_mid = [(pin_pos[0] + far_pos[0]) * 0.5, (pin_pos[1] + far_pos[1]) * 0.5];
        let rod_angle = (far_pos[1] - pin_pos[1]).atan2(far_pos[0] - pin_pos[0]);
        let far_angle = rd.axis_dir[1].atan2(rd.axis_dir[0]);

        poses[rd.rod_part_idx] = Some(PartPose { id: compiled.parts[rd.rod_part_idx].id.clone(), x: rod_mid[0], y: rod_mid[1], rot: rod_angle });
        if let Some(head_idx) = rd.head_part_idx {
            poses[head_idx] = Some(PartPose { id: compiled.parts[head_idx].id.clone(), x: far_pos[0], y: far_pos[1], rot: far_angle });
        }
    }

    let parts = poses.into_iter().map(|p| p.expect("every part is a gear, frame, rod, or head, all covered above")).collect();
    PoseResult { parts, warnings }
}

// ── SVG export ─────────────────────────────────────────────────────────────────

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Render every part as a laser-cuttable path, grouped into one `<g>` per
/// layer. Parts are laid out in their own neutral (angle-zero) local
/// orientation and shelf-packed with a margin between them -- *not* at their
/// true mechanism coordinates, since meshing gears/rods touch or overlap
/// there and would produce ambiguous, uncuttable overlapping lines. What
/// matters for cutting is each part's own outline, not its position on the
/// sheet, so packing them apart is strictly better for this purpose. Units
/// are millimeters via `viewBox`/`width`/`height`.
pub fn export_svg(compiled: &CompiledAutomaton) -> String {
    const PART_MARGIN: f64 = 6.0;
    const LAYER_GAP: f64 = 20.0;
    const SHEET_WIDTH: f64 = 500.0;

    let mut layer_groups: std::collections::BTreeMap<i32, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, p) in compiled.parts.iter().enumerate() {
        layer_groups.entry(p.layer).or_default().push(i);
    }

    let layer_name = |idx: i32| -> String {
        compiled.layers.iter().find(|l| l.index == idx).map(|l| l.name.clone()).unwrap_or_else(|| format!("layer {idx}"))
    };

    let mut body = String::new();
    let mut sheet_w: f64 = 0.0;
    let mut cursor_y = PART_MARGIN;

    for (&layer, idxs) in &layer_groups {
        body.push_str(&format!("  <g data-layer=\"{layer}\" data-name=\"{}\">\n", xml_escape(&layer_name(layer))));

        let mut shelf_x = PART_MARGIN;
        let mut shelf_row_h: f64 = 0.0;

        for &i in idxs {
            let part = &compiled.parts[i];
            let (lo, hi) = loop_bbox(&part.loops);
            let w = (hi[0] - lo[0]).max(0.0);
            let h = (hi[1] - lo[1]).max(0.0);

            if shelf_x > PART_MARGIN && shelf_x + w > SHEET_WIDTH {
                shelf_x = PART_MARGIN;
                cursor_y += shelf_row_h + PART_MARGIN;
                shelf_row_h = 0.0;
            }
            // Offset so this part's own bbox top-left lands at (shelf_x, cursor_y).
            let (ox, oy) = (shelf_x - lo[0], cursor_y - lo[1]);

            let mut d = String::new();
            for lp in &part.loops {
                if lp.is_empty() {
                    continue;
                }
                d.push_str(&format!("M {:.3} {:.3} ", lp[0][0] + ox, lp[0][1] + oy));
                for pt in &lp[1..] {
                    d.push_str(&format!("L {:.3} {:.3} ", pt[0] + ox, pt[1] + oy));
                }
                d.push_str("Z ");
            }
            body.push_str(&format!(
                "    <path id=\"{}\" d=\"{}\" fill=\"none\" stroke=\"black\" stroke-width=\"0.1\" fill-rule=\"evenodd\"/>\n",
                xml_escape(&part.id), d.trim()
            ));

            shelf_x += w + PART_MARGIN;
            shelf_row_h = shelf_row_h.max(h);
            sheet_w = sheet_w.max(shelf_x);
        }

        cursor_y += shelf_row_h + LAYER_GAP;
        body.push_str("  </g>\n");
    }

    let (vw, vh) = (sheet_w.max(10.0), cursor_y.max(10.0));
    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {vw} {vh}\" width=\"{vw}mm\" height=\"{vh}mm\">\n"
    ));
    svg.push_str(&body);
    svg.push_str("</svg>\n");
    svg
}
