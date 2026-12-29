# The automaton language

The [automaton page](index.html) reads this format. [`sim/automaton.gpu`](../sim/automaton.gpu) implements it.

## File format

Plain text, one declaration per line, `#` comments, blank lines ignored:

```text
unit mm
layer 0 "frame"
layer 1 "gears"
layer 2 "connectors"

gear crank teeth=12 module=4 at=0,0 layer=1 input bore=3 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55
gear idler teeth=24 module=4 mesh=crank angle=0 layer=1 bore=3 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55

pin wristpin on=crank radius=16 angle=0 layer=1

rod pump from=wristpin len=40 axis=40,0,1,0 layer=2 width=10 head_len=20

group pump members=pump,pump_head

frame plate rect=120,80 at=0,-40 layer=0 slots=wristpin,pump
```

- `gear <id> teeth=N module=F addendum=F dedendum=F tip_width=F root_width=F (at=x,y | mesh=<id> angle=deg) [layer=N] [input] [bore=F] [phase=deg]`
  -- pitch radius is `teeth*module/2`. `mesh=<id> angle=deg` places this
  gear tangent to an already-defined gear at the given angle (in degrees,
  0 = +x, counter-clockwise) from that gear's center, so you never have to
  compute a center distance by hand. Exactly one gear in the file must
  carry the `input` flag -- that's the one the UI spins. Tooth *phase*
  (where a tooth sits at rest) is auto-computed along each gear's one
  meshing link back toward the input, so teeth interleave correctly
  instead of clashing; `phase=deg` overrides that for one gear (useful if
  it has more than one meshing neighbor -- only one relationship can be
  auto-aligned, same as the ratio-conflict case below).

  `addendum`, `dedendum`, `tip_width`, `root_width` are all **required**
  (no implicit defaults) -- they control the tooth shape directly enough,
  and interact with interference closely enough, that guessing on your
  behalf does more harm than good; a reasonable starting point that
  clears for most tooth-count combinations is `addendum=module`,
  `dedendum=1.25*module`, `tip_width=0.18`, `root_width=0.55` (both
  widths are fractions of one angular tooth-step), then tune from there
  if `compile` reports a tooth-interference warning (see below).
  `addendum` is tooth height above the pitch circle, `dedendum` is gap
  depth below it, `tip_width` is how much of one tooth-step the flat tip
  occupies, `root_width` is how much it occupies at the base (must be >=
  `tip_width`, since a tooth tapers outward from base to tip).
- `pin <id> on=<gear_id> radius=F [angle=deg] [layer=N]` -- a crank pin
  rigidly attached to a gear's rotating frame, `angle` measured in that
  gear's own local frame. Rendered as a hole punched into the gear's own
  cut outline (a pin is a dowel through the gear, not a separate part).
- `rod <id> from=<pin_id> len=F axis=x,y,dx,dy [width=F] [layer=N] [head_len=F] [head_width=F] [head_layer=N] [hole_at=F]`
  -- a rigid bar of length `len` from the pin to a point constrained to
  the line through `(x,y)` with direction `(dx,dy)` (closed-form
  crank-slider solve). On its own this produces one part, `<id>`: a bar
  with a pivot hole at each end. Add `head_len=` to additionally grow the
  constrained end into a separate, wider block part `<id>_head` (length
  `head_len` along the axis, thickness `head_width` default = `width`,
  its own pivot hole `hole_at` from the block's near end, default
  centered) -- optionally in its own `head_layer=` (default: same as
  `layer=`). There's no separate "head" declaration kind; a head is just
  an optional extension of a rod's axis-constrained end.
- `group <name> members=<id>,<id>,...` -- purely organizational: labels a
  set of existing part ids together (e.g. a rod + its `_head`). No effect
  on kinematics or rendering.
- `frame <id> rect=w,h at=x,y [layer=N] [slots=<pin_rod_or_gear_id>,...]`
  -- a static (non-moving) plate. `slots=` auto-cuts a hole/channel for
  each named pin's, rod's, or gear's swept (or fixed) motion (see below)
  rather than making you draw a polygon by hand.
- `layer <idx> "<name>"` / `unit <mm|cm|in>` -- cosmetic metadata.

## Constraint slots (`frame ... slots=`)

A `pin` always sweeps a full circle around its gear's center (gears spin
continuously), so its channel is an annulus (ring) from `radius - hole_r`
to `radius + hole_r`. A `rod`'s axis-constrained end sweeps a *bounded*
segment of its axis (computed by sampling the crank-slider solve over one
full rotation of the driving gear), so its channel is a straight slot
spanning that range *plus* `hole_r` at each end (the dowel's own radius
reaches past the bare center-point sweep at the extremes), width
`2 * hole_r`. A `gear`'s own axle doesn't move (only the gear spins
around it), so referencing a gear cuts a plain static hole at its center,
sized to that gear's `bore=` (which must be set). All three reuse the
exact same `hole_r`/`bore` already used for that dowel's hole elsewhere,
so the slot always matches the real physical dowel. Note: a full-circle
pin slot necessarily leaves the material inside its inner radius
disconnected from the rest of that frame piece -- an unavoidable
consequence of a static plate admitting a fully rotating dowel, not a
bug; that island is typically captured by the gear's own axle/bushing
stack rather than needing to stay attached here.

## Known simplifications

- Gear teeth are a simplified trapezoidal addendum/dedendum profile, not
  a true involute curve -- plenty for a laser-cut kinetic-art piece, not
  meant for precision-machined gear trains. Because it's not a true
  involute, correct ratio/phase alone doesn't guarantee clearance through
  a full rotation; `compile` separately samples each meshing pair's solid
  profiles across one engagement cycle and warns if they'd overlap --
  tune `tip_width`/`dedendum`/`module` to resolve it.
- Gear meshing is detected purely by tangency (`|center_i - center_j| ~=
  r_i + r_j`); rotation ratio *and* tooth phase are both propagated by a
  single BFS from the input gear along a spanning tree, so a redundant
  tangency edge that would close a loop is ignored for kinematics/phase
  (only the first-found path counts) -- `compile` still reports it as a
  ratio-conflict warning when it's inconsistent, which it usually is.
- Only crank-slider rods are supported (one end on a fixed axis), not
  general four-bar linkages with floating joints -- that needs an
  iterative numeric solver instead of closed-form trig and was cut from
  v1 scope.
- The crank-slider quadratic has two roots; we always take the `+`
  (farther-along-the-axis) one. If a rod's motion looks inverted, flip
  the sign of its `axis=` direction.
