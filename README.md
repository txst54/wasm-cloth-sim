# Cloth & Paper Simulation

Cloth, origami and garments simulated with XPBD on the GPU, in the browser. The
simulations and the renderers are written in [wgpudl](https://github.com/txst54/wgpudl).
You can play around with them on my website at https://cloth.clintwang.com.

![image](assets/thumbnail.webp)

## Running

A browser with WebGPU is needed. Nothing has to be compiled.

```bash
git clone --recurse-submodules https://github.com/txst54/wasm-cloth-sim
cd wasm-cloth-sim
npm run dev        # serve the pages
npm run build      # collect the site in dist/
npm install && npx playwright install chromium && npm test
```

In a clone without the submodules, run `git submodule update --init` first.
`npm test` folds every crease pattern to 180°, with and without collision, and opens every page with both
renderers. It draws on the CPU, so it takes several minutes.

## Pages

| Path | Simulation |
|------|------------|
| `/` | A sheet of cloth |
| `/paper` | Origami from a crease pattern (`.cp`) |
| `/paper_wireframe` | The same with creases and measurements |
| `/particle`, `/particle_paper` | Cloth and paper with thickness |
| `/head` | Cloth on a head |
| `/garment_designer`, `/body_fit` | Draw a garment, then sew it onto a figure |
| `/automaton` | Mechanisms from text, see [automaton/README.md](automaton/README.md) |

**Renderer** switches between rasterized sunlight and ReSTIR GI, which path
traces the sun, the sky and the light that surfaces pass on to each other.
ReSTIR GI is slower; lower its resolution if it does not keep up.

## Recording a video

`/paper` and `/particle_paper` can record a sheet that folds from flat to an
angle. Turn the camera until the view is right, open **Record**, choose the angle,
the time and the size (up to 4K at 60 frames per second), and press the button.
The page takes as long as it needs for every picture, so the MP4 is smooth even
if the simulation is not. It uses the renderer that is selected; with ReSTIR GI,
more samples per picture take longer and look cleaner.

A large pattern keeps folding for a while after the angle is reached. **Settle when
folded** gives it up to 60 s for that, and **speed up settling** shortens them in
the video: 30 s at 8× fill 4 s. The simulation takes the same steps at any speed.

## Code

```
*.gpu        one script per page
sim/         solvers: body (XPBD particles), crease, fold and contact (origami), garment, automaton
render/      white box, sky and sun, BVH, rasterizer, ReSTIR GI
ui.js        the panel next to the canvas
record.js    recording of videos, written to a file by mp4.js
tools/       server, build, tests, baking of the models
tests/       scripts that check the solvers
rust/        the earlier Rust version, still used for the native command line
```

### Folding

Each crease is an XPBD hinge on its dihedral angle. Three things keep large
patterns stable up to 180°:

- The angle is followed across ±180°. Taken alone, it jumps from 180° to -180°
  when a facet passes its neighbour, and the hinge then pushes the wrong way.
- The target moves at a limited speed, and one correction covers at most 1 rad.
- Corrections stay bounded for thin triangles, whose gradients grow without limit.

Self-collision keeps facets and creases of the sheet a thin gap apart. It gives
way where it would fight the creases: the gap closes near a crease, a contact can
stop a layer but not throw it, and contacts let go when the sheet opens again.
**Collision firmness** shifts the balance between clean layers and closed creases.

## Native (Headless)

Build the native CLI for headless simulation:

```bash
cd rust
cargo build --release --features native
```

The binary will be at `target/release/native`.

## Native CLI Usage

```
native <command> [options]

Commands:
  cloth [options]              Run cloth simulation
  paper <cp_file> [options]    Run paper simulation with crease pattern
  dump-settings [file]         Dump default settings to JSON file (or stdout)

Options:
  --steps <n>        Number of simulation steps (default: 1000)
  --resolution <n>   Grid resolution for cloth (default: 32)
  --settings <file>  Load simulation parameters from JSON file
```

### Examples

Run a basic cloth simulation:
```bash
./target/release/native cloth --steps 500 --resolution 32
```

Dump default settings to a file, modify, and use:
```bash
./target/release/native dump-settings params.json
# Edit params.json as needed
./target/release/native cloth --settings params.json --steps 1000
```

Run paper simulation with a crease pattern:
```bash
./target/release/native paper patterns/crane.cp --steps 2000
```

## Settings File

The settings JSON file contains all simulation parameters of the native version. Generate a default file with `dump-settings`:

```json
{
  "time_step": 0.01,
  "constraint_iters": 5,
  "gravity_enabled": true,
  "gravity_g": -9.8,
  "pin_enabled": true,
  "pin_weight": 1.0,
  "stretch_enabled": true,
  "stretch_weight": 0.5,
  "bending_enabled": true,
  "bending_weight": 0.5,
  "pulling_enabled": true,
  "pulling_weight": 0.1,
  "pulling_area": 5,
  "self_collision_enabled": true,
  "self_collision_threshold": 0.02,
  "self_collision_recompute_iters": 1,
  "use_distance_constraints": false,
  "damping": 0.0
}
```

### Parameter Reference

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `time_step` | f64 | 0.01 | Simulation time step (seconds) |
| `constraint_iters` | u32 | 5 | PBD constraint solver iterations per step |
| `gravity_enabled` | bool | true | Enable gravity |
| `gravity_g` | f64 | -9.8 | Gravity acceleration (m/s²) |
| `pin_enabled` | bool | true | Enable pinned vertices |
| `pin_weight` | f64 | 1.0 | Pin constraint weight |
| `stretch_enabled` | bool | true | Enable stretch constraints |
| `stretch_weight` | f64 | 0.5 | Stretch constraint weight |
| `bending_enabled` | bool | true | Enable bending constraints |
| `bending_weight` | f64 | 0.5 | Bending constraint weight |
| `pulling_enabled` | bool | true | Enable mouse/touch pulling |
| `pulling_weight` | f64 | 0.1 | Pull constraint weight |
| `pulling_area` | u32 | 5 | Radius of vertices affected by pull |
| `self_collision_enabled` | bool | true | Enable self-collision detection |
| `self_collision_threshold` | f64 | 0.02 | Collision distance threshold |
| `self_collision_recompute_iters` | u16 | 1 | BVH recompute frequency |
| `use_distance_constraints` | bool | false | Use fast distance constraints vs shape matching |
| `damping` | f64 | 0.0 | Velocity damping (0.0 = none, 0.05 = 5% per step) |

### Extra Credit (CES)
I Jeffery Xu, on my honor, have completed the CES evaluation for this class
I Clint Wang, on my honor, have completed the CES evaluation for this class
CJW4592, JJX97
