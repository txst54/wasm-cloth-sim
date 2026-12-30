# Cloth & Paper Simulation

Cloth, origami and garments simulated with XPBD on the GPU, in the browser. The
simulations and the renderers are written in [wgpudl](https://github.com/txst54/wgpudl).
You can play around with them on my website at https://cloth.clintwang.com.

![A folded Miura-ori](docs/images/miura.jpg)

| | |
|---|---|
| ![A folded waterbomb tessellation](docs/images/waterbomb.jpg) | ![A cube that flies through a hanging cloth](docs/images/cloth.jpg) |
| ![Particle cloth on a ball](docs/images/particle.jpg) | ![Cloth on a head](docs/images/head.jpg) |

Rendered in the browser with ReSTIR GI.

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
| `/automaton` | Mechanisms from text, see [docs/automaton.md](docs/automaton.md) |

The menu does not list `/paper_wireframe`, `/garment_designer`, `/body_fit` and
`/automaton`; open them by their address.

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
site/              everything that is served, as it is
  *.gpu            one script per page; wgpudl wants them above what they import
  paper/ …         the HTML of each page, and its JavaScript if it needs any
  sim/             solvers: body (XPBD particles), crease, fold and contact (origami), garment, automaton
  render/          white box, sky and sun, BVH, rasterizer, ReSTIR GI
  ui/              the panel next to the canvas
  recording/       videos: the panel, the recorder, the encoder and the MP4 file
  assets/          crease patterns, baked models, examples
  lib/             submodules: wgpudl and gpukit
models/            the models that tools/bake.py turns into site/assets/models
tools/             server, build, tests, baking
tests/             scripts that check the solvers
docs/              the automaton language, the write-up, screenshots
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

### Extra Credit (CES)
I Jeffery Xu, on my honor, have completed the CES evaluation for this class
I Clint Wang, on my honor, have completed the CES evaluation for this class
CJW4592, JJX97
