# wasm-cloth-sim in wgpudl

Run `git submodule update --init` and `python3 -m http.server 8000` from this directory.
Open [localhost:8000](http://localhost:8000) in a WebGPU browser.

Start with [cloth.gpu](cloth.gpu) and follow its imports. Edit a module and reload.

This port covers the particle demo. Drag the cloth to pin a point, move with WASD and reset with R. Explore [physics](physics.gpu), [input](controls.gpu) and [shadows and lighting](lighting.gpu).

[Physics](physics.gpu) names each pair of particle indices and rest length a `Constraint`. The solver accepts `Constraint[]`. [Lighting](lighting.gpu) uses `Color` for the RGB vectors returned by the lighting functions.

See the [language guide](https://github.com/txst54/wgpudl/blob/f98f31abdda6ea95c69953195992aa14ec77c907/LANGUAGE.md) and [comparison tests](https://github.com/txst54/wgpudl/tree/f98f31abdda6ea95c69953195992aa14ec77c907/tests/parity).
The original implementation remains on [master](https://github.com/txst54/wasm-cloth-sim/tree/master).
