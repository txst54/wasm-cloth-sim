# wasm-cloth-sim in wgpudl

Run `git submodule update --init` and `python3 -m http.server 8000` from this directory.
Open [localhost:8000](http://localhost:8000) in a WebGPU browser.

Start with [cloth.gpu](cloth.gpu) and follow its imports. Edit a module and reload.

This port covers the particle demo. Drag the cloth to pin a point, move with WASD and reset with R. Explore [physics](physics.gpu), [input](controls.gpu) and [shadows and lighting](lighting.gpu).

See the [language guide](https://github.com/txst54/wgpudl/blob/a43fbf4168cc53ac3cf919ce1e9334c284600365/LANGUAGE.md) and [comparison tests](https://github.com/txst54/wgpudl/tree/a43fbf4168cc53ac3cf919ce1e9334c284600365/tests/parity).
The original implementation remains on [master](https://github.com/txst54/wasm-cloth-sim/tree/master).
