# wasm-cloth-sim in wgpudl

Run `git submodule update --init` and `python3 -m http.server 8000` from this directory.
Open [localhost:8000](http://localhost:8000) in a WebGPU browser.

Edit [cloth.gpu](cloth.gpu) and [shaders/](shaders/), then reload.
See the [language guide](https://github.com/txst54/wgpudl/blob/e3071255924740d988c1833aa6f26994cb2b1570/LANGUAGE.md) and [comparison tests](https://github.com/txst54/wgpudl/tree/e3071255924740d988c1833aa6f26994cb2b1570/tests/parity).
The original implementation remains on [master](https://github.com/txst54/wasm-cloth-sim/tree/master).
