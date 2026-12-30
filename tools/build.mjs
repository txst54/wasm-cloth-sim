// Copies the site to dist/. There is nothing to compile: the browser loads the
// .gpu scripts and wgpudl as they are.
import { cpSync, existsSync, rmSync } from 'node:fs'

// Of the submodules, the site only uses these folders.
const LIBRARIES = ['lib/wgpudl/dist', 'lib/gpukit/gpu']

if (!LIBRARIES.every(f => existsSync(`site/${f}`))) {
  console.error('The submodules are missing. Run: git submodule update --init')
  process.exit(1)
}
rmSync('dist', { recursive: true, force: true })
cpSync('site', 'dist', { recursive: true, filter: f => !f.replaceAll('\\', '/').startsWith('site/lib') })
for (const f of LIBRARIES) cpSync(`site/${f}`, `dist/${f}`, { recursive: true })
console.log('The site is in dist/')
