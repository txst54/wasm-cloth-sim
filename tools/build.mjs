// Collect what the site needs in dist/. There is nothing to compile: the
// browser loads the .gpu scripts and wgpudl as they are.
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs'

if (!existsSync('wgpudl/dist/wgpudl.js') || !existsSync('gpukit/gpu')) {
  console.error('The submodules are missing. Run: git submodule update --init')
  process.exit(1)
}
rmSync('dist', { recursive: true, force: true })
mkdirSync('dist')
const files = readdirSync('.').filter(f => /\.(gpu|css|svg)$|^(ui|record|mp4|automaton|body_fit|garment_designer)\.js$|^(index\.html|sphere\.png)$/.test(f))
const pages = readdirSync('.').filter(f => existsSync(`${f}/index.html`) && !['dist', 'wgpudl', 'gpukit'].includes(f))
for (const f of [...files, ...pages, 'sim', 'render', 'wgpudl/dist', 'gpukit/gpu']) cpSync(f, `dist/${f}`, { recursive: true })
// The models are only the source of head.json and body.json.
cpSync('assets', 'dist/assets', { recursive: true, filter: f => !f.endsWith('.obj') })
console.log(`dist: ${pages.length + 1} pages`)
