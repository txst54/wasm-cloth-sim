// The controls around a simulation. Everything that is simulated or drawn is in
// the .gpu scripts; this file turns their parameters into a panel and passes
// files and commands on to them.
import '../lib/wgpudl/dist/wgpudl.js'

const ROOT = new URL('..', import.meta.url).pathname
// The other pages (garment designer, body fit, automaton) work, but are not listed.
const PAGES = [
  ['', 'cloth'], ['paper/', 'paper'], ['particle/', 'particle cloth'],
  ['particle_paper/', 'particle paper'], ['head/', 'cloth on head'],
]

export const host = document.querySelector('gpu-app')
export function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props)
  e.append(...children)
  return e
}
export const button = (textContent, onclick, more = {}) => el('button', { textContent, onclick, ...more })
export const section = (name, open = true) => el('details', { open }, el('summary', { textContent: name }))

// ── Talking to the script ────────────────────────────────────────────────────

let commands = 0
const app = () => host.app
// Errors in a script end the simulation. Show them like wgpudl does.
function guard(f) {
  if (!app()) return
  try { return f(app()) } catch (e) { host.fail(e) }
}
export const set = (name, value) => guard(a => a.set(name, +value))
export const press = (key) => guard(a => { a.key(key, true); a.key(key, false) })
export const values = () => Object.fromEntries(JSON.parse(app().params()).map(p => [p.name, p.value]))
/** Hand a file to the script. It reads it when `param` changes. */
export function give(name, data, param = 'upload') {
  guard(a => { a.file(name, data instanceof Uint8Array ? data : new TextEncoder().encode(data)); a.set(param, ++commands) })
}
/** Send a command. Returns what the script answers: it prints lines
 * "@name value". `text` is everything that it printed. */
export function send(op, more = {}) {
  let text = ''
  guard(a => {
    collect(a.logs())
    a.file('command.json', new TextEncoder().encode(JSON.stringify({ op, ...more })))
    a.set('command', ++commands)
    text = a.logs()
  })
  const answer = { text }
  for (const line of text.split('\n')) {
    const [, name, value] = /^@(\w+) ?(.*)$/.exec(line) ?? []
    if (name) answer[name] = value
  }
  return answer
}
function collect(text) { if (text) console.log(text) }

// ── Panels ───────────────────────────────────────────────────────────────────

export const controls = el('div', { id: 'controls', className: 'panel' })

function navigation() {
  const here = location.pathname.replace(/index\.html$/, '')
  const nav = el('nav', { id: 'nav', className: 'panel' }, el('h2', { textContent: 'simulations' }))
  for (const [path, label] of PAGES) nav.append(el('a', { href: ROOT + path, textContent: label, className: here.replace(/\/?$/, '/') === ROOT + path ? 'here' : '' }))
  document.body.append(nav)
}

const stepOf = ({ min, max, value }, label) =>
  /1e-x|weight|\bg\b/.test(label) ? .05 : [min, max, value].every(Number.isInteger) && max - min >= 5 ? 1 : 10 ** Math.floor(Math.log10((max - min) / 60))
const shown = v => String(+(+v).toPrecision(4))

// A label like "Fold: angle" puts a parameter in the section Fold. Parameters
// without a label are for commands and stay hidden.
const OPEN = ['Light', 'Pattern', 'Fold', 'Cloth']

function parameters() {
  const sections = new Map(), update = []
  for (const p of JSON.parse(app().params())) {
    const [, group, label] = /^(\w[\w ]*): (.*)$/.exec(p.label ?? '') ?? []
    if (!group) continue
    if (!sections.has(group)) { sections.set(group, section(group, OPEN.includes(group))); controls.append(sections.get(group)) }
    const row = el('label', { className: 'row' }, el('span', { textContent: label }))
    if (p.options) {
      const input = el('select', { onchange: () => { set(p.name, input.selectedIndex); input.blur() } }, ...p.options.map(o => new Option(o.replaceAll('_', ' '))))
      update.push([p.name, v => input.selectedIndex = p.options.indexOf(v)])
      row.append(input)
    } else if (typeof p.value === 'boolean') {
      const input = el('input', { type: 'checkbox', onchange: () => { set(p.name, input.checked); input.blur() } })
      update.push([p.name, v => input.checked = !!v])
      row.append(input)
    } else {
      const step = stepOf(p, label), value = el('output')
      const input = el('input', { type: 'range', min: p.min, max: p.max, step })
      // Rebuilding a mesh takes time: wait until the slider is let go.
      const slow = label === 'resolution'
      input.oninput = () => { value.textContent = shown(input.value); if (!slow) set(p.name, input.value) }
      input.onchange = () => { if (slow) set(p.name, input.value); input.blur() }
      input.dataset.name = p.name
      update.push([p.name, v => { if (document.activeElement !== input) { input.value = v; value.textContent = shown(v) } }])
      row.append(value, input)
    }
    sections.get(group).append(row)
  }
  const refresh = () => {
    if (!app()) return
    const now = values()
    for (const [name, f] of update) f(now[name])
  }
  refresh()
  setInterval(refresh, 400)
  return sections
}

/** Starts the simulation over, like the key r. */
export const resetButton = () => button('reset (r)', () => press('r'))
/** A slider that is not a parameter of the script. */
export function slider(label, min, max, step, value, use) {
  const output = el('output', { textContent: shown(value) })
  const input = el('input', { type: 'range', min, max, step, value, onchange: () => input.blur() })
  input.oninput = () => { output.textContent = shown(input.value); use(+input.value) }
  return el('label', { className: 'row' }, el('span', { textContent: label }), output, input)
}
/** A file input that calls `use` with the name and the bytes of the file. */
export function picker(label, accept, use) {
  const input = el('input', { type: 'file', accept })
  input.onchange = async () => {
    const file = input.files[0]
    if (file) await use(file.name, new Uint8Array(await file.arrayBuffer()))
    input.value = ''
  }
  return el('label', {}, el('span', { textContent: label }), input)
}
export function save(name, text, type) {
  const a = el('a', { href: URL.createObjectURL(new Blob([text], { type })), download: name })
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

// ── Start ────────────────────────────────────────────────────────────────────

const loading = el('div', { id: 'loading', textContent: 'Preparing the simulation…' })
document.body.append(loading)
if (!('bare' in document.body.dataset)) navigation()
if (!navigator.gpu) {
  loading.className = 'failed'
  loading.textContent = 'This page needs WebGPU, which this browser does not offer. Try a recent version of Chrome, Edge or Safari.'
}
new MutationObserver(() => { if (host.querySelector('.error')) loading.remove() }).observe(host, { childList: true })

/** Runs `then` with the sections of the panel once the simulation is ready. */
export function start(title, then) {
  const begin = () => {
    loading.remove()
    if (title) {
      controls.append(el('h1', { textContent: title }))
      document.body.append(controls)
    }
    then?.(title ? parameters() : null)
  }
  if (host.app) begin()
  else host.addEventListener('ready', begin, { once: true })
}
