// The pattern and the controls of the garment designer. garment_designer.gpu
// draws the pattern, finds what is under the pointer and makes the mesh.
import { start, controls, host, el, button, section, slider, picker, save, send } from '../ui/panel.js'

let panels = []        // { id, boundary: [[x, y], …] }
let seams = []         // { panel_a, chain_a, panel_b, chain_b, stitch_count }
let edge = .08
let hidden = new Set()
let mode = 'idle'      // idle, draw, seam or review
let draft = []         // the panel that is being drawn
let picked = []        // clicked vertices of a new seam: [panel, vertex]
let pending = null     // the new seam, before it is confirmed

const spec = () => ({ panels, seams, target_edge_length: edge })

// The vertices of an outline from one to another, onwards or the other way.
function chain(length, from, to) {
  const all = [from]
  while (all.at(-1) !== to) all.push((all.at(-1) + 1) % length)
  return all
}
const otherWay = (length, run) => chain(length, run.at(-1), run[0]).reverse()

start('Garment designer', () => {
  const hint = el('p'), list = section('Panels and seams')
  const say = text => hint.textContent = text
  const show = (remesh = true) => send('show', { spec: spec(), hidden: [...hidden], draft, picked, pending, remesh })
  const idle = text => {
    mode = 'idle'; draft = []; picked = []; pending = null
    review.hidden = naming.hidden = true
    add.textContent = 'New panel'
    if (text) say(text)
    refresh()
  }

  // ── Panels ──
  const name = el('input', { type: 'text', ariaLabel: 'panel name' })
  const add = button('New panel', () => {
    if (mode !== 'draw') {
      idle('Click to place the corners in order, then finish the panel.')
      mode = 'draw'; add.textContent = 'Cancel panel'; naming.hidden = false
      name.value = `panel${panels.length + 1}`
    } else idle('Cancelled.')
  })
  const naming = el('div', { hidden: true }, el('label', { className: 'row' }, el('span', { textContent: 'name' }), name), button('Finish panel', () => {
    if (draft.length < 3) return say('A panel needs at least 3 corners.')
    panels.push({ id: name.value.trim() || `panel${panels.length + 1}`, boundary: draft })
    idle('Panel added. Draw another one, or add a seam to stitch two edges together.')
  }))

  // ── Seams ──
  const count = el('input', { type: 'number', min: 2, max: 500, ariaLabel: 'stitches' })
  count.style.width = '70px'
  const flip = side => () => {
    const p = `panel_${side}`, c = `chain_${side}`
    pending[c] = otherWay(panels[pending[p]].boundary.length, pending[c])
    show(false)
  }
  const review = el('div', { hidden: true },
    button('Flip side A (blue)', flip('a')), button('Flip side B (pink)', flip('b')),
    el('label', { className: 'row' }, el('span', { textContent: 'stitches' }), count),
    button('Confirm seam', () => {
      if (!(+count.value >= 2)) return say('A seam needs at least 2 stitches.')
      seams.push({ ...pending, stitch_count: Math.round(+count.value) })
      idle('Seam added.')
    }),
    button('Cancel seam', () => idle('Cancelled.')))
  const sew = button('Add seam', () => {
    idle('Click where side A starts and ends, then where side B starts and ends. Use the same panel twice for a tube.')
    mode = 'seam'
  })
  function pick(at) {
    picked.push(at)
    if (picked.length < 4) return
    const [a, b, c, d] = picked
    if (a[0] !== b[0] || c[0] !== d[0]) return idle('Both ends of a side must be on the same panel.')
    if (a[1] === b[1] || c[1] === d[1]) return idle('A side must start and end at different corners.')
    if (a[0] === c[0] && [b[1], a[1]].sort().join() === [c[1], d[1]].sort().join()) return idle('Both sides are the same edge. Hide a panel that covers the one you want.')
    pending = {
      panel_a: a[0], chain_a: chain(panels[a[0]].boundary.length, a[1], b[1]),
      panel_b: c[0], chain_b: chain(panels[c[0]].boundary.length, c[1], d[1]),
    }
    picked = []; mode = 'review'; review.hidden = false
    count.value = Math.max(pending.chain_a.length, pending.chain_b.length)
    say('The arrows show both sides and their direction. Flip one if it takes the wrong way around, then confirm.')
  }

  function refresh() {
    const small = (text, title, onclick) => button(text, onclick, { className: 'small', title, ariaLabel: title })
    list.replaceChildren(list.firstChild, ...panels.map((p, i) => {
      const seen = el('input', { type: 'checkbox', checked: !hidden.has(i), title: 'Show this panel', onchange: () => {
        if (seen.checked) hidden.delete(i); else hidden.add(i)
        show(false)
      } })
      return el('div', { className: 'item' }, el('label', {}, seen, `${p.id} (${p.boundary.length})`), el('span', {},
        small('copy', `Duplicate ${p.id}`, () => {
          let id = `${p.id}_copy`
          for (let n = 2; panels.some(q => q.id === id); n++) id = `${p.id}_copy${n}`
          panels.push({ id, boundary: p.boundary.map(q => [...q]) })
          idle('The copy lies on top of the original. Hide one of them to pick the vertices of the other.')
        }),
        small('✕', `Delete ${p.id}`, () => {
          const shift = k => k > i ? k - 1 : k
          panels.splice(i, 1)
          seams = seams.filter(s => s.panel_a !== i && s.panel_b !== i).map(s => ({ ...s, panel_a: shift(s.panel_a), panel_b: shift(s.panel_b) }))
          hidden = new Set([...hidden].filter(h => h !== i).map(shift))
          idle(`${p.id} deleted.`)
        })))
    }), ...seams.map((s, i) => {
      const side = (p, c) => `${panels[p]?.id} ${c[0]}–${c.at(-1)}`
      return el('div', { className: 'item' }, el('span', { textContent: `${side(s.panel_a, s.chain_a)} ↔ ${side(s.panel_b, s.chain_b)} (${s.stitch_count ?? 'auto'})` }),
        small('✕', `Delete seam ${i + 1}`, () => { seams.splice(i, 1); idle('Seam deleted.') }))
    }))
    show()
  }

  // ── File ──
  const files = section('File')
  files.append(
    button('Try it on (body fit)', () => {
      if (!panels.length) return say('Draw a panel first.')
      sessionStorage.setItem('bodyFitGarmentJson', JSON.stringify(spec()))
      location.href = '../body_fit/'
    }),
    button('Export garment JSON', () => save('garment.json', JSON.stringify(spec(), null, 2), 'application/json')),
    picker('Open a garment', 'application/json,.json', (file, bytes) => {
      try {
        const garment = JSON.parse(new TextDecoder().decode(bytes))
        if (!Array.isArray(garment.panels) || !garment.panels.every(p => Array.isArray(p.boundary))) throw 0
        panels = garment.panels; seams = garment.seams ?? []; edge = garment.target_edge_length ?? edge; hidden = new Set()
        density.querySelector('input').value = edge
        density.querySelector('output').textContent = edge
        idle(`${file} opened.`)
      } catch { say(`${file} is not a garment.`) }
    }),
    button('Clear all', () => {
      if (!confirm('Clear all panels and seams?')) return
      panels = []; seams = []; hidden = new Set()
      idle('Cleared.')
    }))
  const density = slider('mesh edge length', .02, .3, .01, edge, v => { edge = v; show() })
  controls.classList.add('wide')
  controls.append(hint, add, naming, sew, review, density, list, files)

  const canvas = host.querySelector('canvas')
  canvas.style.cursor = 'crosshair'
  canvas.addEventListener('click', e => {
    if (mode !== 'draw' && mode !== 'seam') return
    const r = canvas.getBoundingClientRect()
    const at = send('locate', { x: (e.clientX - r.left) * canvas.width / r.width, y: (e.clientY - r.top) * canvas.height / r.height })
    if (mode === 'draw') draft.push([+(+at.x).toFixed(4), +(+at.y).toFixed(4)])
    else if (+at.panel >= 0) pick([+at.panel, +at.vertex])
    show(false)
  })
  idle('Start with "New panel", then click on the grid to place its corners.')
})
