import './style.css'
import init, { mesh_garment } from '../rust/pkg/my_webgpu_app.js'
import { Button, Divider, SliderRow, NavPanel } from './components.js'

const SCALE = 200 // px per pattern-unit, for drawing only (exported JSON uses pattern units)
const VERTEX_PICK_RADIUS = 10 // px

const PANEL_COLORS = ['#7fb3ff', '#ffb37f', '#9dff7f', '#ff7fd6', '#7fffe8', '#ffe87f']

let panels = []   // [{ id, boundary: [[x,y], ...] }]
let seams = []    // [{ panel_a, chain_a, panel_b, chain_b, stitch_count }]
let draft = null  // [[x,y], ...] in-progress panel, or null
let targetEdgeLength = 0.08
let hiddenPanels = new Set() // panel indices hidden from the editor canvas (a lightweight "layers" toggle)

let mode = 'idle' // 'idle' | 'draw' | 'seam' | 'seam-review'
let seamPick = [] // up to 4 { panelIdx, vertIdx } entries while in seam mode
let pendingSeam = null // { panel_a, chain_a, panel_b, chain_b } while reviewing, before stitch-count + confirm

function toWorld(px, py) { return [px / SCALE, py / SCALE] }
function toScreen([x, y]) { return [x * SCALE, y * SCALE] }

// Walk a closed loop of `len` vertices forward from `start` to `end`.
function forwardChain(len, start, end) {
  const chain = [start]
  let i = start
  while (i !== end) { i = (i + 1) % len; chain.push(i) }
  return chain
}

// The *other* arc between the same two endpoints: a closed loop has exactly
// two arcs between any two boundary vertices, and which one you actually
// want (e.g. the short way across a neckline vs. the long way around) isn't
// determined by click order alone -- this lets the UI offer the flip.
function complementaryChain(len, chain) {
  const start = chain[0], end = chain[chain.length - 1]
  return forwardChain(len, end, start).reverse()
}

function findNearestVertex(px, py) {
  let best = null, bestD = VERTEX_PICK_RADIUS
  panels.forEach((p, pi) => {
    if (hiddenPanels.has(pi)) return
    p.boundary.forEach(([x, y], vi) => {
      const [sx, sy] = toScreen([x, y])
      const d = Math.hypot(sx - px, sy - py)
      if (d < bestD) { bestD = d; best = { panelIdx: pi, vertIdx: vi } }
    })
  })
  return best
}

function buildSpec() {
  return { panels, seams, target_edge_length: targetEdgeLength }
}

// ── Drawing ──────────────────────────────────────────────────────────────────

function draw(ctx, canvas, previewCtx, previewCanvas) {
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.save()
  ctx.strokeStyle = 'rgba(255,255,255,0.08)'
  for (let x = 0; x < canvas.width; x += SCALE) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke() }
  for (let y = 0; y < canvas.height; y += SCALE) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); ctx.stroke() }
  ctx.restore()

  panels.forEach((p, pi) => {
    if (hiddenPanels.has(pi)) return
    const color = PANEL_COLORS[pi % PANEL_COLORS.length]
    ctx.beginPath()
    p.boundary.forEach(([x, y], i) => {
      const [sx, sy] = toScreen([x, y])
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy)
    })
    ctx.closePath()
    ctx.fillStyle = color + '33'
    ctx.fill()
    ctx.strokeStyle = color
    ctx.lineWidth = 2
    ctx.stroke()

    p.boundary.forEach(([x, y], vi) => {
      const [sx, sy] = toScreen([x, y])
      const picked = seamPick.some(s => s.panelIdx === pi && s.vertIdx === vi)
      ctx.beginPath()
      ctx.arc(sx, sy, picked ? 7 : 4, 0, Math.PI * 2)
      ctx.fillStyle = picked ? '#ffe100' : color
      ctx.fill()
      ctx.fillStyle = 'white'
      ctx.font = '10px monospace'
      ctx.fillText(String(vi), sx + 6, sy - 6)
    })

    const [lx, ly] = toScreen(p.boundary[0])
    ctx.fillStyle = 'white'
    ctx.font = 'bold 12px monospace'
    ctx.fillText(p.id, lx + 4, ly - 12)
  })

  if (draft && draft.length) {
    ctx.beginPath()
    draft.forEach(([x, y], i) => {
      const [sx, sy] = toScreen([x, y])
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy)
    })
    ctx.strokeStyle = '#ffffff'
    ctx.lineWidth = 2
    ctx.setLineDash([5, 5])
    ctx.stroke()
    ctx.setLineDash([])
    draft.forEach(([x, y]) => {
      const [sx, sy] = toScreen([x, y])
      ctx.beginPath(); ctx.arc(sx, sy, 4, 0, Math.PI * 2); ctx.fillStyle = 'white'; ctx.fill()
    })
  }

  // Seams: draw a thick line linking each chain's midpoint pair per seam, and
  // markers along each chain, so both endpoints and shared corners are clear.
  seams.forEach((seam, si) => {
    const hue = (si * 67) % 360
    ctx.strokeStyle = `hsl(${hue}, 90%, 65%)`
    ctx.lineWidth = 4
    const drawChain = (panelIdx, chain) => {
      const p = panels[panelIdx]
      ctx.beginPath()
      chain.forEach((vi, i) => {
        const [sx, sy] = toScreen(p.boundary[vi])
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy)
      })
      ctx.stroke()
    }
    drawChain(seam.panel_a, seam.chain_a)
    drawChain(seam.panel_b, seam.chain_b)
  })

  // Pending seam under review: drawn thick + bright with arrowheads so the
  // direction/side of each chain (which arc of the loop it takes) is clear
  // before confirming -- this is what "Flip chain A/B" toggles.
  if (pendingSeam) {
    const drawChainWithArrow = (panelIdx, chain, color) => {
      const p = panels[panelIdx]
      ctx.strokeStyle = color
      ctx.lineWidth = 5
      ctx.beginPath()
      chain.forEach((vi, i) => {
        const [sx, sy] = toScreen(p.boundary[vi])
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy)
      })
      ctx.stroke()
      // Arrowhead at the last segment, showing walk direction.
      const n = chain.length
      if (n >= 2) {
        const [x0, y0] = toScreen(p.boundary[chain[n - 2]])
        const [x1, y1] = toScreen(p.boundary[chain[n - 1]])
        const ang = Math.atan2(y1 - y0, x1 - x0)
        ctx.beginPath()
        ctx.moveTo(x1, y1)
        ctx.lineTo(x1 - 14 * Math.cos(ang - 0.4), y1 - 14 * Math.sin(ang - 0.4))
        ctx.lineTo(x1 - 14 * Math.cos(ang + 0.4), y1 - 14 * Math.sin(ang + 0.4))
        ctx.closePath()
        ctx.fillStyle = color
        ctx.fill()
      }
    }
    drawChainWithArrow(pendingSeam.panel_a, pendingSeam.chain_a, '#00e5ff')
    drawChainWithArrow(pendingSeam.panel_b, pendingSeam.chain_b, '#ff00c8')
  }

  renderPreview(previewCtx, previewCanvas)
}

let previewDebounce = null
function renderPreview(ctx, canvas) {
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  if (!panels.length) return
  clearTimeout(previewDebounce)
  previewDebounce = setTimeout(() => {
    let meshed
    try {
      meshed = JSON.parse(mesh_garment(JSON.stringify(buildSpec())))
    } catch (e) {
      ctx.fillStyle = '#ff6b6b'
      ctx.font = '12px monospace'
      ctx.fillText(String(e).slice(0, 90), 10, 20)
      return
    }
    let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity]
    for (const [x, y] of meshed.positions) {
      lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y)
      hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y)
    }
    const w = hi[0] - lo[0] || 1, h = hi[1] - lo[1] || 1
    const s = Math.min(canvas.width / w, canvas.height / h) * 0.85
    const ox = (canvas.width - w * s) / 2 - lo[0] * s
    const oy = (canvas.height - h * s) / 2 - lo[1] * s
    const toPx = ([x, y]) => [x * s + ox, y * s + oy]

    ctx.strokeStyle = 'rgba(255,255,255,0.35)'
    ctx.lineWidth = 1
    for (const [a, b, c] of meshed.faces) {
      const pa = toPx(meshed.positions[a]), pb = toPx(meshed.positions[b]), pc = toPx(meshed.positions[c])
      ctx.beginPath()
      ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.lineTo(pc[0], pc[1]); ctx.closePath()
      ctx.stroke()
    }
    ctx.strokeStyle = '#ffe100'
    ctx.lineWidth = 2
    for (const [a, b] of meshed.seam_edges) {
      const pa = toPx(meshed.positions[a]), pb = toPx(meshed.positions[b])
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke()
    }
    ctx.fillStyle = 'rgba(255,255,255,0.6)'
    ctx.font = '11px monospace'
    ctx.fillText(`${meshed.positions.length}v / ${meshed.faces.length}f / ${meshed.seam_edges.length} stitches`, 8, canvas.height - 8)
  }, 150)
}

// ── UI ───────────────────────────────────────────────────────────────────────

function buildUI(redraw) {
  const panel = document.createElement('div')
  panel.className =
    'fixed top-4 left-4 z-10 bg-black/75 backdrop-blur-sm text-white rounded-xl p-4 w-72 text-xs font-mono select-none overflow-y-auto max-h-[calc(100vh-2rem)]'

  const title = document.createElement('div')
  title.className = 'text-sm font-bold mb-1 text-white/90 tracking-wide'
  title.textContent = 'Garment Designer'
  panel.appendChild(title)

  const hint = document.createElement('div')
  hint.className = 'text-white/50 mb-3 leading-snug'
  panel.appendChild(hint)
  function setHint(t) { hint.textContent = t }
  setHint('Click "New panel", then click on the canvas to place boundary points. Click "Finish panel" when done (3+ points).')

  const drawBtn = Button({
    label: 'New panel', onClick: () => {
      draft = []
      mode = 'draw'
      seamPick = []
      setHint('Click to add boundary points (in order). Click "Finish panel" to close it.')
      redraw()
    },
  })
  panel.appendChild(drawBtn)

  panel.appendChild(Button({
    label: 'Finish panel', onClick: () => {
      if (!draft || draft.length < 3) { setHint('Need at least 3 points to finish a panel.'); return }
      const id = prompt('Panel name:', `panel${panels.length + 1}`) || `panel${panels.length + 1}`
      panels.push({ id, boundary: draft })
      draft = null
      mode = 'idle'
      setHint('Panel added. Draw another, or "Add seam" to stitch two boundary chains together.')
      refreshLists()
      redraw()
    },
  }))

  panel.appendChild(Divider())

  panel.appendChild(SliderRow({
    label: 'target edge length', min: 0.02, max: 0.3, step: 0.01, value: targetEdgeLength,
    onChange: v => { targetEdgeLength = v; redraw() },
  }))

  panel.appendChild(Divider())

  panel.appendChild(Button({
    label: 'Add seam (click 4 vertices: chain A start, A end, B start, B end)',
    onClick: () => {
      mode = 'seam'
      seamPick = []
      pendingSeam = null
      setHint('Click chain A start, then A end, then chain B start, then B end. Same panel twice = self-seam (a tube).')
      redraw()
    },
  }))

  const seamReview = document.createElement('div')
  seamReview.className = 'mb-2 hidden'
  seamReview.appendChild(Button({
    label: 'Flip chain A (wrong side of loop?)',
    onClick: () => {
      pendingSeam.chain_a = complementaryChain(panels[pendingSeam.panel_a].boundary.length, pendingSeam.chain_a)
      redraw()
    },
  }))
  seamReview.appendChild(Button({
    label: 'Flip chain B (wrong side of loop?)',
    onClick: () => {
      pendingSeam.chain_b = complementaryChain(panels[pendingSeam.panel_b].boundary.length, pendingSeam.chain_b)
      redraw()
    },
  }))
  seamReview.appendChild(Button({
    label: 'Confirm seam',
    onClick: () => {
      const defaultN = Math.max(pendingSeam.chain_a.length, pendingSeam.chain_b.length)
      const nStr = prompt('Stitch count:', String(defaultN))
      const n = parseInt(nStr, 10)
      if (n >= 2) {
        seams.push({ ...pendingSeam, stitch_count: n })
        refreshLists()
      }
      pendingSeam = null
      mode = 'idle'
      seamReview.classList.add('hidden')
      setHint('Seam added. Draw more panels or add more seams.')
      redraw()
    },
  }))
  seamReview.appendChild(Button({
    label: 'Cancel seam',
    onClick: () => {
      pendingSeam = null
      mode = 'idle'
      seamReview.classList.add('hidden')
      setHint('Cancelled. Draw more panels or add more seams.')
      redraw()
    },
  }))
  panel.appendChild(seamReview)

  const panelList = document.createElement('div')
  panelList.className = 'mb-2'
  panel.appendChild(panelList)
  const seamList = document.createElement('div')
  panel.appendChild(seamList)

  function refreshLists() {
    panelList.innerHTML = ''
    panels.forEach((p, i) => {
      const row = document.createElement('div')
      row.className = 'flex justify-between items-center text-white/70 py-0.5'

      const left = document.createElement('span')
      left.className = 'flex items-center gap-1'
      const vis = document.createElement('input')
      vis.type = 'checkbox'
      vis.className = 'accent-white cursor-pointer'
      vis.checked = !hiddenPanels.has(i)
      vis.title = 'Show/hide this panel (layers)'
      vis.onchange = () => {
        if (vis.checked) hiddenPanels.delete(i); else hiddenPanels.add(i)
        redraw()
      }
      const label = document.createElement('span')
      label.textContent = `${p.id} (${p.boundary.length}v)`
      left.append(vis, label)

      const dup = document.createElement('button')
      dup.textContent = '⧉'
      dup.title = 'Duplicate panel'
      dup.className = 'text-sky-300 hover:text-sky-200 px-1'
      dup.onclick = () => {
        let id = `${p.id}_copy`
        let n = 2
        while (panels.some(pp => pp.id === id)) { id = `${p.id}_copy${n++}` }
        panels.push({ id, boundary: p.boundary.map(pt => [...pt]) })
        refreshLists(); redraw()
      }

      const del = document.createElement('button')
      del.textContent = '✕'
      del.className = 'text-red-400 hover:text-red-300 px-1'
      del.onclick = () => {
        panels.splice(i, 1)
        seams = seams.filter(s => s.panel_a !== i && s.panel_b !== i)
          .map(s => ({ ...s, panel_a: s.panel_a > i ? s.panel_a - 1 : s.panel_a, panel_b: s.panel_b > i ? s.panel_b - 1 : s.panel_b }))
        hiddenPanels = new Set([...hiddenPanels].filter(h => h !== i).map(h => h > i ? h - 1 : h))
        refreshLists(); redraw()
      }
      const right = document.createElement('span')
      right.append(dup, del)
      row.append(left, right)
      panelList.appendChild(row)
    })

    seamList.innerHTML = ''
    seams.forEach((s, i) => {
      const row = document.createElement('div')
      row.className = 'flex justify-between items-center text-white/70 py-0.5'
      row.innerHTML = `<span>seam ${i}: ${panels[s.panel_a]?.id}[${s.chain_a[0]}-${s.chain_a[s.chain_a.length-1]}] ↔ ${panels[s.panel_b]?.id}[${s.chain_b[0]}-${s.chain_b[s.chain_b.length-1]}] (${s.stitch_count})</span>`
      const del = document.createElement('button')
      del.textContent = '✕'
      del.className = 'text-red-400 hover:text-red-300 px-1'
      del.onclick = () => { seams.splice(i, 1); refreshLists(); redraw() }
      row.appendChild(del)
      seamList.appendChild(row)
    })
  }

  panel.appendChild(Divider())
  panel.appendChild(Button({
    label: 'Export garment JSON', onClick: () => {
      const blob = new Blob([JSON.stringify(buildSpec(), null, 2)], { type: 'application/json' })
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = 'garment.json'
      a.click()
      URL.revokeObjectURL(a.href)
    },
  }))

  const importInput = document.createElement('input')
  importInput.type = 'file'
  importInput.accept = 'application/json'
  importInput.className = 'w-full text-white/70 mb-2'
  importInput.addEventListener('change', async () => {
    const f = importInput.files[0]
    if (!f) return
    try {
      const spec = JSON.parse(await f.text())
      panels = spec.panels || []
      seams = spec.seams || []
      targetEdgeLength = spec.target_edge_length ?? targetEdgeLength
      hiddenPanels = new Set(); pendingSeam = null; draft = null; mode = 'idle'
      seamReview.classList.add('hidden')
      refreshLists(); redraw()
    } catch (e) { alert('Invalid garment JSON: ' + e) }
  })
  panel.appendChild(importInput)

  panel.appendChild(Button({
    label: 'Clear all', onClick: () => {
      if (!confirm('Clear all panels and seams?')) return
      panels = []; seams = []; draft = null; mode = 'idle'
      pendingSeam = null; hiddenPanels = new Set()
      seamReview.classList.add('hidden')
      refreshLists(); redraw()
    },
  }))

  document.body.appendChild(panel)
  return { setHint, refreshLists, seamReview }
}

// ── Bootstrap ────────────────────────────────────────────────────────────────

init().then(() => {
  const canvas = document.getElementById('canvas')
  const ctx = canvas.getContext('2d')
  const previewCanvas = document.getElementById('preview')
  const previewCtx = previewCanvas.getContext('2d')

  function redraw() { draw(ctx, canvas, previewCtx, previewCanvas) }

  const { setHint, refreshLists, seamReview } = buildUI(redraw)

  canvas.addEventListener('click', e => {
    // The canvas's CSS-rendered size (rect.width/height, set by the flex
    // layout) can differ from its drawing-buffer size (canvas.width/height,
    // set by the width/height attributes) -- e.g. a 1400x1000 buffer
    // stretched to fill 70% of a wider viewport. All drawing (toScreen,
    // findNearestVertex) works in buffer-pixel space, so clicks must be
    // rescaled from CSS pixels into that same space, not used raw.
    const rect = canvas.getBoundingClientRect()
    const px = (e.clientX - rect.left) * (canvas.width / rect.width)
    const py = (e.clientY - rect.top) * (canvas.height / rect.height)

    if (mode === 'draw' && draft) {
      draft.push(toWorld(px, py))
      redraw()
      return
    }

    if (mode === 'seam') {
      const nearest = findNearestVertex(px, py)
      if (!nearest) return
      seamPick.push(nearest)
      if (seamPick.length === 4) {
        const [a0, a1, b0, b1] = seamPick
        if (a0.panelIdx !== a1.panelIdx || b0.panelIdx !== b1.panelIdx) {
          alert('Both clicks of a chain must be on the same panel.')
          seamPick = []
          mode = 'idle'
        } else {
          const lenA = panels[a0.panelIdx].boundary.length
          const lenB = panels[b0.panelIdx].boundary.length
          pendingSeam = {
            panel_a: a0.panelIdx, chain_a: forwardChain(lenA, a0.vertIdx, a1.vertIdx),
            panel_b: b0.panelIdx, chain_b: forwardChain(lenB, b0.vertIdx, b1.vertIdx),
          }
          mode = 'seam-review'
          seamPick = []
          seamReview.classList.remove('hidden')
          setHint('Review the two highlighted chains (arrow = walk direction). Flip either one if it took the wrong side of the loop, then confirm.')
        }
      }
      redraw()
    }
  })

  NavPanel()
  redraw()
})
