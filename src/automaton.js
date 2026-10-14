import './style.css'
import init, { compile_automaton, pose_automaton, export_automaton_svg } from '../rust/pkg/my_webgpu_app.js'
import { Button, Divider, SliderRow, CheckboxRow, NavPanel } from './components.js'

const STARTER = `# automaton starter file: two meshed gears driving a rod with a head block,
# plus a frame with auto-cut constraint slots for the moving dowels.
# See the "automaton" nav link's page for the full DSL reference -- briefly:
#   gear <id> teeth=N module=F addendum=F dedendum=F tip_width=F root_width=F
#            (at=x,y | mesh=<id> angle=deg) [layer=N] [input] [bore=F]
#   pin  <id> on=<gear_id> radius=F [angle=deg] [layer=N]
#   rod  <id> from=<pin_id> len=F axis=x,y,dx,dy [layer=N] [width=F]
#            [head_len=F] [head_width=F] [head_layer=N] [hole_at=F]
#   group <name> members=<id>,<id>,...
#   frame <id> rect=w,h at=x,y [layer=N] [slots=<pin_or_rod_id>,...]
# Exactly one gear needs the \`input\` flag -- that's what the dial spins.
# addendum/dedendum/tip_width/root_width have no defaults -- they control
# tooth shape and interference too directly to guess for you. A starting
# point that clears for most tooth-count combos: addendum=module,
# dedendum=1.25*module, tip_width=0.18, root_width=0.55 -- then tune from
# there if compile reports a tooth-interference warning.
# \`slots=\` auto-cuts a channel shaped like that pin/rod's swept motion --
# a ring for a pin (gears spin fully), a straight slot for a rod's head end.

unit mm
layer 0 "frame"
layer 1 "gears"
layer 2 "connectors"
layer 3 "heads"

gear crank teeth=12 module=4 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55 at=0,0 layer=1 input bore=3
gear idler teeth=24 module=4 addendum=4 dedendum=5 tip_width=0.18 root_width=0.55 mesh=crank angle=0 layer=1 bore=3

pin wristpin on=crank radius=18 angle=0 layer=1

rod pump from=wristpin len=45 axis=60,0,1,0 layer=2 width=10 head_len=20 head_layer=3

group pump members=pump,pump_head

frame base rect=170,130 at=25,0 layer=0 slots=wristpin,pump
`

const LAYER_COLORS = ['#7fb3ff', '#ffb37f', '#9dff7f', '#ff7fd6', '#7fffe8', '#ffe87f']

let compiled = null      // last successfully compiled automaton (parsed JS object)
let inputAngle = 0       // radians, 0 = starting orientation
let playing = false
let speed = 1.2          // rad/s, sign = direction
let hiddenLayers = new Set()
let dialUpdateVisual = null

function layerColor(layer) {
  const n = LAYER_COLORS.length
  return LAYER_COLORS[((layer % n) + n) % n]
}

function layerLabel(layer) {
  const named = compiled?.layers.find(l => l.index === layer)
  return named ? `${layer}: ${named.name}` : `layer ${layer}`
}

// ── Compile / pose / draw ───────────────────────────────────────────────────

function tryCompile(text) {
  try {
    const next = JSON.parse(compile_automaton(text))
    compiled = next
    // Drop stale layer toggles for layers that no longer exist.
    const live = new Set(compiled.parts.map(p => p.layer))
    hiddenLayers = new Set([...hiddenLayers].filter(l => live.has(l)))
    return { ok: true }
  } catch (e) {
    return { ok: false, error: String(e) }
  }
}

function currentPose() {
  if (!compiled) return null
  return JSON.parse(pose_automaton(JSON.stringify(compiled), inputAngle))
}

function draw(ctx, canvas) {
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  if (!compiled) return
  const posed = currentPose()
  const posesById = new Map(posed.parts.map(p => [p.id, p]))

  let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity]
  const worldLoops = compiled.parts.map(part => {
    const p = posesById.get(part.id)
    const c = Math.cos(p.rot), s = Math.sin(p.rot)
    return part.loops.map(loop => loop.map(([x, y]) => {
      const wx = p.x + x * c - y * s
      const wy = p.y + x * s + y * c
      lo[0] = Math.min(lo[0], wx); lo[1] = Math.min(lo[1], wy)
      hi[0] = Math.max(hi[0], wx); hi[1] = Math.max(hi[1], wy)
      return [wx, wy]
    }))
  })

  const w = (hi[0] - lo[0]) || 1, h = (hi[1] - lo[1]) || 1
  const scale = Math.min(canvas.width / w, canvas.height / h) * 0.82
  const ox = canvas.width / 2 - (lo[0] + w / 2) * scale
  const oy = canvas.height / 2 - (lo[1] + h / 2) * scale
  const toPx = ([x, y]) => [x * scale + ox, y * scale + oy]

  compiled.parts.forEach((part, i) => {
    if (hiddenLayers.has(part.layer)) return
    const color = layerColor(part.layer)
    const path = new Path2D()
    worldLoops[i].forEach(loop => {
      loop.forEach(([x, y], j) => {
        const [sx, sy] = toPx([x, y])
        if (j === 0) path.moveTo(sx, sy); else path.lineTo(sx, sy)
      })
      path.closePath()
    })
    ctx.fillStyle = color + '33'
    ctx.fill(path, 'evenodd')
    ctx.strokeStyle = color
    ctx.lineWidth = 1.5
    ctx.stroke(path)
  })

  // posed.warnings already includes compiled.warnings (the Rust `pose()` fn
  // starts from compiled's and appends per-frame feasibility ones), so don't
  // concatenate both here or compile-time diagnostics show up twice.
  updateWarningBox(posed.warnings)
}

// ── Spin dial ────────────────────────────────────────────────────────────────

function buildDial(onDragStart, redraw) {
  const wrap = document.createElement('div')
  wrap.className = 'flex flex-col items-center mb-2'

  const dial = document.createElement('div')
  dial.className = 'relative w-20 h-20 rounded-full border-2 border-white/30 bg-white/5 cursor-grab touch-none mb-1'
  const pointer = document.createElement('div')
  pointer.className = 'absolute left-1/2 top-1/2 w-1 h-8 bg-sky-300 rounded origin-bottom'
  pointer.style.transform = 'translate(-50%, -100%)'
  dial.appendChild(pointer)
  const hub = document.createElement('div')
  hub.className = 'absolute left-1/2 top-1/2 w-2 h-2 rounded-full bg-sky-300 -translate-x-1/2 -translate-y-1/2'
  dial.appendChild(hub)

  const readout = document.createElement('div')
  readout.className = 'text-white/50 text-[10px]'

  function updateVisual() {
    const deg = (inputAngle * 180 / Math.PI)
    pointer.style.transform = `translate(-50%, -100%) rotate(${inputAngle}rad)`
    readout.textContent = `${(((deg % 360) + 360) % 360).toFixed(0)}°`
  }
  dialUpdateVisual = updateVisual

  function angleFromEvent(e) {
    const rect = dial.getBoundingClientRect()
    const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2
    // 0 = straight up, clockwise positive -- matches CSS rotate() and the
    // canvas's y-down screen space directly (no sign flip needed).
    return Math.atan2(e.clientX - cx, -(e.clientY - cy))
  }

  dial.addEventListener('pointerdown', e => {
    dial.setPointerCapture(e.pointerId)
    onDragStart()
    inputAngle = angleFromEvent(e)
    updateVisual()
    redraw()
    const onMove = ev => { inputAngle = angleFromEvent(ev); updateVisual(); redraw() }
    dial.addEventListener('pointermove', onMove)
    dial.addEventListener('pointerup', () => dial.removeEventListener('pointermove', onMove), { once: true })
  })

  updateVisual()
  wrap.append(dial, readout)
  return wrap
}

// ── Control panel ────────────────────────────────────────────────────────────

function updateWarningBox(warnings) {
  const box = document.getElementById('warning-box')
  if (!warnings.length) { box.style.display = 'none'; return }
  box.style.display = 'block'
  box.textContent = warnings.map(w => `⚠ ${w}`).join('\n')
}

function showError(msg) {
  const box = document.getElementById('error-box')
  if (!msg) { box.style.display = 'none'; return }
  box.style.display = 'block'
  box.textContent = msg
}

function download(filename, content, mime) {
  const blob = new Blob([content], { type: mime })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = filename
  a.click()
  URL.revokeObjectURL(a.href)
}

function buildControls(redraw, getText, setText) {
  const panel = document.createElement('div')
  panel.className = 'absolute top-3 left-3 z-10 bg-black/75 backdrop-blur-sm text-white rounded-xl p-3 w-60 text-xs font-mono select-none overflow-y-auto max-h-[calc(100%-1.5rem)]'

  const title = document.createElement('div')
  title.className = 'text-sm font-bold mb-2 text-white/90 tracking-wide'
  title.textContent = 'Automaton'
  panel.appendChild(title)

  const playBtn = Button({
    label: '▶ Play',
    onClick: () => {
      playing = !playing
      playBtn.textContent = playing ? '⏸ Pause' : '▶ Play'
    },
  })
  panel.appendChild(buildDial(() => {
    if (playing) { playing = false; playBtn.textContent = '▶ Play' }
  }, redraw))
  panel.appendChild(playBtn)

  panel.appendChild(SliderRow({
    label: 'speed (rad/s)', min: -6, max: 6, step: 0.1, value: speed,
    onChange: v => { speed = v },
  }))

  panel.appendChild(Divider())

  const layerSection = document.createElement('div')
  panel.appendChild(layerSection)
  function refreshLayers() {
    layerSection.innerHTML = ''
    if (!compiled) return
    const layers = [...new Set(compiled.parts.map(p => p.layer))].sort((a, b) => a - b)
    layers.forEach(l => {
      layerSection.appendChild(CheckboxRow({
        label: layerLabel(l), checked: !hiddenLayers.has(l), indent: false,
        onChange: checked => { if (checked) hiddenLayers.delete(l); else hiddenLayers.add(l); redraw() },
      }))
    })
  }

  panel.appendChild(Divider())

  panel.appendChild(Button({
    label: 'Export laser-cut SVG',
    onClick: () => {
      if (!compiled) { alert('Fix the file errors before exporting.'); return }
      const svg = export_automaton_svg(JSON.stringify(compiled))
      download('automaton.svg', svg, 'image/svg+xml')
    },
  }))

  panel.appendChild(Button({
    label: 'Save .auto file',
    onClick: () => download('automaton.auto', getText(), 'text/plain'),
  }))

  const loadInput = document.createElement('input')
  loadInput.type = 'file'
  loadInput.accept = '.auto,.txt,text/plain'
  loadInput.className = 'w-full text-white/70 mb-2 text-[10px]'
  loadInput.addEventListener('change', async () => {
    const f = loadInput.files[0]
    if (!f) return
    setText(await f.text())
  })
  panel.appendChild(loadInput)

  panel.appendChild(Button({
    label: 'Reset to starter example',
    onClick: () => setText(STARTER),
  }))

  document.getElementById('canvas-pane').appendChild(panel)
  return { refreshLayers }
}

// ── Bootstrap ────────────────────────────────────────────────────────────────

init().then(() => {
  const canvas = document.getElementById('canvas')
  const ctx = canvas.getContext('2d')
  const editor = document.getElementById('editor')
  editor.value = STARTER

  function redraw() { draw(ctx, canvas) }

  const { refreshLayers } = buildControls(redraw, () => editor.value, text => {
    editor.value = text
    recompileFromEditor()
  })

  let debounceHandle = null
  function recompileFromEditor() {
    clearTimeout(debounceHandle)
    debounceHandle = setTimeout(() => {
      const result = tryCompile(editor.value)
      if (result.ok) { showError(null); refreshLayers(); redraw() }
      else { showError(result.error) } // keep last-good `compiled` rendering
    }, 200)
  }

  editor.addEventListener('input', recompileFromEditor)
  recompileFromEditor()

  let lastTs = null
  function tick(ts) {
    if (lastTs == null) lastTs = ts
    const dt = (ts - lastTs) / 1000
    lastTs = ts
    if (playing) {
      inputAngle += speed * dt
      dialUpdateVisual?.()
      redraw()
    }
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)

  NavPanel()
})
