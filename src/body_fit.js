import './style.css'
import init, {
  mesh_garment, run_body_fit, reposition_garment, set_body_fit_running,
  body_fit_pin_count, body_fit_selected_count, pin_selected, cancel_selection, clear_body_fit_pins,
} from '../rust/pkg/my_webgpu_app.js'
import { Button, Divider, SliderRow, NavPanel, LoadingOverlay } from './components.js'

const STORAGE_KEY = 'bodyFitGarmentJson'

// Built-in demo garment (front/back torso panel with side+shoulder seams) so
// the page works before anyone has exported one from the garment designer.
const DEMO_GARMENT = {
  panels: [
    {
      id: 'front',
      boundary: [
        [-0.55, 0.0], [0.55, 0.0], [0.55, 0.85],
        [0.22, 0.85], [0.15, 1.0], [-0.15, 1.0], [-0.22, 0.85], [-0.55, 0.85],
      ],
    },
    {
      id: 'back',
      boundary: [
        [-0.55, 0.0], [0.55, 0.0], [0.55, 0.85],
        [0.22, 0.85], [0.15, 1.0], [-0.15, 1.0], [-0.22, 0.85], [-0.55, 0.85],
      ],
    },
  ],
  seams: [
    { panel_a: 0, chain_a: [1, 2], panel_b: 1, chain_b: [1, 2], stitch_count: 8 },
    { panel_a: 0, chain_a: [7, 0], panel_b: 1, chain_b: [7, 0], stitch_count: 8 },
    { panel_a: 0, chain_a: [2, 3], panel_b: 1, chain_b: [2, 3], stitch_count: 4 },
    { panel_a: 0, chain_a: [6, 7], panel_b: 1, chain_b: [6, 7], stitch_count: 4 },
  ],
  target_edge_length: 0.06,
}

function loadGarmentSpec() {
  const stored = sessionStorage.getItem(STORAGE_KEY)
  if (stored) {
    try { return JSON.parse(stored) } catch (e) { console.warn('stored garment JSON invalid, using demo', e) }
  }
  return DEMO_GARMENT
}

async function loadObj(url) {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`failed to fetch ${url}: ${r.status}`)
  return await r.text()
}

/** Rotate (around Y) + uniform scale + translate a [x,y,z] point. */
function applyTransform([x, y, z], t) {
  const sx = x * t.scale, sy = y * t.scale, sz = z * t.scale
  const c = Math.cos(t.rotY), s = Math.sin(t.rotY)
  return [sx * c + sz * s + t.x, sy + t.y, -sx * s + sz * c + t.z]
}

function buildPanel() {
  const panel = document.createElement('div')
  panel.className =
    'fixed top-4 left-4 z-10 bg-black/75 backdrop-blur-sm text-white rounded-xl p-4 w-72 text-xs font-mono select-none overflow-y-auto max-h-[calc(100vh-2rem)]'

  const title = document.createElement('div')
  title.className = 'text-sm font-bold mb-1 text-white/90 tracking-wide'
  title.textContent = 'Body Fit'
  panel.appendChild(title)

  const hint = document.createElement('div')
  hint.className = 'text-white/50 mb-3 leading-snug'
  panel.appendChild(hint)

  document.body.appendChild(panel)
  return { panel, hint }
}

function buildTransformSliders(host, label, t, onChange) {
  const section = document.createElement('div')
  section.className = 'mb-3 border border-white/10 rounded-lg p-2'
  const heading = document.createElement('div')
  heading.className = 'font-semibold text-white/80 mb-1'
  heading.textContent = label
  section.appendChild(heading)

  const mk = (key, lbl, min, max, step) =>
    section.appendChild(SliderRow({
      label: lbl, min, max, step, value: t[key],
      onChange: v => { t[key] = v; onChange() },
    }))
  mk('x', 'x offset', -1, 1, 0.01)
  mk('y', 'y offset', -1, 1.5, 0.01)
  mk('z', 'z offset', -1, 1, 0.01)
  mk('scale', 'scale', 0.3, 2.5, 0.01)
  mk('rotY', 'rotate (rad)', -Math.PI, Math.PI, 0.01)

  host.appendChild(section)
}

async function loadCustomGarment(file) {
  const text = await file.text()
  JSON.parse(text) // validate before committing
  sessionStorage.setItem(STORAGE_KEY, text)
  location.reload()
}

const SETUP_HINT = 'Setup: stitches pull panels together (gravity/collision off) so you can see how they\'ll join. ' +
  'Drag on the canvas to marquee-select vertices (only ones facing you get picked) -- shift-drag adds, alt-drag removes. ' +
  'Arrow keys nudge the selection (hold Shift to move faster). Enter/"Pin selected" commits, Escape/"Cancel" reverts. ' +
  'Position panels below, then Run Simulation to turn on gravity + collision and release every pin.'
const RUNNING_HINT = 'Simulating: click-drag a single vertex to tug the cloth around. "Back to setup" stops physics and resets the pose.'

init().then(async () => {
  const spec = loadGarmentSpec()

  let bodyObjText, meshedJson
  try {
    bodyObjText = await LoadingOverlay.withLoading('Loading body mesh…', () => loadObj('/assets/human_body.obj'))
    meshedJson = mesh_garment(JSON.stringify(spec))
  } catch (e) {
    console.error('failed to build garment / load body:', e)
    return
  }
  const garmentMesh = JSON.parse(meshedJson)

  const transforms = {}
  garmentMesh.panel_ranges.forEach((range, i) => {
    transforms[range.id] = { x: 0, y: 0.05, z: (i % 2 === 0 ? 1 : -1) * 0.3, scale: 1, rotY: 0 }
  })
  const globalTransform = { x: 0, y: 0, z: 0, scale: 1, rotY: 0 }

  const panelOfVertex = new Uint32Array(garmentMesh.positions.length)
  garmentMesh.panel_ranges.forEach((range, i) => {
    for (let v = range.start; v < range.end; v++) panelOfVertex[v] = i
  })

  const placeVertex = (p, panelId) => applyTransform(applyTransform(p, transforms[panelId]), globalTransform)

  function computePlacedPositions() {
    return garmentMesh.positions.map((p, i) => placeVertex(p, garmentMesh.panel_ranges[panelOfVertex[i]].id))
  }

  function computeRangePositions(range) {
    const out = []
    for (let v = range.start; v < range.end; v++) out.push(placeVertex(garmentMesh.positions[v], range.id))
    return out
  }

  const { panel, hint } = buildPanel()
  hint.textContent = SETUP_HINT

  let running = false
  const controlsHost = document.createElement('div')
  panel.appendChild(controlsHost)

  garmentMesh.panel_ranges.forEach(range => {
    buildTransformSliders(controlsHost, range.id, transforms[range.id], () => {
      if (!running) reposition_garment(JSON.stringify({ start: range.start, positions: computeRangePositions(range) }))
    })
  })

  panel.appendChild(Divider())
  buildTransformSliders(controlsHost, 'whole garment (resize/reposition)', globalTransform, () => {
    if (!running) reposition_garment(JSON.stringify({ start: 0, positions: computePlacedPositions() }))
  })

  panel.appendChild(Divider())

  const selectionRow = document.createElement('div')
  selectionRow.className = 'text-white/60 mb-2'
  panel.appendChild(selectionRow)
  const pinLabel = document.createElement('div')
  pinLabel.className = 'text-white/60 mb-2'
  panel.appendChild(pinLabel)
  setInterval(() => {
    const sel = body_fit_selected_count()
    const pins = body_fit_pin_count()
    selectionRow.textContent = `${sel} vertex${sel === 1 ? '' : 'es'} selected`
    pinLabel.textContent = `${pins} vertex${pins === 1 ? '' : 'es'} pinned`
  }, 200)

  panel.appendChild(Button({ label: 'Pin selected (Enter)', onClick: () => pin_selected() }))
  panel.appendChild(Button({ label: 'Cancel selection (Esc)', onClick: () => cancel_selection() }))
  panel.appendChild(Button({ label: 'Clear all pins', onClick: () => clear_body_fit_pins() }))

  const runBtn = Button({
    label: 'Run simulation',
    onClick: () => {
      running = true
      set_body_fit_running(true)
      hint.textContent = RUNNING_HINT
      runBtn.textContent = 'Back to setup'
      runBtn.onclick = () => {
        running = false
        set_body_fit_running(false)
        hint.textContent = SETUP_HINT
        runBtn.textContent = 'Run simulation'
        runBtn.onclick = null
        // Reset every panel back to its rigid slider placement -- the real
        // sim may have draped/fallen it far from that pose.
        reposition_garment(JSON.stringify({ start: 0, positions: computePlacedPositions() }))
      }
    },
  })
  panel.appendChild(runBtn)

  panel.appendChild(Divider())

  const fileLabel = document.createElement('label')
  fileLabel.className = 'block text-white/60 mb-1'
  fileLabel.textContent = 'Load garment JSON (from the designer):'
  panel.appendChild(fileLabel)
  const fileInput = document.createElement('input')
  fileInput.type = 'file'
  fileInput.accept = 'application/json'
  fileInput.className = 'w-full text-white/70 mb-2'
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) loadCustomGarment(fileInput.files[0]).catch(e => console.error('bad garment file:', e))
  })
  panel.appendChild(fileInput)

  NavPanel()

  try {
    await LoadingOverlay.withLoading('Initializing simulation…', () =>
      run_body_fit('canvas', bodyObjText, JSON.stringify({
        positions: computePlacedPositions(),
        faces: garmentMesh.faces,
        seam_edges: garmentMesh.seam_edges,
      }))
    )
  } catch (e) {
    console.error('run_body_fit() failed:', e)
  }
})
