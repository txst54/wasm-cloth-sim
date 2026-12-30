// The editor and the controls of the automaton page. automaton.gpu reads the
// text, works out the mechanism and draws it.
import { start, controls, el, button, section, slider, picker, save, send } from '../ui/panel.js'

const $ = id => document.getElementById(id)

start('Automaton', async () => {
  const editor = $('editor')
  let playing = false, speed = 1.2, hidden = new Set(), shownLayers = ''

  const report = answer => {
    const angle = +answer.angle || 0
    dial.style.setProperty('--turn', `${angle}rad`)
    readout.textContent = `${Math.round(((angle * 180 / Math.PI) % 360 + 360) % 360)}°`
    const warnings = Object.keys(answer).filter(k => k.startsWith('warning')).map(k => `⚠ ${answer[k]}`).join('\n')
    if ($('warnings').textContent !== warnings) $('warnings').textContent = warnings
    return answer
  }
  const run = on => {
    playing = on
    play.textContent = on ? '⏸ Pause' : '▶ Play'
    send('speed', { speed: on ? speed : 0 })
  }

  const dial = el('div', { className: 'dial', title: 'Turn the input gear' }), readout = el('p'), layers = section('Layers')
  readout.style.textAlign = 'center'
  // Zero is up and clockwise is positive, like on the screen.
  const turn = e => {
    const r = dial.getBoundingClientRect()
    report(send('turn', { angle: Math.atan2(e.clientX - r.left - r.width / 2, r.top + r.height / 2 - e.clientY) }))
  }
  dial.onpointerdown = e => { dial.setPointerCapture(e.pointerId); run(false); turn(e) }
  dial.onpointermove = e => { if (dial.hasPointerCapture(e.pointerId)) turn(e) }
  const play = button('▶ Play', () => run(!playing))

  const compile = () => {
    const answer = report(send('compile', { text: editor.value }))
    $('errors').textContent = answer.problem ?? ''
    const names = Object.keys(answer).filter(k => k.startsWith('layer')).map(k => [+k.slice(5), answer[k]])
    if (JSON.stringify(names) === shownLayers) return
    shownLayers = JSON.stringify(names)
    hidden = new Set([...hidden].filter(l => names.some(([n]) => n === l)))
    layers.replaceChildren(layers.firstChild, ...names.map(([layer, name]) => {
      const box = el('input', { type: 'checkbox', checked: !hidden.has(layer), onchange: () => {
        if (box.checked) hidden.delete(layer); else hidden.add(layer)
        send('hide', { layers: [...hidden] })
      } })
      return el('label', { className: 'row' }, el('span', { textContent: name }), box)
    }))
    send('hide', { layers: [...hidden] })
  }
  const load = text => { editor.value = text; compile() }

  const files = section('File')
  files.append(
    button('Export laser-cut SVG', () => {
      if ($('errors').textContent) { $('errors').textContent += '\nFix this before exporting.'; return }
      save('automaton.svg', send('svg').text, 'image/svg+xml')
    }),
    button('Save .auto file', () => save('automaton.auto', editor.value, 'text/plain')),
    picker('Open a .auto file', '.auto,.txt,text/plain', (name, bytes) => load(new TextDecoder().decode(bytes))),
    button('Reset to the starter example', () => load(starter)))
  controls.append(dial, readout, play, slider('speed (rad/s)', -6, 6, .1, speed, v => { speed = v; if (playing) run(true) }), layers, files)

  let waiting
  editor.oninput = () => { clearTimeout(waiting); waiting = setTimeout(compile, 200) }
  // Typing must not reach the simulation.
  for (const kind of ['keydown', 'keyup']) editor.addEventListener(kind, e => e.stopPropagation())
  const fit = () => send('inset', { left: controls.getBoundingClientRect().right })
  addEventListener('resize', fit)
  fit()
  setInterval(() => { if (playing) report(send('look')) }, 100)

  const starter = await (await fetch(new URL('../assets/examples/starter.auto', import.meta.url))).text()
  load(starter)
})
