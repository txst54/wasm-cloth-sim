// The panel of the body fit page. The simulation is in body_fit.gpu.
import { start, controls, el, button, section, slider, picker, send } from '../ui/panel.js'

const STORED = 'bodyFitGarmentJson'
const SETUP = 'The seams pull the panels together, without gravity or collisions. Drag over the canvas to select vertices ' +
  'that face you: shift adds, alt removes. Arrow keys move the selection, faster with shift. Enter pins it, Escape puts it back. ' +
  'Then run the simulation, which releases every pin.'
const RUNNING = 'Drag a vertex to pull the cloth around. "Back to setup" stops the simulation and returns to the arranged panels.'

start('Body fit', () => {
  const hint = el('p', { textContent: SETUP }), panels = section('Panels'), counts = el('p')
  let running = false
  const run = button('Run simulation', () => {
    running = !running
    send('run', { on: running })
    hint.textContent = running ? RUNNING : SETUP
    run.textContent = running ? 'Back to setup' : 'Run simulation'
  })

  const arrange = (label, panel, at) => {
    const box = el('div', {}, el('h2', { textContent: label }))
    const add = (key, name, min, max) => box.append(slider(name, min, max, .01, at[key], v => { at[key] = v; send('place', { panel, at }) }))
    add(0, 'x', -1, 1); add(1, 'y', -1, 1.5); add(2, 'z', -1, 1); add(3, 'scale', .3, 2.5); add(4, 'turn (rad)', -3.14, 3.14)
    panels.append(box)
  }
  const dress = spec => {
    const answer = send('dress', { spec })
    if (answer.ok !== 'true') return answer.problem || 'This is not a garment.'
    if (running) run.click()
    list(Object.keys(answer).filter(k => /^panel\d+$/.test(k)).map(k => answer[k]))
  }
  const list = names => {
    panels.replaceChildren(panels.firstChild)
    names.forEach((name, i) => arrange(name, i, [0, .05, i % 2 ? -.3 : .3, 1, 0]))
    arrange('whole garment', -1, [0, 0, 0, 1, 0])
  }

  const problem = el('p', { className: 'bad' })
  const open = async (name, bytes) => {
    problem.textContent = ''
    try {
      const text = new TextDecoder().decode(bytes)
      problem.textContent = dress(JSON.parse(text)) ?? ''
      if (!problem.textContent) sessionStorage.setItem(STORED, text)
    } catch { problem.textContent = `${name} is not a JSON file.` }
  }
  controls.firstChild.after(hint, run, counts,
    button('Pin selection (Enter)', () => send('pin')), button('Cancel selection (Esc)', () => send('cancel')), button('Clear all pins', () => send('unpin')),
    picker('Load a garment from the designer', 'application/json,.json', open), problem, panels)
  controls.classList.add('wide')

  let stored
  try { stored = JSON.parse(sessionStorage.getItem(STORED)) } catch {}
  if (!stored || dress(stored)) list(['front', 'back'])
  setInterval(() => {
    const { selected = 0, pinned = 0 } = send('count')
    counts.textContent = `${selected} selected, ${pinned} pinned`
  }, 300)
})
