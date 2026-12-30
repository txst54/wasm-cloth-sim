// The section "Record" of the panel: what the video should be, a frame around
// what it will show, the progress and the result.
import { el, button, section, slider, values } from '../ui/panel.js'
import { FORMATS } from './encoder.js'
import { record, timing } from './record.js'

const SIZES = [['1080p', 1920, 1080], ['1440p', 2560, 1440], ['4K', 3840, 2160], ['square', 2160, 2160], ['portrait', 2160, 3840]]
const clock = s => s < 90 ? `${Math.ceil(s)} s` : `${Math.ceil(s / 60)} min`

/** Adds the section "Record" to the panel, below the section `above`. */
export function recorder(above) {
  const box = section('Record', false), state = {}, now = values()
  const wish = { angle: now.fold_angle || 180, seconds: 5, before: .5, after: 30, faster: 8, samples: 32 }
  const size = el('select', { onchange: () => { frame(); size.blur() } }, ...SIZES.map(([name, w, h]) => new Option(`${name} (${w} × ${h})`)))
  const fps = el('select', { onchange: () => fps.blur() }, new Option('60 frames per second', 60), new Option('30 frames per second', 30))
  const format = el('select', { onchange: () => format.blur() }, ...Object.entries(FORMATS).map(([key, f]) => new Option(f.label, key)))
  const guide = el('div', { id: 'guide' }), note = el('p'), bar = el('progress', { max: 1, value: 0 })
  const go = button('record from this view', run)
  const status = el('div', { id: 'recording', className: 'panel', hidden: true }, el('span'), bar, button('cancel', () => { state.stopped = true }))
  const result = el('div'), length = el('p')
  const tell = () => {
    const time = timing(wish)
    length.textContent = `Settling fills ${time.settling.toFixed(1)} s of a video of ${time.length.toFixed(1)} s.`
  }
  tell()
  box.append(
    el('p', { textContent: 'Turn the camera until the view is right, then record the sheet folding from flat. The frame shows what the video will contain; if the window is narrower than the video, the video shows more at the sides.' }),
    slider('fold to (°)', 1, 180, 1, wish.angle, v => wish.angle = v),
    slider('folding time (s)', 1, 30, .5, wish.seconds, v => { wish.seconds = v; tell() }),
    slider('hold unfolded (s)', 0, 30, .5, wish.before, v => { wish.before = v; tell() }),
    slider('settle when folded (s)', 0, 60, 1, wish.after, v => { wish.after = v; tell() }),
    slider('speed up settling (×)', 1, 20, 1, wish.faster, v => { wish.faster = v; tell() }),
    length,
    el('label', { className: 'row' }, el('span', { textContent: 'size' }), size),
    el('label', { className: 'row' }, el('span', { textContent: 'rate' }), fps),
    el('label', { className: 'row' }, el('span', { textContent: 'format' }), format),
    slider('ReSTIR samples per picture', 4, 128, 4, wish.samples, v => wish.samples = v),
    go, note, result)
  above.after(box)
  document.body.append(guide, status)
  if (!('VideoEncoder' in window)) { go.disabled = true; note.textContent = 'This browser cannot encode video. Try a recent version of Chrome, Edge, Firefox or Safari.' }

  // The height of the view stays the same; its width follows the video.
  function frame() {
    const [, w, h] = SIZES[size.selectedIndex]
    guide.hidden = !box.open
    guide.style.width = `${innerHeight * w / h}px`
  }
  box.addEventListener('toggle', frame)
  addEventListener('resize', frame)
  frame()

  async function run() {
    const [name, width, height] = SIZES[size.selectedIndex]
    let video = null
    state.stopped = false
    note.textContent = ''; note.className = ''
    guide.hidden = true; status.hidden = false; bar.value = 0; status.firstChild.textContent = 'Recording…'
    document.body.classList.add('recording')
    try {
      video = await record({ ...wish, width, height, fps: +fps.value, format: format.value }, state, (done, left) => {
        bar.value = done
        status.firstChild.textContent = `Recording ${Math.floor(100 * done)}% — about ${clock(left)} left`
      })
    } catch (e) {
      note.textContent = e.message ?? e; note.className = 'bad'
    } finally {
      document.body.classList.remove('recording')
      status.hidden = true
      frame()
    }
    if (!video) return
    if (result.firstChild) URL.revokeObjectURL(result.querySelector('a').href)
    const link = el('a', { href: URL.createObjectURL(video), download: `${(values().pattern ?? 'origami')}-${wish.angle}-${name}.mp4`, textContent: `save again (${(video.size / 1e6).toFixed(1)} MB)` })
    result.replaceChildren(el('video', { src: link.href, controls: true, loop: true, muted: true }), link)
    link.click()
  }
}
