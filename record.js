// Records the folding of a sheet as a video, from where the camera stands.
//
// The recorder takes over the clock of the simulation. Every picture of the
// video gets the time that it needs, so the video is smooth and sharp even if
// the page itself is slow.
import { host, el, button, section, slider, set, press } from './ui.js'
import { mp4 } from './mp4.js'

const SIZES = [['1080p', 1920, 1080], ['1440p', 2560, 1440], ['4K', 3840, 2160], ['square', 2160, 2160], ['portrait', 2160, 3840]]
const RATE = 60               // the simulation takes one step for each 1/60 s
const LARGEST = 8192          // side of a canvas
const FORMATS = {
  // Browsers offer no fixed quality for H.264, so ask for plenty of bits.
  h264: { label: 'H.264 — plays everywhere', codecs: ['avc1.640034', 'avc1.640033', 'avc1.64002a'], config: bits => ({ avc: { format: 'avc' }, bitrate: bits }), encode: { keyFrame: true } },
  vp9: { label: 'VP9 — smaller file', codecs: ['vp09.00.52.08'], config: () => ({ bitrateMode: 'quantizer' }), encode: { vp9: { quantizer: 10 } } },
}
const BITS = .28              // per pixel

const ease = x => x * x * (3 - 2 * x)
const pause = () => new Promise(done => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); done() }; c.port2.postMessage(0) })
const clock = s => s < 90 ? `${Math.ceil(s)} s` : `${Math.ceil(s / 60)} min`
/**
 * Time in the simulation after `t` seconds of the hold, `times` as fast, and how
 * long all `hold` seconds of it take. The first half second gains speed.
 */
function fastForward(hold, times) {
  const gain = Math.min(.5, 2 * hold / (1 + times)) || 1
  return {
    at: t => t < gain ? t + (times - 1) * t * t / (2 * gain) : t * times - (times - 1) * gain / 2,
    length: hold ? (hold + (times - 1) * gain / 2) / times : 0,
  }
}
const values = () => Object.fromEntries(JSON.parse(host.app.params()).map(p => [p.name, p.value]))

async function findCodec(format, width, height, fps) {
  for (const codec of format.codecs) {
    const config = { codec, width, height, framerate: fps, latencyMode: 'quality', ...format.config(Math.round(width * height * fps * BITS)) }
    if ((await VideoEncoder.isConfigSupported(config).catch(() => null))?.supported) return config
  }
  throw new Error(`This browser cannot encode ${width} × ${height} like this. Try the other format or a smaller size.`)
}

/** Resolves to the video as a Blob, or to null when `state.stopped` was set. */
async function record({ format, width, height, fps, angle, seconds, before, after, faster, samples }, state, progress) {
  const config = await findCodec(format, width, height, fps)
  const app = host.app, canvas = host.querySelector('canvas'), old = values()
  const traced = old.renderer === 'ReSTIR GI', takes = traced ? samples : 1
  // Sunlight has no samples to average. Draw it larger and scale it down.
  const larger = traced ? 1 : Math.max(1, Math.min(2, Math.floor(LARGEST / Math.max(width, height))))
  const page = new OffscreenCanvas(width, height), draw = page.getContext('2d', { alpha: false })
  draw.imageSmoothingQuality = 'high'
  const tiny = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true })

  const chunks = []
  let decoder, problem
  const encoder = new VideoEncoder({
    output(chunk, more) {
      if (more?.decoderConfig) decoder = more.decoderConfig
      const data = new Uint8Array(chunk.byteLength)
      chunk.copyTo(data)
      chunks.push({ data, key: chunk.type === 'key', frame: Math.round(chunk.timestamp * fps / 1e6) })
    },
    error(e) { problem = e },
  })
  encoder.configure(config)

  // Methods set on the object hide those of the class: the page keeps calling
  // them, but nothing happens until they are deleted again.
  const { frame, resize } = Object.getPrototypeOf(app)
  let now = performance.now() + (state.ahead ?? 0)
  for (const name of ['frame', 'resize', 'pointer']) app[name] = () => {}
  const step = (retake, degrees, skip = false) => {
    app.set('film_skip', +skip)
    app.set('film_retake', retake)
    app.set('film_angle', degrees)
    if (retake === 0) now += 1000 / RATE
    frame.call(app, now, Date.now())
    // The page prints and draws nothing while its own loop is off.
    app.logs()
  }
  try {
    press('r')
    app.key = () => false
    resize.call(app, width * larger, height * larger)
    canvas.style.objectFit = 'contain'
    set('sharpness', 1)
    const folded = before + seconds, hold = fastForward(after, faster)
    const count = Math.round((folded + hold.length) * fps), began = performance.now()
    let steps = 0
    for (let i = 0; i < count; i++) {
      const t = (i + 1) / fps, until = Math.max(steps + 1, Math.round(RATE * (t < folded ? t : folded + hold.at(t - folded))))
      while (steps < until && !state.stopped) {
        steps++
        // Only the last step is seen. ReSTIR draws all, to follow the motion.
        step(0, angle * ease(Math.min(1, Math.max(0, (steps / RATE - before) / seconds))), !traced && steps < until)
        if (steps < until) await pause()
      }
      for (let k = 1; k < takes && !state.stopped; k++) {
        // Reading a pixel waits for the GPU, so that work does not pile up.
        if (k % 4 === 0) { tiny.drawImage(canvas, 0, 0, 1, 1); tiny.getImageData(0, 0, 1, 1) }
        await pause()
        step(k, 0)
      }
      if (state.stopped) return null
      if (host.dead) throw new Error('The simulation stopped.')
      // The canvas only keeps its picture until this task ends.
      draw.drawImage(canvas, 0, 0, width, height)
      const picture = new VideoFrame(page, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps), alpha: 'discard' })
      // In H.264 every picture stands alone. Its encoders skip small changes from
      // one to the next, which leaves specks behind a sheet that moves.
      encoder.encode(picture, { keyFrame: i % fps === 0, ...format.encode })
      picture.close()
      while (encoder.encodeQueueSize > 3 && !problem) await new Promise(done => setTimeout(done, 2))
      if (problem) throw problem
      progress((i + 1) / count, (performance.now() - began) / 1000 * (count / (i + 1) - 1))
      await pause()
    }
    await encoder.flush()
    if (problem) throw problem
    return mp4(chunks, decoder, width, height, fps)
  } finally {
    if (encoder.state !== 'closed') encoder.close()
    for (const name of ['frame', 'resize', 'pointer', 'key']) delete app[name]
    canvas.style.objectFit = ''
    if (!host.dead) {
      set('film_retake', -1)
      set('film_skip', 0)
      set('sharpness', old.sharpness)
      set('fold_angle', angle)
      // The clock of the script must not run backwards.
      state.ahead = Math.max(0, now - performance.now())
      if (state.ahead) app.frame = (t, date) => frame.call(app, t + state.ahead, date)
      dispatchEvent(new Event('resize'))
    }
  }
}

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
    const hold = fastForward(wish.after, wish.faster).length
    length.textContent = `Settling fills ${hold.toFixed(1)} s of a video of ${(wish.before + wish.seconds + hold).toFixed(1)} s.`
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
      video = await record({ ...wish, width, height, fps: +fps.value, format: FORMATS[format.value] }, state, (done, left) => {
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
