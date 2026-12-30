// Records the folding of a sheet as a video, from where the camera stands.
//
// The recorder takes over the clock of the simulation. Every picture of the
// video gets the time that it needs, so the video is smooth and sharp even if
// the page itself is slow.
import { host, set, press, values } from '../ui/panel.js'
import { openVideo } from './encoder.js'

const RATE = 60               // the simulation takes one step for each 1/60 s
const LARGEST = 8192          // side of a canvas

const ease = x => x * x * (3 - 2 * x)
const pause = () => new Promise(done => {
  const channel = new MessageChannel()
  channel.port1.onmessage = () => { channel.port1.close(); done() }
  channel.port2.postMessage(0)
})

/** The way from time in the video to time in the simulation. The sheet settles
 * for `after` seconds, `faster` times as fast; the first half second of that
 * gains speed. `length` is the length of the video, `settling` that part of it. */
export function timing({ before, seconds, after, faster }) {
  const folded = before + seconds, gain = Math.min(.5, 2 * after / (1 + faster)) || 1
  const settling = after && (after + (faster - 1) * gain / 2) / faster
  const settled = t => t < gain ? t + (faster - 1) * t * t / (2 * gain) : t * faster - (faster - 1) * gain / 2
  return { settling, length: folded + settling, at: t => t < folded ? t : folded + settled(t - folded) }
}

/** Takes the simulation away from the page until give() is called. `state`
 * lasts from one recording to the next. */
function takeOver(width, height, state) {
  const app = host.app, canvas = host.querySelector('canvas'), { sharpness } = values()
  // Methods set on the object hide those of the class: the page keeps calling
  // them, but nothing happens until they are deleted again.
  const { frame, resize } = Object.getPrototypeOf(app)
  let now = performance.now() + (state.ahead ?? 0)
  for (const name of ['frame', 'resize', 'pointer']) app[name] = () => {}
  press('r')
  app.key = () => false
  const draw = () => {
    frame.call(app, now, Date.now())
    // The page prints and draws nothing while its own loop is off.
    app.logs()
  }
  return {
    canvas,
    begin() {
      resize.call(app, width, height)
      canvas.style.objectFit = 'contain'
      set('sharpness', 1)
    },
    /** Moves on by 1/60 s, with the creases at `degrees` after it. */
    step(degrees, skip) {
      app.set('film_retake', 0)
      app.set('film_angle', degrees)
      app.set('film_skip', +skip)
      now += 1000 / RATE
      draw()
    },
    /** Draws the same pose for the k-th time, to average more samples. */
    retake(k) { app.set('film_retake', k); draw() },
    give(angle) {
      for (const name of ['frame', 'resize', 'pointer', 'key']) delete app[name]
      canvas.style.objectFit = ''
      if (host.dead) return
      set('film_retake', -1)
      set('film_skip', 0)
      set('sharpness', sharpness)
      set('fold_angle', angle)
      // The clock of the script must not run backwards.
      state.ahead = Math.max(0, now - performance.now())
      if (state.ahead) app.frame = (t, date) => frame.call(app, t + state.ahead, date)
      dispatchEvent(new Event('resize'))
    },
  }
}

/** Resolves to the video as a Blob, or to null when `state.stopped` was set.
 * Calls `progress` with the share that is done and the seconds that are left. */
export async function record(wish, state, progress) {
  const { format, width, height, fps, angle, seconds, before, samples } = wish
  const video = await openVideo(format, width, height, fps)
  const traced = values().renderer === 'ReSTIR GI', takes = traced ? samples : 1
  // Sunlight has no samples to average. Draw it larger and scale it down.
  const larger = traced ? 1 : Math.max(1, Math.min(2, Math.floor(LARGEST / Math.max(width, height))))
  const page = new OffscreenCanvas(width, height).getContext('2d', { alpha: false })
  page.imageSmoothingQuality = 'high'
  const tiny = new OffscreenCanvas(1, 1).getContext('2d', { willReadFrequently: true })
  const angleAt = t => angle * ease(Math.min(1, Math.max(0, (t - before) / seconds)))

  const sheet = takeOver(width * larger, height * larger, state)
  try {
    sheet.begin()
    const time = timing(wish), count = Math.round(time.length * fps), began = performance.now()
    for (let i = 0, steps = 0; i < count; i++) {
      const until = Math.max(steps + 1, Math.round(RATE * time.at((i + 1) / fps)))
      while (steps < until && !state.stopped) {
        steps++
        // Only the last step is seen. ReSTIR draws all, to follow the motion.
        sheet.step(angleAt(steps / RATE), !traced && steps < until)
        if (steps < until) await pause()
      }
      for (let k = 1; k < takes && !state.stopped; k++) {
        // Reading a pixel waits for the GPU, so that work does not pile up.
        if (k % 4 === 0) { tiny.drawImage(sheet.canvas, 0, 0, 1, 1); tiny.getImageData(0, 0, 1, 1) }
        await pause()
        sheet.retake(k)
      }
      if (state.stopped) return null
      if (host.dead) throw new Error('The simulation stopped.')
      // The canvas only keeps its picture until this task ends.
      page.drawImage(sheet.canvas, 0, 0, width, height)
      await video.add(page.canvas, i)
      progress((i + 1) / count, (performance.now() - began) / 1000 * (count / (i + 1) - 1))
      await pause()
    }
    return await video.finish()
  } finally {
    video.close()
    sheet.give(angle)
  }
}
