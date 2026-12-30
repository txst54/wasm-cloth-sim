// Turns pictures into an MP4 file with the video encoder of the browser.
import { mp4 } from './mp4.js'

const BITS = .28   // per pixel. H.264 has no fixed quality in browsers, so ask for plenty.
export const FORMATS = {
  // In H.264 every picture stands alone. Its encoders skip small changes from one
  // to the next, which leaves specks behind a sheet that moves.
  h264: { label: 'H.264 — plays everywhere', codecs: ['avc1.640034', 'avc1.640033', 'avc1.64002a'], config: bits => ({ avc: { format: 'avc' }, bitrate: bits }), encode: { keyFrame: true } },
  vp9: { label: 'VP9 — smaller file', codecs: ['vp09.00.52.08'], config: () => ({ bitrateMode: 'quantizer' }), encode: { vp9: { quantizer: 10 } } },
}

async function findCodec(format, width, height, fps) {
  for (const codec of format.codecs) {
    const config = { codec, width, height, framerate: fps, latencyMode: 'quality', ...format.config(Math.round(width * height * fps * BITS)) }
    if ((await VideoEncoder.isConfigSupported(config).catch(() => null))?.supported) return config
  }
  throw new Error(`This browser cannot encode ${width} × ${height} like this. Try the other format or a smaller size.`)
}

/** `format` is a key of FORMATS. */
export async function openVideo(format, width, height, fps) {
  const { encode } = FORMATS[format], config = await findCodec(FORMATS[format], width, height, fps)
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
  const check = () => { if (problem) throw problem }
  return {
    /** Adds what `canvas` shows as picture number `i`. */
    async add(canvas, i) {
      const picture = new VideoFrame(canvas, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps), alpha: 'discard' })
      encoder.encode(picture, { keyFrame: i % fps === 0, ...encode })
      picture.close()
      while (encoder.encodeQueueSize > 3 && !problem) await new Promise(done => setTimeout(done, 2))
      check()
    },
    /** Resolves to the file as a Blob. */
    async finish() {
      await encoder.flush()
      check()
      return mp4(chunks, decoder, width, height, fps)
    },
    close() { if (encoder.state !== 'closed') encoder.close() },
  }
}
