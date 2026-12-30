// Writes encoded video frames into an MP4 file.
const bytes = (...parts) => {
  const flat = parts.map(p => typeof p === 'string' ? new TextEncoder().encode(p) : typeof p === 'number' ? new Uint8Array([p]) : p)
  const out = new Uint8Array(flat.reduce((n, p) => n + p.length, 0))
  let at = 0
  for (const p of flat) { out.set(p, at); at += p.length }
  return out
}
const u16 = (...v) => bytes(...v.flatMap(x => [x >> 8 & 255, x & 255]))
const u32s = v => {
  const view = new DataView(new ArrayBuffer(4 * v.length))
  v.forEach((x, i) => view.setUint32(4 * i, x))
  return new Uint8Array(view.buffer)
}
const u32 = (...v) => u32s(v)
const box = (type, ...parts) => { const body = bytes(...parts); return bytes(u32(body.length + 8), type, body) }
const full = (type, version, flags, ...parts) => box(type, u32(version * 2 ** 24 + flags), ...parts)
const MATRIX = u32(65536, 0, 0, 0, 65536, 0, 0, 0, 2 ** 30)
const TICKS = 256   // per frame

// Numbers of the color spaces, from ISO/IEC 23091-2
const PRIMARIES = { bt709: 1, bt470bg: 5, smpte170m: 6, bt2020: 9, smpte432: 12 }
const TRANSFER = { bt709: 1, smpte170m: 6, linear: 8, 'iec61966-2-1': 13, pq: 16, hlg: 18 }
const COEFFICIENTS = { rgb: 0, bt709: 1, bt470bg: 5, smpte170m: 6, 'bt2020-ncl': 9 }

/** `chunks` lists { data, key, frame } in the order of the encoder, where
 * `frame` is the place in the video. `config` is the decoder configuration. */
export function mp4(chunks, config, width, height, fps) {
  const n = chunks.length, scale = fps * TICKS, length = n * TICKS
  const c = config.colorSpace ?? {}, color = [PRIMARIES[c.primaries] ?? 2, TRANSFER[c.transfer] ?? 2, COEFFICIENTS[c.matrix] ?? 2]
  const avc = config.codec.startsWith('avc1')
  const [, profile, level, depth] = config.codec.split('.').map(Number)
  const codec = avc ? box('avcC', new Uint8Array(config.description))
    : full('vpcC', 1, 0, profile, level, depth << 4 | 1 << 1 | (c.fullRange ? 1 : 0), ...color, u16(0))
  const entry = box(avc ? 'avc1' : 'vp09', new Uint8Array(6), u16(1), new Uint8Array(16), u16(width, height), u32(72 * 65536, 72 * 65536, 0), u16(1), new Uint8Array(32), u16(24, 65535),
    codec, box('colr', 'nclx', u16(...color), c.fullRange ? 128 : 0))
  const keys = chunks.flatMap((x, i) => x.key ? [i + 1] : [])
  // Frames that refer to later ones are stored out of order.
  const shifted = chunks.some((x, i) => x.frame !== i)
  const file = box('ftyp', 'isom', u32(512), 'isomiso2', avc ? 'avc1' : 'vp09', 'mp41')
  const moov = start => box('moov',
    full('mvhd', 0, 0, u32(0, 0, scale, length, 65536), u16(256), new Uint8Array(10), MATRIX, new Uint8Array(24), u32(2)),
    box('trak',
      full('tkhd', 0, 3, u32(0, 0, 1, 0, length, 0, 0), u16(0, 0, 0, 0), MATRIX, u32(width * 65536, height * 65536)),
      box('mdia',
        full('mdhd', 0, 0, u32(0, 0, scale, length), u16(0x55c4, 0)),
        full('hdlr', 0, 0, u32(0), 'vide', new Uint8Array(12), 'video\0'),
        box('minf', full('vmhd', 0, 1, new Uint8Array(8)), box('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1))),
          box('stbl',
            full('stsd', 0, 0, u32(1), entry),
            full('stts', 0, 0, u32(1, n, TICKS)),
            ...shifted ? [full('ctts', 1, 0, u32(n), u32s(chunks.flatMap((x, i) => [1, (x.frame - i) * TICKS])))] : [],
            full('stss', 0, 0, u32(keys.length), u32s(keys)),
            full('stsc', 0, 0, u32(1, 1, n, 1)),
            full('stsz', 0, 0, u32(0, n), u32s(chunks.map(x => x.data.length))),
            full('stco', 0, 0, u32(1, start)))))))
  const start = file.length + moov(0).length + 8, size = chunks.reduce((s, x) => s + x.data.length, 8)
  return new Blob([file, moov(start), u32(size), 'mdat', ...chunks.map(x => x.data)], { type: 'video/mp4' })
}
