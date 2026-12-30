// A static server for development: node tools/serve.mjs [folder] [port]
import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { pathToFileURL } from 'node:url'

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.wasm': 'application/wasm', '.json': 'application/json' }
export function serve(folder = 'site', port = 5173) {
  return createServer(async (request, response) => {
    try {
      let path = join(folder, normalize(decodeURIComponent(new URL(request.url, 'http://x').pathname)))
      // Tests import the modules of the site, which must be below their folder.
      const test = /(?:^|\/)test-(\w+)\.gpu$/.exec(path)
      if (test) path = `tests/${test[1]}.gpu`
      if ((await stat(path)).isDirectory()) path = join(path, 'index.html')
      const data = await readFile(path)
      response.writeHead(200, { 'Content-Type': TYPES[extname(path)] ?? 'text/plain', 'Cache-Control': 'no-store' }).end(data)
    } catch { response.writeHead(404).end('not found') }
  }).listen(port, '127.0.0.1')
}
if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = +(process.argv[3] ?? 5173)
  serve(process.argv[2], port)
  console.log(`http://localhost:${port}`)
}
