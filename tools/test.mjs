// Runs the scripts in tests/ and opens every page with both renderers, in a
// headless Chromium that draws on the CPU. CHROMIUM names another browser.
import { chromium } from 'playwright'
import { serve } from './serve.mjs'

const PORT = 5199, PAGES = ['', 'paper/', 'particle/', 'particle_paper/', 'head/', 'garment_designer/', 'body_fit/', 'automaton/', 'paper_wireframe/']
const only = process.argv[2]
const server = serve('site', PORT)
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist', '--no-sandbox'],
})
let failed = 0
async function open(path, run, html) {
  const page = await browser.newPage({ viewport: { width: 480, height: 300 } }), errors = [], logs = []
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()); if (m.type() === 'log') logs.push(...m.text().split('\n')) })
  if (html) await page.route(`**/${path}`, route => route.fulfill({ contentType: 'text/html', body: html }))
  await page.goto(`http://127.0.0.1:${PORT}/${path}`)
  const ready = () => page.waitForFunction(() => document.querySelector('gpu-app')?.app || document.querySelector('gpu-app .error'), null, { timeout: 60000 })
  try { await run(page, errors, logs, ready) } catch (e) { errors.push(String(e)) }
  await page.close()
  return errors
}

for (const name of ['patterns', 'fold', 'contact']) {
  if (only && only !== name) continue
  const errors = await open('test.html', async (page, errors, logs) => {
    let shown = 0
    for (const end = Date.now() + 900000; Date.now() < end && !errors.length;) {
      for (; shown < logs.length; shown++) if (!logs[shown].startsWith('done')) console.log(logs[shown])
      const done = logs.find(l => l.startsWith('done'))
      if (done) { failed += +done.slice(5); return }
      await page.waitForTimeout(200)
    }
    throw new Error('did not finish')
  }, `<script type="module" src="/lib/wgpudl/dist/wgpudl.js"></script><gpu-app src="/test-${name}.gpu"></gpu-app>`)
  if (errors.length) { failed++; console.log(`FAILED ${name}: ${errors[0]}`) }
}
for (const path of PAGES) {
  if (only && only !== 'pages' && only !== path) continue
  const errors = await open(path, async (page, errors, logs, ready) => {
    await ready()
    await page.waitForTimeout(3000)
    if (await page.evaluate(() => { const a = document.querySelector('gpu-app').app; return a.params().includes('renderer') && (a.set('renderer', 1), true) })) await page.waitForTimeout(6000)
    if (await page.evaluate(() => !document.querySelector('gpu-app').app || !!document.querySelector('gpu-app .error'))) errors.push('the script stopped')
  })
  if (errors.length) failed++
  console.log(errors.length ? `FAILED page /${path}: ${errors[0]}` : `ok page /${path}`)
}
await browser.close()
server.close()
process.exit(failed ? 1 : 0)
