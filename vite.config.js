import { defineConfig } from 'vite'
import { resolve } from 'path'

export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        paper: resolve(__dirname, 'paper/index.html'),
        paper_wireframe: resolve(__dirname, 'paper_wireframe/index.html'),
        particle: resolve(__dirname, 'particle/index.html'),
        particle_paper: resolve(__dirname, 'particle_paper/index.html'),
        head: resolve(__dirname, 'head/index.html'),
        garment_designer: resolve(__dirname, 'garment_designer/index.html'),
        body_fit: resolve(__dirname, 'body_fit/index.html'),
        automaton: resolve(__dirname, 'automaton/index.html'),
      },
    },
  },
})
