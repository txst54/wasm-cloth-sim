// The panel of the pages that fold a crease pattern.
import { start, picker, give, resetButton } from './panel.js'
import { recorder } from '../recording/panel.js'

export function startOrigami(title) {
  start(title, sections => {
    sections.get('Pattern').append(
      picker('or open a .cp file', '.cp,.txt', (name, bytes) => give('custom.cp', bytes)),
      resetButton())
    recorder(sections.get('Fold'))
  })
}
