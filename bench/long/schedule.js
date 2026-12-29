// Each slot opens a new model. The second Chrome slot runs exactly the
// same code and workload as the baseline to expose within-block drift.
export function schedule(size, context) {
  const engines = ['dawn', 'chrome', 'control']
  if (context === 4096 && ['7', '14'].includes(size)) {
    engines.push('wllama')
    if (size === '7') engines.push('webllm')
  }
  return [engines, [...engines].reverse()].flatMap((order, index) =>
    order.map(slot => ({ slot, block: index + 1, engine: slot === 'control' ? 'chrome' : slot })))
}
