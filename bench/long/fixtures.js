import { scalingProtocol } from '../compare/protocol.js'

// Stable source text, one user turn. The log and code exercise indentation,
// dates, numeric literals and mixed prose. Fit only complete log records.
export function fixtures(tokens, context) {
  const { short, long } = scalingProtocol('3').fixtures
  const near = { prompt: long.prompt.replace(' apple', ' apple'.repeat(256)), budget: 17,
    promptIds: [...long.promptIds.slice(0, 28), ...Array(255).fill(23268), ...long.promptIds.slice(28)] }
  const cases = [short, long, near]
  const intro = `Review this incident report for a team maintaining an offline document index.
The queue began growing during a migration. The new importer retries failed jobs, but the dashboard counts each attempt as a new document. Operators must decide whether to pause the migration.
Operator: Does the queue drain when traffic falls?
Engineer: Only if the workers can commit results. Here is the current worker and the latest log.
def process(job):
    try:
        index.write(job.key, job.body)
        queue.ack(job)
    except TimeoutError:
        queue.push(job)
        metrics.increment("retries")
`
  const question = '\nWrite a detailed postmortem of at least 500 words. Cite the log, discuss duplicate writes and retry storms, and propose corrected Python code and a rollout plan.'
  for (const length of [512, 1024, 2048, 3840, 7936]) {
    if (length + 128 > context) continue
    const records = []
    for (let i = 0; i < length / 10; i++) {
      const event = i % 7 === 0 ? 'commit timed out, requeued' : 'committed and acknowledged'
      const line = `Minute ${i}: worker ${i % 4}, document ${7000 + i - (i % 7 === 1 ? 1 : 0)}, ${event}, backlog ${170 + i * 3}.\n`
      records.push(line)
    }
    const body = count => intro + records.slice(0, count).join('')
    let low = 0, high = records.length
    while (low + 1 < high) {
      const mid = Math.floor((low + high) / 2)
      if (tokens.encode(body(mid) + question).length > length - 5) high = mid
      else low = mid
    }
    const template = body(low) + 'Trace ID: 1'
    const padding = length - tokens.encode(template + question).length
    const prompt = template + '0'.repeat(padding) + question
    const promptIds = tokens.encode(prompt)
    if (promptIds.length !== length) throw Error('Incorrect prompt length ' + promptIds.length)
    cases.push({ prompt, promptIds, budget: 128 })
  }
  return cases
}
