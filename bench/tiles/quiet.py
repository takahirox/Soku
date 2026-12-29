"""Run one npm benchmark after three quiet intervals on the reference Mac."""
import datetime
import json
import pathlib
import plistlib
import re
import subprocess
import sys
import time


def counters():
    totals = {}

    def visit(entry):
        creator = re.match(r'pid (\d+)', entry.get('IOUserClientCreator', ''))
        if creator:
            pid = int(creator[1])
            for usage in entry.get('AppUsage', []):
                totals[pid] = totals.get(pid, 0) + usage.get('accumulatedGPUTime', 0)
        for child in entry.get('IORegistryEntryChildren', []):
            visit(child)

    for device in plistlib.loads(subprocess.check_output(['ioreg', '-a', '-r', '-c', 'IOAccelerator', '-l'])):
        visit(device)
    if not totals:
        raise RuntimeError('Missing GPU counters')
    return totals


def descendants(pid):
    parents = [list(map(int, line.split())) for line in
               subprocess.check_output(['ps', '-Ao', 'pid=,ppid='], text=True).splitlines()]
    tree = {pid}
    while True:
        children = {child for child, parent in parents if parent in tree}
        if children <= tree:
            return tree
        tree.update(children)


if __name__ == '__main__':
    output, *command = sys.argv[1:]
    # Explicit diagnostics are always excluded from selection, even if
    # outside activity drops during the run.
    diagnostic = command[:1] == ['--excluded']
    if diagnostic:
        command = command[1:]
    bounded = command[:1] == ['--bounded']
    if bounded:
        command = command[1:]
    path = pathlib.Path(output)
    previous = counters()
    samples = []
    runner = None
    while runner is None or runner.poll() is None:
        time.sleep(2)
        now = counters()
        tree = descendants(runner.pid) if runner else set()
        ms = [0, 0]
        for pid, value in now.items():
            ms[int(pid not in tree)] += max(0, value - previous.get(pid, 0)) / 1e6
        previous = now
        samples.append([datetime.datetime.now(datetime.timezone.utc).isoformat(), *[round(t, 2) for t in ms]])
        # After a minute without a quiet start, collect diagnostics only.
        if bounded and not runner and len(samples) >= 30 and max(s[2] for s in samples[-3:]) > 150:
            diagnostic = True
        path.write_text(json.dumps(dict(command=command, excluded=diagnostic, columns=['utc', 'runnerGPUms', 'otherGPUms'],
                                        samples=samples)) + '\n')
        if runner is None and len(samples) >= 3 and (diagnostic or max(s[2] for s in samples[-3:]) <= 150):
            runner = subprocess.Popen(['npm', 'run', *command])
    sys.exit(runner.returncode)
