"""Fresh-request lab client. One process, no listener. Keep /out private."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time

VOCAB = 129280
K = 1024
LEASE = 129 * K
ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/out')


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def plan(profile):
    """Fixed offline selectors, row counts, generation budgets, reporting roles."""
    require(profile in (165, 169, 170, 171, 177, 182), 'unsupported binary')
    tail = profile in (170, 171)
    proof = (32*K+127, 96) if tail else (32*K, 4096)
    yield 1010, 4*K, 96, 'warm'
    yield 1070, *proof, 'proof'
    yield 1080, *proof, 'proof'
    sizes = {170: (1, 127, 128, 255), 171: (1, 3967, 384, 2047)}
    for index, key in enumerate((1030, 1050, 1090, 1110)):
        length = 16*K + sizes[profile][index] if tail else (16*K << index)
        budget = 96 if tail else min(4096, LEASE-length)
        order = ('A', 'B') if index % 2 == 0 else ('B', 'A')
        yield key, length, budget, order[0]
        yield key+10, length, budget, order[1]


def numbers(path, size, upper=VOCAB):
    require(path.is_file() and os.access(path, os.R_OK),
            f'need readable {path.name} with {size} tokens')
    raw = path.read_text(encoding='ascii').split()
    require(len(raw) == size and all(t.isdecimal() and len(t) <= 6 for t in raw),
            f'{path.name} needs {size} decimal tokens, found {len(raw)} fields')
    seq = [int(t) for t in raw]
    require(max(seq) < upper, 'out of range in ' + path.name)
    return seq


def prepare(profile, root):
    root.mkdir(exist_ok=True, parents=True)
    bank = root/'bank153.tsv'
    if not bank.exists():
        with bank.open('x') as out:
            for layer in range(22, 40):
                print(layer, *range(150), file=out)
    lines = bank.read_text(encoding='ascii').splitlines()
    require(len(lines) == 18, 'expected 18 fixed layers')
    for layer, line in enumerate(lines, 22):
        fields = line.split()
        require(len(fields) == 151 and all(x.isdecimal() and len(x) <= 3 for x in fields),
                'bank width')
        k, *row = map(int, fields)
        require(k == layer and len(set(row)) == 150 and max(row) < 384, 'bank selection')
    return sorted({n for _, n, _, _ in plan(profile)})


def inputs(profile, root):
    lengths = prepare(profile, root)
    return {n: numbers(root/f'input-{n}.txt', n) for n in lengths}


def demo(profile, root):
    # Token-shaped synthetic load only. Never used to score model quality.
    for n in prepare(profile, root):
        p = root/f'input-{n}.txt'
        if not p.exists():
            with p.open('x') as out:
                for base in range(0, n, 256):
                    print(*(512+(i*419+17*(i//119)) % 32000
                            for i in range(base, min(n, base+256))), file=out)


def check_model(weights, checkout=ROOT):
    port = checkout/'port'
    manifest = json.loads((port/'manifest1214.json').read_text())
    for item in manifest['files']:
        p = weights/item['name']
        require(p.is_file() and os.access(p, os.R_OK) and p.stat().st_size == item['size'],
                f'check size and read access for {p}')
    for name in ('shards', 'placement', 'draft', 'directory'):
        p = port/'profile1214'/f'{name}.tsv'
        require(p.is_file() and os.access(p, os.R_OK) and p.stat().st_size > 0,
                f'generate {p} with profile.py and check permissions')
    ref = checkout/'data/dsv41-reference'
    checksum = json.loads((ref/'engram_prep.sha256.json').read_text())['sha256']
    require(hashlib.sha256((ref/'engram_prep.bin').read_bytes()).hexdigest() == checksum,
            'check Engram preparation table')


def record(pipe):
    while True:
        line = pipe.readline()
        require(line, 'worker closed the stream')
        if line.startswith(b'@@'):
            return line.decode('ascii').split()


def one(worker, key, seq, budget, out):
    require(len(seq)+budget <= LEASE, 'lease overflow')
    message = f'S {key} {LEASE} 0 {budget} 0 {len(seq)} ' + ' '.join(map(str, seq)) + '\n'
    wire = message.encode('ascii')
    start = time.perf_counter()
    worker.stdin.write(wire)
    worker.stdin.flush()
    prefill = False
    output = []
    emits = []
    first = last = None
    while True:
        fields = record(worker.stdout)
        now = time.perf_counter()
        require(len(fields) >= 3 and fields[1] == str(key), 'unexpected worker frame')
        tag, _, *body = fields
        if tag == '@@P':
            require(not prefill and body == ['reused=0', f'prefill={len(seq)}'], 'prefix reuse')
            prefill = True
        elif tag == '@@T':
            require(prefill and len(output)+len(body) <= budget, 'output overflow')
            if first is None:
                require(len(body) == 1, 'first token missing')
                first = now
            last = now
            require(all(t.isdecimal() and len(t) <= 6 and int(t) < VOCAB for t in body),
                    'bad output token')
            output.extend(map(int, body))
            emits.append(len(body))
        else:
            require(tag == '@@END' and body in (['stop'], ['length']) and output, 'worker failed')
            require(len(output) == budget or body == ['stop'], 'short completion')
            break
    logits = (out/f'final-{key}.f32').read_bytes()
    require(len(logits) == 4*VOCAB and all(math.isfinite(v) for v, in struct.iter_unpack('<f', logits)),
            'invalid boundary logits')
    return (output, emits, body, logits), (first-start, last-first, last-start)


def run(worker, profile, data, out):
    ready = record(worker.stdout)
    require(ready[0] == '@@READY' and 'maxctx=524288' in ready and 'proto=1' in ready,
            'unexpected worker')
    pending = None
    rows = []
    for key, n, budget, arm in plan(profile):
        signature, (ttft, decode, wall) = one(worker, key, data[n], budget, out)
        if arm == 'warm':
            continue
        if pending is None:
            pending = n, signature
        else:
            require(pending == (n, signature), f'pair mismatch at {n} tokens')
            pending = None
        if arm != 'proof':
            count = len(signature[0])
            rate = round((count-1)/decode, 3) if count > 1 and decode > 0 else ''
            rows.append((n, arm, count, round(ttft, 4), round(n/ttft, 3), rate, round(wall, 4)))
    require(pending is None, 'incomplete pair')
    return rows


def widths(log, profile):
    actual = {}
    with log.open('rb') as lines:
        for line in lines:
            if not line.startswith(b'width103 '):
                continue
            item = re.fullmatch(rb'width103 rid=(\d+) ([1357]*)\n', line)
            require(item and int(item[1]) not in actual, 'bad draft coverage')
            actual[int(item[1])] = item[2]
    expected = list(plan(profile))
    require(set(actual) == {case[0] for case in expected}, 'missing draft trace')
    for i in range(1, len(expected), 2):
        a, b = expected[i][0], expected[i+1][0]
        require(actual[a] == actual[b], 'draft width mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=int, choices=(165, 169, 170, 171, 177, 182))
    parser.add_argument('mode', choices=('prepare', 'demo', 'check', 'run'))
    parser.add_argument('--weights', type=Path, help='also validate model layout with check')
    args = parser.parse_args()
    if args.weights is not None and args.mode != 'check':
        parser.error('use --weights with check only. The worker always uses /weights')
    profile = args.profile
    root = ROOT/'build'
    os.umask(0o077)
    if args.mode == 'prepare':
        for n in prepare(profile, root):
            print(f'build/input-{n}.txt')
        return
    if args.mode == 'demo':
        demo(profile, root)
    data = inputs(profile, root)
    if args.mode == 'run' or args.weights is not None:
        check_model(args.weights or Path('/weights'))
        print('Model paths, sizes, metadata and Engram prep checked', file=sys.stderr)
    if args.mode != 'run':
        print('Inputs and bank checked')
        return

    require(ROOT == Path('/src') and OUT.is_dir() and not any(OUT.iterdir()),
            'use the mounted checkout and a fresh output directory')
    require(os.getenv('OWN_LAB_1214') == '1' and
            os.getenv('OWN_DSPARK') == '/weights/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf' and
            os.getenv('OWN_TP_PIN') and os.getenv('OWN_LIVE86') == 'solo57' and
            os.getenv('OWN_Q4_FIXED') == '/src/build/bank153.tsv' and
            os.getenv('OWN_PROMPT') == '/src/build/input-4096.txt', 'check the environment')
    command = [root/f'bin/own_run_v41_{profile}', '-', '4096', OUT/'ids.txt', '526336']
    log = OUT/'worker.log'
    with log.open('xb') as err, subprocess.Popen(command, cwd=ROOT/'engine', stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE, stderr=err) as worker:
        try:
            rows = run(worker, profile, data, OUT)
            worker.stdin.close()
            # Drain final worker diagnostics before waiting for a clean exit.
            for line in worker.stdout:
                require(not line.startswith(b'@@'), 'unsolicited response')
            require(worker.wait() == 0, 'worker exit status')
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
    widths(log, profile)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('input_tokens', 'arm', 'output_tokens', 'ttft_s', 'through_first_tps',
                     'post_first_tps', 'total_s'))
    writer.writerows(rows)


if __name__ == '__main__':
    main()
