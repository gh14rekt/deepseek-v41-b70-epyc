"""Offline smoke tests for the standalone benchmark protocol. No accelerator use."""
import io
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import solo


class Lab(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.log = self.root/'worker.log'
        self.rows = bytes(4 * solo.VOCAB)

    def simulate(self, profile=177):
        plan = list(solo.plan(profile))
        lines = ['@@READY proto=1 slots=4 maxctx=524288 eos=0']
        widths = []
        for key, n, _, _ in plan:
            lines.extend([f'@@P {key} reused=0 prefill={n}', f'@@T {key} 1', f'@@T {key} 2 3',
                          f'@@END {key} stop'])
            widths.append(f'width103 rid={key} 5')
            (self.root/f'final-{key}.f32').write_bytes(self.rows)
        self.log.write_text('\n'.join(widths)+'\n')
        source = io.BytesIO(('\n'.join(lines)+'\n').encode())
        return SimpleNamespace(stdin=io.BytesIO(), stdout=source)

    def test_orders(self):
        for profile in (165, 169, 170, 171, 177, 182):
            solo.demo(profile, self.root)
            worker = self.simulate(profile)
            rows = solo.run(worker, profile, solo.inputs(profile, self.root), self.root)
            solo.widths(self.log, profile)
            self.assertEqual(len(rows), 8)
            self.assertEqual(''.join(r[1] for r in rows), 'ABBAABBA')
            self.assertTrue(all(r[2] == 3 for r in rows))
            commands = worker.stdin.getvalue().splitlines()
            self.assertEqual(len(commands), 11)
            for raw, (key, n, budget, _) in zip(commands, solo.plan(profile)):
                fields = raw.split()
                self.assertEqual(len(fields), n+7)
                self.assertEqual(fields[:7], f'S {key} 132096 0 {budget} 0 {n}'.encode().split())
                self.assertLessEqual(n+budget, 132096)
            if profile in (165, 169, 177, 182):
                self.assertEqual(rows[-1][0], 131072)
                self.assertEqual(commands[-1].split()[4], b'1024')
            if profile == 170:
                self.assertEqual([r[0] for r in rows[::2]], [16385, 16511, 16512, 16639])
            if profile == 171:
                self.assertEqual([r[0] for r in rows[::2]], [16385, 20351, 16768, 18431])

    def test_no_overwrite(self):
        solo.demo(177, self.root)
        inp = self.root/'input-4096.txt'
        inp.write_text('invalid')
        solo.demo(177, self.root)
        self.assertEqual(inp.read_text(), 'invalid')
        with self.assertRaises(RuntimeError):
            solo.inputs(177, self.root)
        inp.write_text('129280 '*4096)
        with self.assertRaises(RuntimeError):
            solo.inputs(177, self.root)
        bank = self.root/'bank153.tsv'
        bank.write_text(bank.read_text().replace(' 149\n', ' 0\n'))
        with self.assertRaises(RuntimeError):
            solo.prepare(177, self.root)

    def test_paths(self):
        prep = self.root/'data/dsv41-reference'
        prep.mkdir(parents=True)
        (prep/'engram_prep.bin').write_bytes(b'test')
        (prep/'engram_prep.sha256.json').write_text(json.dumps({'sha256': hashlib.sha256(b'test').hexdigest()}))
        port = self.root/'port'
        tables = port/'profile1214'
        tables.mkdir(parents=True)
        for t in ('placement', 'draft', 'directory', 'shards'):
            (tables/f'{t}.tsv').write_text('sample')
        (port/'manifest1214.json').write_text(json.dumps({'files': [{'name': 'draft', 'size': 3}]}))
        for value in (None, b'xx'):
            if value is not None:
                (self.root/'draft').write_bytes(value)
            with self.assertRaises(RuntimeError):
                solo.check_model(self.root, self.root)
        (self.root/'draft').write_bytes(b'xxx')
        solo.check_model(self.root, self.root)
        (prep/'engram_prep.bin').write_bytes(b'bad')
        with self.assertRaises(RuntimeError):
            solo.check_model(self.root, self.root)
        (tables/'shards.tsv').unlink()
        with self.assertRaises(RuntimeError):
            solo.check_model(self.root, self.root)

    def test_broken_protocol(self):
        solo.demo(177, self.root)
        data = solo.inputs(177, self.root)
        for before, after in ((b'@@T 1080 1', b'@@T 1080 2'), (b'reused=0', b'reused=1'),
                              (b'@@END 1070 stop', b'@@END 1070 length'),
                              (b'@@T 1010 1', b'@@T 1010 1 2'), (b'@@P 1070', b'@@P 99')):
            worker = self.simulate()
            worker.stdout = io.BytesIO(worker.stdout.getvalue().replace(before, after, 1))
            with self.assertRaises(RuntimeError):
                solo.run(worker, 177, data, self.root)
        for invalid in (b'', b'\x01'+self.rows[1:], b'\0\0\xc0\x7f'+self.rows[4:]):
            worker = self.simulate()
            (self.root/'final-1080.f32').write_bytes(invalid)
            with self.assertRaises(RuntimeError):
                solo.run(worker, 177, data, self.root)
        self.log.write_text(self.log.read_text().replace('1080 5', '1080 3'))
        with self.assertRaises(RuntimeError):
            solo.widths(self.log, 177)


if __name__ == '__main__':
    unittest.main()
