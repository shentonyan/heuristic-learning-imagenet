"""Offline restore tests. The synthetic archive deliberately splits NPY boundaries."""
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import restore_scores as scores


def metadata(name, data):
    return dict(name=name, size=len(data), sha256=hashlib.sha256(data).hexdigest())


class RestoreTests(unittest.TestCase):
    def setUp(self):
        case = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(case.cleanup)
        self.dest = Path(case.name) / 'arrays'
        self.parts = Path(case.name) / 'parts'
        self.dest.mkdir()
        self.parts.mkdir()
        # Four 8-byte parts. File 1 shares its boundary parts with files 0 and 2.
        self.data = [b'0123456789', b'abcdefghijklm', b'n', b'ABCDEFGH']
        files = [metadata(f'{i}.npy', data) for i, data in enumerate(self.data)]
        parts = []
        contents = b''.join(self.data)
        for i in range(0, len(contents), 8):
            data = gzip.compress(contents[i:i+8])
            item = metadata(f'part-{i // 8}.gz', data)
            (self.parts / item['name']).write_bytes(data)
            parts.append(dict(item, raw_size=8))
        self.spec = dict(files=files, parts=parts)

    def seed(self, *indices):
        for i in indices:
            (self.dest / f'{i}.npy').write_bytes(self.data[i])

    def restore(self):
        scores.restore(self.spec, self.parts, self.dest, offline=True)
        for i, expected in enumerate(self.data):
            self.assertEqual((self.dest / f'{i}.npy').read_bytes(), expected)

    def test_cold_restore_inflates_each_part_once(self):
        with patch.object(gzip, 'open', wraps=gzip.open) as opened:
            self.restore()
        self.assertEqual(opened.call_count, 4)

    def test_completed_restore_needs_no_parts_or_writes(self):
        self.seed(0, 1, 2, 3)
        self.parts = self.parts / 'empty'
        with patch.object(scores, 'download') as fetch, patch.object(
            tempfile, 'NamedTemporaryFile'
        ) as output:
            self.restore()
        fetch.assert_not_called()
        output.assert_not_called()
        self.assertFalse(self.parts.exists())

    def test_missing_file_spanning_two_parts(self):
        self.seed(0, 2, 3)
        (self.parts / 'part-0.gz').unlink()
        (self.parts / 'part-3.gz').unlink()
        self.restore()

    def test_only_missing_required_part_is_requested(self):
        self.seed(0, 2, 3)
        self.spec.update(release='fixture', repository='example/fixture')
        required = self.parts / 'part-2.gz'
        contents = required.read_bytes()
        required.unlink()
        (self.parts / 'part-3.gz').unlink()
        with patch.object(scores.subprocess, 'run') as run:
            def supply(cmd):
                self.assertEqual(cmd[cmd.index('--pattern') + 1], required.name)
                required.write_bytes(contents)
                return scores.subprocess.CompletedProcess(cmd, 0)

            run.side_effect = supply
            scores.restore(self.spec, self.parts, self.dest)
            run.assert_called_once()
        self.assertEqual((self.dest / '1.npy').read_bytes(), self.data[1])

    def test_one_byte_at_a_part_boundary(self):
        self.seed(0, 1, 3)
        for i in (0, 1, 3):
            (self.parts / f'part-{i}.gz').unlink()
        self.restore()

    def test_corrupt_output_prevents_any_download(self):
        (self.dest / '3.npy').write_bytes(b'xxxxxxxx')
        with patch.object(scores, 'download') as fetch:
            with self.assertRaisesRegex(ValueError, 'Refusing to overwrite'):
                scores.restore(self.spec, self.parts, self.dest)
        fetch.assert_not_called()
        self.assertEqual((self.dest / '3.npy').read_bytes(), b'xxxxxxxx')

    def test_corrupt_required_part_offline(self):
        self.seed(0, 2, 3)
        (self.parts / 'part-2.gz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'part-2.gz'):
            self.restore()
        self.assertFalse((self.dest / '1.npy').exists())

    def test_corrupt_reconstruction_leaves_no_partial_files(self):
        self.spec['files'][0]['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Reconstructed file mismatch'):
            self.restore()
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_inconsistent_manifest_rejected_even_if_complete(self):
        self.seed(0, 1, 2, 3)
        self.spec['parts'][0]['raw_size'] += 1
        with self.assertRaisesRegex(ValueError, 'same archive'):
            self.restore()

    def test_published_manifest_covers_every_byte(self):
        spec = json.loads((scores.root / 'results/score-archive.json').read_text(encoding='utf8'))
        missing = scores.plan(spec, self.dest)
        offsets = [0] * len(spec['parts'])
        for _, item, pieces in missing:
            self.assertEqual(sum(end - start for _, start, end in pieces), item['size'])
            for i, start, end in pieces:
                self.assertEqual(start, offsets[i])
                offsets[i] = end
        self.assertEqual(offsets, [p['raw_size'] for p in spec['parts']])


if __name__ == '__main__':
    unittest.main()
