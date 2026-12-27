"""Offline regression checks. Run python -m pytest tests/test_author_mask.py with NumPy, no BONES data or GPU."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools import author_mask as s

CLIPS = [s.Clip(f'g1/csv/{i}/{n}.csv', n, 121*i + 32) for i, n in enumerate('jecdbaGhif')]
TEXT = b'1110101100'
BITS = np.frombuffer(TEXT, np.uint8) - 48


def indices(rows, body):
    catalog = "".join(c.path + "\n" for c in rows).encode()
    return b"# catalog-sha256 " + hashlib.sha256(catalog).hexdigest().encode() + b"\n" + body


RAW = indices(CLIPS, b"0\n1\n2\n4\n6\n7\n")
EXPECTED = [c for c, bit in zip(CLIPS, BITS) if bit]


def fixture():
    return patch.multiple(s, INDICES=hashlib.sha256(RAW).hexdigest(), CLIPS=6, SEGMENTS=26,
                          FRAMES=sum(c.frames for c in EXPECTED), NAMES=s.fingerprint(c.name for c in EXPECTED))


def store_fixture(d, clips, report):
    state = d / 'states.npy'
    np.save(state, np.zeros((report['frames'], 76), np.float32))
    motions, offset = [], 0
    for c in clips:
        motions.append(dict(name=c.name, filename=c.path, source_frames=c.source, resampled_frames=c.frames,
                            sha256='a'*64, start=offset, end_inclusive=offset + c.frames - 1))
        offset += c.frames
    lib = dict(dataset='bones-studio/seed', revision=s.REVISION, raw_archive_sha256=s.RAW, source_fps=120,
               control_fps=50, state_width=76, dtype='float32', motion_count=len(clips), num_frames=offset,
               motions=motions, states_sha256=s.digest(state))
    path = d / 'library.json'
    path.write_text(json.dumps(lib))
    taxonomy = d / 'curricula' / 'bones_seed_categories.json'
    taxonomy.parent.mkdir()
    encoded = json.dumps([c.name for c in clips], separators=(',', ':')).encode()
    cat = dict(format='bones_categories_v1', library_sha256=s.digest(path), metadata_sha256=s.META,
               motion_names_sha256=hashlib.sha256(encoded).hexdigest(), motion_count=len(clips),
               clip_group_ids=[0]*len(clips), clip_family_ids=[0]*len(clips))
    taxonomy.write_text(json.dumps(cat))
    return lib, cat


class Checks(unittest.TestCase):
    def test_release(self):
        with fixture():
            clips, report = s.resolve(CLIPS, RAW)
            self.assertEqual(clips, EXPECTED)
            self.assertEqual(report["canonical_bits_sha256"], hashlib.sha256(TEXT).hexdigest())
            for wrong in (RAW + b"8\n", TEXT, BITS.tobytes()):
                with self.assertRaises(ValueError):
                    s.resolve(CLIPS, wrong)
            for attr, bad in (("FRAMES", 1), ("NAMES", "b"*64), ("SEGMENTS", 25), ("CLIPS", 5)):
                with patch.object(s, attr, bad), self.assertRaisesRegex(ValueError, "selection"):
                    s.resolve(CLIPS, RAW)

    def test_indices(self):
        for body in (b"", b"0\n0", b"2\n1", b"-1", b"10", b"3,4"):
            with self.assertRaises(ValueError):
                s.read_indices(CLIPS, indices(CLIPS, body))
        for rows in (CLIPS[::-1], CLIPS[1:], CLIPS + CLIPS[:1]):
            with self.assertRaises(ValueError):
                s.read_indices(rows, RAW)
        with self.assertRaisesRegex(ValueError, "catalog"):
            s.read_indices(CLIPS, RAW.replace(b"catalog", b"wrong"))

    def test_store_checkpoint_and_audit(self):
        with fixture():
            clips, report = s.resolve(CLIPS, RAW)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            d = Path(tmp)
            lib, cat = store_fixture(d, clips, report)
            s.verify(d, clips, report)
            checkpoint = d / 'ckpt.npz'
            audit = d / 'audit.json'
            for sha, cfg in ((report['states_sha256'], {}), ('b'*64, {}), (None, {}),
                             (report['states_sha256'], {'bones_limit': 2})):
                np.savez(checkpoint, meta=json.dumps(dict(training_states_sha256=sha, args=cfg)))
                if not cfg and sha == report['states_sha256']:
                    s.check_checkpoint(checkpoint, report)
                else:
                    with self.assertRaises(ValueError):
                        s.check_checkpoint(checkpoint, report)
            row = dict(all=dict(clips=6, ordered_names_sha256=report['ordered_names_sha256']),
                       library_sha256=report['library_sha256'], states_sha256=report['states_sha256'],
                       width=4096, refill_every=10, start_gap=.01)
            audit.write_text(json.dumps(row))
            s.check_audit(audit, report)
            for change in (dict(width=2048), dict(states_sha256='0'*64), dict(subset_of_full_eval={}),
                           dict(all=dict(clips=6, ordered_names_sha256='1'*64))):
                audit.write_text(json.dumps(row | change))
                with self.assertRaises(ValueError):
                    s.check_audit(audit, report)
            path = d / 'curricula' / 'bones_seed_categories.json'
            path.write_text(json.dumps(cat | {'motion_names_sha256': report['ordered_names_sha256']}))
            with self.assertRaisesRegex(ValueError, 'Curriculum'):
                s.verify(d, clips, report)
            path.write_text(json.dumps(cat))
            with (d / 'states.npy').open('ab') as out:
                out.write(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                s.verify(d, clips, report)
            lib['motions'].reverse()
            (d / 'library.json').write_text(json.dumps(lib))
            with self.assertRaisesRegex(ValueError, 'motion metadata'):
                s.verify(d, clips, report)


def test_newton_selection(tmp_path, monkeypatch):
    from tools.eval_bones import verified_selection

    with fixture():
        clips, report = s.resolve(CLIPS, RAW)
    store_fixture(tmp_path, clips, report)
    s.verify(tmp_path, clips, report)
    metadata = tmp_path / 'fixture'
    mask = tmp_path / 'mask'
    mask.write_bytes(RAW)
    monkeypatch.setattr(s, 'catalog', lambda _: CLIPS)
    path = tmp_path / 'selection.json'
    path.write_text(json.dumps(report))
    with fixture():
        assert verified_selection(tmp_path, metadata, mask) == report
        import pytest
        path.write_text(json.dumps(dict(report, states_sha256='0'*64)))
        with pytest.raises(ValueError, match='Selection report'):
            verified_selection(tmp_path, metadata, mask)
        path.write_text(json.dumps(report))
        mask.write_bytes(b'0000000000')
        with pytest.raises(ValueError, match='MimicNow'):
            verified_selection(tmp_path, metadata, mask)

if __name__ == '__main__':
    unittest.main()


def test_training_guard(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pytest
    from xmimic import bones_benchmark as benchmark

    with fixture():
        clips, report = s.resolve(CLIPS, RAW)
        for key in ("INDICES", "NAMES", "CLIPS", "FRAMES", "SEGMENTS"):
            monkeypatch.setattr(benchmark, key, getattr(s, key))
    cfg = SimpleNamespace(bones_store=tmp_path, bones_limit=0, bones_clip_list="")
    motion = SimpleNamespace(names=tuple(c.name for c in clips), num_frames=report["frames"], num_bins=26,
                             library_sha256="b"*64)
    with pytest.raises(ValueError, match="before training"):
        benchmark.check_training_store(cfg, motion)
    report["states_sha256"] = motion.library_sha256
    (tmp_path / "selection.json").write_text(json.dumps(report))
    benchmark.check_training_store(cfg, motion)
    for field, value in (("num_bins", 25), ("num_frames", 21), ("library_sha256", "a"*64),
                         ("names", motion.names[::-1])):
        with patch.object(motion, field, value), pytest.raises(ValueError):
            benchmark.check_training_store(cfg, motion)
    for field, value in (("bones_limit", 6), ("bones_clip_list", "other.txt")):
        with patch.object(cfg, field, value), pytest.raises(ValueError):
            benchmark.check_training_store(cfg, motion)
