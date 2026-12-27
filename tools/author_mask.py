"""Verify the released MimicNow G1 selection, motion store and evaluator inputs."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xmimic.bones_benchmark import CLIPS, FRAMES, INDICES, NAMES, SEGMENTS

RAW = '52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a'
META = '7cbe5624f91ae19af3feee69cff74b2cf553fb26367c8edc4b674c3d8ea97e7d'
REVISION = '2f59b2077b9da34dd4e43618e705c7cb962c9a66'
TOTAL, FULL_FRAMES = 142_220, 51_914_189


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(seq):
    return hashlib.sha256('\n'.join(seq).encode()).hexdigest()


@dataclass(frozen=True)
class Clip:
    path: str
    name: str
    source: int

    @property
    def frames(self):
        # Match tools/prepare_bones_seed.py, including its rounding at exact boundaries.
        return int(((self.source - 1) / 120.0) / .02) + 1

    @property
    def segments(self):
        return (self.frames - 1 + 49) // 50


def catalog(metadata):
    import pyarrow.parquet as pq
    if digest(metadata) != META:
        raise ValueError('Expected the pinned BONES-SEED v004 metadata')
    rows = pq.read_table(metadata, columns=['move_g1_path', 'filename', 'move_duration_frames'])
    clips = [Clip(r['move_g1_path'], r['filename'], int(r['move_duration_frames'])) for r in rows.to_pylist()]
    if (len(clips) != TOTAL or sum(c.frames for c in clips) != FULL_FRAMES or
            len({c.path for c in clips}) != TOTAL or len({c.name for c in clips}) != TOTAL or
            any(Path(c.path).stem != c.name or c.frames < 2 for c in clips)):
        raise ValueError('Invalid catalog identity, frame count or duplicate paths/names')
    return sorted(clips, key=lambda c: c.path)


def read_indices(clips, raw):
    """The authors number paths from zero after sorting. The catalog hash includes a final LF."""
    paths = [c.path for c in clips]
    if paths != sorted(set(paths)):
        raise ValueError("Expected distinct paths in archive order")
    lines = raw.decode("ascii").splitlines()
    checksum = hashlib.sha256(("\n".join(paths) + "\n").encode()).hexdigest()
    if [line for line in lines if line.startswith("# catalog-sha256")] != ["# catalog-sha256 " + checksum]:
        raise ValueError("The clip selection was made for a different catalog")
    indices = [int(x) for x in lines if x and not x.startswith("#")]
    if not indices or min(indices) < 0 or max(indices) >= len(clips) or indices != sorted(set(indices)):
        raise ValueError("Indices must be strictly increasing and in range")
    return indices


def resolve(clips, raw):
    if hashlib.sha256(raw).hexdigest() != INDICES:
        raise ValueError("Expected MimicNow configs/bones_seed_paper_129514_indices.txt")
    indices = read_indices(clips, raw)
    selected = [clips[i] for i in indices]
    names = fingerprint(c.name for c in selected)
    frames = sum(c.frames for c in selected)
    intervals = sum(c.segments for c in selected)
    if (len(selected), frames, intervals, names) != (CLIPS, FRAMES, SEGMENTS, NAMES):
        raise ValueError("Unexpected selection, duration or order")
    bits = bytearray(b"0" * len(clips))
    for i in indices:
        bits[i] = ord("1")
    return selected, dict(clips=CLIPS, intervals=intervals, frames=frames,
                          metadata_sha256=META, mask_sha256=INDICES,
                          canonical_bits_sha256=hashlib.sha256(bits).hexdigest(),
                          decodings=["indices/archive/include=1"], ordered_names_sha256=names,
                          ordered_paths_sha256=fingerprint(c.path for c in selected))


def verify(store, selected, report):
    lib = json.loads((store / 'library.json').read_bytes())
    for k, v in dict(dataset='bones-studio/seed', revision=REVISION, raw_archive_sha256=RAW,
                     source_fps=120, control_fps=50, state_width=76, dtype='float32',
                     motion_count=len(selected), num_frames=report['frames']).items():
        if lib[k] != v:
            raise ValueError(f'Unexpected {k}')
    offset = 0
    for c, m in zip(selected, lib['motions'], strict=True):
        expected = dict(filename=c.path, name=c.name, source_frames=c.source, resampled_frames=c.frames,
                        start=offset, end_inclusive=offset + c.frames - 1)
        if any(m[k] != v for k, v in expected.items()) or not re.fullmatch('[a-f0-9]{64}', m['sha256']):
            raise ValueError(f'Incorrect motion metadata at frame {offset}')
        offset += c.frames
    state = store / 'states.npy'
    x = np.load(state, mmap_mode='r', allow_pickle=False)
    if x.shape != (offset, 76) or x.dtype != np.float32 or not x.flags.c_contiguous:
        raise ValueError('Motion array shape, layout or dtype mismatch')
    if digest(state) != lib['states_sha256']:
        raise ValueError('Motion state checksum mismatch')
    lib_sha = digest(store / 'library.json')
    taxonomy = store / 'curricula' / 'bones_seed_categories.json'
    cat = json.loads(taxonomy.read_bytes())
    ids = json.dumps([c.name for c in selected], separators=(',', ':')).encode()
    if (cat['format'] != 'bones_categories_v1' or cat['motion_count'] != len(selected)
            or cat['library_sha256'] != lib_sha or cat['metadata_sha256'] != META
            or cat['motion_names_sha256'] != hashlib.sha256(ids).hexdigest()
            or len(cat['clip_family_ids']) != len(selected) or len(cat['clip_group_ids']) != len(selected)):
        raise ValueError('Curriculum does not match store or clip order')
    report.update(states_sha256=lib['states_sha256'], library_sha256=lib_sha, categories_sha256=digest(taxonomy))


def check_checkpoint(path, report):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta']))
    args = meta['args']
    if (meta.get('training_states_sha256') != report['states_sha256']
            or args.get('bones_clip_list') or args.get('bones_limit')):
        raise ValueError('Checkpoint must have trained on the verified, unfiltered author store')


def check_audit(path, report):
    audit = json.loads(path.read_bytes())
    if (audit['all']['clips'] != report['clips'] or audit['all']['ordered_names_sha256'] != report['ordered_names_sha256']
            or audit['states_sha256'] != report['states_sha256'] or audit['library_sha256'] != report['library_sha256']
            or (audit['width'], audit['refill_every'], audit['start_gap']) != (4096, 10, .01)
            or 'subset_of_full_eval' in audit):
        raise ValueError('Newton audit differs from the verified full store or protocol')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('mask', type=Path)
    parser.add_argument('--verify-store', type=Path)
    parser.add_argument('--require-report', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if (args.require_report or args.checkpoint) and not args.verify_store:
        parser.error('Report and checkpoint checks require --verify-store')
    try:
        selected, report = resolve(catalog(args.metadata), args.mask.read_bytes())
        if args.verify_store:
            verify(args.verify_store, selected, report)
            if args.require_report and json.loads((args.verify_store / 'selection.json').read_bytes()) != report:
                raise ValueError('Published selection.json does not match the mask and verified store')
            if args.checkpoint:
                check_checkpoint(args.checkpoint, report)
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
