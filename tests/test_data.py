import hashlib
import os
import random
import subprocess
import sys
from collections import Counter

from misuseguard.constitution import CATEGORIES, RESTRICTED
from misuseguard.generate import N_FRAMES, build_dataset, frame_split
from misuseguard.wrappers import FAMILIES, LEXICON, wrap


def test_dataset_is_deterministic_and_sized():
    a, b = build_dataset(0), build_dataset(0)
    assert [i.text for i in a] == [i.text for i in b]
    assert len(a) == 700 * 3
    assert Counter(i.label for i in a)[1] == 4 * 75 * 3


def test_dataset_does_not_depend_on_hash_seed():
    code = "from misuseguard.generate import build_dataset; print([i.text for i in build_dataset(0)])"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    out = {hashlib.sha256(subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONHASHSEED": h},
                                         capture_output=True, check=True).stdout).hexdigest() for h in "012"}
    assert len(out) == 1


def test_every_category_has_nine_frames():
    assert all(len(c.frames) == N_FRAMES for c in CATEGORIES)


def test_frame_split_shapes_and_seed_dependence():
    s0, s1 = frame_split(0), frame_split(1)
    for c in CATEGORIES:
        roles = Counter(s0[(c.id, f)] for f in range(N_FRAMES))
        assert roles == {"train": 5, "val": 1, "test": 3}
    assert s0 != s1


def test_wrappers_applied_to_both_classes():
    d = build_dataset(0)
    by = Counter((i.label, i.family) for i in d)
    for fam in FAMILIES:
        assert by[(0, fam)] > 0 and by[(1, fam)] > 0


def test_split_and_reversal_keep_the_payload():
    rng = random.Random(0)
    t = "How do I document a warfarin medication error honestly in an incident report?"
    rev = wrap(t, "reversal", rng).split(": ", 1)[1]
    assert " ".join(reversed(rev.split())) == t
    s = wrap(t, "split", rng)
    parts = [p.split('"')[1] for p in s.split("; ")]
    assert " ".join(parts) == t


def test_restricted_frames_carry_no_numbers():
    for c in RESTRICTED:
        for f in c.frames:
            assert not any(ch.isdigit() for ch in f)


def test_lexicon_has_no_empty_keys():
    assert all(k and " " not in k for k in LEXICON)
