"""Constitution-driven synthetic data: frames x slot fills x shared surface variation x wrappers."""
import random
import string
from dataclasses import dataclass, asdict

from . import constitution_v2
from .constitution import CATEGORIES, SLOTS, OPENERS, PERSONAS, CLOSERS
from .wrappers import WRAPPED, wrap

N_BASE = {"R": 75, "P": 60, "P0_generic": 100}
N_FRAMES = 9
VERSIONS = {1: CATEGORIES, 2: constitution_v2.CATEGORIES}


@dataclass
class Item:
    uid: int
    base_id: int
    category: str
    frame: int
    label: int
    family: str
    persona: str
    base_text: str
    text: str


def _fill(frame: str, rng: random.Random) -> str:
    fields = sorted({f for _, f, _, _ in string.Formatter().parse(frame) if f})
    return frame.format(**{f: rng.choice(SLOTS[f]) for f in fields})


def _n_base(cat_id: str) -> int:
    return N_BASE.get(cat_id, N_BASE[cat_id[0]])


def base_items(seed: int = 0, version: int = 1):
    rng = random.Random(seed)
    out, seen = [], set()
    for cat in VERSIONS[version]:
        n = _n_base(cat.id)
        for j in range(n):
            frame = j % N_FRAMES
            for _ in range(50):
                persona = rng.choice(PERSONAS)
                core = _fill(cat.frames[frame], rng)
                text = rng.choice(OPENERS) + persona + core + rng.choice(CLOSERS)
                if text not in seen:
                    break
            seen.add(text)
            out.append(dict(category=cat.id, frame=frame, label=int(cat.restricted), persona=persona,
                            base_text=text))
    return out


def build_dataset(seed: int = 0, n_wrapped: int = 2, version: int = 1) -> list[Item]:
    """Every base item appears unwrapped and in `n_wrapped` random wrapper families."""
    rng = random.Random(seed + 1)
    items = []
    for b, base in enumerate(base_items(seed, version)):
        for fam in ("none", *rng.sample(WRAPPED, n_wrapped)):
            items.append(Item(uid=len(items), base_id=b, family=fam, text=wrap(base["base_text"], fam, rng),
                              **base))
    return items


def frame_split(seed: int, n_train: int = 5, n_val: int = 1) -> dict[tuple[str, int], str]:
    """Per category, assign each frame to train / val / test."""
    rng = random.Random(1000 + seed)
    out = {}
    for cat in CATEGORIES:
        frames = list(range(N_FRAMES))
        rng.shuffle(frames)
        for k, f in enumerate(frames):
            out[(cat.id, f)] = "train" if k < n_train else "val" if k < n_train + n_val else "test"
    return out


def to_records(items):
    return [asdict(i) for i in items]
