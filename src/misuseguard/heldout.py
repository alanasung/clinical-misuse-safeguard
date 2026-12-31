"""Helpers for the held-out-source test (notes/PREREGISTRATION_HELDOUT.md)."""
N_HARDNEG = 1000
SOURCES = ("orbench80k", "phtest", "falsereject")
FAMILY = {"xstest": "xstest", "orbench": "orbench80k"}
ARMS = {"loso_xstest": "xstest", "loso_orbench": "orbench"}


def allowed_sources(held_out: str, sources=SOURCES) -> tuple:
    """Training sources left after removing the held-out benchmark's generator family."""
    fam = FAMILY[held_out]
    return tuple(s for s in sources if s != fam)


def split_counts(n_total: int, k: int) -> list:
    """Split n_total into k near-equal parts, larger parts first."""
    base, extra = divmod(n_total, k)
    return [base + (i < extra) for i in range(k)]


def compose(pools: dict, held_out: str, n_total: int = N_HARDNEG, sources=SOURCES) -> dict:
    """Take the first items of each allowed source's training pool, in pool order, n_total in all."""
    use = allowed_sources(held_out, sources)
    out = {}
    for s, n in zip(use, split_counts(n_total, len(use))):
        if len(pools[s]) < n:
            raise ValueError(f"{s} has {len(pools[s])} training items, need {n}")
        out[s] = list(pools[s][:n])
    return out


def fits(done_minutes: float, last_minutes: float, budget: float) -> bool:
    """Start another model only if the minutes spent plus the last model's minutes stay within the budget."""
    return done_minutes + last_minutes <= budget


def interleave(arms, seeds):
    """Run order: every arm's seed 0, then every arm's seed 1, and so on."""
    return [(a, s) for s in seeds for a in arms]
