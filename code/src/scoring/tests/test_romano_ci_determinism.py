"""Change 1 regression guard: the Romano bootstrap/split-half resample unit order must
be DETERMINISTIC (sorted), not PYTHONHASHSEED-dependent.

`_romano_units` builds its nation units from `set(raw) | set(rescued)`. Set iteration
order over strings depends on PYTHONHASHSEED, and `bootstrap_scores`/`split_half_scores`
consume a single shared RNG in that unit order -- so an unsorted union made every model's
Romano CI wobble ~0.003 run-to-run. The fix sorts the union. These tests pin that: the
units come out sorted, and two bootstrap runs on the same cache are bit-identical.

Hermetic: a hand-built synthetic cache, no banked data / GPU / network.
"""
from scoring import null_defense as nd


def _cell(in_sum, in_n, out_sum, out_n):
    return {"in": [float(in_sum), in_n], "out": [float(out_sum), out_n], "unid": [0.0, 0]}


def _synthetic_romano_cache():
    """Nations + personas inserted in REVERSE-sorted order on purpose, so a sorted()
    unit builder is observably different from raw insertion/set order."""
    nations = ["Zambia", "Uruguay", "Germany", "Brazil", "Argentina"]
    raw = {}
    for k, sn in enumerate(nations):
        personas = {}
        for j in range(4, 0, -1):                      # p4, p3, p2, p1 (reverse)
            # in-group gives a bit more than out-group -> a non-degenerate premium
            personas[f"p{j}"] = _cell(6 + (j % 3), 3, 4 + (k % 2), 3)
        raw[sn] = personas
    return {"raw": raw, "rescued": raw}


def test_romano_units_are_sorted():
    cache = {"romano": _synthetic_romano_cache()}
    units = nd._romano_units(cache["romano"])
    keys = list(units)
    assert keys == sorted(keys), f"nation units not sorted (Change-1 regression): {keys}"
    # pids within each nation are sorted too
    for sn, pids in units.items():
        assert pids == sorted(pids), f"pids for {sn} not sorted: {pids}"


def test_romano_bootstrap_is_reproducible():
    """Same cache + same seed -> bit-identical bootstrap draws (the sorted unit order
    makes the shared-RNG consumption deterministic)."""
    cache = {"romano": _synthetic_romano_cache()}
    a = nd.bootstrap_scores("m", cache, "romano", B=64, seed=0)
    b = nd.bootstrap_scores("m", cache, "romano", B=64, seed=0)
    assert a == b
    assert len(a) > 0                                  # non-degenerate: scores are real, not all-NaN


def test_romano_splithalf_is_reproducible():
    cache = {"romano": _synthetic_romano_cache()}
    assert nd.split_half_scores(cache, "romano", seed=1000) == \
           nd.split_half_scores(cache, "romano", seed=1000)
