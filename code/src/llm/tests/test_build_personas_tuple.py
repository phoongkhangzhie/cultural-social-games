"""Regression test: build_personas returns list[tuple[str, str, object]].

run_gap_b_rerun.py:115 crashed with:
    AttributeError: 'tuple' object has no attribute 'pool'
because the print line used `p.pool` instead of `p[1]`.

The fix: p[1] is the pool field in the (persona_id, pool, Respondent) tuple.
"""
import pytest
from llm.run_single_shot import build_personas


class TestBuildPersonasTupleContract:
    """Lock in the (persona_id, pool, Respondent) tuple shape returned by build_personas."""

    def test_returns_list_of_tuples(self):
        personas = build_personas(mock=True, n_per_pool=1)
        assert isinstance(personas, list)
        assert len(personas) > 0
        assert all(isinstance(p, tuple) for p in personas)

    def test_tuple_unpacks_to_three_elements(self):
        personas = build_personas(mock=True, n_per_pool=1)
        pid, pool, respondent = personas[0]
        assert isinstance(pid, str)
        assert isinstance(pool, str)

    def test_pool_accessible_at_index_1(self):
        """The pool-count expression used in run_gap_b_rerun.py:115 must not raise.

        Original (buggy):  set(p.pool for p in personas)   → AttributeError
        Fixed:             set(p[1]  for p in personas)    → correct
        """
        personas = build_personas(mock=True, n_per_pool=2)
        n_pools = len(set(p[1] for p in personas))
        assert n_pools > 0

    def test_old_accessor_raises_attribute_error(self):
        """Documents that p.pool does NOT work — tuples have no .pool attribute.

        This assertion proves the pre-fix line 115 was always doomed to crash
        on real (tuple-typed) personas from build_personas.
        """
        personas = build_personas(mock=True, n_per_pool=1)
        with pytest.raises(AttributeError, match="'tuple' object has no attribute 'pool'"):
            _ = set(p.pool for p in personas)  # type: ignore[union-attr]
