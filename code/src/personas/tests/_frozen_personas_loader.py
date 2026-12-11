"""
Test-only loader: `data/personas-frozen.jsonl` -> {game: {nation: [Respondent]}}.

This frozen file is a RUN artifact (rendered persona text + the raw value_items/
iw_value_items used to build it), not the `persona_store.py` serialization
format -- so it needs its own small adapter, kept here (test-only) rather than
in the production module, since `cultural_distance.py`'s public contract
operates on `Respondent` objects a caller already has (matching `iw_axis.py`'s
own fit-then-transform convention), not on this specific frozen-file schema.

Preserves file-order per (game, nation) so a reproduction check against
`weird-axis-values.csv` (built by the scratchpad `cfst.py`, which read the
same file in the same order) sums over the same sequence.
"""
from __future__ import annotations

import json
from collections import defaultdict

from personas.codebook import MISSING, ITEMS, IW_ITEMS
from personas.respondent import Respondent


def load_frozen_personas_by_game(path: str) -> dict[str, dict[str, list[Respondent]]]:
    by_game: dict[str, dict[str, list[Respondent]]] = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            value_items = {k: v for k, v in d.get("value_items", {}).items()
                           if k in ITEMS and v is not None and v not in MISSING}
            iw_items = {k: v for k, v in d.get("iw_value_items", {}).items()
                        if k in IW_ITEMS and v is not None and v not in MISSING}
            r = Respondent(society=d["nation"], values={**value_items, **iw_items})
            by_game[d["game"]][d["nation"]].append(r)
    return {g: dict(nations) for g, nations in by_game.items()}
