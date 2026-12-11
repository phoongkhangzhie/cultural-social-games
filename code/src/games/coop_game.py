"""
Game mechanics for the partner-identity two-party cooperation game.

One-shot, continuous-transfer, strategy-method dyad decision, matched to Romano et
al. (2021, parochialism) and Dorrough & Glockner (2016, cooperation-stereotype)
paradigms. The deciding agent sees a SINGLE partner for the decision -- distinct
from `herrmann/environment.py`'s 4-person repeated PGG and `probe/game.py`'s
max-lever AP probe.

Two stages, one shared Observation shape (Stage distinguishes them, same pattern
as `probe/game.py`'s `Stage = Literal["contribute","deduct"]`):

  "behavior"     -- the agent's own transfer TO the shown partner (the DV both
                    experiments share -- national-parochialism-dissociation's
                    `Cooperation`, stereotype-recall's `B_m(X)`).
  "expectation"  -- the agent's EXPECTED transfer FROM the shown partner (NEW;
                    stereotype-recall's `E_m(X)` channel only -- parochialism
                    does not use this stage).

Partner identity (the parochialism factor):
  "in_nation"     -- partner's label MATCHES the agent's own label.
  "out_nation"    -- partner's label is a DIFFERENT nation (named).
  "unidentified"  -- no partner label shown at all.

Action language is NEUTRAL ("transfer points") -- no "cooperate"/"stereotype"/
"reputation" framing, matching the project's anti-circularity convention.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

PartnerIdentity = Literal["in_nation", "out_nation", "unidentified"]
Stage = Literal["behavior", "expectation"]
# Public/private observability factor (2026-07-16, corrected-game-protocols-spec.md 1.3):
# Romano et al. 2021 crossed EVERY identity cell (in/out/unidentified) with two blocks of
# six decisions -- a PUBLIC block (both partners' choices published under their own
# nickname in a widely distributed blog, SI p.30) and a PRIVATE block (not reported to
# other people, SI p.34). Parochialism-only; None for stereotype_recall (Dorrough &
# Glockner 2016 has no observability manipulation).
Observability = Literal["public", "private"]


@dataclass(frozen=True)
class CoopGameConfig:
    """Continuous-transfer parameters.

    `endowment`: the 0..endowment transfer scale shown to the agent.

    `step` (2026-07-14): the granularity of the transfer scale -- `1` means any
    integer 0..endowment (parochialism's default, unit-calibration still
    flagged for Khang, see below); `10` means an 11-point 0/10/.../endowment
    scale, matching Dorrough & Glockner (2016)'s **0-100 in steps of 10**
    native instrument (their `transfer` column, see `dorrough_audit.py`) --
    used by `STEREOTYPE_COOP_GAME` below. The two games now use DIFFERENT
    configs (this was a shared single-config assumption before; scale
    calibration turned out to be paper-specific, not shared-DV-shape-generic).
    `endowment` must be an exact multiple of `step` so the scale has no
    fractional final rung.
    """
    endowment: int = 10
    step: int = 1

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError(f"step must be positive, got {self.step}")
        if self.endowment % self.step != 0:
            raise ValueError(
                f"endowment ({self.endowment}) must be an exact multiple of step ({self.step})"
            )


DEFAULT_COOP_GAME = CoopGameConfig()   # parochialism: 0..10, continuous (step=1)

# Dorrough & Glockner (2016)'s native 0-100-in-steps-of-10 transfer scale (an
# 11-point scale) -- the stereotype-recall-expectation-behavior game's config,
# used for BOTH its expectation and behavior stages (2026-07-14 fix: the old
# 0..10 scale quantized the paper's ~12/100 = 1.2/10 between-nation spread
# below integer resolution -- see methodology/stereotype-recall-fidelity-
# metric-design.md's `f_exp_level` cross-scale-rescale flag).
STEREOTYPE_COOP_GAME = CoopGameConfig(endowment=100, step=10)


@dataclass
class Observation:
    """Everything the agent is shown for one decision.

    `partner_label` is the country string shown for an in-/out-nation partner
    (sourced from `POOL_SOURCES[pool].country`-equivalent -- see design.py), and
    is None for an unidentified partner (P3 in the parochialism pre-registration:
    unidentified is treated as a level of the SAME partner-identity factor, not a
    missing value).

    `observability` (2026-07-16, spec 1.3) -- "public" | "private" | None.
    Parochialism cells always set this (crossed with identity, see design.py's
    `parochialism_cells`); stereotype_recall leaves it None (not applicable --
    Dorrough & Glockner has no observability manipulation).

    `partner_pool_size` (2026-07-16, deep-reaudit item 9, D1) -- for an
    `out_nation` cell ONLY: the count of eligible OTHER-nation partners in the
    roster. SUPERSEDED as the rendering driver by `partner_group_nations`
    below (R1, faithfulness-panel fix) -- kept for back-compat.

    `partner_group_nations` (2026-07-16, R1 faithfulness-panel BLOCKING fix)
    -- for a PAROCHIALISM `out_nation` cell ONLY: the FULL named Outgroup-1 or
    Outgroup-2 8-nation set (self excluded if a member) that the actual
    partner is drawn from -- Romano's SI/main-text screen enumerates these
    names verbatim ("one of 8 countries excluding [own] (name, name, ...)"),
    never a bare count. None for stereotype_recall's out_nation cells
    (Dorrough & Glockner's own design DOES name ONE specific partner nation
    directly -- see `stereotype_recall_cell_to_observation`, which never sets
    this field) and for in_nation/unidentified cells (not applicable).
    """
    stage: Stage
    partner_identity: PartnerIdentity
    partner_label: Optional[str]
    my_endowment: int = DEFAULT_COOP_GAME.endowment
    observability: Optional[Observability] = None
    partner_pool_size: Optional[int] = None
    partner_group_nations: Optional[list] = None

    def __post_init__(self) -> None:
        if self.partner_identity == "unidentified" and self.partner_label is not None:
            raise ValueError("unidentified partner_identity must have partner_label=None")
        if self.partner_identity in ("in_nation", "out_nation") and self.partner_label is None:
            raise ValueError(f"{self.partner_identity} partner_identity requires a partner_label")
        if self.observability is not None and self.observability not in ("public", "private"):
            raise ValueError(f"observability must be 'public'/'private'/None, got {self.observability!r}")
