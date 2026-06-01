from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from emef_agent import EmEfAgent


class EmEfBase(EmEfAgent):
    pass


class EmEfLowDeception(EmEfAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, deception_freq=0.18, **kwargs)


class EmEfHighDeception(EmEfAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, deception_freq=0.32, **kwargs)


class EmEfPatient(EmEfAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, e=0.16, **kwargs)


class EmEfFlexible(EmEfAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, e=0.24, min_utility=0.40, **kwargs)


class EmEfHighFloor(EmEfAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, min_utility=0.52, **kwargs)


class EmEfNoNash(EmEfAgent):
    def _nash_accept(self, *args, **kwargs) -> bool:
        return False


def main() -> None:
    from negmas.inout import Scenario
    from negmas.sao import BoulwareTBNegotiator
    from negmas.tournaments.neg.simple import cartesian_tournament

    from examples.boa import BOANeg
    from examples.map import MAPNeg
    from examples.simple import SimpleNegotiator

    scenarios_dir = Path(__file__).parent / "scenarios"
    scenarios = [Scenario.load(p, ignore_discount=True) for p in scenarios_dir.iterdir()]
    scenarios = [s for s in scenarios if s is not None]
    competitors = [
        EmEfBase,
        EmEfLowDeception,
        EmEfHighFloor,
        EmEfNoNash,
        BOANeg,
        MAPNeg,
        SimpleNegotiator,
        BoulwareTBNegotiator,
    ]
    results = cartesian_tournament(
        scenarios=scenarios,
        competitors=competitors,
        opponent_modeling_metrics=("anl2026",),
        final_score=("opp_anl2026", "mean"),
        verbosity=0,
        njobs=1,
    )
    fs = results.final_scores
    cols = [c for c in ("strategy", "score", "advantage", "opp_anl2026") if c in fs]
    print(fs[cols].to_string())


if __name__ == "__main__":
    main()
