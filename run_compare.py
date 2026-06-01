"""Compare new deception strategy against baseline (2 runs each)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))


def run_tournament(label):
    from negmas.inout import Scenario
    from negmas.tournaments.neg.simple import cartesian_tournament
    from negmas.sao import BoulwareTBNegotiator, ConcederTBNegotiator
    from emef_agent import EmEfAgent
    from examples.boa import BOANeg
    from examples.map import MAPNeg

    scenarios_dir = Path(__file__).parent / "scenarios"
    scenarios = [Scenario.load(p, ignore_discount=True) for p in scenarios_dir.iterdir()]
    scenarios = [s for s in scenarios if s is not None]
    competitors = [EmEfAgent, BOANeg, MAPNeg, BoulwareTBNegotiator, ConcederTBNegotiator]

    results = cartesian_tournament(
        scenarios=scenarios,
        competitors=competitors,
        opponent_modeling_metrics=("anl2026",),
        final_score=("opp_anl2026", "mean"),
        verbosity=0,
        njobs=1,
    )
    fs = results.final_scores
    print(f"\n[{label}]")
    print(fs[["strategy", "score", "advantage", "opp_anl2026"]].to_string()
          if "advantage" in fs.columns else fs.to_string())
    return fs


if __name__ == "__main__":
    for i in range(3):
        run_tournament(f"Run {i+1}")
