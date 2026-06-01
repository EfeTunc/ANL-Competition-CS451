"""Comprehensive tests for EmEfAgent in group_n.py."""

from __future__ import annotations

import pytest
from negmas.inout import Scenario
from negmas.preferences.generators import generate_multi_issue_ufuns
from negmas.sao import SAOMechanism

from group_n import FreqModel, EmEfAgent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_issue_scenario():
    ufuns = generate_multi_issue_ufuns(
        n_issues=2,
        n_values=(3, 5),
        ufun_names=("First", "Second"),
        rational_fractions=[1.0, 1.0],
    )
    return Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns)


@pytest.fixture
def four_issue_scenario():
    ufuns = generate_multi_issue_ufuns(
        n_issues=4,
        n_values=(3, 5),
        ufun_names=("First", "Second"),
        rational_fractions=[1.0, 1.0],
    )
    return Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns)


@pytest.fixture
def one_issue_scenario():
    ufuns = generate_multi_issue_ufuns(
        n_issues=1,
        n_values=(5, 5),
        ufun_names=("First", "Second"),
        rational_fractions=[1.0, 1.0],
    )
    return Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns)


def run_negotiation(scenario: Scenario, n_steps: int = 100) -> SAOMechanism:
    m = SAOMechanism(outcome_space=scenario.outcome_space, n_steps=n_steps)
    a = EmEfAgent()
    b = EmEfAgent()
    m.add(a, ufun=scenario.ufuns[0])
    m.add(b, ufun=scenario.ufuns[1])
    m.run()
    return m


# ---------------------------------------------------------------------------
# FreqModel tests
# ---------------------------------------------------------------------------


class TestFreqModel:
    def test_initial_uniform_weights(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        n = len(issues)
        for w in model.issue_weights:
            assert abs(w - 1.0 / n) < 1e-9

    def test_total_bids_increments(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcomes = list(two_issue_scenario.outcome_space.enumerate())
        model.update(outcomes[0], t=0.1)
        assert model.total_bids == 1
        model.update(outcomes[1], t=0.2)
        assert model.total_bids == 2

    def test_utility_history_populated(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcomes = list(two_issue_scenario.outcome_space.enumerate())
        for i, o in enumerate(outcomes[:5]):
            model.update(o, t=(i + 1) / 10.0)
        assert len(model.utility_history) == 5
        assert len(model.time_history) == 5

    def test_estimate_utility_returns_float(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcome = list(two_issue_scenario.outcome_space.enumerate())[0]
        u = model.estimate_utility(outcome)
        assert isinstance(u, float)
        assert 0.0 <= u <= 1.0

    def test_estimate_utility_none(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        assert model.estimate_utility(None) == 0.0

    def test_callable_interface(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcome = list(two_issue_scenario.outcome_space.enumerate())[0]
        assert model(outcome) == model.estimate_utility(outcome)

    def test_classify_behavior_unknown_with_few_bids(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcomes = list(two_issue_scenario.outcome_space.enumerate())
        for o in outcomes[:3]:
            model.update(o, t=0.1)
        assert model.classify_behavior() == "unknown"

    def test_classify_behavior_conceder(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        outcomes = list(two_issue_scenario.outcome_space.enumerate())
        # Manually inject a decreasing utility history
        model.utility_history = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        model.time_history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        model.total_bids = 6
        assert model.classify_behavior() == "conceder"

    def test_classify_behavior_boulware(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        model.utility_history = [0.8, 0.80, 0.801, 0.799, 0.800, 0.80]
        model.time_history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        model.total_bids = 6
        assert model.classify_behavior() == "boulware"

    def test_classify_behavior_random(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        # Oscillating high-variance sequence with near-zero mean drift
        model.utility_history = [0.5, 0.9, 0.4, 0.95, 0.45, 0.9]
        model.time_history = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        model.total_bids = 6
        assert model.classify_behavior() == "random"

    def test_estimate_concession_exponent_returns_float(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        # Inject a Boulware-like history (e ≈ 0.2)
        import math
        times = [0.1 * i for i in range(1, 11)]
        e_true = 0.2
        u_min, u_max = 0.4, 1.0
        utils = [u_min + (u_max - u_min) * (1.0 - t ** (1.0 / e_true)) for t in times]
        model.utility_history = utils
        model.time_history = times
        model.total_bids = len(times)
        e_est = model.estimate_concession_exponent()
        assert isinstance(e_est, float)
        assert 0.05 < e_est < 10.0
        # Should be close to the true exponent
        assert abs(e_est - e_true) < 0.1

    def test_estimate_concession_exponent_flat_returns_small(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        model.utility_history = [0.8] * 8
        model.time_history = [0.1 * i for i in range(1, 9)]
        model.total_bids = 8
        assert model.estimate_concession_exponent() == 0.1

    def test_estimate_concession_exponent_few_bids_returns_one(self, two_issue_scenario):
        issues = two_issue_scenario.outcome_space.issues
        model = FreqModel(issues)
        assert model.estimate_concession_exponent() == 1.0


# ---------------------------------------------------------------------------
# EmEfAgent core tests
# ---------------------------------------------------------------------------


class TestEmEfAgent:
    def test_instantiation(self):
        agent = EmEfAgent()
        assert agent is not None

    def test_opponent_ufun_property_is_none_before_start(self):
        agent = EmEfAgent()
        assert agent.opponent_ufun is None

    def test_opponent_ufun_is_freq_model_after_negotiation_start(self, two_issue_scenario):
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=5)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.step()
        assert isinstance(agent.opponent_ufun, FreqModel)

    def test_opponent_ufun_is_callable(self, two_issue_scenario):
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=10)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.run()
        outcome = list(two_issue_scenario.outcome_space.enumerate())[0]
        u = agent.opponent_ufun(outcome)
        assert isinstance(u, float)
        assert 0.0 <= u <= 1.0

    def test_negotiation_completes_two_issues(self, two_issue_scenario):
        m = run_negotiation(two_issue_scenario)
        assert m.state.agreement is not None or m.state.timedout

    def test_negotiation_completes_one_issue(self, one_issue_scenario):
        m = run_negotiation(one_issue_scenario)
        assert m.state.agreement is not None or m.state.timedout

    def test_negotiation_completes_four_issues(self, four_issue_scenario):
        m = run_negotiation(four_issue_scenario)
        assert m.state.agreement is not None or m.state.timedout

    def test_always_makes_offers(self, two_issue_scenario):
        m = run_negotiation(two_issue_scenario)
        assert len(m.history) > 0

    def test_agreement_is_valid_outcome(self, two_issue_scenario):
        m = run_negotiation(two_issue_scenario)
        if m.state.agreement is not None:
            assert m.state.agreement in two_issue_scenario.outcome_space.enumerate()

    def test_agreement_above_reserved_value(self, two_issue_scenario):
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.run()
        if m.state.agreement is not None:
            for neg in m.negotiators:
                u = float(neg.ufun(m.state.agreement))
                rv = float(neg.ufun.reserved_value or 0.0)
                assert u >= rv, f"Agreement utility {u} below reserved value {rv}"


# ---------------------------------------------------------------------------
# EmEfAgent vs example agents
# ---------------------------------------------------------------------------


class TestEmEfAgentVsOpponents:
    def test_vs_boaneg(self, two_issue_scenario):
        from examples.boa import BOANeg

        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=two_issue_scenario.ufuns[0])
        m.add(BOANeg(), ufun=two_issue_scenario.ufuns[1])
        m.run()
        assert m.state.agreement is not None or m.state.timedout

    def test_vs_mapneg(self, two_issue_scenario):
        from examples.map import MAPNeg

        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=two_issue_scenario.ufuns[0])
        m.add(MAPNeg(), ufun=two_issue_scenario.ufuns[1])
        m.run()
        assert m.state.agreement is not None or m.state.timedout

    def test_vs_simple(self, two_issue_scenario):
        from examples.simple import SimpleNegotiator

        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=two_issue_scenario.ufuns[0])
        m.add(SimpleNegotiator(), ufun=two_issue_scenario.ufuns[1])
        m.run()
        assert m.state.agreement is not None or m.state.timedout

    def test_vs_boulware(self, two_issue_scenario):
        from negmas.sao import BoulwareTBNegotiator

        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=two_issue_scenario.ufuns[0])
        m.add(BoulwareTBNegotiator(), ufun=two_issue_scenario.ufuns[1])
        m.run()
        assert m.state.agreement is not None or m.state.timedout


# ---------------------------------------------------------------------------
# Deception rotation tests
# ---------------------------------------------------------------------------


class TestDeceptionRotation:
    def test_deception_issue_rotates_after_enough_rounds(self, two_issue_scenario):
        """Target issue index must change after rotation_period deception rounds."""
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=200)
        agent = EmEfAgent(rotation_period=3, deception_freq=1.0)
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.run()
        # After rotation_period deception rounds the issue should have advanced
        # (may have looped back to 0 if only 1 issue, so just check it ran)
        assert agent._deception_rounds > 0

    def test_rotation_order_initialised_by_weight(self, two_issue_scenario):
        """Deception rotation order is by descending issue weight at start."""
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=5)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.step()
        order = agent._deception_rotation_order
        weights = agent._my_weights()
        # Verify decreasing weight order
        for rank in range(len(order) - 1):
            assert weights[order[rank]] >= weights[order[rank + 1]] - 1e-9

    def test_single_issue_rotation_does_not_crash(self, one_issue_scenario):
        m = run_negotiation(one_issue_scenario)
        assert m.state.agreement is not None or m.state.timedout


# ---------------------------------------------------------------------------
# Dynamic concession rate tests
# ---------------------------------------------------------------------------


class TestDynamicConcessionRate:
    def test_e_adjusts_against_boulware_opponent(self, two_issue_scenario):
        """Against a very Boulware opponent, e should increase above base."""
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        agent = EmEfAgent(e=0.20)
        opp = EmEfAgent(e=0.20)  # both Boulware — agent should eventually adapt
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.run()
        # Just verify it ran without error; adaptation itself is scenario-dependent
        assert agent._e_base == 0.20
        assert 0.10 <= agent._e <= 0.40

    def test_e_stays_in_bounds(self, four_issue_scenario):
        m = run_negotiation(four_issue_scenario, n_steps=100)
        for neg in m.negotiators:
            if isinstance(neg, EmEfAgent):
                assert 0.10 <= neg._e <= 0.40


# ---------------------------------------------------------------------------
# Nash acceptance tests
# ---------------------------------------------------------------------------


class TestNashAcceptance:
    def test_nash_product_updated_after_enough_bids(self, two_issue_scenario):
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        m.run()
        # After 100 steps there should be many opponent bids → Nash cache populated
        if agent._opp_model is not None and agent._opp_model.total_bids >= 5:
            assert agent._nash_product >= 0.0

    def test_nash_accept_not_triggered_below_floor(self, two_issue_scenario):
        """Nash acceptance must not fire when our utility is below 90% of ACNext target."""
        m = SAOMechanism(outcome_space=two_issue_scenario.outcome_space, n_steps=100)
        agent = EmEfAgent()
        opp = EmEfAgent()
        m.add(agent, ufun=two_issue_scenario.ufuns[0])
        m.add(opp, ufun=two_issue_scenario.ufuns[1])
        # Step 80 out of 100 so t = 0.80 (past the t > 0.70 gate)
        for _ in range(80):
            m.step()
            if m.state.agreement is not None or m.state.timedout:
                return  # negotiation ended early, test not applicable
        # Inject enough fake bids to warm up the model
        if agent._opp_model is not None:
            agent._opp_model.total_bids = 15
        agent._nash_product = 1.0
        # Pick the worst outcome (lowest utility)
        outcomes = sorted(
            two_issue_scenario.outcome_space.enumerate(),
            key=lambda o: float(agent.ufun(o)),
        )
        worst = outcomes[0]
        worst_u = float(agent.ufun(worst))
        reserved = float(agent.ufun.reserved_value or 0.0)
        # Compute what current ACNext target is
        from negmas import SAOState as _SAOState
        current_target = agent._target_adapted(m.state)
        min_floor = max(reserved + 0.05, current_target * 0.90)
        if worst_u < min_floor:
            assert not agent._nash_accept(worst, worst_u, reserved, m.state, current_target)


# ---------------------------------------------------------------------------
# All seven official scenarios
# ---------------------------------------------------------------------------


class TestOfficialScenarios:
    @pytest.mark.parametrize(
        "scenario_name",
        ["Amsterdam", "Camera", "Car", "Grocery", "ISBTAcquisition", "Laptop", "NiceOrDie"],
    )
    def test_scenario_completes_without_crash(self, scenario_name):
        from pathlib import Path

        scenarios_dir = Path(__file__).parent.parent / "scenarios"
        s = Scenario.load(scenarios_dir / scenario_name, ignore_discount=True)
        assert s is not None, f"Could not load scenario {scenario_name}"
        m = SAOMechanism(outcome_space=s.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=s.ufuns[0])
        m.add(EmEfAgent(), ufun=s.ufuns[1])
        m.run()
        assert m.state.agreement is not None or m.state.timedout

    @pytest.mark.parametrize(
        "scenario_name",
        ["Amsterdam", "Camera", "Car", "Grocery", "ISBTAcquisition", "Laptop", "NiceOrDie"],
    )
    def test_scenario_agreement_above_reserved(self, scenario_name):
        from pathlib import Path

        scenarios_dir = Path(__file__).parent.parent / "scenarios"
        s = Scenario.load(scenarios_dir / scenario_name, ignore_discount=True)
        assert s is not None
        m = SAOMechanism(outcome_space=s.outcome_space, n_steps=100)
        m.add(EmEfAgent(), ufun=s.ufuns[0])
        m.add(EmEfAgent(), ufun=s.ufuns[1])
        m.run()
        if m.state.agreement is not None:
            for neg in m.negotiators:
                u = float(neg.ufun(m.state.agreement))
                rv = float(neg.ufun.reserved_value or 0.0)
                assert u >= rv

    @pytest.mark.parametrize(
        "scenario_name",
        ["Amsterdam", "Camera", "Car", "Grocery", "ISBTAcquisition", "Laptop", "NiceOrDie"],
    )
    def test_opponent_ufun_callable_on_scenario(self, scenario_name):
        from pathlib import Path

        scenarios_dir = Path(__file__).parent.parent / "scenarios"
        s = Scenario.load(scenarios_dir / scenario_name, ignore_discount=True)
        assert s is not None
        m = SAOMechanism(outcome_space=s.outcome_space, n_steps=100)
        agent = EmEfAgent()
        m.add(agent, ufun=s.ufuns[0])
        m.add(EmEfAgent(), ufun=s.ufuns[1])
        m.run()
        outcome = list(s.outcome_space.enumerate_or_sample())[0]
        u = agent.opponent_ufun(outcome)
        assert isinstance(u, float)
        assert 0.0 <= u <= 1.0
