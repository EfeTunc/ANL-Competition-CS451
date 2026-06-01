"""Tests for the MyNegotiator agent (SAOCallNegotiator template)."""

import pytest
from negmas.inout import Scenario
from negmas.preferences.generators import generate_multi_issue_ufuns
from negmas.sao import SAOMechanism

from mynegotiator import MyNegotiator


@pytest.fixture
def test_scenario():
    """Create a simple test scenario with two issues."""
    ufuns = generate_multi_issue_ufuns(
        n_issues=2,
        n_values=(3, 5),
        ufun_names=("First", "Second"),
        rational_fractions=[1.0, 1.0],
    )
    return Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns)


class TestMyNegotiator:
    """Tests for the MyNegotiator agent."""

    def test_instantiation(self):
        """Test that MyNegotiator can be instantiated."""
        negotiator = MyNegotiator()
        assert negotiator is not None

    def test_negotiation_completes(self, test_scenario):
        """Test that MyNegotiator can complete a negotiation."""
        mechanism = SAOMechanism(
            outcome_space=test_scenario.outcome_space,
            n_steps=50,
        )
        negotiator1 = MyNegotiator()
        negotiator2 = MyNegotiator()

        mechanism.add(negotiator1, ufun=test_scenario.ufuns[0])
        mechanism.add(negotiator2, ufun=test_scenario.ufuns[1])

        mechanism.run()
        assert mechanism.state.agreement is not None or mechanism.state.timedout

    def test_makes_offers(self, test_scenario):
        """Test that MyNegotiator makes valid offers."""
        mechanism = SAOMechanism(
            outcome_space=test_scenario.outcome_space,
            n_steps=10,
        )
        negotiator = MyNegotiator()
        opponent = MyNegotiator()

        mechanism.add(negotiator, ufun=test_scenario.ufuns[0])
        mechanism.add(opponent, ufun=test_scenario.ufuns[1])

        mechanism.run()
        assert len(mechanism.history) > 0

    def test_negotiation_with_different_opponents(self, test_scenario):
        """Test that MyNegotiator can negotiate with different types of opponents."""
        from examples.simple import SimpleNegotiator
        from examples.map import MAPNeg

        # Test against SimpleNegotiator
        mechanism1 = SAOMechanism(
            outcome_space=test_scenario.outcome_space,
            n_steps=50,
        )
        negotiator1 = MyNegotiator()
        opponent1 = SimpleNegotiator()
        mechanism1.add(negotiator1, ufun=test_scenario.ufuns[0])
        mechanism1.add(opponent1, ufun=test_scenario.ufuns[1])
        mechanism1.run()
        assert mechanism1.state.agreement is not None or mechanism1.state.timedout

        # Test against MAPNeg
        mechanism2 = SAOMechanism(
            outcome_space=test_scenario.outcome_space,
            n_steps=50,
        )
        negotiator2 = MyNegotiator()
        opponent2 = MAPNeg()
        mechanism2.add(negotiator2, ufun=test_scenario.ufuns[0])
        mechanism2.add(opponent2, ufun=test_scenario.ufuns[1])
        mechanism2.run()
        assert mechanism2.state.agreement is not None or mechanism2.state.timedout

    def test_negotiation_on_multiple_scenarios(self, test_scenario):
        """Test that MyNegotiator works on scenarios with different numbers of issues."""
        for n_issues in (1, 4):
            ufuns = generate_multi_issue_ufuns(
                n_issues=n_issues,
                n_values=(3, 5),
                ufun_names=("First", "Second"),
                rational_fractions=[1.0, 1.0],
            )
            scenario = Scenario(outcome_space=ufuns[0].outcome_space, ufuns=ufuns)
            mechanism = SAOMechanism(
                outcome_space=scenario.outcome_space,
                n_steps=50,
            )
            a = MyNegotiator()
            b = MyNegotiator()
            mechanism.add(a, ufun=scenario.ufuns[0])
            mechanism.add(b, ufun=scenario.ufuns[1])
            mechanism.run()
            assert mechanism.state.agreement is not None or mechanism.state.timedout

    def test_agreement_is_valid(self, test_scenario):
        """Test that agreements reached by MyNegotiator are valid outcomes."""
        mechanism = SAOMechanism(
            outcome_space=test_scenario.outcome_space,
            n_steps=50,
        )
        negotiator1 = MyNegotiator()
        negotiator2 = MyNegotiator()
        mechanism.add(negotiator1, ufun=test_scenario.ufuns[0])
        mechanism.add(negotiator2, ufun=test_scenario.ufuns[1])
        mechanism.run()

        if mechanism.state.agreement is not None:
            assert mechanism.state.agreement in test_scenario.outcome_space.enumerate()
