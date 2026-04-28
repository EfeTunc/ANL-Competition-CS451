import random
from collections import defaultdict
from negmas.sao import SAOCallNegotiator, ResponseType, SAOState, SAOResponse
from negmas.outcomes import Outcome
from negmas.preferences import LambdaMultiFun


class AgentInOzu(SAOCallNegotiator):
    """
    ANL 2026 Agent - AgentInOzu

    Architecture:
    - Opponent Model   : Trust-score weighted frequency model.
    - Bidding Strategy : Boulware-like concession with deception blending.
    - Deception        : Bids chosen to mislead opponent frequency model.
    - Acceptance       : ACNext-style + time-decaying threshold.
    """

    rational_outcomes = tuple()

    def on_preferences_changed(self, changes):
        if self.ufun is None:
            return

        self.issues = list(self.nmi.outcome_space.issues)
        self.n_issues = len(self.issues)

        # Trust score per issue (seed = 1/n)
        self.trust_scores = {
            issue.name: 1.0 / self.n_issues for issue in self.issues
        }

        # Opponent issue weights (uniform prior)
        self.opp_weights = {
            issue.name: 1.0 / self.n_issues for issue in self.issues
        }

        # Value frequency tables
        self.opp_value_freq = {
            issue.name: defaultdict(int) for issue in self.issues
        }
        self.my_value_freq = {
            issue.name: defaultdict(int) for issue in self.issues
        }

        # History
        self.opp_offers = []
        self.opp_est_utilities = []

        # Hyperparameters
        self.gamma_base = 0.8
        self.beta = 0.5
        self.lr = 0.15

        # Rational outcomes sorted by utility descending
        ufun_outcome = [
            (self.ufun(o), o)
            for o in self.nmi.outcome_space.enumerate_or_sample()
            if self.ufun(o) > self.ufun.reserved_value
        ]
        self.rational_outcomes = tuple(
            o for _, o in sorted(ufun_outcome, reverse=True)
        )

        self.private_info["opponent_ufun"] = LambdaMultiFun(f=lambda x: 0.5)

    def __call__(self, state: SAOState, dest: str | None = None) -> SAOResponse:
        if self.ufun is None:
            return SAOResponse(ResponseType.END_NEGOTIATION, None)

        offer = state.current_offer

        if offer is None:
            return SAOResponse(
                ResponseType.REJECT_OFFER,
                self.concealing_bidding_strategy(state)
            )

        self.update_opponent_model(state)

        if self.acceptance_strategy(state):
            return SAOResponse(ResponseType.ACCEPT_OFFER, offer)

        return SAOResponse(
            ResponseType.REJECT_OFFER,
            self.concealing_bidding_strategy(state)
        )

    # ------------------------------------------------------------------ #
    #  Acceptance Strategy                                                 #
    # ------------------------------------------------------------------ #

    def acceptance_strategy(self, state: SAOState) -> bool:
        assert self.ufun

        offer = state.current_offer
        if offer is None:
            return False

        t = state.relative_time
        u = float(self.ufun(offer))
        r = float(self.ufun.reserved_value)
        max_u = float(self.ufun.max())

        # Asla reserved value'nun altını kabul etme
        if u <= r:
            return False

        # Çok iyi teklif — hemen kabul et (top %5)
        if u >= max_u * 0.95:
            return True

        # ACNext: rakibin teklifi bizim atacağımızdan iyiyse kabul et
        next_bid = self._compute_bid(t, update_freq=False)
        if next_bid is not None and u >= float(self.ufun(next_bid)):
            return True

        # Boulware threshold: t=0.8'e kadar yüksek kalır, sonra hızlı düşer
        threshold = r + (1.0 - t ** 3) * (max_u - r) * 0.85
        if u >= threshold:
            return True

        # Rakip inatçıysa (düşük konsesyon) geç turda daha esnek ol
        cr = self._compute_concession_rate()
        if cr < 0.1 and t > 0.7:
            stubborn_threshold = r + (1.0 - t) * (max_u - r) * 0.5
            if u >= stubborn_threshold:
                return True

        # Deadline güvenlik ağı
        if t > 0.95 and u > r:
            return True

        return False

    # ------------------------------------------------------------------ #
    #  Bidding Strategy                                                    #
    # ------------------------------------------------------------------ #

    def concealing_bidding_strategy(self, state: SAOState) -> Outcome | None:
        return self._compute_bid(state.relative_time, update_freq=True)

    def _compute_bid(self, t: float, update_freq: bool) -> Outcome | None:
        r = float(self.ufun.reserved_value)
        max_u = float(self.ufun.max())

        # Saf Boulware: t=0→max_u, t=1→r
        # BOANeg ile aynı davranış
        target_utility = r + (1.0 - t ** 3) * (max_u - r)


        # Target utility'ye en yakın bid'i seç
        best_bid = None
        best_diff = float("inf")

        pool = self.rational_outcomes[:min(len(self.rational_outcomes), 200)]
        for bid in pool:
            u = float(self.ufun(bid))
            if u < r:
                continue
            diff = abs(u - target_utility)
            if diff < best_diff:
                best_diff = diff
                best_bid = bid

        if update_freq and best_bid is not None:
            for i, issue in enumerate(self.issues):
                self.my_value_freq[issue.name][best_bid[i]] += 1

        return best_bid if best_bid else (
            self.rational_outcomes[0] if self.rational_outcomes else None
        )

    # ------------------------------------------------------------------ #
    #  Opponent Model Update                                               #
    # ------------------------------------------------------------------ #

    def update_opponent_model(self, state: SAOState) -> None:
        assert self.ufun

        offer = state.current_offer
        if offer is None:
            return

        t = state.relative_time
        f_t = t ** 2  # aggressiveness: slow early, fast late

        for i, issue in enumerate(self.issues):
            val = offer[i]
            issue_name = issue.name

            # Trust signal
            if self.opp_offers:
                prev_val = self.opp_offers[-1][i]
                signal = 1.0 if prev_val == val else -0.5
            else:
                signal = 0.0

            # Update trust score
            delta_trust = self.lr * f_t * signal
            self.trust_scores[issue_name] = max(
                0.0, min(1.0, self.trust_scores[issue_name] + delta_trust)
            )

            # Update frequency
            self.opp_value_freq[issue_name][val] += 1

            # Update issue weight (trust-correlated)
            total_freq = sum(self.opp_value_freq[issue_name].values())
            freq_estimate = self.opp_value_freq[issue_name][val] / max(total_freq, 1)
            delta_w = (
                self.lr * f_t
                * self.trust_scores[issue_name]
                * (freq_estimate - self.opp_weights[issue_name])
            )
            self.opp_weights[issue_name] += delta_w

        # Normalise weights
        total_w = sum(self.opp_weights.values())
        if total_w > 1e-9:
            for k in self.opp_weights:
                self.opp_weights[k] /= total_w

        # Track estimated utility and offer
        self.opp_est_utilities.append(self._estimate_opponent_utility(offer))
        self.opp_offers.append(offer)

        self.private_info["opponent_ufun"] = LambdaMultiFun(
            f=lambda x: self._estimate_opponent_utility(x)
        )

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _utility_score(self, bid: Outcome) -> float:
        u = float(self.ufun(bid))
        r = float(self.ufun.reserved_value)
        max_u = float(self.ufun.max())
        if max_u - r < 1e-9:
            return 0.0
        return (u - r) / (max_u - r)

    def _deception_score(self, bid: Outcome) -> float:
        """
        Reward bids that are unpredictable on issues the opponent watches closely.
        D(b) = mean_i [ T_i * (1 - freq_ratio_i(v)) ]
        """
        if not self.issues:
            return 0.5

        score = 0.0
        for i, issue in enumerate(self.issues):
            val = bid[i]
            issue_name = issue.name
            total_my = sum(self.my_value_freq[issue_name].values())
            if total_my == 0:
                unpredictability = 1.0
            else:
                freq_ratio = self.my_value_freq[issue_name][val] / total_my
                unpredictability = 1.0 - freq_ratio
            score += (0.3 + 0.7 * self.trust_scores[issue_name]) * unpredictability


        return score / len(self.issues)

    def _compute_gamma(self, t: float) -> float:
        cr = self._compute_concession_rate()
        gamma = self.gamma_base - self.beta * cr
        return max(0.5, gamma)

    def _compute_concession_rate(self) -> float:
        if len(self.opp_est_utilities) < 3:
            return 0.0
        recent = self.opp_est_utilities[-5:]
        diffs = [recent[j - 1] - recent[j] for j in range(1, len(recent))]
        return max(0.0, min(1.0, sum(diffs) / len(diffs) * 5))

    def _estimate_opponent_utility(self, offer: Outcome) -> float:
        if not self.opp_offers:
            return 0.5
        total = len(self.opp_offers)
        u = 0.0
        for i, issue in enumerate(self.issues):
            val = offer[i]
            freq = self.opp_value_freq[issue.name].get(val, 0)
            u += self.opp_weights[issue.name] * (freq / total)
        return u
