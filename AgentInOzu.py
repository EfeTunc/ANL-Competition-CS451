import random
from collections import defaultdict
from negmas.sao import SAOCallNegotiator, ResponseType, SAOState, SAOResponse
from negmas.outcomes import Outcome
from negmas.preferences import LambdaMultiFun


class AgentInOzu(SAOCallNegotiator):
    """
    CS 451/551 Project - AgentInOzu (Optimized)
    - Acceptance: ACNext + Tight Boulware (t^4) [cite: 43, 84]
    - Bidding: Deception-focused candidates [cite: 108]
    - Opponent Model: Trust-weighted frequency [cite: 97, 185]
    """

    def on_preferences_changed(self, changes):
        if self.ufun is None: return
        self.issues = list(self.nmi.outcome_space.issues)
        self.n_issues = len(self.issues)

        # İlk ağırlıklar ve güven skorları [cite: 99, 215]
        self.trust_scores = {issue.name: 1.0 / self.n_issues for issue in self.issues}
        self.opp_weights = {issue.name: 1.0 / self.n_issues for issue in self.issues}
        self.opp_value_freq = {issue.name: defaultdict(int) for issue in self.issues}
        self.my_value_freq = {issue.name: defaultdict(int) for issue in self.issues}
        self.opp_offers = []
        self.opp_est_utilities = []

        # Hiperparametreler (Taviz verme hızını yavaşlatmak için lr düşürüldü) [cite: 44]
        self.lr = 0.1

        ufun_outcome = [
            (self.ufun(o), o)
            for o in self.nmi.outcome_space.enumerate_or_sample()
            if self.ufun(o) > self.ufun.reserved_value
        ]
        self.rational_outcomes = tuple(o for _, o in sorted(ufun_outcome, reverse=True))

    def __call__(self, state: SAOState, dest: str | None = None) -> SAOResponse:
        if self.ufun is None: return SAOResponse(ResponseType.END_NEGOTIATION, None)
        offer = state.current_offer

        if offer is None:
            return SAOResponse(ResponseType.REJECT_OFFER, self.concealing_bidding_strategy(state))

        self.update_opponent_model(state)  # Rakip modelini her turda güncelle [cite: 21, 96]

        if self.acceptance_strategy(state):
            return SAOResponse(ResponseType.ACCEPT_OFFER, offer)

        return SAOResponse(ResponseType.REJECT_OFFER, self.concealing_bidding_strategy(state))

    def acceptance_strategy(self, state: SAOState) -> bool:
        assert self.ufun
        offer = state.current_offer
        if offer is None:
            return False

        t = state.relative_time
        u = float(self.ufun(offer))
        r = float(self.ufun.reserved_value)
        max_u = float(self.ufun.max())

        # 1. Hard floor — reserved value altını asla kabul etme
        if u <= r:
            return False

        # 2. Fırsatçı — erken turda çok iyi teklif gelirse hemen al
        if u >= max_u * 0.92:
            return True

        # 3. ACNext — bizim atacağımız bidden iyi veya eşitse kabul et
        #    %3 tolerans: rakip neredeyse aynı seviyede teklif yapıyorsa anlaş
        next_bid = self._compute_bid(t, update_freq=False)
        if next_bid is not None:
            next_u = float(self.ufun(next_bid))
            if u >= next_u * 1.02 :
                return True

        # 4. Boulware threshold — zamanla yavaş düşen eşik
        #    t=0 → max_u, t=0.8 → %50 üzeri, t=1 → r
        threshold = r + (1.0 - t ** 3) * (max_u - r)
        if u >= threshold:
            return True



        # 6. Deadline güvenlik ağı
        if t > 0.93 and u > r + 0.05 * (max_u - r):
            return True

        return False

    def concealing_bidding_strategy(self, state: SAOState) -> Outcome | None:
        return self._compute_bid(state.relative_time, update_freq=True)

    def _compute_bid(self, t: float, update_freq: bool) -> Outcome | None:
        r = float(self.ufun.reserved_value)
        max_u = float(self.ufun.max())

        # Teklif tabanını yükselterek BOANeg'e karşı kar marjını koru [cite: 214]
        utility_floor = r + (1.0 - t ** 3) * (max_u - r)

        # Aday havuzu genişletildi (Aldatma skoru için ilk 40 rasyonel çıktı) [cite: 108]
        candidates = [
            b for b in self.rational_outcomes[:25]
            if float(self.ufun(b)) >= utility_floor
        ]

        if not candidates:
            return self.rational_outcomes[0] if self.rational_outcomes else None

        # Deception (Aldatma) skoru en yüksek olanı seç [cite: 49, 147]
        best_bid, best_score = None, -float("inf")
        for bid in candidates:
            d_score = self._deception_score(bid)
            if d_score > best_score:
                best_score = d_score
                best_bid = bid

        if update_freq and best_bid is not None:
            for i, issue in enumerate(self.issues):
                self.my_value_freq[issue.name][best_bid[i]] += 1
        return best_bid

    def update_opponent_model(self, state: SAOState) -> None:
        offer = state.current_offer
        if offer is None: return
        t = state.relative_time

        # Rakip modelini frekans tabanlı güncelle [cite: 97, 100]
        for i, issue in enumerate(self.issues):
            val = offer[i]
            issue_name = issue.name
            self.opp_value_freq[issue_name][val] += 1

            # Ağırlık tahmini [cite: 99]
            total_freq = sum(self.opp_value_freq[issue_name].values())
            freq_estimate = self.opp_value_freq[issue_name][val] / max(total_freq, 1)
            self.opp_weights[issue_name] += self.lr * (freq_estimate - self.opp_weights[issue_name])
        self.opp_est_utilities.append(self._estimate_opponent_utility(offer))
        self.opp_offers.append(offer)
        self.private_info["opponent_ufun"] = LambdaMultiFun(f=lambda x: self._estimate_opponent_utility(x))

    def _deception_score(self, bid: Outcome) -> float:
        """Aldatma skoru: Nadir kullanılan değerleri teklif ederek rakibi şaşırt [cite: 16, 49]"""
        score = 0.0
        for i, issue in enumerate(self.issues):
            val = bid[i]
            total_my = sum(self.my_value_freq[issue.name].values())
            unpredictability = 1.0 - (self.my_value_freq[issue.name][val] / total_my) if total_my > 0 else 1.0
            score += unpredictability
        return score / self.n_issues

    def _estimate_opponent_utility(self, offer: Outcome) -> float:
        u = 0.0
        for i, issue in enumerate(self.issues):
            freqs = self.opp_value_freq[issue.name]
            total = sum(freqs.values())
            u += self.opp_weights[issue.name] * (freqs.get(offer[i], 0) / max(total, 1))
        return u

    def _compute_concession_rate(self) -> float:
        """Son 5 teklifteki ortalama utility düşüşü."""
        if len(self.opp_est_utilities) < 3:
            return 0.0
        recent = self.opp_est_utilities[-5:]
        diffs = [recent[j - 1] - recent[j] for j in range(1, len(recent))]
        return max(0.0, min(1.0, sum(diffs) / len(diffs) * 5))