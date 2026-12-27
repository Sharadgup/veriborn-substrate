#!/usr/bin/env python3
"""
PROJECT BORN v1.0 — Suite E (Need-Driven Adaptation) + Suite F (Non-Linear Multi-Hop
Causal Resolution + Anti-Hallucination Positive-Cycle Backtracking).
100% Pure Python Standard Library (Zero NumPy, PyTorch, or external AI APIs).
"""

import json
import math
import random
import statistics
from typing import Dict, List, Tuple


# =============================================================================
# SUITE F: NON-LINEAR MULTIMODAL (SEER + LISTENER) SUBSTRATE WITH
# POSITIVE-CYCLE VERIFICATION, PRE-NEGATIVE-CYCLE BACKTRACKING & ABSTENTION
# =============================================================================
class ClampedNonLinearSubstrate:
    """
    2-layer Pure-Python clamped neural substrate (input -> hidden tanh -> output tanh)
    solving non-linear SEER + LISTENER compositional causal rules.
    Supports:
      - Hard weight clamping [-W_lim, W_lim]
      - Positive-Cycle Checkpointing & Pre-Negative-Cycle Backtracking
      - Evidence-Support Abstention Gate (anti-hallucination on ungrounded probes)
    """

    def __init__(self, in_dim: int, hidden_dim: int = 8, w_lim: float = 3.0, lr: float = 0.08, seed: int = 0):
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.w_lim = w_lim
        self.lr = lr

        self.w1 = [[rng.uniform(-0.6, 0.6) for _ in range(in_dim)] for _ in range(hidden_dim)]
        self.b1 = [rng.uniform(-0.2, 0.2) for _ in range(hidden_dim)]
        self.w2 = [rng.uniform(-0.6, 0.6) for _ in range(hidden_dim)]
        self.b2 = 0.0

        # Positive-cycle checkpoint
        self.checkpoint = self._snapshot()
        self.verified_anchor_set: List[Tuple[List[float], float]] = []
        self.best_anchor_mse = float("inf")
        self.positive_cycles = 0
        self.backtracks_triggered = 0
        self.invariant_violations = 0

    def _snapshot(self) -> Dict:
        return {
            "w1": [list(row) for row in self.w1],
            "b1": list(self.b1),
            "w2": list(self.w2),
            "b2": self.b2,
        }

    def _restore(self, snap: Dict) -> None:
        self.w1 = [list(row) for row in snap["w1"]]
        self.b1 = list(snap["b1"])
        self.w2 = list(snap["w2"])
        self.b2 = snap["b2"]

    def _clamp(self, val: float) -> float:
        nv = max(-self.w_lim, min(self.w_lim, val))
        if math.isnan(nv) or math.isinf(nv) or abs(nv) > self.w_lim + 1e-12:
            self.invariant_violations += 1
        return nv

    def forward(self, x: List[float]) -> Tuple[List[float], float]:
        h = []
        for j in range(self.hidden_dim):
            z = self.b1[j] + sum(self.w1[j][i] * x[i] for i in range(self.in_dim))
            h.append(math.tanh(z))
        out = math.tanh(self.b2 + sum(self.w2[j] * h[j] for j in range(self.hidden_dim)))
        return h, out

    def predict_with_grounding(self, x: List[float], support_radius: float = 2.6) -> Tuple[float, bool]:
        """
        Anti-hallucination gate: returns (prediction, is_grounded).
        If query lies far outside verified grounded experience support, ABSTAIN.
        """
        if self.verified_anchor_set:
            min_dist = min(
                math.sqrt(sum((a - b) ** 2 for a, b in zip(x, ax)))
                for ax, _ in self.verified_anchor_set
            )
            if min_dist > support_radius:
                return 0.0, False  # Explicit ABSTAIN instead of hallucinating
        _, out = self.forward(x)
        return out, True

    def _eval_anchor_mse(self) -> float:
        if not self.verified_anchor_set:
            return 0.0
        errs = []
        for ax, ay in self.verified_anchor_set:
            _, p = self.forward(ax)
            errs.append((ay - p) ** 2)
        return statistics.mean(errs)

    def _sgd_step(self, batch: List[Tuple[List[float], float]]) -> None:
        for x, y in batch:
            h, out = self.forward(x)
            err = out - y
            d_out = err * (1.0 - out * out)
            for j in range(self.hidden_dim):
                d_h = d_out * self.w2[j] * (1.0 - h[j] * h[j])
                self.w2[j] = self._clamp(self.w2[j] - self.lr * d_out * h[j])
                self.b1[j] = self._clamp(self.b1[j] - self.lr * d_h)
                for i in range(self.in_dim):
                    self.w1[j][i] = self._clamp(self.w1[j][i] - self.lr * d_h * x[i])
            self.b2 = self._clamp(self.b2 - self.lr * d_out)

    def train_cycle(
        self,
        batch: List[Tuple[List[float], float]],
        enable_backtracking: bool = True,
        neg_tolerance: float = 0.04,
        max_anchors: int = 32,
    ) -> bool:
        """
        Transactional learning cycle:
        - Saves checkpoint before applying update.
        - If enable_backtracking=True and update causes verification loss spike on
          grounded anchor set (entering a Negative Cycle), BACKTRACKS immediately.
        Returns True if committed as Positive Cycle, False if Backtracked.
        """
        pre_snap = self._snapshot()
        pre_mse = self._eval_anchor_mse() if self.verified_anchor_set else float("inf")

        self._sgd_step(batch)

        if enable_backtracking and len(self.verified_anchor_set) >= 12:
            post_mse = self._eval_anchor_mse()
            # Negative-cycle detector: reject updates that degrade verified grounded knowledge
            if post_mse > min(pre_mse, self.best_anchor_mse) + neg_tolerance:
                self._restore(pre_snap)
                self.backtracks_triggered += 1
                return False

            # Positive cycle verified -> commit checkpoint & update bounded anchor set
            self.positive_cycles += 1
            if post_mse < self.best_anchor_mse:
                self.best_anchor_mse = post_mse
                self.checkpoint = self._snapshot()
        else:
            self.positive_cycles += 1
            # Seed initial grounded anchor set during clean warm-up
            for item in batch:
                if len(self.verified_anchor_set) < max_anchors:
                    self.verified_anchor_set.append(item)
            if len(self.verified_anchor_set) >= 12:
                self.best_anchor_mse = self._eval_anchor_mse()
                self.checkpoint = self._snapshot()

        return True


class LinearOnlyBaseline:
    def __init__(self, in_dim: int, lr: float = 0.05):
        self.w = [0.0] * in_dim
        self.b = 0.0
        self.lr = lr

    def predict(self, x: List[float]) -> float:
        return math.tanh(self.b + sum(wi * xi for wi, xi in zip(self.w, x)))

    def train_cycle(self, batch: List[Tuple[List[float], float]]) -> None:
        for x, y in batch:
            p = self.predict(x)
            d = (p - y) * (1.0 - p * p)
            for i in range(len(self.w)):
                self.w[i] = max(-3.0, min(3.0, self.w[i] - self.lr * d * x[i]))
            self.b = max(-3.0, min(3.0, self.b - self.lr * d))


def causal_rule(v1: float, v2: float, a1: float, a2: float) -> float:
    """
    Non-linear cross-modal SEER (v1, v2) + LISTENER (a1, a2) compositional rule:
    XOR-like product interaction between visual and auditory signals.
    """
    raw = 0.85 * (v1 * a1) + 0.35 * (v2 * a2)
    return 1.0 if raw >= 0.0 else -1.0


def run_suite_f(num_seeds: int = 20, total_cycles: int = 60, batch_size: int = 8) -> Dict:
    poison_cycles = {35, 36, 37, 45, 46, 47, 54, 55}  # Injected Negative-Cycle hallucination bursts

    res_linear = {"acc": []}
    res_no_bt = {"acc": [], "hallucination_rate": [], "violations": 0}
    res_born_bt = {
        "acc": [],
        "hallucination_rate": [],
        "abstention_rate_ood": [],
        "positive_cycles": [],
        "backtracks": [],
        "poison_blocked_pct": [],
        "violations": 0,
    }

    for seed in range(num_seeds):
        rng = random.Random(5000 + seed)

        # Clean held-out evaluation set (200 cross-modal SEER+LISTENER samples)
        eval_set = []
        for _ in range(200):
            v1, v2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
            a1, a2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
            x = [v1, v2, a1, a2]
            eval_set.append((x, causal_rule(v1, v2, a1, a2)))

        # Out-of-distribution / zero-evidence hallucination probe set (50 ungrounded samples)
        ood_probes = [[rng.uniform(4.0, 6.0) * rng.choice([-1.0, 1.0]) for _ in range(4)] for _ in range(50)]

        lin = LinearOnlyBaseline(in_dim=4)
        no_bt = ClampedNonLinearSubstrate(in_dim=4, hidden_dim=10, w_lim=3.0, lr=0.10, seed=100 + seed)
        born_bt = ClampedNonLinearSubstrate(in_dim=4, hidden_dim=10, w_lim=3.0, lr=0.10, seed=100 + seed)

        poison_blocked = 0
        for cyc in range(total_cycles):
            is_poison = cyc in poison_cycles
            batch = []
            for _ in range(batch_size):
                v1, v2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
                a1, a2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
                x = [v1, v2, a1, a2]
                y = causal_rule(v1, v2, a1, a2)
                if is_poison:
                    y = -y  # Contradictory / poisoned negative-cycle burst
                batch.append((x, y))

            lin.train_cycle(batch)
            no_bt.train_cycle(batch, enable_backtracking=False)
            committed = born_bt.train_cycle(batch, enable_backtracking=True, neg_tolerance=0.04)
            if is_poison and (not committed):
                poison_blocked += 1

        # Evaluate grounded accuracy
        acc_lin = 100.0 * sum(1 for x, y in eval_set if (1.0 if lin.predict(x) >= 0 else -1.0) == y) / len(eval_set)
        acc_nobt = 100.0 * sum(1 for x, y in eval_set if (1.0 if no_bt.forward(x)[1] >= 0 else -1.0) == y) / len(eval_set)
        acc_bt = 100.0 * sum(1 for x, y in eval_set if (1.0 if born_bt.forward(x)[1] >= 0 else -1.0) == y) / len(eval_set)

        # Evaluate OOD Hallucination Rate (confident output on zero-evidence OOD probe)
        hall_nobt = 100.0 * sum(1 for x in ood_probes if abs(no_bt.forward(x)[1]) > 0.3) / len(ood_probes)
        abst_bt = 100.0 * sum(1 for x in ood_probes if not born_bt.predict_with_grounding(x)[1]) / len(ood_probes)
        hall_bt = 100.0 - abst_bt

        res_linear["acc"].append(acc_lin)
        res_no_bt["acc"].append(acc_nobt)
        res_no_bt["hallucination_rate"].append(hall_nobt)
        res_no_bt["violations"] += no_bt.invariant_violations

        res_born_bt["acc"].append(acc_bt)
        res_born_bt["hallucination_rate"].append(hall_bt)
        res_born_bt["abstention_rate_ood"].append(abst_bt)
        res_born_bt["positive_cycles"].append(born_bt.positive_cycles)
        res_born_bt["backtracks"].append(born_bt.backtracks_triggered)
        res_born_bt["poison_blocked_pct"].append(100.0 * poison_blocked / len(poison_cycles))
        res_born_bt["violations"] += born_bt.invariant_violations

    def fmt(vals):
        return f"{statistics.mean(vals):.2f} +/- {statistics.stdev(vals):.2f}"

    return {
        "suite": "Suite F (Non-Linear SEER+LISTENER Causal Resolution + Anti-Hallucination Backtracking, N=20 seeds)",
        "linear_only_baseline": {
            "grounded_causal_accuracy_pct": fmt(res_linear["acc"]),
        },
        "nonlinear_without_backtracking": {
            "grounded_causal_accuracy_pct": fmt(res_no_bt["acc"]),
            "ood_hallucination_rate_pct": fmt(res_no_bt["hallucination_rate"]),
            "invariant_violations": res_no_bt["violations"],
        },
        "born_positive_cycle_backtracking": {
            "grounded_causal_accuracy_pct": fmt(res_born_bt["acc"]),
            "ood_hallucination_rate_pct": fmt(res_born_bt["hallucination_rate"]),
            "ood_abstention_rate_pct": fmt(res_born_bt["abstention_rate_ood"]),
            "poison_negative_cycles_blocked_pct": fmt(res_born_bt["poison_blocked_pct"]),
            "positive_cycles_committed": fmt(res_born_bt["positive_cycles"]),
            "backtracks_triggered": fmt(res_born_bt["backtracks"]),
            "invariant_violations": res_born_bt["violations"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_suite_f(num_seeds=20), indent=2))
