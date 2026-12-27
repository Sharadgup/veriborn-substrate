"""
Adaptive Pure-Python Substrates for PROJECT BORN v1.0 (Zero external dependencies):
  - StrictNeedGatedSubstrate (Suite E: Need-Driven Multimodal Gating)
  - ClampedNonLinearSubstrate (Suite F: Non-Linear Causal Resolution + Positive-Cycle Backtracking)
  - DynamicPredictiveSubstrate (Suite G: Label-Free Cross-Modal Predictive Coding + Growth/Pruning)
  - ProjectBornPurePython (Suite H: Streaming Concept-Drift Need-Gated Classifier)
"""

import math
import random
import statistics
from typing import Dict, List, Optional, Tuple


class StrictNeedGatedSubstrate:
    def __init__(self, dim: int, w_lim: float = 2.0, need_threshold: float = 0.22, max_active_slots: int = 32, lr: float = 0.22):
        self.dim = dim
        self.w_lim = w_lim
        self.need_threshold = need_threshold
        self.max_active_slots = max_active_slots
        self.lr = lr
        self.weights = [0.0] * dim
        self.last_seen = [0.0] * dim
        self.active_working_set: List[Tuple[float, List[float], float]] = []
        self.ingested_count = 0
        self.gated_out_count = 0
        self.invariant_violations = 0

    def predict(self, x: List[float]) -> float:
        return sum(w * xi for w, xi in zip(self.weights, x))

    def observe_and_adapt(self, x: List[float], y_true: float, unfiltered: bool = False) -> Tuple[float, bool]:
        delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, self.last_seen)))
        pred = self.predict(x)
        err = y_true - pred
        need_score = 0.5 * delta + 0.5 * abs(err)

        if (not unfiltered) and (need_score < self.need_threshold):
            self.gated_out_count += 1
            return err * err, False

        self.ingested_count += 1
        self.last_seen = list(x)
        self.active_working_set.append((need_score, list(x), y_true))
        if (not unfiltered) and len(self.active_working_set) > self.max_active_slots:
            self.active_working_set.sort(key=lambda item: item[0], reverse=True)
            self.active_working_set = self.active_working_set[: self.max_active_slots]

        norm2 = sum(xi * xi for xi in x) + 1e-6
        step = self.lr / norm2
        for i in range(self.dim):
            nw = max(-self.w_lim, min(self.w_lim, self.weights[i] + step * err * x[i]))
            if math.isnan(nw) or math.isinf(nw) or abs(nw) > self.w_lim + 1e-12:
                self.invariant_violations += 1
            self.weights[i] = nw
        return err * err, True


class ClampedNonLinearSubstrate:
    def __init__(self, in_dim: int, hidden_dim: int = 10, w_lim: float = 3.0, lr: float = 0.08, seed: int = 0):
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.w_lim = w_lim
        self.lr = lr
        self.w1 = [[rng.uniform(-0.6, 0.6) for _ in range(in_dim)] for _ in range(hidden_dim)]
        self.b1 = [rng.uniform(-0.2, 0.2) for _ in range(hidden_dim)]
        self.w2 = [rng.uniform(-0.6, 0.6) for _ in range(hidden_dim)]
        self.b2 = 0.0
        self.checkpoint = self._snapshot()
        self.verified_anchor_set: List[Tuple[List[float], float]] = []
        self.best_anchor_mse = float("inf")
        self.positive_cycles = 0
        self.backtracks_triggered = 0
        self.invariant_violations = 0

    def _snapshot(self) -> Dict:
        return {"w1": [list(r) for r in self.w1], "b1": list(self.b1), "w2": list(self.w2), "b2": self.b2}

    def _restore(self, snap: Dict) -> None:
        self.w1 = [list(r) for r in snap["w1"]]
        self.b1 = list(snap["b1"])
        self.w2 = list(snap["w2"])
        self.b2 = snap["b2"]

    def _clamp(self, val: float) -> float:
        nv = max(-self.w_lim, min(self.w_lim, val))
        if math.isnan(nv) or math.isinf(nv) or abs(nv) > self.w_lim + 1e-12:
            self.invariant_violations += 1
        return nv

    def forward(self, x: List[float]) -> Tuple[List[float], float]:
        h = [math.tanh(self.b1[j] + sum(self.w1[j][i] * x[i] for i in range(self.in_dim))) for j in range(self.hidden_dim)]
        out = math.tanh(self.b2 + sum(self.w2[j] * h[j] for j in range(self.hidden_dim)))
        return h, out

    def predict_with_grounding(self, x: List[float], support_radius: float = 2.6) -> Tuple[float, bool]:
        if self.verified_anchor_set:
            min_dist = min(math.sqrt(sum((a - b) ** 2 for a, b in zip(x, ax))) for ax, _ in self.verified_anchor_set)
            if min_dist > support_radius:
                return 0.0, False
        _, out = self.forward(x)
        return out, True

    def _eval_anchor_mse(self) -> float:
        if not self.verified_anchor_set:
            return 0.0
        return statistics.mean((ay - self.forward(ax)[1]) ** 2 for ax, ay in self.verified_anchor_set)

    def _sgd_step(self, batch: List[Tuple[List[float], float]]) -> None:
        for x, y in batch:
            h, out = self.forward(x)
            d_out = (out - y) * (1.0 - out * out)
            for j in range(self.hidden_dim):
                d_h = d_out * self.w2[j] * (1.0 - h[j] * h[j])
                self.w2[j] = self._clamp(self.w2[j] - self.lr * d_out * h[j])
                self.b1[j] = self._clamp(self.b1[j] - self.lr * d_h)
                for i in range(self.in_dim):
                    self.w1[j][i] = self._clamp(self.w1[j][i] - self.lr * d_h * x[i])
            self.b2 = self._clamp(self.b2 - self.lr * d_out)

    def train_cycle(self, batch: List[Tuple[List[float], float]], enable_backtracking: bool = True, neg_tolerance: float = 0.12, max_anchors: int = 48) -> bool:
        pre_snap = self._snapshot()
        pre_mse = self._eval_anchor_mse() if self.verified_anchor_set else float("inf")
        self._sgd_step(batch)
        if enable_backtracking and len(self.verified_anchor_set) >= 12:
            post_mse = self._eval_anchor_mse()
            if post_mse > min(pre_mse, self.best_anchor_mse) + neg_tolerance:
                self._restore(pre_snap)
                self.backtracks_triggered += 1
                return False
            self.positive_cycles += 1
            if post_mse < self.best_anchor_mse:
                self.best_anchor_mse = post_mse
                self.checkpoint = self._snapshot()
        else:
            self.positive_cycles += 1
            for item in batch:
                if len(self.verified_anchor_set) < max_anchors:
                    self.verified_anchor_set.append(item)
            if len(self.verified_anchor_set) >= 12:
                self.best_anchor_mse = self._eval_anchor_mse()
                self.checkpoint = self._snapshot()
        return True


class DynamicPredictiveSubstrate:
    def __init__(
        self,
        dv: int,
        da: int,
        h_init: int = 3,
        h_min: int = 3,
        h_max: int = 14,
        w_lim: float = 2.5,
        lr: float = 0.14,
        seed: int = 0,
        enable_growth: bool = True,
        enable_pruning: bool = True,
        enable_coherence_gate: bool = True,
        enable_backtracking: bool = True,
        enable_replay: bool = True,
    ):
        self.dv = dv
        self.da = da
        self.h_min = h_min
        self.h_max = h_max
        self.w_lim = w_lim
        self.lr = lr
        self.rng = random.Random(seed)
        self.enable_growth = enable_growth
        self.enable_pruning = enable_pruning
        self.enable_coherence_gate = enable_coherence_gate
        self.enable_backtracking = enable_backtracking
        self.enable_replay = enable_replay

        self.w_in: List[List[float]] = []
        self.b_in: List[float] = []
        self.w_out: List[List[float]] = []
        self.b_out: List[float] = [0.0] * da
        self.node_utility: List[float] = []
        self.node_age: List[int] = []
        for _ in range(h_init):
            self._spawn_node(init_scale=0.45)

        self.prev_v = [0.0] * dv
        self.prev_a = [0.0] * da
        self.episodic_buffer: List[Tuple[float, List[float], List[float]]] = []
        self.max_buffer = 48
        self.rolling_errors: List[float] = []
        self.nodes_grown = 0
        self.nodes_pruned = 0
        self.noise_rejected = 0
        self.redundant_skipped = 0
        self.positive_cycles = 0
        self.backtracks = 0
        self.invariant_violations = 0
        self.edge_history: List[int] = []

    @property
    def num_nodes(self) -> int:
        return len(self.b_in)

    @property
    def num_edges(self) -> int:
        return self.num_nodes * (self.dv + self.da)

    def _clamp(self, x: float) -> float:
        nx = max(-self.w_lim, min(self.w_lim, x))
        if math.isnan(nx) or math.isinf(nx) or abs(nx) > self.w_lim + 1e-12:
            self.invariant_violations += 1
        return nx

    def _spawn_node(self, init_scale: float = 0.4, seed_v: Optional[List[float]] = None) -> None:
        if seed_v is not None:
            norm = math.sqrt(sum(x * x for x in seed_v)) + 1e-6
            row = [self._clamp(0.5 * x / norm + self.rng.uniform(-0.15, 0.15)) for x in seed_v]
        else:
            row = [self.rng.uniform(-init_scale, init_scale) for _ in range(self.dv)]
        self.w_in.append(row)
        self.b_in.append(self.rng.uniform(-0.1, 0.1))
        for k in range(self.da):
            if len(self.w_out) <= k:
                self.w_out.append([])
            self.w_out[k].append(self.rng.uniform(-init_scale, init_scale))
        self.node_utility.append(0.35)
        self.node_age.append(0)

    def _prune_low_utility_nodes(self, prune_thresh: float = 0.045, min_age: int = 35) -> int:
        if not self.enable_pruning or self.num_nodes <= self.h_min:
            return 0
        pruned = 0
        idx = 0
        while idx < self.num_nodes and self.num_nodes > self.h_min:
            if self.node_age[idx] >= min_age and self.node_utility[idx] < prune_thresh:
                self.w_in.pop(idx)
                self.b_in.pop(idx)
                for k in range(self.da):
                    self.w_out[k].pop(idx)
                self.node_utility.pop(idx)
                self.node_age.pop(idx)
                self.nodes_pruned += 1
                pruned += 1
            else:
                idx += 1
        return pruned

    def _snapshot(self) -> Dict:
        return {"w_in": [list(r) for r in self.w_in], "b_in": list(self.b_in), "w_out": [list(r) for r in self.w_out], "b_out": list(self.b_out), "u": list(self.node_utility), "age": list(self.node_age)}

    def _restore(self, snap: Dict) -> None:
        self.w_in = [list(r) for r in snap["w_in"]]
        self.b_in = list(snap["b_in"])
        self.w_out = [list(r) for r in snap["w_out"]]
        self.b_out = list(snap["b_out"])
        self.node_utility = list(snap["u"])
        self.node_age = list(snap["age"])

    def forward(self, v: List[float]) -> Tuple[List[float], List[float]]:
        h = [math.tanh(self.b_in[j] + sum(self.w_in[j][i] * v[i] for i in range(self.dv))) for j in range(self.num_nodes)]
        a_hat = [math.tanh(self.b_out[k] + sum(self.w_out[k][j] * h[j] for j in range(self.num_nodes))) for k in range(self.da)]
        return h, a_hat

    def mse(self, v: List[float], a: List[float]) -> float:
        _, a_hat = self.forward(v)
        return sum((ai - ahi) ** 2 for ai, ahi in zip(a, a_hat)) / self.da

    def _sgd_one(self, v: List[float], a: List[float], lr_scale: float = 1.0) -> float:
        h, a_hat = self.forward(v)
        lr = self.lr * lr_scale
        errs = [a_hat[k] - a[k] for k in range(self.da)]
        d_out = [errs[k] * (1.0 - a_hat[k] * a_hat[k]) for k in range(self.da)]
        for j in range(self.num_nodes):
            d_h = sum(d_out[k] * self.w_out[k][j] for k in range(self.da)) * (1.0 - h[j] * h[j])
            contrib = abs(h[j]) * sum(abs(self.w_out[k][j]) for k in range(self.da)) / self.da
            self.node_utility[j] = 0.92 * self.node_utility[j] + 0.08 * contrib
            self.node_age[j] += 1
            for k in range(self.da):
                self.w_out[k][j] = self._clamp(self.w_out[k][j] - lr * d_out[k] * h[j])
            self.b_in[j] = self._clamp(self.b_in[j] - lr * d_h)
            for i in range(self.dv):
                self.w_in[j][i] = self._clamp(self.w_in[j][i] - lr * d_h * v[i])
        for k in range(self.da):
            self.b_out[k] = self._clamp(self.b_out[k] - lr * d_out[k])
        return sum(e * e for e in errs) / self.da

    def observe_step(self, v: List[float], a: List[float], step_idx: int) -> Dict:
        dv_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(v, self.prev_v)))
        da_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, self.prev_a)))
        coherence = (2.0 * dv_mag * da_mag) / (dv_mag * dv_mag + da_mag * da_mag + 1e-6)
        pre_err = self.mse(v, a)
        self.prev_v, self.prev_a = list(v), list(a)
        self.edge_history.append(self.num_edges)

        if self.enable_coherence_gate and (dv_mag > 0.35 or da_mag > 0.35) and coherence < 0.32:
            self.noise_rejected += 1
            return {"status": "REJECTED_INCOHERENT_NOISE", "err": pre_err, "coherence": coherence}

        snap = self._snapshot()
        anchor_pre = statistics.mean(self.mse(bv, ba) for _, bv, ba in self.episodic_buffer[-12:]) if len(self.episodic_buffer) >= 8 else 0.0
        self._sgd_one(v, a, lr_scale=1.0)

        if self.enable_backtracking and len(self.episodic_buffer) >= 8:
            anchor_post = statistics.mean(self.mse(bv, ba) for _, bv, ba in self.episodic_buffer[-12:])
            if anchor_post > anchor_pre + 0.22:
                self._restore(snap)
                self.backtracks += 1
                return {"status": "BACKTRACKED_NEGATIVE_CYCLE", "err": pre_err, "coherence": coherence}

        self.positive_cycles += 1
        self.rolling_errors.append(pre_err)
        if len(self.rolling_errors) > 20:
            self.rolling_errors.pop(0)

        if len(self.episodic_buffer) < self.max_buffer:
            self.episodic_buffer.append((pre_err, list(v), list(a)))
        else:
            replace_idx = min(range(len(self.episodic_buffer)), key=lambda idx: self.episodic_buffer[idx][0])
            if pre_err > self.episodic_buffer[replace_idx][0] * 0.7:
                self.episodic_buffer[replace_idx] = (pre_err, list(v), list(a))

        if self.enable_growth and len(self.rolling_errors) == 20 and statistics.mean(self.rolling_errors) > 0.16 and self.num_nodes < self.h_max and step_idx % 12 == 0:
            self._spawn_node(init_scale=0.35, seed_v=v)
            self.nodes_grown += 1

        if step_idx > 0 and step_idx % 60 == 0:
            self._prune_low_utility_nodes()
        return {"status": "ADAPTED_POSITIVE", "err": pre_err, "coherence": coherence}


class ProjectBornPurePython:
    """Streaming concept-drift classifier in 100% Pure Python Standard Library."""

    def __init__(self, dim: int, w_lim: float = 4.0, lr: float = 0.22, need_margin: float = 0.12, max_slots: int = 48):
        self.dim = dim
        self.w_lim = w_lim
        self.lr = lr
        self.need_margin = need_margin
        self.max_slots = max_slots
        self.w = [0.0] * dim
        self.b = 0.0
        self.active_buffer: List[Tuple[List[float], int]] = []
        self.updates = 0
        self.skipped = 0
        self.violations = 0

    def _sigmoid(self, z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def _clamp(self, val: float) -> float:
        nv = max(-self.w_lim, min(self.w_lim, val))
        if math.isnan(nv) or math.isinf(nv) or abs(nv) > self.w_lim + 1e-12:
            self.violations += 1
        return nv

    def predict_proba(self, x: List[float]) -> float:
        return self._sigmoid(self.b + sum(wi * xi for wi, xi in zip(self.w, x)))

    def predict(self, x: List[float]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def _step(self, x: List[float], y: int, lr_scale: float = 1.0) -> None:
        err = self.predict_proba(x) - y
        lr = self.lr * lr_scale
        for i in range(self.dim):
            self.w[i] = self._clamp(self.w[i] - lr * err * x[i])
        self.b = self._clamp(self.b - lr * err)

    def observe(self, x: List[float], y: int, step_idx: int) -> None:
        if abs(self.predict_proba(x) - y) < self.need_margin:
            self.skipped += 1
            return
        self.updates += 1
        self._step(x, y, lr_scale=1.0)
        self.active_buffer.append((x, y))
        if len(self.active_buffer) > self.max_slots:
            self.active_buffer.pop(0)
        if step_idx > 0 and step_idx % 30 == 0 and self.active_buffer:
            for bx, by in self.active_buffer[-16:]:
                self._step(bx, by, lr_scale=0.30)
