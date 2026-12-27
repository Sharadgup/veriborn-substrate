"""F01: Clamped Neural Graph Substrate (100% Pure Python Standard Library)."""

import hashlib
import json
import math
import random
from typing import Dict, List, Tuple


class ClampedNeuralGraph:
    """Deterministic neural graph with strict hard weight clamping [-W_lim, W_lim]."""

    def __init__(self, num_nodes: int, num_edges: int, w_lim: float = 1.0, seed: int = 42):
        self.num_nodes = num_nodes
        self.w_lim = w_lim
        rng = random.Random(seed)
        self.activations: List[float] = [0.0] * num_nodes
        self.edges: List[Tuple[int, int, float]] = []
        used = set()
        while len(self.edges) < num_edges:
            u = rng.randrange(num_nodes)
            v = rng.randrange(num_nodes)
            if u != v and (u, v) not in used:
                used.add((u, v))
                w = max(-w_lim, min(w_lim, rng.uniform(-0.5, 0.5)))
                self.edges.append((u, v, w))

    def step(self, external_inputs: Dict[int, float], lr: float = 0.01) -> int:
        next_act = [0.0] * self.num_nodes
        for idx, val in external_inputs.items():
            next_act[idx] += val
        for u, v, w in self.edges:
            next_act[v] += self.activations[u] * w
        self.activations = [math.tanh(x) for x in next_act]

        violations = 0
        updated: List[Tuple[int, int, float]] = []
        for u, v, w in self.edges:
            dw = lr * (self.activations[u] * self.activations[v] - 0.1 * w)
            nw = max(-self.w_lim, min(self.w_lim, w + dw))
            if math.isnan(nw) or math.isinf(nw) or abs(nw) > self.w_lim + 1e-12:
                violations += 1
            updated.append((u, v, nw))
        self.edges = updated
        return violations

    def state_hash(self) -> str:
        payload = json.dumps(
            {
                "a": [round(x, 10) for x in self.activations],
                "e": [(u, v, round(w, 10)) for u, v, w in self.edges],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
