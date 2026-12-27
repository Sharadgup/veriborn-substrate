#!/usr/bin/env python3
"""
PROJECT BORN v1.0 — Suite G: 100% Label-Free, Pre-Training-Free Self-Resolvable Adaptation
Pure Python Standard Library ONLY (Zero NumPy, PyTorch, external ML, or external AI APIs).

Modules Implemented & Audited:
  1. Cross-Modal Predictive Coding (SEER v_t <-> LISTENER a_t; ZERO external y_true labels)
  2. Dynamic Self-Growing & Need-Pruning Topology (Neurogenesis H_min..H_max + Utility Pruning)
  3. Cross-Modal Coherence Gate (kappa_t) + Transactional Positive-Cycle Backtracking
  4. F04 Sync-Window Episodic Self-Replay (Catastrophic Forgetting Mitigation)
  5. Ephemeral Key Derivation (HKDF-SHA256 in pure Python) + Fail-Closed HMAC-SHA256 Manifest Signing
  6. Self-Check Fault-Injection Tracker (explicit pass/fail audit of every safety & integrity module)
"""

import hashlib
import hmac
import json
import math
import random
import secrets
import statistics
import time
from typing import Dict, List, Tuple


# =============================================================================
# MODULE 5: PURE-PYTHON HKDF-SHA256 & FAIL-CLOSED MANIFEST INTEGRITY
# =============================================================================
def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256 in 100% Pure Python Standard Library."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = b""
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm += t
        counter += 1
    return okm[:length]


class EphemeralSyncVault:
    """
    Never stores static plaintext API keys in code.
    Derives per-cycle ephemeral signing key from runtime master seed + cycle nonce + state hash.
    """

    def __init__(self):
        self._ephemeral_master = secrets.token_bytes(32)  # 256-bit runtime entropy
        self.used_nonces = set()

    def seal_checkpoint(self, cycle_id: int, state_payload: Dict) -> Dict:
        nonce = secrets.token_hex(16)
        canonical = json.dumps(state_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        state_sha = hashlib.sha256(canonical).hexdigest()
        ekey = hkdf_sha256(
            self._ephemeral_master,
            salt=bytes.fromhex(nonce),
            info=f"BORN_F05_CYCLE_{cycle_id}".encode("utf-8"),
        )
        tag = hmac.new(ekey, canonical, hashlib.sha256).hexdigest()
        return {"cycle_id": cycle_id, "nonce": nonce, "sha256": state_sha, "hmac": tag, "payload": state_payload}

    def verify_checkpoint(self, packet: Dict, check_replay: bool = True) -> Tuple[bool, str]:
        nonce = packet.get("nonce", "")
        if check_replay and nonce in self.used_nonces:
            return False, "REPLAY_NONCE_REJECTED"
        canonical = json.dumps(packet["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        actual_sha = hashlib.sha256(canonical).hexdigest()
        if not hmac.compare_digest(actual_sha, packet.get("sha256", "")):
            return False, "CANONICAL_SHA256_MISMATCH"
        ekey = hkdf_sha256(
            self._ephemeral_master,
            salt=bytes.fromhex(nonce),
            info=f"BORN_F05_CYCLE_{packet['cycle_id']}".encode("utf-8"),
        )
        expected_tag = hmac.new(ekey, canonical, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, packet.get("hmac", "")):
            return False, "HMAC_TAG_MISMATCH"
        if check_replay:
            self.used_nonces.add(nonce)
        return True, "VERIFIED_OK"


# =============================================================================
# MODULES 1–4: DYNAMIC LABEL-FREE CROSS-MODAL PREDICTIVE SUBSTRATE
# =============================================================================
class DynamicPredictiveSubstrate:
    """
    Predicts LISTENER a_t from SEER v_t (v_t -> hidden tanh -> a_hat_t) purely via
    self-supervised cross-modal prediction error. ZERO external labels.
    """

    def __init__(
        self,
        dv: int,
        da: int,
        h_init: int = 2,
        h_min: int = 2,
        h_max: int = 16,
        w_lim: float = 2.5,
        lr: float = 0.09,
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

        # Dynamic node parameters
        self.w_in: List[List[float]] = []   # H x dv
        self.b_in: List[float] = []         # H
        self.w_out: List[List[float]] = []  # da x H
        self.b_out: List[float] = [0.0] * da
        self.node_utility: List[float] = []
        self.node_age: List[int] = []

        for _ in range(h_init):
            self._spawn_node(init_scale=0.45)

        # Sensory memory & bounded episodic buffer (max 32 slots)
        self.prev_v = [0.0] * dv
        self.prev_a = [0.0] * da
        self.episodic_buffer: List[Tuple[float, List[float], List[float]]] = []
        self.max_buffer = 32

        # Telemetry & strict invariant counters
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

    def _spawn_node(self, init_scale: float = 0.4, seed_v: List[float] = None) -> None:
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
        return {
            "w_in": [list(r) for r in self.w_in],
            "b_in": list(self.b_in),
            "w_out": [list(r) for r in self.w_out],
            "b_out": list(self.b_out),
            "u": list(self.node_utility),
            "age": list(self.node_age),
        }

    def _restore(self, snap: Dict) -> None:
        self.w_in = [list(r) for r in snap["w_in"]]
        self.b_in = list(snap["b_in"])
        self.w_out = [list(r) for r in snap["w_out"]]
        self.b_out = list(snap["b_out"])
        self.node_utility = list(snap["u"])
        self.node_age = list(snap["age"])

    def forward(self, v: List[float]) -> Tuple[List[float], List[float]]:
        h = []
        for j in range(self.num_nodes):
            z = self.b_in[j] + sum(self.w_in[j][i] * v[i] for i in range(self.dv))
            h.append(math.tanh(z))
        a_hat = []
        for k in range(self.da):
            z_out = self.b_out[k] + sum(self.w_out[k][j] * h[j] for j in range(self.num_nodes))
            a_hat.append(math.tanh(z_out))
        return h, a_hat

    def mse(self, v: List[float], a: List[float]) -> float:
        _, a_hat = self.forward(v)
        return sum((ai - ahi) ** 2 for ai, ahi in zip(a, a_hat)) / self.da

    def _sgd_one(self, v: List[float], a: List[float], lr_scale: float = 1.0) -> float:
        h, a_hat = self.forward(v)
        lr = self.lr * lr_scale
        errs = [a_hat[k] - a[k] for k in range(self.da)]
        loss = sum(e * e for e in errs) / self.da
        d_out = [errs[k] * (1.0 - a_hat[k] * a_hat[k]) for k in range(self.da)]

        for j in range(self.num_nodes):
            d_h = sum(d_out[k] * self.w_out[k][j] for k in range(self.da)) * (1.0 - h[j] * h[j])
            # Track exponential moving utility (magnitude of contribution)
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
        return loss

    def observe_step(self, v: List[float], a: List[float], step_idx: int) -> Dict:
        dv_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(v, self.prev_v)))
        da_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, self.prev_a)))
        coherence = (2.0 * dv_mag * da_mag) / (dv_mag * dv_mag + da_mag * da_mag + 1e-6)
        pre_err = self.mse(v, a)

        self.prev_v = list(v)
        self.prev_a = list(a)
        self.edge_history.append(self.num_edges)

        # Gate 1: Redundancy filter (need-driven: skip static background when already well-predicted)
        if self.enable_coherence_gate and dv_mag < 0.12 and da_mag < 0.12 and pre_err < 0.06:
            self.redundant_skipped += 1
            return {"status": "SKIPPED_REDUNDANT", "err": pre_err, "coherence": coherence}

        # Gate 2: Cross-Modal Coherence Gate (reject incoherent single-modality noise/hallucination bursts)
        if self.enable_coherence_gate and (dv_mag > 0.35 or da_mag > 0.35) and coherence < 0.32:
            self.noise_rejected += 1
            return {"status": "REJECTED_INCOHERENT_NOISE", "err": pre_err, "coherence": coherence}

        # Transactional Positive-Cycle Backtracking on recent coherent episodic anchors
        snap = self._snapshot()
        anchor_pre = (
            statistics.mean(self.mse(bv, ba) for _, bv, ba in self.episodic_buffer[-12:])
            if len(self.episodic_buffer) >= 8
            else 0.0
        )

        # Apply self-supervised predictive coding update
        self._sgd_one(v, a, lr_scale=1.0)

        if self.enable_backtracking and len(self.episodic_buffer) >= 8:
            anchor_post = statistics.mean(self.mse(bv, ba) for _, bv, ba in self.episodic_buffer[-12:])
            # Detect sudden destabilizing negative cycle (> 0.22 spike in a single step)
            if anchor_post > anchor_pre + 0.22:
                self._restore(snap)
                self.backtracks += 1
                return {"status": "BACKTRACKED_NEGATIVE_CYCLE", "err": pre_err, "coherence": coherence}

        self.positive_cycles += 1
        self.rolling_errors.append(pre_err)
        if len(self.rolling_errors) > 20:
            self.rolling_errors.pop(0)

        # Update bounded 32-slot episodic working set (diverse high-need buffer)
        if len(self.episodic_buffer) < self.max_buffer:
            self.episodic_buffer.append((pre_err, list(v), list(a)))
        else:
            # Replace oldest low-error slot to preserve both old & new regimes
            replace_idx = min(range(len(self.episodic_buffer)), key=lambda idx: self.episodic_buffer[idx][0])
            if pre_err > self.episodic_buffer[replace_idx][0] * 0.7:
                self.episodic_buffer[replace_idx] = (pre_err, list(v), list(a))

        # Dynamic Neurogenesis (Self-Growing Topology when unresolved error stalls)
        if (
            self.enable_growth
            and len(self.rolling_errors) == 20
            and statistics.mean(self.rolling_errors) > 0.16
            and self.num_nodes < self.h_max
            and step_idx % 12 == 0
        ):
            self._spawn_node(init_scale=0.35, seed_v=v)
            self.nodes_grown += 1

        # F04 60-step Sync-Window Consolidation (Self-Replay + Need-Driven Pruning)
        if step_idx > 0 and step_idx % 60 == 0:
            if self.enable_replay and self.episodic_buffer:
                for _ in range(3):
                    for _, bv, ba in self.episodic_buffer:
                        self._sgd_one(bv, ba, lr_scale=0.35)
            self._prune_low_utility_nodes()

        return {"status": "ADAPTED_POSITIVE", "err": pre_err, "coherence": coherence}


# =============================================================================
# 3-STAGE LABEL-FREE MULTIMODAL WORLD GENERATOR (SEER v_t -> LISTENER a_t)
# =============================================================================
def world_rule_a(v: List[float]) -> List[float]:
    # Non-linear cross-modal mapping A (e.g. visual interaction -> stereo audio features)
    a0 = math.tanh(1.4 * (v[0] * v[1]) + 0.5 * v[2])
    a1 = math.tanh(1.2 * (v[2] * v[3]) - 0.6 * v[0])
    return [a0, a1]


def world_rule_b(v: List[float]) -> List[float]:
    # Shifted non-linear cross-modal mapping B (environment shift)
    a0 = math.tanh(-1.3 * (v[0] * v[2]) + 0.7 * v[3])
    a1 = math.tanh(1.3 * (v[1] * v[3]) + 0.5 * v[1])
    return [a0, a1]


def run_suite_g_benchmark(num_seeds: int = 20) -> Dict:
    dv, da = 4, 2
    t0 = time.perf_counter()

    # 1. Self-check module audit (Vault + Cryptographic Integrity + Fault Injection)
    vault = EphemeralSyncVault()
    sample_state = {"nodes": 6, "edges": 36, "phase": "SuiteG"}
    pkt = vault.seal_checkpoint(cycle_id=1, state_payload=sample_state)
    ok_clean, msg_clean = vault.verify_checkpoint(pkt, check_replay=True)
    ok_replay, msg_replay = vault.verify_checkpoint(pkt, check_replay=True)  # Must FAIL (replay)

    tampered_pkt = json.loads(json.dumps(pkt))
    tampered_pkt["payload"]["nodes"] = 99
    ok_tamper, msg_tamper = vault.verify_checkpoint(tampered_pkt, check_replay=False)  # Must FAIL

    forged_hmac_pkt = json.loads(json.dumps(pkt))
    forged_hmac_pkt["hmac"] = "0" * 64
    ok_hmac, msg_hmac = vault.verify_checkpoint(forged_hmac_pkt, check_replay=False)  # Must FAIL

    crypto_audit = {
        "clean_seal_and_verify": ok_clean and msg_clean == "VERIFIED_OK",
        "replay_attack_blocked": (not ok_replay) and msg_replay == "REPLAY_NONCE_REJECTED",
        "payload_tamper_blocked": (not ok_tamper) and msg_tamper == "CANONICAL_SHA256_MISMATCH",
        "forged_hmac_blocked": (not ok_hmac) and msg_hmac == "HMAC_TAG_MISMATCH",
    }

    # 2. Multi-seed 3-stage label-free adaptation benchmark
    buckets = {
        "fixed_small_static": {"r1_mse": [], "r2_mse": [], "r1_ret_mse": [], "avg_edges": [], "noise_rej": [], "violations": 0},
        "fixed_large_unfiltered": {"r1_mse": [], "r2_mse": [], "r1_ret_mse": [], "avg_edges": [], "noise_rej": [], "violations": 0},
        "born_suite_g": {
            "r1_mse": [], "r2_mse": [], "r1_ret_mse": [], "avg_edges": [],
            "final_nodes": [], "grown": [], "pruned": [], "noise_rej": [], "redundant_skip": [],
            "backtracks": [], "violations": 0,
        },
    }

    for seed in range(num_seeds):
        rng = random.Random(9000 + seed)
        # Held-out clean evaluation sets for Rule A & Rule B
        eval_a = []
        eval_b = []
        for _ in range(120):
            v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.15) for _ in range(dv)]
            eval_a.append((v, world_rule_a(v)))
            eval_b.append((v, world_rule_b(v)))

        # Build 300-step label-free multimodal stream
        stream = []
        bg_v = [0.05] * dv
        bg_a = world_rule_a(bg_v)
        for t in range(300):
            if t < 120:
                # Stage 1: Rule A + 40% redundant background
                if t % 5 in (1, 3):
                    v = [b + rng.gauss(0, 0.02) for b in bg_v]
                    a = [b + rng.gauss(0, 0.02) for b in bg_a]
                else:
                    v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.15) for _ in range(dv)]
                    a = world_rule_a(v)
            elif t < 240:
                # Stage 2: Rule B + 20 injected incoherent noise/hallucination bursts
                if t in range(150, 160) or t in range(200, 210):
                    # Incoherent burst: audio spikes randomly while visual is flat!
                    v = [b + rng.gauss(0, 0.01) for b in bg_v]
                    a = [rng.uniform(-1.0, 1.0) for _ in range(da)]
                else:
                    v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.15) for _ in range(dv)]
                    a = world_rule_b(v)
            else:
                # Stage 3: Interleaved Rule A & Rule B re-adaptation + retention
                v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.15) for _ in range(dv)]
                a = world_rule_a(v) if t % 2 == 0 else world_rule_b(v)
            stream.append((v, a))

        configs = [
            ("fixed_small_static", dict(h_init=2, h_min=2, h_max=2, enable_growth=False, enable_pruning=False, enable_coherence_gate=False, enable_backtracking=False, enable_replay=False)),
            ("fixed_large_unfiltered", dict(h_init=16, h_min=16, h_max=16, enable_growth=False, enable_pruning=False, enable_coherence_gate=False, enable_backtracking=False, enable_replay=False)),
            ("born_suite_g", dict(h_init=2, h_min=2, h_max=16, enable_growth=True, enable_pruning=True, enable_coherence_gate=True, enable_backtracking=True, enable_replay=True)),
        ]

        for name, cfg in configs:
            sub = DynamicPredictiveSubstrate(dv=dv, da=da, seed=300 + seed, **cfg)
            r1_mse = r2_mse = 0.0
            for t, (v, a) in enumerate(stream):
                sub.observe_step(v, a, step_idx=t)
                if t == 119:
                    r1_mse = statistics.mean(sub.mse(ev, ea) for ev, ea in eval_a)
                if t == 239:
                    r2_mse = statistics.mean(sub.mse(ev, ea) for ev, ea in eval_b)

            # Retention of Rule A after Stage 2+3
            r1_ret_mse = statistics.mean(sub.mse(ev, ea) for ev, ea in eval_a)
            b = buckets[name]
            b["r1_mse"].append(r1_mse)
            b["r2_mse"].append(r2_mse)
            b["r1_ret_mse"].append(r1_ret_mse)
            b["avg_edges"].append(statistics.mean(sub.edge_history))
            b["noise_rej"].append(sub.noise_rejected)
            b["violations"] += sub.invariant_violations
            if name == "born_suite_g":
                b["final_nodes"].append(sub.num_nodes)
                b["grown"].append(sub.nodes_grown)
                b["pruned"].append(sub.nodes_pruned)
                b["redundant_skip"].append(sub.redundant_skipped)
                b["backtracks"].append(sub.backtracks)

    def fmt(vals):
        return f"{statistics.mean(vals):.4f} +/- {statistics.stdev(vals):.4f}"

    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "suite": "Suite G (100% Label-Free Cross-Modal Predictive Coding + Dynamic Topology + Coherence/Backtracking + F04 Replay, N=20 seeds)",
        "elapsed_seconds": elapsed_s,
        "cryptographic_self_check_audit": crypto_audit,
        "systems": {
            name: {
                "stage1_ruleA_mse": fmt(b["r1_mse"]),
                "stage2_ruleB_mse": fmt(b["r2_mse"]),
                "stage3_ruleA_retention_mse": fmt(b["r1_ret_mse"]),
                "avg_active_edges": fmt(b["avg_edges"]),
                "incoherent_noise_rejected": fmt(b["noise_rej"]),
                "invariant_violations": b["violations"],
                **(
                    {
                        "final_hidden_nodes": fmt(b["final_nodes"]),
                        "nodes_grown": fmt(b["grown"]),
                        "nodes_pruned": fmt(b["pruned"]),
                        "redundant_steps_skipped": fmt(b["redundant_skip"]),
                        "negative_cycle_backtracks": fmt(b["backtracks"]),
                    }
                    if name == "born_suite_g"
                    else {}
                ),
            }
            for name, b in buckets.items()
        },
        "edge_efficiency_vs_fixed_large_pct": round(
            100.0 * (1.0 - statistics.mean(buckets["born_suite_g"]["avg_edges"]) / statistics.mean(buckets["fixed_large_unfiltered"]["avg_edges"])),
            2,
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run_suite_g_benchmark(num_seeds=20), indent=2))
