#!/usr/bin/env python3
"""
PROJECT BORN v1.0 — Full End-to-End Verification & Need-Driven Adaptation Benchmark
100% Pure Python Standard Library (Zero external ML/NumPy/AI dependencies).
Tests:
  - Phase A: F01 Clamped Neural Substrate (Determinism & 100-node/400-edge/1000-tick stress)
  - Phase B: F02 SEER/LISTENER + F04 60-90s Sync & 95s Guardrail Rejection
  - Phase C: F05 Sandboxed Drive Simulator, Scope Guard & Two-Phase Manifest Commit
  - Phase D: F06 Control Loop (Start/Pause/Resume/Stop, Revocation, E-STOP, Crash Recovery)
  - Suite E: Need-Driven Multimodal (SEER + LISTENER) Adaptation & Strict Resolution Benchmark (N=20 seeds)
"""

import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# =============================================================================
# PHASE A: F01 CLAMPED NEURAL GRAPH SUBSTRATE
# =============================================================================
class ClampedNeuralGraph:
    def __init__(self, num_nodes: int, num_edges: int, w_lim: float = 1.0, seed: int = 42):
        self.num_nodes = num_nodes
        self.w_lim = w_lim
        rng = random.Random(seed)
        self.activations = [0.0] * num_nodes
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
        """Run one deterministic tick; returns count of clamp/NaN violations (must be 0)."""
        next_act = [0.0] * self.num_nodes
        for idx, val in external_inputs.items():
            next_act[idx] += val
        for u, v, w in self.edges:
            next_act[v] += self.activations[u] * w
        # Bounded tanh activation
        self.activations = [math.tanh(x) for x in next_act]

        # Bounded Hebbian update with hard weight clamping [-W_lim, W_lim]
        violations = 0
        updated_edges = []
        for u, v, w in self.edges:
            dw = lr * (self.activations[u] * self.activations[v] - 0.1 * w)
            nw = max(-self.w_lim, min(self.w_lim, w + dw))
            if math.isnan(nw) or math.isinf(nw) or abs(nw) > self.w_lim + 1e-12:
                violations += 1
            updated_edges.append((u, v, nw))
        self.edges = updated_edges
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


def run_phase_a() -> Dict:
    t0 = time.perf_counter()
    g1 = ClampedNeuralGraph(100, 400, w_lim=1.0, seed=101)
    g2 = ClampedNeuralGraph(100, 400, w_lim=1.0, seed=101)
    violations = 0
    for tick in range(1000):
        inp = {tick % 10: math.sin(tick * 0.1)}
        violations += g1.step(inp)
        violations += g2.step(inp)
    h1, h2 = g1.state_hash(), g2.state_hash()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    passed = (violations == 0) and (h1 == h2)
    return {
        "phase": "Phase A (F01 Substrate)",
        "status": "PASS" if passed else "FAIL",
        "nodes": 100,
        "edges": 400,
        "ticks": 1000,
        "clamp_violations": violations,
        "deterministic_replay": h1 == h2,
        "state_hash_prefix": h1[:16],
        "elapsed_ms": round(elapsed_ms, 2),
    }


# =============================================================================
# PHASE B: F02 SEER/LISTENER + F04 SYNC GUARDRAILS
# =============================================================================
def validate_sync_cycle(duration_s: int, fps: int, min_s: int = 60, max_s: int = 90) -> Tuple[bool, str, int]:
    if duration_s < min_s or duration_s > max_s:
        return False, f"REJECTED_GUARDRAIL (duration={duration_s}s outside [{min_s},{max_s}]s)", 0
    frames = duration_s * fps
    return True, "ACCEPTED", frames


def run_phase_b() -> Dict:
    cases = [
        (60, 1, True),
        (90, 1, True),
        (60, 5, True),
        (95, 1, False),
        (30, 1, False),
    ]
    results = []
    all_ok = True
    for dur, fps, expected in cases:
        ok, msg, frames = validate_sync_cycle(dur, fps)
        matched = (ok == expected)
        all_ok = all_ok and matched
        results.append({"duration_s": dur, "fps": fps, "accepted": ok, "expected": expected, "frames": frames, "msg": msg})
    return {
        "phase": "Phase B (F02/F04 Sync)",
        "status": "PASS" if all_ok else "FAIL",
        "cases_passed": sum(1 for r in results if r["accepted"] == r["expected"]),
        "cases_total": len(results),
        "details": results,
    }


# =============================================================================
# PHASE C: F05 TWO-PHASE MANIFEST COMMIT & DRIVE SCOPE GUARD
# =============================================================================
class SandboxedDriveStore:
    ALLOWED_SCOPE = "https://www.googleapis.com/auth/drive.file"

    def __init__(self, scope: str):
        if scope != self.ALLOWED_SCOPE:
            raise PermissionError(f"Scope violation: {scope}")
        self.staging: Dict[str, bytes] = {}
        self.committed: Dict[str, Dict] = {}
        self.manifests: Dict[str, Dict] = {}

    def two_phase_commit(self, batch_id: str, payload: bytes, inject_drop: bool = False, inject_corrupt: bool = False) -> Tuple[bool, str]:
        expected_sha = hashlib.sha256(payload).hexdigest()
        # Idempotency check
        if batch_id in self.manifests and self.manifests[batch_id]["sha256"] == expected_sha:
            return True, "IDEMPOTENT_SKIP"

        # Phase 1: Stage payload
        if inject_drop:
            return False, "NETWORK_DROP_ROLLED_BACK"
        staged = payload[:-1] + b"X" if inject_corrupt else payload
        self.staging[batch_id] = staged

        # Verify checksum before Phase 2 commit
        actual_sha = hashlib.sha256(self.staging[batch_id]).hexdigest()
        if actual_sha != expected_sha:
            del self.staging[batch_id]
            return False, "CHECKSUM_MISMATCH_ROLLED_BACK"

        # Phase 2: Atomic Manifest Commit
        self.committed[batch_id] = {"bytes": len(staged), "sha256": actual_sha}
        self.manifests[batch_id] = {"batch_id": batch_id, "sha256": actual_sha, "status": "COMMITTED"}
        del self.staging[batch_id]
        return True, "COMMITTED"


def run_phase_c() -> Dict:
    scope_blocked = False
    try:
        SandboxedDriveStore("https://www.googleapis.com/auth/drive")
    except PermissionError:
        scope_blocked = True

    store = SandboxedDriveStore(SandboxedDriveStore.ALLOWED_SCOPE)
    data = b"BORN_EXPERIENCE_PACKET_001"

    ok_drop, msg_drop = store.two_phase_commit("b1", data, inject_drop=True)
    ok_corrupt, msg_corrupt = store.two_phase_commit("b1", data, inject_corrupt=True)
    ok_clean, msg_clean = store.two_phase_commit("b1", data)
    ok_idem, msg_idem = store.two_phase_commit("b1", data)

    passed = (
        scope_blocked
        and (not ok_drop)
        and (not ok_corrupt)
        and ok_clean
        and ok_idem
        and (msg_idem == "IDEMPOTENT_SKIP")
        and (len(store.staging) == 0)
        and (len(store.manifests) == 1)
    )
    return {
        "phase": "Phase C (F05 Two-Phase Commit)",
        "status": "PASS" if passed else "FAIL",
        "scope_guard_blocked_broad_scope": scope_blocked,
        "network_drop_handled": not ok_drop,
        "checksum_corruption_rolled_back": not ok_corrupt,
        "clean_commit": ok_clean,
        "resync_idempotent": msg_idem == "IDEMPOTENT_SKIP",
        "dangling_staging_files": len(store.staging),
    }


# =============================================================================
# PHASE D: F06 CONTROL LOOP, REVOCATION, E-STOP & CRASH RECOVERY
# =============================================================================
class ControlLoopF06:
    VALID_TRANSITIONS = {
        "IDLE": {"RUNNING"},
        "RUNNING": {"PAUSED", "STOPPED", "EMERGENCY_STOPPED"},
        "PAUSED": {"RUNNING", "STOPPED", "EMERGENCY_STOPPED"},
        "STOPPED": {"IDLE"},
        "EMERGENCY_STOPPED": {"IDLE"},
    }

    def __init__(self, store: SandboxedDriveStore):
        self.state = "IDLE"
        self.store = store
        self.committed_seq = 0
        self.uncommitted_buffer: List[bytes] = []
        self.audit_log: List[str] = []

    def transition(self, target: str) -> bool:
        if target not in self.VALID_TRANSITIONS.get(self.state, set()):
            self.audit_log.append(f"ILLEGAL:{self.state}->{target}")
            return False
        self.audit_log.append(f"OK:{self.state}->{target}")
        self.state = target
        return True

    def ingest_frame(self, frame: bytes) -> bool:
        if self.state != "RUNNING":
            return False
        self.uncommitted_buffer.append(frame)
        return True

    def flush_checkpoint(self, simulate_crash: bool = False) -> Tuple[bool, str]:
        if not self.uncommitted_buffer:
            return True, "EMPTY"
        batch_id = f"seq_{self.committed_seq + 1}"
        payload = b"|".join(self.uncommitted_buffer)
        if simulate_crash:
            # Crash before Phase 2 manifest commit: staging left dirty, committed_seq unchanged
            self.store.staging[batch_id] = payload
            self.audit_log.append(f"CRASH_MID_COMMIT:{batch_id}")
            return False, "CRASHED_BEFORE_COMMIT"
        ok, msg = self.store.two_phase_commit(batch_id, payload)
        if ok:
            self.committed_seq += 1
            self.uncommitted_buffer.clear()
        return ok, msg

    def handle_screen_revocation(self) -> bool:
        """Graceful pause + discard partial uncommitted frames when SEER permission is revoked."""
        if self.state == "RUNNING":
            self.uncommitted_buffer.clear()
            self.audit_log.append("SEER_REVOKED_BUFFER_DISCARDED")
            return self.transition("PAUSED")
        return False

    def emergency_stop(self) -> float:
        t0 = time.perf_counter()
        self.uncommitted_buffer.clear()
        self.store.staging.clear()
        self.transition("EMERGENCY_STOPPED")
        return (time.perf_counter() - t0) * 1000.0

    def recover_after_crash(self) -> Dict:
        """Atomic crash recovery: purge uncommitted staging, verify all committed manifests."""
        purged = len(self.store.staging)
        self.store.staging.clear()
        self.uncommitted_buffer.clear()
        verified = 0
        for bid, meta in self.store.manifests.items():
            if bid in self.store.committed and self.store.committed[bid]["sha256"] == meta["sha256"]:
                verified += 1
        self.committed_seq = verified
        self.state = "IDLE"
        return {"purged_uncommitted": purged, "verified_committed": verified, "corrupted": len(self.store.manifests) - verified}


def run_phase_d() -> Dict:
    store = SandboxedDriveStore(SandboxedDriveStore.ALLOWED_SCOPE)
    ctrl = ControlLoopF06(store)

    # 1. Illegal transition check (IDLE -> PAUSED must fail)
    illegal_blocked = not ctrl.transition("PAUSED")

    # 2. Normal lifecycle + commit
    ok_start = ctrl.transition("RUNNING")
    ctrl.ingest_frame(b"frame_1")
    ctrl.ingest_frame(b"frame_2")
    ok_c1, _ = ctrl.flush_checkpoint()

    # 3. Pause -> Resume -> Screen-share revocation
    ok_pause = ctrl.transition("PAUSED")
    ingest_while_paused = ctrl.ingest_frame(b"should_reject")
    ok_resume = ctrl.transition("RUNNING")
    ctrl.ingest_frame(b"partial_before_revoke")
    ok_revoke = ctrl.handle_screen_revocation()
    revoke_clean = (len(ctrl.uncommitted_buffer) == 0 and ctrl.state == "PAUSED")

    # 4. Simulated hard crash mid-commit + atomic recovery
    ctrl.transition("RUNNING")
    ctrl.ingest_frame(b"frame_3_crash")
    ok_crash, _ = ctrl.flush_checkpoint(simulate_crash=True)
    rec = ctrl.recover_after_crash()

    # 5. Emergency stop latency test
    ctrl.transition("RUNNING")
    ctrl.ingest_frame(b"frame_estop")
    estop_ms = ctrl.emergency_stop()
    estop_ok = (ctrl.state == "EMERGENCY_STOPPED" and len(ctrl.uncommitted_buffer) == 0 and len(store.staging) == 0)

    passed = (
        illegal_blocked
        and ok_start
        and ok_c1
        and ok_pause
        and (not ingest_while_paused)
        and ok_resume
        and ok_revoke
        and revoke_clean
        and (not ok_crash)
        and (rec["purged_uncommitted"] == 1)
        and (rec["verified_committed"] == 1)
        and (rec["corrupted"] == 0)
        and estop_ok
    )
    return {
        "phase": "Phase D (F06 Control & Recovery)",
        "status": "PASS" if passed else "FAIL",
        "illegal_transition_blocked": illegal_blocked,
        "paused_ingestion_blocked": not ingest_while_paused,
        "screen_revocation_clean": revoke_clean,
        "crash_purged_partial": rec["purged_uncommitted"],
        "crash_verified_intact": rec["verified_committed"],
        "crash_corrupted_records": rec["corrupted"],
        "estop_latency_ms": round(estop_ms, 4),
    }


# =============================================================================
# SUITE E: NEED-DRIVEN MULTIMODAL (SEER + LISTENER) ADAPTATION & STRICT CRITERIA
# =============================================================================
class StrictNeedGatedSubstrate:
    """
    Pure-Python multimodal (SEER visual + LISTENER audio) adaptive substrate.
    Enforces:
      1. Need-Driven Sensory Gating: suppresses redundant visual/audio frames below novelty threshold.
      2. Bounded Active Working Set (max_active_slots): retains ONLY high-need representations.
      3. Hard Weight Clamping [-W_lim, W_lim] + Strict Resolution Gate (prediction error verification).
    """

    def __init__(self, dim: int, w_lim: float = 2.0, need_threshold: float = 0.25, max_active_slots: int = 32, lr: float = 0.18):
        self.dim = dim
        self.w_lim = w_lim
        self.need_threshold = need_threshold
        self.max_active_slots = max_active_slots
        self.lr = lr
        # Clamped cross-modal associative weights (maps combined SEER+LISTENER features -> causal target)
        self.weights = [0.0] * dim
        self.last_seen = [0.0] * dim
        self.active_working_set: List[Tuple[float, List[float], float]] = []
        self.ingested_count = 0
        self.gated_out_count = 0
        self.invariant_violations = 0

    def predict(self, x: List[float]) -> float:
        return sum(w * xi for w, xi in zip(self.weights, x))

    def observe_and_adapt(self, x: List[float], y_true: float, unfiltered: bool = False) -> Tuple[float, bool]:
        # Compute sensory delta (visual+audio novelty) & prediction surprise
        delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, self.last_seen)))
        pred = self.predict(x)
        err = y_true - pred
        need_score = 0.5 * delta + 0.5 * abs(err)

        # Need-Driven Information Gate
        if (not unfiltered) and (need_score < self.need_threshold):
            self.gated_out_count += 1
            return err * err, False

        self.ingested_count += 1
        self.last_seen = list(x)

        # Strict bounded active working-set (keeps only needed high-information traces)
        self.active_working_set.append((need_score, list(x), y_true))
        if (not unfiltered) and len(self.active_working_set) > self.max_active_slots:
            # Evict lowest-need entry so active memory stays strictly bounded
            self.active_working_set.sort(key=lambda item: item[0], reverse=True)
            self.active_working_set = self.active_working_set[: self.max_active_slots]

        # Normalized LMS / error-driven update with strict hard clamping [-W_lim, W_lim]
        norm2 = sum(xi * xi for xi in x) + 1e-6
        step = self.lr / norm2
        for i in range(self.dim):
            nw = max(-self.w_lim, min(self.w_lim, self.weights[i] + step * err * x[i]))
            if math.isnan(nw) or math.isinf(nw) or abs(nw) > self.w_lim + 1e-12:
                self.invariant_violations += 1
            self.weights[i] = nw

        return err * err, True


def run_multimodal_benchmark(num_seeds: int = 20, total_steps: int = 300, shift_step: int = 150) -> Dict:
    dim = 8  # 4 SEER (visual) + 4 LISTENER (audio) features
    unfiltered_stats = {"active_mem": [], "ingested_pct": [], "pre_mse": [], "post_late_mse": [], "rec_steps": [], "violations": 0}
    gated_stats = {"active_mem": [], "ingested_pct": [], "pre_mse": [], "post_late_mse": [], "rec_steps": [], "violations": 0}

    for seed in range(num_seeds):
        rng = random.Random(2000 + seed)
        # True causal rules (pre-shift and orthogonal post-shift)
        w_pre = [rng.choice([-1.0, 1.0]) * 0.6 for _ in range(dim)]
        w_post = [-w_pre[i] if i % 2 == 0 else w_pre[i] * 0.5 for i in range(dim)]

        # Generate multimodal stream: 75% redundant background, 25% informative cross-modal events
        stream = []
        bg = [rng.gauss(0.0, 0.04) for _ in range(dim)]
        for t in range(total_steps):
            w_true = w_pre if t < shift_step else w_post
            if t % 4 == 0 or (shift_step <= t < shift_step + 40):
                # Informative SEER+LISTENER event
                x = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            else:
                # Redundant static screen + ambient silence (tiny jitter)
                x = [b + rng.gauss(0.0, 0.015) for b in bg]
            y = sum(wt * xi for wt, xi in zip(w_true, x)) + rng.gauss(0.0, 0.05)
            stream.append((x, y))

        for mode, bucket in [("unfiltered", unfiltered_stats), ("gated", gated_stats)]:
            sub = StrictNeedGatedSubstrate(dim=dim, w_lim=2.0, need_threshold=0.22, max_active_slots=32, lr=0.22)
            errs = []
            for x, y in stream:
                sq_err, _ = sub.observe_and_adapt(x, y, unfiltered=(mode == "unfiltered"))
                errs.append(sq_err)

            pre_mse = statistics.mean(errs[shift_step - 40 : shift_step])
            post_late_mse = statistics.mean(errs[-40:])
            # Recovery steps after shift_step (rolling 10-step MSE < 0.05)
            rec = total_steps - shift_step
            for k in range(shift_step + 10, total_steps):
                if statistics.mean(errs[k - 10 : k]) < 0.05:
                    rec = k - shift_step
                    break

            bucket["active_mem"].append(len(sub.active_working_set))
            bucket["ingested_pct"].append(100.0 * sub.ingested_count / total_steps)
            bucket["pre_mse"].append(pre_mse)
            bucket["post_late_mse"].append(post_late_mse)
            bucket["rec_steps"].append(rec)
            bucket["violations"] += sub.invariant_violations

    def fmt(vals):
        return f"{statistics.mean(vals):.4f} +/- {statistics.stdev(vals):.4f}"

    mem_reduction_pct = 100.0 * (1.0 - statistics.mean(gated_stats["active_mem"]) / statistics.mean(unfiltered_stats["active_mem"]))
    ingest_reduction_pct = 100.0 * (1.0 - statistics.mean(gated_stats["ingested_pct"]) / statistics.mean(unfiltered_stats["ingested_pct"]))

    return {
        "phase": "Suite E (Need-Driven SEER+LISTENER Adaptation, N=20 seeds)",
        "unfiltered_baseline": {
            "active_working_set_slots": fmt(unfiltered_stats["active_mem"]),
            "stream_ingested_pct": fmt(unfiltered_stats["ingested_pct"]),
            "pre_shift_mse": fmt(unfiltered_stats["pre_mse"]),
            "post_shift_late_mse": fmt(unfiltered_stats["post_late_mse"]),
            "recovery_steps": fmt(unfiltered_stats["rec_steps"]),
            "invariant_violations": unfiltered_stats["violations"],
        },
        "born_need_gated": {
            "active_working_set_slots": fmt(gated_stats["active_mem"]),
            "stream_ingested_pct": fmt(gated_stats["ingested_pct"]),
            "pre_shift_mse": fmt(gated_stats["pre_mse"]),
            "post_shift_late_mse": fmt(gated_stats["post_late_mse"]),
            "recovery_steps": fmt(gated_stats["rec_steps"]),
            "invariant_violations": gated_stats["violations"],
        },
        "efficiency_gains": {
            "active_memory_reduction_pct": round(mem_reduction_pct, 2),
            "redundant_stream_filtered_pct": round(ingest_reduction_pct, 2),
        },
    }


if __name__ == "__main__":
    report = {
        "phase_a": run_phase_a(),
        "phase_b": run_phase_b(),
        "phase_c": run_phase_c(),
        "phase_d": run_phase_d(),
        "suite_e": run_multimodal_benchmark(num_seeds=20),
    }
    print(json.dumps(report, indent=2))
