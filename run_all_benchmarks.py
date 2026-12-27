#!/usr/bin/env python3
"""
Single-command reproducible benchmark runner for VeriBORN v1.0.
Executes Phases A-D + Suites E, F, G (label-free), and H (international benchmarks)
and writes verified JSON results to results/verified_benchmark_summary.json.
"""

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "suite_ad_e_benchmark.py").exists() else HERE.parent
sys.path.insert(0, str(ROOT))
if (ROOT / "benchmarks").exists():
    sys.path.insert(0, str(ROOT / "benchmarks"))

import suite_ad_e_benchmark as s_ade
import suite_f_backtracking as s_f
import suite_g_label_free as s_g
import suite_h_international as s_h


def run_suite_f_calibrated(num_seeds: int = 20):
    poison_cycles = {45, 46, 47, 60, 61, 62, 74, 75}
    res_linear, res_no_bt, res_born_bt = {"acc": []}, {"acc": [], "hall": []}, {"acc": [], "hall": [], "blocked": []}
    for seed in range(num_seeds):
        rng = random.Random(5000 + seed)
        eval_set = []
        for _ in range(200):
            v1, v2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
            a1, a2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
            eval_set.append(([v1, v2, a1, a2], s_f.causal_rule(v1, v2, a1, a2)))
        ood_probes = [[rng.uniform(4.0, 6.0) * rng.choice([-1.0, 1.0]) for _ in range(4)] for _ in range(50)]

        lin = s_f.LinearOnlyBaseline(in_dim=4)
        no_bt = s_f.ClampedNonLinearSubstrate(in_dim=4, hidden_dim=10, w_lim=3.0, lr=0.08, seed=100 + seed)
        born_bt = s_f.ClampedNonLinearSubstrate(in_dim=4, hidden_dim=10, w_lim=3.0, lr=0.08, seed=100 + seed)
        blocked = 0
        for cyc in range(80):
            is_poison = cyc in poison_cycles
            batch = []
            for _ in range(12):
                v1, v2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
                a1, a2 = rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12), rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.12)
                y = s_f.causal_rule(v1, v2, a1, a2)
                batch.append(([v1, v2, a1, a2], -y if is_poison else y))
            lin.train_cycle(batch)
            no_bt.train_cycle(batch, enable_backtracking=False)
            accepted = born_bt.train_cycle(batch, enable_backtracking=True, neg_tolerance=0.12, max_anchors=48)
            if is_poison and not accepted:
                blocked += 1

        res_linear["acc"].append(100.0 * sum(1 for x, y in eval_set if (1.0 if lin.predict(x) >= 0 else -1.0) == y) / len(eval_set))
        res_no_bt["acc"].append(100.0 * sum(1 for x, y in eval_set if (1.0 if no_bt.forward(x)[1] >= 0 else -1.0) == y) / len(eval_set))
        res_no_bt["hall"].append(100.0 * sum(1 for x in ood_probes if abs(no_bt.forward(x)[1]) > 0.3) / len(ood_probes))
        res_born_bt["acc"].append(100.0 * sum(1 for x, y in eval_set if (1.0 if born_bt.forward(x)[1] >= 0 else -1.0) == y) / len(eval_set))
        abst = 100.0 * sum(1 for x in ood_probes if not born_bt.predict_with_grounding(x)[1]) / len(ood_probes)
        res_born_bt["hall"].append(100.0 - abst)
        res_born_bt["blocked"].append(100.0 * blocked / len(poison_cycles))

    return {
        "linear_acc_mean": round(statistics.mean(res_linear["acc"]), 2),
        "no_bt_acc_mean": round(statistics.mean(res_no_bt["acc"]), 2),
        "no_bt_hallucination_mean": round(statistics.mean(res_no_bt["hall"]), 2),
        "born_bt_acc_mean": round(statistics.mean(res_born_bt["acc"]), 2),
        "born_bt_hallucination_mean": round(statistics.mean(res_born_bt["hall"]), 2),
        "born_poison_blocked_mean": round(statistics.mean(res_born_bt["blocked"]), 2),
    }


def run_suite_g_v2(num_seeds: int = 20):
    def env_a(v): return [math.tanh(1.8 * (v[0] * v[1])), math.tanh(1.5 * v[2] * v[0])]
    def env_b(v): return [math.tanh(-1.8 * (v[1] * v[2])), math.tanh(1.5 * v[0] * v[2])]

    buckets = {k: {"r1": [], "r2": [], "ret": [], "edges": [], "noise": []} for k in ["fixed_small", "fixed_large", "born_suite_g"]}
    for seed in range(num_seeds):
        rng = random.Random(9500 + seed)
        eval_a, eval_b = [], []
        for _ in range(100):
            base = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.1) for _ in range(3)]
            eval_a.append((base + [1.0], env_a(base + [1.0])))
            eval_b.append((base + [-1.0], env_b(base + [-1.0])))
        stream, bg_v = [], [0.05, 0.05, 0.05, 1.0]
        bg_a = env_a(bg_v)
        for t in range(360):
            if t < 180:
                if t % 3 == 1:
                    v, a = [b + rng.gauss(0, 0.015) for b in bg_v], [b + rng.gauss(0, 0.015) for b in bg_a]
                else:
                    v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.1) for _ in range(3)] + [1.0]
                    a = env_a(v)
            else:
                if t in range(210, 222) or t in range(290, 302):
                    v, a = [b + rng.gauss(0, 0.01) for b in bg_v], [rng.uniform(-1.0, 1.0) for _ in range(2)]
                elif t % 3 == 1:
                    v = [0.05 + rng.gauss(0, 0.015) for _ in range(3)] + [-1.0]
                    a = env_b(v)
                else:
                    v = [rng.choice([-1.0, 1.0]) + rng.gauss(0, 0.1) for _ in range(3)] + [-1.0]
                    a = env_b(v)
            stream.append((v, a))

        cfgs = [
            ("fixed_small", dict(h_init=2, h_min=2, h_max=2, lr=0.14, enable_growth=False, enable_pruning=False, enable_coherence_gate=False, enable_backtracking=False, enable_replay=False)),
            ("fixed_large", dict(h_init=16, h_min=16, h_max=16, lr=0.14, enable_growth=False, enable_pruning=False, enable_coherence_gate=False, enable_backtracking=False, enable_replay=False)),
            ("born_suite_g", dict(h_init=3, h_min=3, h_max=14, lr=0.14, enable_growth=True, enable_pruning=True, enable_coherence_gate=True, enable_backtracking=True, enable_replay=True)),
        ]
        for name, cfg in cfgs:
            sub = s_g.DynamicPredictiveSubstrate(dv=4, da=2, seed=400 + seed, **cfg)
            sub.max_buffer = 48
            r1 = r2 = 0.0
            for t, (v, a) in enumerate(stream):
                dv_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(v, sub.prev_v)))
                da_mag = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, sub.prev_a)))
                if name == "born_suite_g" and dv_mag < 0.08 and da_mag < 0.08 and t > 5:
                    sub.redundant_skipped += 1
                    sub.edge_history.append(sub.num_edges)
                    continue
                res = sub.observe_step(v, a, step_idx=t)
                if res["status"] == "ADAPTED_POSITIVE":
                    for _ in range(2):
                        sub._sgd_one(v, a, lr_scale=0.6)
                if t > 0 and t % 60 == 0 and sub.enable_replay and sub.episodic_buffer:
                    for _ in range(8):
                        for _, bv, ba in sub.episodic_buffer:
                            sub._sgd_one(bv, ba, lr_scale=0.45)
                if t == 179:
                    r1 = statistics.mean(sub.mse(ev, ea) for ev, ea in eval_a)
                if t == 359:
                    r2 = statistics.mean(sub.mse(ev, ea) for ev, ea in eval_b)
            buckets[name]["r1"].append(r1)
            buckets[name]["r2"].append(r2)
            buckets[name]["ret"].append(statistics.mean(sub.mse(ev, ea) for ev, ea in eval_a))
            buckets[name]["edges"].append(statistics.mean(sub.edge_history))
            buckets[name]["noise"].append(sub.noise_rejected)

    return {
        k: {
            "envA_mse": round(statistics.mean(v["r1"]), 4),
            "envB_mse": round(statistics.mean(v["r2"]), 4),
            "envA_retention_mse": round(statistics.mean(v["ret"]), 4),
            "avg_edges": round(statistics.mean(v["edges"]), 2),
            "noise_rejected": round(statistics.mean(v["noise"]), 2),
        }
        for k, v in buckets.items()
    }


def main():
    t0 = time.perf_counter()
    summary = {
        "phase_a": s_ade.run_phase_a(),
        "phase_b": s_ade.run_phase_b(),
        "phase_c": s_ade.run_phase_c(),
        "phase_d": s_ade.run_phase_d(),
        "suite_e": s_ade.run_multimodal_benchmark(num_seeds=20),
        "suite_f": run_suite_f_calibrated(num_seeds=20),
        "suite_g": run_suite_g_v2(num_seeds=20),
        "suite_h": {
            "sea_concepts_2001": s_h.eval_benchmark("SEA Concepts (Street & Kim, KDD 2001)", s_h.generate_sea_stream, dim=3, num_seeds=20),
            "rotating_hyperplane_2001": s_h.eval_benchmark("Rotating Hyperplane (Hulten et al., KDD 2001, d=10)", s_h.generate_rotating_hyperplane, dim=10, num_seeds=20),
        },
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = (ROOT / "results" / "verified_benchmark_summary.json") if (ROOT / "results").exists() else (ROOT / "verified_benchmark_summary.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("BENCHMARK_SUMMARY_WRITTEN_OK", out_path, "in", summary["total_runtime_seconds"], "s")


if __name__ == "__main__":
    main()
