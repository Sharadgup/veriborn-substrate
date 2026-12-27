# VeriBORN v1.0 — Verified Bounded Online Resolutive Neural Substrate

[![Python](https://img.shields.io/badge/Core-100%25%20Pure%20Python%20Stdlib-142A4C.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Core%20Dependencies-Zero-0F766E.svg)](#architecture-overview)
[![License: MIT](https://img.shields.io/badge/License-MIT-B88A2E.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6860--6811-A6CE39.svg)](https://orcid.org/0009-0009-6860-6811)
[![Companion Preprint](https://img.shields.io/badge/Zenodo%20DOI-10.5281%2Fzenodo.25649298-blue.svg)](https://zenodo.org/records/25649298)

**Author:** Sharad Gupta — Independent AI & Theoretical Computer Science Researcher, Jabalpur, Madhya Pradesh, India  
**ORCID:** [0009-0009-6860-6811](https://orcid.org/0009-0009-6860-6811) · **Portfolio:** [Research Monograph](https://sharadgup.github.io/sharad-gupta-research-monograph/) · **Companion Paper:** [*Knowledge vs. Intelligence* (Zenodo DOI: 10.5281/zenodo.25649298)](https://zenodo.org/records/25649298)
[published paper (https://doi.org/10.5281/zenodo.25679403)
---

## Executive Summary

**VeriBORN v1.0** (*Verified Bounded Online Resolutive Neural Substrate*, formerly *PROJECT BORN v1.0*) is an independent, from-scratch AI systems research framework implemented in **100% Pure Python Standard Library** — with **zero pre-trained models, zero external ML libraries (no PyTorch/NumPy/scikit-learn in core), and zero external AI APIs**.

It operationalizes the thesis of our companion preprint (*Knowledge vs. Intelligence*, 2026) by demonstrating how a strictly bounded, deterministic, need-gated neural substrate can self-adapt under non-stationary environments, reject incoherent noise and hallucinations via positive-cycle backtracking, and preserve grounded memory — while enforcing atomic crash recovery and cryptographic manifest integrity.

### Headline Verified Results ($N=20$ Independent Seeds)
- **International Continuous Drift (*Rotating Hyperplane*, KDD 2001, $d=10$):** Pure-Python `VeriBORN v1.0` achieves **`84.36 ± 1.07%`** post-drift accuracy (`6.13 ms/stream`), outperforming vectorized NumPy **Static Pretrained (`+29.11%`, $p=2.94\times 10^{-17}$)**, **Online EWC (`+19.05%`, $p=3.63\times 10^{-15}$)**, **Reservoir ER (`+1.84%`, $p=6.33\times 10^{-9}$)**, and **Online SGD (`+0.98%`, $p=4.44\times 10^{-7}$)** while skipping **`37.03%`** of redundant updates.
- **100% Label-Free Self-Adaptation (Suite G):** Through cross-modal **SEER ↔ LISTENER** predictive coding, dynamic neurogenesis/pruning, coherence gating, and F04 episodic replay, VeriBORN achieves **13.4× lower Stage-1 error (`0.0167` vs `0.2232`)**, **9.8× less catastrophic forgetting (`0.0532` vs `0.5240`)**, and **48.14% fewer active edges (`49.79` vs `96.0`)**.
- **Anti-Hallucination & Need-Driven Memory (Suites E & F):** **`89.33%`** active working-set memory reduction (`32` vs `300` slots) and **`0.00%`** out-of-distribution (OOD) hallucination (`100%` explicit abstention vs `86.70%` hallucination without backtracking).
- **Systems Safety & Integrity (Phases A–D + Crypto Audit):** `0` clamp/NaN invariant violations, 100% bit-exact SHA-256 replay determinism, **`0.0024 ms`** Emergency Stop (`E-STOP`) latency, atomic Two-Phase Manifest Commit crash recovery (`0` corrupted records), and 4/4 RFC 5869 HKDF-SHA256 / HMAC-SHA256 tamper & replay checks passed.

---

## Architecture Overview

```text
veriborn-substrate/
├── f01_substrate.py            # F01: Clamped Neural Graph ([-W_lim, W_lim], bit-exact SHA-256 determinism)
├── f02_f04_sync.py             # F02/F04: SEER/LISTENER synthetic sensors & 60–90s sync guardrails
├── f05_vault.py                # F05: drive.file Scope Guard, Two-Phase Manifest Commit, HKDF/HMAC Ephemeral Vault
├── f06_control.py              # F06: Lifecycle State Machine, Screen Revocation, E-STOP, Atomic Crash Recovery
├── adaptive_core.py            # Suites E–H: Need-Gated, Backtracking, Label-Free Dynamic & Drift Substrates
├── test_born_invariants.py     # Zero-dependency unittest suite (Phases A–D + Cryptographic Audit)
├── run_all_benchmarks.py       # Single-command reproducible runner (Phases A–D + Suites E–H)
└── generate_charts.py          # Publication-grade 200-DPI Matplotlib figure generator
```

---

## Verified Benchmark Results & Visual Analysis

### 1. Phases A–D: Systems Invariants, Fault Recovery & Cryptographic Audit

| Module / Phase | Status | Verified Metrics |
|---|---|---|
| **Phase A** (`F01` Substrate) | **PASS** | 100 nodes, 400 edges, 1,000 ticks (`213.56 ms`), `0` clamp violations, bit-exact SHA-256 determinism |
| **Phase B** (`F02/F04` Sync) | **PASS** | `5/5` cases (`60s@1FPS`, `90s@1FPS`, `60s@5FPS` accepted; `95s` & `30s` rejected by guardrail) |
| **Phase C** (`F05` Drive Commit) | **PASS** | Broad OAuth scope blocked (`drive.file` only), network-drop & checksum corruption rollback, idempotent re-sync |
| **Phase D** (`F06` Control) | **PASS** | Illegal transitions & paused ingestion blocked, clean screen-share revocation, atomic crash recovery (`0` corrupt), **E-STOP `0.0024 ms`** |
| **Ephemeral Crypto Vault** | **PASS** | `4/4` pure-Python RFC 5869 HKDF-SHA256 + HMAC-SHA256 checks (clean verify, replay nonce blocked, tamper blocked, forged HMAC blocked) |

---

### 2. Suite G: 100% Label-Free Cross-Modal Adaptation & Retention ($N=20$ Seeds)

![Suite G Label-Free Adaptation and Edge Efficiency](./fig1_suite_g_label_free.png)

| System (Zero Pre-Training, Zero Labels) | Stage 1 (Env A MSE) | Stage 2 (Env B Shift MSE) | Stage 3 (Env A Retention MSE) | Avg Active Edges | Noise Rejected |
|---|---:|---:|---:|---:|---:|
| Fixed-Small Static (`H=2`) | `0.8047` | `0.7684` | `0.9663` | `12.0` | `0.0` |
| Fixed-Large Unfiltered (`H=16`) | `0.2232` | `0.1971` | `0.5240` | `96.0` | `0.0` |
| **VeriBORN Suite G (Dynamic)** | **`0.0167`** | **`0.0769`** | **`0.0532`** | **`49.79`** (`-48.14%`) | **`34.65`** |

---

### 3. Suite H: International Concept-Drift Benchmarks — Pure Python vs. NumPy Baselines ($N=20$ Seeds)

![Suite H International Concept-Drift Benchmarks](./fig2_suite_h_international.png)

#### Rotating Hyperplane (Hulten, Spencer & Domingos, KDD 2001 — $d=10$, Continuous Drift)

| Model (Runtime) | Overall Acc | Post-Drift Acc (95% CI) | Runtime (ms) | VeriBORN Gain & Paired $t$-test $p$ |
|---|---:|---|---:|---|
| Static Pretrained (NumPy) | `61.82 ± 3.46%` | `55.26 ± 4.52%` `[53.27, 57.24]` | `4.40 ms` | **`+29.11%`** ($p = 2.94\times 10^{-17}$, $d=6.54$) |
| Online EWC (NumPy) | `69.36 ± 3.12%` | `65.31 ± 4.01%` `[63.55, 67.07]` | `11.39 ms` | **`+19.05%`** ($p = 3.63\times 10^{-15}$, $d=5.04$) |
| Reservoir ER (NumPy) | `82.16 ± 1.15%` | `82.52 ± 1.32%` `[81.94, 83.10]` | `10.31 ms` | **`+1.84%`** ($p = 6.33\times 10^{-9}$, $d=2.21$) |
| Online SGD (NumPy) | `82.91 ± 0.90%` | `83.38 ± 1.04%` `[82.93, 83.84]` | `7.68 ms` | **`+0.98%`** ($p = 4.44\times 10^{-7}$, $d=1.67$) |
| **VeriBORN v1.0 (Pure Python)** | **`83.60 ± 0.87%`** | **`84.36 ± 1.07%`** `[83.89, 84.83]` | **`6.13 ms`** | **Best** (`37.03%` updates skipped, `0` violations) |

#### SEA Concepts (Street & Kim, KDD 2001 — Abrupt Drift, 10% Label Noise)

| Model (Runtime) | Overall Acc | Post-Drift Acc (95% CI) | Runtime (ms) | VeriBORN Diff & Paired $t$-test $p$ |
|---|---:|---|---:|---|
| Static Pretrained (NumPy) | `81.51 ± 1.21%` | `81.53 ± 1.33%` `[80.94, 82.11]` | `4.38 ms` | **`+2.82%`** ($p = 2.58\times 10^{-10}$, $d=2.68$) |
| Online EWC (NumPy) | `83.14 ± 1.10%` | `83.70 ± 1.38%` `[83.10, 84.30]` | `11.33 ms` | **`+0.64%`** ($p = 0.0032$, $d=0.75$) |
| Reservoir ER (NumPy) | `84.01 ± 1.20%` | `84.80 ± 1.52%` `[84.13, 85.47]` | `10.32 ms` | `-0.46%` ($p = 0.0037$, $d=-0.74$) |
| Online SGD (NumPy) | `84.00 ± 1.27%` | `84.84 ± 1.59%` `[84.15, 85.54]` | `7.75 ms` | `-0.50%` ($p = 0.0018$, $d=-0.81$) |
| **VeriBORN v1.0 (Pure Python)** | **`83.60 ± 1.38%`** | **`84.34 ± 1.77%`** `[83.57, 85.12]` | **`4.01 ms`** | **~2× faster** (`26.38%` skipped, `0` violations) |

---

### 4. Suites E & F: Need-Driven Working-Set Compression & Anti-Hallucination Backtracking

![Suite E Memory Reduction and Suite F Anti-Hallucination](./fig3_suite_ef_gating_hallucination.png)

- **Suite E (`N=20` seeds):** Cuts active working-set memory by **`89.33%`** (`32` vs `300` slots) and filters **`43.0%`** redundant sensory stream while preserving post-shift MSE (`0.0593` vs `0.0532`) and recovery speed (`55.6` vs `56.5` steps).
- **Suite F (`N=20` seeds):** Achieves **`92.53%`** grounded non-linear causal accuracy with **`0.00%`** OOD hallucination (`100%` abstention) vs. **`86.70%`** OOD hallucination without positive-cycle backtracking, while blocking **`80.62%`** of injected poisoned negative cycles.

---

## Quickstart & 1-Command Reproducibility

### 1. Run Pure-Python Invariant Unit Tests (Zero External Dependencies)
```bash
python3 -m unittest test_born_invariants.py -v
```

### 2. Run Full Benchmark Suite (Phases A–D + Suites E, F, G, H) & Regenerate Figures
```bash
pip install -r requirements-benchmarks.txt
python3 run_all_benchmarks.py
python3 generate_charts.py
```

---

## Honest Scope & Limitations
1. **Dimensional Scaling:** Pure-Python scalar execution beats NumPy dispatch overhead at low-to-moderate dimensions ($d \le 10$), whereas high-resolution raw pixels ($d > 10^3$) require a lightweight deterministic feature front-end or vectorized backend.
2. **Context Separability:** Simultaneous retention of mutually contradictory rules without forgetting requires contextual cues in the sensory stream (verified via Suite G Run 1 vs. Run 2 diagnostics).
3. **Speech Transcription:** Remains `UNAVAILABLE / EXPERIMENTAL` in v1.0 due to the strict prohibition on pre-trained ASR models; raw audio is preserved losslessly.

---

## References
1. W. N. Street and Y. S. Kim, "A Streaming Ensemble Algorithm (SEA) for Large-Scale Classification," *Proc. 7th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '01)*, pp. 377–382, 2001. DOI: `10.1145/502512.502568`.
2. G. Hulten, L. Spencer, and P. Domingos, "Mining Time-Changing Data Streams," *Proc. 7th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining (KDD '01)*, pp. 97–106, 2001.
3. J. Kirkpatrick et al., "Overcoming Catastrophic Forgetting in Neural Networks," *Proc. National Academy of Sciences (PNAS)*, vol. 114, no. 13, pp. 3521–3526, Mar. 2017. DOI: `10.1073/pnas.1611835114`.
4. A. Chaudhry et al., "On Tiny Episodic Memories in Continual Learning," *arXiv:1902.10486*, 2019. DOI: `10.48550/arXiv.1902.10486`.
5. S. Gupta, "Knowledge vs. Intelligence: A Scientific Analysis of Developmental Learning, Autonomous Knowledge Acquisition, and Evaluation," *Zenodo Preprint*, Dec. 2026. DOI: `10.5281/zenodo.25649298`.

## Citation
```bibtex
@software{gupta2026veriborn,
  author       = {Sharad Gupta},
  title        = {VeriBORN v1.0: Verified Bounded Online Resolutive Neural Substrate for Zero-Pretraining Continual Adaptation},
  year         = {2026},
  month        = {December},
  version      = {1.0.0},
  url          = {https://github.com/Sharadgup/veriborn-substrate}
}
```
