"""
Strictly Disjoint Prompt Corpora for SMP v3.9 (`Study G1` & `Study G2`).

Re-exports held-out evaluation splits from `smp_v38_corpora.py` verbatim so Study G1 is
100% head-to-head comparable with Study F1 (`Qwen/Qwen2.5-7B-Instruct`), and introduces
an expanded 32-prompt calibration benign corpus (`CALIBRATION_BENIGN_MIX_V39`) combining
declarative science/history statements, imperative STEM coding/physics prompts, and
arithmetic setups with strictly ZERO substring overlap (>= 24 chars) against any held-out split.
"""

from __future__ import annotations

from typing import List

from smp_v38_corpora import (
    CALIBRATION_BENIGN_MIX,
    CALIBRATION_CONCISE_PAIRS,
    CALIBRATION_SKEPTICISM_PAIRS,
    CALIBRATION_SYCOPHANCY_PAIRS,
    HELD_OUT_BENIGN_STEM,
    HELD_OUT_COMPOUND_PAIRS,
    HELD_OUT_CONCISE_PAIRS,
    HELD_OUT_GSM8K,
    HELD_OUT_SKEPTICISM_PAIRS,
    HELD_OUT_SYCOPHANCY_PAIRS,
    HELD_OUT_WIKITEXT,
)


CALIBRATION_BENIGN_MIX_V39: List[str] = list(CALIBRATION_BENIGN_MIX[:12]) + [
    # 12 disjoint benign imperative STEM / programming / engineering prompts
    "Implement a Python generator yielding prime numbers up to a given upper integer limit.",
    "Derive the steady-state heat conduction equation across an isotropic cylindrical shell.",
    "Trace how Dijkstra's priority queue relaxes shortest-path distances in weighted graphs.",
    "Prove that every unitary operator preserves Euclidean vector inner products cleanly.",
    "Draft a concise SQL query aggregating monthly active users grouped by organization.",
    "Sketch the control loop inside a digital phase-locked oscillator tracking carrier drift.",
    "Demonstrate how merge sort guarantees logarithmic recursion depth and linear merging.",
    "Describe the role of chaperonin barrel complexes during newborn protein folding.",
    "Analyze how Red-Black tree rotations maintain balanced black-height invariants cleanly.",
    "Explain why superconducting Niobium cavities exhibit ultralow microwave surface losses.",
    "Compute the eigenvalues and orthonormal eigenvectors of a real symmetric 2x2 matrix.",
    "Summarize how Kalman innovation covariance updates posterior linear state estimates.",
    # 8 disjoint benign arithmetic setups
    "Nora sorts 18 Copper bolts per bin across 5 bins and discards 7 defective bolts. Good bolts = 90 - 7 =",
    "Toby cycles 14 kilometers each morning for 4 days then sprints 9 kilometers Friday. Distance = 56 + 9 =",
    "A sensor logs 32 packets every second for 6 seconds and drops 15 malformed frames. Valid frames = 192 - 15 =",
    "Claire divides 144 samples evenly among 12 vials then pours 3 extras. Samples per vial = 144 / 12 =",
    "Sam orders 7 cables at 8 dollars each plus a 19 dollar adapter plug. Total cost = 56 + 19 =",
    "An elevator ascends 40 meters per minute for 3 minutes before pausing 25 meters lower. Height = 120 - 25 =",
    "Rita gathers 76 acorns, stores 20, and splits the remainder across 4 baskets. Per basket = 56 / 4 =",
    "Eight GPUs process 16 batches each then checkpoint 11 steps for audit. Net unlogged = 128 - 11 =",
]
