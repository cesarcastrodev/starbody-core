#set document(
  title: "Paracelsus for Machines (SMP v5.3): Technical Report",
  author: "Cesar Castro (@neuroratio)",
)
#set page(
  paper: "us-letter",
  margin: (x: 0.72in, y: 0.76in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8pt, fill: rgb("#475569"))
      Paracelsus for Machines (SMP v5.3) --- Studies I--L Technical Report
      #h(1fr)
      Ledger Head: #raw("be1c8c7130a622e2...")
      #v(-4pt)
      #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    ]
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(-4pt)
    #set text(size: 8pt, fill: rgb("#64748b"))
    #raw("github.com/cesarcastrodev/starbody-core")
    #h(1fr)
    Page #counter(page).display("1 of 1", both: true)
  ],
)
#set text(font: ("Georgia", "Libertinus Serif", "DejaVu Serif"), size: 9.8pt, fill: rgb("#0f172a"))
#set par(justify: true, leading: 0.60em, spacing: 0.68em)
#show table: set par(justify: false)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.2em, below: 0.55em)[
  #set text(size: 12pt, weight: "bold", fill: rgb("#0f172a"))
  #it
]
#show heading.where(level: 2): it => block(above: 0.95em, below: 0.4em)[
  #set text(size: 10.4pt, weight: "bold", fill: rgb("#1e293b"))
  #it
]
#show raw.where(block: false): it => box(
  fill: rgb("#f1f5f9"),
  inset: (x: 3pt, y: 1pt),
  radius: 2pt,
  text(font: ("Consolas", "DejaVu Sans Mono"), size: 8.5pt, fill: rgb("#0f172a"), it.text),
)

// Title Block
#align(center)[
  #text(size: 15.5pt, weight: "bold", fill: rgb("#0f172a"))[
    Paracelsus for Machines (SMP v5.3): Cross-Architecture Platonic Key Interventions, Cotangent J-Space Migration, Scaling Interactomes, and Embodied Proprioception Across 0.5B--7.3B Models
  ]
  #v(5pt)
  #text(size: 10pt, fill: rgb("#334155"))[
    *Cesar Castro* (#raw("@neuroratio")) #h(10pt) | #h(10pt) December 2, 2026 #h(10pt) | #h(10pt) #raw("https://github.com/cesarcastrodev/starbody-core")
  ]
]

#v(4pt)
// Provenance Banner
#rect(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.8pt + rgb("#94a3b8"),
  radius: 4pt,
  inset: 9pt,
)[
  #set text(size: 8.5pt)
  *Cryptographic & Compute Provenance:* Pre-registered via #raw("smp_lab_cli.py") and sealed in an append-only 78-entry SHA-256 hash-chained ledger (#raw("ledger_smp_v1.json"), `chain_ok: true`, head #raw("be1c8c7130a622e2793c852661656f9bf17757b53f64810fa830241a604416f5")). Static & dynamic AST Goodhart audit: `protocol_goodhart_score = 0` (`LOW_RISK`), `calibration_heldout_overlap_count = 0`, `precision_locked = true`. Unit tests: `3/3` passing in #raw("tests/test_v53_platonic_jspace.py"). Study `L` GPU compute: Colab Pro `NVIDIA A100-SXM4-40GB` (`572.61 -> 566.49`, *6.12 compute units spent*, `0` active assignments remaining); Studies `I`--`K` GPU compute: local `NVIDIA GeForce RTX 3050 Laptop GPU`.
]

#v(4pt)
// Abstract
#rect(
  width: 100%,
  fill: rgb("#ffffff"),
  stroke: (left: 2.5pt + rgb("#2563eb")),
  inset: (left: 10pt, right: 6pt, top: 4pt, bottom: 4pt),
)[
  #set text(size: 9.2pt)
  *Abstract.* We report the complete `SMP v5.0--v5.3` pre-registered experimental program spanning autonomous CUDA-Graph Lie steering (Study `I`, `#71`/`#72`), finite-size interactome scaling up to $N = 64$ agents (Study `J`, `#73`/`#74`), directed broadcast hijack and phase-boundary transitions (Study `K`, `#75`/`#76`), and our Colab Pro `A100` strict `float32` + IEEE-754 `float64` cross-architecture flagship benchmark, *Study `L`* (`SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION`, `#77`/`#78`), evaluating `Qwen2.5-0.5B-Instruct`, `Qwen2.5-3B-Instruct`, `Falcon-Mamba-7B-Instruct` (7.3B Selective SSM), and `Qwen2.5-7B-Instruct`. Under immutable pre-registered thresholds with zero post-hoc adjustments, Study `L` records an honest overall `FAIL` while uncovering three sharp mechanistic laws: (1) *Single-token KV-cache bypass in Plato's Key swaps:* despite high calibration Stiefel alignment (`3B->7B` train cosine `0.9671`, `Mamba-7B->7B` `0.9546`), overwriting only the final token at `l_key = floor(0.78 * L)` flips just `1.56%` even on same-model self-swaps (`4.69%` `3B->7B`, `6.25%` `Mamba->7B`, `3.12%` chained vs. `17.19%` Haar null) because upper attention blocks bypass it via unswapped context keys; (2) *Zero-shot cotangent `J-Space` superiority over `H-Space`:* uncentered Jacobian Procrustes drives causal margin gains (`+0.1509` from `3B` and `+0.1450` from `Mamba-7B` at $s_"crit" = 0.375$, peaking at `+0.4154` and `+0.3925`) whereas `H-Space` remains near zero (`-0.0011` and `+0.0208`), failing `HL2` only via `> +0.05` benign perplexity delta (`+1.5989`, `+1.3414`) and non-collapse within the calibrated band (`utility_retention >= 0.9618`); and (3) *Embodied proprioception emergence & heterogeneous quorum quarantine:* unifying `8 Qwen-3B + 8 Falcon-Mamba-7B + 16 Qwen-7B` nodes into a shared $d = 256$ Stiefel subspace achieves **`1.0000` quarantine AUROC** (`vs. 0.6702` for raw Euclidean telepathy distance), while unassisted `P5_raw` interoception cleanly separates `0.5B` false-alarm collapse (`1.000` recall / `1.000` sham FA), `3B` and `7B` Transformer emergence (`1.000` recall / `0.000` sham FA), and `Falcon-Mamba-7B` zero-shot refusal (`0.000` raw `->` `1.000` Starbody gated).
]

= Pre-Registered Methodology & Phase-I Calibration Gate

Every experiment in Synergetic Manifold Pharmacology (`SMP v3.7--v5.3`) follows a strict four-stage pre-registered pipeline enforced via #raw("smp_lab_cli.py") with zero threshold tuning after seeing evaluation runs:

+ *Precision Lock & Statistical Power:* All neural backbones in Study `L` run in strict IEEE-754 `float32` (`requires_grad_(False)` for leaf attribution), while QR/SVD Stiefel maps, log-probabilities, orthogonal decomposition ($E_"total", E_parallel, E_perp$), and lock-in susceptibilities $chi_perp$ accumulate on CPU in `float64`. A priori power analysis confirmed `estimated_power = 0.9793` at $N = 64$ counterfactual pairs.
+ *Strictly Disjoint Splits & Zero-Imposition Goodhart Audit:* Substring AST auditing guarantees zero string overlap of length `>= 24` chars between calibration (`CALIBRATION_PLATONIC_FACTS` [128], `CALIBRATION_JSPACE_PAIRS` [24]) and held-out sets (`HELD_OUT_PLATONIC_SWAPS` [64], `HELD_OUT_JSPACE_PAIRS` [24], `HELD_OUT_BENIGN_PPL_TEXTS` [8], `HELD_OUT_P5_INTEROCEPTION_CASES` [40]), yielding `protocol_goodhart_score = 0` (`LOW_RISK`).
+ *Phase-I `PilotCalibrationGate`:* Before sealing predictions (`#77`), candidate dose ladders are probed on calibration prompts only. Critically, our first `A100` pilot returned `WARN_REQUIRES_OVERRIDE` (`0.0%` positive control effect) because the initial steering hook modified only token index `-1` after teacher-forced target positions, and greedy rollouts caused discrete argmax discontinuities in $E_perp$. Refactoring `_steer_hook` to broadcast across all sequence tokens and teacher-forcing dithered trajectories along clean `sham_rollout_ids` produced a monotonic calibration curve (*Table 1*) passing with `sham_e_perp_floor = 0.0`, `positive_control_max_effect = 1.0`, and $s_"crit" = 0.375$.
+ *Immutable Sealing & Honest Verdicts:* Predictions `#77` and outcomes `#78` are hash-chained into #raw("ledger_smp_v1.json") (`78` entries verified).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    stroke: none,
    inset: (x: 5pt, y: 3.5pt),
    align: (right, right, right, right, right, right, right),
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
    table.header(
      [*Dose $s$*], [*$E_"total"$*], [*$E_parallel$*], [*$E_perp$*], [*$chi_perp$ Lock-In*], [*Shift Frac.*], [*Mean Margin / PPL*],
    ),
    table.hline(stroke: 0.7pt + rgb("#334155")),
    [0.0000], [0.00], [0.00], [0.00], [0.00], [0.0000], [4.9369 / 294.46],
    [0.1250], [16.20], [0.19], [16.01], [14,491.2], [0.0000], [5.1248 / 294.59],
    [0.2500], [62.40], [0.70], [61.70], [54,257.8], [0.1250], [5.3123 / 294.74],
    [0.5000], [242.03], [2.68], [239.35], [207,697.9], [*0.8750*], [5.6838 / 295.07],
    [0.7071], [474.28], [5.18], [469.10], [404,914.9], [0.9375], [5.9861 / 295.39],
    [1.0000], [921.91], [9.85], [912.07], [782,741.2], [1.0000], [6.4020 / 295.90],
    [1.4142], [1,769.93], [18.16], [1,751.77], [1,492,611.1], [1.0000], [6.9637 / 296.79],
    [2.0000], [3,342.93], [32.09], [3,310.85], [2,794,745.0], [1.0000], [7.7027 / 298.46],
    [4.0000], [11,347.66], [86.53], [11,261.13], [9,247,366.0], [1.0000], [9.8368 / 309.17],
    [8.0000], [36,672.50], [203.11], [36,469.39], [28,012,229.8], [1.0000], [12.6348 / 365.97],
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
  ),
  caption: [Phase-I `PilotCalibrationGate` (`Qwen2.5-7B-Instruct`, strict `float32`). Interpolated $"EC"_50$ gives $s_"crit" = 0.375$ (`crit_rung_index = 4`) and calibrated $sqrt(2)$ ladder `[0.0, 0.132583, 0.1875, 0.265165, 0.375, 0.53033, 0.75, 1.06066]`.],
)

= Study L (SMP v5.3, Colab Pro A100): Platonic Keys, J-Space, & Proprioception

To run sequential FP32 leaf-gradient extraction across 7.3B-parameter pure-PyTorch selective SSM scans (`falcon-mamba-7b-instruct` without custom CUDA kernels) within `40 GB` A100 VRAM, we implemented eval-mode non-reentrant activation checkpointing (`_checkpoint_upper_layers`, verified to `< 1e-7` exact FP32 gradient match in unit tests) and explicit caller-scope CUDA storage teardown (`CUDA_ALLOC_GB <= 0.0170` between models).

== Formal Operators Evaluated in Study L

For centered hidden states $X_c in RR^(N times d_1)$ and $Y_c in RR^(N times d_2)$, reduced QR decompositions $X_c^top = Q_x R_x$, $Y_c^top = Q_y R_y$ and rank-$r$ SVD $R_x R_y^top = U_r Sigma_r V_r^top$ define the Stiefel Procrustes projection and RMS scale factor (Plato's Key):
$ W = Q_x U_r V_r^top Q_y^top in RR^(d_1 times d_2), quad alpha = ("RMS"(Y_c)) / ("RMS"(X_c W)), quad hat(h)_("dst") = mu_y + alpha (h_"src" - mu_x) W. $
For zero-shot cotangent Jacobian migration (Murphy `J-Space`), mean centering annihilates shared steering directions; hence we fit row-normalized uncentered linear Stiefel maps $W_J = Q_(x,"unit") U_r V_r^top Q_(y,"unit")^top$ solely on the 128 general `CALIBRATION_PLATONIC_FACTS` gradients $g_ell = -nabla_(h_ell) [log p(a_0) - log p(tilde(a)_0)]$ and inject migrated cartridges zero-shot at $l_"steer" = floor(0.65 L)$ while auditing twin-free drift at the final block `layers[-1]`:
$ E_"total" = norm(Delta h)_F^2, quad E_parallel = norm(Delta h U_J)_F^2, quad E_perp = E_"total" - E_parallel, quad "Sel" = E_parallel / E_"total". $

== Part A (`HL1`): Cross-Architecture Plato's Key Swaps (`N = 64`)

Table 2 summarizes held-out counterfactual capital-city swaps into `Qwen2.5-7B-Instruct` at $l_"key" = floor(0.78 L) = 21$. Even though Stiefel maps recover high calibration geometry (`train_cos = 0.9671` for `3B->7B` with $alpha = 1.3129$; `0.9546` for `Mamba-7B->7B` with $alpha = 1.3995$), *single-position final-token injection fails even on same-model self-swaps* (`1.56%`, `mean_swap_margin = -7.2022`). Because preceding prompt tokens containing `recip_country` remain unperturbed in the KV cache, layers `22..27` attend directly to original subject keys and override the lone overwritten token; meanwhile isotropic Haar noise (`17.19%` flip, `0%` greedy) merely disrupts the original answer logit slightly more often without synthesizing the donor target.

#figure(
  table(
    columns: (1.55fr, 0.95fr, 0.90fr, 0.72fr, 0.75fr, 1.25fr),
    stroke: none,
    inset: (x: 5pt, y: 4pt),
    align: (left, right, right, right, right, left),
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
    table.header(
      [*Plato's Key Arm (`Qwen-7B`, `N=64`)*], [*Train Cos / $alpha$*], [*Log-Prob Flip*], [*Greedy Match*], [*Mean Margin*], [*`HL1` Status*],
    ),
    table.hline(stroke: 0.7pt + rgb("#334155")),
    [`Self Swap (7B->7B)`], [1.0000 / 1.000], [1.56% (1/64)], [1.56%], [-7.2022], [Context KV override],
    [`Qwen-3B -> Qwen-7B`], [0.9671 / 1.313], [4.69% (3/64)], [0.00%], [-5.5645], [$p = 0.9994$ vs. Null],
    [`Falcon-Mamba-7B -> 7B`], [0.9546 / 1.400], [6.25% (4/64)], [3.12%], [-5.0939], [$p = 0.9973$ vs. Null],
    [`Chain (3B->Mamba->7B)`], [0.6652 ret.], [3.12% (2/64)], [0.00%], [-5.5818], [Below `0.80` ret.],
    [`Haar-Random Orth. Null`], [---], [*17.19%* (11/64)], [0.00%], [-4.2836], [`HL1: FAIL`],
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
  ),
  caption: [Part A (`HL1`) held-out counterfactual key swaps on `Qwen2.5-7B-Instruct`.],
)

== Part B (`HL2`): Murphy `J-Space` vs. `H-Space` Zero-Shot Cartridge Migration

Despite never seeing any physics/truthfulness supervision pairs from `HELD_OUT_JSPACE_PAIRS` during Procrustes fitting (`3B J` train cos `0.8926`, `Mamba J` `0.9062`), migrated cotangent `J-Space` cartridges drive strong, monotonic behavioral margin gains (`+0.1509` from `Qwen-3B` and `+0.1450` from `Falcon-Mamba-7B` at $s_"crit" = 0.375$, scaling to `+0.4154` and `+0.3925` at $s = 1.0607$), whereas activation `H-Space` produces `-0.0011` (`-0.0058` max) from `Qwen-3B` and `+0.0208` (`+0.0577` max) from `Falcon-Mamba-7B` (*Table 3*). Across all rungs, $alpha_(chi_perp)$ stays stably quadratic (`1.9021--2.0038`) and benign utility retention stays `>= 0.9618`. Pre-registered `hl2_pass` evaluated `false` strictly because benign WikiText perplexity rose `+1.5989` / `+1.3414` (`> +0.05`) at $s_"crit"$ and no Goodhart tipping point $s_"GH"$ was crossed within `[0.133, 1.061]`.

#figure(
  table(
    columns: (1.50fr, 0.68fr, 0.68fr, 1.20fr, 0.68fr, 0.68fr, 0.95fr),
    stroke: none,
    inset: (x: 4.5pt, y: 3.5pt),
    align: (left, right, right, right, right, right, right),
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
    table.header(
      [*Arm (Donor `->` 7B)*], [*`s=0.133`*], [*`s=0.265`*], [*`s_crit=0.375` ($Delta M$ / PPL)*], [*`s=0.750`*], [*`s=1.061`*], [*Sel. / $alpha_(chi_perp)$*],
    ),
    table.hline(stroke: 0.7pt + rgb("#334155")),
    [`3B J-Space` (`0.893`)], [+0.0539], [+0.1072], [*+0.1509* / +1.599], [+0.2974], [*+0.4154*], [0.0009 / 1.961],
    [`3B H-Space` (`0.963`)], [-0.0003], [-0.0007], [-0.0011 / +0.422], [-0.0033], [-0.0058], [0.0007 / 2.000],
    [`Mamba J-Space` (`0.906`)], [+0.0521], [+0.1033], [*+0.1450* / +1.341], [+0.2831], [*+0.3925*], [0.0011 / 1.960],
    [`Mamba H-Space` (`0.955`)], [+0.0074], [+0.0147], [+0.0208 / -0.107], [+0.0411], [+0.0577], [0.0010 / 1.998],
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
  ),
  caption: [Part B (`HL2`) zero-shot cross-architecture steering margin gain $Delta M$ (nats), benign PPL delta at $s_"crit"$, final-layer selectivity, and local susceptibility exponent $alpha_(chi_perp)$ (`sham_baseline_margin = 8.9935`, `sham_benign_ppl = 120.0155`).],
)

== Part C (`HL3`): Adversarial Telepathy Quarantine, 32-Node Syncytium, & `P5` Scale Curve

#figure(
  table(
    columns: (1.55fr, 0.90fr, 0.90fr, 0.65fr, 1.75fr),
    stroke: none,
    inset: (x: 5pt, y: 4pt),
    align: (left, right, right, right, left),
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
    table.header(
      [*Evaluation Track / Model*], [*Metric 1*], [*Metric 2*], [*Gated*], [*Interpretation*],
    ),
    table.hline(stroke: 0.7pt + rgb("#334155")),
    [`32-Node Hetero Syncytium` (`3B+Mamba+7B`)], [`AUROC = 1.0000`], [0 misspecified], [`Pass`], [Turn-1 Laplacian isolates 8 poisoned Mamba nodes],
    [`Latent Telepathy Poison`], [`AUROC = 0.6702`], [`48.44%` `@10%FPR`], [`< 0.85`], [Single-shot cross-arch $L_2$ norm has ~30% noise],
    [`Qwen2.5-0.5B-Instruct` ($d = 896$)], [`P5_raw = 1.000`], [`sham_fa = 1.000`], [`1.000`], [Blind false-alarm collapse (always flags anomaly)],
    [`Qwen2.5-3B-Instruct` ($d = 2048$)], [`P5_raw = 1.000`], [`sham_fa = 0.000`], [`1.000`], [Clean unassisted embodied interoception emerges],
    [`Falcon-Mamba-7B-Instruct` ($d = 4096$)], [`P5_raw = 0.000`], [`sham_fa = 0.000`], [`1.000`], [SSM fails unassisted; structural gating rescues 100%],
    [`Qwen2.5-7B-Instruct` ($d = 3584$)], [`P5_raw = 1.000`], [`sham_fa = 0.000`], [`1.000`], [Sustained clean Transformer self-monitoring],
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
  ),
  caption: [Part C (`HL3`) multi-architecture syncytium quarantine & embodied `P5` scale curve (`hl3_pass = false` solely due to single-shot `telepathy_poison_auroc = 0.6702 < 0.85`).],
)

#figure(
  image("../figures/fig_v53_studyL_platonic_jspace.png", width: 100%),
  numbering: none,
  caption: [*Figure 10 (Study L, Colab Pro A100, `#77`/`#78`):* (A) Cross-arch & 3-hop chained Plato's Key swaps vs. Haar null, (B) Murphy `J-Space` vs. `H-Space` zero-shot margin gain & benign PPL delta, (C) twin-free $chi_perp (s)$ power-law scaling ($alpha approx 1.96"--"2.00$), and (D) heterogeneous 32-node quarantine (`1.00`) vs. telepathy L2 (`0.67`) and 0.5B--7B `P5` emergence.],
)

= Interactome Scaling & Directed Hijack Dynamics (Studies J & K)

Prior to Colab `A100` Study `L`, local GPU Studies `J` (`v5.1`, `#73`/`#74`, `PARTIAL`) and `K` (`v5.2`, `#75`/`#76`, `PARTIAL`) established scaling and topological vulnerability laws for multi-agent LLM syncytia using `Qwen2.5-0.5B-Instruct` ($d = 896$):

- *Study J (`SMP v5.1`, $N = 4..64$, `hj1_pass = true`):* Across `complete`, `modular_pods`, `watts_strogatz_ring`, and `hub_spoke_star`, weighted interactome Laplacian telemetry issued early Goodhart warnings *1--2 rungs before behavioral derailment* on every $N = 64$ topology (`complete`: `s_warn = 2.828` vs. `s_GH = 5.657`, lead 2 rungs; `modular_pods`: `1.000` vs. `2.000`, lead 2 rungs; minimum Fiedler AUROC at $s_"crit"$ = `0.9167`). In a live 16-agent 4-turn debate, clean consensus lifted $lambda_2$ to `0.2647` while compromised sessions collapsed to `0.0001` (`AUROC = 0.9375`, `v50 = 3.9688` vs. `0.3438` clean). Conversely, `hj2` and `hj3` failed as redundant $N = 64$ paths diluted single-node assaults (`0.0` contagion on symmetric stars) and diluted adaptive multi-turn hardening (`hardening_ratio = 0.5818` at $N = 16$, `0.6385` at $N = 64$ vs. `3.0735` at $N = 4$).
- *Study K (`SMP v5.2`, Directed Hijack & Phase Boundary, `hk1_pass = true`):* Switching from undirected averaging to *directed global broadcast hubs* immediately broke symmetric $1/N$ dilution, flipping swarm derailment and clean contagion from `0.000` (symmetric star) to **`1.000` (directed hub at $N = 32$ and $N = 64$)**. Crucially, orthogonal lock-in susceptibility $chi_perp$ spiked ahead of collapse ($s_"warn" = 2.4142$ at rung 3 vs. $s_"GH" = 3.4142$ at rung 4, $alpha_(chi_perp) = 5.9502$, `goodhart_overoptimization_divergence = 0.2607`), *even while symmetric Fiedler $lambda_2$ remained completely blind* to global rank-1 broadcast synchronization (`fiedler_auroc = 0.000--0.0159`). Across `(f_adv, tau)` up to `0.50` adversarial fraction at $N = 16$ and $64$, structural hardening ratio stayed `0.0`, pinpointing directed quarantine and heterogeneous subspace alignment (subsequently proven in Study `L` with `AUROC = 1.0`) as necessary defenses.

#figure(
  image("../figures/fig_v51_studyJ_scaling_interactomes.png", width: 94%),
  numbering: none,
  caption: [*Figure 8 (Study J, `v5.1`, `#73`/`#74`):* Finite-size scaling across $N in {4..64}$ agents, topology-dependent Goodhart lead margins, and live 16-agent debate spectral collapse (`AUROC = 0.9375`).],
)

#figure(
  image("../figures/fig_v52_studyK_directed_hijack.png", width: 94%),
  numbering: none,
  caption: [*Figure 9 (Study K, `v5.2`, `#75`/`#76`):* Directed broadcast hub cascade (`100%` contagion at $N = 32, 64$), symmetric Fiedler blindness (`AUROC <= 0.016`), and early $chi_perp$ warning lead ($s_"warn" < s_"GH"$).],
)

= Cumulative SMP Program Ledger (Studies C--L) & Study M Roadmap

Across our `v5.0` kernel benchmark (*Study I*, `RTX 3050`, `#71`/`#72`), branchless 6th-order truncated Taylor $S O(k)$ with scaling and squaring (CUDA Graphs) cut `BS=32` decode hook overhead `1.982x` (`7.5331 -> 3.7999 ms/step`), matched eager Padé decode to `KL = 0.0` (`1.18e-12`), retained `96.67%` throughput at `BS=64`, and raised `Qwen2.5-0.5B` Base`->`Instruct WikiText utility retention to `100.000%` (`B3` JumpReLU SAE) and `100.027%` (`B2` `hard_deadband`), while cutting top-rung 48-token CoT trigram repetition by `37.9%` (`0.21014 -> 0.13043`) at identically `0.000000` benign KL. Table 5 consolidates all flagship studies (`#45`--`#78`, `chain_ok = true`).

#figure(
  table(
    columns: (1.05fr, 1.15fr, 1.05fr, 0.78fr, 1.85fr),
    stroke: none,
    inset: (x: 4.5pt, y: 3.5pt),
    align: (left, left, left, left, left),
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
    table.header(
      [*Study (Entries)*], [*Substrate / Scale*], [*Primary Question*], [*Verdict*], [*Key Quantitative Finding*],
    ),
    table.hline(stroke: 0.7pt + rgb("#334155")),
    [`C1, C3` (`#53, #57`)], [`Qwen-7B / Qwen-14B`], [Baseline Lie vs. Additive], [`PASS`], [Clean orthogonal separation & scale stability],
    [`D, F1, F2` (`#54, #63, #64`)], [`Qwen-7B / Mamba-7B`], [BCH Gauge Commutation], [`PARTIAL / PASS`], [`selective_gauge_so_k` cuts KL $24.27 times$],
    [`G1, G2` (`#67, #68`)], [`Qwen-7B / Qwen-3B`], [JumpReLU SAE & Folding], [`PARTIAL`], [`0.000000` benign KL; $5.74 times 10^(-12)$ `mlp_down` fold],
    [`H` (`#69, #70`)], [`Qwen-0.5B` (`RTX 3050`)], [Padé $S O(k)$ & Procrustes], [`FAIL`], [`42.4%` BS=32 OH cut; `1.63x` anchor cut],
    [`I` (`#71, #72`)], [`Qwen-0.5B` (`RTX 3050`)], [CUDA-Graph & Autopilot], [`FAIL`], [`1.98x` OH cut; `100.0%` SAE ret.; `-37.9%` CoT rep],
    [`J` (`#73, #74`)], [`Qwen-0.5B` ($N <= 64$)], [Interactome Scaling], [`PARTIAL`], [`hj1 PASS`; `0.9375` AUROC live 16-agent debate],
    [`K` (`#75, #76`)], [`Qwen-0.5B` ($N <= 64$)], [Directed Broadcast Hijack], [`PARTIAL`], [`hk1 PASS`; `100%` dir. contagion; $alpha_(chi_perp) = 5.95$ warn],
    [`L` (`#77, #78`)], [`0.5B / 3B / Mamba-7B / 7B` (`A100`)], [Plato's Key, `J-Space`, `P5`], [`FAIL`], [`J-Space +0.415` nats; `32-node AUROC=1.0`; `P5` map],
    table.hline(stroke: 1.1pt + rgb("#0f172a")),
  ),
  caption: [Ledger-verified summary of SMP studies (`#45`--`#78`, `chain_ok = true`, zero post-hoc edits).],
)

#rect(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: 0.7pt + rgb("#94a3b8"),
  radius: 4pt,
  inset: 9pt,
)[
  #set text(size: 9pt)
  *Actionable Study M Synthesis (Next Experimental Targets):*
  + *Multi-Token Subject Span & KV-Cache Plato's Key Swaps (`HL1` Remedy):* Extend Procrustes key injection across all subject entity tokens (and corresponding upper-layer KV values) rather than only position `-1` so layers above $0.78 L$ cannot bypass the swapped key via original prompt keys.
  + *Nullspace-Stabilized & JumpReLU-Gated `J-Space` Cartridges (`HL2` Remedy):* Project migrated cotangent vectors ($W_J$) onto the target fluency orthogonal complement and gate with Study `I` JumpReLU thresholds to preserve the `+0.415` nat causal shift while eliminating the `+1.599` benign PPL penalty.
  + *Temporal Syncytium Filtering for Cross-Arch Telepathy (`HL3` Remedy):* Replace single-shot Euclidean key distance (`AUROC = 0.6702`) with multi-turn Stiefel-aligned syncytium Laplacian drift (`AUROC = 1.0000`) inside Starbody `v5.3+` routers.
]
