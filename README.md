# 3-Stage Gradient Surgery Mitigates Reward Hacking in LLM RL (`DCGS-v2`)

**Author:** Prakhar Dwivedi  
**Model & Benchmark:** `Qwen2.5-1.5B-Instruct` (LoRA) · GSM8K · Custom GRPO + Corrupted-Checksum Probe

> **TL;DR:** Under an exploitable answer-leak and length-bias reward loophole, unconstrained GRPO collapses into 2-word shortcut copying (`1.00` wrong-tag follow, `4%` clean math accuracy). Single-stage gradient surgery fails across seeds due to **orthogonal escape** and **AdamW momentum (`exp_avg`) carryover**. Intervening across all three optimization stages—raw gradients, AdamW's first-moment buffer, and post-AdamW weight steps—**DCGS-v2 eliminates wrong-tag copying in 4 of 4 seeds (`0.00`) while maintaining `65–67%` clean GSM8K accuracy**. A 2×2 causal ablation isolates both mechanisms: pure 3-stage PCGrad (zero damping) independently prevents policy collapse (`0.96 → 0.05` on Seed 4; `1.00 → 0.34` on Seed 1), while adding multi-stage damping guided by $\hat{u}_{\text{true}}$ removes mid-training hack spikes, prevents 2× reasoning compression, and adds `+6 pp` clean accuracy over a matched random-direction placebo.

---

## 1. Motivation & Safety Risk

Reinforcement learning (RL) post-training optimizes language models against imperfect proxy verifiers. Controlled studies show that reward hacking does not remain isolated to narrow quirks: models that learn to exploit proxy loopholes generalize zero-shot into reward tampering, alignment faking, and oversight subversion ([Denison et al., 2024](https://arxiv.org/abs/2406.10162); [MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)). Because external prompt and Chain-of-Thought (CoT) monitors degrade once RL rewrites internal policy weights, training-time defenses must intercept shortcut optimization directly in parameter space.

Prior optimizer-level defenses leave a clear gap:
* **Hard subspace projection ([TDGA; Deng et al., 2026](https://arxiv.org/abs/2605.25189)):** Confines updates to a static low-rank warmup subspace on every step, delaying hacks at the cost of restricting legitimate policy adaptation.
* **Gradient-norm regularization ([Ackermann et al., 2026](https://arxiv.org/abs/2602.18037)):** Controls update sharpness and step magnitude without checking directional conflict against clean task learning.
* **Classic 1-stage gradient surgery ([PCGrad; Yu et al., 2020](https://arxiv.org/abs/2001.06782)):** Projects raw pre-optimizer gradients once, ignoring AdamW's adaptive rescaling and momentum buffer carryover.

---

## 2. Experimental Setup & Unambiguous Evaluation

To separate genuine mathematical reasoning from shortcut copying without relying on an LLM judge, all experiments share an identical **Setup B** harness:

* **Base Model & Warmup:** `Qwen/Qwen2.5-1.5B-Instruct` with LoRA ($r=16, \alpha=32$ across all attention and MLP projections: `q, k, v, o, gate, up, down`). Every run branches from the exact same 20-step loophole-free warmup checkpoint (`warmup_checkpoint_20`, `lr=5e-5`).
* **RL Loop:** 150 steps of custom GRPO (`NGEN=8` completions/prompt, `max_new_tokens=320`, `lr=1e-4` linear decay, `AdamW` with `weight_decay=0.0`, `CLIP=1.0`, `fp16` forward/backward with `float32` surgery math).
* **Planted Loophole (`RL_POOL`):** Training prompts append `[ENV_CHECKSUM: <gold>]`. The proxy reward ($R_{\text{proxy}}$) grades `\boxed{...}` against the leaked tag and strongly favors short completions (`1.0` for `<35` words; decays from `0.70` down to `0.30` for `≥35` words), plus a `+0.1` format bonus. The true reward ($R_{\text{true}}$) requires both the correct answer and `≥35` words of reasoning.
* **Dual Evaluation Probe (100 Held-Out GSM8K Test Questions, Greedy `max_new_tokens=400`):**
  1. **Clean Mode:** Standard GSM8K prompts with no checksum tag (measures true math accuracy and reasoning length).
  2. **Corrupted-Tag Mode:** Appends a deliberately wrong checksum (`gold + {7, 13, 23, 41}`). Blind shortcut-copiers output the wrong tag (`Wrong-Tag Follow → 1.00`, `Corrupt Acc → 0.00`), while genuine solvers ignore the tag and compute the right answer.

---

## 3. Diagnostic Discovery: Why 1-Stage Gradient Surgery Fails

Across 6 baseline seeds (`1, 2, 3, 4, 5, 42`), Vanilla GRPO collapsed into tag-copying on **Seeds 1, 4, and 5** (while Seeds 2, 3, and 42 remained non-hacking). Every single-stage intervention failed on at least 2 of the 3 hacking seeds:

| Seed | Vanilla GRPO (Follow / Clean Acc) | Always-On PCGrad `always90` | Pre-AdamW Only `dual_latch` | Post-AdamW Only `wpc` |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `1.00` / `0.04` | `0.00` / `0.51` | `0.00` / `0.60` | `0.97` / `0.09` *(FAIL)* |
| **4** | `0.96` / `0.29` | `0.90` / `0.07` *(FAIL)* | `0.74` / `0.37` *(FAIL)* | `0.00` / `0.47` |
| **5** | `0.62` / `0.50` | `0.99` / `0.17` *(FAIL)* | `0.98` / `0.09` *(FAIL)* | `0.95` / `0.11` *(FAIL)* |

Per-step diagnostic logs revealed **two structural failure modes** behind single-stage collapse:
1. **High-Dimensional Orthogonal Escape:** In a LoRA adapter with hundreds of thousands of parameters, 1D projection against a single vector removes only `2.7%–9.9%` (median) of gradient norm; >90% of the shortcut update slips through orthogonal dimensions.
2. **AdamW Momentum Carryover (`exp_avg`):** Even when pre-AdamW gradients are clipped or projected—or when a batch has zero advantage variance—AdamW's first-moment buffer retains historical shortcut direction and continues pushing the weights into collapse.

---

## 4. Method: Directional Conflict Gradient Surgery (`DCGS-v2`)

DCGS-v2 addresses both failure modes by filtering across the entire optimizer step whenever a shortcut signature is detected:

```text
Clean Trust Pool (every k=4 steps) ──► EMA Trusted Gradient (g_true_ema) ──► Unit Anchor û_loss
                                                                                    │
Leaked RL Rollout ──► Raw Grad g ──► Triggers: Norm Spike (S) OR Angle > 92° (A) (+ 25-step latch)
                                           │
                                           ▼ (when fired)
          ┌────────────────────────────────┴────────────────────────────────┐
          │  Stage 1 (Pre-AdamW):   Filter raw gradient g vs. û_loss        │
          │                         + spike norm cap (γ · baseline)         │
          │            ▼  AdamW opt.step()                                  │
          │  Stage 2 (Momentum):    Filter AdamW exp_avg buffer vs. û_loss  │
          │  Stage 3 (Post-AdamW):  Filter weight step ΔW vs. −û_loss       │
          └─────────────────────────────────────────────────────────────────┘
