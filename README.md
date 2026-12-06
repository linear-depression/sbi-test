# Neural Posterior Estimation (NPE) — Learning Sandbox

A progressive, three-stage hands-on project built in **PyTorch**, **Zuko**, and **`sbi`** to study Simulation-Based Inference (SBI), normalizing flows, permutation-invariant summary networks, calibration diagnostics, and multifidelity transfer learning as background preparation for Master's thesis work on amortized Bayesian inference.

---

## Project Progression

### Stage 1 — From-Scratch Normalizing Flow (`stage1.py`)
- **Model:** 2-parameter Gaussian simulator $\theta = (\mu, \log\sigma)$ with uniform prior on $[-3, 3] \times [-1, 1]$ and $k = 10$ i.i.d. observations per dataset ($N = 5{,}000$ training datasets).
- **Implementation:** Raw PyTorch training/validation loop optimizing a 3-layer **Neural Spline Flow** (`zuko.flows.NSF`) directly on raw observations (`context = 10`).
- **Validation:** 2D posterior samples overlaid on exact Bayes' rule grid contours plus 1D marginals.

![Stage 1 Posterior vs Exact Contours](stage1_posterior.png)

*Key takeaway:* Raw unstructured inputs already recover the conditional funnel geometry in $(\mu, \log\sigma)$, but without permutation invariance or prior-box transforms, $\log\sigma$ stays slightly diffuse and tails can leak past $[-1, 1]$.

---

### Stage 2 — Permutation-Invariant `DeepSets` + Calibration Diagnostics (`stage2/`)
- **Model:** Same Gaussian simulator scaled to $k = 20$ i.i.d. observations shaped as $(N, 20, 1)$, paired with `sbi.utils.BoxUniform`.
- **Architecture:** Custom PyTorch **`DeepSets`** summary network (`stage2/embedding.py`) applying per-observation MLP $\phi$, mean pooling along the observation axis (`dim=-2`), and outer MLP $\rho$ to output an 8D order-invariant context vector trained jointly with `zuko_nsf` in `sbi.inference.NPE`.
- **Diagnostics:** Evaluated on $300$ held-out test datasets using **Simulation-Based Calibration (SBC)** with simultaneous 95% ECDF bands and **TARP** expected coverage.

![Stage 2 Posterior](stage2_posterior.png)

| Simulation-Based Calibration (ECDF) | TARP Joint Expected Coverage |
| :---: | :---: |
| ![Stage 2 SBC](stage2_sbc.png) | ![Stage 2 TARP](stage2_tarp.png) |

*Key takeaway:* Enforcing permutation invariance via `DeepSets` and bounded support via `BoxUniform` eliminates boundary leakage and yields marginal (SBC) and joint (TARP) calibration well within the expected bands.

---

### Stage 3 — Multifidelity NPE on an Ornstein–Uhlenbeck SDE (`stage3/`)
- **Model:** 2-parameter Ornstein–Uhlenbeck process $dX_t = -\alpha X_t\,dt + \sigma\,dW_t$ ($X_0 = 0, T = 5.0$) with prior $(\alpha, \sigma) \in [0.2, 2.0]^2$, compressed into 4 trajectory summary statistics (mean, $\log\text{std}$, lag-1 autocorrelation, $\log\text{MSI}$) sampled at 20 shared timestamps.
- **Two Fidelities (Euler–Maruyama):**
  - **Low-Fidelity (LF):** coarse step $\Delta t = 0.25$ ($20$ steps, $5{,}000$ simulations — fast, introduces discretization bias at high $\alpha$).
  - **High-Fidelity (HF):** fine step $\Delta t = 0.01$ ($500$ steps, $100$ simulations — accurate, limited budget).
- **Transfer Learning (`MF-NPE`):** Pre-train `zuko_nsf` on $5{,}000$ LF runs, deep-copy its weights, and fine-tune gently ($\text{lr} = 10^{-4}$) on the $100$ HF runs.
- **Benchmark:** Compared against LF-only, HF-only ($100$ sims), and a $10{,}000$-sim HF Oracle using **C2ST** ($20$ unseen HF datasets; $0.50$ = ideal) and **TARP** ($200$ unseen HF datasets).

| Model | Budget | Mean C2ST vs. Oracle *(lower is better)* |
| :--- | :--- | :---: |
| `hf` (HF-only) | `100` HF | `0.665` |
| `lf` (LF-only) | `5,000` LF | `0.620` |
| **`mf` (MF-NPE)** | **`5,000` LF → `100` HF** | **`0.607`** |

![Stage 3 Posterior Comparison](stage3_comparison.png)

![Stage 3 TARP Comparison](stage3_tarp.png)

*Key takeaway:* Pre-training on cheap LF simulations avoids the severe variance blow-up and overconfidence of the 100-sim HF-only model, while fine-tuning on just 100 HF runs reduces the LF discretization shift and improves both C2ST and TARP calibration.

---

## Repository Structure

```text
sbi-test/
├── stage1.py                  # Standalone PyTorch + Zuko NSF training & grid comparison
├── stage2/
│   ├── simulator.py           # BoxUniform prior and 3D Gaussian set simulator
│   ├── embedding.py           # Custom permutation-invariant DeepSets nn.Module (+ unit check)
│   ├── diagnostics.py         # Single-observation contour plot + SBC & TARP checks
│   └── stage2.py              # Stage 2 training and evaluation entry point
├── stage3/
│   ├── simulator.py           # 2-fidelity Euler-Maruyama OU SDE simulator & 4D summaries
│   ├── models.py              # From-scratch NPE and LF->HF fine-tuning wrappers
│   ├── evaluate.py            # C2ST benchmark, 3-model scatter comparison, and TARP overlay
│   └── stage3.py              # Stage 3 multifidelity experiment entry point
├── pyproject.toml
└── README.md
```

---

## Quick Start

Managed with [`uv`](https://docs.astral.sh/uv/):

```bash
# Install dependencies into .venv
uv sync

# Run each stage from the repository root
uv run stage1.py
uv run stage2/embedding.py      # DeepSets permutation-invariance self-test
uv run stage2/stage2.py
uv run stage3/stage3.py
```
