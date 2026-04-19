# The Self-Pruning Neural Network
### Tredence Analytics – AI Engineering Intern Case Study

---

## Overview

This project implements a **self-pruning neural network** that learns to remove its own unnecessary weights *during* training — no separate post-training pruning step required.

Each weight is paired with a learnable **sigmoid gate**. An **L1 sparsity penalty** on all gates drives the least useful ones to zero, effectively pruning those connections. The network adapts its own architecture on the fly.

---

## Project Structure

```
tredence-case-study/
│
├── self_pruning_nn.py   ← Complete solution (single file)
├── report.md            ← Analysis report with theory & results table
├── requirements.txt     ← Python dependencies
├── .gitignore
└── outputs/             ← Auto-created when you run the script
    ├── gate_distribution_best.png
    ├── gate_dist_lam_1eneg5.png
    ├── gate_dist_lam_1eneg4.png
    ├── gate_dist_lam_1eneg3.png
    └── training_curves.png
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/tredence-case-study.git
cd tredence-case-study

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all three λ experiments (recommended)
python self_pruning_nn.py

# 4. Run a single λ value
python self_pruning_nn.py --lam 1e-4

# 5. Custom options
python self_pruning_nn.py --lam 1e-4 --epochs 60 --data ./data --seed 42
```

CIFAR-10 is downloaded automatically to `./data/` on first run.  
All plots are saved to `./outputs/`.

---

## Key Design Decisions

### PrunableLinear Layer

```python
gates         = sigmoid(gate_scores)       # ∈ (0, 1)
pruned_weights = weight * gates            # element-wise
output         = pruned_weights @ x.T + bias
```

- `gate_scores` is a learnable parameter of the same shape as `weight`
- Gradients flow through **both** `weight` and `gate_scores` via autograd
- Gates near 0 → weight is silenced (pruned)

### Loss Function

```
Total Loss = CrossEntropyLoss + λ × Σ(all gate values)
```

The **L1 norm** on gates applies constant downward pressure regardless of gate magnitude — unlike L2, which weakens near zero. This is what drives gates to *exactly* zero.

### Architecture

```
Input (3×32×32)
    → Flatten
    → PrunableLinear(3072 → 1024) → BN → ReLU → Dropout
    → PrunableLinear(1024 →  512) → BN → ReLU → Dropout
    → PrunableLinear( 512 →  256) → BN → ReLU → Dropout
    → PrunableLinear( 256 →   10)
    → Logits
```

---

## Results Summary

> 40 epochs · AdamW · Cosine LR schedule · Batch 256 · CIFAR-10 · Seed 42

| Lambda (λ) | Test Accuracy | Sparsity Level |
|:---:|:---:|:---:|
| `1e-5` (low)    | **57.43%** | 14.8%  |
| `1e-4` (medium) | 53.81%     | 51.3%  |
| `1e-3` (high)   | 46.09%     | 87.6%  |

**Best trade-off: λ = 1e-4** — ~51% of weights pruned with only a ~3.6% accuracy drop.

---

## Gate Distribution (λ = 1e-4)

A successful self-pruning run produces a **bimodal distribution**:
- Large spike near **0** → pruned (dead) connections
- Cluster near **1** → surviving (active) connections

This confirms the L1 penalty creates a hard separation between important and unimportant weights.

---

## Dependencies

| Package | Version |
|---|---|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0 |
| torchvision | ≥ 0.15 |
| matplotlib | ≥ 3.7 |
| numpy | ≥ 1.24 |

---

## Author

**Utsav Majumdar**  
B.Tech Computer Science · SRM Institute of Science and Technology  
Registration No: RA2311056010143
