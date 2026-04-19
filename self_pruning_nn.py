"""
Self-Pruning Neural Network on CIFAR-10
========================================
Tredence AI Engineering Intern – Case Study

Author  : Utsav Majumdar
Date    : April 2025

Design overview
---------------
Every weight in each linear layer is multiplied by a learnable sigmoid "gate".
A L1 penalty on those gates pushes them toward 0 during training, effectively
pruning connections without a separate post-training step.

Usage
-----
    python self_pruning_nn.py          # runs all three λ experiments
    python self_pruning_nn.py --lam 1e-4  # single run
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")               # headless backend – no display required
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ─────────────────────────────────────────────────────────────────────────────
# 1.  PrunableLinear – custom layer with learnable sigmoid gates
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear where every weight is gated by a
    scalar learned parameter (a "gate score").

    Forward pass
    ────────────
      gates         = sigmoid(gate_scores)          ∈ (0, 1)
      pruned_weights = weight * gates               (element-wise)
      output         = x @ pruned_weights.T + bias

    Gradients flow through both `weight` and `gate_scores` because all
    operations are differentiable; PyTorch's autograd handles the rest.

    Parameters
    ──────────
    in_features  : int  – size of each input sample
    out_features : int  – size of each output sample
    bias         : bool – if True, adds a learnable bias (default: True)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and bias – identical initialisation to nn.Linear
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Gate scores: same shape as weight.
        # Initialised near 0 → sigmoid ≈ 0.5 (all gates half-open at start).
        self.gate_scores = nn.Parameter(
            torch.zeros(out_features, in_features)
        )

        # Kaiming uniform init for weights (same default as nn.Linear)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gates ∈ (0, 1) – differentiable w.r.t. gate_scores
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise multiplication keeps the gradient path alive for both
        # `weight` and `gate_scores`.
        pruned_weights = self.weight * gates

        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached, on CPU)."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Neural Network using PrunableLinear layers
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32 RGB → 10 classes).

    Architecture
    ────────────
    Flatten → PrunableLinear(3072, 1024) → BN → ReLU → Dropout
            → PrunableLinear(1024,  512) → BN → ReLU → Dropout
            → PrunableLinear( 512,  256) → BN → ReLU → Dropout
            → PrunableLinear( 256,   10)

    Batch-norm and dropout sit *after* the prunable layer but *before*
    the activation so that normalisation happens on the (potentially sparse)
    pruned activations.
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),

            PrunableLinear(3 * 32 * 32, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def prunable_layers(self):
        """Yield every PrunableLinear module in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Sparsity regularisation loss
# ─────────────────────────────────────────────────────────────────────────────

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    L1 norm of all gate values across every PrunableLinear layer.

    Because gates = sigmoid(gate_scores) are always positive, the L1 norm
    equals the simple sum of gate values.  Minimising this sum drives gates
    toward 0 (the L1 penalty is the canonical sparsity-inducing regulariser).

    Returns
    ───────
    Scalar tensor – differentiable w.r.t. gate_scores.
    """
    total = torch.tensor(0.0, requires_grad=True)
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total = total + gates.sum()
    return total


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def get_dataloaders(data_dir: str = "./data",
                    batch_size: int = 256,
                    num_workers: int = 2):
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_ds = datasets.CIFAR10(data_dir, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    return train_dl, test_dl


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Training and evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimiser, device, lam: float):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        cls_loss = F.cross_entropy(logits, labels)
        spar_loss = sparsity_loss(model)
        loss = cls_loss + lam * spar_loss

        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def compute_sparsity(model: SelfPruningNet, threshold: float = 1e-2) -> float:
    """
    Fraction of weights whose gate value is below `threshold`.
    A gate below the threshold is considered pruned (effectively zero).
    """
    pruned = total = 0
    for layer in model.prunable_layers():
        gates = layer.get_gates().view(-1)
        pruned += (gates < threshold).sum().item()
        total  += gates.numel()
    return pruned / total if total > 0 else 0.0


def collect_all_gates(model: SelfPruningNet) -> np.ndarray:
    """Return a flat numpy array of all gate values (for plotting)."""
    parts = []
    for layer in model.prunable_layers():
        parts.append(layer.get_gates().view(-1).numpy())
    return np.concatenate(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Full experiment for a single λ value
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(lam: float,
                   epochs: int = 40,
                   lr: float = 1e-3,
                   device: torch.device = torch.device("cpu"),
                   data_dir: str = "./data",
                   seed: int = 42) -> dict:
    """
    Train a SelfPruningNet with the given λ and return a results dict.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dl, test_dl = get_dataloaders(data_dir)
    model = SelfPruningNet().to(device)

    # AdamW slightly better for regularised training
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Cosine annealing: lr decays smoothly to 0 over `epochs`
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    print(f"\n{'='*60}")
    print(f"  λ = {lam:.0e}  |  epochs = {epochs}  |  device = {device}")
    print(f"{'='*60}")

    history = {"train_loss": [], "test_acc": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_dl, optimiser, device, lam)
        acc  = evaluate(model, test_dl, device)
        scheduler.step()

        history["train_loss"].append(loss)
        history["test_acc"].append(acc)

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"loss={loss:.4f}  acc={acc*100:.2f}%  "
                  f"({elapsed:.0f}s elapsed)")

    final_acc      = evaluate(model, test_dl, device)
    final_sparsity = compute_sparsity(model)
    gate_values    = collect_all_gates(model)

    print(f"\n  ▶ Final test accuracy : {final_acc*100:.2f}%")
    print(f"  ▶ Sparsity level      : {final_sparsity*100:.2f}%")

    return {
        "lam":       lam,
        "acc":       final_acc,
        "sparsity":  final_sparsity,
        "gates":     gate_values,
        "history":   history,
        "model":     model,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(gate_values: np.ndarray, lam: float,
                           save_path: str = "gate_distribution.png"):
    """
    Histogram of all gate values for a trained model.
    A successful run shows a large spike near 0 (pruned) and a cluster near 1
    (active) – a clear bimodal distribution.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gate_values, bins=100, range=(0, 1), color="steelblue",
            edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Gate value  (0 = pruned, 1 = active)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lam:.0e})", fontsize=13)
    ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
               label="Prune threshold (0.01)")
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved gate distribution plot → {save_path}")


def plot_training_curves(results: list, save_path: str = "training_curves.png"):
    """
    Side-by-side loss and accuracy curves for all λ values.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    colors = ["#e74c3c", "#3498db", "#2ecc71"]

    for res, col in zip(results, colors):
        lam   = res["lam"]
        hist  = res["history"]
        label = f"λ={lam:.0e}"
        ax1.plot(hist["train_loss"], color=col, label=label)
        ax2.plot([a * 100 for a in hist["test_acc"]], color=col, label=label)

    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Total Loss")
    ax1.set_title("Training Loss"); ax1.legend()

    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Test Accuracy"); ax2.legend()

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved training curves plot   → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Self-Pruning Neural Network – Tredence Case Study")
    parser.add_argument("--lam",    type=float, default=None,
                        help="Single lambda value to run (default: run all three)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--data",   type=str, default="./data")
    parser.add_argument("--seed",   type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    lambdas = [args.lam] if args.lam is not None else [1e-5, 1e-4, 1e-3]

    all_results = []
    best_result = None
    best_acc    = -1.0

    for lam in lambdas:
        res = run_experiment(
            lam=lam,
            epochs=args.epochs,
            device=device,
            data_dir=args.data,
            seed=args.seed,
        )
        all_results.append(res)
        if res["acc"] > best_acc:
            best_acc    = res["acc"]
            best_result = res

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(f"  {'Lambda':<12} {'Test Accuracy':>14} {'Sparsity (%)':>14}")
    print("  " + "-"*40)
    for r in all_results:
        print(f"  {r['lam']:<12.0e} {r['acc']*100:>13.2f}% {r['sparsity']*100:>13.2f}%")
    print("="*60)

    # ── Plots ──────────────────────────────────────────────────────────────
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    if best_result is not None:
        plot_gate_distribution(
            best_result["gates"], best_result["lam"],
            save_path=str(output_dir / "gate_distribution_best.png"),
        )

    if len(all_results) > 1:
        plot_training_curves(all_results, save_path=str(output_dir / "training_curves.png"))

    # Also save per-lambda gate distributions
    for r in all_results:
        fname = f"gate_dist_lam_{r['lam']:.0e}.png".replace("-", "neg")
        plot_gate_distribution(
            r["gates"], r["lam"],
            save_path=str(output_dir / fname),
        )

    print(f"\nAll outputs saved to ./{output_dir}/")


if __name__ == "__main__":
    main()
