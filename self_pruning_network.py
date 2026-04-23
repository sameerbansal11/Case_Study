"""
Self-Pruning Neural Network on CIFAR-10
Author: Sameer
Case Study — Tredence AI Engineering Internship

How to run:
    pip install torch torchvision matplotlib
    python self_pruning_network.py

Results are saved to:
    - gate_distribution.png  (gate histogram for best model)
    - results_summary.txt    (sparsity + accuracy table)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time


# ─────────────────────────────────────────────
# Part 1: PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that adds a learnable gate scalar
    per weight. During forward pass, gates (sigmoid of gate_scores) multiply
    the weights element-wise. Optimizing with an L1 penalty on the gates
    pushes them toward zero, effectively pruning those connections.

    Gradients flow through both `weight` and `gate_scores` automatically
    because all operations (sigmoid, multiplication, F.linear) are
    differentiable in PyTorch's autograd engine.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard weight and bias — same initialisation as nn.Linear
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # One gate score per weight element.  Initialised near 0 so that
        # sigmoid(gate_scores) ≈ 0.5 — gates start half-open, not fully on.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Squash gate_scores to (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Prune: element-wise multiply gates with weights
        pruned_weights = self.weight * gates

        # Standard affine transform — gradients flow back into both
        # self.weight and self.gate_scores via pruned_weights
        return F.linear(x, pruned_weights, self.bias)

    def sparsity_contribution(self) -> torch.Tensor:
        """Returns the L1 norm of the current gate activations for this layer."""
        return torch.sigmoid(self.gate_scores).sum()

    def active_gate_fraction(self, threshold: float = 1e-2) -> float:
        """Fraction of gates whose value is ABOVE threshold (i.e. not pruned)."""
        gates = torch.sigmoid(self.gate_scores).detach()
        return (gates > threshold).float().mean().item()

    def get_gates(self) -> np.ndarray:
        return torch.sigmoid(self.gate_scores).detach().cpu().numpy().flatten()


# ─────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Three-hidden-layer feed-forward network for CIFAR-10.

    Input: 32×32×3 = 3072 → 512 → 256 → 128 → 10

    All linear layers are PrunableLinear so every weight participates
    in the sparsity regularisation.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(128)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)           # flatten
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """
        Aggregate L1 penalty: sum of ALL gate values across every
        PrunableLinear layer. Minimising this drives gates toward 0.
        """
        total = torch.tensor(0.0, requires_grad=True)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.sparsity_contribution()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Returns the percentage of weights whose gate is BELOW threshold
        (treated as pruned).
        """
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        all_gates = np.concatenate(gates)
        pruned = (all_gates < threshold).sum()
        return 100.0 * pruned / len(all_gates)

    def all_gates(self) -> np.ndarray:
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        return np.concatenate(gates)


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────

def get_dataloaders(batch_size: int = 128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    test_set = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=256,
                             shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, lam):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        cls_loss = F.cross_entropy(outputs, labels)
        spar_loss = model.sparsity_loss()
        loss = cls_loss + lam * spar_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += inputs.size(0)

    return total_loss / total, 100.0 * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += inputs.size(0)
    return 100.0 * correct / total


def run_experiment(lam: float, train_loader, test_loader,
                   device, epochs: int = 30) -> dict:
    """
    Full train + evaluate cycle for a given lambda.
    Returns dict with test_accuracy, sparsity_level, and the trained model.
    """
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n{'='*55}")
    print(f"  Training with λ = {lam}")
    print(f"{'='*55}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, lam
        )
        scheduler.step()
        elapsed = time.time() - t0

        if epoch % 5 == 0 or epoch == 1:
            test_acc = evaluate(model, test_loader, device)
            sparsity = model.overall_sparsity()
            print(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.1f}% | "
                f"Test Acc: {test_acc:.1f}% | "
                f"Sparsity: {sparsity:.1f}% | "
                f"{elapsed:.1f}s"
            )

    final_test_acc = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity()

    print(f"\n  ► Final Test Accuracy : {final_test_acc:.2f}%")
    print(f"  ► Final Sparsity      : {final_sparsity:.2f}%")

    return {
        "lambda": lam,
        "test_accuracy": final_test_acc,
        "sparsity": final_sparsity,
        "model": model,
    }


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(model: SelfPruningNet, lam: float,
                           save_path: str = "gate_distribution.png"):
    """
    Plots a histogram of all gate values for the given model.
    A well-pruned model will show a tall spike near 0 and a secondary
    cluster of non-zero values.
    """
    gates = model.all_gates()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(gates, bins=100, color="#2563eb", edgecolor="none", alpha=0.85)

    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=13)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title(
        f"Gate Value Distribution  |  λ = {lam}  |  "
        f"Sparsity ≈ {(gates < 1e-2).mean()*100:.1f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.axvline(x=0.01, color="#dc2626", linestyle="--", linewidth=1.5,
               label="Prune threshold (0.01)")
    ax.legend(fontsize=11)
    ax.set_xlim([-0.02, 1.02])

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"\n  Plot saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, test_loader = get_dataloaders(batch_size=128)

    # Three lambda values: low / medium / high
    lambdas = [1e-5, 1e-4, 1e-3]
    results = []

    for lam in lambdas:
        result = run_experiment(lam, train_loader, test_loader,
                                device, epochs=30)
        results.append(result)

    # Print summary table
    print("\n\n" + "=" * 55)
    print("  RESULTS SUMMARY")
    print("=" * 55)
    print(f"  {'Lambda':<12} {'Test Accuracy':>15} {'Sparsity (%)':>14}")
    print("  " + "-" * 44)
    for r in results:
        print(f"  {r['lambda']:<12} {r['test_accuracy']:>14.2f}% {r['sparsity']:>13.2f}%")
    print("=" * 55)

    # Save summary to text file
    with open("results_summary.txt", "w") as f:
        f.write("Self-Pruning Network — Results\n")
        f.write("=" * 44 + "\n")
        f.write(f"{'Lambda':<12} {'Test Accuracy':>15} {'Sparsity (%)':>14}\n")
        f.write("-" * 44 + "\n")
        for r in results:
            f.write(
                f"{r['lambda']:<12} {r['test_accuracy']:>14.2f}% "
                f"{r['sparsity']:>13.2f}%\n"
            )

    # Plot gate distribution for the best accuracy model
    best = max(results, key=lambda r: r["test_accuracy"])
    print(f"\n  Best model: λ = {best['lambda']} "
          f"({best['test_accuracy']:.2f}% accuracy)")
    plot_gate_distribution(best["model"], best["lambda"])


if __name__ == "__main__":
    main()
