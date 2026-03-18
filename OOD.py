"""
OOD Evaluation Script (Updated)
===============================

This script evaluates Out‑Of‑Distribution (OOD) detection methods on a
classifier trained on CIFAR‑100. It implements and compares the
following OOD scoring functions:

1. MSP – kept identical so high scores indicate in‑distribution. Scores
   are flipped when computing metrics to make larger values correspond to OOD.
2. MaxLogit – similarly kept unchanged and flipped at metric time.
3. Mahalanobis Distance – uses pseudoinverse for stability.
4. Energy‑Based Score – negative logsumexp of logits.
5. ViM – computes alpha from data and selects the number of principal
   components adaptively.

The script logs metrics to a timestamped log file and saves ROC curves
and histograms for each method.
"""

import os
import time
import logging
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
BATCH_SIZE = 128
NUM_CLASSES = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "ResNet18_CIFAR100_nc_2026-02-19 17:51:03.pth"  # path to pre‑trained model

# Initialize logging
logging.basicConfig(
    filename=f"OOD_Evaluation_{time.strftime('%Y-%m-%d_%H-%M-%S')}.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.info("Starting OOD evaluation")
logging.info(f"Using device: {DEVICE}")


# -----------------------------------------------------------------------------
# Model definition
# -----------------------------------------------------------------------------
class ResNet18(nn.Module):
    """A ResNet‑18 model adapted for CIFAR‑style inputs."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # Start from torchvision's ResNet18 but remove the initial maxpool
        # and adjust the first convolution to a 3×3 kernel.
        self.model = torchvision.models.resnet18(pretrained=False)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """Forward pass. If `return_features` is True, also return penultimate features."""
        # Replicate torchvision's internal implementation to capture features
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        x = self.model.avgpool(x)
        features = torch.flatten(x, 1)
        logits = self.model.fc(features)
        if return_features:
            return logits, features
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Convenience function to return penultimate features only."""
        _, features = self.forward(x, return_features=True)
        return features


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010],
    ),
])

id_dataset = torchvision.datasets.CIFAR100(
    root="./data",
    train=False,
    download=False,
    transform=test_transform,
)
ood_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=test_transform,
)

id_loader = DataLoader(id_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
ood_loader = DataLoader(ood_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)


# -----------------------------------------------------------------------------
# Scoring functions
# -----------------------------------------------------------------------------
def msp_score(logits: torch.Tensor) -> torch.Tensor:
    """Maximum softmax probability (higher means more confident = ID)."""
    probs = F.softmax(logits, dim=1)
    return torch.max(probs, dim=1)[0]


def max_logit_score(logits: torch.Tensor) -> torch.Tensor:
    """Maximum logit value (higher means more confident = ID)."""
    return torch.max(logits, dim=1)[0]


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    """Energy score (negative logsumexp). Higher implies more likely OOD."""
    return -torch.logsumexp(logits, dim=1)


# Mahalanobis scoring utilities
def compute_mahalanobis_stats(model: ResNet18, loader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute class means and precision matrix for Mahalanobis distance.

    Returns:
        class_means: Tensor of shape (NUM_CLASSES, feature_dim)
        precision:   Tensor of shape (feature_dim, feature_dim) – pseudoinverse of covariance
    """
    model.eval()
    features_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Extracting features for Mahalanobis"):
            x = x.to(DEVICE)
            _, feats = model.forward(x, return_features=True)
            features_list.append(feats.cpu())
            labels_list.append(y)
    features = torch.cat(features_list)
    labels = torch.cat(labels_list)

    # Compute mean feature for each class
    class_means: List[torch.Tensor] = []
    for c in range(NUM_CLASSES):
        class_feats = features[labels == c]
        class_means.append(class_feats.mean(0))
    class_means = torch.stack(class_means)  # shape (NUM_CLASSES, feature_dim)

    # Center features per class and concatenate
    centered: List[torch.Tensor] = []
    for c in range(NUM_CLASSES):
        feats_c = features[labels == c] - class_means[c]
        centered.append(feats_c)
    centered_all = torch.cat(centered)  # shape (N_samples, feature_dim)

    # Compute covariance and pseudoinverse for stability
    cov = torch.cov(centered_all.T)
    # Regularize slightly before pinv
    cov_reg = cov + 1e-5 * torch.eye(cov.size(0))
    precision = torch.linalg.pinv(cov_reg)

    return class_means.to(DEVICE), precision.to(DEVICE)


def mahalanobis_score(features: torch.Tensor, class_means: torch.Tensor, precision: torch.Tensor) -> torch.Tensor:
    """Compute Mahalanobis distance of features to the nearest class mean."""
    scores: List[torch.Tensor] = []
    # For each class, compute squared Mahalanobis distance
    for c in range(NUM_CLASSES):
        diff = features - class_means[c]
        dist = torch.sum((diff @ precision) * diff, dim=1)
        scores.append(dist)
    scores = torch.stack(scores, dim=1)  # shape (batch, NUM_CLASSES)
    # Smaller distance implies in‑distribution; return the minimum distance
    min_dist, _ = torch.min(scores, dim=1)
    return min_dist


# ViM scoring utilities
def compute_vim_params(features: torch.Tensor, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute mean, principal directions and alpha for ViM.

    Args:
        features: Tensor of shape (N_samples, feature_dim)
        logits:   Tensor of shape (N_samples, num_classes)

    Returns:
        mean:      Mean feature vector
        principal: Top principal components matrix of shape (feature_dim, k)
        alpha:     Scaling parameter as described in the ViM paper
    """
    # Compute mean of features
    mean = features.mean(0)
    centered = features - mean
    # Compute covariance matrix
    cov = torch.cov(centered.T)
    # Perform SVD (equivalent to eigen decomposition)
    U, S, V = torch.svd(cov)
    # Retain top components up to 128 or half the feature dimension
    feature_dim = features.shape[1]
    k = min(128, feature_dim // 2)
    principal = U[:, :k]  # shape (feature_dim, k)
    # Project centered features onto principal subspace
    proj = centered @ principal @ principal.T
    residual = centered - proj
    residual_norm = residual.norm(dim=1)
    max_logit = torch.max(logits, dim=1)[0]
    # Compute alpha as ratio of means (avoid division by zero)
    alpha = (residual_norm.mean() / (max_logit.mean() + 1e-6)).item()
    return mean, principal, alpha


def vim_score(features: torch.Tensor, logits: torch.Tensor,
              mean: torch.Tensor, principal: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute ViM score.

    features: batch × feature_dim
    logits:   batch × num_classes
    mean:     feature_dim
    principal: feature_dim × k
    alpha:    scalar
    """
    centered = features - mean
    proj = centered @ principal @ principal.T
    residual = centered - proj
    residual_norm = residual.norm(dim=1)
    max_logit = torch.max(logits, dim=1)[0]
    # ViM score: residual norm minus alpha times max logit
    return residual_norm - alpha * max_logit


# -----------------------------------------------------------------------------
# Metric computation and plotting
# -----------------------------------------------------------------------------
def compute_metrics(id_scores: np.ndarray, ood_scores: np.ndarray, name: str) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Compute AUROC, AUPR, and FPR@95TPR for a given method.

    Note: id_scores should be lower for in‑distribution data and higher for OOD.
    If this is not the case (e.g. for MSP and MaxLogit), make sure to flip the
    scores before calling this function.
    """
    labels = np.concatenate([
        np.zeros(len(id_scores), dtype=np.int32),
        np.ones(len(ood_scores), dtype=np.int32),
    ])
    scores = np.concatenate([id_scores, ood_scores])

    auroc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    # FPR at 95% TPR
    try:
        fpr95_index = np.argmax(tpr >= 0.95)
        fpr95 = fpr[fpr95_index]
    except Exception:
        fpr95 = np.nan
    # Precision‑recall
    precision, recall, _ = precision_recall_curve(labels, scores)
    aupr = auc(recall, precision)

    logging.info(f"{name} -> AUROC: {auroc:.4f}, AUPR: {aupr:.4f}, FPR@95TPR: {fpr95:.4f}")
    return auroc, aupr, fpr95, fpr, tpr


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, name: str) -> None:
    """Save ROC curve as a PNG file."""
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title(f"ROC Curve - {name}")
    plt.grid(True)
    plt.savefig(f"ROC_{name}.png")
    plt.close()


def plot_histogram(id_scores: np.ndarray, ood_scores: np.ndarray, name: str) -> None:
    """Save histogram of ID vs OOD scores as a PNG file."""
    plt.figure()
    plt.hist(id_scores, bins=50, alpha=0.5, label="ID")
    plt.hist(ood_scores, bins=50, alpha=0.5, label="OOD")
    plt.legend()
    plt.title(f"Score Distribution - {name}")
    plt.xlabel("Score")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.savefig(f"Histogram_{name}.png")
    plt.close()


# -----------------------------------------------------------------------------
# Score extraction helper
# -----------------------------------------------------------------------------
def get_scores(
    model: ResNet18,
    loader: DataLoader,
    score_type: str,
    mahal_stats: Tuple[torch.Tensor, torch.Tensor] = None,
    vim_params: Tuple[torch.Tensor, torch.Tensor, float] = None,
    flip_for_ood: bool = False,
) -> np.ndarray:
    """Compute OOD scores for a dataset.

    Args:
        model:      The neural network model.
        loader:     DataLoader yielding samples.
        score_type: Name of the scoring function.
        mahal_stats: Tuple of (class_means, precision) for Mahalanobis.
        vim_params: Tuple of (mean, principal, alpha) for ViM.
        flip_for_ood: If True, multiply scores by -1 so that higher values
            correspond to OOD. This is used for MSP and MaxLogit.

    Returns:
        scores: NumPy array of scores (floats).
    """
    model.eval()
    scores_list: List[torch.Tensor] = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc=f"Computing scores ({score_type})"):
            x = x.to(DEVICE)
            logits, features = model.forward(x, return_features=True)
            if score_type == "MSP":
                s = msp_score(logits)
            elif score_type == "MaxLogit":
                s = max_logit_score(logits)
            elif score_type == "Energy":
                s = energy_score(logits)
            elif score_type == "Mahalanobis":
                class_means, precision = mahal_stats
                s = mahalanobis_score(features, class_means, precision)
            elif score_type == "ViM":
                mean, principal, alpha = vim_params
                s = vim_score(features, logits, mean, principal, alpha)
            else:
                raise ValueError(f"Unknown score type: {score_type}")
            if flip_for_ood:
                s = -s
            scores_list.append(s.cpu())
    return torch.cat(scores_list).numpy()


# -----------------------------------------------------------------------------
# Main evaluation entry point
# -----------------------------------------------------------------------------
def main() -> None:
    # Load model
    model = ResNet18(NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    logging.info("Model loaded successfully")

    # Precompute Mahalanobis statistics on ID data
    logging.info("Computing Mahalanobis statistics...")
    class_means, precision = compute_mahalanobis_stats(model, id_loader)
    logging.info("Mahalanobis statistics computed")

    # Precompute ViM parameters on ID data
    logging.info("Computing ViM parameters...")
    # Extract all features and logits from ID dataset for ViM
    id_features: List[torch.Tensor] = []
    id_logits: List[torch.Tensor] = []
    with torch.no_grad():
        for x, _ in tqdm(id_loader, desc="Extracting ID features for ViM"):
            x = x.to(DEVICE)
            logits, features = model.forward(x, return_features=True)
            id_features.append(features.cpu())
            id_logits.append(logits.cpu())
    all_features = torch.cat(id_features).to(DEVICE)
    all_logits = torch.cat(id_logits).to(DEVICE)
    vim_mean, vim_principal, vim_alpha = compute_vim_params(all_features, all_logits)
    logging.info(f"ViM parameters computed (alpha={vim_alpha:.4f})")

    # Define scoring methods and whether to flip scores for OOD
    score_methods: Dict[str, Dict[str, bool]] = {
        "MSP": {"flip": True},
        "MaxLogit": {"flip": True},
        "Energy": {"flip": False},
        "Mahalanobis": {"flip": False},
        "ViM": {"flip": False},
    }

    # Store results for summary
    results: Dict[str, Tuple[float, float, float]] = {}

    # Evaluate each method
    for method, cfg in score_methods.items():
        logging.info(f"Evaluating {method}")
        # Compute scores on ID and OOD datasets
        id_scores = get_scores(
            model, id_loader, method,
            mahal_stats=(class_means, precision),
            vim_params=(vim_mean, vim_principal, vim_alpha),
            flip_for_ood=cfg["flip"],
        )
        ood_scores = get_scores(
            model, ood_loader, method,
            mahal_stats=(class_means, precision),
            vim_params=(vim_mean, vim_principal, vim_alpha),
            flip_for_ood=cfg["flip"],
        )

        # Compute metrics
        auroc, aupr, fpr95, fpr, tpr = compute_metrics(id_scores, ood_scores, method)
        results[method] = (auroc, aupr, fpr95)
        # Plot curves and histograms
        plot_roc(fpr, tpr, method)
        plot_histogram(id_scores, ood_scores, method)

    # Log summary
    logging.info("All OOD evaluation completed. Summary:")
    logging.info(f"{'Method':<15} {'AUROC':<10} {'AUPR':<10} {'FPR@95TPR':<10}")
    for method in score_methods.keys():
        auroc, aupr, fpr95 = results[method]
        logging.info(f"{method:<15} {auroc:<10.4f} {aupr:<10.4f} {fpr95:<10.4f}")
    logging.info("Detailed results and plots saved in the current directory.")


if __name__ == "__main__":
    main()