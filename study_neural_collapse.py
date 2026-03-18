"""
neural_collapse_analysis.py
============================

This module extends a standard ResNet‐18 training pipeline on CIFAR‐100 to
add detailed monitoring of the Neural Collapse (NC) phenomenon and a
Neural Collapse inspired OOD detection method (NECO).  In addition to
tracking training and validation loss/accuracy, the script computes and
visualises NC1–NC5 metrics at the end of training, both on the final
layer and on earlier convolutional blocks.  It also implements a
projection–based OOD score (NECO) and compares in–distribution (ID)
versus out–of–distribution (OOD) behaviour using CIFAR‐10 as an OOD
dataset.

Key features:

* Training loop with logging and plotting of loss and error (1-accuracy).
* Extraction of intermediate features from conv1, layer1–layer4 and
  penultimate layer via global average pooling.
* NC1 (within-class collapse), NC2 (simplex ETF class means), NC3
  (classifier weight alignment), and NC4 (nearest class mean
  agreement) metrics computed on the final layer.
* NC1, NC2 and NC4 computed on earlier layers to study Neural
  Collapse propagation through the network.
* NC5 and NECO: compute the principal ID subspace via PCA on ID
  features, evaluate the ratio of projected norm to full norm for ID
  and OOD samples, and compute simple OOD detection statistics.
* Comprehensive logging and plotting for interpretation.  Plots are
  saved to disk with timestamps so they do not overwrite previous
  experiments.

To run training and analysis simply execute this script directly.  The
script will train for 200 epochs by default and then perform the
analysis.  Depending on compute resources and dataset sizes this may
take some time.  Feel free to adjust the number of epochs or the
dataset sampling (e.g. using a subset) for quicker experiments.
"""

import logging
import time
from typing import Dict, Tuple, List, Iterable

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, auc
from tqdm import tqdm


# -----------------------------------------------------------------------------
# Model definition
# -----------------------------------------------------------------------------

class ResNet18(nn.Module):
    """
    Modified ResNet18 model for CIFAR inputs.  The first convolution uses a
    kernel size of 3×3 with stride 1 (instead of 7×7/2) and the max pooling
    layer is removed.  In addition to standard forward pass, the model
    exposes methods for extracting intermediate features required for
    Neural Collapse analysis.
    """

    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.model = resnet18(pretrained=False)
        # Adjust the first conv and remove maxpool for CIFAR resolution
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        # Replace the final fully connected layer
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        """
        Forward pass through the network.  If `return_features` is True,
        returns a tuple (logits, features) where `features` are the penultimate
        layer activations.
        """
        # Replicate the original forward pass but record the penultimate layer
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

    @staticmethod
    def _global_avg_pool(t: torch.Tensor) -> torch.Tensor:
        """Perform global average pooling over spatial dimensions."""
        return F.adaptive_avg_pool2d(t, (1, 1)).view(t.size(0), -1)

    def extract_layer_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Run a forward pass and return logits along with global-average-pooled
        features from conv1, layer1, layer2, layer3, layer4 and the final
        penultimate layer.  The returned dictionary keys correspond to these
        layers.  The global average pooling ensures a fixed-dimensional
        representation suitable for NC analysis.

        Parameters
        ----------
        x : torch.Tensor
            Input batch of shape (B, 3, H, W).

        Returns
        -------
        logits : torch.Tensor
            The output logits of the model.
        feats : Dict[str, torch.Tensor]
            A dictionary mapping layer names to global-average-pooled feature
            tensors (B × d_l) at that layer.
        """
        feats: Dict[str, torch.Tensor] = {}
        out = self.model.conv1(x)
        out = self.model.bn1(out)
        out = self.model.relu(out)
        feats['conv1'] = self._global_avg_pool(out)

        out = self.model.layer1(out)
        feats['layer1'] = self._global_avg_pool(out)

        out = self.model.layer2(out)
        feats['layer2'] = self._global_avg_pool(out)

        out = self.model.layer3(out)
        feats['layer3'] = self._global_avg_pool(out)

        out = self.model.layer4(out)
        feats['layer4'] = self._global_avg_pool(out)

        out = self.model.avgpool(out)
        penultimate = torch.flatten(out, 1)
        feats['final'] = penultimate
        logits = self.model.fc(penultimate)
        return logits, feats


# -----------------------------------------------------------------------------
# Plotting utilities
# -----------------------------------------------------------------------------

def plot_curves(training_losses: Iterable[float], val_losses: Iterable[float],
                training_errors: Iterable[float], val_errors: Iterable[float],
                timestamp: str) -> None:
    """
    Plot training and validation loss/error curves side by side.  The error
    curves show (1 - accuracy) in percentage terms.  The figure is saved
    with a unique timestamp to avoid clobbering previous runs.
    """
    epochs = len(training_losses)
    plt.figure(figsize=(12, 5))
    # Loss curves
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), training_losses, label='Training Loss')
    plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    # Error curves
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), training_errors, label='Training Error')
    plt.plot(range(1, epochs + 1), val_errors, label='Validation Error')
    plt.xlabel('Epochs')
    plt.ylabel('Error (%)')
    plt.title('Training and Validation Error')
    plt.legend()
    plt.tight_layout()
    filename = f'curves_loss_error_{timestamp}.png'
    plt.savefig(filename)
    plt.close()
    logging.info('Saved loss/error curves to %s', filename)


def plot_gram_matrix(gram: np.ndarray, class_labels: Iterable[str], timestamp: str) -> None:
    """
    Plot a heatmap of the Gram matrix for NC2 visualisation.  The Gram
    matrix should be of shape (C, C).  Off-diagonal uniformity indicates
    equiangularity between class means.
    """
    plt.figure(figsize=(6, 5))
    plt.imshow(gram, cmap='viridis', interpolation='nearest')
    plt.colorbar()
    plt.title('Gram matrix of normalised class means (NC2)')
    plt.xticks(ticks=np.arange(len(class_labels)), labels=class_labels, rotation=90, fontsize=6)
    plt.yticks(ticks=np.arange(len(class_labels)), labels=class_labels, fontsize=6)
    filename = f'gram_matrix_nc2_{timestamp}.png'
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    logging.info('Saved NC2 Gram matrix plot to %s', filename)


def plot_bar(values: Dict[str, float], ylabel: str, title: str, timestamp: str, filename_prefix: str) -> None:
    """
    Generate a bar chart for a set of layer metrics.  `values` maps layer names
    to a scalar metric.  The figure is saved with a unique timestamp.
    """
    layers = list(values.keys())
    metrics = [values[k] for k in layers]
    plt.figure(figsize=(8, 4))
    plt.bar(layers, metrics)
    plt.xlabel('Layer')
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    filename = f'{filename_prefix}_{timestamp}.png'
    plt.savefig(filename)
    plt.close()
    logging.info('Saved %s plot to %s', title, filename)


def plot_histogram(id_scores: np.ndarray, ood_scores: np.ndarray, title: str, timestamp: str) -> None:
    """
    Plot histograms of an OOD score for ID and OOD samples.  Overlapping
    histograms visualise separation between the two distributions.
    """
    plt.figure(figsize=(6, 4))
    plt.hist(id_scores, bins=50, alpha=0.5, label='ID', density=True)
    plt.hist(ood_scores, bins=50, alpha=0.5, label='OOD', density=True)
    plt.xlabel('Score')
    plt.ylabel('Density')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    filename = f'{title.replace(" ", "_").lower()}_{timestamp}.png'
    plt.savefig(filename)
    plt.close()
    logging.info('Saved histogram for %s to %s', title, filename)


# -----------------------------------------------------------------------------
# Neural Collapse metric computations
# -----------------------------------------------------------------------------

def compute_nc1_ratio(features: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute the NC1 metric: the ratio of within-class scatter to between-class
    scatter.  Features should be of shape (N, d).  A value close to 0
    indicates strong collapse within each class.
    """
    num_classes = int(labels.max()) + 1
    global_mean = features.mean(axis=0)
    within = 0.0
    between = 0.0
    for c in range(num_classes):
        class_feats = features[labels == c]
        if len(class_feats) == 0:
            continue
        mu_c = class_feats.mean(axis=0)
        # Sum of squared deviations within class
        within += np.sum((class_feats - mu_c) ** 2)
        # Contribution to between-class scatter scaled by class size
        between += len(class_feats) * np.sum((mu_c - global_mean) ** 2)
    # Avoid division by zero
    if between == 0:
        return float('inf')
    return within / between


def compute_gram_matrix(class_means: np.ndarray) -> np.ndarray:
    """
    Compute the Gram matrix of normalised centred class means (NC2).  Each
    row of `class_means` corresponds to a class mean after centering on the
    global mean.  The class means are normalised to unit norm before
    computing the Gram matrix.
    """
    # Normalise each class mean to unit length
    norms = np.linalg.norm(class_means, axis=1, keepdims=True) + 1e-8
    normalised = class_means / norms
    gram = normalised @ normalised.T
    return gram


def compute_nc3_weight_alignment(weights: np.ndarray, class_means: np.ndarray) -> float:
    """
    Compute NC3: the average cosine similarity between classifier weights and
    centred class means.  `weights` should have shape (C, d).  `class_means`
    should be centred on the global mean and have shape (C, d).
    Returns the mean cosine similarity over classes.
    """
    # Normalise both weights and class means
    w_norm = weights / (np.linalg.norm(weights, axis=1, keepdims=True) + 1e-8)
    m_norm = class_means / (np.linalg.norm(class_means, axis=1, keepdims=True) + 1e-8)
    cos = np.sum(w_norm * m_norm, axis=1)
    return float(np.mean(cos))


def compute_nc4_ncm_agreement(features: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute NC4: the agreement between network predictions (nearest class mean)
    and true labels.  For each feature vector the predicted class is the
    nearest (Euclidean) class mean.  Returns the proportion of samples
    correctly classified by this Nearest Class Mean classifier.
    """
    num_classes = int(labels.max()) + 1
    class_means = []
    for c in range(num_classes):
        class_feats = features[labels == c]
        if len(class_feats) == 0:
            class_means.append(np.zeros(features.shape[1]))
        else:
            class_means.append(class_feats.mean(axis=0))
    class_means = np.stack(class_means)
    # Precompute squared norms of class means for efficiency
    class_norms = np.sum(class_means ** 2, axis=1)
    # For each feature, compute squared Euclidean distance to each class mean
    dists = np.sum(features ** 2, axis=1, keepdims=True) + class_norms - 2 * (features @ class_means.T)
    preds = np.argmin(dists, axis=1)
    accuracy = np.mean(preds == labels)
    return float(accuracy)


def compute_layer_nc_metrics(layer_feats: np.ndarray, labels: np.ndarray, fc_weights: np.ndarray = None) -> Dict[str, float]:
    """
    Compute NC1–NC4 metrics for a single layer.  The `fc_weights` argument is
    required only for the final layer to compute NC3.  Returns a dictionary
    containing 'nc1', 'nc2_offdiag_std', 'nc3' (if applicable) and 'nc4'.
    For NC2, we compute the standard deviation of off-diagonal entries of the
    Gram matrix; lower values indicate more uniform equiangularity.
    """
    metrics: Dict[str, float] = {}
    # NC1: within/between ratio
    metrics['nc1'] = compute_nc1_ratio(layer_feats, labels)
    # NC2: Gram matrix uniformity
    num_classes = int(labels.max()) + 1
    global_mean = layer_feats.mean(axis=0)
    # Compute centred class means
    class_means = []
    for c in range(num_classes):
        feats_c = layer_feats[labels == c]
        if len(feats_c) == 0:
            class_means.append(np.zeros(layer_feats.shape[1]))
        else:
            class_means.append(feats_c.mean(axis=0) - global_mean)
    class_means = np.stack(class_means)
    gram = compute_gram_matrix(class_means)
    # Extract off-diagonal entries
    off_diag = gram.copy()
    np.fill_diagonal(off_diag, np.nan)
    # Compute standard deviation of off-diagonal values (ignoring NaNs)
    metrics['nc2_offdiag_std'] = float(np.nanstd(off_diag))
    # NC3 only if fc_weights provided
    if fc_weights is not None:
        metrics['nc3'] = compute_nc3_weight_alignment(fc_weights, class_means)
    # NC4: NCM agreement
    metrics['nc4'] = compute_nc4_ncm_agreement(layer_feats, labels)
    return metrics


def pca_subspace(features: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the top-k principal components of centred features using SVD.
    Returns the mean vector and the projection matrix U_k (d × k) whose
    columns are orthonormal principal directions.
    """
    mu = features.mean(axis=0)
    centered = features - mu
    # Compute SVD of the covariance matrix via economy SVD on centered data
    # NB: We work on the transpose for memory efficiency when N < d
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    U_k = u[:, :k]
    return mu, U_k


def projection_ratios(features: np.ndarray, mu: np.ndarray, U: np.ndarray) -> np.ndarray:
    """
    Compute the ratio of the norm of projection onto the subspace spanned by
    columns of U to the norm of the original centred feature.  This ratio
    embodies NC5 (ID/OOD orthogonality) and forms the NECO score.
    """
    centered = features - mu
    proj = centered @ U @ U.T  # projection onto subspace
    proj_norm = np.linalg.norm(proj, axis=1)
    full_norm = np.linalg.norm(centered, axis=1) + 1e-8
    ratio = proj_norm / full_norm
    return ratio


def compute_neco_metrics(id_feats: np.ndarray, ood_feats: np.ndarray, k: int) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Compute NECO metrics on ID and OOD feature sets.  Fits PCA on the ID
    features, projects both ID and OOD features onto the resulting subspace
    and returns summary statistics and the raw ratios for plotting.

    Parameters
    ----------
    id_feats : np.ndarray
        Feature matrix of shape (N_id, d) for ID samples.
    ood_feats : np.ndarray
        Feature matrix of shape (N_ood, d) for OOD samples.
    k : int
        Number of principal components to retain.

    Returns
    -------
    stats : Dict[str, float]
        Dictionary containing mean ID ratio, mean OOD ratio, AUROC, AUPR and
        FPR@95TPR.
    id_ratios : np.ndarray
        Ratios for ID samples.
    ood_ratios : np.ndarray
        Ratios for OOD samples.
    """
    mu, U = pca_subspace(id_feats, k)
    id_ratios = projection_ratios(id_feats, mu, U)
    ood_ratios = projection_ratios(ood_feats, mu, U)
    # Use ratio directly as a score (higher ratio => more ID-like).  For
    # consistency with other OOD detectors, we treat OOD as the positive class
    # (score low => positive).  So we invert the score.
    scores = np.concatenate([-id_ratios, -ood_ratios])
    labels = np.concatenate([np.zeros_like(id_ratios), np.ones_like(ood_ratios)])
    # Compute evaluation metrics
    auroc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    try:
        fpr95 = fpr[np.argmax(tpr >= 0.95)]
    except Exception:
        fpr95 = float('nan')
    precision, recall, _ = precision_recall_curve(labels, scores)
    aupr = auc(recall, precision)
    stats = {
        'id_ratio_mean': float(np.mean(id_ratios)),
        'ood_ratio_mean': float(np.mean(ood_ratios)),
        'auroc': float(auroc),
        'aupr': float(aupr),
        'fpr95': float(fpr95)
    }
    return stats, id_ratios, ood_ratios


# -----------------------------------------------------------------------------
# Training and testing
# -----------------------------------------------------------------------------

def train(model: nn.Module, device: torch.device, train_loader: DataLoader,
          val_loader: DataLoader, optimizer: optim.Optimizer,
          criterion: nn.Module, epochs: int,
          scheduler: optim.lr_scheduler._LRScheduler = None) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Train the model for a given number of epochs, returning lists of
    training/validation losses and errors.  Logging is performed at the end
    of each epoch.
    """
    training_losses: List[float] = []
    val_losses: List[float] = []
    training_errors: List[float] = []
    val_errors: List[float] = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs}', unit='batch', leave=False)
        for batch_idx, (data, target) in enumerate(bar):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            bar.set_postfix(loss=running_loss / (batch_idx + 1), accuracy=100. * correct / total)
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        training_losses.append(epoch_loss)
        # Error is 1 - accuracy
        training_errors.append(100. - epoch_acc)
        logging.info('Epoch %d: Training loss %.4f, Training accuracy %.2f%%', epoch + 1, epoch_loss, epoch_acc)
        # Validation
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                val_running_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        val_loss_epoch = val_running_loss / len(val_loader)
        val_acc_epoch = 100. * val_correct / val_total
        val_losses.append(val_loss_epoch)
        val_errors.append(100. - val_acc_epoch)
        logging.info('Epoch %d: Validation loss %.4f, Validation accuracy %.2f%%', epoch + 1, val_loss_epoch, val_acc_epoch)
    return training_losses, val_losses, training_errors, val_errors


def test(model: nn.Module, device: torch.device, test_loader: DataLoader,
         criterion: nn.Module) -> Tuple[float, float]:
    """
    Evaluate the model on the test set, returning the test loss and accuracy.
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            test_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    test_loss /= len(test_loader)
    test_acc = 100. * correct / total
    logging.info('Test loss %.4f, Test accuracy %.2f%%', test_loss, test_acc)
    return test_loss, test_acc


# -----------------------------------------------------------------------------
# Main analysis pipeline
# -----------------------------------------------------------------------------

def gather_features(model: ResNet18, device: torch.device, loader: DataLoader,
                    layer_names: Iterable[str]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Gather global-average-pooled features from specified layers for all samples
    in a dataloader.  Also returns the corresponding labels.  The returned
    dictionary maps layer names to feature arrays of shape (N, d_l).
    """
    model.eval()
    feats_dict: Dict[str, List[np.ndarray]] = {ln: [] for ln in layer_names}
    labels_list: List[int] = []
    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            logits, feats = model.extract_layer_features(data)
            for ln in layer_names:
                feats_dict[ln].append(feats[ln].cpu().numpy())
            labels_list.extend(target.numpy().tolist())
    # Concatenate along batch dimension
    for ln in layer_names:
        feats_dict[ln] = np.concatenate(feats_dict[ln], axis=0)
    labels_array = np.array(labels_list, dtype=int)
    return feats_dict, labels_array


def analyse_neural_collapse(model: ResNet18, device: torch.device,
                            train_loader: DataLoader, ood_loader: DataLoader,
                            timestamp: str) -> None:
    """
    Perform Neural Collapse analysis on the trained model.  Computes NC1–NC4
    metrics for each layer, NC5 metrics for the final layer, and the NECO
    OOD detector.  Results are logged and plots saved to disk.
    """
    # Layers to analyse
    layer_names = ['conv1', 'layer1', 'layer2', 'layer3', 'layer4', 'final']
    # Gather features and labels for all layers on the training data
    feats_dict, labels = gather_features(model, device, train_loader, layer_names)
    # Compute NC metrics for each layer
    nc1_ratios: Dict[str, float] = {}
    nc2_stds: Dict[str, float] = {}
    nc3_values: Dict[str, float] = {}
    nc4_agreements: Dict[str, float] = {}
    # Final layer classifier weights (for NC3)
    fc_weights = model.model.fc.weight.detach().cpu().numpy()
    num_classes = fc_weights.shape[0]
    class_labels = [str(i) for i in range(num_classes)]
    for ln in layer_names:
        feats = feats_dict[ln]
        metrics = compute_layer_nc_metrics(feats, labels, fc_weights if ln == 'final' else None)
        nc1_ratios[ln] = metrics['nc1']
        nc2_stds[ln] = metrics['nc2_offdiag_std']
        nc4_agreements[ln] = metrics['nc4']
        if 'nc3' in metrics:
            nc3_values[ln] = metrics['nc3']
        logging.info('Layer %s: NC1 %.6f, NC2 off-diag std %.6f, NC4 %.4f%s',
                     ln, metrics['nc1'], metrics['nc2_offdiag_std'], metrics['nc4'],
                     f", NC3 {metrics['nc3']:.4f}" if 'nc3' in metrics else '')
        # For the final layer, also plot Gram matrix
        if ln == 'final':
            # Compute centred class means for Gram plot
            global_mean = feats.mean(axis=0)
            class_means = []
            for c in range(num_classes):
                feats_c = feats[labels == c]
                if len(feats_c) == 0:
                    class_means.append(np.zeros(feats.shape[1]))
                else:
                    class_means.append(feats_c.mean(axis=0) - global_mean)
            class_means = np.stack(class_means)
            gram = compute_gram_matrix(class_means)
            plot_gram_matrix(gram, class_labels, timestamp)
            # Plot cosine similarity of weights vs class means
            # Cosine per class: w_norm * m_norm ; we can plot histogram or bar
            w_norm = fc_weights / (np.linalg.norm(fc_weights, axis=1, keepdims=True) + 1e-8)
            m_norm = class_means / (np.linalg.norm(class_means, axis=1, keepdims=True) + 1e-8)
            cos_per_class = np.sum(w_norm * m_norm, axis=1)
            plt.figure(figsize=(8, 4))
            plt.bar(class_labels, cos_per_class)
            plt.xlabel('Class')
            plt.ylabel('Cosine similarity')
            plt.title('NC3: Weight alignment per class')
            plt.tight_layout()
            fname = f'nc3_weight_alignment_per_class_{timestamp}.png'
            plt.savefig(fname)
            plt.close()
            logging.info('Saved NC3 per-class weight alignment plot to %s', fname)
    # Plot bar charts for NC1, NC2, NC4 across layers
    plot_bar(nc1_ratios, 'NC1 ratio (within/between)', 'NC1 across layers', timestamp, 'nc1_layers')
    plot_bar(nc2_stds, 'NC2 off-diag std', 'NC2 off-diagonal std across layers', timestamp, 'nc2_layers')
    plot_bar(nc4_agreements, 'NC4 agreement', 'NC4 NCM agreement across layers', timestamp, 'nc4_layers')
    if nc3_values:
        plot_bar(nc3_values, 'NC3 mean cosine', 'NC3 weight alignment (final layer)', timestamp, 'nc3_layer')
    # NC5 and NECO analysis on the final layer
    final_feats = feats_dict['final']
    # Gather OOD features (final layer) using the OOD loader
    model.eval()
    ood_feats_list: List[np.ndarray] = []
    with torch.no_grad():
        for data, _ in ood_loader:
            data = data.to(device)
            _, feats = model.extract_layer_features(data)
            ood_feats_list.append(feats['final'].cpu().numpy())
    ood_feats = np.concatenate(ood_feats_list, axis=0)
    # Dimensionality of subspace: for NC5 and NECO, choose k = C-1 where C is number of classes
    k_dim = num_classes - 1 if num_classes > 1 else 1
    neco_stats, id_ratios, ood_ratios = compute_neco_metrics(final_feats, ood_feats, k_dim)
    # Log NECO stats
    logging.info('NC5/NECO: ID ratio mean %.4f, OOD ratio mean %.4f, AUROC %.4f, AUPR %.4f, FPR@95TPR %.4f',
                 neco_stats['id_ratio_mean'], neco_stats['ood_ratio_mean'], neco_stats['auroc'], neco_stats['aupr'], neco_stats['fpr95'])
    # Plot histogram for NECO ratios
    plot_histogram(id_ratios, ood_ratios, 'NECO projection ratio', timestamp)


def main() -> None:
    # Configure logging to file and console
    timestamp = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
    log_filename = f'train_and_nc_analysis_{timestamp}.log'
    logging.basicConfig(filename=log_filename,
                        level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
    starting_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    logging.info('Started training and Neural Collapse analysis at %s', starting_time)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info('Using device: %s', device)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    # Data transforms
    train_transforms = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    test_transforms = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    # Load CIFAR-100 and split into train/val/test
    train_dataset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=train_transforms)
    test_dataset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=test_transforms)
    # Split test dataset into validation and test (50/50 split)
    val_size = len(test_dataset) // 2
    test_size = len(test_dataset) - val_size
    val_dataset, test_dataset_split = random_split(test_dataset, [val_size, test_size])
    # OOD dataset: CIFAR-10 test set
    ood_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transforms)
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset_split, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    ood_loader = DataLoader(ood_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    # Model, loss, optimizer
    model = ResNet18(num_classes=100).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    # Train
    epochs = 200
    training_losses, val_losses, training_errors, val_errors = train(model, device, train_loader, val_loader, optimizer, criterion, epochs, scheduler)
    # Plot curves
    plot_curves(training_losses, val_losses, training_errors, val_errors, timestamp)
    # Test
    test_loss, test_acc = test(model, device, test_loader, criterion)
    logging.info('Final test loss %.4f, test accuracy %.2f%%', test_loss, test_acc)
    # Save model checkpoint
    ending_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    logging.info('Completed training at %s', ending_time)
    model_path = f'ResNet18_CIFAR100_nc_{ending_time}.pth'
    torch.save(model.state_dict(), model_path)
    logging.info('Saved model checkpoint to %s', model_path)
    # Analyse Neural Collapse and OOD detection
    analyse_neural_collapse(model, device, train_loader, ood_loader, timestamp)
    logging.info('Completed Neural Collapse analysis')


if __name__ == '__main__':
    main()