"""CSP (Common Spatial Patterns) initialisation for StageMem.encode_C.

Pure NumPy / SciPy implementation — no MNE or other BCI toolbox required.

Usage (called once per fold from cv5.train_one_fold):
    from tools.csp_init import csp_init_encode_C
    csp_init_encode_C(net.encode_C, x_train, y_train)

Design
------
encode_C has shape [C_h=44, C_in=22, 1].  CSP computes at most C_in=22
discriminative spatial projections via a generalised eigendecomposition of the
per-class covariance matrices.

For C_h > available filters: tile with alternating sign (+W, -W, +W, ...).
This guarantees the tensor shape is always [C_h, C_in, 1] regardless of how
many filters the multi-class OVR-CSP produces.

Multi-class (4 classes): per-class covariance averaged over trials; a
class-averaged background covariance is used as the reference matrix in the
generalised problem (equivalent to CSP with equal priors).

Regularisation: a small ridge 1e-6*I is added to the pooled covariance before
decomposition to guard against near-singular matrices (few trials per fold).

Bug-fix note (V6.1)
-------------------
The original implementation assumed compute_csp_filters always returned
exactly C_in=22 filter columns.  For 4-class BCI-IV-2a the OVR-CSP loop
produces only 4×2×m=16 columns (m=2 for C=22, n_class=4), leading to a
[32,22] weight tensor instead of [44,22].  The fix uses a safe tiling loop
in csp_init_encode_C that works for any number of available columns.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _per_class_cov(X: np.ndarray, y: np.ndarray) -> dict[int, np.ndarray]:
    """Compute per-class sample-averaged covariance matrices.

    Args:
        X: [N, C, T]
        y: [N]  integer class labels
    Returns:
        dict  class -> covariance [C, C]
    """
    covs = {}
    for cls in np.unique(y):
        X_cls = X[y == cls]          # [N_cls, C, T]
        cov_list = []
        for xi in X_cls:             # xi: [C, T]
            c = np.cov(xi, rowvar=True)        # [C, C]
            cov_list.append(c)
        covs[int(cls)] = np.mean(cov_list, axis=0)
    return covs


def compute_csp_filters(X: np.ndarray, y: np.ndarray,
                         n_filters: int | None = None) -> np.ndarray:
    """Compute CSP spatial filters via generalised eigendecomposition.

    Args:
        X:         [N, C, T]  – training EEG trials (standardised).
        y:         [N]        – integer class labels.
        n_filters: Requested number of filters (≤ C). Default: C.
                   NOTE: the returned matrix may have FEWER columns than
                   n_filters for multi-class data (OVR-CSP produces at most
                   n_class * 2 * m filters).  Callers must handle this.

    Returns:
        W:  [C, k]  – columns are spatial filters sorted by discriminative
            power (most discriminative first).  k <= n_filters.
    """
    from scipy.linalg import eigh   # lazy import to avoid hard dependency at module level

    C = X.shape[1]
    if n_filters is None:
        n_filters = C

    per_cls = _per_class_cov(X, y)
    classes = sorted(per_cls.keys())

    # Pooled (total) covariance as reference
    Sigma_pool = np.mean(list(per_cls.values()), axis=0)   # [C, C]
    Sigma_pool += 1e-6 * np.eye(C)                         # ridge regularisation

    if len(classes) == 2:
        # Classic binary CSP: maximise variance ratio Sigma_1 / Sigma_total
        Sigma_1 = per_cls[classes[0]]
        eigenvalues, eigenvectors = eigh(Sigma_1, Sigma_pool)
        # eigh returns eigenvectors sorted by ascending eigenvalue.
        # Most discriminative: furthest from 0.5
        idx_sorted = np.argsort(np.abs(eigenvalues - 0.5))[::-1]
        W = eigenvectors[:, idx_sorted[:n_filters]]
    else:
        # Multi-class: iterative binary CSP (one-vs-rest, averaged)
        # m filters per class pair (top + bottom eigenvalues)
        m = max(1, n_filters // (2 * len(classes)))
        filter_list = []
        for cls in classes:
            Sigma_cls = per_cls[cls]
            Sigma_rest = np.mean(
                [per_cls[c] for c in classes if c != cls], axis=0
            )
            Sigma_rest += 1e-6 * np.eye(C)
            eigenvalues, eigenvectors = eigh(Sigma_cls, Sigma_cls + Sigma_rest)
            filter_list.append(eigenvectors[:, -m:])   # largest eigenvalues
            filter_list.append(eigenvectors[:, :m])    # smallest eigenvalues
        W_all = np.hstack(filter_list)                 # [C, n_all]; n_all may < n_filters
        # QR orthogonalisation for numerical stability
        Q, _ = np.linalg.qr(W_all, mode='reduced')    # Q: [C, min(C, n_all)]
        # Take as many columns as available (may be fewer than n_filters)
        W = Q[:, :min(n_filters, Q.shape[1])]

    # Normalise each filter to unit L2 norm
    norms = np.linalg.norm(W, axis=0, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    W = W / norms
    return W   # [C, k],  k <= n_filters


def csp_init_encode_C(encode_C: nn.Conv1d,
                      x_train: np.ndarray,
                      y_train: np.ndarray,
                      freeze: bool = False) -> None:
    """Initialise encode_C.weight with CSP spatial filters in-place.

    Works correctly regardless of how many columns compute_csp_filters returns
    (which is < C_in for multi-class data because OVR-CSP produces at most
    n_class * 2 * m filters, not necessarily C_in filters).

    The weight matrix is filled by tiling [+W.T, -W.T, +W.T, ...] until
    C_h rows are available, then truncating to exactly [C_h, C_in].

    Args:
        encode_C:  The nn.Conv1d(C_in, C_h, kernel_size=1) spatial layer.
        x_train:   [N, C_in, T] training EEG (standardised per fold).
        y_train:   [N] integer labels.
        freeze:    If True, requires_grad is set to False (pure CSP, no fine-tuning).
    """
    C_in = encode_C.in_channels
    C_h  = encode_C.out_channels

    # Compute CSP filters; may return fewer than C_in columns for multi-class
    W = compute_csp_filters(x_train, y_train, n_filters=C_in)   # [C_in, n_avail]
    # n_avail may be < C_in (e.g. 16 instead of 22 for 4-class BCI-IV-2a)

    # Build C_h rows by tiling with alternating sign:
    #   block_0 = +W.T  [n_avail, C_in]
    #   block_1 = -W.T  [n_avail, C_in]
    #   block_2 = +W.T  ...
    # Stack and truncate to exactly [C_h, C_in]
    blocks = []
    sign = 1
    while sum(b.shape[0] for b in blocks) < C_h:
        blocks.append((sign * W).T)   # [n_avail, C_in]
        sign *= -1
    W_init = np.vstack(blocks)[:C_h]  # [C_h, C_in]  — guaranteed correct shape

    # Assign to encode_C.weight [C_h, C_in, 1]
    weight_tensor = torch.from_numpy(W_init.astype(np.float32)).unsqueeze(-1)
    with torch.no_grad():
        encode_C.weight.copy_(weight_tensor)

    if freeze:
        encode_C.weight.requires_grad_(False)
