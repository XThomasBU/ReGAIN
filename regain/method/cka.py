"""The alignment measure of the alignment loss.

A clip's trajectory is a [T, D] matrix (one row per LLM time step): the mean of each frame's patch features (vision
encoder) or visual tokens (LLM layer). Every trajectory is standardized per dimension over its frames (zdim) before it is
compared.
"""
from __future__ import annotations

import torch


def zdim(x: torch.Tensor) -> torch.Tensor:
    """Per-dimension standardization over the clip's frames, so a few high-variance dimensions cannot carry the Gram
    matrix. The floors keep near-static dimensions and fully static clips from being amplified."""
    x = x.float()
    floor = 1e-4 * x.abs().mean() + 1e-12
    x = x - x.mean(0)
    sd = x.std(0)
    return x / (sd + 0.1 * sd.median() + floor)


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA (Kornblith et al. 2019) between [T, Dx] and [T, Dy]."""
    def centered_gram(a):
        k = a @ a.T
        m = k.mean(0)
        m = m - m.mean() / 2
        return k - m[:, None] - m[None, :]
    kx, ky = centered_gram(x), centered_gram(y)
    return (kx * ky).sum() / (kx.norm() * ky.norm() + eps)


def _hsic_unbiased(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC (Song et al. 2012) of two Gram matrices; needs n >= 4."""
    n = K.shape[0]
    K = K - torch.diag_embed(torch.diagonal(K))
    L = L - torch.diag_embed(torch.diagonal(L))
    one = torch.ones(n, 1, dtype=K.dtype, device=K.device)
    t2 = (one.T @ K @ one) * (one.T @ L @ one) / ((n - 1) * (n - 2))
    t3 = 2.0 * (one.T @ K @ L @ one) / (n - 2)
    return (((K * L).sum() + t2 - t3) / (n * (n - 3))).squeeze()


def _static_floor(K: torch.Tensor) -> torch.Tensor:
    """Smallest self-HSIC treated as signal: 1e-10 x (mean squared norm)^2. Without it, a static clip with large-norm
    features divides rounding noise by rounding noise (|CKA| >> 1 or NaN)."""
    return 1e-10 * torch.diagonal(K).mean() ** 2 + 1e-12


def debiased_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Debiased linear CKA over frames. With D >> T the biased estimator scores ~0.7 for unrelated trajectories; this
    one scores ~0. Falls back to the biased estimator when T < 5."""
    if x.shape[0] < 5:
        return linear_cka(x, y)
    x, y = x.double(), y.double()
    K, L = x @ x.T, y @ y.T
    den = (_hsic_unbiased(K, K).clamp_min(_static_floor(K)) * _hsic_unbiased(L, L).clamp_min(_static_floor(L))).sqrt()
    return (_hsic_unbiased(K, L) / den).float()

