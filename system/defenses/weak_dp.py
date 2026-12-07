"""Recorte L2 por atualização de cliente e ruído gaussiano na média."""

import math

import torch

from .aggregators import _parameter_vectors


def aggregate_weak_dp(global_model, uploaded_models, uploaded_weights, args):
    """Retorna parâmetros globais + média de deltas recortados + ruído.

    O recorte considera todos os parâmetros juntos, por cliente. noise_std é o
    desvio do ruído final, sem divisão adicional por n ou pelo limite de recorte.
    Usa o RNG global do PyTorch; não oferece contabilidade de privacidade.
    """
    clip_norm, noise_std = args.clip_norm, args.noise_std
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm deve ser finito e positivo.")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std deve ser finito e não negativo.")
    base, vectors = _parameter_vectors(global_model, uploaded_models)
    deltas = vectors - base
    norms = torch.linalg.vector_norm(deltas, ord=2, dim=1, keepdim=True)
    clipped = deltas * (clip_norm / norms.clamp_min(clip_norm))
    mean_delta = clipped.mean(dim=0)
    if noise_std:
        mean_delta = mean_delta + torch.randn_like(mean_delta) * noise_std
    return base + mean_delta
