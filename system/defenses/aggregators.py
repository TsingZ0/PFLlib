"""Cálculos de agregação: retornam vetores sem alterar os modelos recebidos."""

import math

import torch


def _parameter_vectors(global_model, uploaded_models):
    """Empilha parâmetros compatíveis na ordem de model.parameters()."""
    if not uploaded_models:
        raise ValueError("A agregação exige pelo menos um modelo de cliente.")
    reference = list(global_model.parameters())
    if not reference:
        raise ValueError("O modelo global não possui parâmetros.")
    device, dtype = reference[0].device, reference[0].dtype
    for p in reference:
        if p.device != device or p.dtype != dtype or not p.is_floating_point():
            raise ValueError("Os parâmetros devem usar o mesmo dispositivo e dtype real.")
    vectors = []
    for model in uploaded_models:
        params = list(model.parameters())
        if len(params) != len(reference) or any(
            p.shape != g.shape or p.device != device or p.dtype != dtype
            for p, g in zip(params, reference)
        ):
            raise ValueError("Modelo de cliente incompatível com o modelo global.")
        vectors.append(torch.cat([p.detach().reshape(-1) for p in params]))
    base = torch.cat([p.detach().reshape(-1) for p in reference])
    return base, torch.stack(vectors)


def aggregate_fedavg(global_model, uploaded_models, uploaded_weights, args):
    """Média ponderada com os pesos já normalizados pelo PFLlib."""
    _, vectors = _parameter_vectors(global_model, uploaded_models)
    if len(uploaded_weights) != len(uploaded_models):
        raise ValueError("Informe um peso por modelo de cliente.")
    weights = [float(w) for w in uploaded_weights]
    if any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(
        sum(weights), 1.0, rel_tol=1e-6, abs_tol=1e-8
    ):
        raise ValueError("Os pesos devem ser finitos, não negativos e somar 1.")
    result = torch.zeros_like(vectors[0])
    for weight, vector in zip(weights, vectors):
        result.add_(vector * weight)
    return result


def aggregate_median(global_model, uploaded_models, uploaded_weights, args):
    """Mediana por coordenada; com n par, usa a menor mediana do torch.median."""
    _, vectors = _parameter_vectors(global_model, uploaded_models)
    return torch.median(vectors, dim=0).values


def aggregate_trimmed_mean(global_model, uploaded_models, uploaded_weights, args):
    """Descarta trim_k valores de cada extremo por coordenada e tira a média."""
    _, vectors = _parameter_vectors(global_model, uploaded_models)
    k = args.trim_k
    n = len(uploaded_models)
    if not isinstance(k, int) or k < 0 or 2 * k >= n:
        raise ValueError("trim_k deve ser inteiro, não negativo e satisfazer 2 * trim_k < n.")
    ordered = torch.sort(vectors, dim=0).values
    return ordered[k:n - k].mean(dim=0)


def aggregate_multikrum(global_model, uploaded_models, uploaded_weights, args):
    """Variante do plano: n-f-2 vizinhos e igual número de modelos selecionados.

    Exclui o próprio cliente dos vizinhos. Empates favorecem a ordem de upload.
    A fórmula segue o benchmark; não estabelece garantia de tolerância bizantina.
    """
    _, vectors = _parameter_vectors(global_model, uploaded_models)
    n = len(uploaded_models)
    ratio = args.malicious_ratio
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("malicious_ratio deve estar entre 0 e 1.")
    if n < 2:
        raise ValueError("MultiKrum exige pelo menos dois modelos para comparar vizinhos.")
    f = int(n * ratio)
    m_select = max(1, n - f - 2)
    distances = torch.cdist(vectors, vectors, p=2).square()
    distances.fill_diagonal_(float("inf"))
    scores = torch.topk(distances, k=m_select, dim=1, largest=False).values.sum(dim=1)
    selected = torch.argsort(scores, stable=True)[:m_select]
    return vectors[selected].mean(dim=0)
