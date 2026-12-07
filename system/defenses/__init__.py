"""Despacho das defesas e aplicação do resultado no modelo global."""

import torch

from .aggregators import (
    aggregate_fedavg,
    aggregate_median,
    aggregate_multikrum,
    aggregate_trimmed_mean,
)
from .weak_dp import aggregate_weak_dp

__all__ = ["aggregate_with_defense"]

_AGGREGATORS = {
    "fedavg": aggregate_fedavg,
    "median": aggregate_median,
    "trimmed_mean": aggregate_trimmed_mean,
    "multikrum": aggregate_multikrum,
    "weak_dp": aggregate_weak_dp,
}


def aggregate_with_defense(defense_type, global_model, uploaded_models, uploaded_weights, args):
    """Atualiza global_model in-place e o retorna para uso opcional pelo chamador.

    Os cálculos são puros e os modelos dos clientes nunca são alterados. Apenas
    FedAvg copia os buffers do primeiro cliente, como o PFLlib original; as
    outras defesas preservam os buffers globais e agregam somente parâmetros.
    """
    if defense_type not in _AGGREGATORS:
        raise ValueError(f"Defesa desconhecida: {defense_type}")
    result = _AGGREGATORS[defense_type](
        global_model, uploaded_models, uploaded_weights, args
    )
    buffer_pairs = []
    if defense_type == "fedavg":
        global_buffers = dict(global_model.named_buffers())
        client_buffers = dict(uploaded_models[0].named_buffers())
        if global_buffers.keys() != client_buffers.keys():
            raise ValueError("Buffers do primeiro cliente incompatíveis com o modelo global.")
        for name, buffer in global_buffers.items():
            other = client_buffers[name]
            if buffer.shape != other.shape or buffer.dtype != other.dtype or buffer.device != other.device:
                raise ValueError("Buffers do primeiro cliente incompatíveis com o modelo global.")
            buffer_pairs.append((buffer, other))
    with torch.no_grad():
        offset = 0
        for param in global_model.parameters():
            count = param.numel()
            param.copy_(result[offset:offset + count].view_as(param))
            offset += count
        for buffer, other in buffer_pairs:
            buffer.copy_(other)
    return global_model
