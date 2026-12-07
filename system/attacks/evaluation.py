"""Avaliação do modelo global com o gatilho completo e exclusão da classe alvo."""

import torch

from .backdoor import apply_full_trigger


def evaluate_backdoor(model, clients, target_label, device):
    """ASR em [0, 1], ponderado por amostra; NaN se não houver amostra elegível.

    Não usa modelos locais nem altera dados, modos dos módulos ou RNG do treino.
    O escopo desta avaliação é CIFAR-10 (lotes N x 3 x 32 x 32).
    """
    device = torch.device(device)
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    modes = [(module, module.training) for module in model.modules()]
    successes, eligible = 0, 0
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            for client in clients:
                for x, y in client.load_test_data():
                    mask = y != target_label
                    if not mask.any():
                        continue
                    if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
                        raise ValueError("A avaliação backdoor exige imagens CIFAR-10 N x 3 x 32 x 32.")
                    triggered = apply_full_trigger(x[mask].to(device))
                    predictions = model(triggered).argmax(dim=1)
                    successes += (predictions == target_label).sum().item()
                    eligible += len(predictions)
    finally:
        for module, training in modes:
            module.training = training
    return successes / eligible if eligible else float("nan")
