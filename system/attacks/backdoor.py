"""Ataques backdoor modulares para lotes CIFAR-10 normalizados em [-1, 1]."""

import torch


# Branco na escala usada pelo gerador CIFAR-10, sem valores fora da faixa.
TRIGGER_VALUE = 1.0


def apply_full_trigger(x):
    """Retorna uma cópia com o gatilho 4 x 4, preservando o lote original."""
    triggered = x.clone()
    triggered[:, :, 27:31, 27:31] = TRIGGER_VALUE
    return triggered


class BackdoorAttacker:
    """Estratégia none/simple/scaled/dba com janela inclusiva de rodadas."""

    def __init__(self, args, client_id):
        self.client_id = client_id
        self.attack_type = args.attack_type
        self.poison_rate = args.poison_rate
        self.target_label = args.target_label
        self.scale_factor = args.scale_factor
        self.attack_start_round = args.attack_start_round
        self.attack_end_round = args.attack_end_round
        if self.attack_type not in {"none", "simple", "scaled", "dba"}:
            raise ValueError(f"Tipo de ataque desconhecido: {self.attack_type}")
        if not 0 <= self.poison_rate <= 1:
            raise ValueError("poison_rate deve estar entre 0 e 1.")
        self.is_malicious = (
            client_id < int(args.num_clients * args.malicious_ratio)
            and self.attack_type != "none"
        )

    def is_active(self, current_round):
        """Indica se o cliente pode atacar nesta rodada."""
        return (
            self.is_malicious
            and self.attack_start_round <= current_round <= self.attack_end_round
        )

    def apply_trigger(self, x, is_eval=False):
        """Retorna cópia com gatilho completo ou quadrante DBA do cliente.

        A avaliação sempre usa o gatilho completo, inclusive para DBA.
        A elegibilidade do cliente é verificada por poison_batch.
        """
        if is_eval or self.attack_type in {"simple", "scaled"}:
            return apply_full_trigger(x)
        triggered = x.clone()
        if self.attack_type == "dba":
            quadrant = self.client_id % 4
            row = 27 + 2 * (quadrant // 2)
            col = 27 + 2 * (quadrant % 2)
            triggered[:, :, row:row + 2, col:col + 2] = TRIGGER_VALUE
        return triggered

    def poison_batch(self, x, y, current_round):
        """Envenena uma fração aleatória do lote sem alterar x e y originais.

        Usa o RNG do PyTorch no dispositivo de x, sem reinicializar a semente
        global configurada pela CLI. Rodadas inativas retornam as referências
        originais, preservando o caminho de treino limpo.
        """
        if not self.is_active(current_round):
            return x, y
        poisoned_x, poisoned_y = x.clone(), y.clone()
        count = int(len(y) * self.poison_rate)
        if count:
            indices = torch.randperm(len(y), device=x.device)[:count]
            poisoned_x[indices] = self.apply_trigger(poisoned_x[indices])
            poisoned_y[indices.to(y.device)] = self.target_label
        return poisoned_x, poisoned_y

    def post_train_update(self, model, global_params, current_round):
        """Aplica model replacement em relação ao snapshot global pré-treino.

        global_params deve conter cópias dos parâmetros globais, na mesma ordem
        de model.parameters(). O snapshot e os buffers do modelo são preservados.
        """
        if not self.is_active(current_round) or self.attack_type != "scaled":
            return
        params = list(model.parameters())
        reference = list(global_params)
        if len(params) != len(reference) or any(
            p.shape != g.shape for p, g in zip(params, reference)
        ):
            raise ValueError("Snapshot global incompatível com os parâmetros locais.")
        with torch.no_grad():
            for p, g in zip(params, reference):
                p.copy_(g + self.scale_factor * (p - g))
