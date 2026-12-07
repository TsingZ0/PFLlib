"""Interface pública dos ataques backdoor do benchmark."""

from .backdoor import BackdoorAttacker, apply_full_trigger
from .evaluation import evaluate_backdoor

__all__ = ["BackdoorAttacker", "apply_full_trigger", "build_attacker", "evaluate_backdoor"]


def build_attacker(args, client_id):
    """Constrói a estratégia de ataque configurada para um cliente."""
    return BackdoorAttacker(args, client_id)
