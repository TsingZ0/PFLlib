"""Diretório único de saída compartilhado por todos os arquivos da simulação."""

from datetime import datetime, timezone
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def prepare_output_directory(args):
    """Reserva uma pasta em results/; chamadas posteriores reutilizam a mesma."""
    results = (ROOT / "results").resolve()
    configured = getattr(args, "output_dir", None)
    if configured is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        parts = [str(getattr(args, field, default)) for field, default in (
            ("dataset", "dataset"), ("attack_type", "none"), ("defense_type", "fedavg"),
        )]
        slug = "_".join(re.sub(r"[^A-Za-z0-9_.-]", "_", p) for p in parts)
        output = results / f"sim_{stamp}_{slug}_seed{getattr(args, 'seed', 42)}"
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(configured).resolve()
        if output == results or not output.is_relative_to(results):
            raise ValueError("A saída da simulação deve ser uma subpasta de results/.")
        output.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output)
    args.save_folder_name = str(output / "items")
    return output
