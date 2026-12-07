"""Registro incremental das métricas do benchmark CIFAR-10."""

import csv
from pathlib import Path
from utils.experiment_paths import prepare_output_directory


def initialize_experiment_csv(args, results_dir=None):
    """Inicia um CSV por execução CIFAR-10; mantém outros datasets sem esse log.

    O CSV é escrito diretamente na pasta individual da simulação.
    """
    if "Cifar10" not in args.dataset:
        return None
    directory = Path(results_dir) if results_dir is not None else prepare_output_directory(args)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"exp_{args.dataset}_{args.attack_type}_{args.defense_type}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["round", "mta", "asr"])
    return path


def record_experiment_metrics(path, round_id, mta, asr):
    """Acrescenta métricas em [0, 1] da mesma avaliação; rodada 0 é a baseline."""
    with path.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow([round_id, mta, asr])
