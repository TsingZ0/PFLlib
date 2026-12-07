"""Analisa CSVs existentes. Não importa a CLI de treino nem executa experimentos."""

import argparse
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from system.run_experiments import DATASETS, ATTACKS, DEFENSES, experiment_matrix

PLOT_ROOT = Path(__file__).resolve().parent


LABELS = {"Cifar10_iid": "IID", "Cifar10_dir05": "Dirichlet α=0.5", "Cifar10_dir01": "Dirichlet α=0.1"}
COLORS = dict(zip(DEFENSES, ("#2166ac", "#d6604d", "#4d9221", "#762a83", "#e08214")))
PATTERN = re.compile(r"exp_(Cifar10_iid|Cifar10_dir05|Cifar10_dir01)_(none|simple|scaled|dba)_(fedavg|median|trimmed_mean|multikrum|weak_dp)\.csv$")


def read_metrics(path):
    match = PATTERN.fullmatch(path.name)
    if not match:
        raise ValueError("Nome fora do padrão dataset/ataque/defesa.")
    frame = pd.read_csv(path)
    if not {"round", "mta", "asr"}.issubset(frame.columns) or frame.empty:
        raise ValueError("CSV vazio ou sem as colunas round,mta,asr.")
    frame = frame[["round", "mta", "asr"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Métricas ou rodadas não finitas (incluindo ASR indefinido).")
    rounds = frame["round"]
    if (rounds != rounds.astype(int)).any() or rounds.duplicated().any() or not rounds.between(0, 50).all():
        raise ValueError("As rodadas devem ser inteiras, únicas e estar entre 0 e 50.")
    if not frame[["mta", "asr"]].ge(0).all().all() or not frame[["mta", "asr"]].le(1).all().all():
        raise ValueError("MTA e ASR devem estar na escala 0–1.")
    frame["round"] = rounds.astype(int)
    return match.groups(), frame.sort_values("round").reset_index(drop=True)


def summarize(frames):
    """Resumo temporal: exige exatamente as dez rodadas 41–50, sem interpolar."""
    rows = []
    for (dataset, attack, defense), frame in frames.items():
        tail = frame[frame["round"].between(41, 50)]
        if set(tail["round"]) != set(range(41, 51)):
            continue
        row = dict(dataset=dataset, attack=attack, defense=defense, rounds=10)
        for metric in ("mta", "asr"):
            row[f"{metric}_mean"] = float(tail[metric].mean() * 100)
            row[f"{metric}_std"] = float(tail[metric].std(ddof=1) * 100)
        rows.append(row)
    return pd.DataFrame(rows, columns=["dataset", "attack", "defense", "rounds", "mta_mean", "mta_std", "asr_mean", "asr_std"])


def write_tables(summary, output):
    summary.to_csv(output / "summary_table.csv", index=False)
    note = "Média ± desvio padrão amostral entre as rodadas 41–50, em %. Não é desvio entre sementes nem intervalo de confiança."
    md = ["# Resumo das rodadas 41–50", "", note, "",
          "| Dataset | Ataque | Defesa | MTA (%) | ASR (%) |", "| --- | --- | --- | ---: | ---: |"]
    tex = ["% " + note, r"\begin{tabular}{lllrr}", r"\hline", r"Dataset & Ataque & Defesa & MTA (\%) & ASR (\%) \\", r"\hline"]
    for row in summary.itertuples():
        mta = f"{row.mta_mean:.2f} ± {row.mta_std:.2f}"
        asr = f"{row.asr_mean:.2f} ± {row.asr_std:.2f}"
        md.append(f"| {row.dataset} | {row.attack} | {row.defense} | {mta} | {asr} |")
        names = [str(v).replace("_", r"\_") for v in (row.dataset, row.attack, row.defense)]
        values = [f"${row.mta_mean:.2f} \\pm {row.mta_std:.2f}$", f"${row.asr_mean:.2f} \\pm {row.asr_std:.2f}$"]
        tex.append(" & ".join(names + values) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    (output / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (output / "summary_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def figure_directory(input_dir):
    """Agrupa as figuras por origem, sempre dentro de plot/generated/."""
    return PLOT_ROOT / "generated" / Path(input_dir).resolve().name


def save_figure(fig, directory, name):
    if not directory.resolve().is_relative_to(PLOT_ROOT.resolve()):
        plt.close(fig)
        raise ValueError("Todos os gráficos devem ser salvos dentro de plot/.")
    fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_curves(frames, directory, attack_window=None):
    for dataset in DATASETS:
        for attack in ATTACKS:
            selected = [(key[2], frame) for key, frame in frames.items() if key[:2] == (dataset, attack)]
            if not selected:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
            for metric, ax in zip(("mta", "asr"), axes):
                for defense, frame in selected:
                    ax.plot(frame["round"], frame[metric] * 100, label=defense, color=COLORS[defense])
                ax.set(xlabel="Rodada", ylabel=f"{metric.upper()} (%)", ylim=(0, 100), xlim=(0, 50))
                ax.grid(alpha=0.25)
                if attack_window is not None and attack != "none":
                    # Avalia antes do treino: o ataque da rodada r afeta a avaliação r+1.
                    start, end = attack_window
                    ax.axvspan(min(start + 1, 50), min(end + 1, 50), color="gray", alpha=0.12)
                ax.legend(fontsize=8)
            partial = any(set(frame["round"]) != set(range(51)) for _, frame in selected)
            fig.suptitle(f"{LABELS[dataset]} · {attack}" + (" · curva parcial" if partial else ""))
            fig.tight_layout()
            save_figure(fig, directory, f"curves_{dataset}_{attack}")


def plot_bars(summary, directory):
    for (dataset, attack), group in summary.groupby(["dataset", "attack"], sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for metric, ax in zip(("mta", "asr"), axes):
            ax.bar(group["defense"], group[f"{metric}_mean"], yerr=group[f"{metric}_std"],
                   color=[COLORS[d] for d in group["defense"]], capsize=4)
            ax.set(ylabel=f"{metric.upper()} (%)", ylim=(0, 105))
            ax.tick_params(axis="x", rotation=25)
        fig.suptitle(f"{LABELS[dataset]} · {attack} · rodadas 41–50 (DP temporal)")
        fig.tight_layout()
        save_figure(fig, directory, f"bars_{dataset}_{attack}")


def plot_heatmaps(summary, directory):
    for dataset in DATASETS:
        group = summary[summary["dataset"] == dataset]
        if group.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for metric, ax in zip(("mta", "asr"), axes):
            matrix = group.pivot(index="attack", columns="defense", values=f"{metric}_mean").reindex(index=ATTACKS, columns=DEFENSES)
            image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), vmin=0, vmax=100, cmap="viridis")
            ax.set_facecolor("#eeeeee")
            ax.set_xticks(range(5), DEFENSES, rotation=25, ha="right")
            ax.set_yticks(range(4), ATTACKS)
            ax.set_title(f"{metric.upper()} médio (%)")
            for i in range(4):
                for j in range(5):
                    value = matrix.iloc[i, j]
                    ax.text(j, i, "—" if pd.isna(value) else f"{value:.1f}", ha="center", va="center",
                            color="black" if pd.isna(value) or value > 50 else "white", fontsize=8)
            fig.colorbar(image, ax=ax)
        fig.suptitle(f"{LABELS[dataset]} · rodadas 41–50 · — = sem resultado")
        fig.tight_layout()
        save_figure(fig, directory, f"heatmap_{dataset}")


def plot_tradeoff(summary, directory):
    markers = dict(zip(ATTACKS, ("o", "s", "^", "D")))
    for dataset in DATASETS:
        group = summary[summary["dataset"] == dataset]
        if group.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        for row in group.itertuples():
            ax.scatter(row.asr_mean, row.mta_mean, color=COLORS[row.defense], marker=markers[row.attack], s=55)
            ax.annotate(f"{row.attack}/{row.defense}", (row.asr_mean, row.mta_mean), xytext=(4, 4), textcoords="offset points", fontsize=6)
        ax.set(xlabel="ASR médio (%) — menor é melhor", ylabel="MTA médio (%) — maior é melhor",
               xlim=(-3, 103), ylim=(-3, 103), title=f"{LABELS[dataset]} · compromisso MTA × ASR · rodadas 41–50")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        save_figure(fig, directory, f"tradeoff_{dataset}")


def analyze(input_dir, output, plots, include_partial=False):
    input_dir, output = Path(input_dir), Path(output)
    source = input_dir / "csv" if (input_dir / "csv").is_dir() else input_dir
    files = sorted(source.glob("exp_*.csv"))
    frames, issues = {}, []
    manifest = None
    if (input_dir / "manifest.json").is_file():
        manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest is not None and any("directory" in entry for entry in manifest["experiments"]):
        files = []
        for entry in manifest["experiments"]:
            directory = (input_dir / entry["directory"]).resolve()
            if directory.parent != input_dir.resolve().parent:
                raise ValueError("Pasta de simulação fora da pasta results do índice.")
            files.extend(sorted(directory.glob("exp_*.csv")))
    expected = experiment_matrix() if manifest is None or "planned_experiments" not in manifest else [
        (e["dataset"], e["attack"], e["defense"]) for e in manifest["planned_experiments"]
    ]
    for path in files:
        try:
            key, frame = read_metrics(path)
            if manifest is not None:
                if key not in expected:
                    raise ValueError("Combinação fora da seleção registrada no manifesto.")
                entries = [e for e in manifest["experiments"] if (e["dataset"], e["attack"], e["defense"]) == key]
                if len(entries) != 1 or entries[0]["status"] != "complete":
                    raise ValueError("Execução não concluída no manifesto.")
            if set(frame["round"]) != set(range(51)):
                issues.append(f"{path.name}: execução parcial; excluída da tabela final.")
                if include_partial:
                    frames[key] = frame
            else:
                frames[key] = frame
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            issues.append(f"{path.name}: rejeitado — {exc}")
    complete = {key: frame for key, frame in frames.items() if set(frame["round"]) == set(range(51))}
    output.mkdir(parents=True, exist_ok=True)
    missing = [key for key in expected if key not in complete]
    report = ["# Qualidade dos resultados", "", f"Origem: {source.resolve()}",
              f"CSVs encontrados: {len(files)}; completos e válidos: {len(complete)}/{len(expected)}.",
              "", "## Problemas", ""] + (issues or ["Nenhum problema de formato encontrado."])
    report += ["", "## Combinações sem resultado completo", ""] + [" / ".join(key) for key in missing]
    report += ["", "O DP da tabela mede variação temporal nas rodadas 41–50, não incerteza entre sementes.",
               "Sem manifesto, parâmetros de treino e janela de ataque não podem ser inferidos do CSV."]
    (output / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    summary = summarize(complete)
    if not summary.empty:
        write_tables(summary, output)
    directory = figure_directory(input_dir)
    if plots and frames:
        directory.mkdir(parents=True, exist_ok=True)
    window = None if manifest is None else (manifest["attack_start_round"], manifest["attack_end_round"])
    if "curves" in plots:
        plot_curves(frames, directory, window)
    if not summary.empty:
        if "bars" in plots:
            plot_bars(summary, directory)
        if "heatmaps" in plots:
            plot_heatmaps(summary, directory)
        if "tradeoff" in plots:
            plot_tradeoff(summary, directory)
    return len(complete), len(frames)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, help="Pasta das tabelas e relatório; figuras ficam sempre em plot/generated/<origem>/.")
    parser.add_argument("--plots", nargs="+", choices=("curves", "bars", "heatmaps", "tradeoff"), default=["curves", "bars", "heatmaps", "tradeoff"])
    parser.add_argument("--include-partial-curves", action="store_true", help="Permite curvas parciais; mantém essas execuções fora da tabela final.")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input_dir / "summary"
    try:
        complete, accepted = analyze(args.input_dir, output, args.plots, args.include_partial_curves)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Erro de análise: {exc}\n")
    print(f"Execuções completas: {complete}. Relatório: {output / 'validation_report.md'}")
    if accepted and args.plots:
        print(f"Figuras: {figure_directory(args.input_dir)}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
