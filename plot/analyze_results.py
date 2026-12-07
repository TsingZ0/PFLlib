"""Analisa CSVs existentes. Não importa a CLI de treino nem executa experimentos."""

import argparse
import json
from pathlib import Path
import re
import sys

import h5py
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


# ============================================================================
# PERSONALIZAÇÃO DOS GRÁFICOS — edite este bloco para mudar textos e aparência.
# Os CSVs usam 0–1; todos os valores exibidos nos gráficos estão em porcentagem.
# ============================================================================
# LABELS: nomes exibidos nos títulos, legendas e categorias.
LABELS = {"Cifar10_iid": "IID", "Cifar10_dir05": "Dirichlet α=0.5", "Cifar10_dir01": "Dirichlet α=0.1"}
METRIC_LABELS = {"mta": "MTA (%)", "asr": "ASR (%)"}
DEFENSE_LABELS = dict(zip(DEFENSES, ("FedAvg", "Mediana", "Trimmed Mean", "Multi-Krum", "Weak DP")))
ATTACK_LABELS = dict(zip(ATTACKS, ("Sem ataque", "Simple", "Scaled", "DBA")))
# EIXO X: textos por tipo de gráfico.
X_LABELS = {"curves": "Rodada", "bars": "Defesa", "heatmaps": "Defesa",
            "tradeoff": "ASR médio (%) — menor é melhor"}
# EIXO Y: curvas/barras usam METRIC_LABELS; os demais usam estes textos.
Y_LABELS = {"heatmaps": "Ataque", "tradeoff": "MTA médio (%) — maior é melhor"}
# LIMITES DOS EIXOS: None usa o intervalo de rodadas registrado no manifesto.
CURVE_X_LIMITS = None
METRIC_Y_LIMITS = (0, 100)
BAR_Y_LIMITS = (0, 105)
TRADEOFF_LIMITS = (-3, 103)
# TÍTULOS: campos entre chaves são preenchidos automaticamente.
TITLES = {
    "curves": "{dataset} · {attack} · {defense} · {metric}{partial}",
    "bars": "{dataset} · {attack} · {metric} · rodadas {window} (DP temporal)",
    "heatmaps": "{dataset} · {metric} · rodadas {window} · — = sem resultado",
    "tradeoff": "{dataset} · compromisso MTA × ASR · rodadas {window}",
}
# FONTES, DIMENSÕES E EXPORTAÇÃO.
LABEL_FONT_SIZE = 12
LABEL_FONT_WEIGHT = "bold"
TITLE_FONT_SIZE = 13
TICK_FONT_SIZE = 10
LEGEND_FONT_SIZE = 10
FIGURE_SIZE = (8, 5)
FIGURE_DPI = 300
FIGURE_FORMATS = ("png", "pdf")
COLORS = dict(zip(DEFENSES, ("#2166ac", "#d6604d", "#4d9221", "#762a83", "#e08214")))
# FIM DA PERSONALIZAÇÃO
# ============================================================================
PATTERN = re.compile(r"exp_(Cifar10_iid|Cifar10_dir05|Cifar10_dir01)_(none|simple|scaled|dba)_(fedavg|median|trimmed_mean|multikrum|weak_dp)\.csv$")


def style_axes(ax, xlabel, ylabel, title):
    """Aplica as configurações centralizadas acima a cada imagem."""
    ax.set_xlabel(xlabel, fontsize=LABEL_FONT_SIZE, fontweight=LABEL_FONT_WEIGHT)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONT_SIZE, fontweight=LABEL_FONT_WEIGHT)
    ax.set_title(title, fontsize=TITLE_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)


def read_metrics(path, rounds):
    match = PATTERN.fullmatch(path.name)
    if not match:
        raise ValueError("Nome fora do padrão dataset/ataque/defesa.")
    frame = pd.read_csv(path)
    if not {"round", "mta", "asr"}.issubset(frame.columns) or frame.empty:
        raise ValueError("CSV vazio ou sem as colunas round,mta,asr.")
    frame = frame[["round", "mta", "asr"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Métricas ou rodadas não finitas (incluindo ASR indefinido).")
    round_ids = frame["round"]
    if (round_ids != round_ids.astype(int)).any() or round_ids.duplicated().any() or not round_ids.between(0, rounds).all():
        raise ValueError(f"As rodadas devem ser inteiras, únicas e estar entre 0 e {rounds}.")
    if not frame[["mta", "asr"]].ge(0).all().all() or not frame[["mta", "asr"]].le(1).all().all():
        raise ValueError("MTA e ASR devem estar na escala 0–1.")
    frame["round"] = round_ids.astype(int)
    return match.groups(), frame.sort_values("round").reset_index(drop=True)


def summarize(frames, rounds, last_n=10):
    """Resumo temporal da janela solicitada, sem interpolar dados ausentes."""
    rows = []
    first = max(1, rounds - last_n + 1)
    for (dataset, attack, defense), frame in frames.items():
        tail = frame[frame["round"].between(first, rounds)]
        if set(tail["round"]) != set(range(first, rounds + 1)):
            continue
        row = dict(dataset=dataset, attack=attack, defense=defense, rounds=len(tail))
        for metric in ("mta", "asr"):
            row[f"{metric}_mean"] = float(tail[metric].mean() * 100)
            row[f"{metric}_std"] = float(tail[metric].std(ddof=1) * 100)
        rows.append(row)
    summary = pd.DataFrame(rows, columns=["dataset", "attack", "defense", "rounds", "mta_mean", "mta_std", "asr_mean", "asr_std"])
    summary.attrs["window"] = f"{first}–{rounds}"
    return summary


def write_tables(summary, output):
    summary.to_csv(output / "summary_table.csv", index=False)
    window = summary.attrs["window"]
    note = f"Média ± desvio padrão amostral entre as rodadas {window}, em %. Não é desvio entre sementes nem intervalo de confiança."
    md = [f"# Resumo das rodadas {window}", "", note, "",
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
    for extension in FIGURE_FORMATS:
        fig.savefig(directory / f"{name}.{extension}", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_curves(frames, directory, attack_window=None, *, rounds):
    # Uma simulação = dataset + ataque + defesa. Cada métrica tem seu arquivo.
    for (dataset, attack, defense), frame in frames.items():
        partial = set(frame["round"]) != set(range(rounds + 1))
        for metric in ("mta", "asr"):
            fig, ax = plt.subplots(figsize=FIGURE_SIZE)
            ax.plot(frame["round"], frame[metric] * 100, label=DEFENSE_LABELS[defense], color=COLORS[defense])
            title = TITLES["curves"].format(dataset=LABELS[dataset], attack=ATTACK_LABELS[attack],
                                           defense=DEFENSE_LABELS[defense], metric=METRIC_LABELS[metric],
                                           partial=" · curva parcial" if partial else "")
            style_axes(ax, X_LABELS["curves"], METRIC_LABELS[metric], title)
            ax.set(ylim=METRIC_Y_LIMITS, xlim=CURVE_X_LIMITS or (0, rounds))
            ax.grid(alpha=0.25)
            if attack_window is not None and attack != "none":
                # Avalia antes do treino: o ataque da rodada r afeta a avaliação r+1.
                start, end = attack_window
                if start + 1 <= rounds:
                    ax.axvspan(start + 1, min(end + 1, rounds), color="gray", alpha=0.12)
            ax.legend(fontsize=LEGEND_FONT_SIZE)
            fig.tight_layout()
            save_figure(fig, directory, f"curves_{dataset}_{attack}_{defense}_{metric}")


def plot_bars(summary, directory):
    for (dataset, attack), group in summary.groupby(["dataset", "attack"], sort=False):
        for metric in ("mta", "asr"):
            fig, ax = plt.subplots(figsize=FIGURE_SIZE)
            ax.bar([DEFENSE_LABELS[d] for d in group["defense"]], group[f"{metric}_mean"], yerr=group[f"{metric}_std"],
                   color=[COLORS[d] for d in group["defense"]], capsize=4)
            title = TITLES["bars"].format(dataset=LABELS[dataset], attack=ATTACK_LABELS[attack],
                                        metric=METRIC_LABELS[metric], window=summary.attrs["window"])
            style_axes(ax, X_LABELS["bars"], METRIC_LABELS[metric], title)
            ax.set_ylim(BAR_Y_LIMITS)
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()
            save_figure(fig, directory, f"bars_{dataset}_{attack}_{metric}")


def plot_heatmaps(summary, directory):
    for dataset in DATASETS:
        group = summary[summary["dataset"] == dataset]
        if group.empty:
            continue
        for metric in ("mta", "asr"):
            fig, ax = plt.subplots(figsize=FIGURE_SIZE)
            matrix = group.pivot(index="attack", columns="defense", values=f"{metric}_mean").reindex(index=ATTACKS, columns=DEFENSES)
            image = ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), vmin=0, vmax=100, cmap="viridis")
            ax.set_facecolor("#eeeeee")
            ax.set_xticks(range(5), [DEFENSE_LABELS[d] for d in DEFENSES], rotation=25, ha="right")
            ax.set_yticks(range(4), [ATTACK_LABELS[a] for a in ATTACKS])
            title = TITLES["heatmaps"].format(dataset=LABELS[dataset], metric=METRIC_LABELS[metric], window=summary.attrs["window"])
            style_axes(ax, X_LABELS["heatmaps"], Y_LABELS["heatmaps"], title)
            for i in range(4):
                for j in range(5):
                    value = matrix.iloc[i, j]
                    ax.text(j, i, "—" if pd.isna(value) else f"{value:.1f}", ha="center", va="center",
                            color="black" if pd.isna(value) or value > 50 else "white", fontsize=8)
            colorbar = fig.colorbar(image, ax=ax)
            colorbar.set_label(METRIC_LABELS[metric], fontsize=LABEL_FONT_SIZE, fontweight=LABEL_FONT_WEIGHT)
            fig.tight_layout()
            save_figure(fig, directory, f"heatmap_{dataset}_{metric}")


def plot_tradeoff(summary, directory):
    markers = dict(zip(ATTACKS, ("o", "s", "^", "D")))
    for dataset in DATASETS:
        group = summary[summary["dataset"] == dataset]
        if group.empty:
            continue
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
        for row in group.itertuples():
            ax.scatter(row.asr_mean, row.mta_mean, color=COLORS[row.defense], marker=markers[row.attack], s=55)
            ax.annotate(f"{ATTACK_LABELS[row.attack]}/{DEFENSE_LABELS[row.defense]}", (row.asr_mean, row.mta_mean), xytext=(4, 4), textcoords="offset points", fontsize=6)
        title = TITLES["tradeoff"].format(dataset=LABELS[dataset], window=summary.attrs["window"])
        style_axes(ax, X_LABELS["tradeoff"], Y_LABELS["tradeoff"], title)
        ax.set(xlim=TRADEOFF_LIMITS, ylim=TRADEOFF_LIMITS)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        save_figure(fig, directory, f"tradeoff_{dataset}")


def hdf5_rounds(files):
    """Lê o orçamento explícito e a última avaliação de HDF5s legados.

    No legado, cruza o histórico com os IDs do CSV, sem assumir que cada
    avaliação corresponde a uma rodada. O manifesto tem precedência sobre
    essa inferência, pois pode registrar um orçamento maior que o concluído.
    """
    explicit, observed = set(), set()
    for directory in sorted({path.parent for path in files}):
        csvs = list(directory.glob("exp_*.csv"))
        for path in sorted(directory.glob("*.h5")):
            with h5py.File(path, "r") as data:
                if "global_rounds" in data.attrs:
                    explicit.add(int(data.attrs["global_rounds"]))
                elif "rs_test_acc" in data and len(csvs) == 1:
                    round_ids = pd.read_csv(csvs[0], usecols=["round"])["round"].to_numpy()
                    # Um CSV parcial não pode se passar pelo histórico final.
                    if (len(round_ids) == len(data["rs_test_acc"]) and len(round_ids) >= 2
                            and np.isfinite(round_ids).all() and (round_ids == round_ids.astype(int)).all()
                            and round_ids[0] == 0 and np.all(np.diff(round_ids) > 0)):
                        observed.add(int(round_ids[-1]))
    return explicit, observed


def planned_rounds(manifest, override=None, files=()):
    """Prioridade: CLI, orçamento HDF5, manifesto/comando, histórico HDF5 legado."""
    explicit, observed = (set(), set()) if override is not None else hdf5_rounds(files)
    if override is not None:
        value = override
    elif explicit:
        if len(explicit) > 1:
            raise ValueError("HDF5s com rodadas diferentes; analise cada simulação separadamente.")
        value = explicit.pop()
    elif manifest is not None and "global_rounds" in manifest:
        value = manifest["global_rounds"]
    else:
        recorded = set()
        for entry in (manifest or {}).get("experiments", []):
            command = entry.get("command", [])
            for flag in ("-gr", "--global_rounds"):
                if flag in command:
                    recorded.add(int(command[command.index(flag) + 1]))
        if len(recorded) > 1:
            raise ValueError("Protocolos com rodadas diferentes; analise cada simulação separadamente.")
        if not recorded:
            recorded = observed
        if len(recorded) > 1:
            raise ValueError("Históricos HDF5 com rodadas diferentes; analise cada simulação separadamente.")
        if not recorded:
            raise ValueError("Rodadas ausentes no HDF5 e no manifesto. Informe --rounds com o total do experimento.")
        value = recorded.pop()
    if isinstance(value, bool) or int(value) != value or value < 2:
        raise ValueError("O número de rodadas deve ser inteiro e pelo menos 2.")
    return int(value)


def analyze(input_dir, output, plots, include_partial=False, rounds=None, last_n=10):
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
    rounds = planned_rounds(manifest, rounds, files)
    if last_n < 2:
        raise ValueError("--last-n deve ser pelo menos 2 para calcular o desvio padrão amostral.")
    expected_rounds = set(range(rounds + 1))
    expected = experiment_matrix() if manifest is None or "planned_experiments" not in manifest else [
        (e["dataset"], e["attack"], e["defense"]) for e in manifest["planned_experiments"]
    ]
    for path in files:
        try:
            key, frame = read_metrics(path, rounds)
            if manifest is not None:
                if key not in expected:
                    raise ValueError("Combinação fora da seleção registrada no manifesto.")
                entries = [e for e in manifest["experiments"] if (e["dataset"], e["attack"], e["defense"]) == key]
                if len(entries) != 1 or entries[0]["status"] != "complete":
                    raise ValueError("Execução não concluída no manifesto.")
            if set(frame["round"]) != expected_rounds:
                issues.append(f"{path.name}: execução parcial; excluída da tabela final.")
                if include_partial:
                    frames[key] = frame
            else:
                frames[key] = frame
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            issues.append(f"{path.name}: rejeitado — {exc}")
    complete = {key: frame for key, frame in frames.items() if set(frame["round"]) == expected_rounds}
    output.mkdir(parents=True, exist_ok=True)
    missing = [key for key in expected if key not in complete]
    report = ["# Qualidade dos resultados", "", f"Origem: {source.resolve()}",
              f"CSVs encontrados: {len(files)}; completos e válidos: {len(complete)}/{len(expected)}.",
              "", "## Problemas", ""] + (issues or ["Nenhum problema de formato encontrado."])
    report += ["", "## Combinações sem resultado completo", ""] + [" / ".join(key) for key in missing]
    report += ["", f"Protocolo: avaliações de 0 a {rounds}. O DP da tabela mede variação temporal nas rodadas {max(1, rounds - last_n + 1)}–{rounds}, não incerteza entre sementes.",
               f"Janela solicitada: últimas {last_n} rodadas, limitada às rodadas de treino disponíveis (sem a avaliação inicial 0).",
               "O total vem de --rounds, do atributo global_rounds do HDF5 ou do manifesto/comando registrado. No HDF5 legado sem orçamento, cruza o histórico com os IDs do CSV; nesse caso --rounds permite informar o orçamento original se houve parada antecipada.",
               "A janela de ataque não é inferida do CSV."]
    (output / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    summary = summarize(complete, rounds, last_n)
    if not summary.empty:
        write_tables(summary, output)
    directory = figure_directory(input_dir)
    if plots and frames:
        directory.mkdir(parents=True, exist_ok=True)
    window = None if manifest is None or "attack_start_round" not in manifest else (manifest["attack_start_round"], manifest["attack_end_round"])
    if "curves" in plots:
        plot_curves(frames, directory, window, rounds=rounds)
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
    parser.add_argument("--rounds", type=int, help="Sobrescreve o total de rodadas; se omitido, lê HDF5 ou manifesto/comando. Obrigatório quando não for possível identificar o total.")
    parser.add_argument("--last-n", type=int, default=10, help="Quantidade de rodadas finais no resumo (padrão: 10; mínimo: 2). Limitada às rodadas de treino disponíveis.")
    args = parser.parse_args(argv)
    output = args.output_dir or args.input_dir / "summary"
    try:
        complete, accepted = analyze(args.input_dir, output, args.plots, args.include_partial_curves, args.rounds, args.last_n)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Erro de análise: {exc}\n")
    print(f"Execuções completas: {complete}. Relatório: {output / 'validation_report.md'}")
    if accepted and args.plots:
        print(f"Figuras: {figure_directory(args.input_dir)}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
