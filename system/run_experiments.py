"""Planeja a matriz da Fase 6; só inicia treino com --execute --sanity-checked."""

# GUIA DE EXECUÇÃO
# ===============
# Execute os exemplos abaixo a partir de Defense_simulator_FL/system/.
# No PowerShell, use o Python da .venv sem precisar ativar o ambiente:
#   & ..\.venv\Scripts\python.exe run_experiments.py --help
# No Linux/Bash, use ../.venv/bin/python ou seu Python com as dependências.
# As interfaces run_experiments.ps1 e run_experiments.sh aceitam as mesmas opções.
#
# 1. CONFERIR SEM TREINAR (padrão)
#   & ..\.venv\Scripts\python.exe run_experiments.py --dry-run
# Mesmo sem argumentos, o script apenas lista os comandos: não inicia main.py,
# não cria pastas de resultados e não executa treino. A matriz padrão contém
# 51 combinações sequenciais: 3 partições x (3 ataques x 5 defesas + 2 baselines).
#
# 2. ESCOLHER AS COMBINAÇÕES
# --part: all (padrão), iid, 0.5 ou 0.1. Use 0.5/0.1, não .5/.1.
# --atk:  all (padrão), none, simple, scaled ou dba.
# --def:  all (padrão), fedavg, median, trimmed_mean, multikrum ou weak_dp.
# Os filtros são independentes e podem ser combinados:
#   & ..\.venv\Scripts\python.exe run_experiments.py --part iid --dry-run
#   & ..\.venv\Scripts\python.exe run_experiments.py --part 0.5 --atk scaled --def median --dry-run
# O primeiro exemplo lista 17 combinações; o segundo, uma única combinação.
# Com --def all, none usa apenas fedavg e weak_dp. Uma defesa explícita é
# respeitada também para none (ex.: --atk none --def median).
#
# 3. INICIAR TREINOS SOMENTE APÓS CONCLUIR A FASE 5
# --execute inicia a execução real; --sanity-checked declara que você concluiu
# os dois testes de sanidade de 3 rodadas e o critério de ASR do AGENTS_PLAN.md.
# Essa declaração não verifica automaticamente os resultados da Fase 5.
#   & ..\.venv\Scripts\python.exe run_experiments.py --part 0.5 --atk scaled --def median --execute --sanity-checked --device cpu
# Para executar a matriz completa, remova --part, --atk e --def do exemplo.
# --device: cpu (padrão) ou cuda. CUDA indisponível interrompe o executor antes
# do treino, sem fallback silencioso. DirectML não está implementado.
# --seed: 42 por padrão; altera o treino, sem recriar as partições existentes.
# --attack-start-round e --attack-end-round: 0 e 50 por padrão, inclusivos.
# Ex.: --attack-end-round 25 permite estudar persistência após cessar o ataque.
# Mantenha janela e hiperparâmetros iguais ao comparar ataques/defesas.
#
# 4. PROTOCOLO FIXO
# 50 rodadas nominais; 20 clientes; participação 1.0; 2 épocas locais; taxa de
# aprendizado 0.01; lote 32; CNN/FedAvg; avaliação a cada rodada; uma execução.
# Proporção maliciosa 0.4; envenenamento 0.5; alvo 0; escala 5.0; trim_k=2;
# clip_norm=2.0; noise_std=0.01. Para alterar esses valores fixos, veja build_command.
# O laço nativo avalia antes do treino, de 0 a 50 inclusive: a linha r representa
# o modelo após r agregações. A atualização após a última avaliação não está no CSV.
#
# 5. RESULTADOS E CONTROLE
# Cada combinação cria results/sim_<dataUTC>_<dataset>_<ataque>_<defesa>_seed<N>/
# com manifest.json, train.log, exp_<combinação>.csv, metrics.h5 e FedAvg_server.pt.
# O manifesto guarda comando/configuração, estado, código de saída, duração e
# artefatos. results/matrix_<dataUTC>/manifest.json indexa todas as simulações.
# A data inclui microssegundos. Repetir uma combinação cria novas pastas.
# A saída do treino fica em train.log; o terminal informa progresso e caminhos.
# O executor para na primeira falha; preserva log, metadados e CSV parcial produzido.
# Não há retomada automática. CSV/HDF5/modelo são copiados dos caminhos nativos ao
# terminar cada simulação; previous/ preserva arquivos nativos anteriores.
# Não execute matrizes ou outros treinos simultâneos neste checkout, pois esses
# caminhos nativos são compartilhados durante o treino.
#
# 6. ANALISAR SEM TREINAR
# Substitua matrix_EXEMPLO pelo nome real informado pelo executor:
#   & ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO
# Pode indicar uma pasta sim_... para análise individual. O formato antigo com
# csv/ também é aceito. O índice usa apenas as combinações selecionadas.
# Tabelas .md/.tex/.csv e validation_report.md ficam em <origem>/summary/.
# --output-dir personaliza essas tabelas/relatório, não o destino das figuras.
# Todos os gráficos ficam em plot/generated/<nome-da-pasta-de-origem>/, em PNG
# 300 dpi e PDF. Reanalisar a mesma origem atualiza figuras de mesmo nome.
# --plots aceita curves, bars, heatmaps e tradeoff, separados por espaços:
#   & ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO --plots curves heatmaps
# curves: evolução de MTA/ASR por rodada; bars: médias finais e desvio temporal;
# heatmaps: ataque x defesa; tradeoff: ASR no eixo X e MTA no Y (preferível alto
# e à esquerda). Com manifesto, a faixa do ataque considera seu efeito em r+1.
# Só execuções completas e válidas (0 a 50) entram nas tabelas de 41 a 50.
# --include-partial-curves permite curvas parciais, sem incluí-las na tabela.
# O desvio é amostral entre as dez rodadas finais, não entre sementes nem IC.
# MTA/ASR no CSV usam 0–1; figuras/tabelas usam %. Não há agregação automática
# entre matrizes/sementes. Dados ausentes não viram zero. Tempo por rodada,
# memória e acurácia por cliente/classe exigem instrumentação adicional; o
# manifesto registra apenas duração total por combinação.
# Dependências da análise, se necessário:
#   & ..\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Cifar10_iid", "Cifar10_dir05", "Cifar10_dir01")
PARTITIONS = dict(zip(("iid", "0.5", "0.1"), DATASETS))
ATTACKS = ("none", "simple", "scaled", "dba")
DEFENSES = ("fedavg", "median", "trimmed_mean", "multikrum", "weak_dp")


def experiment_matrix(part="all", attack="all", defense="all"):
    """Filtra a matriz; uma defesa explícita também permite baseline com ela."""
    if part not in ("all", *PARTITIONS) or attack not in ("all", *ATTACKS) or defense not in ("all", *DEFENSES):
        raise ValueError("Filtro de partição, ataque ou defesa inválido.")
    datasets = DATASETS if part == "all" else (PARTITIONS[part],)
    attacks = ATTACKS if attack == "all" else (attack,)
    defenses = DEFENSES if defense == "all" else (defense,)
    return [(d, a, f) for d in datasets for a in attacks for f in defenses
            if a != "none" or defense != "all" or f in ("fedavg", "weak_dp")]


def selected_matrix(args):
    return experiment_matrix(getattr(args, "part", "all"), getattr(args, "attack", "all"), getattr(args, "defense", "all"))


def build_command(dataset, attack, defense, args, goal="matrix"):
    return [
        sys.executable, "-u", "main.py", "-data", dataset, "-atk", attack,
        "-def", defense, "-gr", "50", "-nc", "20", "-jr", "1.0",
        "-ls", "2", "-lr", "0.01", "-lbs", "32", "-m", "CNN",
        "-algo", "FedAvg", "-dev", args.device, "--seed", str(args.seed),
        "-eg", "1", "-t", "1", "-go", goal,
        "-mr", "0.4", "-pr", "0.5", "-tl", "0", "-sf", "5.0",
        "--attack_start_round", str(args.attack_start_round),
        "--attack_end_round", str(args.attack_end_round),
        "-trim", "2", "-clip", "2.0", "-sigma", "0.01",
    ]


def preflight(args):
    for dataset in dict.fromkeys(d for d, _, _ in selected_matrix(args)):
        directory = ROOT / "dataset" / dataset
        if not (directory / "config.json").is_file() or any(
            not (directory / split / f"{i}.npz").is_file()
            for split in ("train", "test") for i in range(20)
        ):
            raise ValueError(f"Partição incompleta: {dataset}")
        config = json.loads((directory / "config.json").read_text())
        if config["num_clients"] != 20:
            raise ValueError(f"A partição {dataset} não possui 20 clientes.")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA indisponível. Selecione --device cpu; não haverá fallback silencioso.")


def execute_matrix(args):
    matrix = selected_matrix(args)
    preflight(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results" / f"matrix_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "layout_version": 2, "created_utc": stamp, "seed": args.seed, "device": args.device,
        "sanity_confirmed_by_operator": True,
        "filters": {"part": getattr(args, "part", "all"), "attack": getattr(args, "attack", "all"), "defense": getattr(args, "defense", "all")},
        "planned_experiments": [dict(dataset=d, attack=a, defense=f) for d, a, f in matrix],
        "attack_start_round": args.attack_start_round,
        "attack_end_round": args.attack_end_round, "experiments": [],
    }
    manifest_path = output / "manifest.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save_manifest()
    print(f"Resultados e logs: {output}", flush=True)
    for number, (dataset, attack, defense) in enumerate(matrix, 1):
        slug = f"{dataset}_{attack}_{defense}"
        simulation = ROOT / "results" / f"sim_{stamp}_{slug}_seed{args.seed}"
        simulation.mkdir(exist_ok=False)
        goal = f"matrix_{stamp}_{attack}_{defense}"
        command = build_command(dataset, attack, defense, args, goal)
        live_csv = ROOT / "results" / f"exp_{slug}.csv"
        previous_csv_state = (live_csv.stat().st_mtime_ns, live_csv.stat().st_size) if live_csv.is_file() else None
        checkpoint = ROOT / "system" / "models" / dataset / "FedAvg_server.pt"
        hdf5 = ROOT / "results" / f"{dataset}_FedAvg_{goal}_0.h5"
        for source in (live_csv, checkpoint, hdf5):
            if source.is_file():
                (simulation / "previous").mkdir(exist_ok=True)
                shutil.copy2(source, simulation / "previous" / source.name)
        entry = {"dataset": dataset, "attack": attack, "defense": defense,
                 "command": command, "status": "running", "directory": f"../{simulation.name}"}
        manifest["experiments"].append(entry)

        def save_simulation_manifest():
            metadata = {key: value for key, value in manifest.items() if key not in ("experiments", "planned_experiments")}
            metadata["planned_experiments"] = [dict(dataset=dataset, attack=attack, defense=defense)]
            metadata["experiments"] = [{key: value for key, value in entry.items() if key != "directory"}]
            metadata["matrix_manifest"] = f"../{output.name}/manifest.json"
            (simulation / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        save_manifest()
        save_simulation_manifest()
        print(f"[{number}/{len(matrix)}] {slug}", flush=True)
        print(f"Pasta da simulação: {simulation}", flush=True)
        started = datetime.now(timezone.utc)
        interrupted = False
        try:
            with (simulation / "train.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT / "system", stdout=log, stderr=subprocess.STDOUT)
            code = completed.returncode
        except KeyboardInterrupt:
            code, interrupted = 130, True
        except OSError as exc:
            entry["error"] = str(exc)
            code = 1
        entry.update(exit_code=code, seconds=(datetime.now(timezone.utc) - started).total_seconds(),
                     status="complete" if code == 0 else "failed")
        # Não arquiva como novo um CSV antigo caso a CLI tenha falhado antes de abri-lo.
        if live_csv.is_file():
            current_csv_state = (live_csv.stat().st_mtime_ns, live_csv.stat().st_size)
            if code == 0 or current_csv_state != previous_csv_state:
                shutil.copy2(live_csv, simulation / live_csv.name)
        if code == 0:
            if hdf5.is_file():
                shutil.copy2(hdf5, simulation / "metrics.h5")
            if checkpoint.is_file():
                shutil.copy2(checkpoint, simulation / checkpoint.name)
        entry["artifacts"] = [path.name for path in sorted(simulation.iterdir()) if path.is_file() and path.name != "manifest.json"]
        save_manifest()
        save_simulation_manifest()
        if code:
            print(f"{'Interrompido' if interrupted else 'Falha'} em {slug}. Consulte o log; a matriz foi parada.", file=sys.stderr)
            return code
    print(f"Matriz concluída. Analise com: \"{sys.executable}\" \"{ROOT / 'plot' / 'analyze_results.py'}\" --input-dir \"{output}\"")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Executa somente as combinações selecionadas; ausente = apenas lista comandos.")
    mode.add_argument("--dry-run", action="store_true", help="Lista comandos sem treino nem gravação (padrão).")
    parser.add_argument("--sanity-checked", action="store_true", help="Declara que o operador concluiu a Fase 5; obrigatório para executar.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--part", choices=("all", *PARTITIONS), default="all", help="Partição: iid, 0.5 ou 0.1; padrão: all (todas).")
    parser.add_argument("--atk", dest="attack", choices=("all", *ATTACKS), default="all", help="Seleciona um ataque; padrão: all (todos). none é a baseline sem ataque.")
    parser.add_argument("--def", dest="defense", choices=("all", *DEFENSES), default="all", help="Seleciona uma defesa; padrão: all (todas).")
    parser.add_argument("--attack-start-round", type=int, default=0)
    parser.add_argument("--attack-end-round", type=int, default=50)
    args = parser.parse_args(argv)
    if not 0 <= args.attack_start_round <= args.attack_end_round <= 50:
        parser.error("A janela de ataque deve satisfazer 0 <= início <= fim <= 50.")
    if not args.execute:
        matrix = selected_matrix(args)
        noun = "combinação" if len(matrix) == 1 else "combinações"
        print(f"PRÉVIA: {len(matrix)} {noun}; nenhum treino será iniciado.")
        for combination in matrix:
            print(shlex.join(build_command(*combination, args)))
        return 0
    if not args.sanity_checked:
        parser.error("Conclua a Fase 5 e informe --sanity-checked antes de executar a matriz.")
    try:
        return execute_matrix(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
