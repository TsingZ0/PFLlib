#!/usr/bin/env bash
# GUIA DE EXECUÇÃO — BASH
# Execute em Defense_simulator_FL/system/ (Linux ou Git Bash no Windows).
# Pré-requisitos: partições geradas e Python com as dependências do simulador.
# O wrapper busca .venv/bin/python, depois .venv/Scripts/python.exe; na ausência,
# usa python do PATH. PYTHON_BIN permite indicar explicitamente outro executável.
#
# 1. Prévia, sem treino nem gravação (somente com --dry-run):
#   bash run_experiments.sh --dry-run
#   bash run_experiments.sh --part iid --atk scaled --dry-run
#   bash run_experiments.sh --part 0.5 --atk scaled --def median --dry-run
#
# 2. Filtros combináveis; todos têm padrão all:
#   --part all|iid|0.5|0.1  (não aceita .5/.1)
#   --atk  all|none|simple|scaled|dba
#   --def  all|fedavg|median|trimmed_mean|multikrum|weak_dp
# Sem filtros: 51 combinações. Só --part iid: 17. Os três filtros: uma.
# Com --def all, none usa apenas fedavg/weak_dp; defesa explícita é respeitada.
#
# 3. Execução REAL: somente depois dos dois testes de sanidade da Fase 5.
# Sem --dry-run, os treinos são iniciados por padrão. --execute é opcional.
# --sanity-checked apenas registra sua declaração de conclusão; é opcional.
#   bash run_experiments.sh --part 0.5 --atk scaled --def median --device cpu
# Remova os três filtros para executar a matriz completa.
# Opções adicionais: --device cpu|cuda (padrão cpu), --seed 42,
# --attack-start-round 0 e --attack-end-round 50. CUDA exige PyTorch compatível;
# não há fallback silencioso nem suporte DirectML. A seed não recria partições.
# Protocolo atual: 20 rodadas, 10 clientes, participação 1.0, 2 épocas locais, lr 0.01,
# lote 32, CNN/FedAvg. Os demais parâmetros estão comentados em run_experiments.py.
#
# 4. Cada simulação fica em results/sim_<dataUTC>_<combinação>_seed<N>/, com CSV,
# train.log, <dataset>_FedAvg_matrix_0.h5, FedAvg_server.pt e manifest.json.
# Arquivos auxiliares ficam em items/. O índice do conjunto
# fica em results/matrix_<dataUTC>/manifest.json. Repetições criam novas pastas.
# O terminal informa os caminhos; a saída detalhada do treino vai para train.log.
# Falhas param a sequência e preservam arquivos disponíveis. Não há retomada.
# O treino grava diretamente na pasta individual, sem arquivos soltos em results/.
# main.py também cria sua pasta sim_...; os resultados antigos são preservados.
#
# 5. Análise separada, sem treino; substitua matrix_EXEMPLO pelo nome real:
#   python ../plot/analyze_results.py --input-dir ../results/matrix_EXEMPLO
# Use o mesmo Python configurado do treino (no Linux, ../.venv/bin/python;
# no Git Bash/Windows, ../.venv/Scripts/python.exe). Também aceita pasta sim_...
# individual. --plots curves bars heatmaps tradeoff seleciona as figuras.
# PNG 300 dpi/PDF ficam sempre em plot/generated/<origem>/; tabelas e relatório
# ficam em <origem>/summary/. Só execuções completas entram no resumo da janela
# final (--last-n, padrão 10). O total é lido do HDF5 ou manifesto/comando;
# HDF5 legado é cruzado com o CSV. --rounds sobrescreve o total. Sem informações
# suficientes, informe --rounds; não há total fixo na análise. MTA/ASR têm imagens separadas,
# com curvas por dataset/ataque/defesa. Personalize textos/eixos/fontes no bloco
# PERSONALIZAÇÃO de analyze_results.py.
# O desvio padrão é entre rodadas, não entre sementes. Curvas parciais exigem
# --include-partial-curves e não entram na tabela final. Mais detalhes de métricas,
# parâmetros e dependências estão no guia comentado de run_experiments.py.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin="$PYTHON_BIN"
elif [[ -x "$script_dir/../.venv/bin/python" ]]; then
  python_bin="$script_dir/../.venv/bin/python"
elif [[ -f "$script_dir/../.venv/Scripts/python.exe" ]]; then
  python_bin="$script_dir/../.venv/Scripts/python.exe"
else
  python_bin="python"
fi
exec "$python_bin" "$script_dir/run_experiments.py" "$@"
