# GUIA DE EXECUÇÃO — POWERSHELL
# Execute em Defense_simulator_FL/system/. Requer a .venv local e as partições.
# Se scripts forem bloqueados pela política do Windows, use Python diretamente:
#   & ..\.venv\Scripts\python.exe run_experiments.py --dry-run
# Não é necessário alterar a política do sistema.
#
# 1. Prévia, sem treino nem gravação (também é o padrão sem argumentos):
#   .\run_experiments.ps1 --dry-run
#   .\run_experiments.ps1 --part iid --atk scaled --dry-run
#   .\run_experiments.ps1 --part 0.5 --atk scaled --def median --dry-run
#
# 2. Filtros combináveis; todos têm padrão all:
#   --part all|iid|0.5|0.1  (não aceita .5/.1)
#   --atk  all|none|simple|scaled|dba
#   --def  all|fedavg|median|trimmed_mean|multikrum|weak_dp
# Sem filtros: 51 combinações. Só --part iid: 17. Os três filtros: uma.
# Com --def all, none usa apenas fedavg/weak_dp; defesa explícita é respeitada.
#
# 3. Execução REAL: somente depois dos dois testes de sanidade da Fase 5.
# --sanity-checked é sua declaração de conclusão, não uma verificação automática.
#   .\run_experiments.ps1 --part 0.5 --atk scaled --def median --execute --sanity-checked --device cpu
# Remova os três filtros para executar a matriz completa.
# Opções adicionais: --device cpu|cuda (padrão cpu), --seed 42,
# --attack-start-round 0 e --attack-end-round 50. CUDA exige PyTorch compatível;
# não há fallback silencioso nem suporte DirectML. A seed não recria partições.
# Protocolo: 50 rodadas, 20 clientes, participação 1.0, 2 épocas locais, lr 0.01,
# lote 32, CNN/FedAvg. Os demais parâmetros estão comentados em run_experiments.py.
#
# 4. Cada simulação fica em results/sim_<dataUTC>_<combinação>_seed<N>/, com CSV,
# train.log, metrics.h5, FedAvg_server.pt e manifest.json. O índice do conjunto
# fica em results/matrix_<dataUTC>/manifest.json. Repetições criam novas pastas.
# O terminal informa os caminhos; a saída detalhada do treino vai para train.log.
# Falhas param a sequência e preservam arquivos disponíveis. Não há retomada.
# Arquivos são copiados dos caminhos nativos ao terminar; previous/ guarda backups.
# Não execute treinos simultâneos neste checkout: os caminhos nativos são compartilhados.
#
# 5. Análise separada, sem treino; substitua matrix_EXEMPLO pelo nome real:
#   & ..\.venv\Scripts\python.exe ..\plot\analyze_results.py --input-dir ..\results\matrix_EXEMPLO
# Também aceita pasta sim_... individual. --plots curves bars heatmaps tradeoff
# seleciona as figuras. PNG 300 dpi/PDF ficam sempre em plot/generated/<origem>/;
# tabelas e relatório ficam em <origem>/summary/. Só execuções completas entram
# no resumo de 41–50. O desvio padrão é entre rodadas, não entre sementes.
# Curvas parciais exigem --include-partial-curves e não entram na tabela final.
# Mais detalhes estão no guia comentado de run_experiments.py.
$ErrorActionPreference = 'Stop'
$pythonBin = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonBin)) {
    throw 'Ambiente .venv não encontrado. Execute run_experiments.py com seu Python configurado.'
}
& $pythonBin (Join-Path $PSScriptRoot 'run_experiments.py') @args
exit $LASTEXITCODE
