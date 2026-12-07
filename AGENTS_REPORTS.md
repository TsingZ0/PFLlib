# Relatórios de execução — Fase 3 em diante

Referência: [AGENTS_PLAN.md](AGENTS_PLAN.md). Os registros abaixo explicam
a entrega, suas decisões e o que foi realmente validado.

## 2026-12-06 — Fase 3.1: ataques backdoor

**Status: concluída e validada isoladamente em CPU.**

### O que foi feito

Criado o pacote `system/attacks/`: `backdoor.py` implementa os ataques;
`__init__.py` expõe a fábrica e os utilitários; `test_backdoor.py` testa o módulo.

| Ataque | Funcionamento |
| --- | --- |
| `simple` | Insere o gatilho 4 × 4 e troca os rótulos das amostras escolhidas pelo alvo. |
| `scaled` | Faz o mesmo e amplifica a atualização: `global + scale_factor * (local - global)`. |
| `dba` | Distribui o gatilho em quatro quadrantes 2 × 2, conforme o ID do cliente. |
| `none` | Mantém o treino limpo. Clientes benignos e rodadas inativas também não atacam. |

Com 20 clientes e proporção maliciosa 0,4, os IDs 0 a 7 podem atacar.
Em um lote de 7 imagens com taxa 0,5, são escolhidas aleatoriamente 3 imagens,
sem reposição. A janela inclui a rodada inicial e a final.

**Decisões:** gatilho branco `1.0`, dentro da normalização `[-1, 1]`, na
posição `[27:31, 27:31]` de todos os canais. As entradas são preservadas por
cópia; a seleção usa a semente global do PyTorch. A avaliação usa o gatilho
completo, inclusive para DBA. O escalonamento exige um snapshot independente
dos parâmetros globais, a ser capturado pelo cliente na Fase 4.

### Validação e próxima etapa

**11 testes aprovados**: gatilhos, janela, clientes elegíveis, quantidade
envenenada, rótulos, preservação das entradas, semente e escalonamento.
Compilação Python aprovada. Para repetir, a partir de `system/`:

```powershell
& ..\.venv\Scripts\python.exe -m unittest discover -s attacks -t . -p 'test_*.py' -v
```

Integração com clientes e avaliação de ASR concluída na Fase 4, registrada abaixo.
A eficácia experimental e a execução em CUDA ainda não foram medidas.

## 2026-12-06 — Fase 3.2: defesas na agregação

**Status: concluída e validada isoladamente em CPU.**

### O que foi feito

Criado o pacote `system/defenses/`: `aggregators.py` calcula as quatro
agregações estatísticas/geométricas; `weak_dp.py` faz recorte e ruído;
`__init__.py` expõe o despachante; `test_defenses.py` contém os testes.

| Defesa | Funcionamento |
| --- | --- |
| `fedavg` | Média ponderada pelos pesos já normalizados pelo PFLlib. |
| `median` | Mediana por coordenada. Com quantidade par de clientes, usa a menor posição central, como `torch.median`. |
| `trimmed_mean` | Descarta `trim_k` valores de cada extremo por coordenada e tira a média dos restantes. |
| `multikrum` | Pontua modelos pelas distâncias quadráticas aos vizinhos mais próximos e tira a média dos selecionados. |
| `weak_dp` | Limita a norma L2 da atualização de cada cliente, calcula a média e soma ruído gaussiano. |

Exemplo de média aparada: `[-100, 1, 2, 3, 100]`, com `trim_k=1`,
vira a média de `[1, 2, 3]`: resultado `2`.

Exemplo de recorte: o delta `[3, 0, 4]` tem norma 5. Com limite 2, vira
`[1.2, 0, 1.6]`. O recorte considera todos os parâmetros do cliente juntos,
antes da média. `noise_std` é o desvio padrão do ruído final, sem divisão
adicional pelo número de clientes.

**Decisões:** as alternativas ao FedAvg usam médias uniformes quando há
média, ignorando pesos por amostras. MultiKrum segue a variante do plano:
`f = int(n * malicious_ratio)` e `m_select = max(1, n - f - 2)`, tanto para
vizinhos quanto para modelos selecionados. Exclui a distância do cliente a si
próprio; empates seguem a ordem de upload.

### Contrato para a Fase 4

As funções de cálculo retornam um vetor sem alterar os modelos recebidos.
`aggregate_with_defense` aplica esse vetor no modelo global, preservando
os objetos dos parâmetros e os modelos dos clientes. O servidor poderá
usar uma chamada direta ao despachante.

FedAvg copia os buffers do primeiro cliente, reproduzindo o comportamento
atual do PFLlib. As outras defesas preservam os buffers globais. Entradas
incompatíveis são rejeitadas antes da atualização: por exemplo, lista vazia,
pesos FedAvg inválidos, `2 * trim_k >= n`, menos de dois uploads no MultiKrum
ou parâmetros de recorte/ruído inválidos.

### Validação e próxima etapa

**13 testes de defesas aprovados**: resultados numéricos conhecidos,
equivalência com FedAvg original incluindo buffers, extremos, vizinhos e
empates do MultiKrum, recorte do delta inteiro, escala e semente do ruído,
preservação dos clientes e rejeição de entradas inválidas.

**Regressão: 24 testes aprovados**, somando ataques e defesas. Compilação
dos dois pacotes aprovada. Comandos, a partir de `system/`:

```powershell
& ..\.venv\Scripts\python.exe -m unittest discover -s . -p 'test_*.py' -v
& ..\.venv\Scripts\python.exe -m compileall -q attacks defenses
```

Integração do despachante concluída na Fase 4, registrada abaixo. Falta executar
a sanidade de 3 rodadas na Fase 5. Os testes unitários não medem resistência real a backdoors.
`weak_dp` implementa recorte e ruído sem contabilidade de privacidade; MultiKrum
segue a variante do plano, sem garantia experimental estabelecida nesta etapa.
CUDA e a bateria de 50 rodadas não foram executadas. Na entrega da Fase 3.2,
os arquivos nativos do PFLlib e `main.py` ainda estavam sem alterações.

## 2026-12-06 — Fase 4: integração com clientes e servidor

**Status: concluída; validação de integração aprovada em CPU.**

### O que foi feito

| Arquivo | Mudança |
| --- | --- |
| `flcore/clients/clientbase.py` | Cada cliente recebe seu atacante e a rodada atual. |
| `flcore/clients/clientavg.py` | Captura o snapshot pré-treino, chama o envenenamento por lote e aplica o escalonamento ao final. |
| `flcore/servers/serverbase.py` | Delega a agregação à defesa escolhida e expõe a avaliação de ASR. |
| `flcore/servers/serveravg.py` | Informa a rodada aos clientes e registra MTA/ASR após cada avaliação. |
| `attacks/evaluation.py` | Calcula o ASR com o modelo global e o gatilho completo. |
| `utils/benchmark_utils.py` | Cria e atualiza o CSV do experimento. |

Caminhos da tabela relativos a `system/`. Os arquivos nativos contêm as
chamadas de integração; a matemática de ataque, defesa e ASR permanece nos
pacotes próprios. `main.py` não foi alterado.

### Como funciona

O servidor envia o modelo global, avalia MTA e ASR, informa a rodada aos
clientes e inicia o treino. Cada cliente mantém um snapshot independente
do modelo recebido, envenena seus lotes quando elegível e aplica model
replacement quando configurado. O servidor recebe os modelos e agrega
usando a defesa selecionada.

**ASR** é a fração de imagens originalmente fora da classe alvo que passam
a ser classificadas como alvo após receber o gatilho. Exemplo: 60 acertos
do ataque em 100 imagens elegíveis resultam em ASR `0.60`. Imagens já
pertencentes ao alvo são excluídas do numerador e do denominador.

A avaliação usa `no_grad`, preserva os dados originais e restaura os modos
dos módulos e o RNG do PyTorch. Assim, acrescentar a medição de ASR não
altera os sorteios usados no treino limpo. Sem amostras elegíveis, retorna
`NaN`, pois a taxa não está definida.

### Como ler os resultados

O CSV fica em `results/exp_{dataset}_{attack_type}_{defense_type}.csv`, na
raiz do projeto, com colunas `round,mta,asr`. As métricas usam a escala
`0–1`: `0.85` significa 85%. Cada linha é gravada após a avaliação, seguindo
`eval_gap`. Repetir a mesma combinação substitui o CSV anterior; o HDF5
continua usando o esquema nativo de identificação por execução.

A rodada `0` é a baseline, antes do primeiro treino. Foi preservado o laço
original do PFLlib, de `0` a `global_rounds`, inclusive, com avaliação antes
do treino. Portanto, a linha `r` representa o estado após `r` agregações.
O laço ainda treina depois da última avaliação: essa atualização final não
está representada no CSV. Essa distinção deve ser respeitada na Fase 6.

O log e a medição de ASR são ativados para datasets com `Cifar10` no nome,
incluindo as três partições do plano. Outros datasets mantêm a avaliação
nativa, sem aplicar o gatilho específico de imagens 3 × 32 × 32.

### O que foi validado

Criado `system/test_federated_integration.py` com **6 testes de integração**:
treino limpo equivalente ao SGD original; snapshot e fórmula do ataque
escalonado; ASR com gatilho completo e exclusão da classe alvo; restauração
de estado; CSV; e fluxo real de clientes/servidor com as cinco defesas.
Foram usados 20 clientes e dados pequenos em memória, com leitura do dataset
substituída nos testes. CSV, HDF5 e modelo foram gravados em diretórios
temporários. Esses testes não usam o CIFAR-10 completo nem medem eficácia.

**Resultado: 30 testes aprovados** (24 anteriores + 6 de integração).
Compilação dos arquivos alterados e verificação `git diff --check` aprovadas.
Instalados `h5py` e `matplotlib` na `.venv`, dependências já usadas pelo servidor.
Para repetir, a partir de `system/`:

```powershell
& ..\.venv\Scripts\python.exe -m unittest discover -s . -p 'test_*.py' -v
```

### O que falta

Executar os dois testes de sanidade pela CLI, com CNN, CIFAR-10 IID completo,
20 clientes e `-gr 3`, conforme a Fase 5. A CLI completa não foi executada
nesta fase. Ainda não há medição de ASR acima de 70% nem validação em CUDA.
A bateria de 50 rodadas continua condicionada à conclusão da sanidade da Fase 5.

## 2026-12-06 — Fase 6: executor e análise preparados

**Status: código pronto; nenhum experimento executado nesta entrega.**

### O que foi feito

- `run_experiments.py`: monta as 51 combinações e gerencia comandos, logs,
  manifesto e cópias dos resultados. Por padrão, apenas mostra a prévia.
- `run_experiments.sh` e `.ps1`: interfaces Bash e PowerShell para o mesmo executor.
- `plot/analyze_results.py` (na raiz do projeto): valida CSVs, resume as rodadas 41–50 e gera tabelas
  Markdown/LaTeX/CSV e figuras PNG 300 dpi/PDF.
- `requirements-analysis.txt`: dependências da análise. `pandas` foi instalado na `.venv`.
- `test_phase6.py`: 11 testes sem treino na entrega inicial. Guia de execução comentado em [system/run_experiments.py](system/run_experiments.py) e nos wrappers Bash/PowerShell.

Demais arquivos acima relativos a `system/`. Cada execução combina uma partição,
um ataque e uma defesa. Por partição são 15 pares com ataque e 2 baselines
sem ataque, totalizando 51. O executor usa os parâmetros de 50 rodadas do
plano e para na primeira falha. A execução real exige `--execute` e a
declaração `--sanity-checked`, após o operador concluir a Fase 5.

### Gráficos preparados

| Gráfico | Uso |
| --- | --- |
| Curvas MTA/ASR por rodada | Comparar evolução das defesas por ataque e partição. |
| Barras com desvio temporal | Comparar médias das rodadas 41–50. |
| Mapas de calor | Comparar ataque × defesa em cada partição. |
| Dispersão MTA × ASR | Identificar combinações com alta acurácia e baixo sucesso do ataque. |

O desvio padrão é entre rodadas, não entre sementes. CSVs parciais ou inválidos
ficam fora da tabela final; curvas parciais só entram com opção explícita.
Ausência de resultado não é convertida em zero. O manifesto permite sombrear
a janela de ataque nas curvas, respeitando a avaliação anterior ao treino.

### Validação realizada sem experimentos

**11 testes aprovados**: matriz e parâmetros, prévia sem execução/gravação,
exigência da sanidade, arquivamento e parada em erro com processo simulado,
leitura de CSVs sintéticos, exclusão de rodadas parciais e execuções falhas,
média/desvio das rodadas corretas e geração das quatro famílias de figuras.
Os PNGs sintéticos foram conferidos quanto à resolução de 300 dpi.
Também foram verificados compilação Python, ajuda da análise, sintaxe Bash
(`bash -n`), sintaxe PowerShell e prévia dos 51 comandos pelo executor e
pelo wrapper PowerShell. Não foi chamada a CLI de treino nem a suíte de
integração da Fase 4.

### Como usar e o que falta

Em `system/`, `python run_experiments.py --dry-run` só lista a matriz.
Após sua sanidade, `python run_experiments.py --execute --sanity-checked --device cpu`
inicia os treinos. Os resultados ficam em `results/matrix_<dataUTC>/`,
separados de CSVs de sanidade. Arquivos nativos antigos são copiados para
`previous/` antes de sobrescritos; não rode treinos concorrentes neste checkout.
Depois, analise essa pasta com `python ../plot/analyze_results.py --input-dir <pasta>`.
Use o Python da `.venv`, conforme os comandos completos do guia.

A Fase 5 não foi validada por esta preparação. Também não foram validados
tempo real da matriz, eficácia das defesas, CUDA ou DirectML. Os resultados
já existentes não foram analisados nem modificados nesta entrega.

## 2026-12-06 — Organização dos gráficos em `plot/`

**Concluído, sem experimentos.** O gerador foi movido de
`system/analyze_results.py` para `plot/analyze_results.py`. Todos os PNGs e
PDFs são salvos dentro de `plot/generated/<nome-da-pasta-de-entrada>/`.
O destino é independente do diretório de execução e da opção `--output-dir`,
que configura apenas tabelas e relatório. A pasta de figuras geradas é
ignorada pelo Git.

Atualizados o comando indicado pelo executor, o guia e os testes.
Validação: 12 testes da Fase 6 com CSVs sintéticos e processos simulados,
incluindo o destino das quatro famílias de figuras e a rejeição de saída
de gráficos fora de `plot/`. Nenhum treino nem análise de resultados reais.
Na validação, também foi corrigida uma comparação de horários do arquivamento:
o executor agora identifica alterações no CSV sem depender de o horário do
arquivo ser posterior ao relógio de início do processo.

## 2026-12-06 — Filtros no executor

**Concluído, sem experimentos.** Adicionados `--part` (`iid`, `0.5`, `0.1`),
`--atk` e `--def`. Todos aceitam `all`, que é o padrão. Os filtros podem ser
combinados para selecionar uma única execução. Prévia, progresso e verificação
das partições passam a considerar apenas a seleção.

Exemplo em `system/`: `python run_experiments.py --part 0.5 --atk scaled --def median --dry-run`.
Isso lista uma execução, sem iniciar treino. Para `--atk none`, uma defesa
explícita é respeitada; a redução de baselines para FedAvg/Weak DP permanece
quando `--def all`.

O manifesto agora registra filtros e combinações planejadas. O analisador
usa essa seleção para calcular resultados faltantes, preservando a leitura
de manifestos anteriores. Guia e plano atualizados.

Validação: **17 testes da Fase 6 aprovados**, incluindo filtros isolados e
combinados, opções inválidas, partição ausente fora da seleção e análise de
matriz filtrada. Apenas CSVs sintéticos, processos simulados e prévias; nenhum treino.

## 2026-12-06 — Uma pasta por simulação

**Concluído, sem experimentos.** Cada combinação do executor agora cria
`results/sim_<dataUTC>_<dataset>_<ataque>_<defesa>_seed<semente>/`. A pasta reúne
CSV, `train.log`, `metrics.h5`, `FedAvg_server.pt` e `manifest.json`, com
configuração, comando, estado, duração e artefatos. Repetir uma combinação
cria outra pasta; os resultados arquivados são preservados.

O manifesto em `results/matrix_<dataUTC>/` passa a funcionar como índice
das simulações. O analisador lê tanto esse índice quanto uma pasta `sim_...`
individual e mantém suporte ao formato anterior. Gráficos continuam dentro
de `plot/generated/<origem>/`, conforme a organização solicitada.

O treino ainda usa os caminhos nativos do PFLlib; seus resultados são copiados
ao terminar cada simulação. Backups dos arquivos nativos anteriores ficam em
`previous/` dentro da pasta individual. A execução permanece sequencial.
Falhas preservam o log, os metadados e o CSV parcial, quando produzido.

Validação: **19 testes da Fase 6 aprovados**, com processos simulados e CSVs
sintéticos. Verificados arquivamento completo, separação entre combinações,
repetições sem sobrescrita, análise individual/agrupada e persistência do
estado de falha. Nenhuma CLI de treino foi executada.

## 2026-12-06 — Guia comentado nos executores

As instruções de execução foram incorporadas como comentários no início de
`system/run_experiments.py`, `.ps1` e `.sh`. O guia cobre prévia, filtros,
execução após a sanidade, parâmetros, pastas por simulação e análise dos
gráficos. O documento Markdown separado foi removido e suas referências
foram substituídas pelos scripts.

Alteração documental, sem mudar o protocolo ou executar experimentos.
Validação por compilação Python, análise de sintaxe PowerShell/Bash e
prévia filtrada. Nenhum commit realizado.

## 2026-12-06 — Versionamento da entrega

Entrega organizada em seis commits locais: ataques, defesas, integração,
executor, análise/gráficos e documentação. Por instrução do usuário, os arquivos
de teste não integram os commits. As suítes citadas neste relatório registram
validações locais; seus comandos dependem desses arquivos locais.

Validação anterior aos commits: 19 testes da Fase 6 aprovados com dados
sintéticos e processos simulados, compilação Python e revisão dos diffs.
Nenhum experimento real ou push executado. O executor Bash recebeu permissão
de execução e regra de final de linha LF para portabilidade no checkout.

## 2026-12-06 — Correção do modo padrão do executor

Por esclarecimento do usuário, a restrição de não executar treinos se aplica
ao agente durante a preparação. O script agora executa os treinos por padrão;
somente `--dry-run` solicita a prévia. `--execute` permanece opcional por
compatibilidade. `--sanity-checked` não bloqueia a execução: registra a
declaração do operador, sem marcar a sanidade como concluída quando ausente.

Exemplo em `system/`: `python run_experiments.py --part 0.5 --atk dba` inicia
as cinco combinações. Com `--dry-run`, apenas lista os comandos.
Preservadas as alterações locais do usuário para 20 rodadas e 10 clientes;
a adaptação das partições e da análise estatística não faz parte desta correção.
Atualizados os guias comentados nos três executores. Validação sem treino,
com despacho e processos simulados nos testes locais; nenhum commit novo.

## 2026-12-07 — Imagens separadas e gravação direta por simulação

**Concluído, sem experimentos.** Cada combinação de dataset, ataque e defesa
agora tem duas curvas independentes: `curves_<combinação>_mta` e
`curves_<combinação>_asr`, em PNG/PDF. Barras e mapas de calor também exportam
MTA e ASR separadamente. As figuras continuam em `plot/generated/<origem>/`;
a dispersão MTA × ASR permanece como um gráfico que relaciona as duas métricas.

O início de `plot/analyze_results.py` tem um bloco de **PERSONALIZAÇÃO**:
nomes das métricas/ataques/defesas, rótulos dos eixos X/Y, títulos, limites,
fontes, cores, tamanho e formatos. Rótulos dos eixos usam negrito por padrão.
O total de rodadas é lido do atributo `global_rounds` do HDF5 ou do manifesto/
comando registrado. HDF5 legado sem orçamento cruza seu histórico com os IDs
do CSV. `--rounds` permite sobrescrever o total; sem informações suficientes,
o analisador pede esse argumento em vez de assumir um valor fixo. `--last-n`
personaliza a janela final (padrão 10; mínimo 2), limitada às rodadas de treino
disponíveis, sem incluir a avaliação inicial 0. Exemplo: 20 rodadas com
`--last-n 5` resume 16–20. Se um HDF5 legado foi salvo após parada antecipada
sem orçamento registrado, informe o orçamento original em `--rounds`.
Novos HDF5s registram `global_rounds` e `eval_gap` explicitamente.

CSV, HDF5, modelo e auxiliares passam a ser gravados **diretamente na pasta
individual**, sem cópias intermediárias nem arquivos novos soltos em `results/`.
O executor fornece essa pasta via `main.py --output-dir`; executar `main.py`
diretamente também cria uma pasta única automaticamente. O log e os manifestos
continuam nas respectivas pastas. A leitura final do HDF5 usa o mesmo destino.
Resultados existentes não foram movidos ou alterados. Guias comentados e plano
atualizados; preservados os parâmetros de 20 rodadas e 10 clientes do usuário.

Validação: **27 testes locais aprovados**, apenas com CSVs/HDF5s sintéticos, processos
simulados e chamadas aos serializadores, sem construir clientes ou treinar.
Verificados arquivos separados por métrica/simulação, rótulos personalizáveis,
gravação nativa de CSV/HDF5/modelo/auxiliares na mesma pasta, preservação de
arquivos antigos e repetição sem sobrescrita. Testados totais variados (7, 20,
37 e 50 rodadas), janela customizada e leitura de HDF5 atual/legado sem promover
um CSV truncado a completo. Inspeção somente de leitura confirmou os históricos
de 21 avaliações em três HDF5s existentes. Compilação Python, ajuda da análise,
prévia filtrada e revisão de whitespace aprovadas. Nenhum commit realizado.

## 2026-12-07 — Versionamento dos ajustes de saída e análise

Por autorização do usuário, os ajustes foram organizados em commits locais
de executor/gravação, análise/gráficos e documentação. Mantidos fora do
versionamento os três arquivos de teste locais, conforme orientação anterior,
assim como datasets, resultados e figuras geradas. Revisados os diffs e a
seleção de arquivos antes de cada commit, sem credenciais identificadas.
As validações são as 27 verificações sintéticas registradas acima; nenhum
experimento ou push foi executado nesta etapa.
