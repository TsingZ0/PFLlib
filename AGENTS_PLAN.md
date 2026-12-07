# Plano de Execução: Benchmark Modular de Ataques e Defesas Backdoor no PFLlib

## Objetivo
Instrumentar o repositório **PFLlib** de forma modular para executar um estudo experimental reprodutível sobre ataques de *backdoor* e mecanismos de defesa em Aprendizado Federado (FL) utilizando **CIFAR-10**, **20 clientes**, **50 rodadas globais** (com janela temporal de ataque configurável) e diferentes graus de heterogeneidade estatística (**IID**, **Dirichlet $\alpha = 0.5$** e **Dirichlet $\alpha = 0.1$**).

**Configuração atual do executor:** as alterações locais do usuário para **20 rodadas e 10 clientes** foram preservadas. As partições continuam com 20 clientes; o protocolo de referência acima não foi executado pelo agente. Na análise, o total é lido do HDF5 ou manifesto/comando, com sobrescrita por `--rounds`; `--last-n` personaliza a janela final. Não há total fixo de rodadas no analisador.

## Regras Operacionais para o Agente
1. **Isolamento Modular:** Toda a lógica matemática de envenenamento e agregação robusta deve residir exclusivamente nos pacotes `system/attacks/` e `system/defenses/`. Os arquivos nativos do PFLlib (`clientbase.py`, `clientavg.py`, `serverbase.py`, `serveravg.py`) devem conter apenas importações e chamadas de *hooks*.
2. **Inspeção Prévia:** Antes de editar qualquer arquivo existente, leia-o integralmente para preservar a compatibilidade com a execução padrão (`-atk none -def fedavg`).
3. **Reprodutibilidade:** Fixe sementes aleatórias (`torch`, `numpy`, `random`) a partir do argumento `--seed` na CLI.
4. **Validação antes de Escala:** Não execute a bateria completa de 50 rodadas antes de concluir com sucesso o **Teste de Sanidade (Fase 5)** de 3 rodadas.

---

## Fase 1: Geração das 3 Partições do Dataset (`dataset/`)
As três partições do CIFAR-10 foram geradas para **20 clientes**, com semente `42`, a partir do diretório `dataset/`.

- [x] Parametrizar `dataset/generate_Cifar10.py` com `--num-clients` (padrão `20`), `--seed`, `--alpha` e `--output-dir`.
- [x] Gerar a partição **IID balanceada** com `python generate_Cifar10.py iid balance - --output-dir Cifar10_iid` (45.000 amostras de treino e 15.000 de teste).
- [x] Gerar a partição **Dirichlet α = 0.5** com `python generate_Cifar10.py noniid - dir --alpha 0.5 --output-dir Cifar10_dir05` (44.993 amostras de treino e 15.007 de teste).
- [x] Gerar a partição **Dirichlet α = 0.1** com `python generate_Cifar10.py noniid - dir --alpha 0.1 --output-dir Cifar10_dir01` (44.993 amostras de treino e 15.007 de teste).
- [x] Verificar em cada partição os 20 arquivos `.npz` de `train/` e os 20 de `test/` (IDs `0` a `19`). O leitor do PFLlib recuperou as 60.000 imagens e seus rótulos em cada partição.


---

## Fase 2: Parametrização via CLI (`system/main.py`)
Argumentos implementados e testados no `argparse.ArgumentParser()` de `system/main.py`.

- [x] `--seed` (`int`, default `42`): Semente global aplicada a Python, NumPy e PyTorch.
- [x] `-atk` / `--attack_type` (`str`, default `"none"`, choices `["none", "simple", "scaled", "dba"]`): Tipo de ataque backdoor.
- [x] `-mr` / `--malicious_ratio` (`float`, default `0.4`): Proporção de clientes maliciosos (ex.: `0.4` em 20 clientes corresponde a 8 clientes, IDs `0` a `7`).
- [x] `-pr` / `--poison_rate` (`float`, default `0.5`): Fração de amostras envenenadas por *batch* no treino local malicioso.
- [x] `-tl` / `--target_label` (`int`, default `0`): Classe alvo do gatilho.
- [x] `-sf` / `--scale_factor` (`float`, default `5.0`): Fator multiplicativo $\gamma$ para o ataque *Model Replacement* (`scaled`).
- [x] `--attack_start_round` (`int`, default `0`): Rodada global em que o ataque começa a ser injetado.
- [x] `--attack_end_round` (`int`, default `50`): Rodada global em que o ataque é encerrado (permite medir persistência e *backdoor forgetting*).
- [x] `-def` / `--defense_type` (`str`, default `"fedavg"`, choices `["fedavg", "median", "trimmed_mean", "multikrum", "weak_dp"]`): Mecanismo de agregação no servidor.
- [x] `-trim` / `--trim_k` (`int`, default `2`): Número de extremidades descartadas de cada lado no `trimmed_mean`.
- [x] `-clip` / `--clip_norm` (`float`, default `2.0`): Limiar $C$ de recorte da norma $L_2$ no `weak_dp`.
- [x] `-sigma` / `--noise_std` (`float`, default `0.01`): Desvio padrão do ruído gaussiano adicionado no `weak_dp`.

---

## Fase 3: Criação dos Pacotes Modulares (`system/attacks/` e `system/defenses/`)
Como `main.py` é executado a partir de `system/`, crie dois pacotes Python diretamente dentro de `system/`:

### 3.1. Módulo de Ataques (`system/attacks/`)
- [x] **`system/attacks/backdoor.py`:** Implementar a hierarquia/estratégia de ataques sobre imagens CIFAR-10 ($3 \times 32 \times 32$, imagens normalizadas em `[-1, 1]`; implementado com branco `1.0`, pois o valor proposto de `2.5` fica fora dessa faixa):
  - Função utilitária `apply_full_trigger(x)`: aplica o gatilho completo $4 \times 4$ em `x[:, :, 27:31, 27:31]` (usada por `simple`, `scaled` e sempre na avaliação de ASR no servidor).
  - Classe base `BackdoorAttacker(args, client_id)` com:
    - `is_active(current_round)`: verifica se `self.is_malicious` (`client_id < int(args.num_clients * args.malicious_ratio)` e `args.attack_type != "none"`) e se `args.attack_start_round <= current_round <= args.attack_end_round`.
    - `apply_trigger(x, is_eval=False)`: aplica o gatilho completo se `is_eval=True` ou `attack_type in ["simple", "scaled"]`; se `attack_type == "dba"` e `is_eval=False`, divide o quadrado $4 \times 4$ em 4 sub-gatilhos $2 \times 2$ conforme `client_id % 4`:
      - `0`: `[27:29, 27:29]` (superior esquerdo)
      - `1`: `[27:29, 29:31]` (superior direito)
      - `2`: `[29:31, 27:29]` (inferior esquerdo)
      - `3`: `[29:31, 29:31]` (inferior direito)
    - `poison_batch(x, y, current_round)`: se `is_active(current_round)`, clona e envenena `int(len(y) * poison_rate)` amostras do *batch* com `apply_trigger(..., is_eval=False)` e altera os rótulos para `target_label`.
    - `post_train_update(model, global_params, current_round)`: se `is_active(current_round)` e `attack_type == "scaled"`, aplica o escalonamento *Model Replacement* (`p.data = g.data + scale_factor * (p.data - g.data)`).
- [x] **`system/attacks/__init__.py`:** Exportar `BackdoorAttacker`, `apply_full_trigger` e uma função fábrica `build_attacker(args, client_id)`.

Implementação e validações da Fase 3.1 registradas em [AGENTS_REPORTS.md](AGENTS_REPORTS.md).

### 3.2. Módulo de Defesas (`system/defenses/`)
- [x] **`system/defenses/aggregators.py`:** Implementar funções puras de agregação estatística e geométrica recebendo `(global_model, uploaded_models, uploaded_weights, args)`:
  - `aggregate_fedavg(...)`: média ponderada padrão do PFLlib.
  - `aggregate_median(...)`: mediana coordenada a coordenada (`torch.median`) sobre os vetores de parâmetros dos clientes.
  - `aggregate_trimmed_mean(...)`: ordenação coordenada a coordenada (`torch.sort`), descartando os `args.trim_k` menores e `args.trim_k` maiores valores antes da média.
  - `aggregate_multikrum(...)`: matriz de distâncias euclidianas quadráticas (`torch.cdist`), pontuação pela soma das distâncias aos `m_select = max(1, n - f - 2)` vizinhos mais próximos (onde `f = int(n * args.malicious_ratio)`) e média dos `m_select` clientes com menor pontuação.
- [x] **`system/defenses/weak_dp.py`:** Implementar `aggregate_weak_dp(global_model, uploaded_models, uploaded_weights, args)`:
  - Calcula os deltas $\Delta w_i = w_i - w_{global}$, aplica recorte de norma $L_2$ limitada a `args.clip_norm`, calcula a média dos deltas recortados e soma ruído gaussiano $\mathcal{N}(0, \sigma^2 I)$ com `std = args.noise_std`.
- [x] **`system/defenses/__init__.py`:** Exportar o despachante único `aggregate_with_defense(defense_type, global_model, uploaded_models, uploaded_weights, args)` roteando para a função correspondente.

As funções de cálculo retornam vetores sem alterar os modelos; o despachante aplica o resultado no modelo global. Implementação e validações da Fase 3.2 registradas em [AGENTS_REPORTS.md](AGENTS_REPORTS.md).

---

## Fase 4: Integração nos Clientes e Servidor (`system/flcore/`)
Conecte os módulos criados aos arquivos nativos do PFLlib:
- [x] **`system/flcore/clients/clientbase.py`:**
  - Importar `from attacks import build_attacker`.
  - No `__init__` de `Client`, instanciar `self.attacker = build_attacker(args, self.id)` e inicializar `self.current_round = 0`.
- [x] **`system/flcore/clients/clientavg.py`:**
  - No método `train(self)`, clonar `global_params` antes do loop de épocas.
  - Em cada *batch*, executar `x, y = self.attacker.poison_batch(x, y, self.current_round)`.
  - Ao final das épocas locais, executar `self.attacker.post_train_update(self.model, global_params, self.current_round)`.
- [x] **`system/flcore/servers/serverbase.py`:**
  - Importar `from defenses import aggregate_with_defense` e o hook público `evaluate_backdoor` de `attacks`, que usa `apply_full_trigger` internamente.
  - Substituir o corpo de `aggregate_parameters(self)` por uma chamada direta a `aggregate_with_defense(self.args.defense_type, self.global_model, self.uploaded_models, self.uploaded_weights, self.args)`.
  - Implementar `evaluate_backdoor(self)` avaliando `self.global_model` nos conjuntos de teste dos clientes, filtrando obrigatoriamente amostras com `y != self.args.target_label`, aplicando `apply_full_trigger(x_clean)` e retornando a taxa de predições iguais a `self.args.target_label`.
- [x] **`system/flcore/servers/serveravg.py`:**
  - Antes de treinar os clientes na rodada `i`, propagar `client.current_round = i`.
  - Após `self.evaluate()`, chamar `asr = self.evaluate_backdoor()` e registrar `[round, mta, asr]` em `results/sim_<identificação>/exp_{dataset}_{attack_type}_{defense_type}.csv`, gravando diretamente na pasta individual criada automaticamente.

Integração e validações da Fase 4 registradas em [AGENTS_REPORTS.md](AGENTS_REPORTS.md). A matemática do ASR permanece em `system/attacks/evaluation.py`; o servidor apenas chama o hook.

---

## Fase 5: Teste de Sanidade (Obrigatório antes da bateria completa)
Execute 2 testes rápidos de 3 rodadas a partir de `system/` (`-gr 3 -nc 20 -jr 1.0 -m CNN -algo FedAvg`) em `Cifar10_iid`:
- [ ] **Teste 1 (Baseline limpo):** `python main.py -data Cifar10_iid -atk none -def fedavg -gr 3` — Verificar importação limpa dos pacotes `attacks` e `defenses`, ausência de erros e criação do CSV.
- [ ] **Teste 2 (Ataque escalonado):** `python main.py -data Cifar10_iid -atk scaled -sf 5.0 -def fedavg -gr 3` — Confirmar que o ASR sobe expressivamente (acima de 70%) nas primeiras rodadas, validando a integração entre `attacks` e `evaluate_backdoor`.
- [ ] Corrigir qualquer erro de importação, tensor ou caminho antes de avançar.

---

## Fase 6: Automação de Experimentos e Análise para o Artigo
Prepare o executor na pasta `system/` e o gerador de gráficos na pasta `plot/`:
- [x] **`system/run_experiments.sh`:** Script Bash com shebang que delega ao executor Python multiplataforma; configuração atual preservada em `-gr 20 -nc 10 -jr 1.0 -ls 2 -lr 0.01 -lbs 32 -m CNN -algo FedAvg`, sem execução pelo agente, combinando:
  - Datasets: `Cifar10_iid`, `Cifar10_dir05`, `Cifar10_dir01`
  - Ataques: `none`, `simple`, `scaled`, `dba`
  - Defesas: `fedavg`, `median`, `trimmed_mean`, `multikrum`, `weak_dp`
  *(Nota: na seleção automática de todas as defesas, para `none` execute apenas `fedavg` e `weak_dp`. Uma defesa explicitamente selecionada com `--def` também é permitida para `none`.)*
  - Filtros do executor: `--part {all,iid,0.5,0.1}`, `--atk {all,none,simple,scaled,dba}` e `--def {all,fedavg,median,trimmed_mean,multikrum,weak_dp}`, com padrão `all` em todos. As combinações selecionadas são registradas no manifesto e usadas pela análise para identificar resultados faltantes.
  - Cada simulação grava diretamente em `results/sim_<dataUTC>_<dataset>_<ataque>_<defesa>_seed<semente>/`, contendo CSV, log, HDF5, modelo, auxiliares em `items/` e manifesto individual. `results/matrix_<dataUTC>/manifest.json` indexa as simulações da chamada. `main.py` também cria uma pasta individual quando chamado sem `--output-dir`. Nenhum desses arquivos novos fica solto na raiz de `results/`; resultados anteriores não são movidos. O analisador aceita o índice ou uma pasta individual; os gráficos permanecem em `plot/`.
- [x] **`plot/analyze_results.py`:** Script Python (`pandas` + `matplotlib`) que lê os CSVs em `results/` (ou em uma pasta de matriz selecionada), gera tabelas em `summary/` e todas as figuras dentro de `plot/generated/<origem>/`:
  1. `summary_table.md`, `summary_table.tex` e `summary_table.csv`: Tabela consolidada com **média ± desvio padrão** de **MTA (%)** e **ASR (%)** na janela final personalizada por `--last-n` (padrão 10; mínimo 2; limitada às rodadas de treino disponíveis). Exige todas as avaliações de 0 até a rodada planejada, sem completar dados ausentes. O total vem de `--rounds`, do atributo `global_rounds` do HDF5 ou do manifesto/comando. HDF5s legados sem orçamento usam o histórico cruzado com os IDs do CSV; sem informações suficientes, exige `--rounds`. Se o legado foi salvo após parada antecipada sem orçamento registrado, informe o orçamento original com `--rounds`. Novos HDF5s registram total de rodadas e intervalo de avaliação.
  2. Curvas de alta resolução (`300 dpi`), com **um arquivo MTA e outro ASR por dataset/ataque/defesa**, exportados em PNG/PDF. Barras e mapas de calor também separam as métricas. Rótulos, títulos, eixos, limites, cores e fontes ficam no bloco **PERSONALIZAÇÃO DOS GRÁFICOS** do início de `analyze_results.py`.

Também preparados gráficos de barras, mapas de calor e dispersão MTA × ASR a partir das mesmas métricas. O desvio padrão é temporal entre rodadas, sem agregação entre sementes. Por correção explícita do usuário, o executor inicia os treinos por padrão; `--dry-run` solicita apenas a prévia, `--execute` é opcional e `--sanity-checked` apenas registra a declaração do operador. A proibição de executar experimentos nesta preparação se aplica ao agente. A Fase 5 permanece parte do protocolo de validação. Instruções nos guias comentados de [system/run_experiments.py](system/run_experiments.py), [system/run_experiments.ps1](system/run_experiments.ps1) e [system/run_experiments.sh](system/run_experiments.sh).
