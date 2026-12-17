# Previsão da cota do Guaíba em Mauá — LightGBM, 1 a 36 h

[![CI](https://github.com/kewe-mphys/poaflood/actions/workflows/ci.yml/badge.svg)](https://github.com/kewe-mphys/poaflood/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Modelo que, a cada hora, prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes. Para cada hora prevista, devolve a mediana (q50) e um limite superior (q90), e indica o nível de aviso: normal, Atenção (q90 ≥ 230 cm) ou Alerta (q90 ≥ 259 cm).

São 72 modelos LightGBM de regressão quantílica, treinados com dados horários da ANA e do Open-Meteo de 01/08/2018 a 17/10/2026.

> **Atenção:** ferramenta experimental de apoio à decisão. Não substitui os avisos oficiais da Defesa Civil nem a análise de um hidrólogo.

## Sumário

- [Início rápido](#início-rápido)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Dados de entrada](#dados-de-entrada)
- [Uso](#uso)
- [Testes](#testes)
- [Ciclo de vida do modelo](#ciclo-de-vida-do-modelo)
- [Model card](#model-card)
- [Crédito das fontes de dados](#crédito-das-fontes-de-dados)
- [Licença](#licença)
- [Como citar](#como-citar)
- [Autores e contato](#autores-e-contato)

## Início rápido

```bash
git clone https://github.com/kewe-mphys/poaflood.git
cd poaflood/LightGBM
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python modelo_dms_36h.py prever --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv
```

Sem `--modelo`, o comando usa a versão de produção do registro (`modelos/modelo_dms_36h_ate_17out2026.joblib`). A previsão sai a partir da última hora em que os quatro CSVs estão completos.

## Estrutura do repositório

```
poaflood/
├── .github/
│   └── workflows/
│       ├── ci.yml                     # testes e pipeline rápido a cada push
│       └── monitoramento.yml          # monitoramento mensal do modelo de produção
├── LICENSE                            # licença MIT
└── LightGBM/
    ├── README.md                      # este arquivo (inclui o model card)
    ├── modelo_dms_36h.py              # código: dados, validação, teste, treino, previsão,
    │                                  # registro, monitoramento e retreino
    ├── config.json                    # hiperparâmetros, limiares, períodos e regras
    ├── requirements.txt               # dependências com versões fixas
    ├── .gitignore
    ├── jacui.csv                      # dados horários de cada estação
    ├── sinos.csv                      #   (saída do pipeline dos dados)
    ├── taquari.csv
    ├── maua.csv
    ├── modelos/
    │   ├── modelo_dms_36h_ate_17out2026.joblib   # modelo treinado (v1, em produção, 41 MB)
    │   └── registro.json                         # registro de versões do modelo
    └── tests/
        └── test_modelo.py             # testes automáticos (pytest)
```

Os workflows do GitHub Actions precisam ficar na raiz do repositório (`.github/workflows/`); eles entram na pasta `LightGBM` para rodar. Se os CSVs ficarem em outra pasta, mude a variável `DADOS` nos dois workflows.

## Instalação

Python 3.11 ou mais novo (treinado com o 3.13.18). Não precisa de GPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Windows (PowerShell):** se a ativação for bloqueada, use o Python do ambiente direto: `.venv\Scripts\python.exe -m pip install -r requirements.txt` e, nos comandos, `.venv\Scripts\python.exe` no lugar de `python`. Escreva cada comando numa linha só.
- **macOS:** o LightGBM precisa do OpenMP: `brew install libomp`.

Versões com que o modelo foi salvo (use as mesmas para carregá-lo):

| Pacote | Versão |
| --- | --- |
| lightgbm | 4.7.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |

O scikit-learn é necessário porque os modelos são `LGBMRegressor`, a interface do LightGBM para scikit-learn.

## Dados de entrada

Quatro CSVs horários, na pasta `LightGBM`, publicados junto com o modelo: `jacui.csv`, `sinos.csv`, `taquari.csv` e `maua.csv` (de 14 a 22 MB cada). Eles saem do pipeline dos dados (coleta na API da ANA e no Open-Meteo, controle de qualidade, preenchimento de falhas e marcação da origem de cada valor), descrito no [model card](#pipeline-dos-dados).

Cada CSV tem a coluna `data_hora` e as colunas abaixo; os nomes precisam ser exatamente estes.

**jacui.csv, sinos.csv, taquari.csv:** `cota_cm`, `vazao_m3s`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm` e a chuva da bacia (`chuva_bacia_jacui_mm`, `chuva_bacia_sinos_mm` ou `chuva_bacia_taquari_mm`).

**maua.csv:** `cota_cm`, `ana_chuva_acumulada_mm`, `clima_precip_mm`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm`, `guaiba_loc3_vento_vel_10m_kmh`, `guaiba_loc3_vento_u_10m_kmh`, `guaiba_loc3_vento_v_10m_kmh`, `guaiba_loc4_vento_vel_10m_kmh`, `guaiba_loc4_vento_u_10m_kmh`, `guaiba_loc4_vento_v_10m_kmh`, `chuva_bacia_guaiba_mm`, `chuva_bacia_gravatai_mm`, `chuva_bacia_cai_mm`.

A coluna `cota_imputada` (opcional) marca as horas preenchidas. Com ela, o script avisa quando a cota usada na emissão não foi medida, e o monitoramento usa só horas medidas. São necessárias pelo menos as últimas **72 h** de dados, por causa dos acumulados de chuva.

O script calcula 102 variáveis a partir desses CSVs (tendências em 1 a 24 h, chuva acumulada em 6, 24 e 72 h e vento em seno/cosseno), todas só com valores até a hora da emissão.

## Uso

Nos exemplos, `--jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv` são os quatro CSVs; no PowerShell, escreva tudo numa linha só.

### Prever as próximas 36 h

```bash
python modelo_dms_36h.py prever --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --horizontes 6 12 24 36 --csv previsao.csv
```

- `--modelo arquivo.joblib` usa outro modelo (sem ele, a versão de produção do registro).
- `--horizontes 6 12 24 36` mostra só essas horas (a previsão é calculada para as 36).
- `--csv previsao.csv` salva a trajetória completa.

Exemplo de saída (emissão de 17/11/2026 20h). Nessa hora as cotas do dataset eram imputadas, e o script avisa que a previsão não deve ser usada para alerta:

```
Emissão: 2026-11-17 20:00:00  cota atual em Mauá: 86.7 cm  nível: normal  (modelo treinado até 2026-10-17 23:00:00)
  AVISO: a cota de jacui na hora da emissão é IMPUTADA.
  AVISO: a cota de sinos na hora da emissão é IMPUTADA.
  AVISO: a cota de taquari na hora da emissão é IMPUTADA.
  AVISO: a cota de maua na hora da emissão é IMPUTADA -> a previsão herda esse erro; não use para aviso.
  central passa de 259 cm em: nenhuma das 36 h
  q90 passa de 259 cm em: nenhuma das 36 h
         hora_prevista  central_cm  q90_cm
h
1  2026-11-17 21:00:00        86.5    88.2
6  2026-11-18 02:00:00        86.6    95.5
12 2026-11-18 08:00:00        90.1   105.2
24 2026-11-18 20:00:00       109.2   117.6
36 2026-11-19 08:00:00       112.6   128.6
```

### Uso em Python

```python
import joblib
from modelo_dms_36h import montar_features, prever

caminhos = {"jacui": "jacui.csv", "sinos": "sinos.csv", "taquari": "taquari.csv", "maua": "maua.csv"}
arquivo = "modelos/modelo_dms_36h_ate_17out2026.joblib"

# Trajetória completa de 36 h (DataFrame com hora_prevista, central_cm e q90_cm)
traj = prever(caminhos, arquivo)

# Ou um horizonte só
p = joblib.load(arquivo)
G, cota = montar_features(caminhos)
G = G[p["features"]]                       # mesma ordem de colunas do treino
t = G.index[G.notna().all(axis=1)][-1]     # última hora completa
x, c0 = G.loc[[t]], cota.loc[t]
q50 = c0 + p["modelos"][12][0.5].predict(x)[0]   # cota prevista em t+12 h (cm)
q90 = c0 + p["modelos"][12][0.9].predict(x)[0]   # limite superior em t+12 h (cm)
```

### Níveis de alerta

Calculados sobre a trajetória q90 das próximas 36 h:

| Nível | Condição |
| --- | --- |
| normal | q90 abaixo de 230 cm em todas as 36 h |
| **ATENÇÃO** | alguma hora da q90 ≥ 230 cm |
| **ALERTA** | alguma hora da q90 ≥ 259 cm |

O script também informa a partir de que hora a central (q50) e a q90 passam de 259 cm.

### Comandos

| Comando | O que faz | Saída |
| --- | --- | --- |
| `checar` | Confere os CSVs: colunas, horas faltando, horários repetidos, horas imputadas | tela; termina com erro se faltar coluna |
| `validar` | Treina até 2021 e mede o erro em 2022 (validação dos hiperparâmetros em uso) | `validacao_2022.csv` |
| `avaliar` | Teste walk-forward 2023–2026: cada ano previsto só com os anos anteriores | `avaliacao_dms.pkl` |
| `metricas` | Métricas por horizonte e por faixa, avisos por cheia e alarmes falsos do teste | 4 CSVs `dms_*` |
| `treinar` | Treina os 72 modelos (com `--ate`, só até a data) | `.joblib` |
| `registrar` | Guarda o modelo no registro de versões (`--producao` o põe em produção) | `modelos/registro.json` |
| `prever` | Trajetória das próximas 36 h | tela e `--csv` |
| `monitorar` | Erro dos últimos 30 dias com cota medida e deriva das entradas | 2 CSVs; código 1 se houver alerta |
| `atualizar` | Retreino com comparação contra a versão de produção | `comparacao_retreino.csv` e nova versão |
| `pipeline` | `checar` → `validar` → `avaliar` → `metricas` → `treinar` → [`registrar`] → `prever` | tudo na pasta `--pasta` |

### Rodar tudo em ordem

```bash
# Execução completa (~1 h 30 min em 2 núcleos)
python modelo_dms_36h.py pipeline --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --ate 2026-10-18 --pasta resultados

# Mesma execução, registrando o modelo final como nova versão de produção
python modelo_dms_36h.py pipeline --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --ate 2026-10-18 --pasta resultados --registrar --producao

# Uma etapa de cada vez
python modelo_dms_36h.py validar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --saida validacao_2022.csv
python modelo_dms_36h.py avaliar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --saida avaliacao_dms.pkl
python modelo_dms_36h.py metricas --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --avaliacao avaliacao_dms.pkl --pasta resultados
python modelo_dms_36h.py treinar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --ate 2026-10-18 --saida modelos/modelo_dms_36h_ate_17out2026.joblib
python modelo_dms_36h.py registrar --modelo modelos/modelo_dms_36h_ate_17out2026.joblib --producao --metricas_teste resultados/dms_metricas_por_horizonte.csv --metricas_validacao validacao_2022.csv
```

`--ate 2026-10-18` usa só as cotas-alvo até 17/10/2026 23h, antes do período em que a cota de Mauá do dataset é imputada. Os tempos são de uma máquina com 2 núcleos: validação cerca de 10 min, teste cerca de 50 min, treino cerca de 15 min.

### Monitoramento

```bash
python modelo_dms_36h.py monitorar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --pasta monitoramento
```

Refaz as previsões dos últimos 30 dias em que a cota de Mauá foi medida e grava `relatorio_monitoramento.csv` (erro por horizonte) e `deriva_entradas.csv` (deriva de cada entrada). Termina com código 1, o que faz o workflow mensal falhar e o GitHub avisar por e-mail, se houver algum destes alertas:

| Alerta | Regra (em `config.json`, seção `monitoramento`) |
| --- | --- |
| Erro alto | MAE de um horizonte acima de 1,5 vez o MAE do teste nesse horizonte (com pelo menos 24 horas avaliadas) |
| Faixa q90 estreita | menos de 80 % das horas abaixo da q90 |
| Deriva das entradas | PSI de uma das 20 entradas mais importantes acima do que 99 % das janelas de 30 dias do treino tiveram |

A deriva compara a janela com os mesmos meses dos outros anos do treino. O limite vem do próprio histórico porque uma janela de 30 dias pega uma situação só do rio, e o PSI fica alto até em meses normais. O relatório também mostra a porcentagem de horas com cada entrada fora da faixa vista no treino.

### Retreino

```bash
python modelo_dms_36h.py atualizar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv
```

1. Compara, nos últimos 3 meses com cota medida (e depois do fim do treino da versão de produção), a versão de produção com um candidato treinado só até o início desse período.
2. Treina o candidato final com todos os dados e o registra como nova versão.
3. Só o põe em produção com `--promover`, e apenas se o MAE não piorou. A decisão fica com uma pessoa.

Se a versão de produção foi treinada há menos de 7 dias da última cota medida, o comando avisa que não há dados novos e não faz nada.

### Configuração

`config.json` guarda os valores usados por todos os comandos (sem ele, valem os padrões do script). Os hiperparâmetros são fixos, sem busca automática:

| Chave | Valor | Significado |
| --- | --- | --- |
| `peso_subida` | 10 | peso das horas de subida de cheia no treino |
| `lgbm.n_estimators` | 500 | árvores por modelo |
| `lgbm.learning_rate` | 0,05 | taxa de aprendizado |
| `lgbm.num_leaves` | 31 | folhas por árvore |
| `lgbm.min_child_samples` | 50 | mínimo de horas por folha |
| `lgbm.subsample`, `lgbm.subsample_freq` | 0,8 e 1 | 80 % das horas, sorteadas a cada árvore |
| `lgbm.colsample_bytree` | 0,8 | 80 % das variáveis por árvore |
| `lgbm.random_state` | 0 | semente |
| `limiar_atencao_cm`, `limiar_alerta_cm` | 230 e 259 | níveis de aviso |
| `validacao.ano` | 2022 | ano de validação (treino até o ano anterior) |
| `teste.anos` | 2023 a 2026 | anos do teste walk-forward |
| `monitoramento` | ver acima | janela e regras de alerta |
| `retreino` | 3 meses, 7 dias | período de comparação e mínimo de dados novos |

### Registro de versões

`modelos/registro.json` guarda, para cada versão: arquivo, hash SHA-256, tamanho, período de treino, configuração, métricas de validação e teste, data do registro, status e observação. A chave `producao` diz qual versão o `prever` e o `monitorar` usam por padrão. Hoje há uma versão:

| Versão | Arquivo | Treino | Status |
| --- | --- | --- | --- |
| v1 | `modelo_dms_36h_ate_17out2026.joblib` | 01/08/2018 a 17/10/2026 23h | produção |

O `.joblib` é um dicionário com `modelos` (`{h: {0.5: modelo_q50, 0.9: modelo_q90}}`, h = 1 a 36), `features` (as 102 colunas, na ordem do treino), `horizontes`, `quantis`, `peso_subida`, `limiar_atencao_cm`, `limiar_alerta_cm`, `treinado_de`, `treinado_ate` e `versoes` (lightgbm, pandas e numpy). Os modelos treinados pelo script atual também guardam a `config` usada.

## Testes

```bash
pip install pytest
pytest -q tests
```

Os testes usam dados sintéticos criados na hora, então não dependem dos CSVs reais, e levam alguns segundos. Eles conferem:

- que as features não usam dados do futuro (mudar os dados depois de t não muda as features até t);
- que há 102 features e que o alvo e o peso na subida seguem a regra;
- que a checagem acusa coluna faltando;
- que, na validação, nenhum alvo usado no treino é de 2022 em diante;
- que treinar, prever, validar, registrar e monitorar funcionam e gravam o que devem;
- que o PSI é perto de zero para distribuições iguais e alto para distribuições diferentes.

Para testar o fluxo inteiro com os dados reais em cerca de 30 s (os resultados não valem como modelo):

```bash
python modelo_dms_36h.py pipeline --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv --pasta teste --teste_rapido --registrar --registro teste/registro.json
```

No GitHub, o workflow `ci.yml` roda os testes e esse modo rápido a cada push e pull request, e o `monitoramento.yml` roda o `monitorar` todo dia 1º às 9h (horário de Brasília) ou à mão, pela aba Actions.

## Ciclo de vida do modelo

Onde cada etapa de um pipeline de machine learning, na referência da IBM, está neste projeto:

| Etapa | Onde está |
| --- | --- |
| Objetivo, métricas de sucesso e riscos | Model card: Objetivo, Avaliação e Vieses, riscos e limitações |
| Coleta e pré-processamento | Pipeline dos dados (fora deste script) e comando `checar` |
| Análise exploratória e escolha do modelo | Notebook de análises (`analises_modelos_cota_maua.ipynb`) |
| Engenharia de features | `montar_features` (102 variáveis) |
| Divisão dos dados | Treino até 2021, validação em 2022, teste walk-forward 2023–2026 |
| Hiperparâmetros | Fixos e relatados em `config.json`, no registro e no model card; desempenho medido com `validar` |
| Treino e avaliação | `treinar`, `validar`, `avaliar` e `metricas` |
| Serialização | `.joblib`, identificado pelo SHA-256 no registro |
| Integração | Linha de comando e função Python |
| Monitoramento | `monitorar` e o workflow mensal |
| Atualizações | `atualizar`, com promoção manual |
| Conformidade | Model card: Ética, privacidade e LGPD |
| Versionamento, testes e CI | Git, `modelos/registro.json`, `tests/` e `ci.yml` |

## Model card

O model card descreve para que o modelo serve, quando pode ou não ser usado, como foi treinado e avaliado, seu desempenho, limitações e riscos, e os cuidados com ética, privacidade e LGPD.

### Resumo

| Ponto | Resposta curta | Seção |
| --- | --- | --- |
| Para que o modelo foi desenvolvido | Prever, hora a hora e até 36 h, o nível do Guaíba no Cais Mauá e avisar quando ele pode passar de 230 cm ou de 259 cm, para dar mais tempo de preparação antes de uma cheia | **Objetivo** |
| Quais dados foram usados | Quatro séries horárias (Mauá, Jacuí, Sinos e Taquari) de 08/2018 a 10/2026, coletadas da API da ANA e do Open-Meteo, concatenadas por estação e com as falhas preenchidas e marcadas | **Detalhes do treinamento → Dados de treinamento → Pipeline dos dados** |
| Como foi treinado e avaliado | 72 modelos LightGBM quantílicos, com peso 10 nas horas de subida de cheia; validação walk-forward anual de 2023 a 2026 (34.004 emissões) | **Procedimento de treinamento** e **Avaliação** |
| Qual é o desempenho | Erro médio de 4,4 cm em 6 h a 11,2 cm em 36 h, cerca de 30 % menor que o de repetir a cota atual; Alerta antes das 7 cheias de 2023 a 2026 | **Avaliação → Resultados** |
| Limitações, vieses e riscos | Fica abaixo do rio nas subidas; poucas cheias no treino; 22 % da cota de Mauá imputada; aviso curto em subidas muito rápidas | **Vieses, riscos e limitações** |
| Quando pode ou não ser usado | Como apoio à decisão, com a cota medida na entrada e revisão humana; nunca como alerta oficial automático | **Usos** |
| Ética, privacidade e LGPD | Não usa dados pessoais; respeita as licenças das fontes; cuidados com a segurança das pessoas e a comunicação da incerteza | **Ética, privacidade e LGPD** |

### Objetivo

#### Para que o modelo foi desenvolvido

O modelo foi desenvolvido para prever, a cada hora, o nível do Guaíba no Cais Mauá nas 36 horas seguintes e avisar com antecedência quando ele pode passar dos níveis de Atenção (230 cm) e Alerta (259 cm). O objetivo é dar a equipes técnicas mais tempo para se preparar para uma cheia, com uma previsão que se atualiza toda hora e mostra a incerteza.

**Motivação.** O nível em Mauá depende da água que chega do Jacuí, do Taquari, do Sinos, do Caí e do Gravataí, e do vento sobre o Guaíba. Uma cheia leva de horas a dias para descer as bacias, e esse tempo pode ser usado para prever o que vem. A cheia de maio de 2024, a maior já registrada em Porto Alegre, mostrou o custo de ter pouco tempo de aviso.

**O que orientou as escolhas do projeto:**

1. **Previsão hora a hora até 36 h**, com um modelo para cada horizonte (estratégia DMS), para que o erro de uma hora não passe para as seguintes.
2. **Errar menos nas subidas de cheia**, quando o erro custa mais. Por isso essas horas têm peso 10 no treino.
3. **Mostrar a incerteza**: além da mediana (q50), um limite superior (q90), usado nos avisos para errar para o lado da segurança.
4. **Usar só dados e código abertos**, para que qualquer pessoa possa conferir e reproduzir o resultado.

O modelo **não** foi feito para substituir a previsão hidrológica oficial nem para emitir alertas à população por conta própria.

### Detalhes do modelo

#### Descrição do modelo

São 72 modelos LightGBM de regressão quantílica, um para cada horizonte (1 a 36 h) e quantil (0,5 e 0,9), na estratégia DMS (*direct multi-step*): cada hora futura é prevista diretamente a partir da hora atual, sem reaproveitar previsões anteriores. Cada modelo prevê a variação da cota até t+h; a cota prevista é a cota atual mais essa variação. As horas de subida de cheia têm peso 10 no treino.

- **Desenvolvido por:** Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach
- **Financiado por:** sem financiamento
- **Compartilhado por:** os mesmos autores
- **Tipo de modelo:** gradient boosting de árvores (LightGBM) com regressão quantílica, para previsão de série temporal tabular
- **Idioma(s):** não se aplica (entradas e saídas numéricas); documentação em português
- **Licença:** MIT (código e modelo; para os dados, ver **Ética, privacidade e LGPD → Licenças e crédito das fontes**)
- **Ajustado a partir de:** não se aplica (treinado do zero)

#### Fontes do modelo

- **Repositório:** https://github.com/kewe-mphys/poaflood
- **Artigo:** não há
- **Demonstração:** não há

### Usos

#### Uso direto: quando o modelo pode ser usado

Como **apoio à decisão** no monitoramento da cota do Guaíba em Mauá: previsão hora a hora até 36 h e triagem de risco (Atenção e Alerta) por equipes técnicas, em paralelo aos sistemas oficiais. Também para pesquisa e ensino.

Uma previsão só deve ser usada se **todas** estas condições valerem:

- A cota de Mauá na hora da emissão foi **medida** pela telemetria da ANA, e não imputada (o comando `prever` avisa quando não foi).
- Os quatro CSVs estão completos até a hora da emissão. Se faltar alguma entrada, o modelo recua até a última hora completa, e a previsão fica atrasada.
- A cota atual está dentro do que o modelo viu no treino (até 511 cm) e a estação não mudou de lugar nem de referência de régua.
- O horizonte é de até 36 h.
- Uma pessoa com formação em hidrologia revisa a previsão antes de qualquer decisão.

#### Uso a jusante

- Painéis de monitoramento que mostrem a trajetória prevista e a faixa até a q90.
- Comparação com outros modelos (hidrológicos ou de aprendizado de máquina) em pesquisa.
- Base para modelos que incluam previsão de chuva ou correção conformal da q90.

#### Usos fora do escopo: quando o modelo não deve ser usado

- Emitir alerta oficial automaticamente, sem revisão humana.
- Servir de única base para evacuar áreas, fechar comportas ou divulgar avisos à população.
- Prever além de 36 h, ou para outras estações e trechos do rio.
- Rodar com a cota de Mauá ou dos rios **imputada ou estimada** na hora da emissão: o erro da entrada passa para toda a trajetória.
- Rodar com entradas de outra fonte, unidade ou frequência (por exemplo, cota em metros ou dados diários) sem retreinar.
- Rodar depois de mudanças na estação, na régua ou nas obras de proteção contra cheias sem reavaliar o modelo.
- Cheias muito acima do histórico (máximo de 511 cm, em maio de 2024): o modelo não extrapola bem.
- Tratar a q90 como garantia: nas subidas de cheia ela fica acima da cota real em só 43 a 57 % das horas.
- Decidir quais bairros ou pessoas recebem aviso: o modelo prevê o nível num único ponto.

### Vieses, riscos e limitações

#### Limitações

- **Atraso nas subidas:** nas subidas de cheia a previsão fica abaixo do rio, e o atraso cresce com o horizonte (viés de −7 cm em 6 h e −15 cm em 36 h). O modelo só vê a chuva que já caiu; não usa previsão de chuva.
- **Subidas muito rápidas:** na cheia de maio de 2024, o Alerta saiu só 8 h antes de a cota passar de 259 cm, e o erro médio em 36 h nessa cheia foi de cerca de 60 cm.
- **Um único ponto:** o modelo prevê só a régua de Mauá. Ele não diz o que acontece em cada bairro nem a extensão da área alagada.
- **Dependência da entrada:** em 17/11/2026, com a cota de Mauá imputada na entrada (86,7 cm, contra 78 cm medidos), a trajetória ficou cerca de 14 cm acima do rio.
- **Sem tratamento de dados ausentes:** se faltar alguma entrada, a emissão recua até a última hora completa.
- **Validade no tempo:** mudanças no leito, nas estações ou nas obras de proteção podem alterar a relação que o modelo aprendeu. Ele precisa ser reavaliado com o tempo.

#### Vieses

- **Poucas cheias:** a cota passou de 259 cm em 9 ocasiões no treino, e só um evento passou de 350 cm. O modelo aprende pouco sobre cheias grandes.
- **Viés para baixo nas subidas:** é sistemático (ver acima). O peso 10 reduziu esse viés, mas não o eliminou.
- **Dados imputados:** 22 % das horas da cota de Mauá e 43 % das da cota do Jacuí no período de treino foram preenchidas por modelos, não medidas (66 % da cota de Mauá em 2024). As métricas também foram medidas contra essa série parcialmente imputada. Numa auditoria feita com o modelo anterior, de 8 h, o erro medido só nas horas com alvo medido (4,9 cm) ficou próximo ao de todas as horas (5,0 cm).
- **Escolhas testadas no período de avaliação:** o valor do peso nas subidas (1, 5 ou 10) foi escolhido comparando resultados no mesmo walk-forward de 2023 a 2026 usado para avaliar. Por isso as métricas podem ser um pouco otimistas.

#### Riscos

- **Aviso tarde demais (falso negativo):** expõe pessoas e bens. É o erro mais grave, e aconteceu em parte em maio de 2024 (Alerta só 8 h antes).
- **Alarmes falsos (falso positivo):** 8 episódios de Alerta falso e 19 de Atenção falsa entre 2023 e 17/11/2026. Muitos alarmes falsos desgastam a confiança nos avisos.
- **Excesso de confiança:** números com casa decimal parecem mais certos do que são. A q90 fica acima da cota real em cerca de 89 % de todas as horas, mas em só 43 a 57 % das horas de subida.
- **Uso fora de contexto:** uma previsão repassada sem as ressalvas pode ser tomada como aviso oficial.

#### Recomendações

1. Emitir previsão só com a cota de Mauá medida (telemetria da ANA) na hora da emissão; com entrada imputada, não emitir ou marcar como não confiável.
2. Rodar em paralelo aos sistemas oficiais (modo sombra) e com revisão de um hidrólogo antes de qualquer uso em alertas oficiais.
3. Mostrar sempre a faixa até a q90, a hora da emissão e o aviso de que a previsão é experimental.
4. Aumentar a margem da q90 nas subidas com correção conformal por situação.
5. Incluir previsão de chuva por bacia para os horizontes de 12 a 36 h.
6. Retreinar com peso zero ou reduzido nas horas imputadas e reavaliar a cada nova cheia.

### Ética, privacidade e LGPD

#### Dados pessoais e LGPD

- A LGPD (Lei nº 13.709/2018) trata de dados pessoais, que o art. 5º, I, define como informação relacionada a pessoa natural identificada ou identificável.
- **Os dados de treino e as previsões não têm dados pessoais.** São medidas de nível, vazão, chuva e clima em estações e bacias, sem relação com nenhuma pessoa. Treinar e usar o modelo, portanto, não envolve tratamento de dados pessoais.
- O modelo roda na máquina de quem o usa e não envia nem coleta dados.
- Os únicos dados pessoais do projeto são os nomes dos autores, publicados por eles como crédito de autoria neste card e no repositório.
- **Arquivos gerados:** o script do modelo grava só a checagem dos dados, métricas, previsões, relatórios de monitoramento, o registro de versões e o modelo, e esses arquivos não guardam nome de usuário nem caminhos de pastas locais. Ferramentas de registro de experimentos costumam gravar essas duas coisas; se alguma for usada, confira os registros antes de publicá-los.
- **Credenciais:** se a coleta usar chave ou token de alguma API, a chave fica fora do código e dos arquivos publicados (por exemplo, numa variável de ambiente).
- **Uso futuro:** se o modelo for ligado a dados de pessoas (cadastro de moradores de áreas de risco, envio de alertas por telefone, localização), a LGPD passa a valer para esse tratamento. Será preciso uma base legal (art. 7º) e seguir os princípios da lei (art. 6º), como finalidade definida e coleta só do necessário.

#### Licenças e crédito das fontes

- **ANA:** cota, vazão e chuva das estações telemétricas da rede hidrometeorológica da ANA, que são dados públicos. A ANA deve ser citada como fonte.
- **Open-Meteo:** os dados da API são licenciados sob CC BY 4.0, que exige crédito à fonte (por exemplo, "Weather data by Open-Meteo.com"). O uso gratuito da API é só para fins não comerciais; um uso comercial exige o plano pago.
- **INMET:** a chuva da estação A882 (Teutônia), usada para completar a série do Taquari, é dado público do INMET, que deve ser citado como fonte.
- A licença MIT vale para o código e para o modelo. Os CSVs publicados junto continuam sujeitos às condições das fontes, com o crédito acima.

#### Segurança, responsabilidade e equidade

- **Supervisão humana:** o modelo é uma ferramenta de apoio. Avisos à população e decisões de proteção cabem aos órgãos oficiais, como a Defesa Civil.
- **Erros com pesos diferentes:** um aviso atrasado pode custar vidas, e um alarme falso custa confiança. Por isso os avisos usam a q90, que erra para o lado da segurança, mas isso não basta nas subidas muito rápidas.
- **Comunicação da incerteza:** toda previsão mostrada a alguém deve trazer a faixa até a q90, a hora da emissão, se a entrada foi imputada e o aviso de que é experimental.
- **Equidade:** o mesmo nível em Mauá afeta cada bairro de um jeito. Áreas baixas ou fora do sistema de proteção contra cheias podem ser atingidas antes dos limiares usados aqui. O modelo não serve para decidir quem recebe aviso.
- **Transparência:** o código é aberto (MIT), os dados trazem colunas que dizem de onde veio cada valor, as métricas são fora da amostra, as limitações estão neste card e cada versão do modelo fica registrada com o hash do arquivo. Os CSVs dizem por qual etapa do pipeline dos dados passou cada valor, e o script do modelo refaz a validação, o treino e a previsão a partir deles.
- **Manutenção:** o comando `monitorar` (todo mês, pelo GitHub Actions) compara o erro recente com o do teste e avisa se piorar ou se as entradas mudarem; o `atualizar` retreina e compara com a versão de produção, que só muda com a decisão de uma pessoa; cada versão fica em `modelos/registro.json`. Reavaliar também depois de cada cheia.

### Detalhes do treinamento

#### Dados de treinamento

Quatro séries horárias, de 01/08/2018 00h a 17/10/2026 23h:

| Arquivo | Estação (código ANA) | Variáveis usadas |
| --- | --- | --- |
| maua.csv | Cais Mauá, Porto Alegre (87450004) | cota, chuva da ANA, precipitação, pressão, vento, umidade do solo, vento no Guaíba em dois pontos, chuva das bacias do Guaíba, Gravataí e Caí |
| jacui.csv | Jacuí (85900000) | cota, vazão, clima, chuva da bacia do Jacuí |
| sinos.csv | Sinos (87382000) | cota, vazão, clima, chuva da bacia do Sinos |
| taquari.csv | Taquari (86510000) | cota, vazão, clima, chuva da bacia do Taquari |

##### Pipeline dos dados

Os quatro CSVs saem de um pipeline de dados feito pelos autores antes do modelo, em cinco etapas:

1. **Coleta.** Da API da ANA vêm a cota, a vazão e a chuva das estações telemétricas, com os campos de controle da própria ANA onde existem (cota do sensor e cota adotada, com seus status; em Mauá, também a cota manual). Do Open-Meteo vêm as colunas `clima_*` (precipitação, temperatura, umidade do ar, pressão, vento e umidade do solo) no ponto de cada estação, o vento sobre o Guaíba em dois pontos e a chuva média de cada bacia.
2. **Concatenação por estação.** Tudo vai para uma grade horária única, de 01/08/2018 00h a 17/11/2026 20h (72.741 horas), em um CSV por estação.
3. **Controle de qualidade.** Valores suspeitos são marcados ou corrigidos: deslocamentos do sensor e picos isolados na vazão do Sinos, leituras suspeitas da ANA no Taquari e falhas longas marcadas no Jacuí.
4. **Preenchimento das falhas**, com um método para cada situação:
   - **Cota:** interpolação nas falhas curtas (linear ou PCHIP); estação vizinha (em Mauá, a estação do Gasômetro, com uma reta calibrada); curva-chave inversa, a partir da vazão (Sinos); regressão (Taquari); e modelos de gradient boosting (HGB).
   - **Vazão:** curva-chave a partir da cota (Jacuí e Sinos), regressão (Taquari), interpolação e, no Sinos, um modelo com variáveis do Open-Meteo.
   - **Chuva:** Open-Meteo no ponto da estação, com um fator de ajuste (por exemplo, ×1,108 no Jacuí); a estação A882 do INMET (Teutônia) no Taquari; regressão; zero em falhas curtas (Jacuí); e redistribuição do acumulado (Sinos).
5. **Marcação da origem.** Cada valor guarda de onde veio: `*_origem` (observado, interpolado, estação vizinha, curva-chave, regressão ou modelo), `*_metodo` (o método exato), `*_imputada` (1 = preenchido) e `linha_imputada` (alguma variável daquela hora foi preenchida).

Depois disso, o `modelo_dms_36h.py` prepara os dados para o modelo: o comando `checar` confere colunas, horas faltando, horários repetidos e o quanto foi preenchido, e a função `montar_features` calcula as 102 variáveis (ver **Pré-processamento**).

Os quatro CSVs (maua.csv, jacui.csv, sinos.csv e taquari.csv) são publicados junto com o modelo, com todas essas colunas de origem.

**Horas imputadas** (preenchidas, não medidas), em % das horas da cota no período de treino:

| Estação | Total | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (até 17/10) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mauá | 22 % | 34 % | 0 % | 1 % | 1 % | 1 % | 66 % | 45 % | 34 % |
| Jacuí | 43 % | 1 % | 92 % | 65 % | 9 % | 27 % | 30 % | 54 % | 92 % |
| Sinos | 3 % | 5 % | 4 % | 0 % | 1 % | 12 % | 4 % | 0 % | 0 % |
| Taquari | 2 % | 2 % | 6 % | 1 % | 0 % | 3 % | 3 % | 0 % | 0 % |

**Cheias no treino:** a cota passou de 259 cm em 27/06/2019, 11/07/2020, 14/09/2023, 18/09/2023, 19/11/2023, 02/05/2024, 19/06/2024, 21/06/2025 e 31/07/2026.

#### Procedimento de treinamento

##### Pré-processamento

- 102 variáveis por hora, todas calculadas só com valores até a hora t.
- Rios: cota, vazão, pressão, vento (velocidade, rajada e direção em seno e cosseno), umidade do solo (0–7 e 7–28 cm) e chuva média da bacia.
- Mauá: as mesmas variáveis meteorológicas, mais a chuva da ANA (contador convertido em chuva por hora) e o vento no Guaíba (velocidade e componentes u e v).
- Derivadas: variação em 1, 3, 6, 12 e 24 h da cota de Mauá, da cota dos rios e da vazão dos rios; chuva acumulada em 6, 24 e 72 h nas seis bacias.
- Excluídas por decisão de projeto: as colunas `solo_estacao`.
- Alvo do horizonte h: cota(t+h) − cota(t). Peso 10 nas horas com cota em t+h entre 150 e 350 cm e subida de pelo menos 5 cm desde t; peso 1 nas demais.

##### Hiperparâmetros de treinamento

- **Regime de treino:** CPU, precisão fp64 (float64).
- **Objetivo:** `quantile` (perda pinball), α = 0,5 e α = 0,9.
- **Árvores:** 500, taxa de aprendizado 0,05, 31 folhas, mínimo de 50 amostras por folha.
- **Amostragem:** 80 % das horas (sorteadas a cada árvore) e 80 % das features por árvore.
- **Semente:** 0.
- Os mesmos valores nos 72 modelos.
- Fixos, sem busca automática: ficam em `config.json` e no registro de versões (`modelos/registro.json`), e o comando `validar` mede o desempenho deles na validação de 2022.

##### Velocidade, tamanhos e tempos

- Treino dos 72 modelos: cerca de 15 min em 2 núcleos de CPU.
- Horas de treino por horizonte: 71.975 (1 h) a 71.940 (36 h); horas com peso 10: 261 (1 h), 3.339 (12 h) e 4.797 (36 h).
- Arquivo do modelo: 43 MB.
- Previsão de uma trajetória de 36 h: menos de 1 s, mais a leitura dos CSVs.

### Avaliação

#### Dados de teste, fatores e métricas

##### Dados de teste

Os dados são divididos em três períodos: **treino** (de 08/2018 até o fim do ano anterior ao previsto), **validação** (2022, com treino até 2021, usada só para relatar o desempenho dos hiperparâmetros em uso) e **teste** (2023 a 2026), que não entra em nenhuma escolha.

O teste é um **walk-forward anual com janela expansiva**: cada ano de 2023 a 2026 (até 17/11/2026) foi previsto por modelos da mesma configuração treinados só com os anos anteriores, a partir de 08/2018. Foram 34.004 emissões, cada uma com 36 horizontes. O arquivo deste card foi conferido também com a cota medida de 17 a 19/11/2026.

##### Fatores

- Horizonte (1 a 36 h).
- Situação do rio: horas de subida de cheia (cota real em t+h entre 150 e 350 cm e pelo menos 5 cm acima da cota na emissão) e faixas de cota.
- Eventos: cada cheia em que a cota passou de 259 cm.

##### Métricas

- **MAE e RMSE (cm)**, comparados à persistência (repetir a cota atual).
- **R² da variação:** quanto da subida ou descida o modelo explica (zero = persistência). O R² do nível fica entre 0,95 e 1,00 até para a persistência e não é usado para comparar.
- **Viés:** previsto − real; negativo = abaixo do rio.
- **Cobertura da q90:** % de horas com a cota real abaixo da q90 (meta: cerca de 90 %).
- **Avisos:** antecedência antes de a cota passar de 259 cm e número de alarmes falsos.

#### Resultados

| Horizonte | MAE | RMSE | R² da variação | MAE da persistência | MAE na subida | Viés na subida | Cobertura da q90 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 h | 1,1 cm | 2,2 cm | 0,27 | 1,5 cm | 3,8 cm | −3,6 cm | 89 % |
| 6 h | 4,4 cm | 6,5 cm | 0,50 | 6,6 cm | 7,9 cm | −7,1 cm | 89 % |
| 12 h | 6,7 cm | 9,5 cm | 0,52 | 10,1 cm | 10,2 cm | −8,0 cm | 89 % |
| 24 h | 8,9 cm | 12,9 cm | 0,44 | 12,2 cm | 14,8 cm | −11,8 cm | 90 % |
| 36 h | 11,2 cm | 16,0 cm | 0,47 | 16,2 cm | 18,1 cm | −15,1 cm | 90 % |

**RMSE por faixa da cota real:**

| Faixa | 6 h | 12 h | 24 h | 36 h |
| --- | --- | --- | --- | --- |
| < 100 cm | 5,7 cm | 8,3 cm | 10,2 cm | 12,4 cm |
| 100–150 cm | 7,3 cm | 10,5 cm | 13,1 cm | 15,2 cm |
| 150–200 cm | 6,5 cm | 9,8 cm | 14,9 cm | 18,5 cm |
| 200–259 cm | 7,2 cm | 10,2 cm | 14,6 cm | 17,3 cm |
| 259–350 cm | 6,7 cm | 11,3 cm | 17,8 cm | 22,9 cm |
| ≥ 350 cm (só maio/2024) | 7,2 cm | 14,0 cm | 29,8 cm | 47,3 cm |

**Avisos antes de a cota passar de 259 cm:**

| Cheia | Atenção (q90 ≥ 230) | Alerta (q90 ≥ 259) | q50 ≥ 259 |
| --- | --- | --- | --- |
| 14/09/2023 05h | 72 h antes | 23 h antes | 7 h antes |
| 18/09/2023 12h | 72 h antes | 72 h antes | 48 h antes |
| 19/11/2023 16h | 72 h antes | 50 h antes | 40 h antes |
| 02/05/2024 06h | 16 h antes | 8 h antes | 8 h antes |
| 19/06/2024 22h | 71 h antes | 46 h antes | 42 h antes |
| 21/06/2025 03h | 52 h antes | 41 h antes | 39 h antes |
| 31/07/2026 21h | 65 h antes | 16 h antes | 9 h antes |

A antecedência foi medida até 72 h; valores de 72 h refletem o rio já alto por dias. Alarmes falsos de 01/01/2023 a 17/11/2026: 19 episódios de Atenção, 8 de Alerta e 4 da q50 ≥ 259.

**Conferência com dados reais (emissão de 17/11/2026 20h, 28 horas):** com a cota medida de Mauá na entrada, o modelo errou em média 3,7 cm (RMSE 5,0 cm, erro máximo 12,5 cm), contra 5,8 cm da persistência, e a cota real ficou abaixo da q90 em todas as horas.

##### Resumo

O modelo erra cerca de 30 % menos que a persistência em todos os horizontes (4,4 cm em 6 h, 11,2 cm em 36 h) e deu Alerta antes das 7 cheias de 2023 a 2026. Nas subidas de cheia, porém, fica sempre abaixo do rio, e o aviso foi curto (8 h) na subida mais rápida do histórico (maio de 2024).

### Exame do modelo

As contribuições de cada variável podem ser obtidas com `predict(x, pred_contrib=True)` do LightGBM (valores SHAP). Na previsão de 17/11/2026 20h, por exemplo, a subida prevista para 24 h veio principalmente da queda recente da cota de Mauá (recuperação esperada), da pressão atmosférica baixa nas estações e da direção do vento.

### Impacto ambiental

- **Tipo de hardware:** CPU (máquina virtual com 2 núcleos e 8 GB de RAM)
- **Horas usadas:** cerca de 0,25 h para o treino final; cerca de 1 h para a validação walk-forward
- **Provedor de nuvem:** ambiente de computação em nuvem genérico
- **Região:** não informada
- **Carbono emitido:** não estimado; desprezível pela escala do treino

### Especificações técnicas

#### Arquitetura e objetivo

72 regressores LightGBM (`LGBMRegressor`, gradient boosting de árvores), um por horizonte e quantil, com perda pinball (quantis 0,5 e 0,9) e pesos por amostra. Saída: cota prevista = cota atual + variação prevista.

#### Infraestrutura de computação

##### Hardware

CPU comum; não precisa de GPU. 8 GB de RAM são suficientes para treino e previsão.

##### Software

Python 3.13.18 (funciona a partir do 3.11), lightgbm 4.7.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, joblib 1.6.0.

### Glossário

- **Cota:** nível da água lido na régua da estação, em cm.
- **Persistência:** previsão que repete a cota atual; serve de referência mínima.
- **DMS (direct multi-step):** um modelo para cada horizonte, cada um prevendo direto da hora atual.
- **q50 / q90:** mediana e percentil 90 previstos; a q90 é o limite superior usado nos avisos.
- **Perda pinball:** função de erro que faz o modelo prever um quantil em vez da média.
- **Walk-forward:** validação em que cada período é previsto só com modelos treinados no passado.
- **Horas de subida:** horas com a cota real entre 150 e 350 cm e pelo menos 5 cm acima da cota na emissão.
- **Imputação:** preenchimento de dados ausentes por interpolação, regressão ou modelo.
- **Falso negativo / falso positivo:** cheia sem aviso a tempo / aviso sem cheia.
- **LGPD:** Lei Geral de Proteção de Dados Pessoais (Lei nº 13.709/2018).

## Crédito das fontes de dados

- **ANA — Agência Nacional de Águas e Saneamento Básico:** cota, vazão e chuva das estações telemétricas Cais Mauá (87450004), Jacuí (85900000), Sinos (87382000) e Taquari (86510000), da rede hidrometeorológica nacional. Dados públicos.
- **Open-Meteo:** precipitação, temperatura, umidade, pressão, vento, umidade do solo, vento sobre o Guaíba e chuva média das bacias. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, sob a licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados foram transformados neste projeto: médias por bacia, acumulados, preenchimento de falhas e fatores de ajuste da chuva. Referência: Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **INMET — Instituto Nacional de Meteorologia:** chuva da estação automática A882 (Teutônia), usada para completar a série do Taquari. Dados públicos.

## Licença

- **Código e modelo:** licença MIT (arquivo [`LICENSE`](../LICENSE) na raiz do repositório).
- **Dados (os quatro CSVs):** seguem as condições das fontes acima. Os dados do Open-Meteo exigem o crédito à fonte (CC BY 4.0), e o uso gratuito da API deles é só para fins não comerciais; para coletar dados num uso comercial, é preciso o plano pago. Cite a ANA e o INMET como fontes.

## Como citar

Não há artigo publicado. Sugestão para citar o repositório:

```bibtex
@software{poaflood_2026,
  author = {Pôrto, Gabriel and Jacobi, Gabriel and Ecker, Kauã and Abreu, João Pedro and Dutra, João Victor and Angelo, Jean and Kondach, Gabriel},
  title  = {poaflood: previsão da cota do Guaíba em Mauá com LightGBM},
  year   = {2026},
  url    = {https://github.com/kewe-mphys/poaflood}
}
```

Pôrto, G., Jacobi, G., Ecker, K., Abreu, J. P., Dutra, J. V., Angelo, J., & Kondach, G. (2026). *poaflood: previsão da cota do Guaíba em Mauá com LightGBM* [Software]. https://github.com/kewe-mphys/poaflood

## Autores e contato

Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach.

Dúvidas, erros e sugestões: abra uma *issue* em https://github.com/kewe-mphys/poaflood/issues.
