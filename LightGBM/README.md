# Previsão da cota do Guaíba em Mauá — LightGBM, 1 a 36 h

[![CI](https://github.com/kewe-mphys/poaflood/actions/workflows/ci.yml/badge.svg)](https://github.com/kewe-mphys/poaflood/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

O **Rapture** é um modelo que, a cada hora, prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes. Para cada hora prevista, devolve a mediana (q50) e um limite superior (q90), e indica o nível de aviso: normal, Atenção (q90 ≥ 230 cm) ou Alerta (q90 ≥ 259 cm).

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
    ├── README.md                      # este arquivo
    ├── model-card-rapture.md          # model card do modelo (Rapture)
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

Quatro CSVs horários, na pasta `LightGBM`, publicados junto com o modelo: `jacui.csv`, `sinos.csv`, `taquari.csv` e `maua.csv` (de 14 a 22 MB cada). Eles saem do pipeline dos dados (coleta na API da ANA e no Open-Meteo, controle de qualidade, preenchimento de falhas e marcação da origem de cada valor), descrito no [model card](model-card-rapture.md#data-processing).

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
| Objetivo, métricas de sucesso e riscos | Model card (`model-card-rapture.md`): Description, Evaluation e Risks and Mitigations |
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
| Conformidade | Model card: Risks and Mitigations (privacidade, LGPD e licenças das fontes) |
| Versionamento, testes e CI | Git, `modelos/registro.json`, `tests/` e `ci.yml` |

## Model card

O model card deste modelo, o **Rapture**, está em [`model-card-rapture.md`](model-card-rapture.md). Ele segue o formato usado pelo grupo: informações do modelo, dados, implementação e distribuição, avaliação, uso pretendido e limitações, e riscos e mitigações (com privacidade, LGPD e licenças das fontes).

| Ponto | Resumo | Seção do model card |
| --- | --- | --- |
| Para que serve | Prever, hora a hora e até 36 h, a cota do Guaíba no Cais Mauá e avisar quando a q90 passa de 230 cm (Atenção) ou 259 cm (Alerta) | Model Information |
| Dados | Quatro séries horárias da ANA, do Open-Meteo e do INMET, de 08/2018 a 10/2026, com as falhas preenchidas e marcadas | Model Data |
| Treino e avaliação | 72 modelos LightGBM quantílicos, peso 10 na subida; validação em 2022; teste walk-forward 2023–2026 (34.004 emissões) | Model Data e Evaluation |
| Desempenho | MAE de 4,4 cm em 6 h a 11,2 cm em 36 h, cerca de 30 % abaixo da persistência; Alerta antes das 7 cheias de 2023 a 2026 | Evaluation |
| Quando usar | Apoio à decisão, com a cota medida na entrada e revisão humana; nunca como alerta oficial automático | Intended Usage and Limitations |
| Limitações e riscos | Fica abaixo do rio nas subidas; aviso curto em subidas muito rápidas; poucas cheias e parte da cota imputada | Known Limitations e Risks and Mitigations |
| Ética, privacidade e LGPD | Sem dados pessoais; crédito e licenças das fontes; cuidados com a comunicação da incerteza | Risks and Mitigations |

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
