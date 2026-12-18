# Neptune — previsão da cota do Guaíba em Mauá com Ridge + GRU-D, 1 a 36 h

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU--D-orange)
![Status](https://img.shields.io/badge/status-experimental-yellow)

O **Neptune** prevê, a cada hora, a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes, **mesmo com sensores fora do ar**: os dados faltantes entram como estão (`NaN`), sem preenchimento prévio. Para cada hora prevista, devolve a média de um conjunto de 5 redes e o desvio-padrão entre elas.

O modelo tem três estágios: modelos físicos simples dos afluentes (Estágio 0), 36 regressões Ridge (Estágio 1) e 5 redes GRU-D que corrigem o resíduo do Ridge (Estágio 2), com perda de Sobolev $H^2$ homocedástica. Foi treinado com dados horários da ANA e do Open-Meteo de 02/08/2018 a 15/10/2023.

> **Atenção:** ferramenta experimental de apoio à decisão. Não substitui os avisos oficiais da Defesa Civil nem a análise de um hidrólogo. Ainda não há função de previsão para dados novos (veja [Prever com dados novos](#prever-com-dados-novos)).

## Onde fica cada arquivo

```
poaflood/
├── models/gru_d_neptune/
│   ├── README.md                          # este arquivo
│   ├── model-card-neptune.md              # model card
│   └── gru_d_homocedastic_sobolev         # modelo treinado (arquivo .pt do PyTorch, 19 MB)
├── src/
│   ├── gru_d/
│   │   ├── gru_d_train_and_test.py        # treino, avaliação e salvamento (notebook do Colab exportado)
│   │   └── GRUD_Regressor.py              # primeira versão do GRU-D (vazio, histórico)
│   └── data_cleaning/gru_d/
│       ├── tratamento_jacui_grud.py       # tratamento dos dados brutos de cada afluente
│       ├── tratamento_sinos_grud.py
│       ├── tratamento_taquari_grud.py
│       └── tratamento_guaíba_grud.py      # série combinada Mauá + Gasômetro (vazio no repositório)
├── data/
│   ├── raw/gru_d/                         # dados brutos da ANA (resultado_final_*.csv) e do Open-Meteo (openmeteo_*.xlsx, guaiba_ventos.csv)
│   └── processed/dataset_noimpute/        # dados horários tratados, sem imputação, lidos pelo treino
│       ├── guaiba.csv                     #   cota de Mauá combinada e vento sobre o Guaíba
│       ├── jacui.csv
│       ├── sinos.csv
│       ├── taquari.csv
│       └── maua_combinado_horario.csv     #   série combinada com a fonte de cada hora
├── docs/gru_d_docs/
│   ├── README_neptune.md                  # README original da pasta GRU-D (estrutura antiga)
│   ├── arquitetura_neptune.md             # diagrama e equações dos três estágios
│   ├── pipeline_neptune.md                # coleta, tratamento e variáveis
│   └── model_card_neptune.md              # cópia do model card
└── models/deprecated/gru_d/               # variantes anteriores (.pt) que não foram adiante
```

O arquivo `gru_d_homocedastic_sobolev` é o antigo `Modelos/hybrid_afluentes_sobolev_homoscedastic_latest.pt`, renomeado (SHA-256 `0296fd72c70ce62c…`, o mesmo do model card). Ele não tem extensão, mas abre normalmente com `torch.load`.

## Instalação

Python 3.10 ou mais novo. Para treinar, uma GPU NVIDIA (o código foi rodado no Google Colab); para ler o modelo e as previsões do teste, basta CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch numpy pandas scikit-learn==1.6.1 matplotlib optuna
pip install mlflow                 # opcional: registro dos experimentos
```

O arquivo de pesos foi salvo com o `scikit-learn 1.6.1`; use a mesma versão para evitar avisos ao carregar os Ridge e os *scalers*. A versão do PyTorch não ficou registrada. Para GPU, instale o PyTorch com CUDA pelo comando indicado em https://pytorch.org.

## Dados de entrada

O treino lê quatro CSVs horários de `data/processed/dataset_noimpute/`. A primeira coluna é a data e hora (`data_hora_local` no `guaiba.csv` e `Data_Hora_Medicao` nos outros):

| Arquivo | Colunas usadas |
| --- | --- |
| `guaiba.csv` | `Cota_Mauá_Combinada_Ajustada`, `vento3u`, `vento3v`, `vento4u`, `vento4v` (vento a 10 m em dois pontos sobre o Guaíba); `umidade3`, `vento3` e `vento4` são descartadas |
| `jacui.csv` | `cota_jacui`, `vazao_jacui`, `chuva_jacui`, `solo_jacui_0_7cm`, `solo_jacui_7_28cm` |
| `sinos.csv` | `cota_sinos`, `vazao_sinos`, `chuva_sinos_ana`, `chuva_sinos_om`, `solo_sinos_0_7cm`, `solo_sinos_7_28cm` |
| `taquari.csv` | `cota_taquari`, `vazao_taquari`, `chuva_taquari_ana`, `chuva_taquari_om`, `solo_taquari_0_7cm`, `solo_taquari_7_28cm` |

Falhas ficam vazias (`NaN`): o GRU-D usa a falta de dado como informação. Esses CSVs **não** são os mesmos do Rapture (que usa `data/processed/dataset_imputed/`). Eles saem dos scripts de `src/data_cleaning/gru_d/`, a partir de `data/raw/gru_d/`; o fluxo está em [`pipeline_neptune.md`](../../docs/gru_d_docs/pipeline_neptune.md).

O código calcula 69 variáveis (tensão do vento, umidade média do solo, chuva × solo, acumulados de chuva, variações de 3 e 6 h e defasagens pelo tempo de trânsito de cada afluente) e usa 56 delas.

## Uso

### Ler o modelo e as previsões do teste

O arquivo guarda o modelo e as previsões que ele fez no período de teste (22/04/2024 a 01/12/2026). A partir da raiz do repositório, isto reproduz o RMSE da cheia de maio de 2024 do model card:

```python
import numpy as np, pandas as pd, torch

pac = torch.load("models/gru_d_neptune/gru_d_homocedastic_sobolev",
                 map_location="cpu", weights_only=False)   # contém objetos do scikit-learn
p = pac["predicoes_teste"]
y_pred, y_true = p["y_pred_cota"], p["y_true_cota"]       # (22870, 36), cota em cm
datas = pd.DatetimeIndex(p["datas_test"])                  # hora de cada emissão

evento = (datas >= "2024-04-27") & (datas <= "2024-06-05")
for h in [1, 6, 12, 24, 36]:
    ok = evento & np.isfinite(y_true[:, h - 1])
    rmse = np.sqrt(np.mean((y_pred[ok, h - 1] - y_true[ok, h - 1]) ** 2))
    print(f"+{h:02d}h  RMSE maio/2024: {rmse:.2f} cm")    # 4.87, 7.99, 11.19, 14.66, 17.70
```

`weights_only=False` executa o código gravado no arquivo: use só a cópia deste repositório e confira o SHA-256 (`sha256sum models/gru_d_neptune/gru_d_homocedastic_sobolev`).

| Chave | O que é |
| --- | --- |
| `tipo_modelo` | `TributaryAttractor_Ridge_ResidualGRUD_SobolevH2Homoscedastic_Ensemble` |
| `modelos_afluentes`, `solo_bounds` | Estágio 0: parâmetros dos modelos chuva-saturação do Jacuí, Sinos e Taquari e limites de umidade do solo do treino |
| `ridge_models`, `ridge_alphas` | Estágio 1: os 36 Ridge e o α de cada horizonte |
| `state_dicts`, `log_vars_seeds` | Estágio 2: pesos das 5 redes `ResidualGRUD` e pesos aprendidos da perda de Sobolev |
| `best_params` | hiperparâmetros escolhidos pelo Optuna |
| `feature_cols`, `scalers`, `scaler_y`, `emp_mean_np` | as 56 variáveis, os `StandardScaler` das entradas e dos alvos e a média de cada entrada no treino |
| `predicoes_teste` | `y_pred_cota`, `y_std_cota`, `y_pred_ridge_cota`, `y_true_cota`, `cota_t_test`, `datas_test` |

### Treinar

`src/gru_d/gru_d_train_and_test.py` é a exportação de um notebook do Google Colab. O script principal são as **linhas 1 a 1896** (seções 0 a 5); o resto são células de avaliação e versões anteriores de cada experimento:

| Linhas | Parte | Roda como script? |
| --- | --- | --- |
| 1–1896 | Dados, variáveis, divisão, treino das variantes, avaliação, `.pt`, relatórios e MLflow | sim |
| 1898–2107 | Avaliação por evento (cheias, alarmes falsos, POD, FAR e CSI) a partir dos `.pt` | sim |
| 2109–2381 | Mesma avaliação com 4 critérios de evento (ablação) | sim |
| 2383–2565 | Ablação da perda e consulta ao MLflow | só no Colab |
| 2567–6913 | Células antigas e código comentado (histórico) | não (tem comandos `!pip`) |

Os caminhos no início do código ainda apontam para o Google Drive (`/content/drive/MyDrive/temp_ELD/GRU-D/...`). Para rodar com a estrutura atual do repositório, troque as duas constantes (linhas 78 e 79):

```python
BASE_PATH = "data/processed/dataset_noimpute"   # CSVs de entrada
SAVE_DIR  = "models/gru_d_neptune/novo"          # onde salvar o .pt e os relatórios
```

e rode, a partir da raiz do repositório:

```bash
head -n 1896 src/gru_d/gru_d_train_and_test.py > treinar_neptune.py                                          # Linux e macOS
# Get-Content src\gru_d\gru_d_train_and_test.py -TotalCount 1896 | Set-Content treinar_neptune.py -Encoding utf8   # PowerShell
python treinar_neptune.py
```

No Colab, basta copiar `data/processed/dataset_noimpute/` para `MyDrive/temp_ELD/GRU-D/Dataset` e colar as linhas 1 a 1896 numa célula com GPU. Sem GPU, o treino funciona, mas leva muito mais tempo.

Opções no início do código:

| Opção | Padrão | O que faz |
| --- | --- | --- |
| `RODAR_EXP_1A_HYBRID_BASE` | `True` | variante 1A: GRU-D com ramo linear, sem afluentes nem Ridge |
| `RODAR_EXP_2A_SOBOLEV_H1` | `True` | variante 2A: três estágios com perda de Sobolev $H^1$ |
| `RODAR_EXP_2B_SOBOLEV_H2` | `True` | variante 2B: Sobolev $H^2$ de pesos fixos |
| `RODAR_EXP_2C_SOBOLEV_H2_HOMO` | `True` | **Neptune** (2C): Sobolev $H^2$ homocedástica |
| `RODAR_OPTUNA_NO_2C` | `True` | busca de hiperparâmetros no 2C (20 tentativas, até 30 min) |
| `USAR_MLFLOW` | `True` | registra parâmetros, métricas e arquivos no MLflow (SQLite local) |

Para treinar só o Neptune, deixe `True` apenas `RODAR_EXP_2C_SOBOLEV_H2_HOMO`. Para repetir os hiperparâmetros publicados sem nova busca, use `RODAR_OPTUNA_NO_2C = False` e `PARAMS_RES_PADRAO = {"hidden": 48, "dropout": 0.15, "lr": 0.00196, "weight_decay": 0.00484, "batch": 512}`. A busca e a GPU tornam o resultado não determinístico.

Divisão dos dados: treino até 15/10/2023, validação de 19/10/2023 a 15/04/2024 e teste a partir de 19/04/2024, com intervalos de 108 h entre os blocos.

### Avaliar por evento

As linhas 1898 a 2107 contam as cheias do teste (cruzamentos de 250 e 300 cm), os alarmes falsos, POD, FAR, CSI e a antecedência mediana. Antes de rodar, aponte `SAVE_DIR` (linha 2092) para a pasta do `.pt` e o caminho `2C_sobolev_h2_homo` para `models/gru_d_neptune/gru_d_homocedastic_sobolev`.

### Prever com dados novos

Ainda não há função de previsão para dados novos. Para montar uma, é preciso calcular as 56 variáveis com o mesmo código do treino, aplicar os `scalers` do arquivo, gerar o atrator com os modelos dos afluentes (os *scalers* desse estágio, `scalers_afl_raw`, não foram salvos e precisam ser recalculados com os dados de treino), montar a janela de 72 h com máscara, Δt e LOCF, somar o Ridge à média das 5 redes e voltar para cm com o `scaler_y` e a cota atual.

## Desempenho

No teste (22.870 emissões, abril de 2024 a dezembro de 2026): RMSE de 7,9 cm em 6 h a 15,7 cm em 36 h; na cheia de maio de 2024, de 8,0 a 17,7 cm; detectou as 4 cheias acima de 250 cm do teste. Limitações: pior que a persistência em 1 h, fica abaixo do rio nas cheias, incerteza não calibrada e 9 alarmes falsos em 250 cm. Detalhes no [model card](model-card-neptune.md).

## Documentação

- [Model card](model-card-neptune.md)
- [Arquitetura](../../docs/gru_d_docs/arquitetura_neptune.md) e [pipeline dos dados](../../docs/gru_d_docs/pipeline_neptune.md)

## Crédito das fontes de dados

- **ANA:** cota, vazão e chuva das estações Cais Mauá (87450004), Jacuí (85900000), Sinos (87382000) e Taquari (86510000), e cota da régua do Gasômetro, usada para completar a de Mauá. Dados públicos.
- **Open-Meteo:** chuva, umidade do solo e vento a 10 m sobre o Guaíba. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Conversão Gasômetro → Mauá:** gradiente da lâmina d'água medido pelo satélite SWOT em Laipelt et al. (2025), *Geophysical Research Letters*, 52(2). https://doi.org/10.1029/2024GL111287
- **Método:** GRU-D de Che et al. (2018), *Scientific Reports* 8, 6085; perda com pesos aprendidos de Kendall, Gal e Cipolla (2018), CVPR.

## Autores

João Dutra, João Ritter, Jean Angelo, Gabriel Pôrto, Gabriel Kondach, Gabriel Jacobi e Kauã Ecker.
