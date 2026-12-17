# Previsão da cota do Guaíba em Mauá — Neptune (Ridge + GRU-D), 1 a 36 h

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU--D-orange)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

O **Neptune** é um modelo que, a cada hora, prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes, mesmo com sensores fora do ar: os dados faltantes entram como estão, sem preenchimento prévio. Para cada hora prevista, devolve a média de um conjunto de 5 redes e o desvio-padrão entre elas.

O modelo combina modelos físicos simples dos afluentes, 36 regressões Ridge e 5 redes GRU-D, treinados com dados horários da ANA e do Open-Meteo de 02/08/2018 a 15/10/2023.

> **Atenção:** ferramenta experimental de apoio à decisão. Não substitui os avisos oficiais da Defesa Civil nem a análise de um hidrólogo.

## Sumário

- [Início rápido](#início-rápido)
- [Estrutura da pasta](#estrutura-da-pasta)
- [Instalação](#instalação)
- [Dados de entrada](#dados-de-entrada)
- [Uso](#uso)
- [Ciclo de vida do modelo](#ciclo-de-vida-do-modelo)
- [Model card](#model-card)
- [Crédito das fontes de dados](#crédito-das-fontes-de-dados)
- [Licença](#licença)
- [Como citar](#como-citar)
- [Autores e contato](#autores-e-contato)

## Início rápido

```bash
git clone https://github.com/kewe-mphys/poaflood.git
cd poaflood/GRU-D
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install torch numpy pandas scikit-learn
```

Depois, abra o modelo treinado e veja o erro na cheia de maio de 2024 com o código de [Ler o modelo e as previsões do teste](#ler-o-modelo-e-as-previsões-do-teste). Para treinar de novo, veja [Treinar](#treinar).

## Estrutura da pasta

```
poaflood/
├── LICENSE                            # licença MIT
└── GRU-D/
    ├── README.md                      # este arquivo
    ├── model-card-neptune.md          # model card do modelo (Neptune)
    ├── arquitetura_neptune.md         # diagrama e equações dos três estágios
    ├── pipeline_neptune.md            # coleta, tratamento e variáveis
    ├── Documentação.docx              # motivação do GRU-D e dos dados faltantes
    ├── Código/
    │   ├── gru_d.py                   # treino, avaliação e salvamento (notebook do Colab exportado)
    │   ├── tratamento_jacui_grud.py   # tratamento dos dados brutos do Jacuí
    │   ├── tratamento_taquari_grud.py # tratamento dos dados brutos do Taquari
    │   └── GRUD_Regressor.py          # primeira versão do GRU-D (notebook, histórico)
    ├── Tratamento_Guaíba_GRUD         # notebook: série combinada Mauá + Gasômetro
    ├── Brutos/                        # dados brutos da ANA e do Open-Meteo
    ├── Dataset/                       # dados horários tratados, lidos pelo gru_d.py
    │   ├── guaiba.csv                 #   cota de Mauá (combinada) e vento sobre o Guaíba
    │   ├── jacui.csv
    │   ├── sinos.csv
    │   ├── taquari.csv
    │   └── maua_combinado_horario.csv #   série combinada com a fonte de cada hora
    └── Modelos/
        ├── hybrid_afluentes_sobolev_homoscedastic_latest.pt   # Neptune (19 MB)
        └── ...                                                # experimentos anteriores
```

## Instalação

Python 3.10 ou mais novo. Para treinar, uma GPU NVIDIA (o código foi rodado no Google Colab); para ler o modelo e avaliar, basta CPU.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch numpy pandas scikit-learn matplotlib optuna
pip install mlflow                 # opcional: registro dos experimentos
```

- **Windows (PowerShell):** se a ativação for bloqueada, use o Python do ambiente direto: `.venv\Scripts\python.exe -m pip install ...` e, nos comandos, `.venv\Scripts\python.exe` no lugar de `python`.
- **GPU:** instale o PyTorch com CUDA pelo comando indicado em https://pytorch.org para a sua placa.

Versões: o arquivo de pesos foi salvo com o `scikit-learn 1.6.1` (use a mesma versão para evitar avisos ao carregar os Ridge e os *scalers*). A versão do PyTorch não ficou registrada.

## Dados de entrada

O `gru_d.py` lê quatro CSVs horários de `Dataset/`. A primeira coluna é a data e hora (`data_hora_local` no `guaiba.csv` e `Data_Hora_Medicao` nos outros); os nomes das demais precisam ser exatamente estes:

| Arquivo | Colunas |
| --- | --- |
| `guaiba.csv` | `Cota_Mauá_Combinada_Ajustada`, `vento3u`, `vento3v`, `vento4u`, `vento4v` (vento a 10 m em dois pontos sobre o Guaíba), `umidade3`, `vento3`, `vento4` (estas três são descartadas) |
| `jacui.csv` | `cota_jacui`, `vazao_jacui`, `chuva_jacui`, `solo_jacui_0_7cm`, `solo_jacui_7_28cm` |
| `sinos.csv` | `cota_sinos`, `vazao_sinos`, `chuva_sinos_ana`, `chuva_sinos_om`, `solo_sinos_0_7cm`, `solo_sinos_7_28cm` |
| `taquari.csv` | `cota_taquari`, `vazao_taquari`, `chuva_taquari_ana`, `chuva_taquari_om`, `solo_taquari_0_7cm`, `solo_taquari_7_28cm` |

Falhas ficam vazias (`NaN`): o modelo usa a falta de dado como informação. Os CSVs saem dos scripts de tratamento (`Código/tratamento_*_grud.py` e `Tratamento_Guaíba_GRUD`), a partir dos dados de `Brutos/`; o fluxo está em [`pipeline_neptune.md`](pipeline_neptune.md).

O script calcula 69 variáveis (tensão do vento, umidade média do solo, chuva × solo, acumulados de chuva, variações de 3 e 6 h e defasagens pelo tempo de trânsito de cada afluente) e usa 56 delas. A cota de Mauá é a série combinada: leitura do Cais Mauá e, quando ela falta, a do Gasômetro convertida.

## Uso

### Ler o modelo e as previsões do teste

O arquivo `.pt` guarda o modelo e as previsões que ele fez no período de teste (22/04/2024 a 01/12/2026). Isto reproduz o RMSE da cheia de maio de 2024 do model card:

```python
import numpy as np, pandas as pd, torch

pac = torch.load("Modelos/hybrid_afluentes_sobolev_homoscedastic_latest.pt",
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

`weights_only=False` executa o código gravado no arquivo: use só a cópia deste repositório e confira o SHA-256 (no model card).

Conteúdo do arquivo:

| Chave | O que é |
| --- | --- |
| `tipo_modelo` | `TributaryAttractor_Ridge_ResidualGRUD_SobolevH2Homoscedastic_Ensemble` |
| `modelos_afluentes` | parâmetros dos modelos chuva-saturação do Jacuí, Sinos e Taquari (Estágio 0) |
| `solo_bounds` | umidade do solo mínima e máxima do treino, por bacia, para a saturação |
| `ridge_models`, `ridge_alphas` | os 36 Ridge (Estágio 1) e o α de cada horizonte |
| `state_dicts` | pesos das 5 redes `ResidualGRUD` (Estágio 2) |
| `log_vars_seeds` | pesos aprendidos da perda de Sobolev, por semente |
| `best_params` | hiperparâmetros escolhidos pelo Optuna |
| `feature_cols`, `scalers`, `scaler_y`, `emp_mean_np` | as 56 variáveis em ordem, os `StandardScaler` das entradas e dos 36 alvos, e a média de cada entrada no treino |
| `predicoes_teste` | `y_pred_cota`, `y_std_cota`, `y_pred_ridge_cota`, `y_true_cota`, `cota_t_test`, `datas_test` |

### Treinar

O `Código/gru_d.py` é a exportação de um notebook do Google Colab. O script principal são as **seções 0 a 5 (linhas 1 a 1896)**; o resto do arquivo são células de avaliação e versões anteriores de cada experimento.

| Linhas | Parte | Roda como script? |
| --- | --- | --- |
| 1–1896 | Seções 0 a 5: dados, variáveis, divisão, treino de todas as variantes, avaliação, `.pt`, relatórios e MLflow | sim |
| 1898–2107 | Avaliação por evento (cheias, alarmes falsos, POD, FAR e CSI) a partir dos `.pt` | sim |
| 2109–2381 | Mesma avaliação com 4 critérios de evento (ablação) | sim |
| 2383–2565 | Funções de ablação da perda e consulta ao MLflow | só no Colab |
| 2567–6913 | Células antigas e código comentado (histórico) | não (tem comandos `!pip`) |

**No Google Colab (com GPU):**

1. Copie a pasta `Dataset/` para o seu Google Drive, em `MyDrive/temp_ELD/GRU-D/Dataset` (ou mude `BASE_PATH` e `SAVE_DIR` no início do código).
2. Num notebook novo, com ambiente de GPU, cole as linhas 1 a 1896 numa célula.
3. Ajuste as opções do início (abaixo) e rode. O `.pt` vai para `SAVE_DIR`, e as tabelas e gráficos, para `SAVE_DIR/relatorios_metricas/<data_hora>/`.

**No próprio computador:** copie as linhas 1 a 1896 para um arquivo, mude `BASE_PATH` para a pasta `Dataset` e `SAVE_DIR` para a pasta `Modelos`, e rode com `python`. Sem GPU, funciona, mas leva muito mais tempo.

```bash
head -n 1896 Código/gru_d.py > treinar_neptune.py                                          # Linux e macOS
# Get-Content Código\gru_d.py -TotalCount 1896 | Set-Content treinar_neptune.py -Encoding utf8   # PowerShell
python treinar_neptune.py
```

**Opções do início do código:**

| Opção | Padrão | O que faz |
| --- | --- | --- |
| `RODAR_EXP_1A_HYBRID_BASE` | `True` | variante 1A: GRU-D com ramo linear, sem afluentes nem Ridge |
| `RODAR_EXP_2A_SOBOLEV_H1` | `True` | variante 2A: três estágios com perda de Sobolev $H^1$ |
| `RODAR_EXP_2B_SOBOLEV_H2` | `True` | variante 2B: três estágios com Sobolev $H^2$ de pesos fixos |
| `RODAR_EXP_2C_SOBOLEV_H2_HOMO` | `True` | **Neptune** (2C): Sobolev $H^2$ homocedástica |
| `RODAR_OPTUNA_NO_2C` | `True` | busca de hiperparâmetros só no 2C (`OPTUNA_N_TRIALS = 20`, `OPTUNA_TIMEOUT_S = 1800`) |
| `USAR_MLFLOW` | `True` | registra parâmetros, métricas e arquivos no MLflow (SQLite local) |

Para treinar só o Neptune, deixe `True` apenas `RODAR_EXP_2C_SOBOLEV_H2_HOMO` (o Estágio 0 e o Ridge rodam junto). Para repetir os hiperparâmetros publicados sem nova busca, use `RODAR_OPTUNA_NO_2C = False` e troque `PARAMS_RES_PADRAO` por `{"hidden": 48, "dropout": 0.15, "lr": 0.00196, "weight_decay": 0.00484, "batch": 512}`. A busca do Optuna e a GPU tornam o resultado não determinístico: um novo treino dá números um pouco diferentes dos do model card.

### Avaliar por evento

Com o `.pt` salvo, as linhas 1898 a 2107 contam as cheias do teste (cruzamentos de 250 e 300 cm), os episódios de alarme falso, POD, FAR, CSI e a antecedência mediana. Mude `SAVE_DIR` para a pasta `Modelos` antes de rodar; modelos que não estiverem na pasta só geram um aviso.

### Prever com dados novos

Ainda não há função de previsão para dados novos. Para montar uma, é preciso: calcular as 56 variáveis com o mesmo código do treino, aplicar os `scalers` do arquivo, gerar o atrator com os modelos dos afluentes (os *scalers* de cota e vazão dos afluentes desse estágio, `scalers_afl_raw`, não foram salvos e precisam ser recalculados com os dados de treino), montar a janela de 72 h com máscara, Δt e LOCF, somar o Ridge à média das 5 redes e voltar para cm com o `scaler_y` e a cota atual.

### Configuração

Os valores ficam em constantes no início do `gru_d.py`:

| Constante | Valor | Significado |
| --- | --- | --- |
| `HIST_LEN` | 72 | horas de entrada por janela |
| `HORIZONTE` | 36 | horas previstas |
| `GAP_HORAS` | 108 | intervalo vazio entre treino, validação e teste |
| `P_DROP_MAUA` | 0,25 | fração das janelas de treino com a cota de Mauá apagada |
| `TAU_AFL_H` | 18 | escala, em horas, do decaimento para o atrator no Ridge |
| `SEEDS` | 42, 101, 202, 303, 404 | sementes das 5 redes |
| `BATCH_TREINO`, `BATCH_EVAL` | 1024, 2048 | lotes de treino e avaliação (o Optuna escolheu 512 para o Neptune) |
| `FRAC_EPOCA` | 0,34 | fração das janelas sorteadas por época |
| `MAX_EPOCAS_FINAL`, `PATIENCE_FINAL` | 60, 10 | épocas máximas e paciência da parada antecipada |
| `LIMIAR_ENCHENTE_CM` | 250 | separa horas de enchente (≥ 250 cm) e normais nas métricas |
| `EVENTO_INICIO`–`EVENTO_FIM` | 27/04–05/06/2024 | janela do evento de maio de 2024 |
| `SUBIDA_INICIO`–`SUBIDA_FIM` | 30/04–07/05/2024 | rampa de subida |

Divisão dos dados: treino até 15/10/2023, validação de 19/10/2023 a 15/04/2024 e teste a partir de 19/04/2024.

Hiperparâmetros do modelo publicado:

| Parte | Valores |
| --- | --- |
| Estágio 0 (afluentes) | núcleos de 60 h e 180 h; Adam, taxa 0,04, 700 iterações, semente 42 |
| Estágio 1 (Ridge) | α por horizonte, na validação, entre {1, 10, 50, 100} (`+01h` a `+03h`) e {100, 200} (demais): 1 em `+01h`, 100 no resto |
| Estágio 2 (ResidualGRUD) | 48 unidades, *dropout* 0,15, AdamW (taxa 0,00196, *weight decay* 0,00484), lote 512, até 60 épocas, paciência 10, recorte de gradiente 1,0 |
| Busca (Optuna, 20 tentativas) | unidades {32, 48, 64}, *dropout* 0,15–0,40, taxa 0,0008–0,005, *weight decay* 0,0005–0,01, lote {512, 1024}; amostrador TPE (semente 42) |

## Ciclo de vida do modelo

Onde cada etapa de um pipeline de machine learning, na referência da IBM, está nesta pasta:

| Etapa | Onde está |
| --- | --- |
| Objetivo, métricas de sucesso e riscos | Model card (`model-card-neptune.md`): Description, Evaluation e Risks and Mitigations |
| Coleta e pré-processamento | `Brutos/`, `Código/tratamento_*_grud.py`, `Tratamento_Guaíba_GRUD` e `pipeline_neptune.md` |
| Engenharia de variáveis | `preparar_features_guaiba` no `gru_d.py` (69 variáveis, 56 usadas) |
| Divisão dos dados | Treino até 15/10/2023, validação até 15/04/2024 e teste depois, com intervalos de 108 h |
| Hiperparâmetros | Busca do Optuna na validação; valores no arquivo (`best_params`) e no model card |
| Treino e avaliação | Seções 0 a 5 e avaliação por evento do `gru_d.py` |
| Serialização | `.pt` em `Modelos/`, identificado pelo SHA-256 no model card |
| Registro de experimentos | MLflow (opcional) e relatórios CSV e PNG por rodada |
| Integração | Ainda não há função de previsão para dados novos |
| Monitoramento e atualizações | Ainda não há |
| Conformidade | Model card: Risks and Mitigations (privacidade, LGPD e licenças das fontes) |
| Versionamento e testes | Git; não há testes automáticos |

## Model card

O model card deste modelo, o **Neptune**, está em [`model-card-neptune.md`](model-card-neptune.md). Ele segue o formato usado pelo grupo: informações do modelo, dados, implementação e distribuição, avaliação, uso pretendido e limitações, e riscos e mitigações (com privacidade, LGPD e licenças das fontes).

| Ponto | Resumo | Seção do model card |
| --- | --- | --- |
| Para que serve | Prever, hora a hora e até 36 h, a cota do Guaíba no Cais Mauá, mesmo com sensores fora do ar | Model Information |
| Dados | Séries horárias da ANA e do Open-Meteo, de 08/2018 a 12/2026, com as falhas mantidas como `NaN`; cota de Mauá completada pelo Gasômetro | Model Data |
| Treino e avaliação | Estágio 0 físico, 36 Ridge e 5 redes GRU-D com perda de Sobolev; validação até 04/2024; teste de 04/2024 a 12/2026 (22.870 emissões) | Model Data e Evaluation |
| Desempenho | RMSE de 7,9 cm em 6 h a 15,7 cm em 36 h no teste; na cheia de maio de 2024, 8,0 a 17,7 cm; detectou as 4 cheias acima de 250 cm do teste | Evaluation |
| Quando usar | Apoio à decisão, com revisão humana; nunca como alerta oficial automático | Intended Usage and Limitations |
| Limitações e riscos | Pior que a persistência em 1 h; abaixo do rio nas cheias; incerteza não calibrada; 9 alarmes falsos em 250 cm | Known Limitations e Risks and Mitigations |
| Ética, privacidade e LGPD | Sem dados pessoais; crédito e licenças das fontes; cuidados com a comunicação da incerteza | Risks and Mitigations |

## Crédito das fontes de dados

- **ANA — Agência Nacional de Águas e Saneamento Básico:** cota, vazão e chuva das estações telemétricas Cais Mauá (87450004), Jacuí (85900000), Sinos (87382000) e Taquari (86510000), e cota da régua do Gasômetro, usada para completar a de Mauá. Dados públicos.
- **Open-Meteo:** chuva e umidade do solo (`0–7 cm` e `7–28 cm`) em um ponto de cada bacia e vento a 10 m em dois pontos sobre o Guaíba. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, sob a licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Os dados foram transformados neste projeto: tensão do vento, umidade média do solo e acumulados de chuva. Referência: Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **Gradiente da lâmina d'água no Guaíba:** os valores de referência usados para converter a cota do Gasômetro para Mauá vêm de medições do satélite SWOT publicadas em Laipelt, L., Paiva, R. C. D., Fan, F. M., Collischonn, W., Papa, F., & Ruhoff, A. (2025). *SWOT Reveals How the 2024 Disastrous Flood in South Brazil Was Intensified by Increased Water Slope and Wind Forcing*. Geophysical Research Letters, 52(2). https://doi.org/10.1029/2024GL111287
- **Método:** a perda com pesos aprendidos segue Kendall, Gal e Cipolla (2018), *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics*, CVPR; o GRU-D segue Che et al. (2018), *Recurrent Neural Networks for Multivariate Time Series with Missing Values*, *Scientific Reports* 8, 6085.

## Licença

- **Código e modelo:** licença MIT (arquivo [`LICENSE`](../LICENSE) na raiz do repositório).
- **Dados (`Brutos/` e `Dataset/`):** seguem as condições das fontes acima. Os dados do Open-Meteo exigem o crédito à fonte (CC BY 4.0), e o uso gratuito da API deles é só para fins não comerciais; para coletar dados num uso comercial, é preciso o plano pago. Cite a ANA como fonte.

## Como citar

Não há artigo publicado. Sugestão para citar o repositório:

```bibtex
@software{poaflood_neptune_2026,
  author = {Dutra, João and Ritter, João and Angelo, Jean and Pôrto, Gabriel and Kondach, Gabriel and Jacobi, Gabriel and Ecker, Kauã},
  title  = {poaflood: Neptune, previsão da cota do Guaíba em Mauá com Ridge e GRU-D},
  year   = {2026},
  url    = {https://github.com/kewe-mphys/poaflood/tree/main/GRU-D}
}
```

Dutra, J., Ritter, J., Angelo, J., Pôrto, G., Kondach, G., Jacobi, G., & Ecker, K. (2026). *poaflood: Neptune, previsão da cota do Guaíba em Mauá com Ridge e GRU-D* [Software]. https://github.com/kewe-mphys/poaflood/tree/main/GRU-D

## Autores e contato

Grupo 12 — João Dutra, João Ritter, Jean Angelo, Gabriel Pôrto, Gabriel Kondach, Gabriel Jacobi e Kauã Ecker (Residência em IA — Instituto Eldorado).

Dúvidas, erros e sugestões: abra uma *issue* em https://github.com/kewe-mphys/poaflood/issues.
