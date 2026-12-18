# poaflood — previsão de cheias do Guaíba em Porto Alegre

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![LightGBM](https://img.shields.io/badge/modelo%20principal-LightGBM-green)
![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

O **poaflood** prevê, hora a hora e até **36 horas à frente**, a **cota do Guaíba na estação Cais Mauá** (Porto Alegre, código ANA 87450004), em centímetros, e indica quando ela pode passar das cotas de atenção e de alerta. Os modelos usam dados horários das estações da ANA no Guaíba e nos seus afluentes (Jacuí, Sinos e Taquari) e dados meteorológicos do Open-Meteo, de agosto de 2018 a novembro de 2026, incluindo a cheia histórica de maio de 2024.

> **Atenção:** ferramenta experimental de apoio à decisão. Não substitui os avisos oficiais da Defesa Civil nem a análise de um hidrólogo.

## Sumário

- [Modelos](#modelos)
- [Início rápido](#início-rápido)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Dados](#dados)
- [Documentação](#documentação)
- [Crédito das fontes de dados](#crédito-das-fontes-de-dados)
- [Licença](#licença)
- [Como citar](#como-citar)
- [Autores](#autores)

## Modelos

| Modelo | Situação | O que é | Saída | Documentação |
| --- | --- | --- | --- | --- |
| **Rapture** | **principal** | 72 modelos LightGBM de regressão quantílica (36 horizontes × 2 quantis), sobre dados com as falhas preenchidas | cota de 1 a 36 h: mediana (q50) e limite superior (q90), com nível normal, Atenção (q90 ≥ 230 cm) ou Alerta (q90 ≥ 259 cm) | [README](models/lightgbm_rapture/README.md) · [model card](docs/rapture_docs/model-card-rapture.md) |
| **Neptune** | experimental | modelos físicos dos afluentes + 36 Ridge + 5 redes GRU-D, que aceitam dados faltantes sem preenchimento | cota de 1 a 36 h: média e desvio-padrão do ensemble | [README](models/gru_d_neptune/README.md) · [model card](models/gru_d_neptune/model-card-neptune.md) |
| MLP, Ridge e variantes, regressão linear, XGBoost, variantes do GRU-D | descontinuados | modelos comparados antes da escolha do Rapture | — | [`models/deprecated/`](models/deprecated) · [modelos descartados (PDF)](docs/PipelineML_ModelosDescartados.pdf) |

Desempenho do Rapture no teste walk-forward de 2023 a 2026 (cada ano previsto só com os anos anteriores): MAE de 4,4 cm em 6 h a 11,2 cm em 36 h, cerca de 30 % abaixo da persistência, e Alerta emitido antes das 7 cheias acima de 259 cm do período. A comparação entre os modelos está em [`reports/Registro de experimentos/analises_modelos_cota_maua.ipynb`](reports/Registro%20de%20experimentos/analises_modelos_cota_maua.ipynb).

## Início rápido

Previsão das próximas 36 h com o Rapture e os dados do repositório (Python 3.11 ou mais novo, sem GPU):

```bash
git clone https://github.com/kewe-mphys/poaflood.git
cd poaflood
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r models/lightgbm_rapture/requirements.txt
python src/lightgbm/modelo_dms_36h.py prever --horizontes 6 12 24 36
```

```
Emissão: 2026-11-17 20:00:00  cota atual em Mauá: 86.7 cm  nível: normal  (modelo treinado até 2026-10-17 23:00:00)
  ...
         hora_prevista  central_cm  q90_cm
h
6  2026-11-18 02:00:00        86.6    95.5
12 2026-11-18 08:00:00        90.1   105.2
24 2026-11-18 20:00:00       109.2   117.6
36 2026-11-19 08:00:00       112.6   128.6
```

Nessa emissão as cotas do dataset são imputadas (não medidas), e o script avisa que a previsão não deve ser usada para alerta. Os outros comandos (checar os dados, avaliar, calcular métricas, treinar e rodar o pipeline completo) estão no [README do Rapture](models/lightgbm_rapture/README.md#uso).

## Estrutura do repositório

```
poaflood/
├── README.md                                  # este arquivo
├── src/                                       # código
│   ├── lightgbm/modelo_dms_36h.py             #   Rapture: features, treino, avaliação, métricas e previsão
│   ├── gru_d/gru_d_train_and_test.py          #   Neptune: treino e avaliação (notebook do Colab exportado)
│   └── data_cleaning/gru_d/                   #   tratamento dos dados brutos para o Neptune
├── script imputação de dados e padronização/  # padronização e preenchimento de falhas das séries da ANA
│   ├── preencher_dados.py                     #   regras de imputação (interpolação, curva-chave, Open-Meteo)
│   ├── padronizacao_imputacao_enchente.ipynb
│   ├── imputacao_vazao_sinos.ipynb
│   └── Scripts para verificaçao de dados/     #   checagem de valores inválidos e dias faltantes
├── data/
│   ├── raw/gru_d/                             # dados brutos da ANA e do Open-Meteo
│   ├── processed/
│   │   ├── dataset_imputed/                   # jacui, sinos, taquari, maua: horários, falhas preenchidas (Rapture, MLP)
│   │   └── dataset_noimpute/                  # guaiba, jacui, sinos, taquari: horários, falhas como NaN (Neptune)
│   └── result predictions/previsao.csv        # exemplo de previsão do Rapture (emissão de 17/11/2026 20h)
├── models/
│   ├── lightgbm_rapture/                      # Rapture: modelo de produção, README e requirements
│   ├── gru_d_neptune/                         # Neptune: pesos, README e model card
│   └── deprecated/                            # modelos descontinuados (MLP, Ridge, regressão linear, XGBoost, GRU-D)
├── notebooks/eda.ipynb                        # análise exploratória
├── reports/
│   └── Registro de experimentos/              # comparação entre os modelos
└── docs/
    ├── rapture_docs/                          # model card e arquitetura do Rapture
    ├── gru_d_docs/                            # model card, arquitetura e pipeline do Neptune
    ├── dataset/dados_lightgbm.pdf             # descrição do dataset do Rapture
    ├── PipelineML_ModelosDescartados.pdf/.docx  # registro dos modelos descartados
    └── ref/                                   # artigos e notas técnicas de referência
```

## Dados

As séries são horárias, de 01/08/2018 a 17/11/2026, das estações telemétricas da ANA Cais Mauá (87450004), Jacuí (85900000), Sinos (87382000) e Taquari (86510000), com chuva, pressão, vento e umidade do solo do Open-Meteo.

| Pasta | Conteúdo | Usada por |
| --- | --- | --- |
| `data/raw/gru_d/` | dados brutos da ANA (`resultado_final_*.csv`) e do Open-Meteo (`openmeteo_*.xlsx`, `guaiba_ventos.csv`) | tratamento do Neptune |
| `data/processed/dataset_imputed/` | uma tabela por estação, com as falhas preenchidas e colunas que marcam a origem de cada valor (`*_origem`, `*_metodo`, `*_imputada`) | Rapture e MLP |
| `data/processed/dataset_noimpute/` | uma tabela por estação, com as falhas mantidas como `NaN`; a cota de Mauá é completada pela régua do Gasômetro | Neptune |

**Cuidado com a cota imputada:** desde 18–19/10/2026, a cota de todas as estações em `dataset_imputed` é gerada por modelo, não medida. Para avaliar um modelo ou emitir um aviso, use só as horas com `cota_imputada = 0`; o comando `checar` do Rapture mostra quanto de cada série é imputado.

## Documentação

- **Rapture:** [README](models/lightgbm_rapture/README.md), [model card](docs/rapture_docs/model-card-rapture.md), [arquitetura](docs/rapture_docs/arquitetura_rapture.md) e [descrição do dataset](docs/dataset/dados_lightgbm.pdf).
- **Neptune:** [README](models/gru_d_neptune/README.md), [model card](models/gru_d_neptune/model-card-neptune.md), [arquitetura](docs/gru_d_docs/arquitetura_neptune.md) e [pipeline dos dados](docs/gru_d_docs/pipeline_neptune.md).
- **Modelos descartados:** [`docs/PipelineML_ModelosDescartados.pdf`](docs/PipelineML_ModelosDescartados.pdf) e o [README do MLP](models/deprecated/mlp/README.md).
- **Referências:** artigos, notas técnicas do SGB sobre as cheias de 2024 e trabalhos sobre previsão do Guaíba em [`docs/ref/`](docs/ref).

## Crédito das fontes de dados

- **ANA — Agência Nacional de Águas e Saneamento Básico:** cota, vazão e chuva das estações telemétricas citadas acima e cota da régua do Gasômetro. Dados públicos.
- **Open-Meteo:** precipitação, pressão, vento, umidade do solo, vento sobre o Guaíba e chuva média das bacias. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **INMET — Instituto Nacional de Meteorologia:** chuva da estação automática A882 (Teutônia), usada para completar a série do Taquari. Dados públicos.

## Licença

- **Código e modelos:** licença MIT.
- **Dados:** seguem as condições das fontes acima. Os dados do Open-Meteo exigem o crédito à fonte (CC BY 4.0), e o uso gratuito da API deles é só para fins não comerciais. Cite a ANA e o INMET como fontes.

## Como citar

Não há artigo publicado. Sugestão para citar o repositório:

```bibtex
@software{poaflood_2026,
  author = {Pôrto, Gabriel and Jacobi, Gabriel and Ecker, Kauã and Abreu, João Pedro and Dutra, João Victor and Angelo, Jean and Kondach, Gabriel},
  title  = {poaflood: previsão da cota do Guaíba em Porto Alegre},
  year   = {2026},
  url    = {https://github.com/kewe-mphys/poaflood}
}
```

## Autores

Grupo 12 da Residência em IA do Instituto Eldorado: Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Ritter de Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach.

Dúvidas, erros e sugestões: abra uma *issue* em https://github.com/kewe-mphys/poaflood/issues.
