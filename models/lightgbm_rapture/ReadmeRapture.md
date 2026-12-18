# Rapture — previsão da cota do Guaíba em Mauá com LightGBM, 1 a 36 h

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-green)
![Status](https://img.shields.io/badge/status-modelo%20principal-brightgreen)

O **Rapture** é o modelo principal do projeto. A cada hora, ele prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes. Para cada hora prevista, devolve a mediana (q50) e um limite superior (q90), e indica o nível de aviso: normal, Atenção (q90 ≥ 230 cm) ou Alerta (q90 ≥ 259 cm).

São 72 modelos LightGBM de regressão quantílica (36 horizontes × 2 quantis), treinados com dados horários da ANA e do Open-Meteo de 01/08/2018 a 17/10/2026.

> **Atenção:** ferramenta experimental de apoio à decisão. Não substitui os avisos oficiais da Defesa Civil nem a análise de um hidrólogo.

## Sumário

- [Início rápido](#início-rápido)
- [Onde fica cada arquivo](#onde-fica-cada-arquivo)
- [Instalação](#instalação)
- [Dados de entrada](#dados-de-entrada)
- [Uso](#uso)
- [Configuração](#configuração)
- [O arquivo do modelo](#o-arquivo-do-modelo)
- [Desempenho](#desempenho)
- [Documentação](#documentação)
- [Crédito das fontes de dados](#crédito-das-fontes-de-dados)
- [Autores](#autores)

## Início rápido

Todos os comandos rodam a partir da **raiz do repositório**:

```bash
git clone https://github.com/kewe-mphys/poaflood.git
cd poaflood
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r models/lightgbm_rapture/requirements.txt
python src/lightgbm/modelo_dms_36h.py prever
```

Sem argumentos, o script lê os quatro CSVs de `data/processed/dataset_imputed/` e usa o modelo de produção `models/lightgbm_rapture/rapture_final.joblib`. A previsão sai a partir da última hora em que os quatro CSVs estão completos.

## Onde fica cada arquivo

O código, o modelo, os dados e a documentação do Rapture ficam em pastas diferentes do repositório:

```
poaflood/
├── src/lightgbm/
│   └── modelo_dms_36h.py              # código: features, treino, avaliação, métricas e previsão
├── models/lightgbm_rapture/
│   ├── README.md                      # este arquivo
│   ├── requirements.txt               # dependências com versões fixas
│   └── rapture_final.joblib           # modelo treinado (v1, em produção, 41 MB)
├── data/
│   ├── processed/dataset_imputed/     # entradas padrão: jacui.csv, sinos.csv, taquari.csv, maua.csv
│   └── result predictions/
│       └── previsao.csv               # exemplo de saída do `prever` (emissão de 17/11/2026 20h)
├── docs/
│   ├── rapture_docs/
│   │   ├── model-card-rapture.md      # model card
│   │   └── arquitetura_rapture.md     # diagrama do fluxo de dados e do modelo
│   └── dataset/dados_lightgbm.pdf     # descrição do dataset usado pelo modelo
└── reports/
    ├── lightgbm_rapture/              # criada pelo script: avaliação, métricas e saídas do pipeline
    └── Registro de experimentos/
        └── analises_modelos_cota_maua.ipynb   # comparação entre os modelos testados
```

Os caminhos padrão são calculados a partir da posição do script (`src/lightgbm/`), então ele funciona mesmo se for chamado de outra pasta.

## Instalação

Python 3.11 ou mais novo (o modelo foi treinado com o 3.13). Não precisa de GPU.

```bash
pip install -r models/lightgbm_rapture/requirements.txt
```

- **Windows (PowerShell):** se a ativação do ambiente for bloqueada, use o Python dele direto: `.venv\Scripts\python.exe -m pip install -r models\lightgbm_rapture\requirements.txt` e, nos comandos, `.venv\Scripts\python.exe` no lugar de `python`.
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

O scikit-learn é necessário porque os modelos são `LGBMRegressor`, a interface do LightGBM para scikit-learn. O `mlflow` e o `matplotlib` do `requirements.txt` só são usados nos notebooks de análise; o script não depende deles.

## Dados de entrada

Quatro CSVs horários, já tratados e com as falhas preenchidas: `jacui.csv`, `sinos.csv`, `taquari.csv` e `maua.csv`. Por padrão, o script os lê de `data/processed/dataset_imputed/`. Eles saem da etapa de padronização e imputação (pasta `script imputação de dados e padronização/`), a partir dos dados da ANA e do Open-Meteo.

Cada CSV tem a coluna `data_hora` e as colunas abaixo; os nomes precisam ser exatamente estes. As demais colunas são ignoradas.

**jacui.csv, sinos.csv, taquari.csv:** `cota_cm`, `vazao_m3s`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm` e a chuva da bacia (`chuva_bacia_jacui_mm`, `chuva_bacia_sinos_mm` ou `chuva_bacia_taquari_mm`).

**maua.csv:** `cota_cm`, `ana_chuva_acumulada_mm`, `clima_precip_mm`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm`, `guaiba_loc3_vento_vel_10m_kmh`, `guaiba_loc3_vento_u_10m_kmh`, `guaiba_loc3_vento_v_10m_kmh`, `guaiba_loc4_vento_vel_10m_kmh`, `guaiba_loc4_vento_u_10m_kmh`, `guaiba_loc4_vento_v_10m_kmh`, `chuva_bacia_guaiba_mm`, `chuva_bacia_gravatai_mm`, `chuva_bacia_cai_mm`.

A coluna `cota_imputada` (opcional) marca as horas preenchidas. Com ela, o script avisa quando a cota usada na emissão não foi medida. São necessárias pelo menos as últimas **72 h** de dados, por causa dos acumulados de chuva.

O script calcula 102 variáveis a partir desses CSVs (tendências em 1 a 24 h, chuva acumulada em 6, 24 e 72 h e direção do vento em seno/cosseno), todas só com valores até a hora da emissão.

**Usar outros dados:** `--dados PASTA` lê os quatro CSVs de outra pasta; `--jacui`, `--sinos`, `--taquari` e `--maua` trocam um arquivo por vez.

## Uso

### Prever as próximas 36 h

```bash
python src/lightgbm/modelo_dms_36h.py prever --horizontes 6 12 24 36 --csv "data/result predictions/previsao.csv"
```

- `--modelo arquivo.joblib` usa outro modelo (padrão: `models/lightgbm_rapture/rapture_final.joblib`).
- `--horizontes 6 12 24 36` mostra só essas horas na tela (a previsão é calculada para as 36).
- `--csv arquivo.csv` salva a trajetória completa (colunas `h`, `hora_prevista`, `central_cm`, `q90_cm`).

Saída com os dados do repositório (emissão de 17/11/2026 20h). Nessa hora as cotas do dataset são imputadas, e o script avisa que a previsão não deve ser usada para alerta:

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
6  2026-11-18 02:00:00        86.6    95.5
12 2026-11-18 08:00:00        90.1   105.2
24 2026-11-18 20:00:00       109.2   117.6
36 2026-11-19 08:00:00       112.6   128.6
```

### Níveis de aviso

Calculados sobre a trajetória q90 das próximas 36 h:

| Nível | Condição |
| --- | --- |
| normal | q90 abaixo de 230 cm em todas as 36 h |
| **ATENÇÃO** | alguma hora da q90 ≥ 230 cm |
| **ALERTA** | alguma hora da q90 ≥ 259 cm |

O script também informa a partir de que hora a central (q50) e a q90 passam de 259 cm.

### Comandos

Todos aceitam `--dados` (ou um arquivo por estação) e `--n_jobs` (núcleos do LightGBM, padrão 2).

| Comando | O que faz | Saída padrão |
| --- | --- | --- |
| `checar` | Confere os CSVs: colunas, horas faltando, horários repetidos e horas imputadas | tela; termina com erro se faltar coluna |
| `prever` | Trajetória das próximas 36 h | tela e, com `--csv`, um CSV |
| `avaliar` | Teste walk-forward 2023–2026: cada ano previsto por modelos treinados só com os anos anteriores (`--anos` muda os anos) | `reports/lightgbm_rapture/avaliacao_dms.pkl` |
| `metricas` | Métricas por horizonte e por faixa de cota, antecedência dos avisos em cada cheia e alarmes falsos, a partir do `avaliar` | 4 CSVs `dms_*` em `reports/lightgbm_rapture/` |
| `treinar` | Treina os 72 modelos com todo o dataset ou, com `--ate`, só com cotas-alvo anteriores à data | `models/lightgbm_rapture/modelo_dms_36h.joblib` (ou `--saida`) |
| `pipeline` | `checar` → `avaliar` → `metricas` → `treinar` → `prever` | tudo em `reports/lightgbm_rapture/` (ou `--pasta`) |

O `treinar` nunca sobrescreve o `rapture_final.joblib` por padrão; para trocar o modelo de produção, passe `--saida` explicitamente.

### Rodar tudo em ordem

```bash
# Conferir que o fluxo inteiro roda (~20 s; 3 horizontes e 10 árvores, os resultados não valem como modelo)
python src/lightgbm/modelo_dms_36h.py pipeline --teste_rapido --pasta reports/lightgbm_rapture/teste

# Execução completa (~1 h 15 min em 2 núcleos), reproduzindo o treino do modelo de produção
python src/lightgbm/modelo_dms_36h.py pipeline --ate 2026-10-18

# Uma etapa de cada vez
python src/lightgbm/modelo_dms_36h.py checar
python src/lightgbm/modelo_dms_36h.py avaliar
python src/lightgbm/modelo_dms_36h.py metricas
python src/lightgbm/modelo_dms_36h.py treinar --ate 2026-10-18 --saida models/lightgbm_rapture/modelo_novo.joblib
python src/lightgbm/modelo_dms_36h.py prever --modelo models/lightgbm_rapture/modelo_novo.joblib
```

`--ate 2026-10-18` usa só as cotas-alvo até 17/10/2026 23h, antes do período em que a cota de Mauá do dataset é imputada. Tempos em 2 núcleos: teste walk-forward cerca de 50 min, treino cerca de 15 min.

### Uso em Python

O script está em `src/lightgbm/`. Ponha essa pasta (e não `src/`, que tem uma subpasta chamada `lightgbm` e esconderia o pacote verdadeiro) no `sys.path`:

```python
import sys
sys.path.insert(0, "src/lightgbm")          # a partir da raiz do repositório

import joblib
from modelo_dms_36h import MODELO_PRODUCAO, caminhos_entrada, montar_features, prever

caminhos = caminhos_entrada()               # os 4 CSVs de data/processed/dataset_imputed/

# Trajetória completa de 36 h (DataFrame com hora_prevista, central_cm e q90_cm)
traj = prever(caminhos, MODELO_PRODUCAO)

# Ou um horizonte só
p = joblib.load(MODELO_PRODUCAO)
G, cota = montar_features(caminhos)
G = G[p["features"]]                        # mesma ordem de colunas do treino
t = G.index[G.notna().all(axis=1)][-1]      # última hora completa
x, c0 = G.loc[[t]], cota.loc[t]
q50 = c0 + p["modelos"][12][0.5].predict(x)[0]   # cota prevista em t+12 h (cm)
q90 = c0 + p["modelos"][12][0.9].predict(x)[0]   # limite superior em t+12 h (cm)
```

## Configuração

Os valores ficam em constantes no início de `src/lightgbm/modelo_dms_36h.py`. Os hiperparâmetros são fixos, sem busca automática, e são os mesmos nos 72 modelos:

| Constante | Valor | Significado |
| --- | --- | --- |
| `HORIZONTES` | 1 a 36 | horas previstas |
| `QUANTIS` | 0,5 e 0,9 | mediana e limite superior (perda pinball) |
| `PESO_SUBIDA` | 10 | peso no treino das horas em que a cota em t+h fica entre 150 e 350 cm e subiu pelo menos 5 cm |
| `PARAMS_LGBM` | 500 árvores, taxa 0,05, 31 folhas, mínimo de 50 horas por folha, 80 % das horas e 80 % das variáveis por árvore, semente 0 | hiperparâmetros do LightGBM |
| `LIMIAR_ATENCAO_CM`, `LIMIAR_ALERTA_CM` | 230 e 259 | níveis de aviso |
| `PASTA_DADOS`, `MODELO_PRODUCAO`, `PASTA_RESULTADOS` | `data/processed/dataset_imputed`, `models/lightgbm_rapture/rapture_final.joblib`, `reports/lightgbm_rapture` | caminhos padrão |

## O arquivo do modelo

`rapture_final.joblib` (versão 1, SHA-256 `0aebbc3d28af899b…`, 41 MB) foi treinado de 01/08/2018 a 17/10/2026 23h. É um dicionário com:

| Chave | Conteúdo |
| --- | --- |
| `modelos` | `{h: {0.5: modelo_q50, 0.9: modelo_q90}}`, com h de 1 a 36; cada modelo prevê a **variação** da cota de t até t+h |
| `features` | as 102 colunas de entrada, na ordem do treino |
| `horizontes`, `quantis`, `perda` | 1 a 36, (0,5, 0,9) e `pinball` |
| `peso_subida`, `limiar_atencao_cm`, `limiar_alerta_cm` | 10, 230 e 259 |
| `treinado_de`, `treinado_ate` | período do treino |
| `versoes` | versões do lightgbm, pandas e numpy usadas no treino |

Confira o hash antes de carregar (`sha256sum models/lightgbm_rapture/rapture_final.joblib`): o `joblib.load` executa código gravado no arquivo.

## Desempenho

Teste walk-forward de 2023 a 2026 (34.004 emissões, incluindo a cheia de maio de 2024), detalhado no [model card](../../docs/rapture_docs/model-card-rapture.md#evaluation):

- MAE de 4,4 cm em 6 h a 11,2 cm em 36 h, cerca de 30 % abaixo da persistência (repetir a cota atual);
- Alerta emitido antes das 7 cheias acima de 259 cm de 2023 a 2026;
- limitações: fica abaixo do rio nas subidas, o aviso é curto em subidas muito rápidas, há poucas cheias no histórico e parte da cota é imputada.

A comparação com os outros modelos testados está em `reports/Registro de experimentos/analises_modelos_cota_maua.ipynb`.

## Documentação

- [Model card](../../docs/rapture_docs/model-card-rapture.md): dados, avaliação, uso pretendido, limitações, riscos, privacidade e LGPD.
- [Arquitetura](../../docs/rapture_docs/arquitetura_rapture.md): fluxo dos dados, features e modelos.
- [Descrição do dataset](../../docs/dataset/dados_lightgbm.pdf).

## Crédito das fontes de dados

- **ANA — Agência Nacional de Águas e Saneamento Básico:** cota, vazão e chuva das estações telemétricas Cais Mauá (87450004), Jacuí (85900000), Sinos (87382000) e Taquari (86510000). Dados públicos.
- **Open-Meteo:** precipitação, pressão, vento, umidade do solo, vento sobre o Guaíba e chuva média das bacias. *Weather data by [Open-Meteo.com](https://open-meteo.com/)*, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. https://doi.org/10.5281/zenodo.7970649
- **INMET — Instituto Nacional de Meteorologia:** chuva da estação automática A882 (Teutônia), usada para completar a série do Taquari. Dados públicos.

## Autores

Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach.

Dúvidas, erros e sugestões: abra uma *issue* em https://github.com/kewe-mphys/poaflood/issues.
