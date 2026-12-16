---
license: mit
library_name: lightgbm
pipeline_tag: time-series-forecasting
tags:
  - time-series-forecasting
  - tabular-regression
  - quantile-regression
  - lightgbm
  - hydrology
  - flood-forecasting
  - guaiba
  - porto-alegre
metrics:
  - mae
  - rmse
model-index:
  - name: cota-guaiba-maua-dms-36h
    results:
      - task:
          type: time-series-forecasting
          name: Previsão da cota do Guaíba em Mauá (cm), 1 a 36 h
        dataset:
          type: poaflood-maua-walkforward-2023-2026
          name: Walk-forward 2023–2026, estação Cais Mauá (ANA 87450004)
        metrics:
          - type: mae
            value: 4.35
            name: MAE 6 h (cm)
          - type: mae
            value: 6.73
            name: MAE 12 h (cm)
          - type: mae
            value: 8.85
            name: MAE 24 h (cm)
          - type: mae
            value: 11.17
            name: MAE 36 h (cm)
          - type: rmse
            value: 6.46
            name: RMSE 6 h (cm)
          - type: rmse
            value: 9.52
            name: RMSE 12 h (cm)
          - type: rmse
            value: 12.88
            name: RMSE 24 h (cm)
          - type: rmse
            value: 16.00
            name: RMSE 36 h (cm)
          - type: mae
            value: 10.20
            name: MAE 12 h nas horas de subida de cheia (cm)
          - type: mae
            value: 18.07
            name: MAE 36 h nas horas de subida de cheia (cm)
---

# Previsão da cota do Guaíba em Mauá — LightGBM DMS, 1 a 36 h

Modelo que, a cada hora, prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre, código ANA 87450004), em centímetros**, para cada uma das 36 horas seguintes. Para cada hora prevista, ele devolve a mediana (q50) e um limite superior (q90), e indica um nível de aviso: normal, Atenção (q90 ≥ 230 cm) ou Alerta (q90 ≥ 259 cm).

Esta versão foi treinada com dados de 01/08/2018 a 17/10/2026 (arquivo `modelo_dms_36h_ate_17out2026.joblib`).

## Detalhes do modelo

### Descrição do modelo

São 72 modelos LightGBM de regressão quantílica, um para cada horizonte (1 a 36 h) e quantil (0,5 e 0,9), na estratégia DMS (*direct multi-step*): cada hora futura é prevista diretamente a partir da hora atual, sem reaproveitar previsões anteriores. Cada modelo prevê a variação da cota até t+h; a cota prevista é a cota atual mais essa variação. As horas de subida de cheia têm peso 10 no treino.

- **Desenvolvido por:** Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach
- **Financiado por:** projeto sem financiamento
- **Compartilhado por:** os mesmos autores
- **Tipo de modelo:** gradient boosting de árvores (LightGBM) com regressão quantílica, para previsão de série temporal tabular
- **Idioma(s):** não se aplica (entradas e saídas numéricas); documentação em português
- **Licença:** MIT
- **Ajustado a partir de:** não se aplica (treinado do zero)

### Fontes do modelo

- **Repositório:** https://github.com/kewe-mphys/poaflood
- **Artigo:** não há
- **Demonstração:** não há

## Usos

### Uso direto

Apoio à decisão no monitoramento da cota do Guaíba em Mauá: previsão hora a hora até 36 h e triagem de risco (Atenção e Alerta) por equipes técnicas, sempre com a análise de um hidrólogo.

### Uso a jusante

- Painéis de monitoramento que mostrem a trajetória prevista e a faixa até a q90.
- Comparação com outros modelos (hidrológicos ou de aprendizado de máquina) em pesquisa.
- Base para modelos que incluam previsão de chuva ou correção conformal da q90.

### Usos fora do escopo

- Emitir alerta oficial automaticamente, sem revisão humana.
- Prever além de 36 h, ou para outras estações e trechos do rio.
- Rodar com a cota de Mauá ou dos rios **imputada ou estimada** na hora da emissão: o erro da entrada passa para toda a trajetória.
- Cheias muito acima do histórico (máximo de 511 cm, em maio de 2024): o modelo não extrapola bem.
- Tratar a q90 como garantia: nas subidas de cheia ela cobre a cota real em só 43 a 57 % das horas.

## Vieses, riscos e limitações

- **Atraso nas subidas:** nas subidas de cheia a previsão fica abaixo do rio, e o atraso cresce com o horizonte (viés de −7 cm em 6 h e −15 cm em 36 h). O modelo só vê a chuva que já caiu; não usa previsão de chuva.
- **Subidas muito rápidas:** na cheia de maio de 2024, o Alerta saiu só 8 h antes de a cota passar de 259 cm, e o erro médio em 36 h nessa cheia foi de cerca de 60 cm.
- **Poucas cheias:** 9 vezes em que a cota passou de 259 cm no treino, e um único evento acima de 350 cm.
- **Dados imputados:** 22 % das horas da cota de Mauá e 43 % das da cota do Jacuí no período de treino foram preenchidas por modelos, não medidas (66 % da cota de Mauá em 2024). As métricas também foram medidas contra essa série parcialmente imputada.
- **Dependência da entrada:** em 17/11/2026, com a cota de Mauá imputada na entrada (86,7 cm, contra 78 cm medidos), a trajetória ficou cerca de 14 cm acima do rio.
- **Sem tratamento de dados ausentes:** se faltar alguma entrada, a emissão recua até a última hora completa.
- **Alarmes falsos:** 8 episódios de Alerta falso e 19 de Atenção falsa entre 2023 e 17/11/2026.

### Recomendações

1. Emitir previsão só com a cota de Mauá medida (telemetria da ANA) na hora da emissão; com entrada imputada, não emitir ou marcar como não confiável.
2. Rodar em paralelo (modo sombra) e com revisão de um hidrólogo antes de qualquer uso em alertas oficiais.
3. Aumentar a margem da q90 nas subidas com correção conformal por situação.
4. Incluir previsão de chuva por bacia para os horizontes de 12 a 36 h.
5. Retreinar com peso zero ou reduzido nas horas imputadas e reavaliar a cada nova cheia.

## Como começar a usar o modelo

Instale as dependências (Python 3.11 ou mais novo; no macOS, também `brew install libomp`):

```bash
pip install lightgbm==4.7.0 scikit-learn==1.9.1 pandas==3.0.5 numpy==2.5.3 scipy==1.18.1 joblib==1.6.0
```

Com o script `modelo_dms_36h.py` e os quatro CSVs horários (publicados junto com o modelo) na mesma pasta:

```bash
python modelo_dms_36h.py prever --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv \
    --maua maua.csv --modelo modelo_dms_36h_ate_17out2026.joblib --horizontes 6 12 24 36 --csv previsao.csv
```

Ou em Python:

```python
import joblib
from modelo_dms_36h import montar_features, prever

caminhos = {"jacui": "jacui.csv", "sinos": "sinos.csv", "taquari": "taquari.csv", "maua": "maua.csv"}

# Trajetória completa de 36 h a partir da última hora com todas as entradas
traj = prever(caminhos, "modelo_dms_36h_ate_17out2026.joblib", horizontes_exibir=[6, 12, 24, 36])

# Uso direto de um horizonte
p = joblib.load("modelo_dms_36h_ate_17out2026.joblib")
G, cota = montar_features(caminhos)
G = G[p["features"]]
t = G.index[G.notna().all(axis=1)][-1]
x, c0 = G.loc[[t]], cota.loc[t]
q50_12h = c0 + p["modelos"][12][0.5].predict(x)[0]   # cota prevista em t+12 h (cm)
q90_12h = c0 + p["modelos"][12][0.9].predict(x)[0]   # limite superior em t+12 h (cm)
```

Se o modelo for publicado no Hugging Face, o arquivo pode ser baixado com `huggingface_hub.hf_hub_download(repo_id="<usuario>/<repositorio>", filename="modelo_dms_36h_ate_17out2026.joblib")`.

## Detalhes do treinamento

### Dados de treinamento

Quatro séries horárias, de 01/08/2018 00h a 17/10/2026 23h:

| Arquivo | Estação (código ANA) | Variáveis usadas |
| --- | --- | --- |
| maua.csv | Cais Mauá, Porto Alegre (87450004) | cota, chuva da ANA, precipitação, pressão, vento, umidade do solo, vento no Guaíba em dois pontos, chuva das bacias do Guaíba, Gravataí e Caí |
| jacui.csv | Jacuí (85900000) | cota, vazão, clima, chuva da bacia do Jacuí |
| sinos.csv | Sinos (87382000) | cota, vazão, clima, chuva da bacia do Sinos |
| taquari.csv | Taquari (86510000) | cota, vazão, clima, chuva da bacia do Taquari |

**Origem dos dados:** coletados da API da ANA (cota, vazão e chuva das estações telemétricas) e do Open-Meteo (colunas `clima_*`: pressão, vento, umidade do solo e precipitação; vento no Guaíba; chuva média das bacias), e concatenados por estação, um CSV para cada. As falhas foram preenchidas pelos autores com interpolação, estação vizinha, curva-chave, regressão e modelos de gradient boosting; parte da chuva foi completada com o Open-Meteo e, no Taquari, com a estação INMET A882 (Teutônia).

Os quatro CSVs (maua.csv, jacui.csv, sinos.csv e taquari.csv) são publicados junto com o modelo, com as colunas que indicam a origem de cada valor (`cota_origem`, `cota_metodo`, `cota_imputada` e equivalentes para vazão e chuva).

**Horas imputadas** (preenchidas, não medidas), em % das horas da cota no período de treino:

| Estação | Total | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (até 17/10) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mauá | 22 % | 34 % | 0 % | 1 % | 1 % | 1 % | 66 % | 45 % | 34 % |
| Jacuí | 43 % | 1 % | 92 % | 65 % | 9 % | 27 % | 30 % | 54 % | 92 % |
| Sinos | 3 % | 5 % | 4 % | 0 % | 1 % | 12 % | 4 % | 0 % | 0 % |
| Taquari | 2 % | 2 % | 6 % | 1 % | 0 % | 3 % | 3 % | 0 % | 0 % |

**Cheias no treino:** a cota passou de 259 cm em 27/06/2019, 11/07/2020, 14/09/2023, 18/09/2023, 19/11/2023, 02/05/2024, 19/06/2024, 21/06/2025 e 31/07/2026.

### Procedimento de treinamento

#### Pré-processamento

- 102 variáveis por hora, todas calculadas só com valores até a hora t.
- Rios: cota, vazão, pressão, vento (velocidade, rajada e direção em seno e cosseno), umidade do solo (0–7 e 7–28 cm) e chuva média da bacia.
- Mauá: as mesmas variáveis meteorológicas, mais a chuva da ANA (contador convertido em chuva por hora) e o vento no Guaíba (velocidade e componentes u e v).
- Derivadas: variação em 1, 3, 6, 12 e 24 h da cota de Mauá, da cota dos rios e da vazão dos rios; chuva acumulada em 6, 24 e 72 h nas seis bacias.
- Excluídas por decisão de projeto: as colunas `solo_estacao`.
- Alvo do horizonte h: cota(t+h) − cota(t). Peso 10 nas horas com cota em t+h entre 150 e 350 cm e subida de pelo menos 5 cm desde t; peso 1 nas demais.

#### Hiperparâmetros de treinamento

- **Regime de treino:** CPU, precisão fp64 (float64).
- **Objetivo:** `quantile` (perda pinball), α = 0,5 e α = 0,9.
- **Árvores:** 500, taxa de aprendizado 0,05, 31 folhas, mínimo de 50 amostras por folha.
- **Amostragem:** 80 % das horas (sorteadas a cada árvore) e 80 % das features por árvore.
- **Semente:** 0.
- Os mesmos valores nos 72 modelos.

#### Velocidade, tamanhos e tempos

- Treino dos 72 modelos: cerca de 15 min em 2 núcleos de CPU.
- Horas de treino por horizonte: 71.975 (1 h) a 71.940 (36 h); horas com peso 10: 261 (1 h), 3.339 (12 h) e 4.797 (36 h).
- Arquivo do modelo: 43 MB.
- Previsão de uma trajetória de 36 h: menos de 1 s, mais a leitura dos CSVs.

## Avaliação

### Dados de teste, fatores e métricas

#### Dados de teste

Validação **walk-forward anual com janela expansiva**: cada ano de 2023 a 2026 (até 17/11/2026) foi previsto por modelos da mesma configuração treinados só com os anos anteriores, a partir de 08/2018. Foram 34.004 emissões, cada uma com 36 horizontes. O arquivo deste card foi conferido também com a cota medida de 17 a 19/11/2026.

#### Fatores

- Horizonte (1 a 36 h).
- Situação do rio: horas de subida de cheia (cota real em t+h entre 150 e 350 cm e pelo menos 5 cm acima da cota na emissão) e faixas de cota.
- Eventos: cada cheia em que a cota passou de 259 cm.

#### Métricas

- **MAE e RMSE (cm)**, comparados à persistência (repetir a cota atual).
- **R² da variação:** quanto da subida ou descida o modelo explica (zero = persistência). O R² do nível fica entre 0,95 e 1,00 até para a persistência e não é usado para comparar.
- **Viés:** previsto − real; negativo = abaixo do rio.
- **Cobertura da q90:** % de horas com a cota real abaixo da q90 (meta: cerca de 90 %).
- **Avisos:** antecedência antes de a cota passar de 259 cm e número de alarmes falsos.

### Resultados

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

#### Resumo

O modelo erra cerca de 30 % menos que a persistência em todos os horizontes (4,4 cm em 6 h, 11,2 cm em 36 h) e deu Alerta antes das 7 cheias de 2023 a 2026. Nas subidas de cheia, porém, fica sempre abaixo do rio, e o aviso foi curto (8 h) na subida mais rápida do histórico (maio de 2024).

## Exame do modelo

As contribuições de cada variável podem ser obtidas com `predict(x, pred_contrib=True)` do LightGBM (valores SHAP). Na previsão de 17/11/2026 20h, por exemplo, a subida prevista para 24 h veio principalmente da queda recente da cota de Mauá (recuperação esperada), da pressão atmosférica baixa nas estações e da direção do vento.

## Impacto ambiental

- **Tipo de hardware:** CPU (máquina virtual com 2 núcleos e 8 GB de RAM)
- **Horas usadas:** cerca de 0,25 h para o treino final; cerca de 1 h para a validação walk-forward
- **Provedor de nuvem:** ambiente de computação em nuvem genérico
- **Região:** não informada
- **Carbono emitido:** não estimado; desprezível pela escala do treino

## Especificações técnicas

### Arquitetura e objetivo

72 regressores LightGBM (`LGBMRegressor`, gradient boosting de árvores), um por horizonte e quantil, com perda pinball (quantis 0,5 e 0,9) e pesos por amostra. Saída: cota prevista = cota atual + variação prevista.

### Infraestrutura de computação

#### Hardware

CPU comum; não precisa de GPU. 8 GB de RAM são suficientes para treino e previsão.

#### Software

Python 3.13.18 (funciona a partir do 3.11), lightgbm 4.7.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, joblib 1.6.0.

## Citação

Não há artigo publicado. Sugestão para citar o repositório:

**BibTeX:**

```bibtex
@software{poaflood_2026,
  author = {Pôrto, Gabriel and Jacobi, Gabriel and Ecker, Kauã and Abreu, João Pedro and Dutra, João Victor and Angelo, Jean and Kondach, Gabriel},
  title  = {poaflood: previsão da cota do Guaíba em Mauá com LightGBM},
  year   = {2026},
  url    = {https://github.com/kewe-mphys/poaflood}
}
```

**APA:**

Pôrto, G., Jacobi, G., Ecker, K., Abreu, J. P., Dutra, J. V., Angelo, J., & Kondach, G. (2026). *poaflood: previsão da cota do Guaíba em Mauá com LightGBM* [Software]. https://github.com/kewe-mphys/poaflood

## Glossário

- **Cota:** nível da água lido na régua da estação, em cm.
- **Persistência:** previsão que repete a cota atual; serve de referência mínima.
- **DMS (direct multi-step):** um modelo para cada horizonte, cada um prevendo direto da hora atual.
- **q50 / q90:** mediana e percentil 90 previstos; a q90 é o limite superior usado nos avisos.
- **Perda pinball:** função de erro que faz o modelo prever um quantil em vez da média.
- **Walk-forward:** validação em que cada período é previsto só com modelos treinados no passado.
- **Horas de subida:** horas com a cota real entre 150 e 350 cm e pelo menos 5 cm acima da cota na emissão.
- **Imputação:** preenchimento de dados ausentes por interpolação, regressão ou modelo.

## Mais informações

**Pipeline:** o script `modelo_dms_36h.py` faz todas as etapas. O comando `checar` confere os CSVs (colunas, falhas de horário e horas imputadas), e o comando `pipeline` roda em ordem checagem → walk-forward → métricas → treino final → previsão:

```bash
python modelo_dms_36h.py pipeline --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv \
    --maua maua.csv --ate 2026-10-18 --pasta resultados
```

O notebook `analises_modelos_cota_maua.ipynb` registra as análises de todos os modelos estudados (Ridge, LightGBM de 6, 8 e 12 h, margem conformal, Conformal PID, robustez, sensor dropout, árvores lineares, peso na subida, SHAP, DMS de 36 h e a variante com perda de Sobolev), com código e resultados.

O repositório também traz um modelo de 8 h com margem conformal por situação (`modelo_q90_conformal_8h.py`). Uma variante deste modelo de 36 h com perda de Sobolev foi testada: deixou a trajetória mais lisa, mas foi menos precisa até cerca de 20 h e empatou depois, por isso não é a versão recomendada.

## Autores do model card

Gabriel Pôrto, Gabriel Jacobi, Kauã Ecker, João Pedro Abreu, João Victor Dutra, Jean Angelo e Gabriel Kondach.

## Contato do model card

Abra uma *issue* no repositório: https://github.com/kewe-mphys/poaflood/issues
