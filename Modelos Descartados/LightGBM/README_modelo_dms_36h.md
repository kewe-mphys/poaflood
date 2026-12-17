# Previsão da cota do Guaíba em Mauá — de 1 a 36 h (LightGBM DMS)

Modelo que, a cada hora, prevê a **cota do Guaíba na estação Cais Mauá (Porto Alegre), em cm**, para cada uma das próximas 36 horas, e emite um nível de alerta (normal, Atenção ou Alerta).

- **Saída:** a mesma grandeza da coluna `cota_cm` do `maua.csv`, em duas curvas:
  - **central:** a cota prevista em cada hora. No modelo pinball é a mediana (q50); na variante Sobolev, a média treinada com a perda de Sobolev.
  - **q90 (percentil 90):** limite superior; só em cerca de 10 % das horas a cota real fica acima dele. É a curva usada nos alertas, igual nas duas variantes.
- **Duas variantes:** `modelo_dms_36h.joblib` (perda pinball, central = q50) e `modelo_dms_36h_sobolev.joblib` (central com perda de Sobolev, λ = 100). Veja a comparação em "Variante com perda de Sobolev".
- **Entradas:** dados horários das estações Jacuí, Sinos, Taquari e Mauá (102 variáveis).
- **Treino:** todo o dataset, de 01/08/2018 00h a 17/11/2026 20h, com peso 10 nas horas de subida de cheia. As emissões de treino vão de 02/08/2018 00h (as primeiras 24 h só servem de histórico para as tendências) até 17/11/2026 20h menos o horizonte (19h para 1 h; 16/11/2026 08h para 36 h), cerca de 72,7 mil horas por horizonte.

---

## Arquivos

| Arquivo | O que é |
| --- | --- |
| `modelo_dms_36h.py` | Código fonte comentado: montagem das features, treino, avaliação, métricas e previsão |
| `modelo_dms_36h.joblib` | Modelo pinball já treinado (72 modelos, cerca de 43 MB); dispensa retreinar |
| `modelo_dms_36h_sobolev.joblib` | Variante Sobolev já treinada (36 modelos centrais Sobolev + os 36 q90 do pinball) |
| `requirements.txt` | Dependências |

---

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Versões com que o `modelo_dms_36h.joblib` foi salvo (use as mesmas para carregá-lo):

| Pacote | Versão |
| --- | --- |
| lightgbm | 4.7.0 |
| scikit-learn | 1.9.1 |
| pandas | 3.0.5 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| joblib | 1.6.0 |

Treinado com Python 3.13.18 (use Python 3.11 ou mais novo). Os modelos pinball são `LGBMRegressor`, a interface do LightGBM para scikit-learn, por isso o scikit-learn é necessário para carregá-los.

---

## Uso rápido: prever as próximas 36 h

Coloque o `.joblib` na mesma pasta do script e rode:

```bash
python modelo_dms_36h.py prever \
    --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
    --modelo modelo_dms_36h.joblib            # ou modelo_dms_36h_sobolev.joblib
```

O script reconhece sozinho qual variante está no arquivo.

Opções:

- `--horizontes 6 12 24 36` mostra só essas horas (a previsão é calculada para as 36).
- `--csv previsao.csv` salva a trajetória completa.

A emissão é a **última hora em que todas as 102 entradas estão preenchidas**. Se faltar algum dado nas últimas horas, a previsão sai a partir de uma hora anterior; confira a linha `Emissão:` na saída.

Exemplo de saída do modelo pinball (emissão de 17/11/2026 20h):

```
Emissão: 2026-11-17 20:00:00  cota atual em Mauá: 86.7 cm  nível: normal  (perda: pinball)
  central passa de 259 cm em: nenhuma das 36 h
  q90 passa de 259 cm em: nenhuma das 36 h
         hora_prevista  central_cm  q90_cm
h
1  2026-11-17 21:00:00    86.5    88.3
6  2026-11-18 02:00:00    86.6    97.5
12 2026-11-18 08:00:00    90.1   107.9
24 2026-11-18 20:00:00   112.8   120.3
36 2026-11-19 08:00:00   112.6   123.8
```

### Uso em Python

```python
import joblib
from modelo_dms_36h import montar_features

p = joblib.load("modelo_dms_36h.joblib")
G, cota = montar_features({"jacui": "jacui.csv", "sinos": "sinos.csv",
                           "taquari": "taquari.csv", "maua": "maua.csv"})
G = G[p["features"]]                       # mesma ordem de colunas do treino
t = G.index[G.notna().all(axis=1)][-1]     # última hora completa
x, c0 = G.loc[[t]], cota.loc[t]

h = 12
q50 = c0 + p["modelos"][h][0.5].predict(x)[0]   # cota prevista em t+12 h (cm)
q90 = c0 + p["modelos"][h][0.9].predict(x)[0]

# Variante Sobolev: os 36 modelos centrais preveem juntos a trajetória inteira
from modelo_dms_36h import prever_sobolev
ps = joblib.load("modelo_dms_36h_sobolev.joblib")
trajetoria = c0 + prever_sobolev(ps["sobolev"], x)[0]   # 36 valores, t+1 a t+36 (cm)
q90_12h = c0 + ps["q90"][12].predict(x)[0]
```

---

## Níveis de alerta

Calculados sobre a trajetória q90 das próximas 36 h:

| Nível | Condição |
| --- | --- |
| normal | q90 abaixo de 230 cm em todas as 36 h |
| **ATENÇÃO** | alguma hora da q90 ≥ 230 cm |
| **ALERTA** | alguma hora da q90 ≥ 259 cm |

O script também informa em quantas horas a q50 e a q90 passam de 259 cm.

---

## Dados de entrada

Quatro CSVs horários, cada um com a coluna `data_hora` e as colunas abaixo. Os nomes precisam ser exatamente estes.

**jacui.csv, sinos.csv, taquari.csv**

`cota_cm`, `vazao_m3s`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm` e a chuva da bacia (`chuva_bacia_jacui_mm`, `chuva_bacia_sinos_mm` ou `chuva_bacia_taquari_mm`).

**maua.csv**

`cota_cm`, `ana_chuva_acumulada_mm`, `clima_precip_mm`, `clima_pressao_nm_hpa`, `clima_vento_vel_kmh`, `clima_vento_dir_graus`, `clima_vento_rajada_kmh`, `clima_umid_solo_0_7cm`, `clima_umid_solo_7_28cm`, `guaiba_loc3_vento_vel_10m_kmh`, `guaiba_loc3_vento_u_10m_kmh`, `guaiba_loc3_vento_v_10m_kmh`, `guaiba_loc4_vento_vel_10m_kmh`, `guaiba_loc4_vento_u_10m_kmh`, `guaiba_loc4_vento_v_10m_kmh`, `chuva_bacia_guaiba_mm`, `chuva_bacia_gravatai_mm`, `chuva_bacia_cai_mm`.

Variáveis derivadas pelo script (todas usam só dados até a hora t):

- tendência da cota de Mauá, Jacuí, Sinos e Taquari e da vazão dos três rios em 1, 3, 6, 12 e 24 h;
- chuva acumulada em 6, 24 e 72 h nas bacias Jacuí, Sinos, Taquari, Guaíba, Caí e Gravataí;
- direção do vento convertida em seno e cosseno;
- `ana_chuva_acumulada_mm` (contador) convertido em chuva por hora.

As últimas **72 h** de dados são necessárias para os acumulados de chuva.

---

## Como o modelo funciona

- **DMS (Direct Multi-Step):** um modelo separado para cada horizonte, de 1 a 36 h. São 36 horizontes × 2 quantis = 72 modelos LightGBM. O erro de uma hora não se propaga para as seguintes.
- **Alvo:** a variação da cota de t até t+h. A cota prevista é a cota atual mais essa variação.
- **Perda pinball** (`objective="quantile"`), com α = 0,5 e α = 0,9.
- **Peso na subida:** no treino do horizonte h, as horas com cota real em t+h entre 150 e 350 cm e subida de pelo menos 5 cm desde t têm peso 10; as demais, peso 1.
- **Hiperparâmetros:** 500 árvores, taxa de aprendizado 0,05, 31 folhas, mínimo de 50 amostras por folha, subamostragem de 80 % das horas e 80 % das features por árvore, semente 0.

---

## Desempenho (validação walk-forward, 2023 a 2026)

Cada ano foi previsto por modelos treinados só com os anos anteriores (cerca de 34 mil emissões por horizonte). "Persistência" = repetir a cota atual.

| Horizonte | MAE | MAE persistência | MAE na subida | Viés na subida | Cobertura da q90 |
| --- | --- | --- | --- | --- | --- |
| 1 h | 1,1 cm | 1,5 cm | 3,8 cm | −3,6 cm | 89 % |
| 6 h | 4,4 cm | 6,6 cm | 7,9 cm | −7,1 cm | 89 % |
| 12 h | 6,7 cm | 10,1 cm | 10,2 cm | −8,0 cm | 89 % |
| 24 h | 8,9 cm | 12,2 cm | 14,8 cm | −11,8 cm | 90 % |
| 36 h | 11,2 cm | 16,2 cm | 18,1 cm | −15,1 cm | 90 % |

- O erro médio fica cerca de 26 a 34 % abaixo da persistência em todos os horizontes.
- **Alertas de 259 cm:** o Alerta saiu antes do cruzamento real nas 7 cheias de 2023 a 2026, de 8 a 72 h antes, com 8 episódios de alarme falso no período.
- **Cheia de maio de 2024:** a subida mais rápida do histórico; o Alerta saiu só 8 h antes.

O relatório completo tem as tabelas por faixa de cota, por cheia e de alarmes falsos.

---

## Variante com perda de Sobolev

A previsão central é treinada com a perda de Sobolev, que compara a trajetória de 36 h com a real no nível e na inclinação:

perda = Σ_h peso_h · [ e_h² + λ · (e_h − e_{h−1})² ],  com e_0 = 0

e_h é o erro da cota prevista em t+h, e o segundo termo é o erro da inclinação (cm/h). Como a perda liga horizontes vizinhos, os 36 modelos LightGBM são treinados juntos (uma árvore por rodada em cada um, com o gradiente da trajetória inteira). Para o treino convergir, cada modelo prevê uma coordenada z_k de uma base em que a perda fica separável (z = U·Δ, UᵀU = I + λ·DᵀD); a trajetória volta por Δ = U⁻¹·z. Mesmas features, hiperparâmetros e peso 10 na subida. A q90 é a do modelo pinball.

**λ = 100**, escolhido com treino 2018–2021 e validação em 2022 (menor MAE médio na subida; λ = 10 ficou praticamente empatado).

Walk-forward 2023–2026 (Sobolev / pinball q50):

| Horizonte | MAE geral | MAE na subida | Viés na subida | Erro da inclinação na subida |
| --- | --- | --- | --- | --- |
| 1 h | 1,18 / 1,08 cm | 5,90 / 3,81 cm | −4,6 / −3,6 cm | — |
| 6 h | 4,48 / 4,35 cm | 8,38 / 7,92 cm | −7,3 / −7,1 cm | 1,97 / 2,09 cm/h |
| 12 h | 6,74 / 6,73 cm | 11,06 / 10,20 cm | −8,6 / −8,0 cm | 1,91 / 2,56 cm/h |
| 24 h | 8,90 / 8,85 cm | 14,78 / 14,78 cm | −10,9 / −11,8 cm | 1,87 / 2,72 cm/h |
| 36 h | 11,30 / 11,17 cm | 17,67 / 18,07 cm | −13,7 / −15,1 cm | 1,68 / 3,11 cm/h |

- A trajetória Sobolev é cerca de 3 vezes mais lisa e acompanha melhor a inclinação da subida a partir de 6 h.
- No nível, o Sobolev perde para o pinball até cerca de 20 h e empata depois; em 36 h ganha na subida.
- Nas horas curtas, a perda quadrática persegue os saltos bruscos da série da cota (até 149 cm em 1 h); a mediana do pinball os ignora.
- Contra o mesmo treino sem o termo de inclinação (λ = 0), o termo de Sobolev reduz o MAE na subida em 7 % na média e 14 % em 36 h.

Retreinar e reavaliar a variante:

```bash
python modelo_dms_36h.py treinar $CSV --perda sobolev --lambda_sobolev 100 \
    --q90_de modelo_dms_36h.joblib --saida modelo_dms_36h_sobolev.joblib   # ~8 min
python modelo_dms_36h.py avaliar $CSV --perda sobolev --lambda_sobolev 100 \
    --q90_de avaliacao_dms.pkl --saida avaliacao_sobolev.pkl               # ~25 min
python modelo_dms_36h.py metricas $CSV --avaliacao avaliacao_sobolev.pkl --prefixo sobolev
```

(`$CSV` = `--jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv`)

---

## Pipeline completo

Os dados vêm da API da ANA (cota, vazão e chuva das estações) e do Open-Meteo (pressão, vento, umidade do solo e chuva das bacias), concatenados por estação em um CSV cada.

```bash
# Conferir os CSVs: colunas exigidas, horas faltando, horas imputadas e se a última hora é imputada
python modelo_dms_36h.py checar --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv

# Rodar tudo em ordem: checagem -> walk-forward -> métricas -> treino final -> previsão (~1 h 15 min)
python modelo_dms_36h.py pipeline --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv \
    --maua maua.csv --ate 2026-10-18 --pasta resultados

# Versão mínima, só para testar que o fluxo roda (~20 s; os resultados não valem como modelo)
python modelo_dms_36h.py pipeline ... --pasta teste --teste_rapido
```

A pasta indicada recebe `checagem_entradas.csv`, `avaliacao_dms.pkl`, os 4 CSVs de métricas, o modelo `.joblib` e `previsao_36h.csv`. O comando `prever` avisa quando a cota de alguma estação na hora da emissão é imputada.

As análises de todos os modelos estudados estão no notebook `analises_modelos_cota_maua.ipynb`.

### Pipeline com MLflow

`pipeline_mlflow.py` roda as mesmas etapas e registra tudo no MLflow (por padrão em `./mlflow.db`). Ele precisa do `modelo_dms_36h.py` na mesma pasta.

```bash
python pipeline_mlflow.py --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
    --ate 2026-10-18 --registrar cota-guaiba-maua-dms-36h

mlflow ui --backend-store-uri sqlite:///mlflow.db      # abre em http://127.0.0.1:5000
```

| Run | O que registra |
| --- | --- |
| `pipeline` (principal) | hiperparâmetros, peso na subida, limiares, data de corte, hash MD5 dos CSVs, os 4 CSVs como datasets, cópia do código |
| `1_checagem` | % de horas imputadas por estação, se a última hora é imputada, `checagem_entradas.csv` |
| `2_walk_forward` | MAE, RMSE, R² da variação, KGE, viés, erro na subida e cobertura da q90 **por horizonte** (step = h), antecedência dos avisos por cheia, alarmes falsos, CSVs de métricas e o gráfico de erro por horizonte |
| `3_treino_final` | o modelo no formato MLflow (pyfunc, com assinatura e exemplo de entrada), o `.joblib`, período de treino; com `--registrar`, uma nova versão no Model Registry |
| `4_previsao` | trajetória de 36 h, nível de aviso, q90 máxima e se a cota de Mauá de entrada era imputada |

Usar o modelo registrado em outro programa:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
modelo = mlflow.pyfunc.load_model("models:/cota-guaiba-maua-dms-36h/1")
saida = modelo.predict(df)   # df: as 102 features + coluna "cota_atual_cm" (medida)
# saída: central_h1..central_h36, q90_h1..q90_h36 (cm) e "nivel" (normal, ATENCAO, ALERTA)
```

Para servir como API: `mlflow models serve -m models:/cota-guaiba-maua-dms-36h/1 -p 5001`.

---

## Retreinar e reavaliar (opcional)

```bash
# Treinar os 72 modelos com todo o dataset (~17 min com --n_jobs 1)
python modelo_dms_36h.py treinar --jacui jacui.csv --sinos sinos.csv \
    --taquari taquari.csv --maua maua.csv --saida modelo_dms_36h.joblib

# Treinar só até uma data (ex.: até 17/10/2026 23h, antes da cota imputada de out–nov/2026)
python modelo_dms_36h.py treinar --jacui jacui.csv --sinos sinos.csv \
    --taquari taquari.csv --maua maua.csv --ate 2026-10-18 \
    --saida modelo_dms_36h_ate_17out2026.joblib

# Avaliar em walk-forward (~50 min para 2023–2026)
python modelo_dms_36h.py avaliar --jacui jacui.csv --sinos sinos.csv \
    --taquari taquari.csv --maua maua.csv --anos 2023 2024 2025 2026 \
    --saida avaliacao_dms.pkl

# Métricas e alertas a partir da avaliação (4 CSVs na pasta indicada)
python modelo_dms_36h.py metricas --jacui jacui.csv --sinos sinos.csv \
    --taquari taquari.csv --maua maua.csv --avaliacao avaliacao_dms.pkl \
    --pasta resultados
```

---

## Conteúdo do `modelo_dms_36h.joblib`

Um dicionário com:

| Chave | Conteúdo |
| --- | --- |
| `modelos` | `{h: {0.5: modelo_q50, 0.9: modelo_q90}}` para h = 1 a 36 |
| `features` | lista e ordem das 102 colunas de entrada |
| `horizontes`, `quantis` | `[1, ..., 36]` e `(0.5, 0.9)` |
| `peso_subida` | 10 |
| `limiar_atencao_cm`, `limiar_alerta_cm` | 230 e 259 |
| `treinado_de`, `treinado_ate` | 2018-08-01 00:00 e 2026-11-17 20:00 |
| `versoes` | versões do lightgbm, pandas e numpy usadas no treino |

O `modelo_dms_36h_sobolev.joblib` tem as mesmas chaves de configuração, mais `perda` = "sobolev", `lambda_sobolev` = 100, `sobolev` (os 36 modelos centrais, a base `U`, `M` = U⁻¹ e o ponto de partida `base`) e `q90` (`{h: modelo_q90}`).

---

## Limitações

- **Atraso na subida:** nas subidas de cheia a previsão fica abaixo da cota real, e o atraso cresce com o horizonte (cerca de −7 cm em 6 h e −15 cm em 36 h). O modelo só vê a chuva que já caiu; não usa previsão de chuva.
- **Poucas cheias para validar:** 7 cruzamentos de 259 cm no período testado e um único evento acima de 350 cm.
- **Cota de Mauá em parte preenchida** no histórico, sobretudo na cheia de 2024.
- **A q90 cobre só 43 a 57 % das horas de subida.** Para mais margem, aplique uma correção conformal por situação.
- **Sem contingência para dados ausentes:** se faltar alguma entrada, a emissão recua até a última hora completa. Este modelo não foi treinado com sensor dropout.
- **A trajetória do modelo pinball pode ter pequenos saltos** entre horas vizinhas, porque cada horizonte tem o seu modelo. A variante Sobolev reduz isso.

Use como apoio à decisão, junto com a análise de um hidrólogo, e rode em paralelo (modo sombra) antes de usar para alertas oficiais.
