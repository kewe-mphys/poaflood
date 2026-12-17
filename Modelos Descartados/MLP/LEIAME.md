# MLP quantílico: resultados para comparação

Responsável: João Pedro Ritter de Abreu
Modelo: MLP (Perceptron Multicamadas) quantílico, ensemble de 5 sementes, com calibração conformal (CQR)
Objetivo: prever o nível do Guaíba no **Cais Mauá** (P10, P50 e P90) para **+8 h, +12 h, +24 h e +36 h**

---

## 1. Arquivos deste pacote

```
mlp_poa/
├── LEIAME.md                  ← este arquivo
├── poa_flood_mlp_colab.ipynb  ← notebook completo (Colab): treino, avaliação, gráficos e modelo final
├── mlp_poa.py                 ← módulo Python: monta as features, carrega o modelo e prevê
├── exemplo_previsao.py        ← exemplo de uso do módulo
├── requirements.txt           ← dependências
├── modelo_final/              ← MODELO TREINADO (todos os dados)
│   ├── config.json            ← ordem das 82 features, normalização, margens da conformal, regras de dados
│   └── rede_0.pt … rede_4.pt  ← pesos das 5 redes do ensemble (PyTorch)
└── avaliacao/                 ← RESULTADOS DA AVALIAÇÃO (walk-forward 2023–2026)
    ├── previsoes_teste.csv        ← todas as previsões hora a hora (P10/P50/P90 e valor real)
    ├── metricas_gerais.csv        ← métricas dos 4 anos juntos, por horizonte
    ├── metricas_por_ano_horizonte.csv
    ├── cheia_maio_2024.csv        ← métricas só no período da cheia
    ├── kpi1_eventos_detalhado.csv ← cada evento de cheia com a antecedência
    └── metricas.json              ← métricas brutas do notebook (épocas, margens)
```

**Dois conjuntos de modelos, para dois usos diferentes:**
- `avaliacao/`: previsões de 4 modelos walk-forward. Cada um treinou **só com o passado** do seu ano
  de teste. **Use estes números para comparar com os outros modelos.**
- `modelo_final/`: um modelo treinado com **todos os dados** (2018 a out/2026), para **usar de verdade**
  (na API). Não use ele para avaliar datas passadas: ele já viu esses dados no treino.

**Formato de `avaliacao/previsoes_teste.csv`:** uma linha por hora de **emissão** (`data_hora_emissao`).
`p50_12h`, `p10_conf_12h`, `p90_conf_12h` e `alvo_12h` se referem ao nível previsto ou real **12 h depois**
da emissão. `ano_teste` indica qual modelo do walk-forward gerou a linha.

### Como usar o modelo treinado

```bash
pip install -r requirements.txt
python exemplo_previsao.py pasta_com_os_csvs                     # hora mais recente
python exemplo_previsao.py pasta_com_os_csvs "2026-08-01 12:00"  # hora específica
```

A pasta precisa ter `maua.csv`, `jacui.csv`, `taquari.csv` e `sinos.csv` (dataset do Kaggle).
Em código:

```python
from mlp_poa import montar_base, criar_features, carregar_modelo, prever, status_alerta

modelo = carregar_modelo("modelo_final")
base = montar_base("pasta_com_os_csvs")
X = criar_features(base)[modelo["config"]["features"]].dropna()
previsao = prever(modelo, X.tail(1))          # colunas p10_8h, p50_8h, p90_8h, ..., p90_36h (cm)
print(status_alerta(previsao.iloc[0], modelo["config"]))   # normal / atencao / alerta
```

- `prever` já aplica o ensemble (média das 5 redes) e a calibração conformal.
- `status_alerta` usa o **P90** contra as cotas de 250 cm (atenção) e 300 cm (alerta).
- O módulo foi conferido contra o notebook: mesmas features e mesmas previsões (diferença < 0,0001 cm).

**Atenção:** depois de 19/10/2026, os dados do Kaggle foram **gerados por modelo** em todas as estações
(não são medições). Para previsões reais, os CSVs precisam ser atualizados com dados novos da ANA e do
Open-Meteo, no mesmo formato.

## 2. Metodologia

### Dados
- Dataset do Kaggle `gabrielkondach/openmeteo`: `maua.csv`, `jacui.csv`, `taquari.csv` e `sinos.csv`, horários, de 01/08/2018 a 17/11/2026.
- **Alvo:** `cota_cm` do Cais Mauá.

### Regras de qualidade (importantes para a comparação)
1. **Features só com o passado.** Valores preenchidos por métodos que usam a leitura **seguinte** (`interpolado`, `interpolacao`, `linear`, `pchip`, `media_hgb_linear`, `hgb_bordas_ambas`, `hgb_borda_fim`, `curva_chave_cota_interpolada`) foram trocados pelo **último valor conhecido**, como aconteceria em tempo real. Afeta principalmente o Jacuí (cerca de 27 mil horas interpoladas).
2. **Alvo confiável.** O modelo só aprende e só é avaliado onde o nível do Mauá é `observado`, `gasometro_reta_calibrada` ou `pchip` (lacunas de até 24 h). Ficam de fora os valores gerados por ML (`hgb_*`, `media_hgb_linear`), incluindo todo o trecho depois de 19/10/2026.

### Features (82)
- **Mauá:** nível atual e com defasagens de 1, 2, 3, 6, 12, 24 e 48 h; variação em 1, 6 e 24 h.
- **Jacuí, Taquari e Sinos:** cota e vazão com defasagens de 0, 6, 12, 24, 48 e 72 h; variação da cota em 24 h.
- **Chuva por bacia** (Guaíba, Caí, Gravataí, Jacuí, Taquari, Sinos): acumulada em 6, 24 e 72 h.
- **Vento** (componentes u e v em 2 pontos): valor atual e médias de 12 e 24 h.
- **Sazonalidade:** seno e cosseno do dia do ano.

### Modelo
- MLP: 82 entradas → 128 → 64 neurônios (ReLU, dropout 0,1) → 12 saídas (3 quantis × 4 horizontes).
- Perda: **Pinball Loss**. Otimizador: Adam, taxa 0,001, lote 256, early stopping com paciência de 10 épocas.
- O alvo é a **variação** do nível (nível futuro − nível atual); depois soma-se o nível atual.
- **Ensemble:** 5 redes (sementes 0 a 4), usando a média das previsões.
- **Calibração conformal (CQR):** a faixa P10–P90 é ajustada com os erros da validação para cerca de 80% de cobertura.

### Validação walk-forward
- Um modelo por ano de teste (**2023, 2024, 2025 e 2026**), treinado com **todo o histórico anterior**.
- Validação: os 15% finais do histórico (early stopping e conformal).
- Purga de 36 h entre treino, validação e teste.
- Nenhum embaralhamento entre períodos.

---

## 3. Resultados gerais (4 anos de teste juntos)

| Horizonte | MAE (cm) | RMSE (cm) | Viés (cm) | Persistência (cm) | Ganho × persistência | Erro ≤ 10 cm | Erro ≤ 20 cm | Cobertura P10–P90 | Largura (cm) |
|---|---|---|---|---|---|---|---|---|---|
| +8 h | **5,25** | 7,81 | −0,6 | 8,16 | **35,7%** | 87,1% | 98,0% | 78,6% | 15,7 |
| +12 h | **6,43** | 9,33 | −0,9 | 10,15 | **36,7%** | 80,8% | 96,4% | 78,9% | 19,4 |
| +24 h | **8,60** | 12,52 | −1,5 | 12,26 | **29,9%** | 70,6% | 91,3% | 80,9% | 27,0 |
| +36 h | **10,85** | 15,63 | −2,2 | 16,23 | **33,1%** | 60,1% | 86,1% | 80,2% | 33,9 |

- **Persistência:** referência "o nível daqui a h horas = o nível de agora".
- **Erro ≤ X cm:** % das horas em que o P50 errou no máximo X cm.
- Cobertura e largura são da faixa **com conformal**.

### MAE do P50 por ano (cm)

| Ano | +8 h | +12 h | +24 h | +36 h |
|---|---|---|---|---|
| 2023 | 4,86 | 5,92 | 8,09 | 10,12 |
| 2024 | 5,97 | 7,38 | 9,63 | 12,22 |
| 2025 | 5,11 | 6,32 | 8,62 | 10,91 |
| 2026 | 4,96 | 5,92 | 7,81 | 9,85 |

### Cobertura P10–P90 com conformal por ano (meta ~80%)

| Ano | +8 h | +12 h | +24 h | +36 h |
|---|---|---|---|---|
| 2023 | 80,0% | 81,1% | 82,6% | 82,5% |
| 2024 | 72,2% | 72,0% | 75,6% | 74,7% |
| 2025 | 82,8% | 82,6% | 83,5% | 82,3% |
| 2026 | 79,7% | 80,6% | 82,2% | 81,9% |

---

## 4. KPI 1: antecedência por evento

Evento = hora em que o nível **observado** cruza a cota para cima, depois de ficar pelo menos 24 h abaixo dela.
Antecedência = maior horizonte em que a previsão emitida *h* horas antes já indicava a cota (P ≥ cota).

| Ano | Cota | Evento | Antecedência P50 | Antecedência P90 (conformal) | Pico em 7 dias |
|---|---|---|---|---|---|
| 2023 | 250 cm | 14/09 02h | 0 h | **12 h** | 270 cm |
| 2023 | 250 cm | 11/10 22h | 0 h | 0 h | 253 cm |
| 2023 | 250 cm | 19/11 08h | 24 h | **36 h** | 345 cm |
| 2023 | 300 cm | 27/09 09h | 0 h | 0 h | 318 cm |
| 2023 | 300 cm | 20/11 08h | 0 h | **36 h** | 345 cm |
| 2024 | 250 cm | 02/05 04h | 0 h | 0 h | 511 cm |
| 2024 | 250 cm | 19/06 05h | 24 h | **36 h** | 290 cm |
| 2024 | 250 cm | 03/07 20h | 0 h | **36 h** | 251 cm |
| 2024 | 300 cm | **02/05 14h** | 0 h | 8 h | **511 cm** |
| 2024 | 300 cm | 28/06 21h | 0 h | 0 h | 306 cm |
| 2025 | 250 cm | 20/06 21h | 0 h | **24 h** | 301 cm |
| 2025 | 300 cm | 25/06 08h | 0 h | **36 h** | 301 cm |
| 2026 | 250 cm | 31/07 05h | 36 h | **36 h** | 259 cm |

**Eventos antecipados com ≥ 12 h:** P50 = **3 de 13** | P90 com conformal = **8 de 13**

Observações:
- Vários eventos ficam a **poucos cm da cota**. Por exemplo, em 27/09/2023 o P90 de 24 h antes foi de cerca de 300 cm. Em rodadas diferentes (sementes, máquinas), o resultado variou entre **8 e 9 de 13**.
- No alerta de 300 cm da **cheia de maio/2024**, o P90 só passou da cota na previsão de **8 h** (12 h antes: 296 cm).
- Os valores previstos 8, 12, 24 e 36 h antes de cada evento estão em `kpi1_eventos_detalhado.csv`.

---

## 5. Cheia de maio de 2024 (25/04 a 10/06/2024)

| Horizonte | MAE (cm) | Viés (cm) | Erro máximo (cm) | Cobertura P10–P90 |
|---|---|---|---|---|
| +8 h | 8,5 | −7,1 | 93,8 | 61,7% |
| +12 h | 10,7 | −9,0 | 96,4 | 57,0% |
| +24 h | 14,5 | −11,0 | 109,0 | 61,5% |
| +36 h | 20,2 | −17,7 | 131,3 | 57,7% |

O modelo **subestima** a cheia em todos os horizontes (viés negativo). Para prever 2024, ele só tinha visto níveis de até 345 cm, e a cheia chegou a 511 cm.

---

## 6. Conclusão sobre o MLP

**Pontos fortes**
- Erro 30 a 37% menor que a persistência, em todos os anos e horizontes.
- Faixa P10–P90 calibrada (~80%) em 2023, 2025 e 2026.
- Resultado estável (ensemble) e reproduzível (Colab = execução local).
- Rápido: cerca de 2 min de treino para os 4 anos × 5 redes.

**Pontos fracos**
- Subestima cheias extremas e rápidas (maio/2024).
- Cobertura abaixo da meta em 2024 (72–76%).
- Pelo P50, quase não antecipa eventos (3 de 13). O alerta útil vem do **P90**.
- Em dias calmos, oscilações causadas pelo vento são difíceis de prever, porque o modelo não recebe a previsão do tempo.

---

## 7. Como comparar com os outros modelos

Para os números serem comparáveis, todos os modelos precisam usar:
1. o **mesmo dataset** (Kaggle `gabrielkondach/openmeteo`);
2. os **mesmos horizontes** (8, 12, 24 e 36 h);
3. o **mesmo walk-forward** (teste em 2023, 2024, 2025 e 2026, treinando com o histórico anterior);
4. as **mesmas regras de qualidade** (seção 2): features só com o passado e alvo confiável;
5. as **mesmas definições**: "acerto" = erro do P50 ≤ 10 cm; evento = cruzamento após 24 h abaixo da cota; cheia = 25/04 a 10/06/2024.

**Métricas sugeridas, em ordem de prioridade:**
1. Eventos antecipados com ≥ 12 h (KPI 1) e antecedência no alerta de 300 cm de maio/2024
2. Cobertura **e** largura da faixa P10–P90 (KPI 2)
3. Ganho sobre a persistência e MAE do P50
4. MAE e viés no período da cheia de maio/2024

**Tabela para preencher:**

| Modelo | Eventos ≥ 12 h | Alerta 300 cm (05/2024) | Cobertura (+12 h) | Largura (+12 h) | MAE +12 h | Ganho × persistência (+12 h) | Viés na cheia (+12 h) |
|---|---|---|---|---|---|---|---|
| MLP | 8–9 / 13 | 8 h | 78,9% | 19,4 cm | 6,43 cm | 36,7% | −9,0 cm |
| | | | | | | | |
| | | | | | | | |
