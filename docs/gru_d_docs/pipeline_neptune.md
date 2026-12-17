# Pipeline de Dados

Documentação do fluxo de coleta, tratamento e seleção de variáveis do **Neptune**.

```text
[ANA (HidroWeb)] ──► Cota, Vazão, Chuva ─────┐
                                              ├──► [Alinhamento 1h] ──► [Engenharia de Features (56)] ──► [StandardScaler] ──► Tensores
[Open-Meteo] ──────► Chuva, Solo, Vento ──────┘
```

---

## 1. Coleta de Dados

Os dados são coletados em resolução horária (`1h`) para o Lago Guaíba (estação de referência **Cais Mauá**) e suas três principais bacias contribuintes (**Jacuí**, **Sinos** e **Taquari**):

* **ANA / HidroWeb (Telemetria):**
  * Nível do rio (`cota`) e vazão (`vazao`) das estações fluviométricas.
  * Precipitação horária (`chuva`) das estações pluviométricas.
* **Open-Meteo (Reanálise / Grade Meteorológica):**
  * Precipitação horária complementar para cobrir falhas nos pluviômetros da ANA.
  * Umidade volumétrica do solo em duas profundidades (`0–7 cm` e `7–28 cm`) por sub-bacia.
  * Componentes zonais e meridionais do vento (`u`, `v`) sobre o sistema Guaíba / Lagoa dos Patos.

---

## 2. Tratamento e Padronização

* **Grade Temporal Fixa:** Todas as séries são convertidas para índice horário contínuo (`asfreq("1h")`), removendo registros duplicados.
* **Fusão Pluviométrica:** Falhas nos pluviômetros da ANA são preenchidas com os dados da Open-Meteo (`combine_first`); horas sem registro em ambas as fontes assumem `0.0 mm`.
* **Preservação de Falhas Telemétricas (`NaN`):** Leituras ausentes de nível, vazão e vento **não** recebem imputação prévia antes do modelo. Em vez disso, cada janela gera matrizes auxiliares com a máscara binária de disponibilidade ($M \in \{0, 1\}$) e o tempo decorrido desde a última leitura válida ($\Delta t$).
* **Normalização (`StandardScaler`):** Todas as 56 variáveis de entrada e os 36 alvos ($\Delta h_{t+1 \dots t+36}$) são padronizados com média zero e variância unitária. O `StandardScaler` é ajustado **exclusivamente** no conjunto de treino e apenas aplicado na validação e no teste para evitar vazamento de dados.

---

## 3. Seleção e Engenharia de Variáveis (56 Features)

As variáveis foram selecionadas com base no comportamento físico da bacia hidrográfica:

| Categoria | Variáveis Geradas | Justificativa Física |
| :--- | :--- | :--- |
| **Nível e Vazão** | Cotas e vazões brutas + diferenças de `3h` e `6h` | Captura o estado atual e a velocidade de subida/descida da água. |
| **Tempos de Trânsito** | Defasagens (`lags`) de cota, vazão e chuva acumulada (`12h`):<br>• Jacuí: `6h` e `12h`<br>• Sinos: `12h` e `18h`<br>• Taquari: `18h` e `24h` | Alinha a entrada do modelo ao tempo real de deslocamento da onda de cheia de cada rio até Porto Alegre. |
| **Chuva e Saturação** | Acumulados de chuva (`6h`, `12h`, `24h`), umidade ponderada do solo ($0{,}25 \cdot S_{0\text{--}7} + 0{,}75 \cdot S_{7\text{--}28}$) e produto chuva $\times$ solo | Representa a resposta não linear do escoamento superficial quando o solo já está encharcado. |
| **Forçante Eólica** | Tensão de cisalhamento ($u|u|$, $v|v|$) e médias móveis de `6h` | Modela o efeito de represamento ou escoamento causado pelo vento na superfície da água. |

---

## 4. Particionamento Temporal

Para evitar vazamento entre janelas sobrepostas (`72h` de entrada + `36h` de previsão), as partições são separadas por intervalos vazios (*gaps*) de **108 horas**:

* **Treino:** `2018-01-01` a `2023-10-15`
* **Gap Causal:** `108h`
* **Validação:** `2023-10-20` a `2024-04-15`
* **Gap Causal:** `108h`
* **Teste:** `2024-04-20` em diante (avaliação na cheia de maio de 2024)
