---
language:
- pt
license: mit
library_name: pytorch
tags:
- time-series
- hydrology
- flood-forecasting
- gru-d
- conformal-prediction
- guaiba
datasets:
- ana-hidroweb
- open-meteo
metrics:
- rmse
- lead-time
- peak-error
---

# Neptune

*Model cards fornecem informações essenciais sobre capacidades, dados, avaliação, uso pretendido e limitações do modelo.*

* **Model Information**
* **Model Data**
* **Implementation and Distribution**
* **Evaluation**
* **Intended Usage and Limitations**
* **Risks and Mitigations**

---

## Model Information

### Description
O **Neptune** é um modelo de previsão horária de nível de rio construído para operar de forma contínua durante enchentes e apagões telemétricos no Lago Guaíba (Porto Alegre, RS). O sistema dispensa preenchimento prévio de dados faltantes e não depende de previsões meteorológicas futuras, operando estritamente sobre medições passadas.

### Inputs
* **Janela histórica:** Últimas 72 horas (`1h` de resolução) de 56 variáveis hidrometeorológicas (cotas, vazões, precipitação, umidade do solo e cisalhamento do vento) do Lago Guaíba (Cais Mauá) e dos rios afluentes (Jacuí, Sinos e Taquari).
* **Estado dos sensores:** Máscaras binárias de disponibilidade e tempo decorrido desde a última leitura válida ($\Delta t$), permitindo ingestão nativa de valores ausentes (`NaN`).

### Outputs
* **Previsão pontual:** Vetor de 36 variações horárias de nível ($\Delta h_{t+h} = h_{t+h} - h_t$), cobrindo o horizonte de $t+1\text{h}$ a $t+36\text{h}$.
* **Incerteza (opcional):** Intervalos de predição calibrados hora a hora via controlador causal **Conformal PID**.

### Architecture
Sistema em três etapas sequenciais: (1) modelos conceituais chuva-saturação para substituir a média histórica dos afluentes durante falhas, (2) regressão linear **Ridge** ponderada para extrapolação de extremos e (3) conjunto de 5 redes recorrentes **GRU-D** treinadas com perda de Sobolev ($H^2$) homocedástica para correção residual.

Para equações, diagrama completo e detalhes de treinamento, consulte [`ARCHITECTURE.md`](./ARCHITECTURE.md).

### Metadata
* **Developed by:** Grupo 12 — João Dutra, João Ritter, Jean Angelo, Gabriel Pôrto, Gabriel Kondach, Gabriel Jacobi e Kauâ Ecker (Residência em IA — Instituto Eldorado)
* **License:** MIT
* **Repository:** `[Adicionar link do repositório]`

---

## Model Data

### Training Dataset
* **Treino:** Séries horárias de `2018-01-01` a `2023-10-15`.
* **Validação:** `2023-10-20` a `2024-04-15` (separada por intervalo causal de `108h`).
* **Fontes:** Dados telemétricos públicos de cota, vazão e chuva da ANA (HidroWeb), complementados por dados de precipitação, umidade do solo (`0–7 cm` e `7–28 cm`) e vento da Open-Meteo.

### Data Processing
Reamostragem estrita em grade horária (`1h`), cálculo de tensões de cisalhamento do vento, índices de saturação do solo, taxas de variação (`3h` e `6h`) e defasagens físicas alinhadas ao tempo de trânsito da água por bacia (`6–12h` no Jacuí, `12–18h` nos Sinos e `18–24h` no Taquari). Padronização ajustada exclusivamente no conjunto de treino.

---

## Implementation and Distribution

### Hardware & Software
* **Treinamento:** 1× GPU NVIDIA CUDA (`< 100 MB` de VRAM alocada, precisão `fp32`).
* **Inferência:** Execução em CPU padrão (`< 2 GB` de RAM) em poucos milissegundos por previsão.
* **Stack:** Python 3.10+, PyTorch, `scikit-learn`, NumPy, Pandas.

### Distribution
Disponibilizado em código aberto sob licença MIT (`hybrid_afluentes_sobolev_homoscedastic_latest.pt`), voltado para integração via API em painéis de monitoramento público e sistemas internos da Defesa Civil.

---

## Evaluation

### Approach
O modelo foi avaliado fora da amostra na **cheia histórica de maio de 2024** no Lago Guaíba (`2024-04-27` a `2024-06-05` para o evento completo e `2024-04-30` a `2024-05-07` para a rampa rápida de subida), incluindo o apagão telemétrico real da régua do Cais Mauá ocorrido em 3 de maio de 2024.

### Results — Erro Quadrático Médio (RMSE) e Pico

| Horizonte | Persistência (Subida) | Ridge Backbone (Ev / Sub) | **Neptune Completo (Ev / Sub)** | Erro de Amplitude Máxima ($\Delta H_{\text{pico}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **+01h** | 3,39 cm | 6,68 / 9,11 cm | **4,65 / 8,03 cm** | **-0,5 cm** |
| **+06h** | 17,05 cm | 10,55 / 11,57 cm | **7,72 / 9,20 cm** | **-0,2 cm** |
| **+12h** | 31,37 cm | 13,46 / 17,37 cm | **10,99 / 13,81 cm** | **+3,6 cm** |
| **+24h** | 54,69 cm | 16,08 / 25,80 cm | **14,10 / 22,59 cm** | +9,5 cm |
| **+36h** | 75,28 cm | 18,28 / 28,48 cm | **17,08 / 26,90 cm** | **+14,5 cm** |

### Results — Antecedência Operacional por Cota Crítica

| Nível de Referência | Cota | Cruzamento Real | Antecedência do Alerta | Erro de Horário ($\Delta t_{\text{chegada}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Atenção** | 210 cm | 01/Mai 20:00 | **+37,0 h** | **-2,0 h** |
| **Alerta** | 250 cm | 02/Mai 04:00 | **+42,0 h** | **-8,0 h** |
| **Inundação (Cais Mauá)** | 300 cm | 02/Mai 13:00 | **+27,0 h** | **+0,0 h** (exato) |
| **Cheia Severa** | 400 cm | 04/Mai 00:00* | **+43,0 h** | -25,0 h* |
| **Cheia Extrema** | 450 cm | 04/Mai 11:00 | **+11,0 h** | -10,0 h |

*\*A régua do Cais Mauá saiu do ar após cruzar 300 cm e retornou em `04/Mai 00:00` já acima de 400 cm. O Neptune rastreou continuamente a travessia durante o apagão, projetando o cruzamento para `02/Mai 23:00`.*

---

## Intended Usage and Limitations

### Intended Usage
* Monitoramento contínuo de risco de inundação no Lago Guaíba (Cais Mauá) em janelas de até 36 horas.
* Apoio operacional à Defesa Civil e gestão de comportas durante falhas parciais ou totais da telemetria local.

### Out-of-Scope Usage
* Aplicação direta em outras bacias hidrográficas sem recalibração local.
* Previsões acima de 36 horas (excedem o tempo de deslocamento da chuva já observada na bacia).
* Mapeamento 2D de manchas de alagamento urbano ou avaliação estrutural de diques e bombas.

### Known Limitations
* **Vento futuro:** Por não utilizar previsões meteorológicas, o modelo não antecipa mudanças bruscas de vento sobre a Lagoa dos Patos nas 36 horas seguintes.
* **Apagões simultâneos:** A perda prolongada e simultânea de todos os sensores a montante reduz a precisão para o patamar dos modelos chuva-saturação ($R^2$ entre `0,30` e `0,58`).
* **Cristas achatadas:** Em cheias com topo plano ao longo de vários dias, variações menores que `10 cm` podem deslocar o horário previsto do pico absoluto ($\Delta t_{\text{pico}}$).

---

## Risks and Mitigations

* **Subestimação de risco em decisões críticas:** Decisões de evacuação ou fechamento de comportas devem considerar o limite superior do intervalo **Conformal PID** (ex.: cobertura de 90%), e não apenas a previsão pontual média.
* **Alarmes falsos pontuais:** Recomenda-se exigir confirmação em pelo menos **2 emissões horárias consecutivas** antes de disparar alertas automáticos de cruzamento de cota.
* **Opacidade sobre falhas em campo:** Interfaces operacionais devem exibir o percentual de sensores ativos junto à curva prevista para sinalizar quando a estimativa depende dos modelos chuva-saturação.
