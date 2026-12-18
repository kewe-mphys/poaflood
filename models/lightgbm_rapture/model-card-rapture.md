---
language:
- pt
license: mit
library_name: lightgbm
tags:
- time-series
- hydrology
- flood-forecasting
- lightgbm
- quantile-regression
- guaiba
datasets:
- ana-telemetria
- open-meteo
- inmet-a882
metrics:
- mae
- rmse
- lead-time
- q90-coverage
---

# Rapture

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
O **Rapture** é um modelo de previsão horária da cota do Lago Guaíba na estação Cais Mauá (Porto Alegre, RS; código ANA 87450004) para as 36 horas seguintes. A cada hora ele entrega a trajetória mediana, um limite superior (q90) e um nível de aviso: normal, **Atenção** (q90 ≥ 230 cm) ou **Alerta** (q90 ≥ 259 cm). Opera só com medições passadas, sem previsões meteorológicas futuras, e foi feito como ferramenta de apoio à decisão para dar mais tempo de preparação antes de uma cheia.

### Inputs
* **Janela histórica:** a hora da emissão e as 72 horas anteriores (`1h` de resolução), resumidas em **102 variáveis** de Mauá e dos afluentes Jacuí, Sinos e Taquari: cota, vazão, pressão, vento (velocidade, rajada e direção em seno e cosseno), umidade do solo (`0–7 cm` e `7–28 cm`), chuva da ANA e chuva média de seis bacias, vento sobre o Guaíba em dois pontos, tendências de cota e vazão em `1`, `3`, `6`, `12` e `24h` e chuva acumulada em `6`, `24` e `72h`.
* **Estado dos sensores:** o modelo exige todas as entradas preenchidas. Se faltar alguma, a emissão recua até a última hora completa. A coluna `cota_imputada` (opcional) não entra no modelo, mas faz o script avisar quando a cota usada na emissão foi preenchida, e não medida.

### Outputs
* **Previsão pontual:** trajetória de 36 cotas, em cm, de $t+1\text{h}$ a $t+36\text{h}$: a mediana (q50), obtida como cota atual + variação prevista ($\Delta h_{t+h} = h_{t+h} - h_t$).
* **Incerteza:** limite superior **q90** hora a hora, por regressão quantílica.
* **Nível de aviso:** Atenção ou Alerta quando alguma hora da trajetória q90 passa de 230 cm ou de 259 cm; o script informa também a partir de que hora a mediana e a q90 passam de 259 cm.

### Architecture
**72 regressores LightGBM** (36 horizontes × quantis 0,5 e 0,9) na estratégia DMS (*direct multi-step*): cada hora futura é prevista diretamente a partir da hora atual, sem reaproveitar previsões anteriores. Cada modelo prevê a variação da cota até $t+h$ com perda pinball (`objective="quantile"`). As horas de subida de cheia (cota real em $t+h$ entre 150 e 350 cm e alta de pelo menos 5 cm) têm **peso 10** no treino.

Hiperparâmetros fixos, sem busca automática, iguais nos 72 modelos: 500 árvores, taxa de aprendizado 0,05, 31 folhas, mínimo de 50 amostras por folha, 80 % das horas e 80 % das variáveis por árvore, semente 0 (`config.json`).

Para comandos, configuração, registro de versões e monitoramento, consulte o [`README.md`](./README.md); o código está em [`modelo_dms_36h.py`](./modelo_dms_36h.py).

### Metadata
* **Developed by:** Grupo 12 — João Dutra, João Ritter, Jean Angelo, Gabriel Pôrto, Gabriel Kondach, Gabriel Jacobi e Kauã Ecker (Residência em IA — Instituto Eldorado)
* **License:** MIT
* **Repository:** https://github.com/kewe-mphys/poaflood
* **Version:** v1 em produção, `modelos/modelo_dms_36h_ate_17out2026.joblib` (SHA-256 `0aebbc3d28af899b…`, 41 MB)

---

## Model Data

### Training Dataset
* **Treino (modelo final):** séries horárias de `2018-08-01 00h` a `2026-10-17 23h` (cotas-alvo). O corte deixa de fora o período seguinte, em que a cota de Mauá do dataset é preenchida, e não medida.
* **Validação:** `2022`, com treino até `2021` (comando `validar`). Serve só para relatar o desempenho dos hiperparâmetros, que são fixos.
* **Teste:** `2023` a `2026` em walk-forward: cada ano previsto só com os anos anteriores. Não entra em nenhuma escolha.
* **Fontes:** dados telemétricos públicos de cota, vazão e chuva da ANA (estações 87450004, 85900000, 87382000 e 86510000), complementados por precipitação, pressão, vento, umidade do solo e chuva média das bacias do Open-Meteo (*Weather data by [Open-Meteo.com](https://open-meteo.com/)*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) e pela chuva da estação A882 do INMET (Teutônia).
* **Dados preenchidos:** no período de treino, 22 % das horas da cota de Mauá e 43 % das da cota do Jacuí são imputadas (66 % da cota de Mauá em 2024). A cota passou de 259 cm em 9 ocasiões e só uma vez de 350 cm (maio de 2024).

### Data Processing
Concatenação por estação em grade horária estrita (`1h`) de `2018-08-01` a `2026-11-17` (72.741 horas); controle de qualidade (deslocamentos de sensor e picos no Sinos, leituras suspeitas no Taquari, falhas longas no Jacuí); preenchimento de falhas por interpolação (linear ou PCHIP), estação vizinha (Gasômetro, com reta calibrada, em Mauá), curva-chave, regressão, gradient boosting e Open-Meteo ou INMET para a chuva; e marcação da origem de cada valor (`*_origem`, `*_metodo`, `*_imputada`).

No modelo: o contador de chuva da ANA vira chuva por hora, a direção do vento vira seno e cosseno, e são calculadas as tendências (`1–24h`) e os acumulados de chuva (`6–72h`), sempre só com valores até a hora da emissão. Não há padronização (árvores não precisam). As colunas `solo_estacao` ficam de fora por decisão de projeto.

---

## Implementation and Distribution

### Hardware & Software
* **Treinamento:** CPU comum (2 núcleos, `8 GB` de RAM), precisão `fp64`; cerca de `15 min` para os 72 modelos. Não precisa de GPU.
* **Inferência:** CPU padrão; menos de `1 s` por trajetória de 36 h, mais a leitura dos CSVs.
* **Stack:** Python 3.11+ (treinado no 3.13.18), `lightgbm 4.7.0`, `scikit-learn 1.9.1`, `pandas 3.0.5`, `numpy 2.5.3`, `scipy 1.18.1`, `joblib 1.6.0`.

### Distribution
Disponibilizado em código aberto sob licença MIT (`modelos/modelo_dms_36h_ate_17out2026.joblib`, com os quatro CSVs de entrada), para uso por linha de comando (`python modelo_dms_36h.py prever ...`) ou como função Python. Cada versão fica registrada em `modelos/registro.json` com o hash do arquivo, e um workflow mensal do GitHub Actions monitora o erro recente e a deriva das entradas.

---

## Evaluation

### Approach
O modelo foi avaliado fora da amostra em **walk-forward anual com janela expansiva**: cada ano de `2023` a `2026` (até `2026-11-17`) foi previsto por modelos treinados só com os anos anteriores, em **34.004 emissões × 36 horizontes**, incluindo a **cheia histórica de maio de 2024**. A referência é a persistência (repetir a cota atual). As métricas foram medidas contra a série parcialmente imputada. A emissão de `2026-11-17 20h` foi conferida também com a cota medida, recebida depois.

### Results — Erro Médio Absoluto (MAE) e Cobertura

| Horizonte | Persistência (Geral / Subida) | **Rapture (MAE / RMSE)** | Rapture na Subida (MAE / Viés) | Cobertura da q90 (Geral / Subida) |
| :--- | :---: | :---: | :---: | :---: |
| **+01h** | 1,5 / 7,6 cm | **1,1 / 2,2 cm** | 3,8 / −3,6 cm | 89 / 50 % |
| **+06h** | 6,6 / 13,7 cm | **4,4 / 6,5 cm** | 7,9 / −7,1 cm | 89 / 52 % |
| **+12h** | 10,1 / 17,9 cm | **6,7 / 9,5 cm** | 10,2 / −8,0 cm | 89 / 56 % |
| **+24h** | 12,2 / 24,9 cm | **8,9 / 12,9 cm** | 14,8 / −11,8 cm | 90 / 57 % |
| **+36h** | 16,2 / 29,7 cm | **11,2 / 16,0 cm** | 18,1 / −15,1 cm | 90 / 55 % |

*Subida: horas com a cota real entre 150 e 350 cm e pelo menos 5 cm acima da cota na emissão. Viés negativo = previsão abaixo do rio.*

### Results — Erro por Faixa de Cota (RMSE)

| Faixa da cota real | +06h | +12h | +24h | +36h |
| :--- | :---: | :---: | :---: | :---: |
| < 100 cm | 5,7 cm | 8,3 cm | 10,2 cm | 12,4 cm |
| 100–150 cm | 7,3 cm | 10,5 cm | 13,1 cm | 15,2 cm |
| 150–200 cm | 6,5 cm | 9,8 cm | 14,9 cm | 18,5 cm |
| 200–259 cm | 7,2 cm | 10,2 cm | 14,6 cm | 17,3 cm |
| 259–350 cm | 6,7 cm | 11,3 cm | 17,8 cm | 22,9 cm |
| ≥ 350 cm (só maio/2024) | 7,2 cm | 14,0 cm | 29,8 cm | 47,3 cm |

### Results — Antecedência Operacional por Cota Crítica

| Cheia | Cruzamento Real de 259 cm | Atenção (q90 ≥ 230 cm) | **Alerta (q90 ≥ 259 cm)** | Mediana ≥ 259 cm |
| :--- | :---: | :---: | :---: | :---: |
| Set/2023 (1) | 14/Set 05:00 | +72 h | **+23 h** | +7 h |
| Set/2023 (2) | 18/Set 12:00 | +72 h | **+72 h** | +48 h |
| Nov/2023 | 19/Nov 16:00 | +72 h | **+50 h** | +40 h |
| **Mai/2024** | 02/Mai 06:00 | +16 h | **+8 h** | +8 h |
| Jun/2024 | 19/Jun 22:00 | +71 h | **+46 h** | +42 h |
| Jun/2025 | 21/Jun 03:00 | +52 h | **+41 h** | +39 h |
| Jul/2026 | 31/Jul 21:00 | +65 h | **+16 h** | +9 h |

*Antecedência medida até 72 h; valores de 72 h refletem o rio já alto por dias. De 01/01/2023 a 17/11/2026 houve 8 episódios de Alerta falso e 19 de Atenção falsa.*

### Results — Conferência com Dados Reais
Na emissão de `2026-11-17 20h`, com a cota **medida** de Mauá na entrada, o Rapture errou em média **3,7 cm** nas 28 horas conferidas (RMSE 5,0 cm, erro máximo 12,5 cm), contra 5,8 cm da persistência, e a cota real ficou abaixo da q90 em todas as horas.

---

## Intended Usage and Limitations

### Intended Usage
* Apoio à decisão no monitoramento da cota do Lago Guaíba (Cais Mauá) em janelas de até 36 horas, com triagem de risco (Atenção e Alerta) por equipes técnicas, em paralelo aos sistemas oficiais.
* Pesquisa, ensino e comparação com outros modelos hidrológicos ou de aprendizado de máquina.
* Uma previsão só deve ser usada com a cota de Mauá **medida** na hora da emissão, os quatro CSVs completos, a cota dentro do que o modelo viu no treino (até 511 cm) e revisão de uma pessoa com formação em hidrologia.

### Out-of-Scope Usage
* Emissão automática de alerta oficial, sem revisão humana, ou uso como única base para evacuar áreas, fechar comportas ou avisar a população.
* Previsões acima de 36 horas, ou para outras estações e trechos do rio.
* Entradas com a cota **imputada ou estimada** na hora da emissão, ou de outra fonte, unidade ou frequência sem retreino.
* Cheias muito acima do histórico (máximo de 511 cm, em maio de 2024): as árvores não extrapolam.
* Decidir quais bairros ou pessoas recebem aviso: o modelo prevê o nível num único ponto.

### Known Limitations
* **Atraso nas subidas:** nas subidas de cheia a previsão fica abaixo do rio, e o atraso cresce com o horizonte (viés de −7 cm em `+06h` e −15 cm em `+36h`). Sem previsão de chuva, o modelo só vê a água que já caiu.
* **Subidas muito rápidas:** na cheia de maio de 2024, o Alerta saiu só 8 h antes de a cota passar de 259 cm, e o erro médio em `+36h` nessa cheia foi de cerca de 60 cm.
* **Sem tratamento de dados ausentes:** se faltar alguma entrada, a emissão recua até a última hora completa; com a cota de Mauá imputada (86,7 cm contra 78 cm medidos em 17/11/2026), a trajetória ficou cerca de 14 cm acima do rio.
* **Poucas cheias e dados preenchidos:** 9 cruzamentos de 259 cm no treino, um só acima de 350 cm, e parte importante da cota de Mauá e do Jacuí imputada.
* **Escolha do peso no período de teste:** o peso 10 na subida foi escolhido comparando resultados no mesmo walk-forward de 2023 a 2026; as métricas podem ser um pouco otimistas.
* **Validade no tempo:** mudanças no leito, nas estações ou nas obras de proteção podem alterar a relação aprendida.

---

## Risks and Mitigations

* **Subestimação de risco em decisões críticas:** decisões de evacuação ou fechamento de comportas devem considerar a trajetória **q90**, e não só a mediana. Mesmo a q90 fica acima da cota real em só 43 a 57 % das horas de subida; recomenda-se uma correção conformal por situação antes de uso operacional.
* **Aviso tarde demais em subidas rápidas:** em maio de 2024 o Alerta veio só 8 h antes. Rodar em paralelo aos sistemas oficiais (modo sombra) e com revisão de um hidrólogo; incluir previsão de chuva por bacia para os horizontes de 12 a 36 h.
* **Alarmes falsos:** 8 episódios de Alerta e 19 de Atenção falsos em quase quatro anos de teste desgastam a confiança nos avisos. Toda previsão mostrada a alguém deve trazer a faixa até a q90, a hora da emissão e o aviso de que é experimental.
* **Entrada imputada:** o script avisa quando a cota usada na emissão foi preenchida; nesse caso, não emitir ou marcar a previsão como não confiável.
* **Deriva e envelhecimento do modelo:** o comando `monitorar` (todo mês, pelo GitHub Actions) compara o erro recente com o do teste e acusa deriva nas entradas; o `atualizar` retreina e compara com a versão de produção, que só muda com a decisão de uma pessoa.
* **Equidade:** o mesmo nível em Mauá afeta cada bairro de um jeito, e áreas baixas ou fora do sistema de proteção podem ser atingidas antes dos limiares usados aqui.
* **Privacidade e LGPD:** os dados de treino e as previsões não têm dados pessoais (Lei nº 13.709/2018, art. 5º, I): são medidas de nível, vazão, chuva e clima. O modelo roda na máquina de quem o usa e não coleta dados. Se for ligado a dados de pessoas (cadastros, alertas por telefone), esse tratamento passa a exigir base legal (art. 7º) e os princípios da lei (art. 6º).
* **Licenças das fontes:** os dados do Open-Meteo exigem crédito à fonte (CC BY 4.0), e o uso gratuito da API deles é só não comercial; a ANA e o INMET devem ser citados como fontes.
