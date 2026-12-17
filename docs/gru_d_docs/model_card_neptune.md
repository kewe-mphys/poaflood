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
- ridge
- missing-data
- guaiba
datasets:
- ana-telemetria
- open-meteo
metrics:
- rmse
- mae
- lead-time
- peak-error
- pod-far-csi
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
O **Neptune** é um modelo de previsão horária da cota do Lago Guaíba na estação Cais Mauá (Porto Alegre, RS; código ANA 87450004) para as 36 horas seguintes, feito para continuar funcionando durante enchentes e falhas da telemetria. Ele recebe as séries com os buracos (`NaN`) como estão, sem preenchimento prévio, e não depende de previsões meteorológicas futuras: opera só com medições passadas. Foi desenvolvido como ferramenta de apoio à decisão para a Defesa Civil e a gestão de comportas, sobretudo nas horas em que algum sensor está fora do ar.

### Inputs
* **Janela histórica:** as últimas 72 horas (`1h` de resolução) de **56 variáveis** do Guaíba e dos afluentes Jacuí, Sinos e Taquari: cota de Mauá e suas variações em `3h` e `6h`; cota e vazão dos afluentes, com variações e defasagens pelo tempo de trânsito (`6–12h` no Jacuí, `12–18h` no Sinos e `18–24h` no Taquari); chuva e acumulados de `6`, `12` e `24h`, umidade do solo e produto chuva × solo por bacia; vento em dois pontos sobre o Guaíba e tensão de cisalhamento ($u|u|$, $v|v|$ e média de `6h`).
* **Estado dos sensores:** para cada variável e hora, a máscara de disponibilidade ($M$), as horas desde a última leitura válida ($\Delta t$) e a última leitura válida ($X_{\text{locf}}$). Valores ausentes entram como `NaN`, e o próprio modelo decide quanto confiar na última leitura.

### Outputs
* **Previsão pontual:** trajetória de 36 cotas, em cm, de $t+1\text{h}$ a $t+36\text{h}$: cota atual + variação prevista ($\Delta h_{t+h} = h_{t+h} - h_t$), média das 5 redes do conjunto.
* **Dispersão do conjunto:** desvio-padrão entre as 5 redes, hora a hora. **Não é um intervalo calibrado:** no teste, a faixa de ±1σ conteve a cota real em 27 % das horas (±1,645σ: 42 %). O controlador Conformal PID não faz parte do código nem do arquivo de pesos publicados.

### Architecture
Sistema em três etapas:

1. **Estágio 0 — física dos afluentes:** para Jacuí, Sinos e Taquari, um modelo conceitual chuva-saturação transforma chuva e umidade do solo em chuva efetiva ($r_{\text{eff}} = \text{chuva} \cdot \text{sat}^{\gamma}$), propaga-a por dois núcleos causais (rápido, de `60h`, e lento, de `180h`) e a converte em cota e vazão por curvas-chave. Calibrado só no treino (Adam, 700 iterações). Tempos de pico aprendidos: 13,5 h (Jacuí), 16,6 h (Sinos) e 21,1 h (Taquari). A saída é o **atrator** $E$: o valor para o qual cada variável de afluente tende quando o sensor fica muito tempo sem dado (as demais tendem à média do treino).
2. **Estágio 1 — Ridge:** 36 regressões Ridge, uma por horizonte, sobre a última hora da janela: 112 entradas (cada variável com decaimento $\exp(-\Delta t/18\text{h})$ em direção ao atrator, mais as 56 máscaras). As amostras pesam mais quando a variação é grande ou a cota está alta, e o treino é repetido com a cota de Mauá apagada (peso de 25 %). O α foi escolhido por horizonte na validação: 1 em `+01h` e 100 de `+02h` a `+36h`.
3. **Estágio 2 — ResidualGRUD (5 sementes):** rede GRU-D que corrige o resíduo do Ridge. Cada valor faltante é imputado por um decaimento aprendido entre $X_{\text{locf}}$ e o atrator $E$, e o estado oculto também decai com $\Delta t$. `GRUCell(112→48)` → `Dropout(0,15)` → `Linear(48→36)`; sementes 42, 101, 202, 303 e 404; a previsão é a média das cinco.

**Treinamento do Estágio 2:** perda de Sobolev $H^2$ homocedástica (Kendall et al., 2018), que soma o erro de nível, o erro da 1ª diferença ao longo do horizonte (velocidade, escala de 5 cm/h) e o da 2ª diferença (aceleração, escala de 2,5 cm/h²), com pesos aprendidos ($\lambda_1$ efetivo de 3,0 a 3,3 e $\lambda_2$ de 0,7 a 0,8 entre as sementes). *Dropout* estruturado: a cota de Mauá é apagada em 25 % das janelas e cada afluente em 15 % (nas últimas 48 h da janela), para o modelo aprender a operar com sensores fora do ar.

Hiperparâmetros do Estágio 2 escolhidos pelo Optuna na validação (20 tentativas, limite de 30 min): 48 unidades ocultas, *dropout* 0,15, taxa de aprendizado 0,00196, *weight decay* 0,00484 e lote de 512; AdamW, até 60 épocas com parada antecipada (paciência de 10) e 34 % das janelas sorteadas por época. Esses valores estão gravados no arquivo (`best_params`) e diferem dos padrões do código e do diagrama (64 unidades, *dropout* 0,25).

Para o diagrama e as equações, consulte [`arquitetura_neptune.md`](./arquitetura_neptune.md); para comandos e configuração, o [`README.md`](./README.md); o código está em [`Código/gru_d.py`](./Código/gru_d.py).

### Metadata
* **Developed by:** Grupo 12 — João Dutra, João Ritter, Jean Angelo, Gabriel Pôrto, Gabriel Kondach, Gabriel Jacobi e Kauã Ecker (Residência em IA — Instituto Eldorado)
* **License:** MIT
* **Repository:** https://github.com/kewe-mphys/poaflood/tree/main/GRU-D
* **Version:** `Modelos/hybrid_afluentes_sobolev_homoscedastic_latest.pt` (SHA-256 `0296fd72c70ce62c…`, 19 MB; `tipo_modelo` = `TributaryAttractor_Ridge_ResidualGRUD_SobolevH2Homoscedastic_Ensemble`)

---

## Model Data

### Training Dataset
* **Treino:** séries horárias de `2018-08-02 00h` a `2023-10-15 23h` (45.624 horas).
* **Validação:** `2023-10-19 12h` a `2024-04-15 23h`, depois de um intervalo vazio de `108h` (72 h de entrada + 36 h de horizonte). Usada para escolher o α do Ridge, a parada antecipada e os hiperparâmetros do Optuna.
* **Teste:** de `2024-04-19 12h` em diante, depois de outro intervalo de `108h`: 22.870 emissões, de `2024-04-22 11h` a `2026-12-01 08h`, incluindo a cheia histórica de maio de 2024.
* **Fontes:** dados telemétricos públicos de cota, vazão e chuva da ANA (Cais Mauá, Gasômetro, Jacuí, Sinos e Taquari), complementados por chuva, umidade do solo (`0–7 cm` e `7–28 cm`) e vento a 10 m em dois pontos do Guaíba do Open-Meteo (*Weather data by [Open-Meteo.com](https://open-meteo.com/)*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
* **Série-alvo:** `Cota_Mauá_Combinada_Ajustada`, a leitura do Cais Mauá completada, quando ela falta, pela do Gasômetro convertida (diferença de zero das réguas de 60 cm mais o desnível da lâmina d'água em 2,5 km, com gradiente ancorado em medições do satélite SWOT e ajuste fino na sobreposição de jun–ago/2025). No treino, 93 % das horas vêm de Mauá e 7 % faltam; no teste, só 42 % vêm de Mauá e outros 42 % são do Gasômetro convertido.
* **Cheias e dados ausentes:** a maior cota do treino é 317,8 cm (512 horas acima de 250 cm e só 17 acima de 300 cm); a cheia de maio de 2024, no teste, chegou a 477,1 cm. No treino faltam 7 % das horas da cota de Mauá, 22 % da cota do Jacuí e 33 % da vazão do Jacuí.

### Data Processing
Tratamento por estação (`Código/tratamento_*_grud.py` e `Tratamento_Guaíba_GRUD`): leituras com status de erro da ANA, cotas fora da faixa plausível, saltos de mais de 50 cm em relação à mediana móvel de 5 leituras, sensor travado (15 leituras iguais seguidas) e vazões negativas viram `NaN`; depois, média por hora e junção com o Open-Meteo.

No modelo (`Código/gru_d.py`): grade horária estrita (`asfreq("1h")`); chuva da ANA completada pelo Open-Meteo, com 0 mm nas horas sem registro em nenhuma fonte; tensão do vento, umidade ponderada do solo ($0{,}25 \cdot S_{0\text{–}7} + 0{,}75 \cdot S_{7\text{–}28}$), chuva × solo, acumulados, variações de `3h` e `6h` e defasagens por tempo de trânsito (69 variáveis), das quais 13 são cortadas (`FEATURES_CORTAR_13`), ficando 56. `StandardScaler` por variável e para os 36 alvos, ajustado só no treino. Falhas de cota, vazão e vento continuam como `NaN` e viram máscara, $\Delta t$ e LOCF dentro de cada janela.

---

## Implementation and Distribution

### Hardware & Software
* **Treinamento:** Google Colab com 1 GPU NVIDIA (CUDA), precisão `fp32` e menos de `100 MB` de VRAM alocada. Roda em CPU, mas bem mais devagar.
* **Inferência:** CPU comum.
* **Stack:** Python 3.10+, PyTorch (versão não registrada no arquivo), `scikit-learn 1.6.1` (versão gravada nos pesos), NumPy, pandas, Optuna e Matplotlib; MLflow opcional, para o registro dos experimentos.

### Distribution
Disponibilizado em código aberto sob licença MIT. O arquivo `Modelos/hybrid_afluentes_sobolev_homoscedastic_latest.pt` traz os três estágios (parâmetros dos modelos dos afluentes, os 36 Ridge e as 5 redes), os *scalers*, a lista das 56 variáveis e as previsões do teste. O código de treino e avaliação (`Código/gru_d.py`) é a exportação de um notebook do Colab. Ainda não há script de previsão para dados novos nem API.

---

## Evaluation

### Approach
O modelo foi avaliado fora da amostra no período de teste (22.870 emissões × 36 horizontes, de 22/04/2024 a 01/12/2026), com foco na **cheia histórica de maio de 2024**: o evento completo (emissões de `2024-04-27` a `2024-06-05`) e a rampa de subida (`2024-04-30` a `2024-05-07`), incluindo a falha da régua do Cais Mauá em 3 de maio. As referências são a persistência (repetir a cota atual) e o Ridge do Estágio 1 sozinho. As métricas abaixo foram recalculadas a partir das previsões de teste gravadas no próprio arquivo de pesos, com as funções de avaliação do `gru_d.py`. A cota real do teste é a série combinada, com 42 % das horas vindas do Gasômetro convertido.

### Results — Erro Quadrático Médio (RMSE) e Pico na Cheia de Maio de 2024

| Horizonte | Persistência (Subida) | Ridge (Ev / Sub) | **Neptune (Ev / Sub)** | Erro de Amplitude Máxima ($\Delta H_{\text{pico}}$) |
| :--- | :---: | :---: | :---: | :---: |
| **+01h** | 3,39 cm | 6,68 / 9,11 cm | **4,87 / 8,12 cm** | −0,1 cm |
| **+06h** | 17,05 cm | 10,55 / 11,57 cm | **7,99 / 9,24 cm** | −0,9 cm |
| **+12h** | 31,37 cm | 13,46 / 17,37 cm | **11,19 / 13,54 cm** | +4,5 cm |
| **+24h** | 54,69 cm | 16,08 / 25,80 cm | **14,66 / 22,88 cm** | +10,5 cm |
| **+36h** | 75,28 cm | 18,28 / 28,48 cm | **17,70 / 27,96 cm** | +19,0 cm |

*Ev: evento completo; Sub: rampa de subida. $\Delta H_{\text{pico}}$: maior cota prevista menos maior cota observada no evento, no mesmo horizonte (positivo = pico previsto acima do real).*

### Results — Teste Completo

| Horizonte | Persistência (RMSE) | Ridge (RMSE) | **Neptune (MAE / RMSE)** | Viés | Cota real ≥ 250 cm: Persistência / Neptune (RMSE), Viés |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **+01h** | 2,83 cm | 7,22 cm | **2,69 / 5,43 cm** | +0,3 cm | 1,52 / 3,75 cm, −1,5 cm |
| **+06h** | 9,04 cm | 9,54 cm | **5,40 / 7,86 cm** | +1,1 cm | 7,42 / 6,66 cm, −2,9 cm |
| **+12h** | 13,63 cm | 11,51 cm | **7,22 / 10,23 cm** | −0,2 cm | 12,85 / 9,91 cm, −3,2 cm |
| **+24h** | 16,82 cm | 14,28 cm | **9,85 / 13,27 cm** | +0,6 cm | 21,12 / 13,43 cm, −4,7 cm |
| **+36h** | 21,28 cm | 16,62 cm | **11,83 / 15,71 cm** | +0,2 cm | 29,43 / 17,07 cm, −6,6 cm |

*Emissões com cota real disponível: 18.458 em `+01h` a 18.177 em `+36h`; cerca de 1.500 por horizonte com a cota real ≥ 250 cm. Viés = previsto − observado.*

### Results — Antecedência Operacional por Cota Crítica (Maio de 2024)

| Nível de Referência | Cota | Cruzamento Real | 1º Alerta | Alerta Contínuo | Erro de Horário ($\Delta t_{\text{chegada}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Atenção** | 250 cm | 02/Mai 04:00 | **+36 h** | +36 h | −14 h |
| **Inundação** | 300 cm | 02/Mai 13:00 | **+31 h** | +14 h | +10 h |
| **Severa** | 360 cm | 02/Mai 22:00 | **+20 h** | +20 h | +3 h |
| **Severa** | 400 cm | 04/Mai 00:00* | **+36 h** | +26 h | 0 h |
| **Extrema** | 450 cm | 04/Mai 11:00 | **+11 h** | +11 h | −9 h |

*Antecedência medida até 36 h, o horizonte do modelo. 1º alerta: a primeira emissão cuja trajetória atingiu a cota; contínuo: a partir de quando todas as emissões seguintes mantiveram o alerta; erro de horário: hora prevista do cruzamento menos a real, na primeira emissão contínua (negativo = previsto antes).*
*\*A régua do Cais Mauá mediu até `02/Mai 23:00` (368 cm), ficou sem dado em 3 de maio e voltou em `04/Mai 00:00` já acima de 400 cm (pelo Gasômetro convertido); o cruzamento real de 400 cm aconteceu durante a falha.*

### Results — Alertas por Evento no Teste

| Cota | Cheias Reais | Detectadas | Episódios de Alarme Falso | Mediana do 1º Alerta | Mediana do Alerta Contínuo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **250 cm** | 4 | **4** | 9 | 17 h | 2 h |
| **300 cm** | 3 | **3** | 3 | 31 h | 2 h |

*Cheia: cruzamento ascendente após pelo menos 48 h abaixo da cota. Alarme falso: emissão com a cota abaixo da cota de referência que prevê o cruzamento em até 36 h sem que ele ocorra; alarmes separados por menos de 48 h contam como um episódio. O Ridge sozinho teve 8 episódios falsos em 250 cm e 5 em 300 cm.*

---

## Intended Usage and Limitations

### Intended Usage
* Apoio à decisão no monitoramento contínuo da cota do Lago Guaíba (Cais Mauá) em janelas de até 36 horas, em paralelo aos sistemas oficiais.
* Apoio operacional à Defesa Civil e à gestão de comportas durante falhas parciais ou totais da telemetria local, sempre com revisão de uma pessoa com formação em hidrologia.
* Pesquisa, ensino e comparação com outros modelos hidrológicos ou de aprendizado de máquina.

### Out-of-Scope Usage
* Emissão automática de alerta oficial, sem revisão humana, ou uso como única base para evacuar áreas, fechar comportas ou avisar a população.
* Aplicação direta em outras bacias ou estações sem recalibração local, e previsões acima de 36 horas (excedem o tempo de deslocamento da chuva já observada na bacia).
* Mapeamento 2D de manchas de alagamento urbano ou avaliação estrutural de diques e bombas.
* Usar o desvio-padrão do conjunto como intervalo de confiança.
* Decidir quais bairros ou pessoas recebem aviso: o modelo prevê o nível num único ponto.

### Known Limitations
* **Primeira hora:** em `+01h` o Neptune erra mais que a persistência (RMSE de 5,4 contra 2,8 cm no teste e de 8,1 contra 3,4 cm na subida de maio de 2024). Para a hora seguinte, a cota atual é uma referência melhor.
* **Subestimação nas cheias:** com a cota real acima de 250 cm, a previsão fica abaixo do rio, e o atraso cresce com o horizonte (viés de −2,9 cm em `+06h` e −6,6 cm em `+36h`).
* **Fora do que viu no treino:** a maior cota do treino é 317,8 cm; maio de 2024 chegou a 477 cm. O bom resultado nessa cheia não garante o mesmo em cheias ainda maiores.
* **Vento futuro:** por não utilizar previsões meteorológicas, o modelo não antecipa mudanças bruscas de vento sobre a Lagoa dos Patos nas 36 horas seguintes.
* **Apagões simultâneos:** a perda prolongada de todos os sensores a montante deixa o modelo dependente dos modelos chuva-saturação do Estágio 0, bem mais simples. No fim do teste (depois de 18–19/10/2026), as séries dos afluentes acabam e as emissões usam só Mauá, o vento e esses modelos.
* **Cristas achatadas:** em cheias com topo plano por vários dias, variações de poucos centímetros mudam o horário previsto do pico; em maio de 2024, o pico previsto em `+01h` ficou 54 h antes do real, embora a altura tenha errado só 0,1 cm.
* **Incerteza não calibrada:** a dispersão das 5 redes é estreita demais (±1σ cobre 27 % das horas).
* **Previsão com dados novos:** o arquivo não guarda os *scalers* de cota e vazão dos afluentes usados pelo Estágio 0 (`scalers_afl_raw`); para prever com dados novos, é preciso recalculá-los a partir dos dados de treino, e o código ainda não tem essa função.
* **Escolha do modelo no teste:** as variantes do código (1A, 2A, 2B e 2C) foram comparadas no mesmo período de teste; as métricas podem ser um pouco otimistas.
* **Reprodutibilidade:** um novo treino (busca do Optuna e GPU) dá pesos e números um pouco diferentes; os resultados acima valem para o arquivo com o SHA-256 indicado.
* **Validade no tempo:** mudanças no leito, nas estações ou nas obras de proteção podem alterar a relação aprendida.

---

## Risks and Mitigations

* **Subestimação de risco em decisões críticas:** a previsão média fica abaixo do rio nas cheias, e a faixa de ±1σ é estreita. Decisões de evacuação ou fechamento de comportas não devem usar só a previsão; antes de uso operacional, recomenda-se calibrar intervalos de predição (por exemplo, conformal) e conferir a cobertura nas subidas.
* **Alarmes falsos:** 9 episódios falsos em 250 cm e 3 em 300 cm em cerca de dois anos e meio de teste. Recomenda-se exigir confirmação em pelo menos **2 emissões horárias consecutivas** antes de disparar alertas automáticos de cruzamento de cota.
* **Opacidade sobre falhas em campo:** interfaces operacionais devem exibir o percentual de sensores ativos junto à curva prevista, para sinalizar quando a estimativa depende dos modelos chuva-saturação.
* **Cota estimada na entrada:** quando a cota de Mauá vem do Gasômetro convertido, a previsão herda o erro da conversão; marcar essas emissões.
* **Deriva e envelhecimento do modelo:** não há monitoramento automático. Recomenda-se medir o erro recente contra a cota medida com regularidade e retreinar, com comparação contra este arquivo e decisão de uma pessoa.
* **Equidade:** o mesmo nível em Mauá afeta cada bairro de um jeito, e áreas baixas ou fora do sistema de proteção podem ser atingidas antes das cotas usadas aqui.
* **Privacidade e LGPD:** os dados de treino e as previsões não têm dados pessoais (Lei nº 13.709/2018, art. 5º, I): são medidas de nível, vazão, chuva, solo e vento. O modelo roda na máquina de quem o usa e não coleta dados. Se for ligado a dados de pessoas (cadastros, alertas por telefone), esse tratamento passa a exigir base legal (art. 7º) e os princípios da lei (art. 6º).
* **Licenças das fontes:** os dados do Open-Meteo exigem crédito à fonte (CC BY 4.0), e o uso gratuito da API deles é só não comercial; a ANA deve ser citada como fonte.
* **Arquivo de pesos:** o `.pt` contém objetos do scikit-learn e só abre com `torch.load(..., weights_only=False)`, que executa o código gravado no arquivo. Carregue apenas a cópia do repositório e confira o SHA-256.
