# Previsão da cota do Guaíba em Mauá — 8 h, LightGBM q90 + margem conformal por situação (95 %)

## Arquivos
- `modelo_q90_conformal_8h.py` — código completo (features, validação, calibração conformal, treino final e previsão).
- `requirements.txt` — dependências.

## Instalação
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Testado com Python 3, lightgbm 4.7.0, pandas e numpy (versões impressas no pacote do modelo).

## Treinar
```bash
python modelo_q90_conformal_8h.py treinar \
  --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
  --saida modelo_maua_8h.joblib
```
Etapas:
1. Monta 102 features por hora (Jacuí, Sinos, Taquari e Mauá; tendências de 1 a 24 h; chuva acumulada de 6 a 72 h; vento em seno/cosseno).
2. Validação deixando um ano de fora: para cada ano com ≥ 300 dias de dados, treina LightGBM q50 e q90 sem esse ano (com 72 h de folga) e prevê o ano.
3. Calcula a margem conformal de cada situação do rio (Mondrian) a partir dos resíduos fora da amostra (`cota observada − q90`), mirando 95 % de cobertura.
4. Treina os modelos finais com todos os dados e salva `modelo_maua_8h.joblib` (modelos, margens, lista de features, métricas da validação) e `modelo_maua_8h_validacao.csv` (previsões da validação).

Leva cerca de 3 minutos num computador comum.

## Prever
```bash
python modelo_q90_conformal_8h.py prever \
  --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
  --modelo modelo_maua_8h.joblib --horas 1
```
Saída, para cada hora de emissão: cota atual, **cota prevista (q50)** para 8 h depois, **limite superior calibrado (q90_conf)**, situação do rio e nível:
- `ATENÇÃO`: q90_conf ≥ 230 cm
- `ALERTA`: q90_conf ≥ 259 cm

Os CSVs precisam cobrir pelo menos as últimas 72 h, sem falhas nas colunas usadas.

## Situações do rio (regimes da margem conformal)
| Nível na emissão | Tendência (variação em 6 h) |
|---|---|
| baixo < 150 cm · médio 150–200 cm · alto ≥ 200 cm | subindo ≥ 5 cm · estável < 5 cm |

## Parâmetros (topo do script)
`HORIZONTE_H`, `ALVO_COBERTURA`, `LIMIAR_ATENCAO_CM`, `LIMIAR_ALERTA_CM`, `PARAMS_LGBM`.
Ao mudar qualquer um deles, treine de novo.

## Limitações
- Parte do histórico foi preenchida por modelos (cerca de 46 % das linhas do Jacuí, 24 % de Mauá); em tempo real, com dados brutos, a precisão pode ser menor.
- A cobertura conformal é aproximada: a garantia teórica supõe dados permutáveis, o que uma série temporal não é.
- Antecedência limitada a algumas horas nas subidas rápidas; o modelo não usa previsão de chuva.
- Recomendado rodar em paralelo (modo sombra) antes de usar para alertas oficiais, e retreinar periodicamente.
