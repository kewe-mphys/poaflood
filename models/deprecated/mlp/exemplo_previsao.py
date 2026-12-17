"""
Exemplo: previsão para a hora mais recente com dados completos.

Como rodar (com os 4 CSVs do Kaggle na pasta "dados"):
    pip install -r requirements.txt
    python exemplo_previsao.py dados

Também aceita uma data/hora específica:
    python exemplo_previsao.py dados "2024-05-01 20:00"
"""

import sys

import pandas as pd

from mlp_poa import carregar_modelo, criar_features, montar_base, prever, status_alerta


def main():
    pasta_dados = sys.argv[1] if len(sys.argv) > 1 else "dados"
    data_hora = sys.argv[2] if len(sys.argv) > 2 else None

    modelo = carregar_modelo("modelo_final")
    cfg = modelo["config"]

    base = montar_base(pasta_dados)
    X = criar_features(base)[cfg["features"]].dropna()

    t = pd.Timestamp(data_hora) if data_hora else X.index.max()
    if t not in X.index:
        print(f"Sem features completas em {t}. Tente outra hora.")
        return

    previsao = prever(modelo, X.loc[[t]]).iloc[0]
    print(f"Previsão emitida em {t} | nível atual: {base.at[t, 'maua_cota']:.0f} cm")
    for h in cfg["horizontes_h"]:
        alvo = t + pd.Timedelta(hours=h)
        print(f"  +{h:>2} h ({alvo:%d/%m %H:%M}): P10 {previsao[f'p10_{h}h']:6.1f} | "
              f"P50 {previsao[f'p50_{h}h']:6.1f} | P90 {previsao[f'p90_{h}h']:6.1f} cm")
    print("Status:", status_alerta(previsao, cfg))


if __name__ == "__main__":
    main()
