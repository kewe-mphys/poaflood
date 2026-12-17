#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 RIDGE E VARIANTES
===============================================================================

Modelos estudados no projeto antes do LightGBM DMS, com os pesos salvos:

  ridge_maua_24h.joblib        Ridge, 24 h, SÓ dados dos rios (27 entradas);
                               treino até 31/12/2023; prevê a cota em t+24 h.
  ridge_maua_12h_24h.joblib    Ridge, 12 h e 24 h, rios + Mauá (44 entradas);
                               treino de 01/08/2024 a 17/11/2026.
  ridge_maua_12h_final.joblib  Ridge, 12 h, rios + Mauá (45 entradas);
                               treino de 01/08/2018 a 17/11/2026.
  ridge_maua_24h_final.joblib  Ridge, 24 h, rios + Mauá (45 entradas);
                               treino de 01/08/2018 a 17/11/2026.
  variante_E_6h.joblib         Variante E: média de um Ridge e de um
  variante_E_12h.joblib        HistGradientBoosting (scikit-learn) sobre a
                               variação da cota, com peso maior nas horas de
                               cheia; 102 entradas (as mesmas do LightGBM DMS);
                               treino até 17/10/2026 23h.

Os Ridge preveem a COTA em t+h diretamente; a variante E prevê a VARIAÇÃO da
cota de t até t+h (cota prevista = cota atual + variação).

USO
---
  CSV="--jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv"

  python outros_modelos.py prever $CSV --modelo ridge_maua_12h_final.joblib
  python outros_modelos.py prever $CSV --modelo variante_E_6h.joblib
  python outros_modelos.py coeficientes --modelo ridge_maua_24h_final.joblib --csv coef.csv
  python outros_modelos.py treinar_E $CSV --horizonte 6 --ate 2026-10-18 --saida variante_E_6h.joblib

A variante E usa montar_features do modelo_dms_36h.py (deixe os dois na mesma
pasta). Dependências: as do requirements.txt do modelo LightGBM.
===============================================================================
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RIOS = ["jacui", "sinos", "taquari"]
VAR_RIO = ["cota_cm", "vazao_m3s", "clima_pressao_nm_hpa", "clima_vento_vel_kmh", "clima_vento_dir_graus",
           "clima_vento_rajada_kmh", "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm"]
CHUVA = {"sinos": "chuva_bacia_sinos_mm", "jacui": "chuva_bacia_jacui_mm", "taquari": "chuva_bacia_taquari_mm"}
VAR_MAUA = ["cota_cm", "ana_chuva_acumulada_mm", "clima_precip_mm", "clima_pressao_nm_hpa", "clima_vento_vel_kmh",
            "clima_vento_dir_graus", "clima_vento_rajada_kmh", "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm",
            "guaiba_loc3_vento_vel_10m_kmh", "guaiba_loc3_vento_u_10m_kmh", "guaiba_loc3_vento_v_10m_kmh",
            "guaiba_loc4_vento_vel_10m_kmh", "guaiba_loc4_vento_u_10m_kmh", "guaiba_loc4_vento_v_10m_kmh",
            "chuva_bacia_guaiba_mm", "chuva_bacia_gravatai_mm", "chuva_bacia_cai_mm"]

# Variante E: limiares e pesos das horas de cheia (pela cota real em t+h).
E_LIMIAR_CHEIA, E_LIMIAR_ALTA = 259, 200
E_PESO_CHEIA, E_PESO_ALTA = 10, 4
E_RIDGE_ALPHA = 10
E_HGB = dict(max_iter=400, learning_rate=0.05, random_state=0)


def _ler(caminho):
    return pd.read_csv(caminho, parse_dates=["data_hora"], low_memory=False).set_index("data_hora").sort_index()


# =============================================================================
# 1. ENTRADAS
# =============================================================================
def entradas_ridge(caminhos):
    """
    Entradas dos modelos Ridge, uma linha por hora, sem transformação:
      - 8 variáveis de cada rio (prefixo jacui__, sinos__, taquari__);
      - chuva das três bacias (chuva_bacia_*_mm, sem prefixo);
      - 18 variáveis de Mauá (prefixo maua__), com ana_chuva_acumulada_mm
        convertida em chuva por hora (o arquivo guarda um contador).
    Cada modelo usa só as colunas da lista 'features' do seu .joblib.
    Devolve (X, cota de Mauá).
    """
    d = {k: _ler(caminhos[k]) for k in RIOS}
    m = _ler(caminhos["maua"])
    chuva = pd.concat([d[k][CHUVA[k]] for k in ["sinos", "jacui", "taquari"]], axis=1)
    X = pd.concat([d[k][VAR_RIO].add_prefix(f"{k}__") for k in RIOS], axis=1).join(chuva)
    M = m[VAR_MAUA].copy()
    inc = M["ana_chuva_acumulada_mm"].diff()
    M["ana_chuva_acumulada_mm"] = inc.where(inc >= 0, 0).fillna(0)
    return X.join(M.add_prefix("maua__")), m["cota_cm"]


def entradas_E(caminhos):
    """Entradas da variante E: as 102 do LightGBM DMS (montar_features do modelo_dms_36h.py)."""
    from modelo_dms_36h import montar_features
    return montar_features(caminhos)


# =============================================================================
# 2. PREVISÃO
# =============================================================================
def _modelos_do_pacote(p):
    """{horizonte: modelo} para os dois formatos de pacote Ridge."""
    if "modelos" in p:
        return {int(h): m for h, m in p["modelos"].items()}
    return {int(p["horizonte_h"]): p["modelo"]}


def prever(caminhos, caminho_modelo, hora=None):
    """
    Previsão do modelo a partir da última hora com todas as entradas (ou da
    'hora' indicada). Devolve uma tabela com a hora prevista e a cota prevista.
    """
    p = joblib.load(caminho_modelo)
    if p.get("tipo") == "variante_E":
        G, cota = entradas_E(caminhos)
        G = G[p["features"]]
        t = pd.Timestamp(hora) if hora else G.index[G.notna().all(axis=1)][-1]
        x = G.loc[[t]]
        dy = (p["ridge"].predict(x)[0] + p["hgb"].predict(x)[0]) / 2
        linhas = [{"horizonte_h": p["horizonte_h"], "hora_prevista": t + pd.Timedelta(hours=p["horizonte_h"]),
                   "cota_prevista_cm": float(cota.loc[t] + dy)}]
    else:
        X, cota = entradas_ridge(caminhos)
        X = X[p["features"]]
        t = pd.Timestamp(hora) if hora else X.index[X.notna().all(axis=1)][-1]
        linhas = [{"horizonte_h": h, "hora_prevista": t + pd.Timedelta(hours=h),
                   "cota_prevista_cm": float(m.predict(X.loc[[t]])[0])}
                  for h, m in sorted(_modelos_do_pacote(p).items())]
    tab = pd.DataFrame(linhas)
    print(f"Emissão: {t}  cota atual em Mauá: {cota.loc[t]:.1f} cm  modelo: {os.path.basename(caminho_modelo)}")
    print(tab.round({"cota_prevista_cm": 1}).to_string(index=False))
    return tab


# =============================================================================
# 3. PESOS (coeficientes dos Ridge)
# =============================================================================
def coeficientes_pipeline(pipe, features):
    """
    Coeficientes de um Pipeline StandardScaler + Ridge:
      - coef_padronizado: cm por desvio-padrão da entrada (compara entradas entre si);
      - coef_original: cm por unidade da entrada;
      - o intercepto vai numa linha à parte, na escala original.
    """
    sc, rg = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
    padr = np.ravel(rg.coef_)
    orig = padr / sc.scale_
    tab = pd.DataFrame({"feature": features, "coef_padronizado_cm_por_dp": padr,
                        "coef_original_cm_por_unidade": orig, "media_treino": sc.mean_, "dp_treino": sc.scale_})
    tab = tab.reindex(tab.coef_padronizado_cm_por_dp.abs().sort_values(ascending=False).index)
    intercepto = float(rg.intercept_ - np.sum(orig * sc.mean_))
    return pd.concat([tab, pd.DataFrame([{"feature": "(intercepto)", "coef_original_cm_por_unidade": intercepto}])],
                     ignore_index=True), float(rg.alpha)


def coeficientes(caminho_modelo):
    """Tabela de coeficientes de todos os Ridge de um pacote (na variante E, o Ridge dela)."""
    p = joblib.load(caminho_modelo)
    pipes = {p["horizonte_h"]: p["ridge"]} if p.get("tipo") == "variante_E" else _modelos_do_pacote(p)
    partes = []
    for h, pipe in sorted(pipes.items()):
        tab, alpha = coeficientes_pipeline(pipe, p["features"])
        partes.append(tab.assign(modelo=os.path.basename(caminho_modelo), horizonte_h=h, alpha=alpha))
    cols = ["modelo", "horizonte_h", "alpha", "feature", "coef_padronizado_cm_por_dp",
            "coef_original_cm_por_unidade", "media_treino", "dp_treino"]
    return pd.concat(partes, ignore_index=True)[cols]


# =============================================================================
# 4. TREINO DA VARIANTE E
# =============================================================================
def treinar_E(caminhos, horizonte, saida, ate=None):
    """
    Variante E no horizonte h: média de dois modelos da variação da cota até t+h,
      - Ridge (alpha 10) com padronização;
      - HistGradientBoostingRegressor (400 iterações, taxa 0,05);
    os dois com peso 10 nas horas com cota real em t+h >= 259 cm, 4 entre 200 e
    259 cm e 1 nas demais. Com 'ate', só usa horas cuja cota-alvo é anterior a essa data.
    """
    G, cota = entradas_E(caminhos)
    y = cota.shift(-horizonte)
    dy = y - cota
    ok = y.notna() & G.notna().all(axis=1)
    if ate:
        ok &= (G.index + pd.Timedelta(hours=horizonte)) < pd.Timestamp(ate)
    w = np.where(y[ok] >= E_LIMIAR_CHEIA, E_PESO_CHEIA, np.where(y[ok] >= E_LIMIAR_ALTA, E_PESO_ALTA, 1)).astype(float)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=E_RIDGE_ALPHA)).fit(G[ok], dy[ok], ridge__sample_weight=w)
    hgb = HistGradientBoostingRegressor(**E_HGB).fit(G[ok], dy[ok], sample_weight=w)
    import sklearn
    pacote = {"tipo": "variante_E", "horizonte_h": int(horizonte), "ridge": ridge, "hgb": hgb,
              "features": list(G.columns), "treinado_de": str(G.index[ok].min()),
              "treinado_ate": str(G.index[ok].max() + pd.Timedelta(hours=horizonte)),
              "pesos_amostra": {"cota>=259": E_PESO_CHEIA, "200<=cota<259": E_PESO_ALTA, "demais": 1},
              "n_horas_treino": int(ok.sum()), "versoes": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__}}
    joblib.dump(pacote, saida, compress=3)
    print(f"Variante E {horizonte} h salva em {saida} ({int(ok.sum())} horas de treino, alvos até {pacote['treinado_ate']})")
    return pacote


# =============================================================================
# 5. LINHA DE COMANDO
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["prever", "coeficientes", "treinar_E"])
    for k in RIOS + ["maua"]:
        ap.add_argument(f"--{k}", default=None, help=f"CSV horário da estação {k}")
    ap.add_argument("--modelo", help="arquivo .joblib do modelo")
    ap.add_argument("--hora", default=None, help="prever: hora da emissão (padrão: última hora completa)")
    ap.add_argument("--csv", default=None, help="coeficientes/prever: salva a tabela neste CSV")
    ap.add_argument("--horizonte", type=int, default=6, help="treinar_E: horizonte em horas")
    ap.add_argument("--ate", default=None, help="treinar_E: só cotas-alvo anteriores a esta data")
    ap.add_argument("--saida", default=None, help="treinar_E: arquivo .joblib de saída")
    a = ap.parse_args(argv)
    caminhos = {k: getattr(a, k) for k in RIOS + ["maua"]}
    if a.acao in ("prever", "treinar_E") and not all(caminhos.values()):
        ap.error("informe os quatro CSVs: --jacui, --sinos, --taquari e --maua")
    if a.acao == "prever":
        tab = prever(caminhos, a.modelo, a.hora)
    elif a.acao == "coeficientes":
        tab = coeficientes(a.modelo)
        print(tab.head(15).round(4).to_string(index=False))
    else:
        treinar_E(caminhos, a.horizonte, a.saida or f"variante_E_{a.horizonte}h.joblib", a.ate)
        return 0
    if a.csv:
        tab.to_csv(a.csv, index=False)
        print(f"Tabela salva em {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
