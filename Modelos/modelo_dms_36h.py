#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 PREVISÃO DA COTA DO GUAÍBA NA ESTAÇÃO CAIS MAUÁ (PORTO ALEGRE)
 DE 1 A 36 HORAS À FRENTE — LightGBM quantílico com DMS e peso na subida
===============================================================================

SAÍDA DO MODELO
---------------
A cota do Guaíba medida na estação Cais Mauá, em centímetros: a mesma coluna
`cota_cm` do arquivo maua.csv. Para cada hora de emissão t, o modelo devolve
uma trajetória com 36 valores (t+1, t+2, ..., t+36), em dois quantis:
  - q50 (mediana)      -> a cota mais provável em t+h
  - q90 (percentil 90) -> limite superior: só em ~10 % das horas a cota real
                          fica acima dele; é a curva usada nos alertas

ENTRADAS (FEATURES)
-------------------
102 variáveis por hora, tiradas de 4 arquivos CSV horários:
  - jacui.csv, sinos.csv, taquari.csv : cota, vazão, clima e chuva da bacia
  - maua.csv                          : cota atual de Mauá, chuva, vento no
                                        Guaíba e chuva das bacias Guaíba,
                                        Gravataí e Caí
Mais variáveis derivadas: tendências (variação em 1, 3, 6, 12 e 24 h),
chuva acumulada (6, 24 e 72 h) e direção do vento em seno/cosseno.

COMO O MODELO FUNCIONA
----------------------
Estratégia DMS ("Direct Multi-Step"): um modelo separado para cada horizonte.
São 36 horizontes x 2 quantis = 72 modelos LightGBM.
  - Cada modelo prevê a VARIAÇÃO da cota de t até t+h (Δcota).
  - Cota prevista em t+h = cota atual em t + Δcota prevista.
  - Como cada horizonte tem o seu modelo, o erro de uma hora não se propaga
    para as seguintes (diferente de um modelo recursivo, que reaproveita a
    própria previsão como entrada).
  - Perda pinball (objective="quantile"): treina o modelo para prever um
    quantil (0,5 ou 0,9) em vez da média.

PESO NA SUBIDA
--------------
No treino do horizonte h, as horas em que a cota real em t+h fica entre 150 e
350 cm E subiu pelo menos 5 cm desde t recebem peso 10 (as demais, peso 1).
Assim o modelo dá mais atenção às subidas de cheia, onde o atraso custa mais.

ALERTAS (a partir da trajetória das próximas 36 h)
--------------------------------------------------
  - ATENÇÃO : alguma hora da trajetória q90 >= 230 cm
  - ALERTA  : alguma hora da trajetória q90 >= 259 cm
O script também informa em quantas horas a q50 e a q90 passam de 259 cm.

COMO USAR
---------
  # 1) Treinar os 72 modelos com todo o dataset (~17 min com n_jobs=1)
  python modelo_dms_36h.py treinar --jacui jacui.csv --sinos sinos.csv \
      --taquari taquari.csv --maua maua.csv --saida modelo_dms_36h.joblib

  # 2) Avaliar em walk-forward: cada ano é previsto só com modelos treinados
  #    com os anos anteriores (~50 min para 2023–2026)
  python modelo_dms_36h.py avaliar --jacui jacui.csv --sinos sinos.csv \
      --taquari taquari.csv --maua maua.csv \
      --anos 2023 2024 2025 2026 --saida avaliacao_dms.pkl

  # 3) Calcular as métricas e os alertas a partir da avaliação
  python modelo_dms_36h.py metricas --jacui jacui.csv --sinos sinos.csv \
      --taquari taquari.csv --maua maua.csv \
      --avaliacao avaliacao_dms.pkl --pasta resultados

  # 4) Prever a trajetória das próximas 36 h a partir da última hora
  #    (opcional: --horizontes 6 12 24 36 mostra só essas horas;
  #     --csv previsao.csv salva a trajetória completa)
  python modelo_dms_36h.py prever --jacui jacui.csv --sinos sinos.csv \
      --taquari taquari.csv --maua maua.csv --modelo modelo_dms_36h.joblib

DEPENDÊNCIAS
------------
  lightgbm==4.7.0, pandas>=2.0, numpy>=1.24, joblib>=1.3   (requirements.txt)
===============================================================================
"""
import argparse
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

# =============================================================================
# 1. CONFIGURAÇÃO
# =============================================================================
# Horizontes de previsão: um modelo para cada hora, de 1 a 36 h à frente.
HORIZONTES = list(range(1, 37))

# Quantis previstos: 0,5 = mediana (previsão central); 0,9 = limite superior.
QUANTIS = (0.5, 0.9)

# Peso das horas de subida de cheia no treino (as demais horas têm peso 1).
PESO_SUBIDA = 10
SUBIDA_FAIXA_CM = (150, 350)      # cota real em t+h nesta faixa...
SUBIDA_MIN_CM = 5                 # ...e subida de pelo menos 5 cm desde t

# Limiares de alerta da cota de Mauá (cm).
LIMIAR_ATENCAO_CM = 230
LIMIAR_ALERTA_CM = 259

# Hiperparâmetros do LightGBM (iguais para os 72 modelos).
PARAMS_LGBM = dict(
    objective="quantile",    # perda pinball -> prevê um quantil, não a média
    n_estimators=500,        # número de árvores
    learning_rate=0.05,      # passo de cada árvore
    num_leaves=31,           # tamanho máximo de cada árvore
    min_child_samples=50,    # mínimo de horas por folha (evita decorar ruído)
    subsample=0.8,           # cada árvore vê 80 % das horas...
    subsample_freq=1,        # ...sorteadas a cada árvore
    colsample_bytree=0.8,    # e 80 % das features
    random_state=0,          # resultado reproduzível
    verbose=-1,
)

# Estações e colunas usadas de cada arquivo.
RIOS = ["jacui", "sinos", "taquari"]

# Colunas de cada rio afluente (o solo_estacao foi excluído a pedido).
FEAT_RIO = ["cota_cm", "vazao_m3s", "clima_pressao_nm_hpa", "clima_vento_vel_kmh",
            "clima_vento_dir_graus", "clima_vento_rajada_kmh",
            "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm"]

# Chuva média de cada bacia (uma coluna em cada arquivo de rio).
CHUVA_RIO = {"sinos": "chuva_bacia_sinos_mm", "jacui": "chuva_bacia_jacui_mm",
             "taquari": "chuva_bacia_taquari_mm"}

# Colunas da estação Mauá (inclui a própria cota atual).
FEAT_MAUA = ["cota_cm", "ana_chuva_acumulada_mm", "clima_precip_mm", "clima_pressao_nm_hpa",
             "clima_vento_vel_kmh", "clima_vento_dir_graus", "clima_vento_rajada_kmh",
             "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm",
             "guaiba_loc3_vento_vel_10m_kmh", "guaiba_loc3_vento_u_10m_kmh", "guaiba_loc3_vento_v_10m_kmh",
             "guaiba_loc4_vento_vel_10m_kmh", "guaiba_loc4_vento_u_10m_kmh", "guaiba_loc4_vento_v_10m_kmh",
             "chuva_bacia_guaiba_mm", "chuva_bacia_gravatai_mm", "chuva_bacia_cai_mm"]

# Séries para as quais calculamos a tendência (variação nas últimas L horas).
TENDENCIA_COLS = ["maua__cota_cm", "jacui__cota_cm", "sinos__cota_cm", "taquari__cota_cm",
                  "jacui__vazao_m3s", "sinos__vazao_m3s", "taquari__vazao_m3s"]
TENDENCIA_LAGS = [1, 3, 6, 12, 24]

# Chuvas que viram acumulados móveis (soma das últimas W horas).
CHUVA_ACUM_COLS = ["chuva_bacia_jacui_mm", "chuva_bacia_sinos_mm", "chuva_bacia_taquari_mm",
                   "maua__chuva_bacia_guaiba_mm", "maua__chuva_bacia_cai_mm", "maua__chuva_bacia_gravatai_mm"]
CHUVA_ACUM_JANELAS = [6, 24, 72]

# Faixas de cota para as métricas por faixa (cm).
FAIXAS_CM = [0, 100, 150, 200, 259, 350, 1000]
FAIXAS_NOMES = ["< 100", "100–150", "150–200", "200–259", "259–350", "≥ 350"]


# =============================================================================
# 2. DADOS E FEATURES
# =============================================================================
def ler(caminho):
    """Lê um CSV horário e indexa pela coluna data_hora, em ordem cronológica."""
    df = pd.read_csv(caminho, parse_dates=["data_hora"], low_memory=False)
    return df.set_index("data_hora").sort_index()


def montar_features(caminhos):
    """
    Monta a tabela de entradas G (uma linha por hora, 102 colunas) e devolve
    também a cota de Mauá em cm (a série que o modelo prevê).

    Todas as features usam só valores até a própria hora t (nada do futuro):
    diferenças para trás (shift positivo) e somas móveis que terminam em t.
    """
    rios = {k: ler(caminhos[k]) for k in RIOS}
    maua = ler(caminhos["maua"])

    # Colunas dos rios afluentes, com prefixo "jacui__", "sinos__", "taquari__".
    partes = [rios[k][FEAT_RIO].add_prefix(f"{k}__") for k in RIOS]
    chuva = pd.concat([rios[k][CHUVA_RIO[k]] for k in ["sinos", "jacui", "taquari"]], axis=1)
    X = pd.concat(partes, axis=1).join(chuva)

    # Colunas de Mauá. O "ana_chuva_acumulada_mm" é um contador que só cresce
    # (e às vezes é zerado): convertemos em chuva por hora (diferença entre
    # horas), trocando valores negativos (zeragens) por 0.
    M = maua[FEAT_MAUA].copy()
    inc = M["ana_chuva_acumulada_mm"].diff()
    M["ana_chuva_acumulada_mm"] = inc.where(inc >= 0, 0).fillna(0)
    G = X.join(M.add_prefix("maua__"))

    # Direção do vento em graus vira seno e cosseno (359° e 1° ficam próximos).
    for c in [c for c in G.columns if c.endswith("vento_dir_graus")]:
        r = np.deg2rad(G[c])
        G[c + "_sin"] = np.sin(r)
        G[c + "_cos"] = np.cos(r)
        G = G.drop(columns=c)

    # Tendências: quanto a cota/vazão mudou nas últimas 1, 3, 6, 12 e 24 h.
    for c in TENDENCIA_COLS:
        for L in TENDENCIA_LAGS:
            G[f"{c}_d{L}"] = G[c] - G[c].shift(L)

    # Chuva acumulada nas últimas 6, 24 e 72 h em cada bacia.
    for c in CHUVA_ACUM_COLS:
        for W in CHUVA_ACUM_JANELAS:
            G[f"{c}_acc{W}"] = G[c].rolling(W, min_periods=1).sum()

    return G, maua["cota_cm"]


def alvo_e_peso(cota, h):
    """
    Para o horizonte h, devolve:
      y    : cota real em t+h (cm)
      dy   : variação da cota de t até t+h (o alvo que o modelo aprende)
      peso : 10 nas horas de subida de cheia, 1 nas demais
    """
    y = cota.shift(-h)                       # cota h horas depois de t
    dy = y - cota                            # variação até t+h
    subida = (y >= SUBIDA_FAIXA_CM[0]) & (y < SUBIDA_FAIXA_CM[1]) & (dy >= SUBIDA_MIN_CM)
    peso = np.where(subida, PESO_SUBIDA, 1.0)
    return y, dy, pd.Series(peso, index=cota.index)


def treinar_horizonte(G, cota, h, ate=None, n_jobs=1):
    """
    Treina os dois modelos (q50 e q90) do horizonte h.

    ate : se informado, usa só as horas cujo ALVO (t+h) é anterior a essa data.
          É isso que impede vazamento na avaliação: nenhuma cota futura ao
          início do ano de teste entra no treino.
    """
    y, dy, peso = alvo_e_peso(cota, h)
    ok = y.notna() & G.notna().all(axis=1)   # só horas com alvo e todas as entradas
    if ate is not None:
        ok &= (G.index + pd.Timedelta(hours=h)) < ate
    return {q: lgb.LGBMRegressor(alpha=q, n_jobs=n_jobs, **PARAMS_LGBM)
                  .fit(G[ok], dy[ok], sample_weight=peso[ok])
            for q in QUANTIS}


# =============================================================================
# 3. TREINO FINAL COM TODO O DATASET
# =============================================================================
def treinar(caminhos, saida, n_jobs=2):
    """Treina os 72 modelos com todas as horas disponíveis e salva em um .joblib."""
    G, cota = montar_features(caminhos)
    t0 = time.time()
    modelos = {}
    for h in HORIZONTES:
        modelos[h] = treinar_horizonte(G, cota, h, n_jobs=n_jobs)
        print(f"  horizonte {h:2d} h treinado ({time.time() - t0:.0f} s)", flush=True)

    # O pacote guarda, além dos modelos, a lista e a ordem das features e os
    # limiares, para que a previsão use exatamente a mesma configuração.
    pacote = {"modelos": modelos,                 # {h: {0.5: modelo, 0.9: modelo}}
              "features": list(G.columns),
              "horizontes": HORIZONTES, "quantis": QUANTIS, "peso_subida": PESO_SUBIDA,
              "limiar_atencao_cm": LIMIAR_ATENCAO_CM, "limiar_alerta_cm": LIMIAR_ALERTA_CM,
              "treinado_de": str(G.index.min()), "treinado_ate": str(G.index.max()),
              "versoes": {"lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    joblib.dump(pacote, saida, compress=3)
    print(f"Modelo salvo em {saida}")


# =============================================================================
# 4. AVALIAÇÃO WALK-FORWARD (cada ano previsto só com os anos anteriores)
# =============================================================================
def avaliar(caminhos, anos, saida, n_jobs=2):
    """
    Para cada ano de teste: treina os 72 modelos só com dados anteriores a
    1º de janeiro desse ano e prevê todas as horas do ano. Salva uma tabela
    com uma linha por (emissão, horizonte):
      ano, h, emissao, cota_emissao (cota em t), obs (cota real em t+h), q50, q90
    """
    G, cota = montar_features(caminhos)
    ok_x = G.notna().all(axis=1)
    linhas = []
    t0 = time.time()
    for ano in anos:
        a, b = pd.Timestamp(f"{ano}-01-01"), pd.Timestamp(f"{ano + 1}-01-01")
        te = ok_x & (G.index >= a) & (G.index < b)       # horas de emissão do ano
        Xte = G[te]
        base = cota[te].to_numpy()                      # cota no momento da emissão
        for h in HORIZONTES:
            m = treinar_horizonte(G, cota, h, ate=a, n_jobs=n_jobs)
            y = cota.shift(-h)[te].to_numpy()           # cota real h horas depois
            linhas.append(pd.DataFrame({
                "ano": ano, "h": h, "emissao": Xte.index, "cota_emissao": base, "obs": y,
                "q50": base + m[0.5].predict(Xte),      # cota = cota atual + Δ previsto
                "q90": base + m[0.9].predict(Xte)}))
            print(f"  {ano} h={h:2d} ({time.time() - t0:.0f} s)", flush=True)
        pd.concat(linhas, ignore_index=True).to_pickle(saida)   # salva a cada ano
    print(f"Avaliação salva em {saida}")


# =============================================================================
# 5. MÉTRICAS E ALERTAS A PARTIR DA AVALIAÇÃO
# =============================================================================
def _r2(obs, prev):
    """Coeficiente de determinação: 1 = perfeito, 0 = tão bom quanto a média."""
    return 1 - ((prev - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()


def metricas(caminhos, caminho_avaliacao, pasta):
    """
    Lê a tabela do walk-forward e grava 4 CSVs na pasta indicada:
      dms_metricas_por_horizonte.csv : erro de cada horizonte (1 a 36 h)
      dms_metricas_por_faixa.csv     : erro por faixa de cota em 6, 12, 24, 36 h
      dms_alertas_por_cheia.csv      : antecedência dos alertas em cada cheia
      dms_alarmes_falsos.csv         : alarmes que não foram seguidos de cheia

    "Persistência" = repetir a cota atual (o modelo mais simples possível).
    "Subida"       = cota real em t+h entre 150 e 350 cm e pelo menos 5 cm
                     acima da cota da emissão.
    """
    os.makedirs(pasta, exist_ok=True)
    _, cota = montar_features(caminhos)
    A = pd.read_pickle(caminho_avaliacao)
    A = A[A.obs.notna()]                     # só horas cujo valor real é conhecido

    # ---- 5.1 Erro por horizonte -------------------------------------------
    linhas = []
    for h, g in A.groupby("h"):
        o, s, p = g.obs, g.q50, g.cota_emissao    # observado, previsto, persistência
        e, ep, d = s - o, p - o, o - p            # erro do modelo, da persistência, variação real
        sub = (o >= SUBIDA_FAIXA_CM[0]) & (o < SUBIDA_FAIXA_CM[1]) & (d >= SUBIDA_MIN_CM)
        linhas.append({
            "h": h, "n": len(g),
            "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": _r2(o, s),
            "R2_variacao": _r2(d, s - p),          # quanto da subida/descida é explicado
            "vies": e.mean(),                      # negativo = modelo abaixo da real
            "MAE_persist": ep.abs().mean(), "RMSE_persist": np.sqrt((ep ** 2).mean()),
            "ganho_MAE_%": (1 - e.abs().mean() / ep.abs().mean()) * 100,
            "MAE_subida": e[sub].abs().mean(), "vies_subida": e[sub].mean(),
            "MAE_subida_persist": ep[sub].abs().mean(), "n_subida": int(sub.sum()),
            f"MAE_cota>={LIMIAR_ALERTA_CM}": e[o >= LIMIAR_ALERTA_CM].abs().mean(),
            "cobertura_q90_%": (o <= g.q90).mean() * 100,             # meta: ~90 %
            "cobertura_q90_subida_%": (o[sub] <= g.q90[sub]).mean() * 100})
    H = pd.DataFrame(linhas)
    H.round(3).to_csv(os.path.join(pasta, "dms_metricas_por_horizonte.csv"), index=False)

    # ---- 5.2 Erro por faixa de cota (6, 12, 24 e 36 h) --------------------
    linhas = []
    for h in (6, 12, 24, 36):
        g = A[A.h == h].copy()
        g["faixa"] = pd.cut(g.obs, FAIXAS_CM, right=False, labels=FAIXAS_NOMES)
        for f, gg in g.groupby("faixa", observed=True):
            e, ep = gg.q50 - gg.obs, gg.cota_emissao - gg.obs
            linhas.append({"h": h, "faixa": f, "n": len(gg), "MAE": e.abs().mean(),
                           "RMSE": np.sqrt((e ** 2).mean()),
                           "RMSE_persist": np.sqrt((ep ** 2).mean()), "vies": e.mean()})
    F = pd.DataFrame(linhas)
    F.round(2).to_csv(os.path.join(pasta, "dms_metricas_por_faixa.csv"), index=False)

    # ---- 5.3 Alertas sobre a trajetória de 36 h ---------------------------
    # Tabelas emissão x horizonte com a q50 e a q90 previstas.
    P50 = A.pivot_table(index="emissao", columns="h", values="q50")
    P90 = A.pivot_table(index="emissao", columns="h", values="q90")
    TH, AT = LIMIAR_ALERTA_CM, LIMIAR_ATENCAO_CM
    sinais = {f"Atenção (q90 ≥ {AT})": (P90 >= AT).any(axis=1),
              f"Alerta (q90 ≥ {TH})": (P90 >= TH).any(axis=1),
              f"q50 ≥ {TH}": (P50 >= TH).any(axis=1)}
    al_q50 = sinais[f"q50 ≥ {TH}"]

    # Maior cota real nas 36 h seguintes a cada emissão.
    fut_max = pd.concat([cota.shift(-h) for h in HORIZONTES], axis=1).max(axis=1).reindex(P90.index)

    # Cruzamentos de 259 cm: a cota passa a >= 259 depois de 72 h abaixo.
    cruza = (cota >= TH) & (cota.shift(1) < TH) & (cota.shift(1).rolling(72).max() < TH)
    inicio = P90.index.min() + pd.Timedelta(hours=72)     # precisa de 72 h de emissões antes
    cheias = [t for t in cota.index[cruza] if t >= inicio]

    linhas = []
    for t in cheias:
        r = {"cheia": f"{t:%d/%m/%Y %Hh}"}
        # Antecedência: primeira emissão, nas 72 h antes do cruzamento, com o sinal ligado.
        for nome, al in sinais.items():
            w = al[(al.index >= t - pd.Timedelta(hours=72)) & (al.index <= t)]
            w = w[w]
            r[nome + " antecedência h"] = (t - w.index[0]) / pd.Timedelta(hours=1) if len(w) else np.nan
        # Hora do cruzamento prevista: na 1ª emissão com q50 >= 259, a 1ª hora em que a q50 cruza.
        w = al_q50[(al_q50.index >= t - pd.Timedelta(hours=72)) & (al_q50.index <= t)]
        w = w[w]
        if len(w):
            e0 = w.index[0]
            hh = int(P50.loc[e0][P50.loc[e0] >= TH].index[0])
            prevista = e0 + pd.Timedelta(hours=hh)
            r["cruzamento previsto"] = f"{prevista:%d/%m %Hh}"
            r["erro hora cruzamento h"] = (prevista - t) / pd.Timedelta(hours=1)  # + = previsto depois
        linhas.append(r)
    EV = pd.DataFrame(linhas)
    EV.to_csv(os.path.join(pasta, "dms_alertas_por_cheia.csv"), index=False)

    # ---- 5.4 Alarmes falsos ------------------------------------------------
    def falsos(al):
        """
        Episódio = sequência de horas com sinal, separadas por menos de 24 h.
        Episódio falso: a cota real não chega a 259 cm nas 48 h após seu início.
        Hora falsa: sinal ligado e a cota real não chega a 259 cm nas 36 h seguintes.
        """
        ts = al.index[al]
        if not len(ts):
            return 0, 0
        inicios = [ts[0]] + [ts[i] for i in range(1, len(ts)) if ts[i] - ts[i - 1] > pd.Timedelta(hours=24)]
        ep = sum(cota.loc[s:s + pd.Timedelta(hours=48)].max() < TH for s in inicios)
        return int(ep), int((al & (fut_max < TH)).sum())

    FA = pd.DataFrame([{"sinal": nome, "episodios_falsos": falsos(al)[0],
                        "horas_falsas": falsos(al)[1], "horas_com_sinal": int(al.sum())}
                       for nome, al in sinais.items()])
    FA.to_csv(os.path.join(pasta, "dms_alarmes_falsos.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(H[["h", "MAE", "RMSE", "R2_variacao", "MAE_persist", "MAE_subida",
             "vies_subida", "cobertura_q90_%"]].round(2).to_string(index=False))
    print(EV.to_string(index=False))
    print(FA.to_string(index=False))
    print(f"Métricas salvas em {pasta}/")
    return H, F, EV, FA


# =============================================================================
# 6. PREVISÃO DA TRAJETÓRIA DAS PRÓXIMAS 36 H
# =============================================================================
def prever(caminhos, caminho_modelo, horizontes_exibir=None, csv=None):
    """
    Usa a última hora com todas as entradas disponíveis como emissão e prevê a
    cota de Mauá (cm) para cada uma das 36 horas seguintes, em q50 e q90.
    """
    p = joblib.load(caminho_modelo)
    G, cota = montar_features(caminhos)
    G = G[p["features"]]                              # mesma ordem de colunas do treino
    t = G.index[G.notna().all(axis=1)][-1]            # última hora com todas as entradas
    x = G.loc[[t]]
    c0 = float(cota.loc[t])                           # cota atual (cm)

    # Cada horizonte usa o seu próprio modelo: cota(t+h) = cota(t) + Δ previsto.
    hs = p["horizontes"]
    traj = pd.DataFrame({
        "hora_prevista": [t + pd.Timedelta(hours=h) for h in hs],
        "q50_cm": [c0 + p["modelos"][h][0.5].predict(x)[0] for h in hs],
        "q90_cm": [c0 + p["modelos"][h][0.9].predict(x)[0] for h in hs]},
        index=pd.Index(hs, name="h"))

    # Nível de alerta pelo maior valor da q90 nas 36 h.
    q90max = traj.q90_cm.max()
    if q90max >= p["limiar_alerta_cm"]:
        nivel = "ALERTA"
    elif q90max >= p["limiar_atencao_cm"]:
        nivel = "ATENÇÃO"
    else:
        nivel = "normal"
    print(f"Emissão: {t}  cota atual em Mauá: {c0:.1f} cm  nível: {nivel}")
    for col in ("q50_cm", "q90_cm"):
        acima = traj.index[traj[col] >= p["limiar_alerta_cm"]]
        print(f"  {col[:3]} passa de {p['limiar_alerta_cm']} cm em: "
              + (f"{acima[0]} h" if len(acima) else "nenhuma das 36 h"))

    mostrar = traj if not horizontes_exibir else traj.loc[[h for h in horizontes_exibir if h in traj.index]]
    print(mostrar.round({"q50_cm": 1, "q90_cm": 1}).to_string())
    if csv:
        traj.round({"q50_cm": 2, "q90_cm": 2}).to_csv(csv)
        print(f"Trajetória salva em {csv}")
    return traj


# =============================================================================
# 7. LINHA DE COMANDO
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["treinar", "avaliar", "metricas", "prever"])
    for k in RIOS + ["maua"]:
        ap.add_argument(f"--{k}", required=True, help=f"CSV horário da estação {k}")
    ap.add_argument("--saida", default=None,
                    help="arquivo de saída (treinar: .joblib; avaliar: .pkl)")
    ap.add_argument("--modelo", default="modelo_dms_36h.joblib", help="modelo treinado (prever)")
    ap.add_argument("--avaliacao", default="avaliacao_dms.pkl", help="saída do avaliar (metricas)")
    ap.add_argument("--pasta", default="resultados", help="pasta dos CSVs de métricas (metricas)")
    ap.add_argument("--anos", type=int, nargs="+", default=[2023, 2024, 2025, 2026],
                    help="anos de teste do walk-forward (avaliar)")
    ap.add_argument("--horizontes", type=int, nargs="+", default=None,
                    help="horizontes a exibir na previsão, ex.: 6 12 24 36 (prever)")
    ap.add_argument("--csv", default=None, help="salva a trajetória de 36 h neste CSV (prever)")
    ap.add_argument("--n_jobs", type=int, default=2, help="núcleos usados pelo LightGBM")
    a = ap.parse_args()

    caminhos = {k: getattr(a, k) for k in RIOS + ["maua"]}
    if a.acao == "treinar":
        treinar(caminhos, a.saida or "modelo_dms_36h.joblib", a.n_jobs)
    elif a.acao == "avaliar":
        avaliar(caminhos, a.anos, a.saida or "avaliacao_dms.pkl", a.n_jobs)
    elif a.acao == "metricas":
        metricas(caminhos, a.avaliacao, a.pasta)
    else:
        prever(caminhos, a.modelo, a.horizontes, a.csv)


if __name__ == "__main__":
    main()
