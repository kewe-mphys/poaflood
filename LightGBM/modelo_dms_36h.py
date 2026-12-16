#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 PREVISÃO DA COTA DO GUAÍBA NA ESTAÇÃO CAIS MAUÁ (PORTO ALEGRE)
 DE 1 A 36 HORAS À FRENTE — LightGBM DMS, com perda pinball ou de Sobolev
===============================================================================

SAÍDA DO MODELO
---------------
A cota do Guaíba medida na estação Cais Mauá, em centímetros: a mesma coluna
`cota_cm` do arquivo maua.csv. Para cada hora de emissão t, o modelo devolve
uma trajetória com 36 valores (t+1, t+2, ..., t+36), em duas curvas:
  - central: a cota prevista em t+h
      * perda "pinball": mediana (q50)
      * perda "sobolev": média, treinada com a perda de Sobolev (abaixo)
  - q90 (percentil 90): limite superior; só em ~10 % das horas a cota real
    fica acima dele. É a curva usada nos alertas (perda pinball nos dois casos).

ORIGEM DOS DADOS
----------------
Dados horários coletados da API da ANA (cota, vazão e chuva das estações:
Mauá 87450004, Jacuí 85900000, Sinos 87382000, Taquari 86510000) e do
Open-Meteo (pressão, vento, umidade do solo, chuva das bacias), concatenados
por estação em um CSV cada. As falhas foram preenchidas antes deste script;
as colunas *_origem, *_metodo e *_imputada dizem o que foi medido.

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
Estratégia DMS ("Direct Multi-Step"): a trajetória de 36 h é prevista
diretamente a partir da hora t, sem reaproveitar previsões anteriores.
  - Alvo: a VARIAÇÃO da cota de t até t+h (Δcota).
  - Cota prevista em t+h = cota atual em t + Δcota prevista.

PERDA PINBALL (modelo original)
  36 horizontes x 2 quantis = 72 modelos LightGBM independentes, um por
  horizonte e quantil (objective="quantile").

PERDA DE SOBOLEV (previsão central)
  Compara a trajetória prevista com a real no nível E na inclinação:
      perda = Σ_h peso_h · [ e_h²  +  λ · (e_h − e_{h−1})² ]
  e_h = erro da cota prevista em t+h; e_0 = 0 (a cota atual é conhecida).
  O 2º termo é o erro da inclinação da trajetória (cm/h): penaliza uma
  previsão que sobe mais devagar que o rio ou que dá saltos entre horas
  vizinhas. λ dá o peso desse termo (λ = 0: erro quadrático comum).
  Como a perda liga horizontes vizinhos, os 36 modelos LightGBM são treinados
  JUNTOS: a cada rodada, cada um ganha uma árvore, com o gradiente da perda
  da trajetória inteira. Para o treino convergir, cada modelo prevê uma
  coordenada z_k de uma base em que a perda, com pesos iguais, fica separável
  (z = U·Δ, com UᵀU = I + λ·DᵀD, U triangular inferior); a trajetória é
  recuperada por Δ = U⁻¹·z, de modo que a hora h depende só de z_1..z_h.

PESO NA SUBIDA
--------------
As horas em que a cota real em t+h fica entre 150 e 350 cm e subiu pelo menos
5 cm desde t recebem peso 10 (as demais, 1), nas duas perdas.

ALERTAS (a partir da trajetória das próximas 36 h)
--------------------------------------------------
  - ATENÇÃO : alguma hora da trajetória q90 >= 230 cm
  - ALERTA  : alguma hora da trajetória q90 >= 259 cm
O script também informa em quantas horas a central e a q90 passam de 259 cm.

COMO USAR
---------
  CSV="--jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv"

  # 1) Treinar com todo o dataset
  python modelo_dms_36h.py treinar $CSV --perda pinball --saida modelo_dms_36h.joblib
  python modelo_dms_36h.py treinar $CSV --perda pinball --ate 2026-10-18 \
      --saida modelo_dms_36h_ate_17out2026.joblib     # só dados até 17/10/2026 23h
  python modelo_dms_36h.py treinar $CSV --perda sobolev --lambda_sobolev 100 \
      --q90_de modelo_dms_36h.joblib --saida modelo_dms_36h_sobolev.joblib
      # --q90_de reaproveita os modelos q90 já treinados (sem ele, treina)

  # 2) Avaliar em walk-forward (cada ano previsto só com os anos anteriores)
  python modelo_dms_36h.py avaliar $CSV --perda sobolev --lambda_sobolev 100 \
      --anos 2023 2024 2025 2026 --q90_de avaliacao_dms.pkl --saida avaliacao_sobolev.pkl

  # 3) Métricas e alertas a partir da avaliação
  python modelo_dms_36h.py metricas $CSV --avaliacao avaliacao_sobolev.pkl --pasta resultados

  # 4) Prever as próximas 36 h a partir da última hora completa
  python modelo_dms_36h.py prever $CSV --modelo modelo_dms_36h_sobolev.joblib \
      --horizontes 6 12 24 36 --csv previsao.csv

  # 5) Checar os CSVs de entrada (colunas, falhas de horário, horas imputadas)
  python modelo_dms_36h.py checar $CSV

  # 6) Pipeline completo: checar -> walk-forward -> métricas -> treino final -> previsão
  python modelo_dms_36h.py pipeline $CSV --ate 2026-10-18 --pasta resultados
      # ~1 h 15 min em 2 núcleos; --teste_rapido roda uma versão mínima em ~1 min

DEPENDÊNCIAS
------------
  lightgbm==4.7.0, pandas==3.0.5, numpy==2.5.3, joblib>=1.3  (requirements.txt)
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
HORIZONTES = list(range(1, 37))   # 1 a 36 horas
QUANTIS = (0.5, 0.9)              # perda pinball: mediana e limite superior

PESO_SUBIDA = 10                  # peso das horas de subida de cheia no treino
SUBIDA_FAIXA_CM = (150, 350)      # cota real em t+h nesta faixa...
SUBIDA_MIN_CM = 5                 # ...e subida de pelo menos 5 cm desde t

LIMIAR_ATENCAO_CM = 230
LIMIAR_ALERTA_CM = 259

LAMBDA_SOBOLEV = 100              # peso do termo de inclinação (escolhido em 2022)

# Hiperparâmetros comuns aos modelos LightGBM (pinball e Sobolev).
N_ARVORES = 500                   # árvores (rodadas) por modelo
PARAMS_LGBM = dict(
    objective="quantile",    # perda pinball -> prevê um quantil
    n_estimators=N_ARVORES,
    learning_rate=0.05,      # passo de cada árvore
    num_leaves=31,           # tamanho máximo de cada árvore
    min_child_samples=50,    # mínimo de horas por folha
    subsample=0.8,           # cada árvore vê 80 % das horas...
    subsample_freq=1,        # ...sorteadas a cada árvore
    colsample_bytree=0.8,    # e 80 % das features
    random_state=0,          # resultado reproduzível
    verbose=-1,
)
# Os mesmos valores com os nomes da API nativa (usada no treino de Sobolev).
PARAMS_NATIVOS = dict(
    objective="none",        # perda fornecida por nós (gradiente e hessiana)
    learning_rate=0.05, num_leaves=31, min_data_in_leaf=50,
    bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
    seed=0, verbose=-1,
)

RIOS = ["jacui", "sinos", "taquari"]
FEAT_RIO = ["cota_cm", "vazao_m3s", "clima_pressao_nm_hpa", "clima_vento_vel_kmh",
            "clima_vento_dir_graus", "clima_vento_rajada_kmh",
            "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm"]
CHUVA_RIO = {"sinos": "chuva_bacia_sinos_mm", "jacui": "chuva_bacia_jacui_mm",
             "taquari": "chuva_bacia_taquari_mm"}
FEAT_MAUA = ["cota_cm", "ana_chuva_acumulada_mm", "clima_precip_mm", "clima_pressao_nm_hpa",
             "clima_vento_vel_kmh", "clima_vento_dir_graus", "clima_vento_rajada_kmh",
             "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm",
             "guaiba_loc3_vento_vel_10m_kmh", "guaiba_loc3_vento_u_10m_kmh", "guaiba_loc3_vento_v_10m_kmh",
             "guaiba_loc4_vento_vel_10m_kmh", "guaiba_loc4_vento_u_10m_kmh", "guaiba_loc4_vento_v_10m_kmh",
             "chuva_bacia_guaiba_mm", "chuva_bacia_gravatai_mm", "chuva_bacia_cai_mm"]
TENDENCIA_COLS = ["maua__cota_cm", "jacui__cota_cm", "sinos__cota_cm", "taquari__cota_cm",
                  "jacui__vazao_m3s", "sinos__vazao_m3s", "taquari__vazao_m3s"]
TENDENCIA_LAGS = [1, 3, 6, 12, 24]
CHUVA_ACUM_COLS = ["chuva_bacia_jacui_mm", "chuva_bacia_sinos_mm", "chuva_bacia_taquari_mm",
                   "maua__chuva_bacia_guaiba_mm", "maua__chuva_bacia_cai_mm", "maua__chuva_bacia_gravatai_mm"]
CHUVA_ACUM_JANELAS = [6, 24, 72]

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
    Todas as features usam só valores até a própria hora t (nada do futuro).
    """
    rios = {k: ler(caminhos[k]) for k in RIOS}
    maua = ler(caminhos["maua"])

    partes = [rios[k][FEAT_RIO].add_prefix(f"{k}__") for k in RIOS]
    chuva = pd.concat([rios[k][CHUVA_RIO[k]] for k in ["sinos", "jacui", "taquari"]], axis=1)
    X = pd.concat(partes, axis=1).join(chuva)

    # "ana_chuva_acumulada_mm" é um contador: vira chuva por hora (zeragens -> 0).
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


def colunas_exigidas(estacao):
    """Colunas que o modelo lê de cada CSV."""
    if estacao == "maua":
        return ["data_hora"] + FEAT_MAUA
    return ["data_hora"] + FEAT_RIO + [CHUVA_RIO[estacao]]


def checar_entradas(caminhos, dias_recentes=7):
    """
    Confere os 4 CSVs antes de treinar ou prever:
      - colunas exigidas presentes (sem elas o script não roda);
      - período, horas faltando na grade horária e horários repetidos;
      - % de horas com a cota imputada (preenchida, não medida), no total e nos últimos dias;
      - se a cota da ÚLTIMA hora é imputada: nesse caso a previsão herda o erro da imputação.
    Devolve (ok, avisos, resumo). ok = False só quando falta alguma coluna.
    """
    avisos, linhas, ok = [], [], True
    for k in RIOS + ["maua"]:
        cab = pd.read_csv(caminhos[k], nrows=0).columns
        faltam = [c for c in colunas_exigidas(k) if c not in cab]
        if faltam:
            ok = False
            avisos.append(f"{k}: faltam as colunas {faltam}")
            continue
        usar = colunas_exigidas(k) + [c for c in ("cota_imputada",) if c in cab]
        D = pd.read_csv(caminhos[k], usecols=usar, parse_dates=["data_hora"], low_memory=False)
        dup = int(D.data_hora.duplicated().sum())
        D = D.drop_duplicates("data_hora").set_index("data_hora").sort_index()
        grade = pd.date_range(D.index.min(), D.index.max(), freq="h")
        falt = len(grade.difference(D.index))
        rec = D.loc[D.index.max() - pd.Timedelta(days=dias_recentes):]
        r = {"estacao": k, "inicio": D.index.min(), "fim": D.index.max(), "horas": len(D),
             "horas_faltando": falt, "horarios_repetidos": dup,
             "cota_vazia_%": round(D.cota_cm.isna().mean() * 100, 1)}
        if "cota_imputada" in D:
            imp = D.cota_imputada.fillna(0).astype(float)
            r["cota_imputada_%"] = round(imp.mean() * 100, 1)
            r[f"cota_imputada_ultimos_{dias_recentes}d_%"] = round(imp.loc[rec.index].mean() * 100, 1)
            r["ultima_hora_imputada"] = bool(imp.iloc[-1] > 0)
            if imp.iloc[-1] > 0:
                ultima_medida = imp.index[imp == 0].max() if (imp == 0).any() else None
                avisos.append(f"{k}: a cota da última hora ({D.index[-1]}) é IMPUTADA; "
                              f"última cota medida em {ultima_medida}")
        if falt:
            avisos.append(f"{k}: {falt} horas faltando na grade horária")
        if dup:
            avisos.append(f"{k}: {dup} horários repetidos (mantida a 1ª ocorrência)")
        linhas.append(r)
    resumo = pd.DataFrame(linhas)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(resumo.to_string(index=False))
    for a in avisos:
        print("  AVISO:", a)
    print("Entradas OK." if ok else "Entradas com problema: corrija antes de continuar.")
    return ok, avisos, resumo


def alvo_e_peso(cota, h):
    """
    Para o horizonte h: y (cota real em t+h), dy (variação de t até t+h, o alvo)
    e peso (10 nas horas de subida de cheia, 1 nas demais).
    """
    y = cota.shift(-h)
    dy = y - cota
    subida = (y >= SUBIDA_FAIXA_CM[0]) & (y < SUBIDA_FAIXA_CM[1]) & (dy >= SUBIDA_MIN_CM)
    peso = np.where(subida, PESO_SUBIDA, 1.0)
    return y, dy, pd.Series(peso, index=cota.index)


# =============================================================================
# 3. MODELOS PINBALL (um por horizonte e quantil)
# =============================================================================
def treinar_horizonte(G, cota, h, ate=None, n_jobs=1, quantis=QUANTIS):
    """
    Treina os modelos quantílicos do horizonte h.
    ate : se informado, usa só as horas cujo ALVO (t+h) é anterior a essa data
          (impede vazamento na avaliação).
    """
    y, dy, peso = alvo_e_peso(cota, h)
    ok = y.notna() & G.notna().all(axis=1)
    if ate is not None:
        ok &= (G.index + pd.Timedelta(hours=h)) < ate
    return {q: lgb.LGBMRegressor(alpha=q, n_jobs=n_jobs, **PARAMS_LGBM)
                  .fit(G[ok], dy[ok], sample_weight=peso[ok])
            for q in quantis}


# =============================================================================
# 4. PERDA DE SOBOLEV NA TRAJETÓRIA (previsão central)
# =============================================================================
def base_sobolev(lam, n=len(HORIZONTES)):
    """
    Matrizes da perda de Sobolev para uma trajetória de n horas.
      D : diferença primeira, com e_0 = 0 -> (D e)_h = e_h − e_{h−1}
      Q : I + λ·DᵀD, de modo que perda (pesos iguais) = eᵀ Q e
      U : triangular inferior com UᵀU = Q (os modelos preveem z = U·Δ)
      M : U⁻¹, também triangular inferior (Δ = M·z)
    """
    D = np.eye(n) - np.eye(n, k=-1)
    Q = np.eye(n) + lam * D.T @ D
    J = np.eye(n)[::-1]                          # inverte a ordem das horas
    Lr = np.linalg.cholesky(J @ Q @ J)           # Cholesky da matriz invertida
    U = (J @ Lr @ J).T                           # -> triangular inferior, UᵀU = Q
    M = np.linalg.inv(U)
    return U, M, D


def alvos_trajetoria(cota, index):
    """Matrizes (horas x 36) com a variação real até t+h (Y) e o peso de cada termo (W)."""
    Y = np.column_stack([(cota.shift(-h) - cota).reindex(index).to_numpy() for h in HORIZONTES])
    W = np.column_stack([alvo_e_peso(cota, h)[2].reindex(index).to_numpy() for h in HORIZONTES])
    return Y, W


def perda_sobolev(Z, Y, W, M, lam):
    """Valor da perda: Σ W·e² + λ·Σ W·(e_h − e_{h−1})², com e = Δ previsto − Δ real."""
    E = Z @ M.T - Y
    S = np.diff(E, axis=1, prepend=0.0)          # erro da inclinação (cm/h)
    return (W * E ** 2).sum() + lam * (W * S ** 2).sum()


def gradiente_sobolev(Z, Y, W, M, lam):
    """Gradiente da perda em relação às coordenadas z previstas (horas x 36)."""
    E = Z @ M.T - Y                              # erro do nível em cada hora
    S = np.diff(E, axis=1, prepend=0.0)          # erro da inclinação
    WS = W * S
    WS_prox = np.concatenate([WS[:, 1:], np.zeros((len(WS), 1))], axis=1)
    g_nivel = 2 * (W * E + lam * (WS - WS_prox))  # derivada em relação a e_h
    return g_nivel @ M                           # regra da cadeia: Δ = M z


def hessiana_sobolev(W, M, D, lam):
    """Diagonal da hessiana em relação a z (constante: a perda é quadrática)."""
    DM = D @ M
    return 2 * (W @ (M ** 2) + lam * (W @ (DM ** 2)))


def treinar_sobolev(G, cota, lam=LAMBDA_SOBOLEV, ate=None, n_rodadas=N_ARVORES, n_jobs=2, verbose=True):
    """
    Treina os 36 modelos centrais JUNTOS com a perda de Sobolev.
    Usa as horas com todas as entradas e as 36 variações reais disponíveis;
    com 'ate', só horas cuja trajetória inteira (t+36) é anterior a essa data.
    """
    U, M, D = base_sobolev(lam)
    Y, W = alvos_trajetoria(cota, G.index)
    ok = G.notna().all(axis=1).to_numpy() & np.isfinite(Y).all(axis=1)
    if ate is not None:
        ok &= np.asarray((G.index + pd.Timedelta(hours=max(HORIZONTES))) < ate)
    X = G.to_numpy(np.float64)[ok]               # float64: mesmos cortes que os modelos pinball
    Y, W = Y[ok], W[ok]

    Zy = Y @ U.T                                 # alvos na base z
    base = (W * Zy).sum(axis=0) / W.sum(axis=0)  # ponto de partida de cada modelo
    Hz = hessiana_sobolev(W, M, D, lam)

    params = dict(PARAMS_NATIVOS, num_threads=n_jobs)
    modelos = []
    for k in range(len(HORIZONTES)):
        ds = lgb.Dataset(X, label=Zy[:, k], init_score=np.full(len(X), base[k]),
                         feature_name=list(G.columns), free_raw_data=True)
        modelos.append(lgb.Booster(params=params, train_set=ds))

    Z = np.tile(base, (len(X), 1))               # previsões atuais na base z
    t0 = time.time()
    for r in range(n_rodadas):
        Gz = gradiente_sobolev(Z, Y, W, M, lam)  # gradiente da trajetória inteira
        for k, m in enumerate(modelos):
            g = np.ascontiguousarray(Gz[:, k])
            h = np.ascontiguousarray(Hz[:, k])
            m.update(fobj=lambda preds, ds, g=g, h=h: (g, h))   # +1 árvore no modelo k
            Z[:, k] = m._Booster__inner_predict(data_idx=0)      # previsão atualizada no treino
        if verbose and (r + 1) % 100 == 0:
            print(f"    rodada {r + 1}: perda média {perda_sobolev(Z, Y, W, M, lam) / len(X):.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    return {"lambda": lam, "U": U, "M": M, "base": base, "modelos": modelos,
            "features": list(G.columns), "n_horas_treino": int(ok.sum())}


def prever_sobolev(pac, X):
    """Variação prevista (horas x 36) a partir do pacote de modelos Sobolev."""
    X = np.asarray(X, dtype=np.float64)
    Z = np.column_stack([m.predict(X) for m in pac["modelos"]]) + pac["base"]
    return Z @ pac["M"].T


# =============================================================================
# 5. TREINO FINAL COM TODO O DATASET
# =============================================================================
def treinar(caminhos, saida, perda="pinball", lam=LAMBDA_SOBOLEV, q90_de=None, n_jobs=2, ate=None):
    """
    Treina com todo o dataset ou, com 'ate' (ex.: "2026-10-18"), só com as horas
    cuja cota-alvo (t+h) é anterior a essa data: nada depois dela entra no treino.
    """
    G, cota = montar_features(caminhos)
    t0 = time.time()
    fim = G.index.max() if ate is None else min(G.index.max(), pd.Timestamp(ate) - pd.Timedelta(hours=1))
    pacote = {"perda": perda, "features": list(G.columns), "horizontes": HORIZONTES,
              "peso_subida": PESO_SUBIDA,
              "limiar_atencao_cm": LIMIAR_ATENCAO_CM, "limiar_alerta_cm": LIMIAR_ALERTA_CM,
              "treinado_de": str(G.index.min()), "treinado_ate": str(fim),
              "versoes": {"lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    if ate is not None:
        ate = pd.Timestamp(ate)
        q90_de = None                             # q90 de outro período não serve: treina de novo

    if perda == "pinball":
        modelos = {}
        for h in HORIZONTES:
            modelos[h] = treinar_horizonte(G, cota, h, ate=ate, n_jobs=n_jobs)
            print(f"  horizonte {h:2d} h treinado ({time.time() - t0:.0f} s)", flush=True)
        pacote.update(modelos=modelos, quantis=QUANTIS)
    else:
        print(f"  Sobolev, λ = {lam}", flush=True)
        pacote["sobolev"] = treinar_sobolev(G, cota, lam, ate=ate, n_jobs=n_jobs)
        if q90_de:                                # reaproveita os q90 já treinados
            antigo = joblib.load(q90_de)
            q90 = {h: antigo["modelos"][h][0.9] for h in HORIZONTES}
        else:
            q90 = {h: treinar_horizonte(G, cota, h, ate=ate, n_jobs=n_jobs, quantis=(0.9,))[0.9] for h in HORIZONTES}
        pacote.update(q90=q90, lambda_sobolev=lam)

    joblib.dump(pacote, saida, compress=3)
    print(f"Modelo salvo em {saida} ({time.time() - t0:.0f} s)")


# =============================================================================
# 6. AVALIAÇÃO WALK-FORWARD (cada ano previsto só com os anos anteriores)
# =============================================================================
def avaliar(caminhos, anos, saida, perda="pinball", lam=LAMBDA_SOBOLEV, q90_de=None, n_jobs=2):
    """
    Salva uma tabela com uma linha por (emissão, horizonte):
      ano, h, emissao, cota_emissao (cota em t), obs (cota real em t+h),
      central (pinball: q50; Sobolev: média) e q90.
    q90_de : avaliação anterior (pinball) de onde copiar a q90, em vez de treiná-la.
    """
    G, cota = montar_features(caminhos)
    ok_x = G.notna().all(axis=1)
    q90_antiga = pd.read_pickle(q90_de).set_index(["emissao", "h"])["q90"] if q90_de else None
    linhas = []
    t0 = time.time()
    for ano in anos:
        a, b = pd.Timestamp(f"{ano}-01-01"), pd.Timestamp(f"{ano + 1}-01-01")
        te = ok_x & (G.index >= a) & (G.index < b)
        Xte = G[te]
        base = cota[te].to_numpy()
        if perda == "sobolev":
            pac = treinar_sobolev(G, cota, lam, ate=a, n_jobs=n_jobs, verbose=False)
            P = prever_sobolev(pac, Xte)
        for j, h in enumerate(HORIZONTES):
            y = cota.shift(-h)[te].to_numpy()
            if perda == "pinball":
                m = treinar_horizonte(G, cota, h, ate=a, n_jobs=n_jobs)
                central, q90 = base + m[0.5].predict(Xte), base + m[0.9].predict(Xte)
            else:
                central = base + P[:, j]
                if q90_antiga is not None:
                    q90 = q90_antiga.reindex(pd.MultiIndex.from_arrays([Xte.index, np.full(len(Xte), h)])).to_numpy()
                else:
                    q90 = base + treinar_horizonte(G, cota, h, ate=a, n_jobs=n_jobs, quantis=(0.9,))[0.9].predict(Xte)
            linhas.append(pd.DataFrame({"ano": ano, "h": h, "emissao": Xte.index, "cota_emissao": base,
                                        "obs": y, "central": central, "q90": q90}))
        print(f"  {ano} avaliado ({time.time() - t0:.0f} s)", flush=True)
        pd.concat(linhas, ignore_index=True).to_pickle(saida)      # salva a cada ano
    print(f"Avaliação salva em {saida}")


# =============================================================================
# 7. MÉTRICAS E ALERTAS
# =============================================================================
def _r2(obs, prev):
    """Coeficiente de determinação: 1 = perfeito, 0 = tão bom quanto a média."""
    return 1 - ((prev - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()


def _kge(obs, prev):
    """Kling-Gupta (1 = perfeito); na cota, fica perto de 1 mesmo para a persistência."""
    r = np.corrcoef(obs, prev)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (prev.std() / obs.std() - 1) ** 2 + (prev.mean() / obs.mean() - 1) ** 2)


def coluna_central(A):
    """Nome da coluna da previsão central (avaliações antigas usam 'q50')."""
    return "central" if "central" in A.columns else "q50"


def tabela_horizontes(A, col):
    """
    Métricas por horizonte da previsão na coluna 'col'.
    "Subida" = cota real em t+h entre 150 e 350 cm e >= 5 cm acima da emissão.
    Inclinação = variação de uma hora para a seguinte na trajetória (cm/h).
    Rugosidade = |2ª diferença| da trajetória prevista (saltos entre horas).
    """
    A = A[A.obs.notna()]
    P = A.pivot_table(index="emissao", columns="h", values=col)
    O = A.pivot_table(index="emissao", columns="h", values="obs")
    c0 = A.groupby("emissao").cota_emissao.first().reindex(P.index)
    P0 = pd.concat([c0.rename(0), P], axis=1)    # trajetória começando na cota atual
    O0 = pd.concat([c0.rename(0), O], axis=1)
    err_incl = P0.diff(axis=1) - O0.diff(axis=1)  # erro da inclinação em cada hora
    rug = P0.diff(axis=1).diff(axis=1).abs()
    rug_real = O0.diff(axis=1).diff(axis=1).abs()
    sub_m = (O >= SUBIDA_FAIXA_CM[0]) & (O < SUBIDA_FAIXA_CM[1]) & (O.sub(c0, axis=0) >= SUBIDA_MIN_CM)

    linhas = []
    for h, g in A.groupby("h"):
        o, s, p = g.obs, g[col], g.cota_emissao
        e, ep, d = s - o, p - o, o - p
        sub = (o >= SUBIDA_FAIXA_CM[0]) & (o < SUBIDA_FAIXA_CM[1]) & (d >= SUBIDA_MIN_CM)
        ei, sm = err_incl[h], sub_m[h]
        r = {"h": h, "n": len(g),
             "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "R2": _r2(o, s),
             "R2_variacao": _r2(d, s - p), "KGE": _kge(o, s), "vies": e.mean(),
             "MAE_persist": ep.abs().mean(), "RMSE_persist": np.sqrt((ep ** 2).mean()),
             "ganho_MAE_%": (1 - e.abs().mean() / ep.abs().mean()) * 100,
             "n_subida": int(sub.sum()), "MAE_subida": e[sub].abs().mean(),
             "RMSE_subida": np.sqrt((e[sub] ** 2).mean()), "vies_subida": e[sub].mean(),
             "MAE_subida_persist": ep[sub].abs().mean(),
             f"MAE_cota>={LIMIAR_ALERTA_CM}": e[o >= LIMIAR_ALERTA_CM].abs().mean(),
             "erro_inclinacao_cm_h": ei.abs().mean(),
             "erro_inclinacao_subida_cm_h": ei[sm].abs().mean(),
             "rugosidade_cm_h2": rug[h].mean() if h > 1 else np.nan,
             "rugosidade_real_cm_h2": rug_real[h].mean() if h > 1 else np.nan}
        if "q90" in g and g.q90.notna().any():
            r["cobertura_q90_%"] = (o <= g.q90).mean() * 100
            r["cobertura_q90_subida_%"] = (o[sub] <= g.q90[sub]).mean() * 100
        linhas.append(r)
    return pd.DataFrame(linhas)


def tabela_faixas(A, col, horizontes=(6, 12, 24, 36)):
    """Erro por faixa da cota real, nos horizontes indicados."""
    linhas = []
    for h in horizontes:
        g = A[(A.h == h) & A.obs.notna()].copy()
        g["faixa"] = pd.cut(g.obs, FAIXAS_CM, right=False, labels=FAIXAS_NOMES)
        for f, gg in g.groupby("faixa", observed=True):
            e, ep = gg[col] - gg.obs, gg.cota_emissao - gg.obs
            linhas.append({"h": h, "faixa": f, "n": len(gg), "MAE": e.abs().mean(),
                           "RMSE": np.sqrt((e ** 2).mean()),
                           "RMSE_persist": np.sqrt((ep ** 2).mean()), "vies": e.mean()})
    return pd.DataFrame(linhas)


def alertas(A, cota, col):
    """
    Antecedência dos sinais em cada cheia e alarmes falsos.
    Sinais (sobre a trajetória de 36 h de cada emissão):
      Atenção (q90 >= 230), Alerta (q90 >= 259) e central >= 259.
    """
    A = A[A.obs.notna()]
    TH, AT = LIMIAR_ALERTA_CM, LIMIAR_ATENCAO_CM
    PC = A.pivot_table(index="emissao", columns="h", values=col)
    P90 = A.pivot_table(index="emissao", columns="h", values="q90")
    sinais = {f"Atenção (q90 ≥ {AT})": (P90 >= AT).any(axis=1),
              f"Alerta (q90 ≥ {TH})": (P90 >= TH).any(axis=1),
              f"central ≥ {TH}": (PC >= TH).any(axis=1)}
    al_c = sinais[f"central ≥ {TH}"]
    fut_max = pd.concat([cota.shift(-h) for h in HORIZONTES], axis=1).max(axis=1).reindex(PC.index)

    # Cruzamentos de 259 cm: a cota passa a >= 259 depois de 72 h abaixo.
    cruza = (cota >= TH) & (cota.shift(1) < TH) & (cota.shift(1).rolling(72).max() < TH)
    inicio = PC.index.min() + pd.Timedelta(hours=72)
    cheias = [t for t in cota.index[cruza] if t >= inicio]

    linhas = []
    for t in cheias:
        r = {"cheia": f"{t:%d/%m/%Y %Hh}"}
        for nome, al in sinais.items():          # 1ª emissão com sinal nas 72 h antes
            w = al[(al.index >= t - pd.Timedelta(hours=72)) & (al.index <= t)]
            w = w[w]
            r[nome + " antecedência h"] = (t - w.index[0]) / pd.Timedelta(hours=1) if len(w) else np.nan
        w = al_c[(al_c.index >= t - pd.Timedelta(hours=72)) & (al_c.index <= t)]
        w = w[w]
        if len(w):                               # hora do cruzamento prevista pela central
            e0 = w.index[0]
            hh = int(PC.loc[e0][PC.loc[e0] >= TH].index[0])
            prevista = e0 + pd.Timedelta(hours=hh)
            r["cruzamento previsto"] = f"{prevista:%d/%m %Hh}"
            r["erro hora cruzamento h"] = (prevista - t) / pd.Timedelta(hours=1)
        linhas.append(r)
    EV = pd.DataFrame(linhas)

    def falsos(al):
        """Episódio falso: cota real < 259 nas 48 h após o início; hora falsa: < 259 nas 36 h seguintes."""
        ts = al.index[al]
        if not len(ts):
            return 0, 0
        inicios = [ts[0]] + [ts[i] for i in range(1, len(ts)) if ts[i] - ts[i - 1] > pd.Timedelta(hours=24)]
        ep = sum(cota.loc[s:s + pd.Timedelta(hours=48)].max() < TH for s in inicios)
        return int(ep), int((al & (fut_max < TH)).sum())

    FA = pd.DataFrame([{"sinal": nome, "episodios_falsos": falsos(al)[0],
                        "horas_falsas": falsos(al)[1], "horas_com_sinal": int(al.sum())}
                       for nome, al in sinais.items()])
    return EV, FA


def metricas(caminhos, caminho_avaliacao, pasta, prefixo="dms"):
    """Grava 4 CSVs: por horizonte, por faixa, alertas por cheia e alarmes falsos."""
    os.makedirs(pasta, exist_ok=True)
    _, cota = montar_features(caminhos)
    A = pd.read_pickle(caminho_avaliacao)
    col = coluna_central(A)
    H = tabela_horizontes(A, col)
    F = tabela_faixas(A, col)
    EV, FA = alertas(A, cota, col)
    H.round(3).to_csv(os.path.join(pasta, f"{prefixo}_metricas_por_horizonte.csv"), index=False)
    F.round(2).to_csv(os.path.join(pasta, f"{prefixo}_metricas_por_faixa.csv"), index=False)
    EV.to_csv(os.path.join(pasta, f"{prefixo}_alertas_por_cheia.csv"), index=False)
    FA.to_csv(os.path.join(pasta, f"{prefixo}_alarmes_falsos.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(H[["h", "MAE", "RMSE", "R2_variacao", "MAE_persist", "MAE_subida", "vies_subida",
             "erro_inclinacao_subida_cm_h"]].round(2).to_string(index=False))
    print(EV.to_string(index=False))
    print(FA.to_string(index=False))
    print(f"Métricas salvas em {pasta}/")
    return H, F, EV, FA


# =============================================================================
# 8. PREVISÃO DA TRAJETÓRIA DAS PRÓXIMAS 36 H
# =============================================================================
def prever(caminhos, caminho_modelo, horizontes_exibir=None, csv=None):
    """Prevê a cota de Mauá (cm) para as 36 horas seguintes à última hora completa."""
    p = joblib.load(caminho_modelo)
    G, cota = montar_features(caminhos)
    G = G[p["features"]]
    t = G.index[G.notna().all(axis=1)][-1]       # última hora com todas as entradas
    x = G.loc[[t]]
    c0 = float(cota.loc[t])
    hs = p["horizontes"]

    if p.get("perda", "pinball") == "sobolev":
        central = c0 + prever_sobolev(p["sobolev"], x)[0]
        q90 = [c0 + p["q90"][h].predict(x)[0] for h in hs]
    else:
        central = [c0 + p["modelos"][h][0.5].predict(x)[0] for h in hs]
        q90 = [c0 + p["modelos"][h][0.9].predict(x)[0] for h in hs]
    traj = pd.DataFrame({"hora_prevista": [t + pd.Timedelta(hours=h) for h in hs],
                         "central_cm": central, "q90_cm": q90}, index=pd.Index(hs, name="h"))

    q90max = traj.q90_cm.max()
    nivel = ("ALERTA" if q90max >= p["limiar_alerta_cm"]
             else "ATENÇÃO" if q90max >= p["limiar_atencao_cm"] else "normal")
    print(f"Emissão: {t}  cota atual em Mauá: {c0:.1f} cm  nível: {nivel}  (perda: {p.get('perda', 'pinball')})")

    # A previsão só é confiável se a cota de entrada foi medida: avisa se foi imputada.
    for k in RIOS + ["maua"]:
        cab = pd.read_csv(caminhos[k], nrows=0).columns
        if "cota_imputada" in cab:
            imp = (pd.read_csv(caminhos[k], usecols=["data_hora", "cota_imputada"], parse_dates=["data_hora"])
                   .drop_duplicates("data_hora").set_index("data_hora").cota_imputada)
            if t in imp.index and float(imp.loc[t] or 0) > 0:
                print(f"  AVISO: a cota de {k} na hora da emissão é IMPUTADA"
                      + (" -> a previsão herda esse erro; não use para aviso." if k == "maua" else "."))
    for c in ("central_cm", "q90_cm"):
        acima = traj.index[traj[c] >= p["limiar_alerta_cm"]]
        print(f"  {c[:-3]} passa de {p['limiar_alerta_cm']} cm em: "
              + (f"{acima[0]} h" if len(acima) else "nenhuma das 36 h"))
    mostrar = traj if not horizontes_exibir else traj.loc[[h for h in horizontes_exibir if h in traj.index]]
    print(mostrar.round({"central_cm": 1, "q90_cm": 1}).to_string())
    if csv:
        traj.round({"central_cm": 2, "q90_cm": 2}).to_csv(csv)
        print(f"Trajetória salva em {csv}")
    return traj


# =============================================================================
# 9. PIPELINE COMPLETO
# =============================================================================
def pipeline(caminhos, pasta, ate=None, anos=(2023, 2024, 2025, 2026), n_jobs=2):
    """
    Roda as etapas em ordem e grava tudo na pasta indicada:
      1. checar_entradas  -> para se faltar coluna
      2. avaliar          -> walk-forward (avaliacao_dms.pkl)
      3. metricas         -> 4 CSVs de métricas e alertas
      4. treinar          -> modelo final (.joblib), com dados até 'ate' se informado
      5. prever           -> trajetória das próximas 36 h (previsao_36h.csv)
    """
    os.makedirs(pasta, exist_ok=True)
    t0 = time.time()
    print("== 1/5 Checagem das entradas")
    ok, _, resumo = checar_entradas(caminhos)
    resumo.to_csv(os.path.join(pasta, "checagem_entradas.csv"), index=False)
    if not ok:
        raise SystemExit("Pipeline interrompido: faltam colunas nos CSVs.")
    print("== 2/5 Validação walk-forward", list(anos))
    aval = os.path.join(pasta, "avaliacao_dms.pkl")
    avaliar(caminhos, list(anos), aval, n_jobs=n_jobs)
    print("== 3/5 Métricas e alertas")
    metricas(caminhos, aval, pasta)
    print("== 4/5 Treino final" + (f" (dados até {pd.Timestamp(ate) - pd.Timedelta(hours=1)})" if ate else ""))
    nome = "modelo_dms_36h.joblib" if ate is None else f"modelo_dms_36h_ate_{pd.Timestamp(ate) - pd.Timedelta(days=1):%Y-%m-%d}.joblib"
    modelo = os.path.join(pasta, nome)
    treinar(caminhos, modelo, n_jobs=n_jobs, ate=ate)
    print("== 5/5 Previsão das próximas 36 h")
    prever(caminhos, modelo, [h for h in (6, 12, 24, 36) if h in HORIZONTES],
           csv=os.path.join(pasta, "previsao_36h.csv"))
    print(f"Pipeline concluído em {time.time() - t0:.0f} s; arquivos em {pasta}/")


# =============================================================================
# 10. LINHA DE COMANDO
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["checar", "treinar", "avaliar", "metricas", "prever", "pipeline"])
    for k in RIOS + ["maua"]:
        ap.add_argument(f"--{k}", required=True, help=f"CSV horário da estação {k}")
    ap.add_argument("--perda", choices=["pinball", "sobolev"], default="pinball",
                    help="perda da previsão central (treinar, avaliar)")
    ap.add_argument("--lambda_sobolev", type=float, default=LAMBDA_SOBOLEV,
                    help="peso do termo de inclinação da perda de Sobolev")
    ap.add_argument("--q90_de", default=None,
                    help="treinar: .joblib pinball de onde copiar os q90; avaliar: .pkl de avaliação pinball")
    ap.add_argument("--saida", default=None, help="arquivo de saída (treinar: .joblib; avaliar: .pkl)")
    ap.add_argument("--modelo", default="modelo_dms_36h.joblib", help="modelo treinado (prever)")
    ap.add_argument("--avaliacao", default="avaliacao_dms.pkl", help="saída do avaliar (metricas)")
    ap.add_argument("--pasta", default="resultados", help="pasta dos CSVs de métricas (metricas)")
    ap.add_argument("--prefixo", default="dms", help="início do nome dos CSVs de métricas")
    ap.add_argument("--anos", type=int, nargs="+", default=[2023, 2024, 2025, 2026],
                    help="anos de teste do walk-forward (avaliar)")
    ap.add_argument("--horizontes", type=int, nargs="+", default=None,
                    help="horizontes a exibir na previsão, ex.: 6 12 24 36 (prever)")
    ap.add_argument("--csv", default=None, help="salva a trajetória de 36 h neste CSV (prever)")
    ap.add_argument("--ate", default=None,
                    help="treinar: só usa cotas-alvo anteriores a esta data, ex.: 2026-10-18")
    ap.add_argument("--n_jobs", type=int, default=2, help="núcleos usados pelo LightGBM")
    ap.add_argument("--teste_rapido", action="store_true",
                    help="só para testar o fluxo: 3 horizontes (1, 6, 12 h), 10 árvores, último ano")
    a = ap.parse_args()

    caminhos = {k: getattr(a, k) for k in RIOS + ["maua"]}
    if a.teste_rapido:                            # versão mínima, para conferir que tudo roda
        HORIZONTES[:] = [1, 6, 12]
        PARAMS_LGBM["n_estimators"] = 10
        a.anos = a.anos[-1:]
        print("TESTE RÁPIDO: 3 horizontes, 10 árvores, ano", a.anos, "- os resultados não valem como modelo.")
    if a.acao == "checar":
        checar_entradas(caminhos)
    elif a.acao == "pipeline":
        pipeline(caminhos, a.pasta, a.ate, a.anos, a.n_jobs)
    elif a.acao == "treinar":
        padrao = "modelo_dms_36h.joblib" if a.perda == "pinball" else "modelo_dms_36h_sobolev.joblib"
        treinar(caminhos, a.saida or padrao, a.perda, a.lambda_sobolev, a.q90_de, a.n_jobs, a.ate)
    elif a.acao == "avaliar":
        avaliar(caminhos, a.anos, a.saida or f"avaliacao_{a.perda}.pkl", a.perda,
                a.lambda_sobolev, a.q90_de, a.n_jobs)
    elif a.acao == "metricas":
        metricas(caminhos, a.avaliacao, a.pasta, a.prefixo)
    else:
        prever(caminhos, a.modelo, a.horizontes, a.csv)


if __name__ == "__main__":
    main()
