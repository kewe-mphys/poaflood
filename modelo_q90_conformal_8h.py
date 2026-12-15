#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 PREVISÃO DA COTA DO GUAÍBA EM MAUÁ (PORTO ALEGRE) — 8 HORAS À FRENTE
===============================================================================

O QUE ESTE SCRIPT FAZ
---------------------
A cada hora, prevê a cota (nível) do Guaíba na estação de Mauá para daqui a
8 horas, usando dados de quatro estações: Jacuí, Sinos, Taquari e o próprio Mauá.

Ele entrega dois valores:
  1. COTA PREVISTA (q50): o valor mais provável da cota em t + 8 h.
  2. LIMITE SUPERIOR (q90_conf): um valor alto plausível, que a cota real só
     deve ultrapassar em cerca de 5 % dos casos. É ele que dispara os alertas.

E classifica a situação em três níveis:
  - normal   : limite superior < 230 cm
  - ATENÇÃO  : limite superior >= 230 cm
  - ALERTA   : limite superior >= 259 cm

COMO O MODELO FUNCIONA (RESUMO)
-------------------------------
  a) LightGBM quantílico: um modelo de árvores de decisão (gradient boosting)
     treinado com a "perda pinball", que o faz prever um QUANTIL em vez da
     média. Treinamos dois:
       - q50 (mediana)          -> cota prevista
       - q90 (percentil 90)     -> base do limite superior
     Os dois preveem a VARIAÇÃO da cota em 8 h (quanto vai subir ou descer);
     a cota prevista é a cota atual + essa variação.

  b) Conformal prediction "Mondrian" (margem por situação):
     O q90 sozinho fica baixo demais nas cheias em subida. Para corrigir,
     medimos quanto a cota real passou do q90 em anos que o modelo NÃO viu,
     separadamente para cada situação do rio (nível baixo/médio/alto x
     subindo/estável), e somamos essa margem ao q90. A margem é escolhida para
     que a cota real fique abaixo do limite em 95 % das horas de cada situação.

COMO USAR
---------
  # 1) Treinar (validação + calibração da margem + modelo final). ~3 minutos.
  python modelo_q90_conformal_8h.py treinar \
      --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
      --saida modelo_maua_8h.joblib

  # 2) Prever a partir das últimas horas disponíveis nos arquivos.
  python modelo_q90_conformal_8h.py prever \
      --jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv \
      --modelo modelo_maua_8h.joblib --horas 1

REQUISITOS DOS DADOS
--------------------
  - Quatro CSVs com a coluna "data_hora" em base horária, cobrindo as mesmas horas.
  - As colunas listadas em FEAT_RIO, CHUVA_RIO e FEAT_MAUA (abaixo).
  - Para prever, pelo menos as últimas 72 h (janela da chuva acumulada).
===============================================================================
"""

# --- Bibliotecas -------------------------------------------------------------
import argparse   # leitura dos argumentos da linha de comando
import json       # impressão legível de dicionários (margens, métricas)
import sys        # encerrar o programa com mensagem de erro

import joblib            # salvar/carregar o pacote do modelo em disco
import lightgbm as lgb   # modelo de gradient boosting (com perda quantílica)
import numpy as np       # cálculos numéricos
import pandas as pd      # tabelas e séries temporais


# =============================================================================
# 1. CONFIGURAÇÃO
#    Todos os parâmetros ajustáveis ficam aqui. Ao mudar qualquer um deles,
#    é preciso treinar o modelo de novo.
# =============================================================================

HORIZONTE_H = 8              # quantas horas à frente o modelo prevê
ALVO_COBERTURA = 0.95        # fração das horas em que a cota real deve ficar
                             # abaixo do limite superior (95 %)
LIMIAR_ATENCAO_CM = 230      # limite superior >= isto  -> nível ATENÇÃO
LIMIAR_ALERTA_CM = 259       # limite superior >= isto  -> nível ALERTA
MIN_AMOSTRAS_REGIME = 200    # se uma situação do rio tiver menos horas que isto
                             # na calibração, usa-se a margem global (de todas)
FOLGA_ANOS_H = 72            # na validação, horas excluídas antes e depois do
                             # ano de teste, para não vazar informação (as
                             # tendências e somas usam até 72 h de histórico)

# Hiperparâmetros do LightGBM (iguais para q50 e q90; só muda o quantil "alpha").
PARAMS_LGBM = dict(
    objective="quantile",    # perda pinball -> o modelo prevê um quantil
    n_estimators=500,        # número de árvores
    learning_rate=0.05,      # peso de cada árvore nova (menor = mais cauteloso)
    num_leaves=31,           # complexidade máxima de cada árvore
    min_child_samples=50,    # mínimo de horas em cada folha (evita sobreajuste)
    subsample=0.8,           # cada árvore vê 80 % das linhas, sorteadas...
    subsample_freq=1,        # ...a cada iteração
    colsample_bytree=0.8,    # cada árvore vê 80 % das features, sorteadas
    random_state=0,          # semente fixa -> resultados reproduzíveis
    verbose=-1,              # sem mensagens do LightGBM
)

# --- Colunas usadas de cada arquivo -----------------------------------------
RIOS = ["jacui", "sinos", "taquari"]   # estações a montante do Guaíba

# Colunas lidas de cada um dos três rios (ganham o prefixo "<rio>__").
FEAT_RIO = [
    "cota_cm", "vazao_m3s",
    "clima_pressao_nm_hpa",
    "clima_vento_vel_kmh", "clima_vento_dir_graus", "clima_vento_rajada_kmh",
    "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm",
]

# Chuva média de cada bacia (cada rio tem a sua coluna; entram sem prefixo).
CHUVA_RIO = {
    "sinos": "chuva_bacia_sinos_mm",
    "jacui": "chuva_bacia_jacui_mm",
    "taquari": "chuva_bacia_taquari_mm",
}

# Colunas lidas do arquivo de Mauá (ganham o prefixo "maua__").
FEAT_MAUA = [
    "cota_cm",
    "ana_chuva_acumulada_mm",            # contador acumulado; vira incremento horário
    "clima_precip_mm", "clima_pressao_nm_hpa",
    "clima_vento_vel_kmh", "clima_vento_dir_graus", "clima_vento_rajada_kmh",
    "clima_umid_solo_0_7cm", "clima_umid_solo_7_28cm",
    "guaiba_loc3_vento_vel_10m_kmh", "guaiba_loc3_vento_u_10m_kmh", "guaiba_loc3_vento_v_10m_kmh",
    "guaiba_loc4_vento_vel_10m_kmh", "guaiba_loc4_vento_u_10m_kmh", "guaiba_loc4_vento_v_10m_kmh",
    "chuva_bacia_guaiba_mm", "chuva_bacia_gravatai_mm", "chuva_bacia_cai_mm",
]

# Colunas das quais calculamos TENDÊNCIA (quanto variaram nas últimas L horas).
TENDENCIA_COLS = [
    "maua__cota_cm", "jacui__cota_cm", "sinos__cota_cm", "taquari__cota_cm",
    "jacui__vazao_m3s", "sinos__vazao_m3s", "taquari__vazao_m3s",
]
TENDENCIA_LAGS = [1, 3, 6, 12, 24]    # horas

# Colunas de chuva das quais calculamos a SOMA nas últimas W horas.
CHUVA_ACUM_COLS = [
    "chuva_bacia_jacui_mm", "chuva_bacia_sinos_mm", "chuva_bacia_taquari_mm",
    "maua__chuva_bacia_guaiba_mm", "maua__chuva_bacia_cai_mm", "maua__chuva_bacia_gravatai_mm",
]
CHUVA_ACUM_JANELAS = [6, 24, 72]      # horas


# =============================================================================
# 2. LEITURA DOS DADOS E CRIAÇÃO DAS FEATURES
# =============================================================================

def ler(caminho):
    """Lê um CSV horário e usa a coluna data_hora como índice, em ordem."""
    df = pd.read_csv(caminho, parse_dates=["data_hora"], low_memory=False)
    return df.set_index("data_hora").sort_index()


def montar_features(caminhos):
    """
    Lê os quatro CSVs e monta a tabela de entradas do modelo.

    Devolve:
      G    : DataFrame com 102 features, uma linha por hora.
      cota : Série com a cota de Mauá (cm), uma linha por hora.
    """
    # --- Leitura -------------------------------------------------------------
    rios = {k: ler(caminhos[k]) for k in RIOS}
    maua = ler(caminhos["maua"])

    # --- Variáveis dos três rios ---------------------------------------------
    # Ex.: "cota_cm" do Jacuí vira "jacui__cota_cm".
    partes = [rios[k][FEAT_RIO].add_prefix(f"{k}__") for k in RIOS]
    # Chuva de cada bacia (uma coluna por rio).
    chuva = pd.concat([rios[k][CHUVA_RIO[k]] for k in ["sinos", "jacui", "taquari"]], axis=1)
    # Junta tudo lado a lado, alinhando pela data/hora.
    X = pd.concat(partes, axis=1).join(chuva)

    # --- Variáveis de Mauá ---------------------------------------------------
    M = maua[FEAT_MAUA].copy()
    # "ana_chuva_acumulada_mm" é um contador que só cresce e às vezes zera.
    # O valor bruto não ajuda (parece uma tendência no tempo); usamos quanto
    # ele aumentou em cada hora. Quedas (reinícios) e falhas viram 0.
    inc = M["ana_chuva_acumulada_mm"].diff()
    M["ana_chuva_acumulada_mm"] = inc.where(inc >= 0, 0).fillna(0)
    G = X.join(M.add_prefix("maua__"))

    # --- Direção do vento em seno e cosseno ------------------------------------
    # Graus são circulares (359° fica ao lado de 1°), o que um modelo não sabe.
    # Seno e cosseno representam a direção sem esse "salto".
    for c in [c for c in G.columns if c.endswith("vento_dir_graus")]:
        r = np.deg2rad(G[c])
        G[c + "_sin"] = np.sin(r)
        G[c + "_cos"] = np.cos(r)
        G = G.drop(columns=c)

    # --- Tendências ------------------------------------------------------------
    # Ex.: "maua__cota_cm_d6" = cota de agora − cota de 6 h atrás.
    # Diz ao modelo se o rio está subindo ou descendo, e com que velocidade.
    for c in TENDENCIA_COLS:
        for L in TENDENCIA_LAGS:
            G[f"{c}_d{L}"] = G[c] - G[c].shift(L)

    # --- Chuva acumulada -------------------------------------------------------
    # Ex.: "chuva_bacia_jacui_mm_acc24" = chuva somada nas últimas 24 h.
    # min_periods=1: nas primeiras horas da série soma o que houver.
    for c in CHUVA_ACUM_COLS:
        for W in CHUVA_ACUM_JANELAS:
            G[f"{c}_acc{W}"] = G[c].rolling(W, min_periods=1).sum()

    return G, maua["cota_cm"]


def regime(cota_emissao, sobe6):
    """
    Classifica a situação do rio no momento da previsão.

    Nível pela cota atual:  baixo (< 150 cm) | medio (150–200) | alto (>= 200)
    Tendência pela variação nas últimas 6 h:  subindo (>= 5 cm) | estavel

    Devolve rótulos como "alto_subindo". Cada situação tem a sua margem conformal.
    """
    nivel = np.where(cota_emissao >= 200, "alto",
                     np.where(cota_emissao >= 150, "medio", "baixo"))
    tend = np.where(sobe6 >= 5, "subindo", "estavel")
    return (pd.Series(nivel, index=cota_emissao.index) + "_"
            + pd.Series(tend, index=cota_emissao.index))


def quantil_conformal(residuos, alvo):
    """
    Margem conformal: o valor de resíduo (cota real − q90) que só é superado
    numa fração (1 − alvo) dos casos.

    Usa a correção de amostra finita do método conformal: em vez do quantil
    "alvo" puro, usa ceil((n + 1) * alvo) / n, um pouco mais conservador.
    """
    n = len(residuos)
    return float(np.quantile(residuos, min(1.0, np.ceil((n + 1) * alvo) / n)))


def novo_modelo(alpha):
    """Cria um LightGBM que prevê o quantil 'alpha' (0.5 = mediana, 0.9 = percentil 90)."""
    return lgb.LGBMRegressor(alpha=alpha, **PARAMS_LGBM)


# =============================================================================
# 3. TREINO
#    Etapa 1: validação deixando um ano de fora  -> erros fora da amostra
#    Etapa 2: margens conformais por situação     -> a partir desses erros
#    Etapa 3: métricas da validação               -> para conferência
#    Etapa 4: modelos finais com todos os dados   -> salvos no pacote
# =============================================================================

def treinar(caminhos, saida):
    G, cota = montar_features(caminhos)
    H = HORIZONTE_H

    # --- Alvo ------------------------------------------------------------------
    y = cota.shift(-H)                        # cota observada H horas depois
    dy = y - cota                             # o que o modelo aprende: a variação
    alvo_t = G.index + pd.Timedelta(hours=H)  # hora a que cada previsão se refere
    ok = y.notna() & G.notna().all(axis=1)    # linhas completas (com alvo e entradas)
    sobe6 = cota - cota.shift(6)              # variação em 6 h (para a situação do rio)

    # --- Etapa 1: validação deixando um ano de fora ------------------------------
    # Para cada ano: treina sem ele e prevê ele. Assim todo erro medido é de
    # dados que o modelo não viu, como acontecerá em operação.
    # Só anos com >= 300 dias de dados viram ano de teste (o 1º ano, parcial,
    # só entra no treino).
    anos = sorted(set(G.index[ok].year))
    anos = [a for a in anos if (G.index[ok].year == a).sum() >= 24 * 300]
    oof = []   # "out-of-fold": previsões feitas fora do treino
    for ano in anos:
        a, b = pd.Timestamp(f"{ano}-01-01"), pd.Timestamp(f"{ano + 1}-01-01")
        folga = pd.Timedelta(hours=FOLGA_ANOS_H)
        te = ok & (G.index >= a) & (G.index < b)   # horas do ano de teste
        # Treino = todo o resto, menos uma folga de 72 h em volta do ano de teste,
        # considerando tanto a hora da emissão quanto a hora prevista.
        tr = ok & ~(((G.index >= a - folga) & (G.index < b + folga)) |
                    ((alvo_t >= a - folga) & (alvo_t < b + folga)))
        if te.sum() == 0 or tr.sum() == 0:
            continue
        cur = cota[te]
        df = pd.DataFrame({"ano": ano, "cota_emissao": cur, "obs": y[te], "sobe6": sobe6[te]})
        for q in (0.5, 0.9):
            m = novo_modelo(q).fit(G[tr], dy[tr])
            df[f"q{int(q * 100)}"] = cur + m.predict(G[te])   # cota atual + variação prevista
        oof.append(df)
        print(f"  validação: ano {ano} concluído", flush=True)
    oof = pd.concat(oof)
    oof["regime"] = regime(oof.cota_emissao, oof.sobe6)
    # Resíduo positivo = a cota real passou do q90 (o q90 ficou baixo demais).
    oof["residuo"] = oof.obs - oof.q90

    # --- Etapa 2: margens conformais por situação (Mondrian) ----------------------
    # Estas são as margens usadas em OPERAÇÃO: calculadas com os erros de
    # todos os anos de validação.
    margem_global = quantil_conformal(oof.residuo.values, ALVO_COBERTURA)
    margens = {}
    for r, g in oof.groupby("regime"):
        margens[r] = (quantil_conformal(g.residuo.values, ALVO_COBERTURA)
                      if len(g) >= MIN_AMOSTRAS_REGIME else margem_global)

    # --- Etapa 3: métricas honestas da validação ---------------------------------
    # Para medir a cobertura sem trapaça, a margem aplicada a cada ano é
    # calculada só com os erros dos OUTROS anos.
    oof["q90_conf"] = np.nan
    for ano in oof.ano.unique():
        cal = oof[oof.ano != ano]                       # anos de calibração
        mg = quantil_conformal(cal.residuo.values, ALVO_COBERTURA)
        for r, g in oof[oof.ano == ano].groupby("regime"):
            cg = cal[cal.regime == r]
            mr = (quantil_conformal(cg.residuo.values, ALVO_COBERTURA)
                  if len(cg) >= MIN_AMOSTRAS_REGIME else mg)
            oof.loc[g.index, "q90_conf"] = g.q90 + mr

    e = oof.q50 - oof.obs                 # erro da cota prevista
    alto = oof.obs >= LIMIAR_ALERTA_CM    # horas com cota real acima do limiar de alerta
    metricas = {
        "MAE_q50_cm": round(float(e.abs().mean()), 2),                        # erro médio absoluto
        "RMSE_q50_cm": round(float(np.sqrt((e ** 2).mean())), 2),             # raiz do erro quadrático médio
        "R2_q50": round(float(1 - (e ** 2).sum()                              # coeficiente de determinação
                              / ((oof.obs - oof.obs.mean()) ** 2).sum()), 4),
        "MAPE_q50_%": round(float((e.abs() / oof.obs).mean() * 100), 2),      # erro percentual médio
        "MAE_q50_cota>=259_cm": round(float(e[alto].abs().mean()), 2),        # erro médio nas cheias
        "cobertura_q90_conf_%": round(float((oof.obs <= oof.q90_conf).mean() * 100), 1),
        "cobertura_q90_conf_cota>=259_%": round(float((oof.obs[alto] <= oof.q90_conf[alto]).mean() * 100), 1),
    }

    # --- Etapa 4: modelos finais com todos os dados ------------------------------
    finais = {q: novo_modelo(q).fit(G[ok], dy[ok]) for q in (0.5, 0.9)}

    # Tudo o que a previsão precisa vai num único arquivo.
    pacote = {
        "modelo_q50": finais[0.5],
        "modelo_q90": finais[0.9],
        "margens_regime_cm": margens,          # margem de cada situação do rio
        "margem_global_cm": margem_global,     # usada se surgir uma situação sem margem
        "features": list(G.columns),           # ordem exata das colunas de entrada
        "horizonte_h": H,
        "alvo_cobertura": ALVO_COBERTURA,
        "limiar_atencao_cm": LIMIAR_ATENCAO_CM,
        "limiar_alerta_cm": LIMIAR_ALERTA_CM,
        "treinado_ate": str(G.index[ok].max()),
        "metricas_validacao": metricas,
        "versoes": {"lightgbm": lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    joblib.dump(pacote, saida)
    # As previsões da validação vão para um CSV ao lado, para análise.
    oof.to_csv(saida.rsplit(".", 1)[0] + "_validacao.csv")

    print("Margens por regime (cm):",
          json.dumps({k: round(v, 2) for k, v in margens.items()}, ensure_ascii=False))
    print("Métricas da validação:", json.dumps(metricas, ensure_ascii=False))
    print(f"Modelo salvo em {saida}")


# =============================================================================
# 4. PREVISÃO
# =============================================================================

def prever(caminhos, caminho_modelo, n_horas=1):
    """
    Prevê a cota de Mauá H horas à frente para as últimas 'n_horas' horas que
    tenham todas as entradas disponíveis, e classifica o nível de alerta.
    """
    p = joblib.load(caminho_modelo)
    G, cota = montar_features(caminhos)
    G = G[p["features"]]                  # mesmas colunas, na mesma ordem do treino
    sobe6 = cota - cota.shift(6)

    # Últimas horas com todas as features preenchidas.
    ult = G.index[G.notna().all(axis=1)][-n_horas:]
    if len(ult) == 0:
        sys.exit("Nenhuma hora com todas as features disponíveis.")

    cur = cota[ult]                                        # cota atual
    q50 = cur + p["modelo_q50"].predict(G.loc[ult])        # cota prevista
    q90 = cur + p["modelo_q90"].predict(G.loc[ult])        # limite superior bruto

    # Soma a margem conformal da situação atual do rio.
    reg = regime(cur, sobe6[ult])
    margem = reg.map(p["margens_regime_cm"]).fillna(p["margem_global_cm"])
    q90c = q90 + margem                                    # limite superior calibrado

    # Nível de alerta, a partir do limite superior calibrado.
    nivel = np.where(q90c >= p["limiar_alerta_cm"], "ALERTA",
                     np.where(q90c >= p["limiar_atencao_cm"], "ATENÇÃO", "normal"))

    out = pd.DataFrame({
        "emissao": ult,                                              # hora em que a previsão é feita
        "hora_prevista": ult + pd.Timedelta(hours=p["horizonte_h"]),  # hora a que ela se refere
        "cota_atual_cm": cur.values.round(1),
        "cota_prevista_q50_cm": q50.values.round(1),
        "limite_superior_q90_conf_cm": q90c.values.round(1),
        "regime": reg.values,
        "nivel": nivel,
    })
    print(out.to_string(index=False))
    return out


# =============================================================================
# 5. LINHA DE COMANDO
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acao", choices=["treinar", "prever"], help="o que fazer")
    for k in RIOS + ["maua"]:
        ap.add_argument(f"--{k}", required=True, help=f"CSV horário da estação {k}")
    ap.add_argument("--saida", default="modelo_maua_8h.joblib",
                    help="onde salvar o modelo treinado (treinar)")
    ap.add_argument("--modelo", default="modelo_maua_8h.joblib",
                    help="modelo treinado a usar (prever)")
    ap.add_argument("--horas", type=int, default=1,
                    help="quantas das últimas horas prever (prever)")
    a = ap.parse_args()

    caminhos = {k: getattr(a, k) for k in RIOS + ["maua"]}
    if a.acao == "treinar":
        treinar(caminhos, a.saida)
    else:
        prever(caminhos, a.modelo, a.horas)


if __name__ == "__main__":
    main()
