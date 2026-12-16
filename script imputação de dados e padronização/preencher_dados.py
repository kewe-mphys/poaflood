"""
Preenche dados faltantes de cota, vazão e chuva das estações da ANA.

Regras:
  - Buraco CURTO (até LIMITE_CURTO_H horas): interpolação linear no tempo.
  - Buraco LONGO (mais que isso), nesta ordem de preferência:
      1. curva-chave: se só uma das duas (cota ou vazão) falta, calcula pela outra
      2. estação espelho: Mauá preenchido pelo Gasômetro (mesma água, régua diferente)
      3. modelo com Open-Meteo: LightGBM treinado com chuva das bacias, umidade
         do solo, vazão GloFAS (Flood API) e cota das estações vizinhas;
         a previsão é "ancorada" nos valores medidos antes e depois do buraco.
  - Chuva: buraco preenchido com a chuva do Open-Meteo do ponto mais próximo,
    corrigida pelo fator médio pluviômetro / Open-Meteo.

Colunas de saída, para cada variável (cota, vazao, chuva):
  <var>            valor final (medido onde havia medição, imputado no resto)
  <var>_medido     só o valor medido original (NaN onde foi imputado)
  <var>_imputado   1 = valor imputado, 0 = valor medido
  <var>_origem     medido | interpolado | curva_chave | espelho | modelo_openmeteo | openmeteo
  algum_imputado   1 se cota, vazão ou chuva daquela hora foi imputada
Use essas colunas para NÃO avaliar o modelo de previsão de enchente em dado inventado,
por exemplo: df[df.cota_imputado == 0].

Dependências:
    pip install pandas numpy scipy lightgbm

Estrutura esperada (ajuste os caminhos abaixo se for diferente):
    ./resultado_final_jacui.csv, ./resultado_final_maua.csv, ...
    ./dados_clima_horario/            (pasta do zip, com os .csv.gz)
    ./vazao_glofas/vazao_glofas_todas.csv
Saída:
    ./dados_preenchidos/preenchido_<estacao>.csv
    ./dados_preenchidos/relatorio.csv
"""

import glob
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# ==========================================================================
# CONFIGURAÇÃO
# ==========================================================================
PASTA_ANA = "."
PASTA_CLIMA = "dados_clima_horario"
ARQ_GLOFAS = os.path.join("vazao_glofas", "vazao_glofas_todas.csv")
PASTA_SAIDA = "dados_preenchidos"

LIMITE_CURTO_H = 6          # buracos de até 6 h são interpolados
VALIDAR = True              # simula buracos longos para medir o erro do modelo
BLOCO_VALIDACAO_DIAS = 14   # tamanho dos buracos simulados na validação

# O horário da ANA está em hora de Brasília? Se estiver em UTC, troque para "utc".
FUSO_ANA = "brasilia"

# estação -> (sufixo do arquivo, ponto de chuva do Open-Meteo, bacia)
ESTACOES = {
    "jacui":     ("jacui",     "jacui_rio_pardo",     "jacui"),
    "taquari":   ("taquari-2", "taquari_mucum",       "taquari"),
    "sinos":     ("sinos2",    "sinos_sao_leopoldo",  "sinos"),
    "maua":      ("maua",      "guaiba_porto_alegre", "guaiba"),
    "gasometro": ("gasometro", "guaiba_porto_alegre", "guaiba"),
}

# estação a preencher -> estação espelho (só para cota)
ESPELHOS = {"maua": "gasometro"}

# pontos de umidade do solo usados como entrada do modelo
PONTOS_SOLO = ["jacui_cachoeira_do_sul", "taquari_lajeado", "sinos_sao_leopoldo",
               "cai_sao_sebastiao_do_cai"]

# colunas GloFAS com vazão média abaixo disso são descartadas (ponto caiu num arroio)
GLOFAS_MEDIA_MINIMA = 10.0

VARS = {"cota": "Cota_Adotada", "vazao": "Vazao_Adotada", "chuva": "Chuva_Adotada"}


# ==========================================================================
# LEITURA
# ==========================================================================
def ler_estacao(sufixo):
    arqs = glob.glob(os.path.join(PASTA_ANA, f"*resultado_final_{sufixo}.csv"))
    if not arqs:
        raise FileNotFoundError(f"não achei resultado_final_{sufixo}.csv em {PASTA_ANA}")
    df = pd.read_csv(arqs[0], low_memory=False)
    t = pd.to_datetime(df["Data_Hora_Medicao"].astype(str).str.replace(r"\.0$", "", regex=True))
    df = df.set_index(t).sort_index()
    for c in VARS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    h = pd.DataFrame({
        "cota": df[VARS["cota"]].resample("h").mean(),
        "vazao": df[VARS["vazao"]].resample("h").mean(),
    })
    # chuva: soma por hora, mas NaN se não houve nenhuma leitura naquela hora
    n = df[VARS["chuva"]].resample("h").count()
    h["chuva"] = df[VARS["chuva"]].resample("h").sum().where(n > 0)
    if FUSO_ANA == "utc":
        h.index = h.index - pd.Timedelta(hours=3)
    return h


def ler_clima():
    col_t = "data_hora_brasilia"
    chuva_bacia = pd.read_csv(os.path.join(PASTA_CLIMA, "chuva_por_bacia_horaria.csv.gz"),
                              parse_dates=[col_t]).set_index(col_t).drop(columns="data_hora_utc")
    pontos = {}
    for f in glob.glob(os.path.join(PASTA_CLIMA, "*_*.csv.gz")):
        nome = os.path.basename(f).replace(".csv.gz", "")
        if nome == "chuva_por_bacia_horaria":
            continue
        pontos[nome] = pd.read_csv(f, parse_dates=[col_t]).set_index(col_t)
    return chuva_bacia, pontos


def ler_glofas():
    if not os.path.exists(ARQ_GLOFAS):
        print(f"AVISO: {ARQ_GLOFAS} não encontrado, o modelo vai rodar sem vazão GloFAS")
        return pd.DataFrame()
    g = pd.read_csv(ARQ_GLOFAS, parse_dates=["data"]).set_index("data")
    ruins = [c for c in g if g[c].mean() < GLOFAS_MEDIA_MINIMA]
    if ruins:
        print(f"GloFAS: descartando pontos com vazão média < {GLOFAS_MEDIA_MINIMA} m³/s: {ruins}")
    return g.drop(columns=ruins)


# ==========================================================================
# BURACOS
# ==========================================================================
def tamanho_buracos(s):
    """Para cada hora faltante, devolve o tamanho (em horas) do buraco ao qual pertence."""
    m = s.isna()
    grupo = (m != m.shift()).cumsum()
    tam = m.groupby(grupo).transform("sum")
    return tam.where(m, 0)


def interpolar_curtos(s, origem):
    tam = tamanho_buracos(s)
    curto = (tam > 0) & (tam <= LIMITE_CURTO_H)
    interp = s.interpolate(method="time", limit_area="inside")
    novo = s.copy()
    novo[curto] = interp[curto]
    origem[curto & novo.notna()] = "interpolado"
    return novo


# ==========================================================================
# CURVA-CHAVE
# ==========================================================================
def _curva(h, a, h0, b):
    return a * np.clip(h - h0, 1e-6, None) ** b


def aplicar_curva_chave(d, rel):
    """Ajusta uma curva por ano. Só usa os anos em que o erro mediano é < 5%."""
    ambos = d[["cota", "vazao"]].dropna()
    if len(ambos) < 1000:
        return
    usados = 0
    for ano, g in ambos.groupby(ambos.index.year):
        if len(g) < 500:
            continue
        try:
            p, _ = curve_fit(_curva, g.cota, g.vazao,
                             p0=[0.01, g.cota.min() - 100, 1.8], maxfev=20000)
        except Exception:
            continue
        erro = ((g.vazao - _curva(g.cota, *p)).abs() / g.vazao.clip(lower=1)).median()
        if erro > 0.05 or p[2] <= 0:
            continue
        noano = d.index.year == ano
        # vazão a partir da cota
        m = noano & d.vazao.isna() & d.cota.notna()
        d.loc[m, "vazao"] = _curva(d.loc[m, "cota"], *p)
        d.loc[m, "vazao_origem"] = "curva_chave"
        # cota a partir da vazão (curva invertida)
        m2 = noano & d.cota.isna() & d.vazao.notna() & (d.vazao_origem == "medido")
        d.loc[m2, "cota"] = p[1] + (d.loc[m2, "vazao"] / p[0]) ** (1 / p[2])
        d.loc[m2, "cota_origem"] = "curva_chave"
        usados += int(m.sum() + m2.sum())
    rel["curva_chave_horas"] = usados


# ==========================================================================
# ESPELHO (Mauá <- Gasômetro)
# ==========================================================================
def aplicar_espelho(d, d_esp, rel):
    j = pd.concat([d.cota[d.cota_origem == "medido"], d_esp.cota], axis=1,
                  keys=["alvo", "esp"]).dropna()
    if len(j) < 200:
        rel["espelho"] = "sobreposição insuficiente"
        return
    a, b = np.polyfit(j.esp, j.alvo, 1)
    res = (j.alvo - (a * j.esp + b)).abs()
    est = a * d_esp.cota.reindex(d.index) + b
    m = d.cota.isna() & est.notna()
    d.loc[m, "cota"] = est[m]
    d.loc[m, "cota_origem"] = "espelho"
    rel["espelho_horas"] = int(m.sum())
    rel["espelho_erro_medio_cm"] = round(res.mean(), 1)
    rel["espelho_cota_max_calibrada"] = round(j.alvo.max(), 0)


# ==========================================================================
# MODELO COM OPEN-METEO
# ==========================================================================
def montar_features(indice, chuva_bacia, pontos, glofas, estacoes_brutas, alvo):
    X = pd.DataFrame(index=indice)
    cb = chuva_bacia.reindex(indice)
    for c in cb:
        for w in [24, 72, 168, 360, 720]:
            X[f"{c}_{w}h"] = cb[c].rolling(w, min_periods=1).sum()
        X[f"{c}_3a10d"] = cb[c].shift(72).rolling(168, min_periods=1).sum()
    for p in PONTOS_SOLO:
        if p in pontos:
            s = pontos[p].reindex(indice)
            X[f"{p}_solo28"] = s["soil_moisture_28_to_100cm"]
            X[f"{p}_solo7"] = s["soil_moisture_7_to_28cm"]
    if not glofas.empty:
        gh = glofas.resample("h").ffill().reindex(indice, method="ffill")
        for c in gh:
            X[f"gl_{c}"] = gh[c]
            for L in [24, 48, 96]:
                X[f"gl_{c}_l{L}"] = gh[c].shift(L)
            X[f"gl_{c}_max7d"] = gh[c].rolling(168, min_periods=1).max()
    # cota medida das outras estações (só valores medidos, nunca preenchidos)
    for nome, d in estacoes_brutas.items():
        if nome == alvo:
            continue
        s = d.cota.reindex(indice)
        X[f"viz_{nome}"] = s
        X[f"viz_{nome}_l24"] = s.shift(24)
    X["dia_ano"] = indice.dayofyear
    return X


def treinar(X, y):
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=63,
                          min_child_samples=50, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, verbose=-1)
    return m.fit(X, y)


def ancorar(pred, y, mask_buracos):
    """Corrige a previsão em cada buraco para encostar nos valores medidos das pontas."""
    out = pd.Series(np.nan, index=y.index)
    resid = y - pred
    grupo = (mask_buracos != mask_buracos.shift()).cumsum()
    for _, idx in mask_buracos[mask_buracos].groupby(grupo[mask_buracos]).groups.items():
        ini, fim = idx[0], idx[-1]
        antes = resid[:ini].dropna()
        depois = resid[fim:].dropna()
        n = len(idx)
        r0 = antes.iloc[-1] if len(antes) else None
        r1 = depois.iloc[0] if len(depois) else None
        if r0 is not None and r1 is not None:
            corr = np.linspace(r0, r1, n + 2)[1:-1]
        elif r0 is not None:   # buraco no fim da série: correção some em ~3 dias
            corr = r0 * np.exp(-np.arange(1, n + 1) / 72)
        elif r1 is not None:   # buraco no começo da série
            corr = r1 * np.exp(-np.arange(n, 0, -1) / 72)
        else:
            corr = np.zeros(n)
        out[idx] = pred[idx] + corr
    return out


def validar(X, y, var, nome):
    """Esconde blocos de BLOCO_VALIDACAO_DIAS dias medidos e mede o erro com âncora."""
    rng = np.random.default_rng(42)
    ok = y.notna()
    bloco = pd.Series(X.index.floor(f"{BLOCO_VALIDACAO_DIAS}D"), index=X.index)
    unicos = bloco[ok].unique()
    teste = set(rng.choice(unicos, max(1, len(unicos) // 5), replace=False))
    te = bloco.isin(teste) & ok
    tr = ~bloco.isin(teste) & ok
    m = treinar(X[tr], y[tr])
    pred = pd.Series(m.predict(X), index=X.index)
    y_esc = y.where(~te)
    est = ancorar(pred, y_esc, te)
    e = (est[te] - y[te]).abs()
    e_sem = (pred[te] - y[te]).abs()
    alto = y[te] > y[te].quantile(0.95)
    r2 = 1 - ((est[te] - y[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
    un = "cm" if var == "cota" else "m³/s"
    print(f"    validação {var}: erro médio {e.mean():.1f} {un} (sem âncora {e_sem.mean():.1f}) | "
          f"R² {r2:.2f} | erro nas cheias {e[alto].mean():.1f} {un}")
    return {f"val_{var}_mae": round(e.mean(), 1), f"val_{var}_r2": round(r2, 3),
            f"val_{var}_mae_cheias": round(e[alto].mean(), 1)}


def preencher_com_modelo(d, var, X, rel, nome):
    y_med = d[var].where(d[f"{var}_origem"] == "medido")
    if y_med.notna().mean() < 0.3:
        print(f"    {var}: poucos dados medidos ({y_med.notna().mean():.0%}), não dá para treinar")
        return
    if VALIDAR:
        rel.update(validar(X, y_med, var, nome))
    m = treinar(X[y_med.notna()], y_med[y_med.notna()])
    pred = pd.Series(m.predict(X), index=X.index)
    faltando = d[var].isna()
    # âncora usa tudo o que já se conhece (medido, interpolado, curva-chave, espelho)
    est = ancorar(pred, d[var], faltando)
    if var == "vazao":
        est = est.clip(lower=0)
    d.loc[faltando, var] = est[faltando]
    d.loc[faltando, f"{var}_origem"] = "modelo_openmeteo"
    rel[f"{var}_modelo_horas"] = int(faltando.sum())


# ==========================================================================
# CHUVA
# ==========================================================================
def preencher_chuva(d, ponto, pontos, rel):
    if ponto not in pontos:
        return
    om = pontos[ponto]["precipitation"].reindex(d.index)
    j = pd.concat([d.chuva[d.chuva_origem == "medido"], om], axis=1, keys=["g", "om"]).dropna()
    fator = j.g.sum() / j.om.sum() if j.om.sum() > 0 else 1.0
    m = d.chuva.isna() & om.notna()
    d.loc[m, "chuva"] = om[m] * fator
    d.loc[m, "chuva_origem"] = "openmeteo"
    rel["chuva_fator_correcao"] = round(fator, 3)
    rel["chuva_openmeteo_horas"] = int(m.sum())


# ==========================================================================
# PRINCIPAL
# ==========================================================================
def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    print("Lendo clima e GloFAS...")
    chuva_bacia, pontos = ler_clima()
    glofas = ler_glofas()

    print("Lendo estações...")
    brutas = {n: ler_estacao(cfg[0]) for n, cfg in ESTACOES.items()}

    # ordem: o espelho (gasômetro) precisa estar pronto antes do Mauá
    ordem = sorted(brutas, key=lambda n: n in ESPELHOS)
    prontas, relatorio = {}, []

    for nome in ordem:
        _, ponto_chuva, _ = ESTACOES[nome]
        print(f"\n=== {nome} ===")
        d = brutas[nome].copy()
        rel = {"estacao": nome, "inicio": d.index.min(), "fim": d.index.max(), "horas": len(d)}
        for v in ["cota", "vazao", "chuva"]:
            d[f"{v}_origem"] = np.where(d[v].notna(), "medido", None)
            rel[f"{v}_faltando_%"] = round(d[v].isna().mean() * 100, 1)

        # 1) buracos curtos -> interpolação (cota e vazão)
        for v in ["cota", "vazao"]:
            origem = d[f"{v}_origem"].copy()
            d[v] = interpolar_curtos(d[v], origem)
            d[f"{v}_origem"] = origem
            rel[f"{v}_interpolado_horas"] = int((origem == "interpolado").sum())

        # 2) curva-chave
        aplicar_curva_chave(d, rel)

        # 3) espelho
        if nome in ESPELHOS and ESPELHOS[nome] in prontas:
            aplicar_espelho(d, brutas[ESPELHOS[nome]], rel)

        # 4) buracos longos -> modelo com Open-Meteo
        X = montar_features(d.index, chuva_bacia, pontos, glofas, brutas, nome)
        for v in ["cota", "vazao"]:
            if d[v].isna().any():
                preencher_com_modelo(d, v, X, rel, nome)

        # 5) chuva
        preencher_chuva(d, ponto_chuva, pontos, rel)

        for v in ["cota", "vazao", "chuva"]:
            cont = d[f"{v}_origem"].value_counts(dropna=False).to_dict()
            print(f"  {v}: " + ", ".join(f"{k}={c}" for k, c in cont.items()))

        # colunas de controle: valor medido original e flag de imputação
        for v in ["cota", "vazao", "chuva"]:
            d[f"{v}_medido"] = brutas[nome][v]                       # NaN onde não havia medição
            d[f"{v}_imputado"] = (d[f"{v}_origem"].notna()
                                  & (d[f"{v}_origem"] != "medido")).astype(int)
        d["algum_imputado"] = d[["cota_imputado", "vazao_imputado", "chuva_imputado"]].max(axis=1)
        d = d[[c for v in ["cota", "vazao", "chuva"]
               for c in (v, f"{v}_medido", f"{v}_imputado", f"{v}_origem")] + ["algum_imputado"]]

        d.index.name = "data_hora_brasilia"
        d.to_csv(os.path.join(PASTA_SAIDA, f"preenchido_{nome}.csv"))
        prontas[nome] = d
        relatorio.append(rel)

    pd.DataFrame(relatorio).to_csv(os.path.join(PASTA_SAIDA, "relatorio.csv"), index=False)
    print(f"\nPronto. Arquivos em {PASTA_SAIDA}/")


if __name__ == "__main__":
    main()
