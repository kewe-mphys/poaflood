"""
mlp_poa.py — Carrega o MLP quantílico treinado e faz previsões do nível do Guaíba (Cais Mauá).

Uso básico:

    from mlp_poa import montar_base, criar_features, carregar_modelo, prever

    base = montar_base("pasta/com/os/csvs")          # maua.csv, jacui.csv, taquari.csv, sinos.csv
    X = criar_features(base)                          # 82 features, uma linha por hora
    modelo = carregar_modelo("modelo_final")          # config.json + rede_0.pt ... rede_4.pt
    previsoes = prever(modelo, X.dropna().tail(1))    # P10, P50, P90 para +8, +12, +24 e +36 h

Todas as regras de dados (features só com o passado) são as mesmas do treino.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Regras de dados e features (iguais às do notebook de treino)
# ---------------------------------------------------------------------------
METODOS_QUE_USAM_FUTURO = {
    "interpolado", "interpolacao", "linear", "pchip",
    "media_hgb_linear", "hgb_bordas_ambas", "hgb_borda_fim",
    "curva_chave_cota_interpolada",
}
METODOS_ALVO_VALIDOS = {"observado", "gasometro_reta_calibrada", "pchip"}

DEFASAGENS_MAUA = [0, 1, 2, 3, 6, 12, 24, 48]
DEFASAGENS_RIOS = [0, 6, 12, 24, 48, 72]
JANELAS_CHUVA = [6, 24, 72]
JANELAS_VENTO = [12, 24]


def _ler_estacao(pasta: Path, nome: str) -> pd.DataFrame:
    df = pd.read_csv(pasta / f"{nome}.csv", low_memory=False, parse_dates=["data_hora"])
    return df.set_index("data_hora").sort_index()


def montar_base(pasta_dados, apenas_passado: bool = True) -> pd.DataFrame:
    """
    Junta as 4 estações numa tabela horária.
    Valores preenchidos com informação do futuro viram o último valor conhecido.
    """
    pasta = Path(pasta_dados)
    maua = _ler_estacao(pasta, "maua")
    base = pd.DataFrame(index=maua.index)

    cota = maua["cota_cm"]
    if apenas_passado:
        cota = cota.mask(maua["cota_metodo"].isin(METODOS_QUE_USAM_FUTURO)).ffill()
    base["maua_cota"] = cota
    base["maua_cota_alvo"] = maua["cota_cm"].where(maua["cota_metodo"].isin(METODOS_ALVO_VALIDOS))

    for rio in ["jacui", "taquari", "sinos"]:
        est = _ler_estacao(pasta, rio).reindex(base.index)
        usa_futuro = (est["cota_metodo"].isin(METODOS_QUE_USAM_FUTURO)
                      | est["vazao_metodo"].isin(METODOS_QUE_USAM_FUTURO))
        for var, col in [("cota", "cota_cm"), ("vazao", "vazao_m3s")]:
            serie = est[col]
            if apenas_passado:
                serie = serie.mask(usa_futuro).ffill()
            base[f"{rio}_{var}"] = serie
        base[f"chuva_mm_{rio}"] = est[f"chuva_bacia_{rio}_mm"]

    for bacia in ["guaiba", "cai", "gravatai"]:
        base[f"chuva_mm_{bacia}"] = maua[f"chuva_bacia_{bacia}_mm"]

    for loc in ["loc3", "loc4"]:
        base[f"vento_u_{loc}"] = maua[f"guaiba_{loc}_vento_u_10m_kmh"]
        base[f"vento_v_{loc}"] = maua[f"guaiba_{loc}_vento_v_10m_kmh"]

    return base


def criar_features(base: pd.DataFrame) -> pd.DataFrame:
    """As 82 features do modelo. Cada linha usa só informação até aquela hora."""
    f = pd.DataFrame(index=base.index)

    for lag in DEFASAGENS_MAUA:
        f[f"maua_cota_lag{lag}"] = base["maua_cota"].shift(lag)
    for d in [1, 6, 24]:
        f[f"maua_variacao_{d}h"] = base["maua_cota"] - base["maua_cota"].shift(d)

    for rio in ["jacui", "taquari", "sinos"]:
        for var in ["cota", "vazao"]:
            for lag in DEFASAGENS_RIOS:
                f[f"{rio}_{var}_lag{lag}"] = base[f"{rio}_{var}"].shift(lag)
        f[f"{rio}_cota_variacao_24h"] = base[f"{rio}_cota"] - base[f"{rio}_cota"].shift(24)

    for col in [c for c in base.columns if c.startswith("chuva_mm_")]:
        for janela in JANELAS_CHUVA:
            f[f"{col}_acum{janela}h"] = base[col].rolling(janela, min_periods=janela).sum()

    for col in [c for c in base.columns if c.startswith("vento_")]:
        f[f"{col}_atual"] = base[col]
        for janela in JANELAS_VENTO:
            f[f"{col}_media{janela}h"] = base[col].rolling(janela, min_periods=janela).mean()

    dia = base.index.dayofyear
    f["sazonal_sen"] = np.sin(2 * np.pi * dia / 365.25)
    f["sazonal_cos"] = np.cos(2 * np.pi * dia / 365.25)
    return f


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
class MLPQuantilico(nn.Module):
    def __init__(self, n_entradas, n_horizontes, n_quantis, camadas, dropout):
        super().__init__()
        self.n_horizontes, self.n_quantis = n_horizontes, n_quantis
        blocos, anterior = [], n_entradas
        for neuronios in camadas:
            blocos += [nn.Linear(anterior, neuronios), nn.ReLU(), nn.Dropout(dropout)]
            anterior = neuronios
        blocos.append(nn.Linear(anterior, n_horizontes * n_quantis))
        self.rede = nn.Sequential(*blocos)

    def forward(self, x):
        return self.rede(x).view(-1, self.n_horizontes, self.n_quantis)


def carregar_modelo(pasta_modelo) -> dict:
    """Lê config.json e as redes rede_*.pt."""
    pasta = Path(pasta_modelo)
    config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    arq = config["arquitetura"]
    redes = []
    for i in range(config["n_redes"]):
        rede = MLPQuantilico(len(config["features"]), len(config["horizontes_h"]), len(config["quantis"]),
                             arq["camadas_ocultas"], arq["dropout"])
        rede.load_state_dict(torch.load(pasta / f"rede_{i}.pt", map_location="cpu"))
        rede.eval()
        redes.append(rede)
    return {"config": config, "redes": redes}


def prever(modelo: dict, X: pd.DataFrame, com_conformal: bool = True) -> pd.DataFrame:
    """
    Recebe linhas de features (sem valores vazios) e devolve, para cada hora de emissão,
    as colunas p10_<h>h, p50_<h>h e p90_<h>h, em cm.
    """
    cfg = modelo["config"]
    faltando = [c for c in cfg["features"] if c not in X.columns]
    if faltando:
        raise ValueError(f"Faltam features: {faltando[:5]}...")
    X = X[cfg["features"]]
    if X.isna().any().any():
        raise ValueError("Há valores vazios nas features: use X.dropna() ou preencha antes.")

    media = np.array(cfg["normalizacao_features"]["media"])
    desvio = np.array(cfg["normalizacao_features"]["desvio"])
    x = torch.tensor((X.to_numpy() - media) / desvio, dtype=torch.float32)

    with torch.no_grad():
        saidas = [np.sort(rede(x).numpy(), axis=2) for rede in modelo["redes"]]
    saida = np.mean(saidas, axis=0)                                   # média do ensemble
    saida = saida * np.array(cfg["escala_alvo_por_horizonte"])[None, :, None]
    saida = saida + X["maua_cota_lag0"].to_numpy()[:, None, None]     # volta ao nível em cm

    colunas = {}
    for i, h in enumerate(cfg["horizontes_h"]):
        margem = cfg["margens_conformal_cm"][str(h)] if com_conformal else 0.0
        for j, q in enumerate(cfg["quantis"]):
            valor = saida[:, i, j]
            if q < 0.5:
                valor = valor - margem
            elif q > 0.5:
                valor = valor + margem
            colunas[f"p{int(round(q * 100))}_{h}h"] = valor
    return pd.DataFrame(colunas, index=X.index)


def status_alerta(previsao: pd.Series, cfg: dict) -> str:
    """'alerta' se algum P90 passa da cota de alerta, 'atencao' se passa da de atenção, senão 'normal'."""
    p90 = [previsao[f"p90_{h}h"] for h in cfg["horizontes_h"]]
    if max(p90) >= cfg["cotas_cm"]["alerta"]:
        return "alerta"
    if max(p90) >= cfg["cotas_cm"]["atencao"]:
        return "atencao"
    return "normal"
