#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 PIPELINE COM MLFLOW — PREVISÃO DA COTA DO GUAÍBA EM MAUÁ (LightGBM DMS, 1–36 h)
===============================================================================

Roda as mesmas etapas do modelo_dms_36h.py e registra tudo no MLflow:

  run principal "pipeline"            parâmetros, versões, hash dos dados
    ├── run "1_checagem"              % de horas imputadas, avisos, checagem_entradas.csv
    ├── run "2_walk_forward"          métricas por horizonte (step = h), alertas, CSVs, gráfico
    ├── run "3_treino_final"          modelo pyfunc (72 LightGBM) + .joblib, assinatura, exemplo
    └── run "4_previsao"              trajetória de 36 h, nível de aviso, avisos de imputação

Dados: CSVs horários coletados da API da ANA e do Open-Meteo, concatenados por
estação (maua.csv, jacui.csv, sinos.csv, taquari.csv).

COMO USAR
---------
  pip install -r requirements.txt

  CSV="--jacui jacui.csv --sinos sinos.csv --taquari taquari.csv --maua maua.csv"

  # Pipeline completo (~1 h 15 min em 2 núcleos), registrando em ./mlflow.db
  python pipeline_mlflow.py $CSV --ate 2026-10-18

  # Também registrar o modelo no Model Registry com um nome
  python pipeline_mlflow.py $CSV --ate 2026-10-18 --registrar cota-guaiba-maua-dms-36h

  # Teste rápido do fluxo (~30 s; resultados não valem como modelo)
  python pipeline_mlflow.py $CSV --ate 2026-10-18 --teste_rapido

  # Ver os resultados no navegador (http://127.0.0.1:5000)
  mlflow ui --backend-store-uri sqlite:///mlflow.db

  # Usar o modelo registrado em outro programa
  import mlflow
  modelo = mlflow.pyfunc.load_model("models:/cota-guaiba-maua-dms-36h/1")
  saida = modelo.predict(df)   # df: as 102 features + coluna "cota_atual_cm"
===============================================================================
"""
import argparse
import hashlib
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

PASTA_SCRIPT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PASTA_SCRIPT)                  # modelo_dms_36h.py fica na mesma pasta
import modelo_dms_36h as md                       # noqa: E402


# =============================================================================
# 1. MODELO NO FORMATO DO MLFLOW (pyfunc)
# =============================================================================
class ModeloCotaMaua(mlflow.pyfunc.PythonModel):
    """
    Empacota os 72 modelos LightGBM (36 horizontes x q50/q90) num único modelo MLflow.

    Entrada: DataFrame com as 102 features de md.montar_features (mesmos nomes)
             e a coluna "cota_atual_cm" (cota de Mauá na hora da emissão, medida).
    Saída:   central_h1..central_h36 e q90_h1..q90_h36 (cota prevista em cm)
             e "nivel" (normal, ATENCAO ou ALERTA, pela q90 das 36 h).
    """

    def load_context(self, context):
        self.p = joblib.load(context.artifacts["pacote"])

    def predict(self, context, model_input, params=None):
        p = self.p
        X = model_input[p["features"]]
        c0 = model_input["cota_atual_cm"].to_numpy(dtype=float)
        saida = {}
        for h in p["horizontes"]:
            saida[f"central_h{h}"] = c0 + p["modelos"][h][0.5].predict(X)
        for h in p["horizontes"]:
            saida[f"q90_h{h}"] = c0 + p["modelos"][h][0.9].predict(X)
        df = pd.DataFrame(saida, index=model_input.index)
        q90max = df[[f"q90_h{h}" for h in p["horizontes"]]].max(axis=1)
        df["nivel"] = np.select([q90max >= p["limiar_alerta_cm"], q90max >= p["limiar_atencao_cm"]],
                                ["ALERTA", "ATENCAO"], "normal")
        return df


# =============================================================================
# 2. FUNÇÕES AUXILIARES
# =============================================================================
def md5(caminho):
    """Hash do arquivo: identifica exatamente qual versão dos dados foi usada."""
    h = hashlib.md5()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def registrar_datasets(caminhos):
    """Registra os 4 CSVs como datasets de treino do run (aparecem na aba Datasets)."""
    for k, cam in caminhos.items():
        D = pd.read_csv(cam, usecols=md.colunas_exigidas(k), low_memory=False)
        ds = mlflow.data.from_pandas(D, source=os.path.abspath(cam), name=k)
        mlflow.log_input(ds, context="treino")


def figura_erro(H, caminho):
    """MAE por horizonte: modelo e persistência, em todas as horas e na subida."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    ax.plot(H.h, H.MAE, color="#c2410c", lw=1.8, label="Modelo, todas as horas")
    ax.plot(H.h, H.MAE_persist, color="#9ca3af", lw=1.2, ls="--", label="Persistência, todas as horas")
    ax.plot(H.h, H.MAE_subida, color="#2563eb", lw=1.8, label="Modelo, subida de cheia")
    ax.plot(H.h, H.MAE_subida_persist, color="#93c5fd", lw=1.2, ls="--", label="Persistência, subida")
    ax.set_xlabel("Horizonte (h)")
    ax.set_ylabel("Erro médio absoluto (cm)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(caminho, dpi=150)
    return fig


# =============================================================================
# 3. ETAPAS DO PIPELINE (cada uma vira um run filho)
# =============================================================================
def etapa_checagem(caminhos, pasta):
    with mlflow.start_run(run_name="1_checagem", nested=True):
        ok, avisos, resumo = md.checar_entradas(caminhos)
        arq = os.path.join(pasta, "checagem_entradas.csv")
        resumo.to_csv(arq, index=False)
        mlflow.log_artifact(arq)
        for _, r in resumo.iterrows():
            for col in [c for c in resumo.columns if c.endswith("_%")]:
                mlflow.log_metric(f"{r.estacao}_{col.replace('_%', '_pct')}", float(r[col]))
            if "ultima_hora_imputada" in r:
                mlflow.log_metric(f"{r.estacao}_ultima_hora_imputada", float(bool(r.ultima_hora_imputada)))
        mlflow.set_tag("entradas_ok", str(ok))
        mlflow.set_tag("avisos", " | ".join(avisos)[:5000] if avisos else "nenhum")
        if not ok:
            raise SystemExit("Pipeline interrompido: faltam colunas nos CSVs.")


def etapa_walk_forward(caminhos, pasta, anos, n_jobs):
    with mlflow.start_run(run_name="2_walk_forward", nested=True):
        mlflow.log_param("anos_teste", ",".join(map(str, anos)))
        mlflow.log_param("metodo", "walk-forward anual, janela expansiva")
        aval = os.path.join(pasta, "avaliacao_dms.pkl")
        t0 = time.time()
        md.avaliar(caminhos, list(anos), aval, n_jobs=n_jobs)
        mlflow.log_metric("tempo_walk_forward_s", time.time() - t0)
        H, F, EV, FA = md.metricas(caminhos, aval, pasta)

        # Métricas por horizonte: no MLflow, step = horizonte (gráfico erro x horizonte na UI)
        for _, r in H.iterrows():
            h = int(r.h)
            for col in ["MAE", "RMSE", "R2_variacao", "KGE", "vies", "MAE_persist", "ganho_MAE_%",
                        "MAE_subida", "vies_subida", "MAE_subida_persist", "erro_inclinacao_subida_cm_h",
                        "cobertura_q90_%", "cobertura_q90_subida_%"]:
                if col in r and pd.notna(r[col]):
                    mlflow.log_metric(col.replace("%", "pct"), float(r[col]), step=h)
        # Resumo nos horizontes principais (aparecem na tabela de runs)
        for h in (1, 6, 12, 24, 36):
            if h in set(H.h):
                r = H.set_index("h").loc[h]
                mlflow.log_metric(f"MAE_{h}h", float(r.MAE))
                mlflow.log_metric(f"MAE_subida_{h}h", float(r.MAE_subida))
        # Alertas: antecedência em cada cheia e alarmes falsos
        for _, r in EV.iterrows():
            data = pd.to_datetime(r.cheia, format="%d/%m/%Y %Hh").strftime("%Y%m%d")
            for col in [c for c in EV.columns if c.endswith("antecedência h")]:
                nome = "antecedencia_" + col.split(" (")[0].lower().replace("ç", "c").replace("ã", "a").replace(" ", "_").replace("≥", "")
                if pd.notna(r[col]):
                    mlflow.log_metric(f"{nome}_{data}_h", float(r[col]))
        for _, r in FA.iterrows():
            nome = r.sinal.split(" (")[0].lower().replace("ç", "c").replace("ã", "a").replace(" ", "_").replace("≥", "ge")
            mlflow.log_metric(f"episodios_falsos_{nome}", int(r.episodios_falsos))
            mlflow.log_metric(f"horas_falsas_{nome}", int(r.horas_falsas))

        for nome in ("dms_metricas_por_horizonte.csv", "dms_metricas_por_faixa.csv",
                     "dms_alertas_por_cheia.csv", "dms_alarmes_falsos.csv"):
            mlflow.log_artifact(os.path.join(pasta, nome), artifact_path="metricas")
        fig = figura_erro(H, os.path.join(pasta, "erro_por_horizonte.png"))
        mlflow.log_figure(fig, "figuras/erro_por_horizonte.png")
        plt.close(fig)


def etapa_treino_final(caminhos, pasta, ate, n_jobs, registrar):
    with mlflow.start_run(run_name="3_treino_final", nested=True):
        nome = "modelo_dms_36h.joblib" if ate is None else \
            f"modelo_dms_36h_ate_{pd.Timestamp(ate) - pd.Timedelta(days=1):%Y-%m-%d}.joblib"
        arq = os.path.join(pasta, nome)
        t0 = time.time()
        md.treinar(caminhos, arq, n_jobs=n_jobs, ate=ate)
        mlflow.log_metric("tempo_treino_s", time.time() - t0)
        p = joblib.load(arq)
        mlflow.log_params({"treinado_de": p["treinado_de"], "treinado_ate": p["treinado_ate"],
                           "n_modelos": sum(len(v) for v in p["modelos"].values())})

        # Exemplo de entrada (5 últimas horas completas) e assinatura do modelo
        G, cota = md.montar_features(caminhos)
        G = G[p["features"]]
        ok = G.notna().all(axis=1)
        exemplo = G[ok].tail(5).copy()
        exemplo["cota_atual_cm"] = cota.reindex(exemplo.index).to_numpy()
        exemplo = exemplo.reset_index(drop=True)
        modelo = ModeloCotaMaua()                # mesma classe, já com o pacote, para inferir a saída
        modelo.p = p
        assinatura = infer_signature(exemplo, modelo.predict(None, exemplo))

        reqs = os.path.join(PASTA_SCRIPT, "requirements.txt")
        info = mlflow.pyfunc.log_model(
            name="modelo",
            python_model=ModeloCotaMaua(),
            artifacts={"pacote": arq},
            code_paths=[os.path.join(PASTA_SCRIPT, "modelo_dms_36h.py")],
            signature=assinatura,
            input_example=exemplo,
            pip_requirements=reqs if os.path.exists(reqs) else None,
            registered_model_name=registrar,
        )
        mlflow.set_tag("model_uri", info.model_uri)
        print(f"Modelo registrado no MLflow: {info.model_uri}" + (f" (registro: {registrar})" if registrar else ""))
        return arq, info.model_uri


def etapa_previsao(caminhos, pasta, arq_modelo):
    with mlflow.start_run(run_name="4_previsao", nested=True):
        csv = os.path.join(pasta, "previsao_36h.csv")
        traj = md.prever(caminhos, arq_modelo, [h for h in (6, 12, 24, 36) if h in md.HORIZONTES], csv=csv)
        mlflow.log_artifact(csv)
        t = traj.hora_prevista.iloc[0] - pd.Timedelta(hours=int(traj.index[0]))
        p = joblib.load(arq_modelo)
        q90max = traj.q90_cm.max()
        nivel = ("ALERTA" if q90max >= p["limiar_alerta_cm"]
                 else "ATENCAO" if q90max >= p["limiar_atencao_cm"] else "normal")
        mlflow.set_tags({"emissao": str(t), "nivel": nivel})
        mlflow.log_metrics({"q90_max_cm": float(q90max), "central_max_cm": float(traj.central_cm.max())})
        # Cota de Mauá imputada na hora da emissão invalida a previsão para aviso
        cab = pd.read_csv(caminhos["maua"], nrows=0).columns
        if "cota_imputada" in cab:
            imp = (pd.read_csv(caminhos["maua"], usecols=["data_hora", "cota_imputada"], parse_dates=["data_hora"])
                   .drop_duplicates("data_hora").set_index("data_hora").cota_imputada)
            imputada = bool(t in imp.index and float(imp.loc[t] or 0) > 0)
            mlflow.set_tag("cota_maua_entrada_imputada", str(imputada))
            if imputada:
                mlflow.set_tag("aviso", "cota de Mauá imputada na emissão: não usar para alerta")


# =============================================================================
# 4. EXECUÇÃO
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in md.RIOS + ["maua"]:
        ap.add_argument(f"--{k}", required=True, help=f"CSV horário da estação {k}")
    ap.add_argument("--ate", default=None, help="treino final só com cotas-alvo anteriores a esta data")
    ap.add_argument("--anos", type=int, nargs="+", default=[2023, 2024, 2025, 2026], help="anos do walk-forward")
    ap.add_argument("--pasta", default="resultados_mlflow", help="pasta local dos arquivos gerados")
    ap.add_argument("--tracking_uri", default="sqlite:///mlflow.db", help="onde o MLflow grava os runs")
    ap.add_argument("--experimento", default="cota-guaiba-maua-dms-36h", help="nome do experimento no MLflow")
    ap.add_argument("--registrar", default=None, help="nome para registrar o modelo no Model Registry")
    ap.add_argument("--n_jobs", type=int, default=2)
    ap.add_argument("--teste_rapido", action="store_true",
                    help="só para testar o fluxo: 3 horizontes, 10 árvores, último ano")
    a = ap.parse_args()
    caminhos = {k: getattr(a, k) for k in md.RIOS + ["maua"]}

    if a.teste_rapido:
        md.HORIZONTES[:] = [1, 6, 12]
        md.PARAMS_LGBM["n_estimators"] = 10
        a.anos = a.anos[-1:]
        print("TESTE RÁPIDO: 3 horizontes, 10 árvores, ano", a.anos, "- os resultados não valem como modelo.")

    os.makedirs(a.pasta, exist_ok=True)
    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(a.experimento)

    with mlflow.start_run(run_name="pipeline" + ("_teste_rapido" if a.teste_rapido else "")) as run:
        # Parâmetros do modelo e do pipeline
        mlflow.log_params({f"lgbm_{k}": v for k, v in md.PARAMS_LGBM.items()})
        mlflow.log_params({
            "estrategia": "DMS (um modelo por horizonte e quantil)",
            "perda": "pinball", "quantis": "0.5,0.9",
            "horizontes": f"{min(md.HORIZONTES)}-{max(md.HORIZONTES)} h ({len(md.HORIZONTES)})",
            "peso_subida": md.PESO_SUBIDA, "subida_faixa_cm": f"{md.SUBIDA_FAIXA_CM[0]}-{md.SUBIDA_FAIXA_CM[1]}",
            "subida_min_cm": md.SUBIDA_MIN_CM,
            "limiar_atencao_cm": md.LIMIAR_ATENCAO_CM, "limiar_alerta_cm": md.LIMIAR_ALERTA_CM,
            "ate": a.ate or "todo o dataset", "teste_rapido": a.teste_rapido,
            "fonte_dados": "API da ANA + Open-Meteo, concatenados por estação",
        })
        mlflow.log_params({f"md5_{k}": md5(c) for k, c in caminhos.items()})
        mlflow.set_tags({"estacao_alvo": "Cais Mauá (ANA 87450004)", "variavel_alvo": "cota_cm",
                         "lightgbm": md.lgb.__version__, "pandas": pd.__version__, "numpy": np.__version__})
        registrar_datasets(caminhos)
        mlflow.log_artifact(os.path.join(PASTA_SCRIPT, "modelo_dms_36h.py"), artifact_path="codigo")
        mlflow.log_artifact(os.path.abspath(__file__), artifact_path="codigo")

        t0 = time.time()
        etapa_checagem(caminhos, a.pasta)
        etapa_walk_forward(caminhos, a.pasta, a.anos, a.n_jobs)
        arq, uri = etapa_treino_final(caminhos, a.pasta, a.ate, a.n_jobs, a.registrar)
        etapa_previsao(caminhos, a.pasta, arq)
        mlflow.log_metric("tempo_total_s", time.time() - t0)
        print(f"\nPipeline concluído. Run principal: {run.info.run_id}")
        print(f"Modelo: {uri}")
        print(f"Para ver: mlflow ui --backend-store-uri {a.tracking_uri}")


if __name__ == "__main__":
    main()
