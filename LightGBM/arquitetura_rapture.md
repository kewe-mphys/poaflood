[4 CSVs horários já imputados: jacui, sinos, taquari, maua]
   │  (ANA + Open-Meteo; flags *_origem, *_metodo, *_imputada)
   ▼
[checar_entradas]  ──► valida colunas, duplicatas, buracos e % imputada (não limpa!)
   │
   ▼
[montar_features]  ──► 102 features estritamente causais no instante t
   │   ├── Base (45): 8×3 rios + 3 chuvas bacias + 18 Mauá (contador ANA → diff>=0)
   │   ├── Vento circular (+4): 4 colunas graus → 8 colunas (sin/cos)
   │   ├── Tendências (+35): 7 séries (cotas/vazões) × 5 lags [1, 3, 6, 12, 24]h
   │   └── Chuva acumulada (+18): 6 bacias × 3 janelas [6, 24, 72]h
   │
   ▼
[alvo_e_peso]      ──► Estratégia DMS (Direct Multi-Step), h = 1..36h
   │   ├── Alvo:  Δy(t,h) = cota(t+h) − cota(t)
   │   └── Peso:  W(t,h) = 10 se 150 ≤ cota(t+h) < 350 cm E Δy ≥ 5 cm; senão 1
   │
   ├──────────────────────────────────────────┬────────────────────────────────────────┐
   ▼                                          ▼                                        │
[Ramo Pinball]                         [Ramo Sobolev H¹ — Previsão Central]            │
 36 horizontes × 2 quantis (q50, q90)   36 Boosters LightGBM acoplados (obj="none")    │
 = 72 LGBMRegressor independentes       Cholesky reverso → base causal z = U·Δ         │
 (500 árv., lr=0.05, leaves=31)         500 rodadas simultâneas via m.update(fobj=...) │
   │                                    (reaproveita q90 do Pinball via --q90_de)      │
   └──────────────────┬───────────────────────┘                                        │
                      ▼                                                                │
              [Reconstrução]  ŷ(t+h) = cota(t) + Δ̂(t,h)   (Sobolev: Δ̂ = M·z)           │
                      │                                                                │
                      ▼                                                                │
   [avaliar] Walk-forward anual (2023–2026) com corte causal: (t + h) < ate            │
             (Sobolev exige a trajetória inteira: (t + 36h) < ate)                     │
                      │                                                                │
                      ▼                                                                │
   [metricas / prever] 4 CSVs + alertas na trajetória 36h:                             │
     • ATENÇÃO: max(q90) ≥ 230 cm   • ALERTA: max(q90) ≥ 259 cm                        │
     • Cheia: cruza 259 cm após 72h abaixo  • Episódio falso: <259 cm em 48h           │
