## Neptune: Arquitetura do Modelo Híbrido
> Fluxo de tensores, Estágios 0–2 e fusão residual (horizonte `t+1` a `t+36`).

```mermaid
flowchart LR
    %% ===== ESTÁGIO 0 =====
    subgraph E0 ["ESTÁGIO 0: FÍSICA DOS AFLUENTES (3× Chuva-Vazão: Jacuí, Sinos, Taquari)"]
        direction TB
        E0_IN["chuva, sat_solo → r_eff = chuva · sat_solo^γ"]
        E0_CQ["Conv1D Rápida<br/>(Lq = 60h)"]
        E0_CS["Conv1D Lenta<br/>(Ls = 180h)"]
        E0_OUT["q_lat → Curvas-Chave (cota, vazão)"]
        E0_IN --> E0_CQ
        E0_IN --> E0_CS
        E0_CQ --> E0_OUT
        E0_CS --> E0_OUT
    end

    %% ===== ENTRADAS =====
    subgraph IN ["ENTRADAS (T = 72h, F = 56)"]
        direction TB
        IN_X["X [B, 72, 56]<br/>Dados Observados"]
        IN_M["M [B, 72, 56]<br/>Máscara Binária"]
        IN_DT["Δt [B, 72, 56]<br/>Tempo Decorrido"]
        IN_LOCF["X_locf [B, 72, 56]<br/>Última Observação Válida"]
    end

    %% ===== ESTÁGIO 1 =====
    subgraph S1 ["ESTÁGIO 1: BACKBONE LINEAR (RidgeCV)"]
        direction LR
        S1_IN["Último passo (t = −1)<br/>+ E[:, −1]"]
        S1_EXP["exp(−Δt/18h) → [x_lin, M]<br/>[B, 112]"]
        S1_RIDGE["36× RidgeCV<br/>(t+1 … t+36)"]
        S1_IN --> S1_EXP --> S1_RIDGE
    end

    %% ===== ESTÁGIO 2 =====
    subgraph S2 ["ESTÁGIO 2: REDE RESIDUAL (ResidualGRUD · 5 Seeds)"]
        direction LR
        subgraph FG ["FastGRUD"]
            direction TB
            S2_GX["γ_x = exp(−ReLU(Δt · w_x + b_x))"]
            S2_IMP["Imputação Física:<br/>x̂ = M·X + (1−M)·(γ_x·X_locf + (1−γ_x)·E)"]
            S2_CAT["Concat [x̂, M]<br/>[B, 72, 112]"]
            S2_GH["γ_h = exp(−ReLU(Linear(Δt)))<br/>[B, 72, 64]"]
            S2_GRU["GRUCell<br/>(112 → 64)"]
            S2_H["h_72 [B, 64]"]

            S2_GX --> S2_IMP --> S2_CAT --> S2_GRU
            S2_GH --> S2_GRU
            S2_GRU -->|"h_{t−1} ⊙ γ_h (t = 1…72)"| S2_GRU
            S2_GRU --> S2_H
        end

        S2_DROP["Dropout<br/>(0.25)"]
        S2_LIN["Linear<br/>(64 → 36)"]
        S2_H --> S2_DROP --> S2_LIN
    end

    %% ===== FUSÃO E SAÍDA =====
    FUSION(("+<br/>Fusão Residual"))
    subgraph OUT ["RECONSTRUÇÃO FÍSICA"]
        OUT_REC["ĥ = h_t + scaler_y⁻¹(ŷ_norm)<br/><br/>Saída: [B, 36] (cm)<br/>Nível Previsto do Guaíba (t+1 a t+36)"]
    end

    %% ===== TREINAMENTO =====
    subgraph TR ["TREINAMENTO (Resíduo y − ŷ_Ridge)"]
        direction LR
        TR_LOSS["Perda Sobolev H² Homocedástica<br/>(L0 + H1 + H2, pesos σ_k² e w_h)"]
        TR_DROP["Dropout Estruturado<br/>(25% Guaíba · 15% afluentes)"]
    end

    %% ===== CONEXÕES ENTRE ESTÁGIOS =====
    E0_OUT -->|"Atrator Físico E [B, 72, 56]"| S1_IN
    E0_OUT -->|"Atrator Físico E [B, 72, 56]"| S2_IMP

    IN_X --> S2_IMP
    IN_M --> S1_IN
    IN_M --> S2_CAT
    IN_DT --> S1_IN
    IN_DT --> S2_GX
    IN_DT --> S2_GH
    IN_LOCF --> S1_IN
    IN_LOCF --> S2_IMP

    S1_RIDGE -->|"ŷ_Ridge [B, 36]"| FUSION
    S2_LIN -->|"ŷ_GRUD [B, 36]"| FUSION
    FUSION -->|"ŷ_norm [B, 36]"| OUT_REC

    TR -.-> S2

    %% ===== ESTILOS =====
    classDef nodeDark fill:#1e293b,stroke:#38bdf8,stroke-width:1.2px,color:#f8fafc
    classDef fusionStyle fill:#f59e0b,stroke:#fbbf24,stroke-width:2px,color:#0f172a
    classDef trainNode fill:#451a03,stroke:#f59e0b,stroke-width:1.2px,color:#fef3c7

    class E0_IN,E0_CQ,E0_CS,E0_OUT,IN_X,IN_M,IN_DT,IN_LOCF,S1_IN,S1_EXP,S1_RIDGE,S2_GX,S2_IMP,S2_CAT,S2_GH,S2_GRU,S2_H,S2_DROP,S2_LIN,OUT_REC nodeDark
    class FUSION fusionStyle
    class TR_LOSS,TR_DROP trainNode

    style E0 fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#e0f2fe
    style IN fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#e0f2fe
    style S1 fill:#0f172a,stroke:#64748b,stroke-width:1.5px,color:#f1f5f9
    style S2 fill:#0f172a,stroke:#64748b,stroke-width:1.5px,color:#f1f5f9
    style FG fill:#172033,stroke:#475569,stroke-width:1.2px,color:#cbd5e1
    style OUT fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#e0f2fe
    style TR fill:#27170a,stroke:#f59e0b,stroke-width:1.5px,stroke-dasharray:5 5,color:#fde68a
```

### Fluxo de Tensores e Componentes

| Bloco | Entrada | Operação / Equação Principal | Saída |
| :--- | :--- | :--- | :--- |
| **Estágio 0 (Física dos Afluentes)** | `chuva`, `sat_solo` (Jacuí, Sinos, Taquari) | $r_{\text{eff}} = \text{chuva} \cdot \text{sat\_solo}^\gamma$; `Conv1D` rápida ($L_q=60\text{h}$) e lenta ($L_s=180\text{h}$); curvas-chave | $E \in \mathbb{R}^{B \times 72 \times 56}$ |
| **Entradas** | Janela de `72h` × `56` features | Dados observados ($X$), máscara ($M$), tempo decorrido ($\Delta t$), última observação válida ($X_{\text{locf}}$) | 4 tensores $[B, 72, 56]$ |
| **Estágio 1 (`RidgeCV`)** | Último passo ($t=-1$) + $E_{[:,-1]}$ | $g_{\text{lin}} = \exp(-\Delta t/18\text{h})$; concat $[x_{\text{lin}}, M]$; `36× RidgeCV` | $\hat{y}_{\text{Ridge}} \in \mathbb{R}^{B \times 36}$ |
| **Estágio 2 (`ResidualGRUD` · 5 seeds)** | $X, M, \Delta t, X_{\text{locf}}, E$ | $\gamma_x = \exp(-\text{ReLU}(\Delta t \cdot w_x + b_x))$; $\hat{x} = M X + (1-M)(\gamma_x X_{\text{locf}} + (1-\gamma_x)E)$; $\gamma_h = \exp(-\text{ReLU}(\text{Linear}(\Delta t)))$; `GRUCell(112→64)` → `Dropout(0.25)` → `Linear(64→36)` | $\hat{y}_{\text{GRUD}} \in \mathbb{R}^{B \times 36}$ |
| **Fusão Residual & Reconstrução** | $\hat{y}_{\text{Ridge}}, \hat{y}_{\text{GRUD}}$ | $\hat{y}_{\text{norm}} = \hat{y}_{\text{Ridge}} + \hat{y}_{\text{GRUD}}$; $\hat{h} = h_t + \text{scaler}_y^{-1}(\hat{y}_{\text{norm}})$ | $\hat{h} \in \mathbb{R}^{B \times 36}\text{ (cm)}$ |
| **Treinamento** | Resíduo $y - \hat{y}_{\text{Ridge}}$ | Perda Sobolev $H^2$ homocedástica ($L_0 + H^1 + H^2$, pesos $\sigma_k^2$ e $w_h$) + *dropout* estruturado (`25%` Guaíba · `15%` afluentes) | Pesos do `ResidualGRUD` |
