"""
Análises de robustez e generalização (seção de Resultados do artigo).

  1. Leave-one-event-out (LOEO): treina com todos os eventos menos um e testa no
     evento deixado de fora — as grades desse evento nunca foram vistas no treino.
  2. Sementes: regenera o dataset e o split com 5 sementes (média ± DP).
  3. Ruído: varia o DP do ruído gaussiano do simulador (σ = 0, 4, 8, 12).
  4. Limiar: varia o limiar de viabilidade (50, 60, 70) na classificação.

Os hiperparâmetros ficam FIXOS nos encontrados pelo tuning principal
(docs/melhores_hiperparametros.json, gerado por src.models.train_evaluate): as
análises medem a estabilidade do método, sem novo tuning a cada cenário.

Uso: python -m src.analysis.robustez [--so loeo sementes ruido limiar]
Saídas: docs/robustez_*.csv e docs/figures/rob_*.png
"""
import argparse
import json
import os
import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from src import config
from src.baseline.greedy_baseline import (avaliar_decisoes, cabe_na_sala, escolher_por_score,
                                          estrategias_referencia)
from src.simulation.incident_generator import carregar_grades, gerar_incidentes
from src.utils.plot_style import CORES, TEXTO2, aplicar_estilo, salvar

RS = config.RANDOM_STATE
SEMENTES = [42, 7, 123, 2024, 31415]
RUIDOS = [0.0, 4.0, 8.0, 12.0]
LIMIARES = [50.0, 60.0, 70.0]
MODELOS = ["Random Forest", "XGBoost"]
ESTRATEGIAS = ["Aleatória", "Baseline Gulosa", "Menor sala que cabe", "Perturbação Mínima",
               "Random Forest", "XGBoost", "Oráculo"]
CURTO = {"Aleatória": "aleatoria", "Baseline Gulosa": "gulosa", "Menor sala que cabe": "menor_sala",
         "Perturbação Mínima": "pert_min", "Random Forest": "rf", "XGBoost": "xgb", "Oráculo": "oraculo"}


def _arq(nome: str) -> str:
    return os.path.join(config.DOCS_DIR, nome)


def _hiper() -> dict:
    with open(config.HYPERPARAMS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _modelos(seed: int) -> dict:
    hp = _hiper()["hiperparametros"]
    return {
        "Random Forest": RandomForestRegressor(random_state=seed, n_jobs=-1, **hp["Random Forest"]),
        "XGBoost": xgb.XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", **hp["XGBoost"]),
    }


def _split(df: pd.DataFrame, seed: int):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=seed)
                  .split(df, groups=df[config.GROUP]))
    return df.iloc[tr], df.iloc[te]


def rodada(tr: pd.DataFrame, te: pd.DataFrame, seed: int, limiares=(config.LIMIAR_VIAVEL,)) -> dict:
    """Treina RF e XGBoost em `tr`, avalia em `te` (métricas pontuais e de decisão)."""
    te = te.copy()
    te["_idx"] = te.index
    out = {"incidentes_teste": te[config.GROUP].nunique()}
    for nome, m in _modelos(seed).items():
        m.fit(tr[config.FEATURES], tr[config.TARGET])
        p = m.predict(te[config.FEATURES])  # sem clip, como na avaliação principal
        te[f"pred_{nome}"] = p
        out[f"rmse_{CURTO[nome]}"] = np.sqrt(mean_squared_error(te[config.TARGET], p))
        out[f"r2_{CURTO[nome]}"] = r2_score(te[config.TARGET], p)

    estr = estrategias_referencia(te)
    for nome in MODELOS:
        estr[nome] = escolher_por_score(te, f"pred_{nome}")
    _, por_inc = avaliar_decisoes(te, {k: estr[k] for k in ESTRATEGIAS})
    for e in ESTRATEGIAS:
        out[f"score_{CURTO[e]}"] = por_inc[e].mean()
    out["ganho_xgb_vs_pert_min"] = (por_inc["XGBoost"] - por_inc["Perturbação Mínima"]).mean()
    out["ganho_rf_vs_pert_min"] = (por_inc["Random Forest"] - por_inc["Perturbação Mínima"]).mean()

    for lim in limiares:
        suf = "" if len(limiares) == 1 else f"_l{int(lim)}"
        critico = te[config.TARGET] < lim
        out[f"taxa_critico_candidatos{suf}"] = critico.mean()
        for nome in MODELOS:
            out[f"f1_{CURTO[nome]}{suf}"] = f1_score(critico, te[f"pred_{nome}"] < lim)
        out[f"f1_pert_min{suf}"] = f1_score(critico, cabe_na_sala(te) == 0)
        for e in ESTRATEGIAS:
            out[f"conflito_{CURTO[e]}{suf}"] = (por_inc[e] < lim).mean()
    return out


def loeo(df: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for ev in sorted(df["evento"].unique()):
        m = df["evento"] == ev
        t0 = time.time()
        r = {"evento": ev, **rodada(df[~m], df[m], RS)}
        print(f"  LOEO {ev:<28} incid={r['incidentes_teste']:>4} R²(xgb)={r['r2_xgb']:.3f} "
              f"score xgb={r['score_xgb']:.1f} pert_min={r['score_pert_min']:.1f} ({time.time() - t0:.0f}s)")
        linhas.append(r)
    res = pd.DataFrame(linhas)
    res.to_csv(_arq("robustez_loeo.csv"), index=False, float_format="%.4f")
    return res


def sementes(grades: dict) -> pd.DataFrame:
    linhas = []
    for s in SEMENTES:
        df = pd.DataFrame(gerar_incidentes(grades, config.N_INCIDENTES, config.K_CANDIDATOS, s))
        tr, te = _split(df, s)
        r = {"semente": s, **rodada(tr, te, s)}
        print(f"  semente {s:>5}: R²(rf)={r['r2_rf']:.3f} R²(xgb)={r['r2_xgb']:.3f} "
              f"ganho xgb vs pert_min={r['ganho_xgb_vs_pert_min']:+.1f}")
        linhas.append(r)
    res = pd.DataFrame(linhas)
    res.to_csv(_arq("robustez_sementes.csv"), index=False, float_format="%.4f")
    resumo = res.drop(columns="semente").agg(["mean", "std"]).T
    resumo.to_csv(_arq("robustez_sementes_resumo.csv"), float_format="%.4f")
    return res


def ruido(grades: dict) -> pd.DataFrame:
    linhas = []
    for sd in RUIDOS:
        df = pd.DataFrame(gerar_incidentes(grades, config.N_INCIDENTES, config.K_CANDIDATOS, RS, ruido_sd=sd))
        tr, te = _split(df, RS)
        r = {"ruido_sd": sd, **rodada(tr, te, RS)}
        print(f"  ruído σ={sd:>4}: R²(xgb)={r['r2_xgb']:.3f} score xgb={r['score_xgb']:.1f} "
              f"pert_min={r['score_pert_min']:.1f} oráculo={r['score_oraculo']:.1f}")
        linhas.append(r)
    res = pd.DataFrame(linhas)
    res.to_csv(_arq("robustez_ruido.csv"), index=False, float_format="%.4f")
    return res


def limiar(df: pd.DataFrame) -> pd.DataFrame:
    r = rodada(*_split(df, RS), RS, limiares=LIMIARES)
    linhas = []
    for lim in LIMIARES:
        suf = f"_l{int(lim)}"
        linhas.append({"limiar": lim, "taxa_critico_candidatos": r[f"taxa_critico_candidatos{suf}"],
                       **{f"f1_{c}": r[f"f1_{c}{suf}"] for c in ("rf", "xgb", "pert_min")},
                       **{f"conflito_{CURTO[e]}": r[f"conflito_{CURTO[e]}{suf}"] for e in ESTRATEGIAS}})
    res = pd.DataFrame(linhas)
    res.to_csv(_arq("robustez_limiar.csv"), index=False, float_format="%.4f")
    print(res.round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------- figuras
def fig_loeo(res: pd.DataFrame, melhor: str):
    est = ["Baseline Gulosa", "Perturbação Mínima", melhor, "Oráculo"]
    res = res.sort_values("incidentes_teste", ascending=False)
    x = np.arange(len(res))
    w = 0.8 / len(est)
    # Tamanho pensado para a largura de texto do artigo SBC (~16 cm): fontes legíveis após a redução
    fig, ax = plt.subplots(figsize=(8, 2.9))
    for k, e in enumerate(est):
        ax.bar(x + k * w - 0.4 + w / 2, res[f"score_{CURTO[e]}"], w * 0.92, color=CORES[e], label=e)
    rotulos = [f"{textwrap.fill(ev, 13)}\nn={n}\nR²={r2:.2f}".replace(f"{r2:.2f}", f"{r2:.2f}".replace(".", ","))
               for ev, n, r2 in zip(res["evento"], res["incidentes_teste"], res[f"r2_{CURTO[melhor]}"])]
    ax.set_xticks(x, rotulos, fontsize=7)
    ax.set(ylabel="score realizado médio", ylim=(0, 118), yticks=range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, fontsize=7.5, loc="upper center", frameon=False)
    salvar(fig, config.FIG_DIR, "rob_01_loeo.png")


def fig_ruido(res: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for m in MODELOS:
        axes[0].plot(res["ruido_sd"], res[f"r2_{CURTO[m]}"], marker="o", color=CORES[m], label=m)
    axes[0].set(title="R² no teste × ruído do simulador", xlabel="σ do ruído", ylabel="R²", ylim=(0, 1))
    axes[0].legend()
    for e in ["Baseline Gulosa", "Perturbação Mínima", "Random Forest", "XGBoost", "Oráculo"]:
        axes[1].plot(res["ruido_sd"], res[f"score_{CURTO[e]}"], marker="o", color=CORES[e], label=e)
    axes[1].set(title="Score realizado da decisão × ruído", xlabel="σ do ruído", ylabel="score médio")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes:
        ax.set_xticks(res["ruido_sd"])
        ax.axvline(4, color=TEXTO2, lw=0.8, ls=":")
    salvar(fig, config.FIG_DIR, "rob_02_ruido.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--so", nargs="+", choices=["loeo", "sementes", "ruido", "limiar"],
                   default=["loeo", "sementes", "ruido", "limiar"])
    p.add_argument("--figuras", action="store_true", help="só redesenha as figuras a partir dos CSVs")
    a = p.parse_args()
    aplicar_estilo()
    melhor = _hiper()["selecionado_por_cv"]
    if a.figuras:
        fig_loeo(pd.read_csv(_arq("robustez_loeo.csv")), melhor)
        fig_ruido(pd.read_csv(_arq("robustez_ruido.csv")))
        return
    df = pd.read_csv(config.PROCESSED_FILE)
    grades = carregar_grades(config.BASE_EVENTS_FILE)
    pd.set_option("display.width", 200)
    if "loeo" in a.so:
        print("1) Leave-one-event-out")
        fig_loeo(loeo(df), melhor)
    if "sementes" in a.so:
        print("2) Sementes")
        res = sementes(grades)
        cols = ["r2_rf", "r2_xgb", "f1_xgb", "f1_pert_min", "score_gulosa", "score_pert_min",
                "score_xgb", "score_oraculo", "ganho_xgb_vs_pert_min", "conflito_pert_min", "conflito_xgb"]
        print(res[cols].agg(["mean", "std"]).round(3).T.to_string())
    if "ruido" in a.so:
        print("3) Ruído")
        fig_ruido(ruido(grades))
    if "limiar" in a.so:
        print("4) Limiar")
        limiar(df)


if __name__ == "__main__":
    main()
