"""Mini-projeto II, etapa 4: XGBoost (XGBClassifier + RandomizedSearchCV) e comparação com a floresta.

    python Projeto2/etapa4_xgboost.py      (rode antes a etapa 3: a comparação lê os resultados da floresta)

Usa a base da etapa 1 (mesma divisão, folds, subamostras e métricas do Projeto 1), sem pesos por classe.
Para cada conjunto:
  1. RandomizedSearchCV (30 sorteios, como a floresta) de n_estimators, learning_rate, max_depth e subsample;
  2. reajusta o melhor modelo no treino completo e mede treino e teste;
  3. curva F1/acurácia x número de rodadas, com as primeiras rodadas do próprio modelo final (sem novo treino);
  4. importância dos atributos;
  5. comparação com a melhor floresta: métricas, custo de treino e significância (McNemar e bootstrap do F1,
     a mesma função do Projeto 1).
Saídas em Projeto2/saidas/ (prefixo xgb_).
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from etapa1_preparacao import (CV, DATASETS, PASTA_SAIDAS, SCORING, SEMENTE, amostra_avaliacao_treino, amostra_busca,
                               dados, metricas, prep_arvores, salvar_csv)
from etapa3_floresta import N_ITER
from projeto1 import comparar   # McNemar exato + bootstrap pareado da diferença de F1 macro (Projeto 1)

ESPACO = {"n_estimators": [100, 200, 300, 500, 800],
          "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
          "max_depth": [3, 4, 5, 6, 8, 10],
          "subsample": [0.6, 0.7, 0.8, 0.9, 1.0]}
RODADAS = [1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 800]
CORES = {"treino": "#257de0", "teste": "#f47230"}


# ---------------------------------------------------------------- 1. busca
def pipeline_xgb(X, **params):
    params = {"n_jobs": 1, **params}   # na busca, o paralelismo fica no RandomizedSearchCV
    return Pipeline([("prep", prep_arvores(X)),
                     ("clf", XGBClassifier(tree_method="hist", random_state=SEMENTE, verbosity=0, **params))])


def buscar(X, y, espaco=ESPACO, n_iter=N_ITER, cv=CV):
    busca = RandomizedSearchCV(pipeline_xgb(X), {f"clf__{k}": v for k, v in espaco.items()},
                               n_iter=n_iter, scoring=SCORING, cv=cv, n_jobs=-1, random_state=SEMENTE,
                               return_train_score=True)
    t0 = time.perf_counter()
    busca.fit(X, y)
    return busca, time.perf_counter() - t0


def melhores_parametros(busca):
    return {k.removeprefix("clf__"): (v.item() if hasattr(v, "item") else v) for k, v in busca.best_params_.items()}


def tabela_busca(busca):
    r = busca.cv_results_
    tab = pd.DataFrame({k: list(r[f"param_clf__{k}"]) for k in ESPACO})
    tab["f1_treino_medio"] = r["mean_train_score"]
    tab["f1_validacao_medio"] = r["mean_test_score"]
    tab["f1_validacao_desvio"] = r["std_test_score"]
    tab["tempo_ajuste_medio_s"] = r["mean_fit_time"]
    tab["posicao"] = r["rank_test_score"]
    return tab.sort_values("posicao", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- 2. modelo final
def ajustar_final(busca, X_tr, y_tr, X_te, y_te, X_aval, y_aval):
    final = clone(busca.best_estimator_)
    final["clf"].set_params(n_jobs=-1)
    t0 = time.perf_counter()
    final.fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred_te = final.predict(X_te)
    t_predicao = time.perf_counter() - t0
    return final, {
        "parametros": melhores_parametros(busca), "f1_validacao": busca.best_score_,
        "tempo_ajuste_cv_s": float(busca.cv_results_["mean_fit_time"][busca.best_index_]),
        "treino": metricas(y_aval, final.predict(X_aval)), "teste": metricas(y_te, pred_te),
        "pred_teste": pred_te, "matriz_confusao": confusion_matrix(y_te, pred_te),
        "tempo_treino_s": t_treino, "tempo_predicao_s": t_predicao,
    }


def tabela_metricas(r, t_busca):
    return pd.DataFrame([{"modelo": "XGBoost",
                          **{f"{k}_teste": v for k, v in r["teste"].items()},
                          **{f"{k}_treino": v for k, v in r["treino"].items()},
                          "f1_validacao": r["f1_validacao"], "parametros": r["parametros"],
                          "tempo_busca_s": t_busca, "tempo_ajuste_cv_s": r["tempo_ajuste_cv_s"],
                          "tempo_treino_s": r["tempo_treino_s"], "tempo_predicao_s": r["tempo_predicao_s"]}])


# ---------------------------------------------------------------- 3. curva x número de rodadas
def rodadas_da_curva(n_estimators, rodadas=RODADAS):
    return sorted({n for n in rodadas if n <= n_estimators} | {n_estimators})


def curva_rodadas(modelo, X_te, y_te, X_aval, y_aval):
    """Métricas usando só as n primeiras rodadas do modelo já treinado (iteration_range)."""
    clf = modelo["clf"]
    Z_te, Z_aval = modelo["prep"].transform(X_te), modelo["prep"].transform(X_aval)
    linhas = []
    for n in rodadas_da_curva(clf.get_params()["n_estimators"]):
        p_te, p_aval = clf.predict(Z_te, iteration_range=(0, n)), clf.predict(Z_aval, iteration_range=(0, n))
        linhas.append({"n_rodadas": n,
                       "f1_treino": f1_score(y_aval, p_aval, average="macro", zero_division=0),
                       "f1_teste": f1_score(y_te, p_te, average="macro", zero_division=0),
                       "acuracia_treino": accuracy_score(y_aval, p_aval),
                       "acuracia_teste": accuracy_score(y_te, p_te)})
    return pd.DataFrame(linhas)


def figura_rodadas(curvas, caminho):
    fig, eixos = plt.subplots(2, len(curvas), figsize=(10, 6), squeeze=False)
    for j, (nome, curva) in enumerate(curvas.items()):
        for i, (metrica, rotulo) in enumerate((("f1", "F1 macro"), ("acuracia", "acurácia"))):
            ax = eixos[i, j]
            for serie in ("treino", "teste"):
                ax.plot(curva["n_rodadas"], curva[f"{metrica}_{serie}"], "-o", ms=3.5, color=CORES[serie],
                        label=serie)
            ax.set_xscale("log")
            ax.set_xticks(curva["n_rodadas"], [str(n) for n in curva["n_rodadas"]], fontsize=8)
            ax.minorticks_off()
            ax.grid(axis="y", color="#e7e7e7")
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color("#c2c2c2")
            if i == 0:
                ax.set_title(nome, fontsize=10, color="#191919")
            if i == 1:
                ax.set_xlabel("número de rodadas (escala log)", color="#666666")
            if j == 0:
                ax.set_ylabel(rotulo, color="#666666")
    eixos[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("XGBoost: métricas usando as primeiras n rodadas do modelo final", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------- 4. importância
def importancias(modelo):
    imp = pd.DataFrame({"atributo": modelo["prep"].get_feature_names_out(),
                        "importancia": modelo["clf"].feature_importances_})
    return imp[imp["importancia"] > 0].sort_values("importancia", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 5. comparação com a floresta
def comparar_com_floresta(nome, r_xgb, y_te, k):
    """Uma linha por modelo (métricas e custos) + a significância XGBoost - floresta."""
    flor = joblib.load(PASTA_SAIDAS / f"floresta_{nome}_resultados.joblib")
    busca_flor = pd.read_csv(PASTA_SAIDAS / f"floresta_{nome}_busca.csv", sep=";", decimal=",")
    assert np.array_equal(flor["y_teste"], y_te), "floresta e XGBoost precisam do mesmo conjunto de teste"
    linhas = []
    for modelo, r, t_cv in (("Floresta aleatória", flor, float(busca_flor["tempo_ajuste_medio_s"].iloc[0])),
                            ("XGBoost", r_xgb, r_xgb["tempo_ajuste_cv_s"])):
        linhas.append({"conjunto": nome, "modelo": modelo,
                       **{f"{m}_teste": v for m, v in r["teste"].items()},
                       "f1_treino": r["treino"]["f1"], "f1_validacao": r["f1_validacao"],
                       "tempo_ajuste_cv_s": t_cv, "tempo_treino_s": r["tempo_treino_s"],
                       "tempo_predicao_s": r["tempo_predicao_s"], "tempo_busca_s": r["tempo_busca_s"]})
    p, (inf, sup) = comparar(y_te, r_xgb["pred_teste"], flor["pred_teste"], k)
    sig = {"conjunto": nome, "dif_f1_xgb_menos_floresta": r_xgb["teste"]["f1"] - flor["teste"]["f1"],
           "ic95_inf": inf, "ic95_sup": sup,
           "dif_acuracia_xgb_menos_floresta": r_xgb["teste"]["acuracia"] - flor["teste"]["acuracia"],
           "p_mcnemar": p}
    return pd.DataFrame(linhas), sig


# ---------------------------------------------------------------- execução
def rodar(nome):
    X_tr, X_te, y_tr, y_te, classes = dados(nome)
    X_busca, y_busca = amostra_busca(X_tr, y_tr)
    X_aval, y_aval = amostra_avaliacao_treino(X_tr, y_tr)

    busca, t_busca = buscar(X_busca, y_busca)
    tabela = tabela_busca(busca)
    final, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te, X_aval, y_aval)
    r["tempo_busca_s"] = t_busca
    curva = curva_rodadas(final, X_te, y_te, X_aval, y_aval)
    imp = importancias(final)
    comp, sig = comparar_com_floresta(nome, r, y_te, len(classes))

    salvar_csv(tabela.round(4), PASTA_SAIDAS / f"xgb_{nome}_busca.csv")
    salvar_csv(tabela_metricas(r, t_busca).round(4), PASTA_SAIDAS / f"xgb_{nome}_metricas.csv")
    salvar_csv(curva.round(4), PASTA_SAIDAS / f"xgb_{nome}_curva_rodadas.csv")
    salvar_csv(imp.round(4), PASTA_SAIDAS / f"xgb_{nome}_importancias.csv")
    joblib.dump({**r, "classes": classes, "y_teste": y_te}, PASTA_SAIDAS / f"xgb_{nome}_resultados.joblib")

    print(f"\n=== {nome} ===")
    print(f"busca: {N_ITER} combinações sorteadas x 5 folds em {len(y_busca)} linhas ({t_busca:.0f} s)")
    print(f"melhores hiperparâmetros: {r['parametros']} | F1 validação = {r['f1_validacao']:.3f}")
    print(f"treino final em {r['tempo_treino_s']:.1f} s")
    print(pd.DataFrame({"treino": r["treino"], "teste": r["teste"]}).T.round(3).to_string())
    print("matriz de confusão (teste; linhas = real, colunas = previsto):")
    print(pd.DataFrame(r["matriz_confusao"], index=classes, columns=classes).to_string())
    print("curva x número de rodadas:")
    print(curva.round(3).to_string(index=False))
    print("atributos mais importantes: "
          + ", ".join(f"{a} ({v:.2f})" for a, v in imp.head(5).itertuples(index=False)))
    print("XGBoost x floresta:")
    print(comp.drop(columns="conjunto").set_index("modelo").T.round(3).to_string())
    print(f"diferença de F1 (XGBoost - floresta) = {sig['dif_f1_xgb_menos_floresta']:+.3f}, "
          f"IC 95% [{sig['ic95_inf']:+.3f}; {sig['ic95_sup']:+.3f}] | "
          f"diferença de acurácia = {sig['dif_acuracia_xgb_menos_floresta']:+.3f}, McNemar p = {sig['p_mcnemar']:.3g}")
    return curva, comp, sig


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    PASTA_SAIDAS.mkdir(exist_ok=True)
    curvas, comps, sigs = {}, [], []
    for nome in DATASETS:
        curvas[nome], comp, sig = rodar(nome)
        comps.append(comp)
        sigs.append(sig)
    salvar_csv(pd.concat(comps, ignore_index=True).round(4), PASTA_SAIDAS / "xgb_vs_floresta.csv")
    salvar_csv(pd.DataFrame(sigs).round(4), PASTA_SAIDAS / "xgb_vs_floresta_significancia.csv")
    figura_rodadas(curvas, PASTA_SAIDAS / "xgb_n_rodadas.svg")
    print(f"\nSaídas em {PASTA_SAIDAS} (prefixo xgb_)")


if __name__ == "__main__":
    main()
