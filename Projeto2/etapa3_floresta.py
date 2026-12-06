"""Mini-projeto II, etapa 3: floresta aleatória (RandomForestClassifier + RandomizedSearchCV).

    python Projeto2/etapa3_floresta.py

Usa a base da etapa 1 (mesma divisão, folds, subamostras e métricas do Projeto 1) e class_weight=None.
Para cada conjunto:
  1. RandomizedSearchCV (30 sorteios) de n_estimators, max_depth, max_features e min_samples_leaf;
  2. reajusta o melhor modelo no treino completo e mede treino e teste;
  3. curva F1/acurácia x número de árvores (treino, fora da amostra - OOB - e teste), com os demais
     hiperparâmetros fixos no melhor valor, e o ponto de saturação;
  4. importância dos atributos;
  5. instabilidade: 10 florestas com 5% das linhas removidas, como a árvore da etapa 2.
Saídas em Projeto2/saidas/ (prefixo floresta_).
"""
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from etapa1_preparacao import (CV, DATASETS, PASTA_SAIDAS, SCORING, SEMENTE, amostra_avaliacao_treino, amostra_busca,
                               dados, metricas, prep_arvores, salvar_csv, subamostra)
from etapa2_arvore import FRACAO_REMOVIDA, REPETICOES

ESPACO = {"n_estimators": [50, 100, 200, 300, 500],
          "max_depth": [8, 12, 16, 20, 24, None],
          "max_features": ["sqrt", "log2", 0.3, 0.5],
          "min_samples_leaf": [1, 2, 5, 10, 20]}
N_ITER = 30                                     # combinações sorteadas pelo RandomizedSearchCV
ARVORES = [1, 2, 5, 10, 20, 50, 100, 200, 300, 500]
TOLERANCIA = 0.005                              # "satura": não se afasta mais que isso do valor com 500 árvores
N_CURVA = None                                  # linhas do treino usadas na curva (None = treino completo)
CORES = {"treino": "#257de0", "OOB": "#00b894", "teste": "#f47230"}


# ---------------------------------------------------------------- 1. busca
def pipeline_floresta(X, **params):
    return Pipeline([("prep", prep_arvores(X)),
                     ("clf", RandomForestClassifier(random_state=SEMENTE, class_weight=None, **params))])


def buscar(X, y, espaco=ESPACO, n_iter=N_ITER, cv=CV):
    busca = RandomizedSearchCV(pipeline_floresta(X), {f"clf__{k}": v for k, v in espaco.items()},
                               n_iter=n_iter, scoring=SCORING, cv=cv, n_jobs=-1, random_state=SEMENTE,
                               return_train_score=True)
    t0 = time.perf_counter()
    busca.fit(X, y)
    return busca, time.perf_counter() - t0


def melhores_parametros(busca):
    return {k.removeprefix("clf__"): v for k, v in busca.best_params_.items()}


def tabela_busca(busca):
    r = busca.cv_results_
    tab = pd.DataFrame({k: [("sem limite" if v is None else v) for v in r[f"param_clf__{k}"]] for k in ESPACO})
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
        "treino": metricas(y_aval, final.predict(X_aval)), "teste": metricas(y_te, pred_te),
        "pred_teste": pred_te, "matriz_confusao": confusion_matrix(y_te, pred_te),
        "profundidade_media": float(np.mean([a.get_depth() for a in final["clf"].estimators_])),
        "folhas_media": float(np.mean([a.get_n_leaves() for a in final["clf"].estimators_])),
        "tempo_treino_s": t_treino, "tempo_predicao_s": t_predicao,
    }


def tabela_metricas(r, t_busca):
    return pd.DataFrame([{"modelo": "Floresta aleatória",
                          **{f"{k}_teste": v for k, v in r["teste"].items()},
                          **{f"{k}_treino": v for k, v in r["treino"].items()},
                          "f1_validacao": r["f1_validacao"], "parametros": r["parametros"],
                          "profundidade_media": r["profundidade_media"], "folhas_media": r["folhas_media"],
                          "tempo_busca_s": t_busca, "tempo_treino_s": r["tempo_treino_s"],
                          "tempo_predicao_s": r["tempo_predicao_s"]}])


# ---------------------------------------------------------------- 3. curva x número de árvores
def previsao_oob(clf):
    """Classe prevista fora da amostra (OOB) e máscara das linhas que já têm previsão OOB."""
    decisao = clf.oob_decision_function_
    valida = ~np.isnan(decisao).any(axis=1) & (np.nan_to_num(decisao).sum(axis=1) > 0)
    return np.argmax(np.nan_to_num(decisao), axis=1), valida


def curva_arvores(parametros, X_tr, y_tr, X_te, y_te, X_aval, y_aval, arvores=ARVORES):
    """Floresta que cresce com warm_start (as árvores anteriores são mantidas), medida a cada tamanho."""
    p = {k: v for k, v in parametros.items() if k != "n_estimators"}
    modelo = pipeline_floresta(X_tr, warm_start=True, oob_score=True, n_jobs=-1, **p)
    linhas = []
    for n in arvores:
        modelo["clf"].set_params(n_estimators=n)
        with warnings.catch_warnings():   # com poucas árvores, algumas linhas ainda não têm previsão OOB
            warnings.simplefilter("ignore")
            modelo.fit(X_tr, y_tr)
        pred_oob, valida = previsao_oob(modelo["clf"])
        pred_te, pred_aval = modelo.predict(X_te), modelo.predict(X_aval)
        linhas.append({
            "n_arvores": n,
            "f1_treino": f1_score(y_aval, pred_aval, average="macro", zero_division=0),
            "f1_oob": f1_score(y_tr[valida], pred_oob[valida], average="macro", zero_division=0),
            "f1_teste": f1_score(y_te, pred_te, average="macro", zero_division=0),
            "acuracia_treino": accuracy_score(y_aval, pred_aval),
            "acuracia_oob": accuracy_score(y_tr[valida], pred_oob[valida]),
            "acuracia_teste": accuracy_score(y_te, pred_te),
            "fracao_com_oob": float(valida.mean()),
        })
    return pd.DataFrame(linhas)


def saturacao(n_arvores, valores, tolerancia=TOLERANCIA):
    """Menor número de árvores a partir do qual a métrica fica a até `tolerancia` do valor final."""
    valores = np.asarray(valores, dtype=float)
    fora = np.abs(valores - valores[-1]) > tolerancia
    ultimo_fora = np.flatnonzero(fora).max() if fora.any() else -1
    return list(n_arvores)[ultimo_fora + 1]


def figura_curva(curvas, caminho):
    fig, eixos = plt.subplots(1, len(curvas), figsize=(10, 3.6))
    for ax, (nome, curva) in zip(np.atleast_1d(eixos), curvas.items()):
        for serie, rotulo in (("treino", "treino"), ("oob", "OOB"), ("teste", "teste")):
            ax.plot(curva["n_arvores"], curva[f"f1_{serie}"], "-o", ms=3.5, color=CORES[rotulo], label=rotulo)
        n_sat = saturacao(curva["n_arvores"], curva["f1_teste"])
        ax.axvline(n_sat, color="#666666", ls="--", lw=1)
        ax.text(n_sat * 1.08, ax.get_ylim()[0] + 0.02, f"satura em {n_sat}", color="#666666", fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks(ARVORES, [str(n) for n in ARVORES], fontsize=8)
        ax.minorticks_off()
        ax.set_title(nome, fontsize=10, color="#191919")
        ax.set_xlabel("número de árvores (escala log)", color="#666666")
        ax.grid(axis="y", color="#e7e7e7")
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color("#c2c2c2")
    np.atleast_1d(eixos)[0].set_ylabel("F1 macro", color="#666666")
    np.atleast_1d(eixos)[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Floresta aleatória: F1 macro por número de árvores "
                 f"(tracejado = satura no teste, tolerância {TOLERANCIA})", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------- 4. importância
def importancias(modelo):
    imp = pd.DataFrame({"atributo": modelo["prep"].get_feature_names_out(),
                        "importancia": modelo["clf"].feature_importances_})
    return imp[imp["importancia"] > 0].sort_values("importancia", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 5. instabilidade
def instabilidade(X, y, X_te, parametros, repeticoes=REPETICOES, fracao=FRACAO_REMOVIDA):
    """Mesmo experimento da etapa 2: floresta de referência x florestas com uma fração das linhas removida."""
    ref = pipeline_floresta(X, n_jobs=-1, **parametros).fit(X, y)
    pred_ref = ref.predict(X_te)
    rng = np.random.default_rng(SEMENTE)
    n_manter = len(y) - round(fracao * len(y))
    linhas = []
    for i in range(1, repeticoes + 1):
        idx = np.sort(rng.choice(len(y), n_manter, replace=False))
        m = pipeline_floresta(X, n_jobs=-1, **parametros).fit(X.iloc[idx], y[idx])
        linhas.append({"repeticao": i, "linhas_usadas": n_manter,
                       "discordancia_teste": float(np.mean(m.predict(X_te) != pred_ref))})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- execução
def rodar(nome):
    X_tr, X_te, y_tr, y_te, classes = dados(nome)
    X_busca, y_busca = amostra_busca(X_tr, y_tr)
    X_aval, y_aval = amostra_avaliacao_treino(X_tr, y_tr)

    busca, t_busca = buscar(X_busca, y_busca)
    tabela = tabela_busca(busca)
    final, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te, X_aval, y_aval)
    imp = importancias(final)
    del final                                       # libera memória antes da curva
    X_curva, y_curva = subamostra(X_tr, y_tr, N_CURVA)
    curva = curva_arvores(r["parametros"], X_curva, y_curva, X_te, y_te, X_aval, y_aval)
    instab = instabilidade(X_busca, y_busca, X_te, r["parametros"])

    salvar_csv(tabela.round(4), PASTA_SAIDAS / f"floresta_{nome}_busca.csv")
    salvar_csv(tabela_metricas(r, t_busca).round(4), PASTA_SAIDAS / f"floresta_{nome}_metricas.csv")
    salvar_csv(curva.round(4), PASTA_SAIDAS / f"floresta_{nome}_curva_arvores.csv")
    salvar_csv(imp.round(4), PASTA_SAIDAS / f"floresta_{nome}_importancias.csv")
    salvar_csv(instab.round(4), PASTA_SAIDAS / f"floresta_{nome}_instabilidade.csv")
    joblib.dump({**r, "classes": classes, "y_teste": y_te, "tempo_busca_s": t_busca,
                 "linhas_curva": len(y_curva)}, PASTA_SAIDAS / f"floresta_{nome}_resultados.joblib")

    arvore_instab = pd.read_csv(PASTA_SAIDAS / f"arvore_{nome}_instabilidade.csv", sep=";", decimal=",")
    print(f"\n=== {nome} ===")
    print(f"busca: {N_ITER} combinações sorteadas x 5 folds em {len(y_busca)} linhas ({t_busca:.0f} s)")
    print(f"melhores hiperparâmetros: {r['parametros']} | F1 validação = {r['f1_validacao']:.3f}")
    print(f"floresta final: profundidade média {r['profundidade_media']:.1f}, {r['folhas_media']:.0f} folhas por árvore, "
          f"treino em {r['tempo_treino_s']:.1f} s")
    print(pd.DataFrame({"treino": r["treino"], "teste": r["teste"]}).T.round(3).to_string())
    print("matriz de confusão (teste; linhas = real, colunas = previsto):")
    print(pd.DataFrame(r["matriz_confusao"], index=classes, columns=classes).to_string())
    print(f"curva x número de árvores ({len(y_curva)} linhas de treino):")
    print(curva.round(3).to_string(index=False))
    print(f"satura (F1, tolerância {TOLERANCIA}): teste em {saturacao(curva['n_arvores'], curva['f1_teste'])} árvores, "
          f"OOB em {saturacao(curva['n_arvores'], curva['f1_oob'])}")
    print("atributos mais importantes: "
          + ", ".join(f"{a} ({v:.2f})" for a, v in imp.head(5).itertuples(index=False)))
    print(f"instabilidade (discordância no teste, {REPETICOES} repetições sem {FRACAO_REMOVIDA:.0%} das linhas): "
          f"floresta {instab['discordancia_teste'].mean():.1%} (máx. {instab['discordancia_teste'].max():.1%}) | "
          f"árvore da etapa 2 {arvore_instab['discordancia_teste'].mean():.1%}")
    return curva


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    PASTA_SAIDAS.mkdir(exist_ok=True)
    curvas = {nome: rodar(nome) for nome in DATASETS}
    figura_curva(curvas, PASTA_SAIDAS / "floresta_n_arvores.svg")
    print(f"\nSaídas em {PASTA_SAIDAS} (prefixo floresta_)")


if __name__ == "__main__":
    main()
