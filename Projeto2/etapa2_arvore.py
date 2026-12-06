"""Mini-projeto II, etapa 2: árvore de decisão (DecisionTreeClassifier + GridSearchCV).

    python Projeto2/etapa2_arvore.py

Usa a base da etapa 1 (mesma divisão, folds, subamostras e métricas do Projeto 1) e class_weight=None,
como no Projeto 1. Para cada conjunto:
  1. busca criterion x max_depth x min_samples_leaf com GridSearchCV na subamostra de busca do treino;
  2. reajusta o melhor modelo no treino completo e mede treino e teste;
  3. curva F1 x max_depth (treino e validação), a partir da própria busca;
  4. estrutura (3 primeiros níveis) e importância dos atributos;
  5. instabilidade: reajusta a melhor árvore removendo 5% das linhas, 10 vezes.
Saídas em Projeto2/saidas/ (prefixo arvore_).
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from etapa1_preparacao import (CV, DATASETS, PASTA_SAIDAS, SCORING, SEMENTE, amostra_avaliacao_treino, amostra_busca,
                               dados, metricas, prep_arvores, salvar_csv)

GRADE = {"criterion": ["gini", "entropy"],
         "max_depth": [2, 4, 6, 8, 10, 12, 15, 20, None],
         "min_samples_leaf": [1, 20, 100]}
NIVEIS_ESTRUTURA = 3      # níveis da árvore mostrados em texto e comparados na instabilidade
REPETICOES = 10           # perturbações no experimento de instabilidade
FRACAO_REMOVIDA = 0.05    # cada perturbação descarta 5% das linhas da subamostra de busca
CORES = {"treino": "#257de0", "validação": "#f47230"}


# ---------------------------------------------------------------- 1. busca
def pipeline_arvore(X, **params):
    return Pipeline([("prep", prep_arvores(X)),
                     ("clf", DecisionTreeClassifier(random_state=SEMENTE, class_weight=None, **params))])


def buscar(X, y, grade=GRADE, cv=CV):
    busca = GridSearchCV(pipeline_arvore(X), {f"clf__{k}": v for k, v in grade.items()},
                         scoring=SCORING, cv=cv, n_jobs=-1, return_train_score=True)
    t0 = time.perf_counter()
    busca.fit(X, y)
    return busca, time.perf_counter() - t0


def melhores_parametros(busca):
    return {k.removeprefix("clf__"): v for k, v in busca.best_params_.items()}


def tabela_busca(busca):
    """Uma linha por combinação: F1 médio de treino e de validação nos 5 folds."""
    r = busca.cv_results_
    return pd.DataFrame({
        "criterion": list(r["param_clf__criterion"]),
        "max_depth": [("sem limite" if d is None else int(d)) for d in r["param_clf__max_depth"]],
        "min_samples_leaf": [int(v) for v in r["param_clf__min_samples_leaf"]],
        "f1_treino_medio": r["mean_train_score"],
        "f1_validacao_medio": r["mean_test_score"],
        "f1_validacao_desvio": r["std_test_score"],
        "posicao": r["rank_test_score"],
    }).sort_values("posicao", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- 2. modelo final
def ajustar_final(busca, X_tr, y_tr, X_te, y_te, X_aval, y_aval):
    final = clone(busca.best_estimator_)
    t0 = time.perf_counter()
    final.fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred_te = final.predict(X_te)
    t_predicao = time.perf_counter() - t0
    arvore = final["clf"]
    return final, {
        "parametros": melhores_parametros(busca), "f1_validacao": busca.best_score_,
        "treino": metricas(y_aval, final.predict(X_aval)), "teste": metricas(y_te, pred_te),
        "pred_teste": pred_te, "matriz_confusao": confusion_matrix(y_te, pred_te),
        "profundidade": arvore.get_depth(), "folhas": arvore.get_n_leaves(),
        "tempo_treino_s": t_treino, "tempo_predicao_s": t_predicao,
    }


def tabela_metricas(r, t_busca):
    linha = {"modelo": "Árvore de decisão",
             **{f"{k}_teste": v for k, v in r["teste"].items()},
             **{f"{k}_treino": v for k, v in r["treino"].items()},
             "f1_validacao": r["f1_validacao"], "parametros": r["parametros"],
             "profundidade": r["profundidade"], "folhas": r["folhas"],
             "tempo_busca_s": t_busca, "tempo_treino_s": r["tempo_treino_s"],
             "tempo_predicao_s": r["tempo_predicao_s"]}
    return pd.DataFrame([linha])


# ---------------------------------------------------------------- 3. curva de profundidade
def curva_profundidade(tabela, parametros):
    """F1 de treino e validação por max_depth, com criterion e min_samples_leaf no melhor valor."""
    sel = tabela[(tabela["criterion"] == parametros["criterion"])
                 & (tabela["min_samples_leaf"] == parametros["min_samples_leaf"])]
    ordem = [("sem limite" if d is None else d) for d in GRADE["max_depth"]]
    sel = sel.set_index("max_depth").loc[ordem].reset_index()
    return sel[["max_depth", "f1_treino_medio", "f1_validacao_medio", "f1_validacao_desvio"]]


def figura_profundidade(curvas, melhores, caminho):
    fig, eixos = plt.subplots(1, len(curvas), figsize=(10, 3.6), sharey=True)
    for ax, (nome, curva) in zip(np.atleast_1d(eixos), curvas.items()):
        x = np.arange(len(curva))
        ax.plot(x, curva["f1_treino_medio"], "-o", color=CORES["treino"], ms=4, label="treino (média dos folds)")
        ax.plot(x, curva["f1_validacao_medio"], "-o", color=CORES["validação"], ms=4,
                label="validação (média dos folds)")
        ax.fill_between(x, curva["f1_validacao_medio"] - curva["f1_validacao_desvio"],
                        curva["f1_validacao_medio"] + curva["f1_validacao_desvio"],
                        color=CORES["validação"], alpha=0.15, lw=0)
        p = melhores[nome]
        escolhida = list(curva["max_depth"]).index("sem limite" if p["max_depth"] is None else p["max_depth"])
        ax.axvline(escolhida, color="#666666", ls="--", lw=1)
        ax.set_xticks(x, [str(d) if d != "sem limite" else "sem\nlimite" for d in curva["max_depth"]])
        ax.set_title(f"{nome}\n{p['criterion']}, min_samples_leaf = {p['min_samples_leaf']}",
                     fontsize=10, color="#191919")
        ax.set_xlabel("max_depth", color="#666666")
        ax.grid(axis="y", color="#e7e7e7")
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color("#c2c2c2")
    eixos[0].set_ylabel("F1 macro", color="#666666")
    eixos[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Árvore de decisão: F1 macro por profundidade (tracejado = profundidade escolhida)", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ---------------------------------------------------------------- 4. estrutura
def estrutura(modelo, classes, niveis=NIVEIS_ESTRUTURA):
    nomes = list(modelo["prep"].get_feature_names_out())
    return export_text(modelo["clf"], feature_names=nomes, class_names=list(classes), max_depth=niveis - 1,
                       decimals=2)


def importancias(modelo):
    nomes = modelo["prep"].get_feature_names_out()
    imp = pd.DataFrame({"atributo": nomes, "importancia": modelo["clf"].feature_importances_})
    return imp[imp["importancia"] > 0].sort_values("importancia", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 5. instabilidade
def atributos_nos_niveis(modelo, niveis=NIVEIS_ESTRUTURA):
    """Atributos usados nas divisões dos primeiros níveis (raiz = nível 1)."""
    arvore, nomes = modelo["clf"].tree_, modelo["prep"].get_feature_names_out()
    usados, pilha = set(), [(0, 1)]
    while pilha:
        no, nivel = pilha.pop()
        if arvore.feature[no] < 0 or nivel > niveis:   # folha ou abaixo dos níveis comparados
            continue
        usados.add(nomes[arvore.feature[no]])
        pilha += [(arvore.children_left[no], nivel + 1), (arvore.children_right[no], nivel + 1)]
    return usados


def raiz(modelo):
    arvore = modelo["clf"].tree_
    return modelo["prep"].get_feature_names_out()[arvore.feature[0]] if arvore.feature[0] >= 0 else "(folha)"


def instabilidade(X, y, X_te, parametros, repeticoes=REPETICOES, fracao=FRACAO_REMOVIDA):
    """Árvore de referência (subamostra inteira) x árvores com uma fração das linhas removida."""
    ref = pipeline_arvore(X, **parametros).fit(X, y)
    pred_ref, niveis_ref = ref.predict(X_te), atributos_nos_niveis(ref)
    rng = np.random.default_rng(SEMENTE)
    n_manter = len(y) - round(fracao * len(y))
    linhas = []
    for i in range(1, repeticoes + 1):
        idx = np.sort(rng.choice(len(y), n_manter, replace=False))
        m = pipeline_arvore(X, **parametros).fit(X.iloc[idx], y[idx])
        niveis = atributos_nos_niveis(m)
        linhas.append({
            "repeticao": i, "linhas_usadas": n_manter,
            "raiz": raiz(m), "raiz_igual": raiz(m) == raiz(ref),
            "jaccard_niveis": len(niveis & niveis_ref) / len(niveis | niveis_ref),
            "discordancia_teste": float(np.mean(m.predict(X_te) != pred_ref)),
            "profundidade": m["clf"].get_depth(), "folhas": m["clf"].get_n_leaves(),
        })
    resumo = {"raiz_referencia": raiz(ref), "profundidade_referencia": ref["clf"].get_depth(),
              "folhas_referencia": ref["clf"].get_n_leaves()}
    return pd.DataFrame(linhas), resumo


# ---------------------------------------------------------------- execução
def rodar(nome):
    X_tr, X_te, y_tr, y_te, classes = dados(nome)
    X_busca, y_busca = amostra_busca(X_tr, y_tr)
    X_aval, y_aval = amostra_avaliacao_treino(X_tr, y_tr)

    busca, t_busca = buscar(X_busca, y_busca)
    tabela = tabela_busca(busca)
    final, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te, X_aval, y_aval)
    curva = curva_profundidade(tabela, r["parametros"])
    instab, resumo_instab = instabilidade(X_busca, y_busca, X_te, r["parametros"])

    salvar_csv(tabela.round(4), PASTA_SAIDAS / f"arvore_{nome}_busca.csv")
    salvar_csv(tabela_metricas(r, t_busca).round(4), PASTA_SAIDAS / f"arvore_{nome}_metricas.csv")
    salvar_csv(importancias(final).round(4), PASTA_SAIDAS / f"arvore_{nome}_importancias.csv")
    salvar_csv(instab.round(4), PASTA_SAIDAS / f"arvore_{nome}_instabilidade.csv")
    (PASTA_SAIDAS / f"arvore_{nome}_estrutura.txt").write_text(estrutura(final, classes), encoding="utf-8")
    joblib.dump({**r, "classes": classes, "y_teste": y_te, "tempo_busca_s": t_busca,
                 "instabilidade": resumo_instab}, PASTA_SAIDAS / f"arvore_{nome}_resultados.joblib")

    print(f"\n=== {nome} ===")
    print(f"busca: {len(tabela)} combinações x 5 folds em {len(y_busca)} linhas ({t_busca:.1f} s)")
    print(f"melhores hiperparâmetros: {r['parametros']} | F1 validação = {r['f1_validacao']:.3f}")
    print(f"árvore final: profundidade {r['profundidade']}, {r['folhas']} folhas, treino em {r['tempo_treino_s']:.2f} s")
    comp = pd.DataFrame({"treino": r["treino"], "teste": r["teste"]}).T
    print(comp.round(3).to_string())
    print("matriz de confusão (teste; linhas = real, colunas = previsto):")
    print(pd.DataFrame(r["matriz_confusao"], index=classes, columns=classes).to_string())
    print("curva de profundidade:")
    print(curva.round(3).to_string(index=False))
    print(f"atributos mais importantes: "
          + ", ".join(f"{a} ({v:.2f})" for a, v in importancias(final).head(5).itertuples(index=False)))
    print(f"instabilidade ({REPETICOES} árvores com {FRACAO_REMOVIDA:.0%} das linhas removidas; "
          f"raiz de referência: {resumo_instab['raiz_referencia']}):")
    print(f"  raiz igual em {instab['raiz_igual'].sum()}/{len(instab)} | "
          f"Jaccard dos atributos nos {NIVEIS_ESTRUTURA} primeiros níveis: média {instab['jaccard_niveis'].mean():.2f} "
          f"(mín. {instab['jaccard_niveis'].min():.2f}) | "
          f"discordância no teste: média {instab['discordancia_teste'].mean():.1%} "
          f"(máx. {instab['discordancia_teste'].max():.1%})")
    return curva, r["parametros"]


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    PASTA_SAIDAS.mkdir(exist_ok=True)
    curvas, melhores = {}, {}
    for nome in DATASETS:
        curvas[nome], melhores[nome] = rodar(nome)
    figura_profundidade(curvas, melhores, PASTA_SAIDAS / "arvore_profundidade.svg")
    print(f"\nSaídas em {PASTA_SAIDAS} (prefixo arvore_)")


if __name__ == "__main__":
    main()
