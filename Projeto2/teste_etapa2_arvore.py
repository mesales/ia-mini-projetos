"""Testes da etapa 2 do Projeto 2.   python Projeto2/teste_etapa2_arvore.py

Os primeiros testes usam dados pequenos e sintéticos; os últimos conferem os arquivos gravados por
python Projeto2/etapa2_arvore.py (rode a etapa antes).
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from etapa1_preparacao import CV, N_BUSCA, PASTA_SAIDAS
from etapa2_arvore import (GRADE, atributos_nos_niveis, buscar, curva_profundidade, instabilidade, melhores_parametros,
                           pipeline_arvore, raiz, tabela_busca)


def dados_sinteticos(n=200, semente=0):
    rng = np.random.default_rng(semente)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "cor": rng.choice(["x", "y"], n)})
    y = ((X["a"] + 0.3 * rng.normal(size=n)) > 0).astype(int).to_numpy()
    return X, y


def teste_grade_tem_os_hiperparametros_obrigatorios():
    assert {"criterion", "max_depth"} <= set(GRADE)
    assert set(GRADE["criterion"]) == {"gini", "entropy"} and None in GRADE["max_depth"]


def teste_arvore_profunda_memoriza_o_treino():
    X, y = dados_sinteticos()
    y_ruido = y.copy()
    y_ruido[::7] = 1 - y_ruido[::7]                        # rótulos trocados: só dá para acertar memorizando
    livre = pipeline_arvore(X).fit(X, y_ruido)                       # max_depth=None, min_samples_leaf=1
    rasa = pipeline_arvore(X, max_depth=2).fit(X, y_ruido)
    assert np.mean(livre.predict(X) == y_ruido) == 1.0
    assert np.mean(rasa.predict(X) == y_ruido) < 1.0


def teste_busca_e_tabela_em_dados_pequenos():
    X, y = dados_sinteticos()
    grade = {"criterion": ["gini", "entropy"], "max_depth": [2, None], "min_samples_leaf": [1, 20]}
    busca, _ = buscar(X, y, grade=grade, cv=StratifiedKFold(5))
    tab = tabela_busca(busca)
    assert len(tab) == 8 and tab["posicao"].iloc[0] == 1
    assert np.isclose(tab["f1_validacao_medio"].iloc[0], busca.best_score_)
    assert "sem limite" in set(tab["max_depth"])
    assert set(melhores_parametros(busca)) == {"criterion", "max_depth", "min_samples_leaf"}


def teste_niveis_e_raiz():
    X, y = dados_sinteticos()
    m = pipeline_arvore(X, max_depth=1).fit(X, y)
    assert raiz(m) == "a"                                   # o alvo depende só de "a"
    assert atributos_nos_niveis(m) == {"a"}
    assert atributos_nos_niveis(m, niveis=1) == {"a"}


def teste_instabilidade_remove_5_por_cento_e_e_reproduzivel():
    X, y = dados_sinteticos()
    X_te, _ = dados_sinteticos(50, semente=1)
    p = {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1}
    t1, resumo = instabilidade(X, y, X_te, p, repeticoes=3)
    t2, _ = instabilidade(X, y, X_te, p, repeticoes=3)
    assert (t1["linhas_usadas"] == 190).all()
    assert t1.equals(t2)
    assert t1["jaccard_niveis"].between(0, 1).all() and t1["discordancia_teste"].between(0, 1).all()
    assert resumo["raiz_referencia"] == "a"


def teste_saidas_gravadas():
    for nome in ("diabetes_cdc", "food_delivery"):
        busca = pd.read_csv(PASTA_SAIDAS / f"arvore_{nome}_busca.csv", sep=";", decimal=",")
        assert len(busca) == 2 * 9 * 3
        met = pd.read_csv(PASTA_SAIDAS / f"arvore_{nome}_metricas.csv", sep=";", decimal=",")
        assert {"f1_teste", "f1_treino", "revocacao_classe_rara_teste", "f1_validacao"} <= set(met.columns)
        r = joblib.load(PASTA_SAIDAS / f"arvore_{nome}_resultados.joblib")
        assert len(r["pred_teste"]) == len(r["y_teste"]) == r["matriz_confusao"].sum()
        assert np.isclose(r["f1_validacao"], busca["f1_validacao_medio"].max(), atol=1e-4)
        curva = curva_profundidade(busca.assign(max_depth=[d if d == "sem limite" else int(d)
                                                           for d in busca["max_depth"]]), r["parametros"])
        assert len(curva) == len(GRADE["max_depth"])
        inst = pd.read_csv(PASTA_SAIDAS / f"arvore_{nome}_instabilidade.csv", sep=";", decimal=",")
        assert len(inst) == 10 and (inst["linhas_usadas"] == round(min(N_BUSCA, 6400 if nome == "food_delivery"
                                                                          else N_BUSCA) * 0.95)).all()
    assert CV.n_splits == 5
    assert (PASTA_SAIDAS / "arvore_profundidade.svg").stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
