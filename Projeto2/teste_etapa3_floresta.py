"""Testes da etapa 3 do Projeto 2.   python Projeto2/teste_etapa3_floresta.py

Os primeiros testes usam dados pequenos e sintéticos; os últimos conferem os arquivos gravados por
python Projeto2/etapa3_floresta.py (rode a etapa antes).
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from etapa1_preparacao import PASTA_SAIDAS
from etapa3_floresta import (ARVORES, ESPACO, N_ITER, buscar, curva_arvores, instabilidade, melhores_parametros,
                             pipeline_floresta, previsao_oob, saturacao, tabela_busca)


def dados_sinteticos(n=200, semente=0):
    rng = np.random.default_rng(semente)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "cor": rng.choice(["x", "y"], n)})
    y = ((X["a"] + 0.5 * rng.normal(size=n)) > 0).astype(int).to_numpy()
    return X, y


def teste_espaco_tem_os_hiperparametros_obrigatorios():
    assert {"n_estimators", "max_depth", "max_features", "min_samples_leaf"} <= set(ESPACO)
    assert N_ITER == 30


def teste_busca_reproduzivel_e_tabela():
    X, y = dados_sinteticos()
    espaco = {"n_estimators": [5, 10], "max_depth": [2, None], "max_features": ["sqrt"], "min_samples_leaf": [1, 5]}
    b1, _ = buscar(X, y, espaco=espaco, n_iter=4, cv=StratifiedKFold(5))
    b2, _ = buscar(X, y, espaco=espaco, n_iter=4, cv=StratifiedKFold(5))
    assert melhores_parametros(b1) == melhores_parametros(b2)
    tab = tabela_busca(b1)
    assert len(tab) == 4 and np.isclose(tab["f1_validacao_medio"].iloc[0], b1.best_score_)


def teste_warm_start_igual_a_ajuste_direto():
    X, y = dados_sinteticos()
    crescendo = pipeline_floresta(X, warm_start=True, n_estimators=10).fit(X, y)
    crescendo["clf"].set_params(n_estimators=20)
    crescendo.fit(X, y)
    direto = pipeline_floresta(X, n_estimators=20).fit(X, y)
    assert np.allclose(crescendo.predict_proba(X), direto.predict_proba(X))


def teste_saturacao_em_curva_feita_a_mao():
    n = [1, 2, 5, 10, 20]
    curva = [0.30, 0.50, 0.598, 0.609, 0.60]                        # valor final: 0,60
    assert saturacao(n, curva, tolerancia=0.01) == 5                # de 5 em diante, tudo a até 0,01 de 0,60
    assert saturacao(n, curva, tolerancia=0.005) == 20              # 0,609 (10 árvores) passa de 0,005
    assert saturacao(n, [0.6] * 5) == 1


def teste_curva_e_oob_usam_so_o_treino():
    X, y = dados_sinteticos(300)
    X_te, y_te = dados_sinteticos(100, semente=1)
    p = {"n_estimators": 50, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1}
    curva = curva_arvores(p, X, y, X_te, y_te, X, y, arvores=[5, 20, 50])
    assert list(curva["n_arvores"]) == [5, 20, 50]
    assert curva["fracao_com_oob"].iloc[-1] == 1.0                  # com 50 árvores, toda linha fica fora de alguma
    m = pipeline_floresta(X, n_estimators=50, oob_score=True).fit(X, y)
    pred, valida = previsao_oob(m["clf"])
    assert len(pred) == len(y) and valida.all()                     # OOB tem uma previsão por linha do TREINO
    assert np.isclose(np.mean(pred == y), m["clf"].oob_score_)      # e bate com a acurácia OOB do scikit-learn


def teste_instabilidade_reproduzivel():
    X, y = dados_sinteticos()
    X_te, _ = dados_sinteticos(50, semente=1)
    p = {"n_estimators": 10, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1}
    t1, t2 = instabilidade(X, y, X_te, p, repeticoes=3), instabilidade(X, y, X_te, p, repeticoes=3)
    assert t1.equals(t2) and (t1["linhas_usadas"] == 190).all()


def teste_saidas_gravadas():
    for nome in ("diabetes_cdc", "food_delivery"):
        busca = pd.read_csv(PASTA_SAIDAS / f"floresta_{nome}_busca.csv", sep=";", decimal=",")
        assert len(busca) == N_ITER
        met = pd.read_csv(PASTA_SAIDAS / f"floresta_{nome}_metricas.csv", sep=";", decimal=",")
        assert {"f1_teste", "f1_treino", "f1_validacao", "tempo_treino_s"} <= set(met.columns)
        curva = pd.read_csv(PASTA_SAIDAS / f"floresta_{nome}_curva_arvores.csv", sep=";", decimal=",")
        assert list(curva["n_arvores"]) == ARVORES
        r = joblib.load(PASTA_SAIDAS / f"floresta_{nome}_resultados.joblib")
        assert len(r["pred_teste"]) == len(r["y_teste"]) == r["matriz_confusao"].sum()
        assert np.isclose(r["f1_validacao"], busca["f1_validacao_medio"].max(), atol=1e-4)
        inst = pd.read_csv(PASTA_SAIDAS / f"floresta_{nome}_instabilidade.csv", sep=";", decimal=",")
        assert len(inst) == 10
    assert (PASTA_SAIDAS / "floresta_n_arvores.svg").stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
