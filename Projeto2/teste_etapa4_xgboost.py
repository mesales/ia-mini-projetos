"""Testes da etapa 4 do Projeto 2.   python Projeto2/teste_etapa4_xgboost.py

Os primeiros testes usam dados pequenos e sintéticos; os últimos conferem os arquivos gravados por
python Projeto2/etapa4_xgboost.py (rode a etapa antes).
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from etapa1_preparacao import PASTA_SAIDAS
from etapa3_floresta import N_ITER
from etapa4_xgboost import (ESPACO, buscar, curva_rodadas, melhores_parametros, pipeline_xgb, rodadas_da_curva,
                            tabela_busca)


def dados_sinteticos(n=300, k=2, semente=0):
    rng = np.random.default_rng(semente)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "cor": rng.choice(["x", "y"], n)})
    y = np.digitize(X["a"] + 0.5 * rng.normal(size=n), np.quantile(X["a"], np.linspace(0, 1, k + 1)[1:-1]))
    return X, y


def teste_espaco_tem_os_hiperparametros_obrigatorios():
    assert {"n_estimators", "learning_rate", "max_depth", "subsample"} <= set(ESPACO)
    assert N_ITER == 30


def teste_binario_e_multiclasse_preveem_classes_0_a_k_menos_1():
    for k in (2, 4):
        X, y = dados_sinteticos(k=k)
        assert set(np.unique(y)) == set(range(k))
        m = pipeline_xgb(X, n_estimators=20).fit(X, y)
        assert set(np.unique(m.predict(X))) <= set(range(k))
        assert m.predict_proba(X).shape == (len(y), k)


def teste_busca_reproduzivel_e_tabela():
    X, y = dados_sinteticos()
    espaco = {"n_estimators": [10, 20], "learning_rate": [0.1, 0.3], "max_depth": [2, 3], "subsample": [0.8, 1.0]}
    b1, _ = buscar(X, y, espaco=espaco, n_iter=4, cv=StratifiedKFold(5))
    b2, _ = buscar(X, y, espaco=espaco, n_iter=4, cv=StratifiedKFold(5))
    assert melhores_parametros(b1) == melhores_parametros(b2)
    tab = tabela_busca(b1)
    assert len(tab) == 4 and np.isclose(tab["f1_validacao_medio"].iloc[0], b1.best_score_)


def teste_curva_com_todas_as_rodadas_igual_ao_predict():
    X, y = dados_sinteticos(k=3)
    X_te, y_te = dados_sinteticos(100, k=3, semente=1)
    m = pipeline_xgb(X, n_estimators=50).fit(X, y)
    curva = curva_rodadas(m, X_te, y_te, X, y)
    assert list(curva["n_rodadas"]) == [1, 2, 5, 10, 20, 50]
    assert np.isclose(curva["acuracia_teste"].iloc[-1], np.mean(m.predict(X_te) == y_te))
    assert rodadas_da_curva(250) == [1, 2, 5, 10, 20, 50, 100, 200, 250]


def teste_saidas_gravadas():
    for nome in ("diabetes_cdc", "food_delivery"):
        busca = pd.read_csv(PASTA_SAIDAS / f"xgb_{nome}_busca.csv", sep=";", decimal=",")
        assert len(busca) == N_ITER
        r = joblib.load(PASTA_SAIDAS / f"xgb_{nome}_resultados.joblib")
        flor = joblib.load(PASTA_SAIDAS / f"floresta_{nome}_resultados.joblib")
        assert np.array_equal(r["y_teste"], flor["y_teste"])                 # mesmo teste da floresta
        assert len(r["pred_teste"]) == len(r["y_teste"]) == r["matriz_confusao"].sum()
        assert np.isclose(r["f1_validacao"], busca["f1_validacao_medio"].max(), atol=1e-4)
        curva = pd.read_csv(PASTA_SAIDAS / f"xgb_{nome}_curva_rodadas.csv", sep=";", decimal=",")
        assert curva["n_rodadas"].iloc[-1] == r["parametros"]["n_estimators"]
        assert np.isclose(curva["f1_teste"].iloc[-1], r["teste"]["f1"], atol=1e-4)
    comp = pd.read_csv(PASTA_SAIDAS / "xgb_vs_floresta.csv", sep=";", decimal=",")
    assert len(comp) == 4 and set(comp["modelo"]) == {"Floresta aleatória", "XGBoost"}
    sig = pd.read_csv(PASTA_SAIDAS / "xgb_vs_floresta_significancia.csv", sep=";", decimal=",")
    assert (sig["ic95_inf"] <= sig["ic95_sup"]).all() and sig["p_mcnemar"].between(0, 1).all()
    assert (PASTA_SAIDAS / "xgb_n_rodadas.svg").stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
