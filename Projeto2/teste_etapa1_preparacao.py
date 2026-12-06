"""Testes da etapa 1 do Projeto 2.   python Projeto2/teste_etapa1_preparacao.py"""
import sys

import numpy as np
import pandas as pd

from etapa1_preparacao import (CV, N_AVALIACAO, N_BUSCA, PASTA_SAIDAS_P1, amostra_avaliacao_treino, amostra_busca,
                               dados, folds_iguais_ao_projeto1, metricas, prep_arvores)


def teste_divisao_igual_ao_projeto1():
    for nome, (n_tr, n_te) in {"diabetes_cdc": (202944, 50736), "food_delivery": (6400, 1600)}.items():
        X_tr, X_te, y_tr, y_te, classes = dados(nome)
        split = np.load(PASTA_SAIDAS_P1 / f"{nome}_split.npz")
        assert (len(X_tr), len(X_te)) == (n_tr, n_te)
        assert np.array_equal(X_tr.index, split["idx_treino"]) and np.array_equal(X_te.index, split["idx_teste"])
        assert set(np.unique(y_tr)) == set(range(len(classes)))   # classes 0..k-1, exigido pelo XGBoost


def teste_folds_sem_embaralhar_e_iguais_ao_projeto1():
    assert CV.n_splits == 5 and CV.shuffle is False
    y = np.array([0] * 40 + [1] * 10)
    X = pd.DataFrame({"a": range(50)})
    assert folds_iguais_ao_projeto1(X, y)
    for _, validacao in CV.split(X, y):
        assert np.bincount(y[validacao]).tolist() == [8, 2]   # estratificado: mesma proporção em cada fold


def teste_subamostras():
    X_tr, _, y_tr, _, _ = dados("diabetes_cdc")
    Xb, yb = amostra_busca(X_tr, y_tr)
    Xa, _ = amostra_avaliacao_treino(X_tr, y_tr)
    assert (len(Xb), len(Xa)) == (N_BUSCA, N_AVALIACAO)
    assert abs(yb.mean() - y_tr.mean()) < 0.001                # proporção da classe 1 mantida
    Xb2, _ = amostra_busca(X_tr, y_tr)
    assert Xb.index.equals(Xb2.index)                         # sempre a mesma subamostra
    X_tr, _, y_tr, _, _ = dados("food_delivery")
    assert len(amostra_busca(X_tr, y_tr)[0]) == len(X_tr) == 6400   # menor que 8 000: usa o treino todo


def teste_metricas_calculadas_a_mao():
    y = np.array([0, 0, 0, 0, 1, 1, 2])
    p = np.array([0, 0, 1, 1, 1, 0, 0])
    m = metricas(y, p)
    # classe 0: precisão 2/4, revocação 2/4; classe 1: 1/3 e 1/2; classe 2: nunca prevista -> 0 (zero_division=0)
    prec, rev = (0.5 + 1 / 3 + 0) / 3, (0.5 + 0.5 + 0) / 3
    f1 = (0.5 + 0.4 + 0) / 3
    assert np.isclose(m["acuracia"], 3 / 7)
    assert np.isclose(m["precisao"], prec) and np.isclose(m["revocacao"], rev) and np.isclose(m["f1"], f1)
    assert m["revocacao_classe_rara"] == 0                    # classe rara = classe 2 (1 exemplo)


def teste_prep_arvores_nao_altera_numericas_e_so_ve_o_treino():
    treino = pd.DataFrame({"x": [1.5, 30.0, 7.0], "cor": ["azul", "verde", "azul"]})
    teste = pd.DataFrame({"x": [99.0], "cor": ["roxo"]})          # categoria que só existe no teste
    prep = prep_arvores(treino).fit(treino)
    assert list(prep.get_feature_names_out()) == ["x", "cor_azul", "cor_verde"]
    assert np.array_equal(prep.transform(treino)[:, 0], treino["x"])   # sem padronização
    assert prep.transform(teste).tolist() == [[99.0, 0.0, 0.0]]        # categoria nova vira zeros, sem erro
    X_tr, _, _, _, _ = dados("food_delivery")
    assert prep_arvores(X_tr).fit(X_tr).get_feature_names_out().size == 48   # o mesmo número do Projeto 1


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
