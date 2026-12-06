"""Testes da etapa 5 do Projeto 2.   python Projeto2/teste_etapa5_comparacao.py  (rode as etapas 2 a 5 antes)"""
import sys

import numpy as np
import pandas as pd

from etapa1_preparacao import PASTA_SAIDAS
from etapa5_comparacao import linha_de_base, resultados_p1, resultados_p2


def ler(nome):
    return pd.read_csv(PASTA_SAIDAS / nome, sep=";", decimal=",")


def teste_linha_de_base_igual_ao_projeto1():
    assert np.isclose(linha_de_base("diabetes_cdc")["acuracia"], 0.861, atol=5e-4)
    assert np.isclose(linha_de_base("food_delivery")["acuracia"], 0.509, atol=5e-4)
    assert linha_de_base("food_delivery")["revocacao_classe_rara"] == 0


def teste_todos_os_modelos_usam_o_mesmo_teste():
    for nome in ("diabetes_cdc", "food_delivery"):
        y = resultados_p1(nome)["y_teste"]
        for r in resultados_p2(nome).values():
            assert np.array_equal(r["y_teste"], y) and len(r["pred_teste"]) == len(y)


def teste_tabelas_coerentes_com_as_etapas():
    met = ler("p2_metricas_todos.csv")
    for prefixo, modelo in (("arvore", "Árvore de decisão"), ("floresta", "Floresta aleatória"), ("xgb", "XGBoost")):
        for nome in ("diabetes_cdc", "food_delivery"):
            etapa = ler(f"{prefixo}_{nome}_metricas.csv")
            linha = met[(met["conjunto"] == nome) & (met["modelo"] == modelo)]
            assert np.isclose(linha["f1_teste"].iloc[0], etapa["f1_teste"].iloc[0])
    todos = ler("p2_todos_os_metodos.csv")
    assert len(todos) == 2 * 7 and set(todos["projeto"]) == {"I", "II"}


def teste_significancia():
    sig = ler("p2_significancia.csv")
    assert len(sig) == 2 * 3
    assert (sig["ic95_inf"] <= sig["ic95_sup"]).all() and sig["p_mcnemar"].between(0, 1).all()
    for f in ("p2_matrizes_confusao.svg", "p2_painel_comparacao.svg"):
        assert (PASTA_SAIDAS / f).stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
