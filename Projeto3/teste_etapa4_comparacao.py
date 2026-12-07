"""Testes da etapa 4 do Projeto 3.   python Projeto3/teste_etapa4_comparacao.py   (rode as etapas 2 a 4 antes)"""
import sys

import numpy as np
import pandas as pd
import torch

from etapa1_preparacao import PASTA_SAIDAS
from etapa2_mlp import avaliar, criar_mlp
from etapa3_cnn import criar_lenet
from etapa4_comparacao import carregar_resultados, contar_operacoes, exemplos_de_erros, mcnemar


def ler(nome):
    return pd.read_csv(PASTA_SAIDAS / nome, sep=";", decimal=",")


def teste_operacoes_pela_formula():
    assert contar_operacoes(criar_mlp(1, 128)) == 784 * 128 + 128 * 10
    conv = 6 * 28 * 28 * (1 * 5 * 5) + 16 * 10 * 10 * (6 * 5 * 5)       # cada posição de saída: um filtro inteiro
    assert contar_operacoes(criar_lenet()) == conv + 400 * 120 + 120 * 84 + 84 * 10


def teste_mcnemar():
    a = np.array([True] * 10 + [False] * 2 + [True] * 3)
    b = np.array([True] * 10 + [True] * 2 + [False] * 3)
    r = mcnemar(a, b)
    assert (r["so_a_acerta"], r["so_b_acerta"]) == (3, 2)
    assert np.isclose(r["p_mcnemar"], 1.0)                                   # 3 contra 2 é compatível com acaso
    assert mcnemar(a, a)["p_mcnemar"] == 1.0                                 # mesmos acertos: nenhuma diferença
    forte = mcnemar(np.array([True] * 20), np.array([False] * 20))
    assert forte["p_mcnemar"] < 1e-5


def teste_exemplos_de_erros():
    y = np.array([4, 9, 4, 1, 9, 4])
    pred = np.array([9, 4, 4, 1, 9, 9])
    assert list(exemplos_de_erros(y, pred, [(4, 9)])[(4, 9)]) == [0, 1, 5]


def teste_modelos_recarregados_reproduzem_as_predicoes():
    from etapa1_preparacao import conjuntos
    ds, _ = conjuntos()
    for nome, r in carregar_resultados().items():
        _, pred = avaliar(r["modelo"], ds["teste"])
        assert np.array_equal(pred, r["pred_teste"]), nome


def teste_tabela_coerente_com_as_etapas():
    tab = ler("comparacao_metricas.csv").set_index("modelo")
    for nome, prefixo in (("MLP", "mlp"), ("CNN", "cnn")):
        met = ler(f"{prefixo}_metricas.csv").set_index("conjunto")
        assert np.isclose(tab.loc[nome, "f1_teste"], met.loc["teste", "f1"])
        assert np.isclose(tab.loc[nome, "erros_teste"], round((1 - met.loc["teste", "acuracia"]) * 10_000))
    assert tab.loc["CNN", "n_parametros"] == 61_706
    sig = ler("comparacao_significancia.csv")
    assert np.isclose(sig["diferenca_acuracia_b_menos_a"][0] * 10_000,
                      sig["so_b_acerta"][0] - sig["so_a_acerta"][0])          # só as discordâncias mudam a acurácia
    for f in ("comparacao_perdas.svg", "comparacao_matrizes.svg", "comparacao_erros.svg"):
        assert (PASTA_SAIDAS / f).stat().st_size > 0


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
