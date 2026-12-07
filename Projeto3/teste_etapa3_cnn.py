"""Testes da etapa 3 do Projeto 3.   python Projeto3/teste_etapa3_cnn.py

Os primeiros testes usam dados pequenos e sintéticos; o último confere os arquivos gravados por
python Projeto3/etapa3_cnn.py (rode a etapa antes).
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from etapa1_preparacao import PASTA_SAIDAS
from etapa2_mlp import EPOCAS, avaliar, contar_parametros, treinar
from etapa3_cnn import criar_lenet, formas_intermediarias
from teste_etapa2_mlp import ds_sintetico


def teste_saida_e_formas_intermediarias():
    m = criar_lenet()
    assert m(torch.zeros(5, 1, 28, 28)).shape == (5, 10)
    formas = [f for nome, f in formas_intermediarias(m) if nome == "MaxPool2d"]
    assert formas == [(6, 14, 14), (16, 5, 5)]


def teste_numero_de_parametros():
    conv1 = 6 * (1 * 5 * 5) + 6            # 6 filtros 5x5 sobre 1 canal, mais um viés por filtro
    conv2 = 16 * (6 * 5 * 5) + 16          # 16 filtros 5x5 sobre 6 canais
    lineares = (400 * 120 + 120) + (120 * 84 + 84) + (84 * 10 + 10)
    assert contar_parametros(criar_lenet()) == conv1 + conv2 + lineares == 61_706


def teste_compartilhamento_de_pesos():
    conv1 = criar_lenet().atributos[0]
    assert conv1.weight.shape == (6, 1, 5, 5)                                # cada filtro: 25 pesos + 1 viés
    assert conv1.weight[0].numel() + 1 == 26                                 # e vale para as 28x28 posições


@torch.no_grad()
def teste_deslocar_a_imagem_desloca_o_mapa():
    conv1 = criar_lenet().atributos[0]
    x = torch.zeros(1, 1, 28, 28)
    x[0, 0, 10:18, 10:16] = torch.rand(8, 6, generator=torch.Generator().manual_seed(0))
    deslocada = torch.roll(x, shifts=3, dims=3)                              # 3 pixels para a direita
    assert torch.allclose(conv1(deslocada), torch.roll(conv1(x), shifts=3, dims=3), atol=1e-6)


def teste_treino_reutiliza_o_da_etapa2():
    ds = ds_sintetico()
    m = criar_lenet()
    perda_inicial, _ = avaliar(m, ds["treino"])
    r = treinar(m, ds, epocas=3, lote=32)
    assert r["historico"]["perda_treino"].iloc[-1] < perda_inicial
    assert np.isclose(avaliar(m, ds["validacao"])[0], r["historico"]["perda_validacao"].min())


def teste_saidas_gravadas():
    curvas = pd.read_csv(PASTA_SAIDAS / "cnn_curvas.csv", sep=";", decimal=",")
    assert len(curvas) == EPOCAS
    r = joblib.load(PASTA_SAIDAS / "cnn_resultados.joblib")
    assert r["melhor_epoca"] == curvas.loc[curvas["perda_validacao"].idxmin(), "epoca"]
    assert r["n_parametros"] == 61_706
    assert r["matriz_confusao"].sum() == len(r["y_teste"]) == len(r["pred_teste"]) == 10_000
    met = pd.read_csv(PASTA_SAIDAS / "cnn_metricas.csv", sep=";", decimal=",").set_index("conjunto")
    assert np.isclose(met.loc["teste", "acuracia"], np.mean(r["pred_teste"] == r["y_teste"]))
    assert np.isclose(met.loc["validacao", "perda"], curvas["perda_validacao"].min())
    mlp = joblib.load(PASTA_SAIDAS / "mlp_resultados.joblib")
    assert np.array_equal(mlp["y_teste"], r["y_teste"])                      # o mesmo teste do MLP
    for f in ("cnn_perdas.svg", "cnn_matriz_confusao.svg", "cnn_confusoes.csv"):
        assert (PASTA_SAIDAS / f).stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
