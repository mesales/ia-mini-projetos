"""Testes da etapa 2 do Projeto 3.   python Projeto3/teste_etapa2_mlp.py

Os primeiros testes usam dados pequenos e sintéticos; o último confere os arquivos gravados por
python Projeto3/etapa2_mlp.py (rode a etapa antes).
"""
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from etapa1_preparacao import PASTA_SAIDAS
from etapa2_mlp import EPOCAS, GRADE, avaliar, buscar, contar_parametros, criar_mlp, pares_mais_confundidos, treinar


def dados_sinteticos(n=300, semente=0):
    """Imagens 28x28 de ruído em que o dígito (0 a 9) é dado pela coluna com o pixel mais forte."""
    g = torch.Generator().manual_seed(semente)
    y = torch.randint(0, 10, (n,), generator=g)
    X = 0.1 * torch.randn(n, 1, 28, 28, generator=g)
    X[torch.arange(n), 0, 14, y + 9] += 3.0
    return TensorDataset(X, y)


def ds_sintetico():
    return {"treino": dados_sinteticos(300, 0), "validacao": dados_sinteticos(100, 1)}


def teste_saida_e_numero_de_parametros():
    m = criar_mlp(1, 128)
    assert m(torch.zeros(5, 1, 28, 28)).shape == (5, 10)
    assert contar_parametros(m) == 784 * 128 + 128 + 128 * 10 + 10
    assert contar_parametros(criar_mlp(2, 256)) == 784 * 256 + 256 + 256 * 256 + 256 + 256 * 10 + 10


def teste_treino_reduz_a_perda_e_e_reproduzivel():
    ds = ds_sintetico()
    m1, m2 = criar_mlp(1, 32), criar_mlp(1, 32)
    perda_inicial, _ = avaliar(m1, ds["treino"])
    r1 = treinar(m1, ds, epocas=5, lote=32)
    r2 = treinar(m2, ds, epocas=5, lote=32)
    assert r1["historico"]["perda_treino"].iloc[-1] < perda_inicial
    assert r1["historico"].equals(r2["historico"])                      # mesma semente, mesmo treino


def teste_modelo_final_e_o_da_menor_perda_de_validacao():
    ds = ds_sintetico()
    m = criar_mlp(1, 32)
    r = treinar(m, ds, epocas=8, lote=32, taxa=0.5)
    h = r["historico"]
    assert r["melhor_epoca"] == h.loc[h["perda_validacao"].idxmin(), "epoca"]
    assert np.isclose(avaliar(m, ds["validacao"])[0], h["perda_validacao"].min())   # pesos da melhor época


def teste_busca_em_grade_pequena():
    tabela, curvas, modelos = buscar(ds_sintetico(), grade={"n_camadas": [1, 2], "n_neuronios": [8]},
                                     epocas=3, lote=32)
    assert len(tabela) == 2 and len(curvas) == 2 * 3 and set(modelos) == {(1, 8), (2, 8)}
    assert tabela["perda_validacao"].is_monotonic_increasing                  # a primeira linha é a escolhida


def teste_pares_mais_confundidos():
    matriz = np.diag([100] * 10)
    matriz[4, 9], matriz[9, 4] = 7, 5                                          # 4 <-> 9: 12 trocas
    matriz[3, 5] = 9                                                           # 3 -> 5: 9 trocas
    pares = pares_mais_confundidos(matriz, k=2)
    assert list(pares[["digito_a", "digito_b", "total"]].itertuples(index=False, name=None)) == [(4, 9, 12), (3, 5, 9)]


def teste_saidas_gravadas():
    busca = pd.read_csv(PASTA_SAIDAS / "mlp_busca.csv", sep=";", decimal=",")
    assert len(busca) == len(GRADE["n_camadas"]) * len(GRADE["n_neuronios"])
    assert busca["perda_validacao"].is_monotonic_increasing
    curvas = pd.read_csv(PASTA_SAIDAS / "mlp_curvas.csv", sep=";", decimal=",")
    assert len(curvas) == len(busca) * EPOCAS
    r = joblib.load(PASTA_SAIDAS / "mlp_resultados.joblib")
    assert (r["n_camadas"], r["n_neuronios"]) == (busca["n_camadas"][0], busca["n_neuronios"][0])
    assert r["matriz_confusao"].sum() == len(r["y_teste"]) == len(r["pred_teste"]) == 10_000
    met = pd.read_csv(PASTA_SAIDAS / "mlp_metricas.csv", sep=";", decimal=",").set_index("conjunto")
    assert np.isclose(met.loc["teste", "acuracia"], np.mean(r["pred_teste"] == r["y_teste"]))
    assert np.isclose(met.loc["validacao", "perda"], busca["perda_validacao"][0])
    for f in ("mlp_perdas.svg", "mlp_matriz_confusao.svg", "mlp_confusoes.csv"):
        assert (PASTA_SAIDAS / f).stat().st_size > 0


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
