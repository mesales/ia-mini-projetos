"""Testes da etapa 1 do Projeto 3.   python Projeto3/teste_etapa1_preparacao.py

Os primeiros testes usam dados pequenos e sintéticos; os últimos conferem os arquivos gravados por
python Projeto3/etapa1_preparacao.py (rode a etapa antes).
"""
import sys

import numpy as np
import pandas as pd
import torch

from etapa1_preparacao import (ARQUIVO_DIVISAO, N_VALIDACAO, PASTA_SAIDAS, carregar_divisao, carregar_mnist,
                               conjuntos, dividir_treino_validacao, estatisticas_pixels, metricas, normalizar)


def teste_divisao_estratificada_disjunta_e_reproduzivel():
    y = np.repeat(np.arange(10), [100, 120, 80, 90, 110, 100, 95, 105, 100, 100])
    tr, val = dividir_treino_validacao(y, n_validacao=200)
    tr2, val2 = dividir_treino_validacao(y, n_validacao=200)
    assert np.array_equal(tr, tr2) and np.array_equal(val, val2)          # mesma semente, mesma divisão
    assert len(val) == 200 and len(np.intersect1d(tr, val)) == 0
    assert np.array_equal(np.sort(np.concatenate([tr, val])), np.arange(len(y)))
    prop_val, prop_tot = np.bincount(y[val]) / len(val), np.bincount(y) / len(y)
    assert np.abs(prop_val - prop_tot).max() < 0.01                         # mesmas proporções


def teste_estatisticas_e_normalizacao():
    X = np.zeros((4, 28, 28), dtype=np.uint8)
    X[:2] = 255                                                             # metade preta, metade branca
    media, desvio = estatisticas_pixels(X)
    assert np.isclose(media, 0.5) and np.isclose(desvio, 0.5)
    x = normalizar(X, media, desvio)
    assert x.shape == (4, 1, 28, 28) and x.dtype == torch.float32
    assert torch.allclose(x.mean(), torch.tensor(0.0)) and torch.allclose(x.std(unbiased=False), torch.tensor(1.0))


def teste_metricas_macro():
    y = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 1, 2, 2, 2])
    m = metricas(y, pred)
    assert np.isclose(m["acuracia"], 5 / 6)
    assert m["matriz_confusao"].shape == (10, 10) and m["matriz_confusao"].sum() == 6
    assert m["matriz_confusao"][1, 2] == 1                                  # linha: real; coluna: prevista
    assert np.isclose(m["revocacao"], (1 + 0.5 + 1) / 10)                  # dígitos ausentes contam como 0


def teste_mnist_e_divisao_salva():
    X, y = carregar_mnist("treino")
    X_te, y_te = carregar_mnist("teste")
    assert X.shape == (60_000, 28, 28) and X_te.shape == (10_000, 28, 28) and X.dtype == np.uint8
    assert set(np.unique(y)) == set(range(10))
    assert ARQUIVO_DIVISAO.exists()
    tr, val = carregar_divisao()
    assert len(tr) == 60_000 - N_VALIDACAO and len(val) == N_VALIDACAO
    assert len(np.intersect1d(tr, val)) == 0
    assert np.array_equal(tr, dividir_treino_validacao(y)[0])              # o arquivo é a divisão da semente 42


def teste_saidas_gravadas():
    cont = pd.read_csv(PASTA_SAIDAS / "dados_contagem_classes.csv", sep=";", decimal=",")
    assert list(cont.sum()[["treino", "validacao", "teste"]]) == [60_000 - N_VALIDACAO, N_VALIDACAO, 10_000]
    norm = pd.read_csv(PASTA_SAIDAS / "dados_normalizacao.csv", sep=";", decimal=",")
    X, _ = carregar_mnist("treino")
    tr, _ = carregar_divisao()
    assert np.allclose([norm["media"][0], norm["desvio"][0]], estatisticas_pixels(X[tr]))
    assert (PASTA_SAIDAS / "dados_exemplos.svg").stat().st_size > 0


def teste_conjuntos_normalizados_pelo_treino():
    ds, (media, desvio) = conjuntos()
    assert [len(ds[k]) for k in ("treino", "validacao", "teste")] == [60_000 - N_VALIDACAO, N_VALIDACAO, 10_000]
    x_tr = ds["treino"].tensors[0]
    assert x_tr.shape[1:] == (1, 28, 28)
    assert abs(x_tr.mean().item()) < 1e-3 and abs(x_tr.std().item() - 1) < 1e-3   # média 0 e desvio 1 no treino


if __name__ == "__main__":
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for t in testes:
        t()
        print("ok ", t.__name__)
    print(f"\n{len(testes)} testes passaram")
    sys.exit(0)
