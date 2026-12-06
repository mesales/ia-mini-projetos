"""Testes da etapa 1 (carregar e separar X/y). Não precisa de pytest:

    python Projeto1/teste_etapa1_xy.py

Cada teste usa assert: se algo estiver errado, o script para e mostra qual verificação falhou.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

from etapa1_carregar_xy import DATASETS, carregar, ler_arff, separar_xy
from etapa1_dados import obter_dados


def teste_separar_xy_com_tabela_pequena():
    """Entrada conhecida -> saída conhecida, sem depender dos arquivos grandes."""
    DATASETS["_mini"] = {"arquivo": "", "alvo": "alvo", "descartar": ["id"]}
    df = pd.DataFrame({"id": [1, 2, 3], "a": [10, 20, 30], "b": ["x", "y", "z"], "alvo": [0, 1, 0]})
    X, y = separar_xy(df, "_mini")
    del DATASETS["_mini"]
    assert list(X.columns) == ["a", "b"], X.columns
    assert y.tolist() == [0, 1, 0]
    assert y.name == "alvo"
    assert "alvo" in df.columns, "separar_xy não pode alterar o df original"


def teste_ler_arff_com_arquivo_pequeno():
    texto = "% comentário\n%@RELATION t\n%@ATTRIBUTE a INTEGER\n%@ATTRIBUTE alvo INTEGER\n%@DATA\n1,0\n2,1\n"
    with tempfile.TemporaryDirectory() as pasta:
        caminho = Path(pasta) / "mini"
        caminho.write_text(texto, encoding="utf-8")
        df = ler_arff(caminho)
    assert list(df.columns) == ["a", "alvo"]
    assert df.values.tolist() == [[1, 0], [2, 1]]


def teste_datasets_reais():
    esperado = {  # (linhas, colunas de df, colunas de X, classes de y)
        "diabetes_cdc": (253680, 22, 21, {0, 1}),
        "food_delivery": (8000, 26, 20, {"Satisfied-4Star", "Delighted-5Star",
                                          "Neutral-Tolerant-3Star", "Dissatisfied-ChurRisk-1to2Star"}),
    }
    for nome, (linhas, col_df, col_x, classes) in esperado.items():
        cfg = DATASETS[nome]
        df = carregar(nome)
        X, y = separar_xy(df, nome)
        assert df.shape == (linhas, col_df), (nome, df.shape)
        assert X.shape == (linhas, col_x), (nome, X.shape)
        assert len(y) == linhas
        assert X.shape[1] == df.shape[1] - 1 - len(cfg["descartar"])
        assert cfg["alvo"] not in X.columns, "alvo vazou para X"
        assert not set(cfg["descartar"]) & set(X.columns), "coluna descartada ficou em X"
        assert X.index.equals(y.index), "linhas de X e y desalinhadas"
        assert set(y.unique()) == classes, (nome, set(y.unique()))
        assert X.isna().sum().sum() == 0 and y.isna().sum() == 0
        # mesma saída da função usada pelos demais scripts (e por carregar_split)
        X2, y2 = obter_dados(nome)
        assert X.equals(X2) and y.equals(y2), f"{nome}: diferente de etapa1_dados.obter_dados"


def teste_customer_rating_entrega_o_alvo():
    """Justifica o descarte: a nota define a classe sem erro, então deixá-la em X seria vazamento."""
    df = carregar("food_delivery")
    faixas = df.groupby("customer_satisfaction_tier")["customer_rating"].agg(["min", "max"])
    # as faixas de nota das classes não se sobrepõem
    faixas = faixas.sort_values("min")
    assert (faixas["min"].iloc[1:].values > faixas["max"].iloc[:-1].values).all()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"\n{len(testes)} testes passaram")
