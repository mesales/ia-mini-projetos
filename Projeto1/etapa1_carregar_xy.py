"""Etapa 1: carregar os datasets e separar características (X) e variável-alvo (y).

Executar a partir da raiz do repositório ou da pasta Projeto1:
    python Projeto1/etapa1_carregar_xy.py

Não normaliza, não divide treino/teste e não treina modelos.
"""
import io
import sys
from pathlib import Path

import pandas as pd

# Pasta onde este arquivo está; os datasets ficam ao lado dele.
PASTA = Path(__file__).resolve().parent

# Para cada dataset: arquivo, coluna-alvo e colunas que não devem entrar em X.
DATASETS = {
    "diabetes_cdc": {
        "arquivo": "dataset_diabetes",
        "alvo": "Diabetes_binary",
        "descartar": [],
    },
    "food_delivery": {
        "arquivo": "dataset_food_delivery.csv",
        "alvo": "customer_satisfaction_tier",
        "descartar": ["order_id", "cot_market_dynamics_rationale", "confidence_score",
                      "customer_rating", "primary_satisfaction_driver"],
    },
}


def ler_arff(caminho):
    """Lê o ARFF do OpenML: nomes nas linhas '%@ATTRIBUTE', valores depois de '%@DATA'."""
    nomes, linhas_dados = [], []
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        s = linha.strip().lstrip("%").strip()
        if s.upper().startswith("@ATTRIBUTE"):
            nomes.append(s.split()[1])
        elif s and not linha.startswith("%"):
            linhas_dados.append(s)
    return pd.read_csv(io.StringIO("\n".join(linhas_dados)), header=None, names=nomes)


def carregar(nome):
    """Lê o arquivo do dataset e devolve um DataFrame com todas as colunas."""
    caminho = PASTA / DATASETS[nome]["arquivo"]
    if caminho.suffix == ".csv":
        return pd.read_csv(caminho)
    return ler_arff(caminho)


def separar_xy(df, nome):
    """Devolve (X, y): X sem a coluna-alvo e sem as descartadas; y só com a coluna-alvo."""
    cfg = DATASETS[nome]
    y = df[cfg["alvo"]]
    X = df.drop(columns=[cfg["alvo"], *cfg["descartar"]])
    return X, y


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # acentos no terminal do Windows
    for nome in DATASETS:
        df = carregar(nome)
        X, y = separar_xy(df, nome)

        print(f"\n=== {nome} ===")
        print(f"df: {df.shape[0]} linhas x {df.shape[1]} colunas")
        print(f"X:  {X.shape[0]} linhas x {X.shape[1]} colunas")
        print(f"y:  {y.shape[0]} valores | alvo: {y.name}")
        print(f"alvo ainda em X? {y.name in X.columns}")
        print(f"valores ausentes em X: {int(X.isna().sum().sum())} | em y: {int(y.isna().sum())}")
        print("\nPrimeiras linhas de X:")
        print(X.head().to_string())
        print("\nTipos das colunas de X:")
        print(X.dtypes.value_counts().to_string())
        print("\nClasses de y (contagem e %):")
        print(pd.DataFrame({"contagem": y.value_counts(),
                            "%": (y.value_counts(normalize=True) * 100).round(2)}).to_string())


if __name__ == "__main__":
    main()
