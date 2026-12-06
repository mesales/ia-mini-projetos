"""Mini-projeto I, etapa I: carrega os dois conjuntos, confere as classes e salva a divisão treino/teste.

    python etapa1_dados.py

Cria saidas/<nome>_split.npz (índices de treino e teste). Os demais scripts só usam esse arquivo
(via carregar_split), o que garante a mesma divisão em todos os experimentos.
"""
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PASTA_SCRIPT = Path(__file__).resolve().parent
PASTA_SAIDAS = PASTA_SCRIPT / "saidas"
RANDOM_STATE = 42     # semente fixa: a divisão é sempre a mesma
TAMANHO_TESTE = 0.20  # 80% treino, 20% teste

# arquivo: na pasta deste script ou em dados/ | alvo: coluna a prever | descartar: colunas que não são atributos
DATASETS = {
    "diabetes_cdc": {
        "arquivo": "dataset_diabetes",
        "alvo": "Diabetes_binary",
        "descartar": [],
    },
    "food_delivery": {
        "arquivo": "dataset_food_delivery.csv",
        "alvo": "customer_satisfaction_tier",
        # identificador, texto livre, quase constante, e as colunas que "entregam" o alvo
        # (a classe de satisfação é definida a partir da nota e do motivo da satisfação)
        "descartar": ["order_id", "cot_market_dynamics_rationale", "confidence_score",
                      "customer_rating", "primary_satisfaction_driver"],
    },
}


def localizar(arquivo):
    for pasta in (PASTA_SCRIPT, PASTA_SCRIPT / "dados"):
        if (pasta / arquivo).is_file():
            return pasta / arquivo
    raise FileNotFoundError(f"'{arquivo}' não encontrado em {PASTA_SCRIPT} nem na subpasta dados/")


def ler_arff(texto):
    """ARFF do OpenML: os nomes das colunas estão nas linhas '@ATTRIBUTE' (aqui comentadas com '%')."""
    nomes, linhas = [], []
    for linha in texto.splitlines():
        s = linha.strip()
        diretiva = re.match(r"%?\s*@(\w+)\s*(.*)", s)
        if diretiva:
            if diretiva.group(1).lower() == "attribute":
                nomes.append(diretiva.group(2).split()[0].strip("'\""))
        elif s and not s.startswith("%"):
            linhas.append(s)
    if len(linhas[0].split(",")) != len(nomes):
        raise ValueError(f"{len(nomes)} nomes de colunas, mas {len(linhas[0].split(','))} valores por linha")
    return pd.read_csv(io.StringIO("\n".join(linhas)), header=None, names=nomes)


def carregar_dataset(arquivo):
    texto = localizar(arquivo).read_text(encoding="utf-8-sig")
    if texto.lstrip().startswith(("%", "@")):
        return ler_arff(texto)
    return pd.read_csv(io.StringIO(texto))


def obter_dados(nome):
    """Devolve (X, y): atributos e alvo, na ordem original das linhas."""
    cfg = DATASETS[nome]
    df = carregar_dataset(cfg["arquivo"]).dropna(subset=[cfg["alvo"]]).reset_index(drop=True)
    y = df[cfg["alvo"]]
    if pd.api.types.is_float_dtype(y):
        y = y.astype(int)  # 0.0 / 1.0 -> 0 / 1
    return df.drop(columns=[cfg["alvo"], *cfg["descartar"]]), y


def dividir(y):
    """Índices de treino e teste, com as classes na mesma proporção nos dois."""
    return train_test_split(np.arange(len(y)), test_size=TAMANHO_TESTE, stratify=y, random_state=RANDOM_STATE)


def carregar_split(nome):
    """X_treino, X_teste, y_treino, y_teste da divisão salva por esta etapa."""
    X, y = obter_dados(nome)
    idx = np.load(PASTA_SAIDAS / f"{nome}_split.npz")
    treino, teste = idx["idx_treino"], idx["idx_teste"]
    return X.iloc[treino], X.iloc[teste], y.iloc[treino], y.iloc[teste]


def salvar_csv(df, caminho):
    """CSV para abrir no Excel em português: separador ';' e vírgula decimal."""
    df.to_csv(caminho, sep=";", decimal=",", encoding="utf-8-sig", index=False)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # acentos no terminal do Windows
    PASTA_SAIDAS.mkdir(exist_ok=True)
    for nome, cfg in DATASETS.items():
        X, y = obter_dados(nome)
        treino, teste = dividir(y)
        np.savez(PASTA_SAIDAS / f"{nome}_split.npz", idx_treino=treino, idx_teste=teste)

        classes = pd.DataFrame({
            "amostras": y.value_counts(),
            "total_%": y.value_counts(normalize=True) * 100,
            "treino_%": y.iloc[treino].value_counts(normalize=True) * 100,
            "teste_%": y.iloc[teste].value_counts(normalize=True) * 100,
        })
        print(f"\n=== {nome} ===")
        print(f"{len(y)} linhas | {X.shape[1]} atributos | alvo: {cfg['alvo']}")
        print(f"valores ausentes: {int(X.isna().sum().sum())} | "
              f"linhas duplicadas: {int(pd.concat([X, y], axis=1).duplicated().sum())}")
        print(classes.round(2).to_string())
        print(f"Acurácia de quem sempre responde a classe mais frequente: {classes['total_%'].max() / 100:.3f}")
        print(f"treino: {len(treino)} | teste: {len(teste)}")


if __name__ == "__main__":
    main()
