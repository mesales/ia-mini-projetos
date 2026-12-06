"""Mini-projeto II, etapa 1: base comum das etapas seguintes (nenhum modelo é treinado aqui).

    python Projeto2/etapa1_preparacao.py

Reutiliza, sem alterar, o Projeto 1:
  - a divisão treino/teste salva (carregar_split, via projeto1.carregar);
  - a mesma validação cruzada: 5 folds estratificados, sem embaralhar, F1 macro, só no treino;
  - as mesmas subamostras: até 8 000 linhas para a busca e 20 000 para as métricas de treino;
  - as mesmas métricas (projeto1.metricas).
Mostra as verificações no terminal e grava saidas/prep_folds.csv (classes em cada fold de validação).
"""
import sys
from pathlib import Path

PASTA = Path(__file__).resolve().parent
PASTA_P1 = PASTA.parent / "Projeto1"
sys.path.insert(0, str(PASTA_P1))   # o Projeto 1 é só lido, nunca modificado

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, check_cv
from sklearn.preprocessing import OneHotEncoder

from etapa1_dados import DATASETS, PASTA_SAIDAS as PASTA_SAIDAS_P1, salvar_csv
from projeto1 import carregar, metricas, subamostra   # noqa: F401  (metricas é reexportada às etapas seguintes)

PASTA_SAIDAS = PASTA / "saidas"
SEMENTE = 42
CV = StratifiedKFold(n_splits=5)   # sem embaralhar: os mesmos folds do cv=5 do Projeto 1
SCORING = "f1_macro"
N_BUSCA = 8000                     # linhas do treino usadas nas buscas de hiperparâmetros
N_AVALIACAO = 20000                # linhas do treino usadas nas métricas de treino


def dados(nome):
    """X_treino, X_teste, y_treino, y_teste (classes 0..k-1) e os nomes das classes."""
    return carregar(nome)


def amostra_busca(X_tr, y_tr):
    """Subamostra estratificada de até N_BUSCA linhas do treino (a mesma do Projeto 1)."""
    return subamostra(X_tr, y_tr, N_BUSCA)


def amostra_avaliacao_treino(X_tr, y_tr):
    """Subamostra estratificada de até N_AVALIACAO linhas do treino, para as métricas de treino."""
    return subamostra(X_tr, y_tr, N_AVALIACAO)


def prep_arvores(X):
    """Numéricas passam sem mudança (árvores só usam a ordem dos valores, e os limiares ficam nas
    unidades originais); as demais colunas recebem one-hot, com a mesma separação do Projeto 1.
    Vai dentro do Pipeline, então é ajustado só com o treino de cada fold."""
    numericas = list(X.select_dtypes("number").columns)
    categoricas = [c for c in X.columns if c not in numericas]
    return ColumnTransformer([
        ("num", "passthrough", numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas),
    ], verbose_feature_names_out=False)


def folds_iguais_ao_projeto1(X, y):
    """True se CV gera exatamente os folds que o cv=5 do GridSearchCV do Projeto 1 geraria."""
    nossos = list(CV.split(X, y))
    p1 = list(check_cv(5, y, classifier=True).split(X, y))
    return all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(nossos, p1))


def contagem_folds(nome, X, y, classes):
    """Quantos exemplos de cada classe há em cada fold de validação."""
    linhas = []
    for i, (treino, validacao) in enumerate(CV.split(X, y), start=1):
        cont = np.bincount(y[validacao], minlength=len(classes))
        linhas.append({"conjunto": nome, "fold": i, "linhas_treino": len(treino), "linhas_validacao": len(validacao),
                       **{c: int(n) for c, n in zip(classes, cont)}})
    return pd.DataFrame(linhas)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    PASTA_SAIDAS.mkdir(exist_ok=True)
    tabelas = []
    for nome in DATASETS:
        X_tr, X_te, y_tr, y_te, classes = dados(nome)
        split = np.load(PASTA_SAIDAS_P1 / f"{nome}_split.npz")
        X_busca, y_busca = amostra_busca(X_tr, y_tr)
        X_aval, _ = amostra_avaliacao_treino(X_tr, y_tr)
        colunas = prep_arvores(X_tr).fit(X_tr).get_feature_names_out()

        print(f"\n=== {nome} ===")
        print(f"treino: {len(X_tr)} | teste: {len(X_te)} | "
              f"mesmos índices do Projeto 1: {np.array_equal(X_tr.index, split['idx_treino'])}")
        props = pd.DataFrame({"treino_%": np.bincount(y_tr) / len(y_tr) * 100,
                              "teste_%": np.bincount(y_te) / len(y_te) * 100,
                              "busca_%": np.bincount(y_busca) / len(y_busca) * 100}, index=classes)
        print(props.round(2).to_string())
        print(f"subamostra da busca: {len(X_busca)} | subamostra das métricas de treino: {len(X_aval)}")
        print(f"folds iguais aos do Projeto 1: {folds_iguais_ao_projeto1(X_busca, y_busca)}")
        tab = contagem_folds(nome, X_busca, y_busca, classes)
        print("exemplos por classe em cada fold de validação:")
        print(tab.drop(columns="conjunto").to_string(index=False))
        print(f"menor contagem de uma classe num fold: {int(tab[classes].min().min())}")
        print(f"colunas depois do pré-processamento: {X_tr.shape[1]} atributos -> {len(colunas)} colunas")
        tabelas.append(tab.melt(id_vars=["conjunto", "fold", "linhas_treino", "linhas_validacao"],
                                var_name="classe", value_name="exemplos_validacao"))

    caminho = PASTA_SAIDAS / "prep_folds.csv"
    salvar_csv(pd.concat(tabelas, ignore_index=True), caminho)
    print(f"\nContagem por fold salva em {caminho}")


if __name__ == "__main__":
    main()
