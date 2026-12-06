"""Mini-projeto II, etapa 5: comparação dos três métodos entre si e com o Projeto 1 (nenhum modelo é treinado).

    python Projeto2/etapa5_comparacao.py     (rode antes as etapas 2, 3 e 4)

Lê os resultados salvos (.joblib) das etapas 2 a 4 e do Projeto 1 (mesma divisão treino/teste) e gera:
  - p2_metricas_todos.csv: métricas de treino e teste, validação e custo dos 3 métodos + linha de base;
  - p2_todos_os_metodos.csv: F1, acurácia e revocação da classe rara no teste dos 7 métodos dos dois projetos;
  - p2_significancia.csv: melhor método do Projeto 2 (por F1 macro) contra os outros dois e contra o
    melhor do Projeto 1 (McNemar e bootstrap do F1, a mesma função do Projeto 1);
  - p2_matrizes_confusao.svg e p2_painel_comparacao.svg.
"""
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etapa1_preparacao import DATASETS, PASTA_P1, PASTA_SAIDAS, dados, metricas, salvar_csv
from projeto1 import comparar

METODOS = {"arvore": "Árvore de decisão", "floresta": "Floresta aleatória", "xgb": "XGBoost"}
CORES_P2 = {"Árvore de decisão": "#257de0", "Floresta aleatória": "#00b894", "XGBoost": "#f47230"}
COR_P1 = "#b5b5b5"


def resultados_p2(nome):
    return {rotulo: joblib.load(PASTA_SAIDAS / f"{prefixo}_{nome}_resultados.joblib")
            for prefixo, rotulo in METODOS.items()}


def resultados_p1(nome):
    return joblib.load(PASTA_P1 / "saidas" / f"{nome}_resultados.joblib")


def linha_de_base(nome):
    """Sempre a classe majoritária do treino, medida no teste."""
    _, _, y_tr, y_te, _ = dados(nome)
    return metricas(y_te, np.full(len(y_te), np.bincount(y_tr).argmax()))


def tabela_metricas(nome, r2):
    linhas = [{"conjunto": nome, "modelo": "Linha de base", **{f"{k}_teste": v for k, v in linha_de_base(nome).items()}}]
    for modelo, r in r2.items():
        linhas.append({"conjunto": nome, "modelo": modelo,
                       **{f"{k}_teste": v for k, v in r["teste"].items()},
                       **{f"{k}_treino": v for k, v in r["treino"].items()},
                       "f1_validacao": r["f1_validacao"], "parametros": r["parametros"],
                       "tempo_busca_s": r["tempo_busca_s"], "tempo_treino_s": r["tempo_treino_s"],
                       "tempo_predicao_s": r["tempo_predicao_s"]})
    return pd.DataFrame(linhas)


def tabela_todos(nome, r1, r2):
    linhas = []
    for projeto, modelos in (("I", r1["modelos"]), ("II", r2)):
        for modelo, r in modelos.items():
            linhas.append({"conjunto": nome, "projeto": projeto, "modelo": modelo, "f1_teste": r["teste"]["f1"],
                           "acuracia_teste": r["teste"]["acuracia"],
                           "revocacao_classe_rara_teste": r["teste"]["revocacao_classe_rara"]})
    return pd.DataFrame(linhas)


def significancia(nome, r1, r2, k):
    """Melhor do Projeto 2 por F1 macro contra os outros do Projeto 2 e contra o melhor do Projeto 1."""
    y = r1["y_teste"]
    for r in r2.values():
        assert np.array_equal(r["y_teste"], y), "todos os modelos precisam do mesmo conjunto de teste"
    melhor = max(r2, key=lambda m: r2[m]["teste"]["f1"])
    melhor_p1 = max(r1["modelos"], key=lambda m: r1["modelos"][m]["teste"]["f1"])
    rivais = [(m, "II", r2[m]) for m in r2 if m != melhor] + [(melhor_p1, "I", r1["modelos"][melhor_p1])]
    linhas = []
    for outro, projeto, r in rivais:
        p, (inf, sup) = comparar(y, r2[melhor]["pred_teste"], r["pred_teste"], k)
        linhas.append({"conjunto": nome, "melhor_p2": melhor, "comparado_com": f"{outro} (Projeto {projeto})",
                       "dif_f1": r2[melhor]["teste"]["f1"] - r["teste"]["f1"], "ic95_inf": inf, "ic95_sup": sup,
                       "dif_acuracia": r2[melhor]["teste"]["acuracia"] - r["teste"]["acuracia"], "p_mcnemar": p})
    return pd.DataFrame(linhas)


def _curto(classe):
    return str(classe).split("-")[0]


def figura_matrizes(todos, caminho):
    fig, eixos = plt.subplots(len(todos), len(METODOS), figsize=(11, 3.4 * len(todos)), squeeze=False)
    for i, (nome, (r2, classes)) in enumerate(todos.items()):
        rotulos = [_curto(c) for c in classes]
        for j, (modelo, r) in enumerate(r2.items()):
            ax, cm = eixos[i, j], r["matriz_confusao"]
            fracao = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(fracao, cmap="Blues", vmin=0, vmax=1)
            for a in range(len(classes)):
                for b in range(len(classes)):
                    cor = "white" if fracao[a, b] > 0.55 else "#191919"
                    ax.text(b, a, f"{cm[a, b]:,}".replace(",", ".") + f"\n{fracao[a, b]:.0%}",
                            ha="center", va="center", fontsize=7.5 if len(classes) > 2 else 9, color=cor)
            ax.set_xticks(range(len(classes)), rotulos, fontsize=8, rotation=30 if len(classes) > 2 else 0)
            ax.set_yticks(range(len(classes)), rotulos, fontsize=8)
            ax.set_title(f"{nome}: {modelo}\nF1 macro = {r['teste']['f1']:.3f}", fontsize=9.5, color="#191919")
            if i == len(todos) - 1:
                ax.set_xlabel("classe prevista", color="#666666", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("classe real", color="#666666", fontsize=8.5)
    fig.suptitle("Matrizes de confusão no teste (contagem e fração de cada classe real)", fontsize=11)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def figura_painel(todos, bases, caminho):
    metricas_painel = [("f1_teste", "F1 macro"), ("acuracia_teste", "acurácia"),
                       ("revocacao_classe_rara_teste", "revocação da classe rara")]
    nomes = list(todos)
    fig, eixos = plt.subplots(len(nomes), len(metricas_painel), figsize=(11, 3.0 * len(nomes)), squeeze=False)
    for i, nome in enumerate(nomes):
        tab = todos[nome].iloc[::-1].reset_index(drop=True)          # Projeto 1 embaixo, Projeto 2 em cima
        cores = [CORES_P2.get(m, COR_P1) for m in tab["modelo"]]
        rotulos = [f"{m} ({p})" for m, p in zip(tab["modelo"], tab["projeto"])]
        for j, (col, titulo) in enumerate(metricas_painel):
            ax = eixos[i, j]
            ax.barh(range(len(tab)), tab[col], color=cores, height=0.7)
            melhor = tab[col].idxmax()
            for y, v in enumerate(tab[col]):
                ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7.5,
                        fontweight="bold" if y == melhor else "normal", color="#191919")
            base = bases[nome][col.removesuffix("_teste")]
            ax.axvline(base, color="#666666", ls="--", lw=1)
            ax.set_yticks(range(len(tab)), rotulos if j == 0 else [""] * len(tab), fontsize=8)
            ax.set_xlim(0, max(tab[col].max(), base) * 1.18)
            ax.set_title(f"{nome}: {titulo}", fontsize=9.5, color="#191919")
            ax.grid(axis="x", color="#e7e7e7")
            ax.set_axisbelow(True)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            for lado in ("left", "bottom"):
                ax.spines[lado].set_color("#c2c2c2")
    fig.suptitle("Teste: os 7 métodos dos Projetos I (cinza) e II (cores); tracejado = linha de base "
                 "(sempre a classe majoritária)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    metricas_todas, todos, sigs, matrizes, bases = [], {}, [], {}, {}
    for nome in DATASETS:
        r1, r2 = resultados_p1(nome), resultados_p2(nome)
        classes = r1["classes"]
        assert list(classes) == list(r2["XGBoost"]["classes"]), "classes codificadas na mesma ordem"
        metricas_todas.append(tabela_metricas(nome, r2))
        todos[nome] = tabela_todos(nome, r1, r2)
        sigs.append(significancia(nome, r1, r2, len(classes)))
        matrizes[nome] = (r2, classes)
        bases[nome] = linha_de_base(nome)

    tab_metricas = pd.concat(metricas_todas, ignore_index=True)
    tab_todos = pd.concat(todos.values(), ignore_index=True)
    tab_sig = pd.concat(sigs, ignore_index=True)
    salvar_csv(tab_metricas.round(4), PASTA_SAIDAS / "p2_metricas_todos.csv")
    salvar_csv(tab_todos.round(4), PASTA_SAIDAS / "p2_todos_os_metodos.csv")
    salvar_csv(tab_sig.round(4), PASTA_SAIDAS / "p2_significancia.csv")
    figura_matrizes(matrizes, PASTA_SAIDAS / "p2_matrizes_confusao.svg")
    figura_painel(todos, bases, PASTA_SAIDAS / "p2_painel_comparacao.svg")

    colunas = ["conjunto", "modelo", "acuracia_teste", "precisao_teste", "revocacao_teste", "f1_teste",
               "revocacao_classe_rara_teste", "f1_treino", "f1_validacao", "tempo_treino_s"]
    print("Projeto 2 (teste completo; treino = subamostra de 20 000 no CDC):")
    print(tab_metricas[colunas].round(3).to_string(index=False))
    print("\nOs 7 métodos (F1 macro no teste):")
    print(tab_todos.pivot(index=["projeto", "modelo"], columns="conjunto", values="f1_teste").round(3).to_string())
    print("\nSignificância (melhor do Projeto 2 contra os demais):")
    print(tab_sig.round(4).to_string(index=False))
    print(f"\nSaídas em {PASTA_SAIDAS} (prefixo p2_)")


if __name__ == "__main__":
    main()
