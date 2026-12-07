"""Mini-projeto III, etapa 4: comparação entre o MLP escolhido (etapa 2) e a CNN (etapa 3).

    python Projeto3/etapa4_comparacao.py   (rode as etapas 2 e 3 antes)

Nenhuma rede é treinada aqui: tudo vem dos arquivos salvos nas etapas anteriores.
  - tabela com desempenho no teste, número de parâmetros, operações por imagem e tempo de treino;
  - teste exato de McNemar (o mesmo dos projetos I e II) sobre os acertos das duas redes no teste;
  - figuras: curvas de perda das duas redes, matrizes de confusão lado a lado e exemplos de dígitos trocados.
"""
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from torch import nn

from etapa1_preparacao import CLASSES, PASTA_SAIDAS, TINTA, TINTA_2, carregar_mnist, salvar_csv
from etapa2_mlp import EPOCAS, criar_mlp
from etapa3_cnn import criar_lenet

CORES = {"MLP": "#257de0", "CNN": "#f47230"}


def ler(nome):
    return pd.read_csv(PASTA_SAIDAS / nome, sep=";", decimal=",")


def carregar_resultados():
    """Resultados salvos das duas redes: dicionário {'MLP': ..., 'CNN': ...} com o modelo (pesos da melhor
    época), as métricas por conjunto, a curva de perda e as predições do teste."""
    mlp, cnn = joblib.load(PASTA_SAIDAS / "mlp_resultados.joblib"), joblib.load(PASTA_SAIDAS / "cnn_resultados.joblib")
    assert np.array_equal(mlp["y_teste"], cnn["y_teste"]), "as duas redes precisam usar o mesmo teste"
    curvas_mlp = ler("mlp_curvas.csv")
    curvas_mlp = curvas_mlp[(curvas_mlp["n_camadas"] == mlp["n_camadas"]) & (curvas_mlp["n_neuronios"] == mlp["n_neuronios"])]
    modelo_mlp = criar_mlp(mlp["n_camadas"], mlp["n_neuronios"])
    modelo_mlp.load_state_dict(mlp["estado"])
    modelo_cnn = criar_lenet()
    modelo_cnn.load_state_dict(cnn["estado"])
    return {
        "MLP": {**mlp, "modelo": modelo_mlp, "metricas": ler("mlp_metricas.csv").set_index("conjunto"),
                "curvas": curvas_mlp.reset_index(drop=True),
                "arquitetura": f"{mlp['n_camadas']} camada oculta de {mlp['n_neuronios']}"
                               if mlp["n_camadas"] == 1 else f"{mlp['n_camadas']} camadas de {mlp['n_neuronios']}"},
        "CNN": {**cnn, "modelo": modelo_cnn, "metricas": ler("cnn_metricas.csv").set_index("conjunto"),
                "curvas": ler("cnn_curvas.csv"), "arquitetura": "LeNet (conv 6, conv 16, 120, 84)"},
    }


@torch.no_grad()
def contar_operacoes(modelo):
    """Multiplicações-e-somas para classificar uma imagem 28x28, camada a camada:
    Linear: entradas x saídas; Conv2d: (canais de saída x altura x largura da saída) x (canais de entrada x
    altura x largura do filtro). Pooling e ReLU não têm pesos e ficam de fora (são comparações)."""
    total = []

    def contar(camada, _entrada, saida):
        if isinstance(camada, nn.Linear):
            total.append(camada.in_features * camada.out_features)
        elif isinstance(camada, nn.Conv2d):
            total.append(saida[0].numel() * camada.in_channels * camada.kernel_size[0] * camada.kernel_size[1])

    ganchos = [c.register_forward_hook(contar) for c in modelo.modules() if isinstance(c, (nn.Linear, nn.Conv2d))]
    modelo.eval()
    modelo(torch.zeros(1, 1, 28, 28))
    for g in ganchos:
        g.remove()
    return int(sum(total))


def mcnemar(acerto_a, acerto_b):
    """Teste exato de McNemar: só contam as imagens em que um modelo acerta e o outro erra. Sem diferença
    real, cada uma dessas discordâncias cai para um lado ou outro com probabilidade 1/2 (binomial)."""
    so_a = int(np.sum(acerto_a & ~acerto_b))
    so_b = int(np.sum(~acerto_a & acerto_b))
    p = binomtest(min(so_a, so_b), so_a + so_b, 0.5).pvalue if so_a + so_b > 0 else 1.0
    return {"so_a_acerta": so_a, "so_b_acerta": so_b, "p_mcnemar": float(p)}


def tabela_comparacao(res):
    """Uma linha por rede: desempenho no teste, perdas de treino e teste, tamanho e custo."""
    linhas = []
    for nome, r in res.items():
        met = r["metricas"]
        linhas.append({
            "modelo": nome, "arquitetura": r["arquitetura"], "n_parametros": r["n_parametros"],
            "operacoes_por_imagem": contar_operacoes(r["modelo"]), "melhor_epoca": r["melhor_epoca"],
            "tempo_treino_s": r["tempo_treino_s"], "tempo_por_epoca_s": r["tempo_treino_s"] / EPOCAS,
            "perda_treino": met.loc["treino", "perda"], "perda_teste": met.loc["teste", "perda"],
            **{f"{k}_teste": met.loc["teste", k] for k in ("acuracia", "precisao", "revocacao", "f1")},
            "erros_teste": int(np.sum(r["pred_teste"] != r["y_teste"])),
        })
    return pd.DataFrame(linhas)


def _estilo(ax):
    ax.grid(color="#e7e7e7", lw=0.6)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)


def figura_perdas(res):
    """Perda de treino (contínua) e de validação (tracejada) das duas redes; o ponto marca a melhor época."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for nome, r in res.items():
        c, cor = r["curvas"], CORES[nome]
        ax.plot(c["epoca"], c["perda_treino"], color=cor, lw=1.8, label=f"{nome}: treino")
        ax.plot(c["epoca"], c["perda_validacao"], color=cor, lw=1.8, ls="--", label=f"{nome}: validação")
        melhor = c.loc[c["epoca"] == r["melhor_epoca"]]
        ax.plot(melhor["epoca"], melhor["perda_validacao"], "o", color=cor, ms=6)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("época", color=TINTA_2), ax.set_ylabel("entropia cruzada (escala log)", color=TINTA_2)
    ax.set_title("Perda por época (ponto = época escolhida pela validação)", color=TINTA, fontsize=10)
    _estilo(ax)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def figura_matrizes(res):
    """As duas matrizes de confusão do teste lado a lado; só os erros recebem cor (mesma escala nas duas)."""
    fig, eixos = plt.subplots(1, 2, figsize=(9.6, 4.4))
    maximo = max(np.max(r["matriz_confusao"] - np.diag(np.diag(r["matriz_confusao"]))) for r in res.values())
    for ax, (nome, r) in zip(eixos, res.items()):
        m = r["matriz_confusao"]
        fora = m.astype(float).copy()
        np.fill_diagonal(fora, np.nan)
        ax.imshow(fora, cmap="Oranges", vmin=0, vmax=maximo)
        for i in CLASSES:
            for j in CLASSES:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                        color="#257de0" if i == j else TINTA, fontweight="bold" if i == j else "normal")
        ax.set_xticks(CLASSES), ax.set_yticks(CLASSES)
        ax.set_xlabel("dígito previsto", color=TINTA_2), ax.set_ylabel("dígito real", color=TINTA_2)
        ax.set_title(f"{nome}: {np.sum(r['pred_teste'] != r['y_teste'])} erros em {len(r['y_teste'])}",
                     color=TINTA, fontsize=10)
    fig.suptitle("Matrizes de confusão no teste (linhas: real; colunas: previsto)", color=TINTA, fontsize=11)
    fig.tight_layout()
    return fig


def exemplos_de_erros(y, pred, pares, por_par=6):
    """Para cada par {a, b}, os primeiros índices do teste em que a foi previsto como b ou b como a."""
    escolhidos = {}
    for a, b in pares:
        trocados = np.flatnonzero(((y == a) & (pred == b)) | ((y == b) & (pred == a)))
        escolhidos[(a, b)] = trocados[:por_par]
    return escolhidos


def figura_erros(X_teste, res, pares, por_par=6):
    """Dígitos do teste que o MLP trocou nos pares mais confundidos, com a classe real e a prevista por cada rede."""
    y, pred_mlp, pred_cnn = res["MLP"]["y_teste"], res["MLP"]["pred_teste"], res["CNN"]["pred_teste"]
    escolhidos = exemplos_de_erros(y, pred_mlp, pares, por_par)
    fig, eixos = plt.subplots(len(pares), por_par, figsize=(por_par * 1.25, len(pares) * 1.55))
    for linha, par in zip(np.atleast_2d(eixos), pares):
        for ax in linha:
            ax.axis("off")
        for ax, i in zip(linha, escolhidos[par]):
            ax.imshow(X_teste[i], cmap="gray_r", vmin=0, vmax=255)
            cor = "#00b894" if pred_cnn[i] == y[i] else TINTA
            ax.set_title(f"real {y[i]}\nMLP {pred_mlp[i]} | CNN {pred_cnn[i]}", fontsize=7, color=cor)
    fig.suptitle("Erros do MLP nos pares mais confundidos (verde: a CNN acertou)", color=TINTA, fontsize=10)
    fig.tight_layout()
    return fig


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    res = carregar_resultados()

    tab = tabela_comparacao(res)
    salvar_csv(tab, PASTA_SAIDAS / "comparacao_metricas.csv")
    print(tab.drop(columns="arquitetura").round(4).T.to_string(header=False))

    acerto = {n: r["pred_teste"] == r["y_teste"] for n, r in res.items()}
    sig = mcnemar(acerto["MLP"], acerto["CNN"])
    sig = {"modelo_a": "MLP", "modelo_b": "CNN", **sig,
           "diferenca_acuracia_b_menos_a": float(acerto["CNN"].mean() - acerto["MLP"].mean())}
    salvar_csv(pd.DataFrame([sig]), PASTA_SAIDAS / "comparacao_significancia.csv")
    print(f"\nMcNemar: só o MLP acerta {sig['so_a_acerta']}, só a CNN acerta {sig['so_b_acerta']}, "
          f"p = {sig['p_mcnemar']:.2g}")

    pares = [tuple(p) for p in ler("mlp_confusoes.csv")[["digito_a", "digito_b"]].head(3).to_numpy()]
    X_teste, _ = carregar_mnist("teste")
    figura_perdas(res).savefig(PASTA_SAIDAS / "comparacao_perdas.svg")
    figura_matrizes(res).savefig(PASTA_SAIDAS / "comparacao_matrizes.svg")
    figura_erros(X_teste, res, pares).savefig(PASTA_SAIDAS / "comparacao_erros.svg")
    print("\narquivos: comparacao_metricas.csv, comparacao_significancia.csv, comparacao_perdas.svg, "
          "comparacao_matrizes.svg, comparacao_erros.svg")


if __name__ == "__main__":
    main()
