"""Mini-projeto III, etapa 2: MLP com softmax no MNIST.

    python Projeto3/etapa2_mlp.py

  - grade de 9 arquiteturas: 1, 2 ou 3 camadas ocultas com 128, 256 ou 512 neurônios (ReLU);
  - SGD puro (taxa 0,1), lotes de 128, 20 épocas; fica com os pesos da época de menor perda de validação;
  - a arquitetura final é a de menor perda de validação; o teste só é usado nela;
  - grava em Projeto3/saidas/ as curvas de perda, as métricas, a matriz de confusão e os pares mais confundidos.
As funções treinar e avaliar são reutilizadas pela CNN na etapa 3, para as duas redes terem o mesmo treino.
"""
import copy
import itertools
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from etapa1_preparacao import CLASSES, PASTA_SAIDAS, SEMENTE, TINTA, TINTA_2, conjuntos, metricas, salvar_csv

EPOCAS = 20
LOTE = 128
TAXA = 0.1
GRADE = {"n_camadas": [1, 2, 3], "n_neuronios": [128, 256, 512]}
CORES = {128: "#257de0", 256: "#f47230", 512: "#00b894"}


class MLP(nn.Module):
    """Achata a imagem 28x28 em 784 números, aplica n_camadas camadas ocultas (Linear + ReLU) com
    n_neuronios cada e termina numa camada Linear com 10 saídas (uma por dígito). A softmax não fica aqui:
    a CrossEntropyLoss aplica softmax + entropia cruzada de uma vez, o que é numericamente mais estável."""

    def __init__(self, n_camadas, n_neuronios):
        super().__init__()
        camadas, entrada = [nn.Flatten()], 28 * 28
        for _ in range(n_camadas):
            camadas += [nn.Linear(entrada, n_neuronios), nn.ReLU()]
            entrada = n_neuronios
        camadas.append(nn.Linear(entrada, len(CLASSES)))
        self.rede = nn.Sequential(*camadas)

    def forward(self, x):
        return self.rede(x)


def criar_mlp(n_camadas, n_neuronios, semente=SEMENTE):
    """MLP com os pesos iniciais sorteados sempre da mesma forma (semente fixa)."""
    torch.manual_seed(semente)
    return MLP(n_camadas, n_neuronios)


def contar_parametros(modelo):
    """Número de pesos e vieses treináveis."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


@torch.no_grad()
def avaliar(modelo, ds, lote=1000):
    """Perda média (entropia cruzada) e classes previstas (maior saída) num TensorDataset."""
    modelo.eval()
    X, y = ds.tensors
    soma, previstas = 0.0, []
    for i in range(0, len(y), lote):
        saida = modelo(X[i:i + lote])
        soma += F.cross_entropy(saida, y[i:i + lote], reduction="sum").item()
        previstas.append(saida.argmax(dim=1))
    return soma / len(y), torch.cat(previstas).numpy()


def treinar(modelo, ds, epocas=EPOCAS, taxa=TAXA, lote=LOTE, semente=SEMENTE):
    """Treina com SGD em lotes embaralhados (ordem fixada pela semente). Ao fim de cada época mede a perda
    de validação e guarda os pesos da melhor época, que são devolvidos no modelo ao final.
    Devolve o histórico (perda de treino = média dos lotes da época; perda de validação), a melhor época
    e o tempo em segundos (inclui a avaliação de validação de cada época)."""
    X, y = ds["treino"].tensors
    otimizador = torch.optim.SGD(modelo.parameters(), lr=taxa)
    gerador = torch.Generator().manual_seed(semente)
    historico, melhor_perda, melhor_epoca, melhores_pesos = [], float("inf"), 0, None
    inicio = time.perf_counter()
    for epoca in range(1, epocas + 1):
        modelo.train()
        ordem, soma = torch.randperm(len(y), generator=gerador), 0.0
        for i in range(0, len(y), lote):
            idx = ordem[i:i + lote]
            otimizador.zero_grad()
            perda = F.cross_entropy(modelo(X[idx]), y[idx])
            perda.backward()                  # gradientes por retropropagação
            otimizador.step()                 # pesos <- pesos - taxa * gradiente
            soma += perda.item() * len(idx)
        perda_val, _ = avaliar(modelo, ds["validacao"])
        historico.append({"epoca": epoca, "perda_treino": soma / len(y), "perda_validacao": perda_val})
        if perda_val < melhor_perda:
            melhor_perda, melhor_epoca = perda_val, epoca
            melhores_pesos = copy.deepcopy(modelo.state_dict())
    tempo = time.perf_counter() - inicio
    modelo.load_state_dict(melhores_pesos)
    return {"historico": pd.DataFrame(historico), "melhor_epoca": melhor_epoca, "tempo_s": tempo}


def buscar(ds, grade=GRADE, **kw_treino):
    """Treina cada combinação da grade. Devolve a tabela (ordenada pela perda de validação), as curvas
    de todas as combinações e os modelos treinados (com os pesos da melhor época)."""
    y_val = ds["validacao"].tensors[1].numpy()
    linhas, curvas, modelos = [], [], {}
    for n_camadas, n_neuronios in itertools.product(grade["n_camadas"], grade["n_neuronios"]):
        modelo = criar_mlp(n_camadas, n_neuronios)
        r = treinar(modelo, ds, **kw_treino)
        perda_val, pred_val = avaliar(modelo, ds["validacao"])
        m = metricas(y_val, pred_val)
        linhas.append({"n_camadas": n_camadas, "n_neuronios": n_neuronios,
                       "n_parametros": contar_parametros(modelo), "melhor_epoca": r["melhor_epoca"],
                       "perda_validacao": perda_val, "acuracia_validacao": m["acuracia"],
                       "f1_validacao": m["f1"], "tempo_treino_s": r["tempo_s"]})
        curvas.append(r["historico"].assign(n_camadas=n_camadas, n_neuronios=n_neuronios))
        modelos[(n_camadas, n_neuronios)] = modelo
        print(f"  {n_camadas} x {n_neuronios:>3}: perda val. {perda_val:.4f} (época {r['melhor_epoca']:>2}), "
              f"F1 val. {m['f1']:.4f}, {r['tempo_s']:.0f} s")
    tabela = pd.DataFrame(linhas).sort_values("perda_validacao", kind="stable").reset_index(drop=True)
    return tabela, pd.concat(curvas, ignore_index=True), modelos


def pares_mais_confundidos(matriz, k=5):
    """Os k pares de dígitos {a, b} mais trocados entre si: a previsto como b mais b previsto como a."""
    linhas = [{"digito_a": a, "digito_b": b, "a_previsto_como_b": int(matriz[a, b]),
               "b_previsto_como_a": int(matriz[b, a]), "total": int(matriz[a, b] + matriz[b, a])}
              for a, b in itertools.combinations(range(len(matriz)), 2)]
    return pd.DataFrame(linhas).sort_values("total", ascending=False, kind="stable").head(k).reset_index(drop=True)


def figura_perdas(curvas, escolhido, melhor_epoca, titulo="MLP"):
    """Um painel por número de camadas; cada cor é uma largura; contínua = treino, tracejada = validação."""
    camadas = sorted(curvas["n_camadas"].unique())
    fig, eixos = plt.subplots(1, len(camadas), figsize=(4.2 * len(camadas), 3.4), sharey=True)
    for ax, nc in zip(np.atleast_1d(eixos), camadas):
        for nn_, cor in CORES.items():
            c = curvas[(curvas["n_camadas"] == nc) & (curvas["n_neuronios"] == nn_)]
            ax.plot(c["epoca"], c["perda_treino"], color=cor, lw=1.6, label=f"{nn_} neurônios: treino")
            ax.plot(c["epoca"], c["perda_validacao"], color=cor, lw=1.6, ls="--", label=f"{nn_}: validação")
        if nc == escolhido[0]:
            ax.axvline(melhor_epoca, color=TINTA_2, lw=0.8, ls=":")
            ax.text(melhor_epoca, ax.get_ylim()[1], f" escolhido ({escolhido[1]})", color=TINTA_2,
                    fontsize=8, va="top")
        ax.set_yscale("log")
        ax.set_title(f"{nc} camada{'s' if nc > 1 else ''} oculta{'s' if nc > 1 else ''}", color=TINTA, fontsize=10)
        ax.set_xlabel("época", color=TINTA_2)
        ax.grid(color="#e7e7e7", lw=0.6)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    np.atleast_1d(eixos)[0].set_ylabel("entropia cruzada (escala log)", color=TINTA_2)
    np.atleast_1d(eixos)[-1].legend(fontsize=7, frameon=False, ncol=1)
    fig.suptitle(f"{titulo}: perda por época (contínua = treino, tracejada = validação)", color=TINTA, fontsize=11)
    fig.tight_layout()
    return fig


def figura_matriz(matriz, titulo):
    """Matriz de confusão do teste com as contagens (linhas: dígito real; colunas: dígito previsto)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    fora = matriz.astype(float).copy()
    np.fill_diagonal(fora, np.nan)        # a cor destaca os erros; a diagonal só mostra o número
    ax.imshow(fora, cmap="Oranges")
    for i in range(len(matriz)):
        for j in range(len(matriz)):
            ax.text(j, i, matriz[i, j], ha="center", va="center", fontsize=7,
                    color=TINTA if i != j else "#257de0", fontweight="bold" if i == j else "normal")
    ax.set_xticks(CLASSES), ax.set_yticks(CLASSES)
    ax.set_xlabel("dígito previsto", color=TINTA_2), ax.set_ylabel("dígito real", color=TINTA_2)
    ax.set_title(titulo, color=TINTA, fontsize=10)
    fig.tight_layout()
    return fig


def metricas_por_conjunto(modelo, ds):
    """Perda e métricas (etapa 1) em treino, validação e teste; também devolve as predições do teste."""
    linhas, pred_teste = [], None
    for nome in ("treino", "validacao", "teste"):
        perda, pred = avaliar(modelo, ds[nome])
        m = metricas(ds[nome].tensors[1].numpy(), pred)
        linhas.append({"conjunto": nome, "perda": perda, **{k: m[k] for k in ("acuracia", "precisao", "revocacao", "f1")}})
        if nome == "teste":
            pred_teste, matriz = pred, m["matriz_confusao"]
    return pd.DataFrame(linhas), pred_teste, matriz


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ds, _ = conjuntos()
    print(f"busca: {len(GRADE['n_camadas']) * len(GRADE['n_neuronios'])} MLPs, {EPOCAS} épocas, SGD taxa {TAXA}, lote {LOTE}")
    tabela, curvas, modelos = buscar(ds)
    salvar_csv(tabela, PASTA_SAIDAS / "mlp_busca.csv")
    salvar_csv(curvas, PASTA_SAIDAS / "mlp_curvas.csv")

    melhor = tabela.iloc[0]
    escolhido = (int(melhor["n_camadas"]), int(melhor["n_neuronios"]))
    modelo = modelos[escolhido]
    print(f"\nescolhido: {escolhido[0]} camada(s) x {escolhido[1]} neurônios, "
          f"{int(melhor['n_parametros'])} parâmetros, época {int(melhor['melhor_epoca'])}")

    tab_met, pred_teste, matriz = metricas_por_conjunto(modelo, ds)
    salvar_csv(tab_met.assign(n_camadas=escolhido[0], n_neuronios=escolhido[1]), PASTA_SAIDAS / "mlp_metricas.csv")
    print("\n" + tab_met.round(4).to_string(index=False))
    pares = pares_mais_confundidos(matriz)
    salvar_csv(pares, PASTA_SAIDAS / "mlp_confusoes.csv")
    print("\npares mais confundidos no teste:\n" + pares.to_string(index=False))

    figura_perdas(curvas, escolhido, int(melhor["melhor_epoca"])).savefig(PASTA_SAIDAS / "mlp_perdas.svg")
    figura_matriz(matriz, f"MLP {escolhido[0]}x{escolhido[1]}: matriz de confusão no teste").savefig(
        PASTA_SAIDAS / "mlp_matriz_confusao.svg")
    joblib.dump({"n_camadas": escolhido[0], "n_neuronios": escolhido[1], "estado": modelo.state_dict(),
                 "n_parametros": int(melhor["n_parametros"]), "melhor_epoca": int(melhor["melhor_epoca"]),
                 "tempo_treino_s": float(melhor["tempo_treino_s"]), "pred_teste": pred_teste,
                 "y_teste": ds["teste"].tensors[1].numpy(), "matriz_confusao": matriz},
                PASTA_SAIDAS / "mlp_resultados.joblib")
    print("\narquivos: mlp_busca.csv, mlp_curvas.csv, mlp_metricas.csv, mlp_confusoes.csv, "
          "mlp_perdas.svg, mlp_matriz_confusao.svg, mlp_resultados.joblib")


if __name__ == "__main__":
    main()
