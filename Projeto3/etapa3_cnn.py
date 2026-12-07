"""Mini-projeto III, etapa 3: CNN pequena no estilo LeNet no MNIST.

    python Projeto3/etapa3_cnn.py

  - convolução (6 filtros 5x5), max pooling, convolução (16 filtros 5x5), max pooling e 3 camadas lineares
    (120, 84 e 10), com ReLU; tamanhos da LeNet clássica, sem busca de hiperparâmetros;
  - o mesmo treino do MLP (treinar/avaliar da etapa 2): mesma divisão, SGD puro com taxa 0,1, lotes de 128,
    20 épocas e os pesos da época de menor perda de validação;
  - grava em Projeto3/saidas/ a curva de perda, as métricas, a matriz de confusão e os pares mais confundidos.
"""
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator
from torch import nn

from etapa1_preparacao import CLASSES, PASTA_SAIDAS, SEMENTE, TINTA, TINTA_2, conjuntos, salvar_csv
from etapa2_mlp import (EPOCAS, LOTE, TAXA, contar_parametros, figura_matriz, metricas_por_conjunto,
                        pares_mais_confundidos, treinar)


class LeNet(nn.Module):
    """atributos: extrai mapas de características preservando a vizinhança dos pixels;
    classificador: camadas lineares sobre os 16 mapas de 5x5 achatados (400 números)."""

    def __init__(self):
        super().__init__()
        self.atributos = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(),    # 1x28x28 -> 6x28x28
            nn.MaxPool2d(2),                                         #         -> 6x14x14
            nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(),              #         -> 16x10x10
            nn.MaxPool2d(2),                                         #         -> 16x5x5
        )
        self.classificador = nn.Sequential(
            nn.Flatten(),                                            # 16*5*5 = 400
            nn.Linear(400, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, len(CLASSES)),                             # logits; a softmax fica na perda
        )

    def forward(self, x):
        return self.classificador(self.atributos(x))


def criar_lenet(semente=SEMENTE):
    """LeNet com os pesos iniciais sorteados sempre da mesma forma (semente fixa)."""
    torch.manual_seed(semente)
    return LeNet()


@torch.no_grad()
def formas_intermediarias(modelo):
    """Formato (canais, altura, largura) da saída de cada camada de 'atributos', para uma imagem 28x28."""
    x, formas = torch.zeros(1, 1, 28, 28), []
    for camada in modelo.atributos:
        x = camada(x)
        formas.append((type(camada).__name__, tuple(x.shape[1:])))
    return formas


def figura_perda(historico, melhor_epoca, titulo):
    """Perda de treino (contínua) e de validação (tracejada) por época; o pontilhado marca a época escolhida."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(historico["epoca"], historico["perda_treino"], color="#257de0", lw=1.8, label="treino")
    ax.plot(historico["epoca"], historico["perda_validacao"], color="#257de0", lw=1.8, ls="--", label="validação")
    ax.axvline(melhor_epoca, color=TINTA_2, lw=0.8, ls=":")
    ax.text(melhor_epoca, ax.get_ylim()[1], f" época {melhor_epoca}", color=TINTA_2, fontsize=8, va="top")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("época", color=TINTA_2), ax.set_ylabel("entropia cruzada (escala log)", color=TINTA_2)
    ax.set_title(titulo, color=TINTA, fontsize=10)
    ax.grid(color="#e7e7e7", lw=0.6)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ds, _ = conjuntos()
    modelo = criar_lenet()
    print("formas após cada camada:", ", ".join(f"{n} {f}" for n, f in formas_intermediarias(modelo)))
    n_param = contar_parametros(modelo)
    print(f"parâmetros: {n_param}; treino: {EPOCAS} épocas, SGD taxa {TAXA}, lote {LOTE}")

    r = treinar(modelo, ds)
    historico, melhor_epoca = r["historico"], r["melhor_epoca"]
    salvar_csv(historico, PASTA_SAIDAS / "cnn_curvas.csv")
    print("\n" + historico.round(4).to_string(index=False))
    print(f"\nmelhor época: {melhor_epoca}; tempo de treino: {r['tempo_s']:.0f} s")

    tab_met, pred_teste, matriz = metricas_por_conjunto(modelo, ds)
    salvar_csv(tab_met.assign(n_parametros=n_param, melhor_epoca=melhor_epoca, tempo_treino_s=r["tempo_s"]),
               PASTA_SAIDAS / "cnn_metricas.csv")
    print("\n" + tab_met.round(4).to_string(index=False))
    pares = pares_mais_confundidos(matriz)
    salvar_csv(pares, PASTA_SAIDAS / "cnn_confusoes.csv")
    print("\npares mais confundidos no teste:\n" + pares.to_string(index=False))

    figura_perda(historico, melhor_epoca, "CNN (LeNet): perda por época").savefig(PASTA_SAIDAS / "cnn_perdas.svg")
    figura_matriz(matriz, "CNN (LeNet): matriz de confusão no teste").savefig(PASTA_SAIDAS / "cnn_matriz_confusao.svg")
    joblib.dump({"estado": modelo.state_dict(), "n_parametros": n_param, "melhor_epoca": melhor_epoca,
                 "tempo_treino_s": r["tempo_s"], "pred_teste": pred_teste,
                 "y_teste": ds["teste"].tensors[1].numpy(), "matriz_confusao": matriz},
                PASTA_SAIDAS / "cnn_resultados.joblib")
    print("\narquivos: cnn_curvas.csv, cnn_metricas.csv, cnn_confusoes.csv, cnn_perdas.svg, "
          "cnn_matriz_confusao.svg, cnn_resultados.joblib")


if __name__ == "__main__":
    main()
