"""Mini-projeto III, etapa 1: dados e métricas comuns às etapas seguintes (nenhum modelo é treinado aqui).

    python Projeto3/etapa1_preparacao.py

  - baixa o MNIST pelo torchvision (uma vez só, em Projeto3/data/, fora do git);
  - separa do treino uma validação estratificada de 10 000 imagens e salva os índices, para que o MLP e a
    CNN usem exatamente a mesma divisão (se o arquivo já existe, ele é lido, nunca refeito);
  - calcula a média e o desvio padrão dos pixels só na parte de treino (a validação e o teste não entram);
  - grava a contagem por classe, as estatísticas e uma figura com exemplos em Projeto3/saidas/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
from torchvision.datasets import MNIST

PASTA = Path(__file__).resolve().parent
PASTA_DADOS = PASTA / "data"
PASTA_SAIDAS = PASTA / "saidas"
ARQUIVO_DIVISAO = PASTA_SAIDAS / "divisao_treino_validacao.npz"
SEMENTE = 42
N_VALIDACAO = 10_000
CLASSES = list(range(10))
TINTA, TINTA_2 = "#191919", "#666666"


def salvar_csv(df, caminho):
    """CSV para abrir no Excel em português: separador ';' e vírgula decimal (como nos projetos I e II)."""
    df.to_csv(caminho, sep=";", decimal=",", encoding="utf-8-sig", index=False)


def carregar_mnist(parte):
    """Imagens (N, 28, 28) em uint8, de 0 a 255, e rótulos (N,) de 0 a 9. parte: 'treino' ou 'teste'."""
    ds = MNIST(PASTA_DADOS, train=(parte == "treino"), download=True)
    return ds.data.numpy(), ds.targets.numpy()


def dividir_treino_validacao(y, n_validacao=N_VALIDACAO, semente=SEMENTE):
    """Índices (ordenados) de treino e de validação, com a mesma proporção de cada dígito nas duas partes."""
    idx_tr, idx_val = train_test_split(np.arange(len(y)), test_size=n_validacao, stratify=y,
                                       random_state=semente)
    return np.sort(idx_tr), np.sort(idx_val)


def carregar_divisao():
    """Lê os índices salvos. Todas as etapas usam esta função, para nunca gerar outra divisão."""
    with np.load(ARQUIVO_DIVISAO) as f:
        return f["treino"], f["validacao"]


def estatisticas_pixels(X):
    """Média e desvio padrão de todos os pixels, na escala [0, 1] (a do ToTensor do torchvision)."""
    x = X.astype(np.float64) / 255.0
    return float(x.mean()), float(x.std())


def normalizar(X, media, desvio):
    """Tensor float32 (N, 1, 28, 28) com (pixel/255 - média) / desvio: o formato que MLP e CNN recebem."""
    x = torch.from_numpy(X).float().div(255.0).unsqueeze(1)
    return (x - media) / desvio


def conjuntos():
    """Treino, validação e teste prontos para o PyTorch (TensorDataset), normalizados com as estatísticas
    do treino, e as próprias estatísticas. É o ponto de entrada das etapas 2 e 3."""
    X, y = carregar_mnist("treino")
    X_te, y_te = carregar_mnist("teste")
    idx_tr, idx_val = carregar_divisao()
    media, desvio = estatisticas_pixels(X[idx_tr])

    def ds(Xp, yp):
        return TensorDataset(normalizar(Xp, media, desvio), torch.from_numpy(yp).long())

    return {"treino": ds(X[idx_tr], y[idx_tr]), "validacao": ds(X[idx_val], y[idx_val]),
            "teste": ds(X_te, y_te)}, (media, desvio)


def metricas(y, pred):
    """Acurácia e precisão, revocação e F1 em média macro (zero_division=0, como nos projetos I e II),
    e a matriz de confusão (linhas: classe real; colunas: classe prevista)."""
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", labels=CLASSES, zero_division=0)
    return {"acuracia": accuracy_score(y, pred), "precisao": p, "revocacao": r, "f1": f1,
            "matriz_confusao": confusion_matrix(y, pred, labels=CLASSES)}


def contagem_por_classe(y_tr, y_val, y_te):
    """Número de imagens de cada dígito em treino, validação e teste."""
    tab = pd.DataFrame({"digito": CLASSES})
    for nome, y in (("treino", y_tr), ("validacao", y_val), ("teste", y_te)):
        tab[nome] = np.bincount(y, minlength=10)
    return tab


def figura_exemplos(X, y, por_classe=8, semente=SEMENTE):
    """Grade com por_classe exemplos sorteados de cada dígito (uma linha por dígito)."""
    rng = np.random.default_rng(semente)
    fig, eixos = plt.subplots(10, por_classe, figsize=(por_classe * 0.75, 10 * 0.75))
    for d in CLASSES:
        escolhidos = rng.choice(np.flatnonzero(y == d), por_classe, replace=False)
        for j, i in enumerate(escolhidos):
            ax = eixos[d, j]
            ax.imshow(X[i], cmap="gray_r", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            for lado in ax.spines.values():
                lado.set_color("#e7e7e7")
        eixos[d, 0].set_ylabel(str(d), rotation=0, labelpad=10, fontsize=11, color=TINTA, va="center")
    fig.suptitle("MNIST: exemplos do treino (uma linha por dígito)", color=TINTA, fontsize=11)
    fig.tight_layout()
    return fig


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # acentos no terminal do Windows
    PASTA_SAIDAS.mkdir(exist_ok=True)
    X, y = carregar_mnist("treino")
    X_te, y_te = carregar_mnist("teste")
    print(f"treino: {X.shape}, teste: {X_te.shape}, pixels de {X.min()} a {X.max()} ({X.dtype})")

    if ARQUIVO_DIVISAO.exists():
        print(f"divisão lida de {ARQUIVO_DIVISAO.name} (não é refeita)")
    else:
        idx_tr, idx_val = dividir_treino_validacao(y)
        np.savez(ARQUIVO_DIVISAO, treino=idx_tr, validacao=idx_val)
        print(f"divisão criada e salva em {ARQUIVO_DIVISAO.name}")
    idx_tr, idx_val = carregar_divisao()
    print(f"treino: {len(idx_tr)}, validação: {len(idx_val)}, teste: {len(y_te)}")

    cont = contagem_por_classe(y[idx_tr], y[idx_val], y_te)
    salvar_csv(cont, PASTA_SAIDAS / "dados_contagem_classes.csv")
    print("\nimagens por dígito:\n" + cont.to_string(index=False))

    media, desvio = estatisticas_pixels(X[idx_tr])
    salvar_csv(pd.DataFrame([{"conjunto": "treino (sem a validação)", "imagens": len(idx_tr),
                              "media": media, "desvio": desvio}]),
               PASTA_SAIDAS / "dados_normalizacao.csv")
    print(f"\nnormalização (pixels em [0, 1], só a parte de treino): média = {media:.4f}, desvio = {desvio:.4f}")

    figura_exemplos(X[idx_tr], y[idx_tr]).savefig(PASTA_SAIDAS / "dados_exemplos.svg")
    print("figura: dados_exemplos.svg")


if __name__ == "__main__":
    main()
