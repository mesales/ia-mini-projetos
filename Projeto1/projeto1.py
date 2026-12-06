import contextlib
import functools
import io
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

import graficos
from etapa1_dados import DATASETS, PASTA_SAIDAS, carregar_split, salvar_csv

SEMENTE = 42
CV = 5
N_BUSCA = 8000          # linhas do treino usadas no GridSearchCV
N_SVM = 20000           # linhas do treino usadas no ajuste final do SVC (custo cresce com n²)
N_AVALIACAO = 20000     # linhas do treino usadas nas métricas de treino
N_FRONTEIRA = 4000      # linhas usadas nos modelos 2D da região de fronteira
PESO_CLASSES = None     # "balanced" dá mais peso à classe rara no SVM e na regressão logística

# nome: (classificador, grade de hiperparâmetros, linhas do ajuste final; None = treino inteiro)
MODELOS = {
    "SVM linear": (SVC(kernel="linear", class_weight=PESO_CLASSES), {"C": [0.01, 0.1, 1]}, N_SVM),
    "SVM gaussiano": (SVC(kernel="rbf", class_weight=PESO_CLASSES),
                      {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.01, 0.1]}, N_SVM),
    "Regressão logística": (LogisticRegression(max_iter=1000, class_weight=PESO_CLASSES),
                            {"C": [0.01, 0.1, 1, 10]}, None),
    "kNN": (KNeighborsClassifier(), {"n_neighbors": [1, 5, 15, 51, 101]}, None),
}


# ---------------------------------------------------------------- dados e pré-processamento
@functools.cache
def carregar(nome):
    """Divisão treino/teste da etapa 1, com as classes codificadas como 0..k-1."""
    with contextlib.redirect_stdout(io.StringIO()):  # silencia as mensagens de leitura da etapa 1
        X_tr, X_te, y_tr, y_te = carregar_split(nome)
    classes = np.sort(pd.concat([y_tr, y_te]).unique())
    return X_tr, X_te, np.searchsorted(classes, y_tr), np.searchsorted(classes, y_te), [str(c) for c in classes]


def subamostra(X, y, n):
    """Amostra estratificada de n linhas (mantém a proporção das classes)."""
    if n is None or n >= len(y):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=SEMENTE)
    return X_sub, y_sub


def subamostra_balanceada(X, y, n):
    """Até n/k linhas de cada classe. Só para os gráficos: com classes desbalanceadas a região da classe rara some."""
    rng = np.random.default_rng(SEMENTE)
    por_classe = n // len(np.unique(y))
    idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:por_classe] for c in np.unique(y)])
    return X.iloc[idx], y[idx]


def preprocessador(X):
    """Numéricas padronizadas; categóricas em one-hot. Entra no Pipeline, então é ajustado só no treino."""
    numericas = list(X.select_dtypes("number").columns)
    categoricas = [c for c in X.columns if c not in numericas]
    return ColumnTransformer([
        ("num", StandardScaler(), numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas),
    ])


def metricas(y, previsto):
    prec, rev, f1, _ = precision_recall_fscore_support(y, previsto, average="macro", zero_division=0)
    por_classe = recall_score(y, previsto, average=None, zero_division=0)
    return {"acuracia": accuracy_score(y, previsto), "precisao": prec, "revocacao": rev, "f1": f1,
            "revocacao_classe_rara": por_classe[np.argmin(np.bincount(y))]}


# ---------------------------------------------------------------- treino e avaliação
def treinar_avaliar(nome):
    X_tr, X_te, y_tr, y_te, classes = carregar(nome)
    X_busca, y_busca = subamostra(X_tr, y_tr, N_BUSCA)
    X_aval, y_aval = subamostra(X_tr, y_tr, N_AVALIACAO)
    resultados = {}
    for modelo, (clf, grade, n_final) in MODELOS.items():
        pipe = Pipeline([("prep", preprocessador(X_tr)), ("clf", clf)])
        busca = GridSearchCV(pipe, {f"clf__{k}": v for k, v in grade.items()},
                             scoring="f1_macro", cv=CV, n_jobs=-1)
        busca.fit(X_busca, y_busca)

        final = clone(busca.best_estimator_)
        t0 = time.perf_counter()
        final.fit(*subamostra(X_tr, y_tr, n_final))
        t_treino = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred_te = final.predict(X_te)
        t_predicao = time.perf_counter() - t0

        resultados[modelo] = {
            "parametros": {k.removeprefix("clf__"): v for k, v in busca.best_params_.items()},
            "tempo_treino_s": t_treino, "tempo_predicao_s": t_predicao, "pred_teste": pred_te,
            "teste": metricas(y_te, pred_te), "treino": metricas(y_aval, final.predict(X_aval)),
        }
        print(f"  {modelo}: {resultados[modelo]['parametros']}  F1 teste = {resultados[modelo]['teste']['f1']:.3f}")
    return {"classes": classes, "y_teste": y_te, "modelos": resultados}


def tabela(resultados):
    linhas = []
    for modelo, r in resultados["modelos"].items():
        linhas.append({"modelo": modelo,
                       **{f"{k}_teste": v for k, v in r["teste"].items()},
                       **{f"{k}_treino": v for k, v in r["treino"].items()},
                       "parametros": r["parametros"],
                       "tempo_treino_s": r["tempo_treino_s"], "tempo_predicao_s": r["tempo_predicao_s"]})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- significância
def f1_macro(y, previsto, k):
    cm = np.bincount(y * k + previsto, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    prec, rev = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    return np.mean(2 * prec * rev / np.maximum(prec + rev, 1e-12))


def comparar(y, pred_a, pred_b, k, n_boot=500):
    """McNemar exato (erros diferentes) e bootstrap pareado da diferença de F1 macro."""
    certo_a, certo_b = pred_a == y, pred_b == y
    so_a, so_b = int(np.sum(certo_a & ~certo_b)), int(np.sum(~certo_a & certo_b))
    p_mcnemar = binomtest(so_a, so_a + so_b, 0.5).pvalue if so_a + so_b else 1.0
    rng = np.random.default_rng(SEMENTE)
    dif = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        dif.append(f1_macro(y[i], pred_a[i], k) - f1_macro(y[i], pred_b[i], k))
    return p_mcnemar, np.percentile(dif, [2.5, 97.5])


def significancia(resultados):
    y, k = resultados["y_teste"], len(resultados["classes"])
    modelos = resultados["modelos"]
    melhor = max(modelos, key=lambda m: modelos[m]["teste"]["f1"])
    linhas = []
    for outro in modelos:
        if outro == melhor:
            continue
        p, (inf, sup) = comparar(y, modelos[melhor]["pred_teste"], modelos[outro]["pred_teste"], k)
        dif = modelos[melhor]["teste"]["f1"] - modelos[outro]["teste"]["f1"]
        linhas.append({"melhor": melhor, "comparado_com": outro, "dif_F1": dif,
                       "IC95_inf": inf, "IC95_sup": sup, "p_McNemar": p,
                       "significativa": (inf > 0 or sup < 0) and p < 0.05})
    return melhor, pd.DataFrame(linhas)


# ---------------------------------------------------------------- região de fronteira
def fronteiras(nome, resultados):
    """Fronteira em 2D: projeta os dados com PCA e treina, nessa projeção, cada modelo com os melhores
    hiperparâmetros, usando amostras com o mesmo número de linhas por classe. É só uma visualização;
    os modelos avaliados acima usam todos os atributos e o treino com as proporções reais."""
    X_tr, X_te, y_tr, y_te, classes = carregar(nome)
    prep = preprocessador(X_tr).fit(X_tr)
    pca = PCA(n_components=2, random_state=SEMENTE).fit(prep.transform(X_tr))
    projetar = lambda X: pca.transform(prep.transform(X))

    X_aux, y_treino = subamostra_balanceada(X_tr, y_tr, N_FRONTEIRA)
    P_treino = projetar(X_aux)
    X_todos, y_todos = subamostra_balanceada(pd.concat([X_tr, X_te]), np.concatenate([y_tr, y_te]), 1500)
    P_todos = projetar(X_todos)

    (xmin, ymin), (xmax, ymax) = np.percentile(P_todos, 1, axis=0), np.percentile(P_todos, 99, axis=0)
    XX, YY = np.meshgrid(np.linspace(xmin, xmax, 200), np.linspace(ymin, ymax, 200))
    malha = np.c_[XX.ravel(), YY.ravel()]

    paineis = []
    for modelo, (clf, _, _) in MODELOS.items():
        aux = clone(clf).set_params(**resultados["modelos"][modelo]["parametros"]).fit(P_treino, y_treino)
        paineis.append({"nome": modelo, "limites": (xmin, xmax, ymin, ymax),
                        "Z": aux.predict(malha).reshape(XX.shape), "pontos": P_todos, "rotulos": y_todos})
    graficos.fronteiras(PASTA_SAIDAS / f"{nome}_fronteiras.svg",
                        f"{nome}: regiões de decisão (PCA em 2D, amostras balanceadas)", classes, paineis)


# ---------------------------------------------------------------- execução
def main():
    refazer = "--refazer" in sys.argv
    PASTA_SAIDAS.mkdir(exist_ok=True)
    painel = {}
    for nome in DATASETS:
        print(f"\n=== {nome} ===")
        arquivo = PASTA_SAIDAS / f"{nome}_resultados.joblib"
        if arquivo.exists() and not refazer:
            resultados = joblib.load(arquivo)
        else:
            resultados = treinar_avaliar(nome)
            joblib.dump(resultados, arquivo)

        classes, y_te = resultados["classes"], resultados["y_teste"]
        trivial = np.bincount(y_te).max() / len(y_te)
        print(f"\nAcurácia de um classificador que sempre responde a classe majoritária: {trivial:.3f}")

        tab = tabela(resultados)
        salvar_csv(tab.round(4), PASTA_SAIDAS / f"{nome}_metricas.csv")
        colunas = ["modelo", "acuracia_teste", "precisao_teste", "revocacao_teste", "f1_teste",
                   "revocacao_classe_rara_teste", "acuracia_treino", "f1_treino", "tempo_treino_s", "tempo_predicao_s"]
        print(tab[colunas].round(3).to_string(index=False))

        melhor, sig = significancia(resultados)
        salvar_csv(sig.round(4), PASTA_SAIDAS / f"{nome}_significancia.csv")
        print(f"\nMelhor F1 no teste: {melhor}")
        print(sig.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

        k = len(classes)
        matrizes = {m: confusion_matrix(y_te, r["pred_teste"], labels=range(k)) for m, r in resultados["modelos"].items()}
        graficos.matrizes_confusao(PASTA_SAIDAS / f"{nome}_matrizes_confusao.svg",
                                   f"{nome}: matrizes de confusão (teste)", matrizes, classes)
        fronteiras(nome, resultados)
        painel[f"{nome} ({k} classes)"] = {m: r["teste"] for m, r in resultados["modelos"].items()}

    graficos.painel_metricas(PASTA_SAIDAS / "painel_comparacao.svg", painel)
    print("\nFiguras e tabelas salvas em", PASTA_SAIDAS)


if __name__ == "__main__":
    main()
