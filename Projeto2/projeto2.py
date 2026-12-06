"""Mini-projeto II: árvore de decisão, floresta aleatória e XGBoost.

    python projeto2.py              # usa resultados salvos, se existirem
    python projeto2.py --refazer    # refaz todas as buscas de hiperparâmetros

Usa a MESMA divisão treino/teste do mini-projeto I (Projeto1/saidas/<nome>_split.npz, criada por
Projeto1/etapa1_dados.py) e as mesmas métricas (acurácia, precisão, revocação e F1 macro, matriz de
confusão), além da mesma validação cruzada (k = 5, estratificada, só no treino, F1 macro como critério).
Saídas em Projeto2/saidas/.
"""
import contextlib
import io
import sys
import time
from pathlib import Path

PASTA = Path(__file__).resolve().parent
PASTA_P1 = PASTA.parent / "Projeto1"
sys.path.insert(0, str(PASTA_P1))   # reaproveita etapa1_dados.py, graficos.py e projeto1.py

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

import graficos
import graficos2
from etapa1_dados import DATASETS, salvar_csv
from projeto1 import carregar, comparar, metricas, subamostra

try:
    from xgboost import XGBClassifier
except ImportError:  # sem o pacote, as seções de árvore e floresta ainda rodam
    XGBClassifier = None

PASTA_SAIDAS = PASTA / "saidas"
SEMENTE = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)   # mesmo k do mini-projeto I
N_BUSCA = 30000        # linhas do treino usadas nas buscas da floresta e do XGBoost (a árvore usa o treino todo)
N_ITER = 20            # sorteios do RandomizedSearchCV
N_INSTAB = 20000       # linhas usadas no experimento de instabilidade
REPETICOES = 20        # perturbações no experimento de instabilidade
FRACAO_REMOVIDA = 0.05 # cada perturbação descarta 5% das linhas
ARVORES = [1, 2, 5, 10, 20, 50, 100, 200, 300, 500]
TOLERANCIA = 0.005     # "satura": a partir desse n, a acurácia no teste não se afasta mais de 0,005 do valor final

GRADE_ARVORE = {"criterion": ["gini", "entropy"],
                "max_depth": [2, 4, 6, 8, 10, 12, 15, 20, 25, 30, None],
                "min_samples_leaf": [1, 20, 100]}
DIST_FLORESTA = {"n_estimators": [50, 100, 200, 300],
                 "max_depth": [None, 8, 12, 16, 24],
                 "max_features": ["sqrt", "log2", 0.3, 0.5],
                 "min_samples_leaf": [1, 2, 5, 10, 20]}
DIST_XGB = {"n_estimators": randint(100, 801),
            "learning_rate": loguniform(0.01, 0.3),
            "max_depth": [3, 4, 5, 6, 8, 10],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0]}


# ---------------------------------------------------------------- utilidades
def prep_arvores(X):
    """Árvores não precisam de padronização (só a ordem dos valores importa): numéricas passam direto,
    assim os limiares da árvore ficam nas unidades originais. Categóricas em one-hot, como no MP-I."""
    numericas = list(X.select_dtypes(["number", "bool"]).columns)
    categoricas = [c for c in X.columns if c not in numericas]
    return ColumnTransformer([
        ("num", "passthrough", numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricas),
    ], verbose_feature_names_out=False)


def pipeline(X, clf):
    return Pipeline([("prep", prep_arvores(X)), ("clf", clf)])


def sem_prefixo(params):
    return {k.removeprefix("clf__"): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def avaliar(modelo, X_tr, y_tr, X_te, y_te):
    pred_tr, pred_te = modelo.predict(X_tr), modelo.predict(X_te)
    return {"treino": metricas(y_tr, pred_tr), "teste": metricas(y_te, pred_te), "pred_teste": pred_te}


def buscar(nome_metodo, X, y, clf, espaco, aleatoria):
    pipe = pipeline(X, clf)
    espaco = {f"clf__{k}": v for k, v in espaco.items()}
    if aleatoria:
        busca = RandomizedSearchCV(pipe, espaco, n_iter=N_ITER, scoring="f1_macro", cv=CV, n_jobs=-1,
                                   random_state=SEMENTE, return_train_score=True)
    else:
        busca = GridSearchCV(pipe, espaco, scoring="f1_macro", cv=CV, n_jobs=-1, return_train_score=True)
    t0 = time.perf_counter()
    busca.fit(X, y)
    t_busca = time.perf_counter() - t0
    print(f"  {nome_metodo}: {sem_prefixo(busca.best_params_)}  F1 validação = {busca.best_score_:.3f}"
          f"  ({t_busca:.0f} s de busca)")
    return busca, t_busca


def ajustar_final(busca, X_tr, y_tr, X_te, y_te):
    final = clone(busca.best_estimator_)
    if "n_jobs" in final["clf"].get_params():
        final["clf"].set_params(n_jobs=-1)   # na busca cada ajuste usa 1 núcleo; no ajuste final, todos
    t0 = time.perf_counter()
    final.fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0
    r = avaliar(final, X_tr, y_tr, X_te, y_te)
    r.update(parametros=sem_prefixo(busca.best_params_), f1_validacao=busca.best_score_, tempo_treino_s=t_treino)
    return final, r


# ---------------------------------------------------------------- II. árvore de decisão
def curva_profundidade(busca):
    """F1 médio de treino e de validação (CV) por profundidade, com o critério escolhido e folhas livres."""
    cv = pd.DataFrame(busca.cv_results_)
    melhor = busca.best_params_
    sel = cv[(cv["param_clf__criterion"] == melhor["clf__criterion"]) & (cv["param_clf__min_samples_leaf"] == 1)]
    sel = sel[sel["param_clf__max_depth"].notna()].copy()
    sel["prof"] = sel["param_clf__max_depth"].astype(int)
    sel = sel.sort_values("prof")
    return {"prof": sel["prof"].tolist(), "treino": sel["mean_train_score"].tolist(),
            "validacao": sel["mean_test_score"].tolist()}


def estrutura(arvore, niveis=3):
    """Atributo usado em cada posição dos primeiros níveis (posição = caminho esq/dir a partir da raiz)."""
    t, posicoes = arvore.tree_, {}

    def visitar(no, caminho):
        if len(caminho) >= niveis or t.children_left[no] == -1:
            return
        posicoes[caminho] = t.feature[no]
        visitar(t.children_left[no], caminho + "E")
        visitar(t.children_right[no], caminho + "D")

    visitar(0, "")
    return posicoes


def instabilidade(X_tr, y_tr, X_te, params_arvore, params_floresta):
    """Treina várias vezes em cópias do treino com 5% das linhas descartadas ao acaso e mede o quanto a
    estrutura e as predições mudam, para a árvore escolhida, uma árvore sem limite e a floresta."""
    X, y = subamostra(X_tr, y_tr, N_INSTAB)
    prep = prep_arvores(X).fit(X)
    A, B = prep.transform(X), prep.transform(X_te)
    nomes = prep.get_feature_names_out()
    modelos = {"Árvore (melhor)": DecisionTreeClassifier(random_state=SEMENTE, **params_arvore),
               "Árvore sem limite": DecisionTreeClassifier(random_state=SEMENTE,
                                                           criterion=params_arvore["criterion"]),
               "Floresta": RandomForestClassifier(random_state=SEMENTE, n_jobs=-1,
                                                  **{**params_floresta, "n_estimators": 100})}
    rng = np.random.default_rng(SEMENTE)
    mascaras = [rng.random(len(y)) > FRACAO_REMOVIDA for _ in range(REPETICOES)]
    linhas = []
    for nome, base in modelos.items():
        ref = clone(base).fit(A, y)
        pred_ref = ref.predict(B)
        raiz, topo, discord, folhas, f1s = [], [], [], [], []
        for m in mascaras:
            mod = clone(base).fit(A[m], y[m])
            discord.append(np.mean(mod.predict(B) != pred_ref))
            if isinstance(mod, DecisionTreeClassifier):
                e_ref, e = estrutura(ref), estrutura(mod)
                comuns = set(e_ref) | set(e)
                topo.append(np.mean([e_ref.get(p) == e.get(p) for p in comuns]))
                raiz.append(mod.tree_.feature[0] == ref.tree_.feature[0])
                folhas.append(mod.get_n_leaves())
        linhas.append({"modelo": nome,
                       "discordancia_teste_%": 100 * np.mean(discord),
                       "discordancia_max_%": 100 * np.max(discord),
                       "mesma_raiz_%": 100 * np.mean(raiz) if raiz else np.nan,
                       "topo3_igual_%": 100 * np.mean(topo) if topo else np.nan,
                       "folhas_media": np.mean(folhas) if folhas else np.nan,
                       "folhas_dp": np.std(folhas) if folhas else np.nan,
                       "raiz_referencia": nomes[ref.tree_.feature[0]] if raiz else ""})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- III. floresta: curva vs nº de árvores
def curva_floresta(params, X_tr, y_tr, X_te, y_te):
    prep = prep_arvores(X_tr).fit(X_tr)
    A, B = prep.transform(X_tr), prep.transform(X_te)
    rf = RandomForestClassifier(random_state=SEMENTE, n_jobs=-1, warm_start=True,
                                **{k: v for k, v in params.items() if k != "n_estimators"})
    linhas = []
    for n in ARVORES:
        rf.set_params(n_estimators=n)
        t0 = time.perf_counter()
        rf.fit(A, y_tr)   # warm_start: só acrescenta as árvores que faltam
        t = time.perf_counter() - t0
        m_tr, m_te = metricas(y_tr, rf.predict(A)), metricas(y_te, rf.predict(B))
        linhas.append({"n_arvores": n, **{f"{k}_treino": v for k, v in m_tr.items()},
                       **{f"{k}_teste": v for k, v in m_te.items()}, "tempo_incremental_s": t})
    return pd.DataFrame(linhas)


def curva_xgb(modelo, X_tr, y_tr, X_te, y_te):
    """F1 do XGBoost escolhido usando só as primeiras n árvores (iteration_range), sem retreinar."""
    prep, clf = modelo["prep"], modelo["clf"]
    A, B = prep.transform(X_tr), prep.transform(X_te)
    total = clf.get_params()["n_estimators"]
    ns = sorted({n for n in ARVORES if n < total} | {total})
    linhas = []
    for n in ns:
        p_tr = clf.predict(A, iteration_range=(0, n))
        p_te = clf.predict(B, iteration_range=(0, n))
        linhas.append({"n_arvores": n, "f1_treino": f1_score(y_tr, p_tr, average="macro"),
                       "f1_teste": f1_score(y_te, p_te, average="macro")})
    return pd.DataFrame(linhas)


def saturacao(curva, coluna="acuracia_teste"):
    """Menor n a partir do qual a métrica fica sempre a menos de TOLERANCIA do valor com o maior n."""
    final = curva[coluna].iloc[-1]
    longe = (curva[coluna] - final).abs() > TOLERANCIA
    ultimo_longe = np.flatnonzero(longe.to_numpy())
    i = ultimo_longe[-1] + 1 if len(ultimo_longe) else 0
    return int(curva["n_arvores"].iloc[i])


# ---------------------------------------------------------------- IV. XGBoost
def rodar_xgb(nome, res):
    """Busca, ajuste final e curva do XGBoost. Separado para poder ser acrescentado a resultados já salvos."""
    if XGBClassifier is None:
        print("  xgboost não instalado: seção IV pulada (pip install xgboost)")
        return
    X_tr, X_te, y_tr, y_te, _ = carregar(nome)
    X_busca, y_busca = subamostra(X_tr, y_tr, N_BUSCA)
    xgb = XGBClassifier(tree_method="hist", random_state=SEMENTE, n_jobs=1)
    busca, t_busca = buscar("XGBoost", X_busca, y_busca, xgb, DIST_XGB, aleatoria=True)
    modelo_xgb, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te)
    r["tempo_busca_s"] = t_busca
    res["modelos"]["XGBoost"] = r
    res["curva_xgb"] = curva_xgb(modelo_xgb, X_tr, y_tr, X_te, y_te)


# ---------------------------------------------------------------- experimento completo de um conjunto
def rodar(nome):
    X_tr, X_te, y_tr, y_te, classes = carregar(nome)
    X_busca, y_busca = subamostra(X_tr, y_tr, N_BUSCA)
    res = {"classes": classes, "y_teste": y_te, "modelos": {}}

    # II. árvore de decisão: GridSearchCV no treino inteiro
    busca, t_busca = buscar("Árvore de decisão", X_tr, y_tr, DecisionTreeClassifier(random_state=SEMENTE),
                            GRADE_ARVORE, aleatoria=False)
    arvore, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te)
    r["tempo_busca_s"] = t_busca
    res["modelos"]["Árvore de decisão"] = r
    res["curva_profundidade"] = curva_profundidade(busca)
    nomes = arvore["prep"].get_feature_names_out()
    res["arvore_texto"] = export_text(arvore["clf"], feature_names=list(nomes), max_depth=2, decimals=1)
    res["arvore_info"] = {"profundidade": arvore["clf"].get_depth(), "folhas": arvore["clf"].get_n_leaves()}
    imp = arvore["clf"].feature_importances_
    res["importancias_arvore"] = sorted(zip(nomes, imp), key=lambda t: -t[1])

    # III. floresta aleatória: RandomizedSearchCV com a mesma validação cruzada
    busca, t_busca = buscar("Floresta aleatória", X_busca, y_busca,
                            RandomForestClassifier(random_state=SEMENTE, n_jobs=1), DIST_FLORESTA, aleatoria=True)
    floresta, r = ajustar_final(busca, X_tr, y_tr, X_te, y_te)
    r["tempo_busca_s"] = t_busca
    res["modelos"]["Floresta aleatória"] = r
    imp = floresta["clf"].feature_importances_
    res["importancias_floresta"] = sorted(zip(nomes, imp), key=lambda t: -t[1])
    print("  curva da floresta vs nº de árvores...")
    res["curva_floresta"] = curva_floresta(r["parametros"], X_tr, y_tr, X_te, y_te)

    rodar_xgb(nome, res)

    print("  experimento de instabilidade...")
    res["instabilidade"] = instabilidade(X_tr, y_tr, X_te, res["modelos"]["Árvore de decisão"]["parametros"],
                                         res["modelos"]["Floresta aleatória"]["parametros"])
    return res


# ---------------------------------------------------------------- tabelas
def tabela(res):
    linhas = []
    for modelo, r in res["modelos"].items():
        linhas.append({"modelo": modelo, **{f"{k}_teste": v for k, v in r["teste"].items()},
                       **{f"{k}_treino": v for k, v in r["treino"].items()},
                       "f1_validacao": r["f1_validacao"], "parametros": r["parametros"],
                       "tempo_busca_s": r["tempo_busca_s"], "tempo_treino_s": r["tempo_treino_s"]})
    return pd.DataFrame(linhas)


def metricas_p1(nome):
    arq = PASTA_P1 / "saidas" / f"{nome}_metricas.csv"
    if not arq.exists():
        return None
    return pd.read_csv(arq, sep=";", decimal=",", encoding="utf-8-sig")


def significancia(res, nome):
    """McNemar + bootstrap pareado (mesmas funções do MP-I) entre os pares de interesse."""
    y, k = res["y_teste"], len(res["classes"])
    preds = {m: r["pred_teste"] for m, r in res["modelos"].items()}
    arq_p1 = PASTA_P1 / "saidas" / f"{nome}_resultados.joblib"
    if arq_p1.exists():
        p1 = joblib.load(arq_p1)["modelos"]
        melhor_p1 = max(p1, key=lambda m: p1[m]["teste"]["f1"])
        preds[f"{melhor_p1} (MP-I)"] = p1[melhor_p1]["pred_teste"]
    pares = [("XGBoost", "Floresta aleatória"), ("Floresta aleatória", "Árvore de decisão"),
             ("XGBoost", "Árvore de decisão")]
    pares += [(m, o) for m in ("XGBoost", "Floresta aleatória") for o in preds if o.endswith("(MP-I)")]
    linhas = []
    for a, b in pares:
        if a not in preds or b not in preds:
            continue
        p, (inf, sup) = comparar(y, preds[a], preds[b], k)
        dif = f1_score(y, preds[a], average="macro") - f1_score(y, preds[b], average="macro")
        linhas.append({"modelo_A": a, "modelo_B": b, "dif_F1": dif, "IC95_inf": inf, "IC95_sup": sup,
                       "p_McNemar": p, "significativa": bool((inf > 0 or sup < 0) and p < 0.05)})
    return pd.DataFrame(linhas)


def _n(v, casas=3):
    return f"{v:.{casas}f}".replace(".", ",")


def _params_tex(p):
    abrev = {"criterion": "crit", "max_depth": "prof", "min_samples_leaf": "folha", "n_estimators": "n",
             "max_features": "atr", "learning_rate": r"$\eta$", "subsample": "sub"}
    partes = []
    for k, v in p.items():
        if v is None:
            v = "livre"
        elif isinstance(v, float):
            v = _n(v, 3 if v < 0.1 else 2)
        partes.append(f"{abrev.get(k, k)}={v}")
    return ", ".join(partes).replace("_", r"\_")


def escrever_tex(todos):
    """Tabelas e números para o relatório (relatorio/resultados.tex), refeitos a cada execução."""
    L = ["% Gerado por projeto2.py. Não edite à mão.\n"]
    rotulo = {"diabetes_cdc": "CDC Diabetes", "food_delivery": "Food Delivery"}
    curto = {"Árvore de decisão": "Árvore", "Floresta aleatória": "Floresta", "XGBoost": "XGBoost"}
    # tabela treino x teste
    L.append(r"\newcommand{\tabelaTreinoTeste}{" "\n" r"\begin{tabular}{llcccc}" "\n" r"\toprule" "\n"
             r"Modelo & Conj. & Acur. & Prec. & Rev. & F1 \\" "\n" r"\midrule" "\n")
    for nome, res in todos.items():
        L.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{rotulo[nome]}}}}} \\" "\n")
        for modelo in ("Árvore de decisão", "Floresta aleatória", "XGBoost"):
            r = res["modelos"].get(modelo)
            for conj in ("treino", "teste"):
                if r is None:
                    L.append(rf"{curto[modelo] if conj == 'treino' else ''} & {conj} & -- & -- & -- & -- \\" "\n")
                    continue
                m = r[conj]
                L.append(rf"{curto[modelo] if conj == 'treino' else ''} & {conj} & {_n(m['acuracia'])} & "
                         rf"{_n(m['precisao'])} & {_n(m['revocacao'])} & {_n(m['f1'])} \\" "\n")
        L.append(r"\midrule" "\n")
    L[-1] = r"\bottomrule" "\n" r"\end{tabular}}" "\n\n"

    # hiperparâmetros e tempos
    L.append(r"\newcommand{\tabelaParametros}{" "\n" r"\begin{tabular}{lp{4.2cm}rr}" "\n" r"\toprule" "\n"
             r"Modelo & Melhores hiperparâmetros & Busca (s) & Treino (s) \\" "\n" r"\midrule" "\n")
    for nome, res in todos.items():
        L.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{rotulo[nome]}}}}} \\" "\n")
        for modelo in ("Árvore de decisão", "Floresta aleatória", "XGBoost"):
            r = res["modelos"].get(modelo)
            if r is None:
                L.append(rf"{curto[modelo]} & (não executado) & -- & -- \\" "\n")
            else:
                L.append(rf"{curto[modelo]} & {_params_tex(r['parametros'])} & {r['tempo_busca_s']:.0f} & "
                         rf"{_n(r['tempo_treino_s'], 1)} \\" "\n")
        L.append(r"\midrule" "\n")
    L[-1] = r"\bottomrule" "\n" r"\end{tabular}}" "\n\n"

    # comparação com o mini-projeto I (teste)
    L.append(r"\newcommand{\tabelaComparacao}{" "\n" r"\begin{tabular}{lcccc}" "\n" r"\toprule" "\n"
             r"Modelo (teste) & Acur. & F1 & Rev. rara & Treino (s) \\" "\n" r"\midrule" "\n")
    for nome, res in todos.items():
        L.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{rotulo[nome]}}}}} \\" "\n")
        p1 = metricas_p1(nome)
        if p1 is not None:
            for _, row in p1.iterrows():
                L.append(rf"{row['modelo']} (MP-I) & {_n(row['acuracia_teste'])} & {_n(row['f1_teste'])} & "
                         rf"{_n(row['revocacao_classe_rara_teste'])} & {_n(row['tempo_treino_s'], 1)} \\" "\n")
        for modelo, r in res["modelos"].items():
            m = r["teste"]
            L.append(rf"{modelo} & {_n(m['acuracia'])} & {_n(m['f1'])} & {_n(m['revocacao_classe_rara'])} & "
                     rf"{_n(r['tempo_treino_s'], 1)} \\" "\n")
        L.append(r"\midrule" "\n")
    L[-1] = r"\bottomrule" "\n" r"\end{tabular}}" "\n\n"

    # instabilidade
    L.append(r"\newcommand{\tabelaInstabilidade}{" "\n" r"\begin{tabular}{llcccc}" "\n" r"\toprule" "\n"
             r"Conj. & Modelo & Discord. (\%) & Mesma raiz (\%) & Topo igual (\%) & Folhas \\" "\n"
             r"\midrule" "\n")
    for nome, res in todos.items():
        for _, row in res["instabilidade"].iterrows():
            folhas = "--" if np.isnan(row["folhas_media"]) else f"{row['folhas_media']:.0f} $\\pm$ {row['folhas_dp']:.0f}"
            raiz = "--" if np.isnan(row["mesma_raiz_%"]) else f"{row['mesma_raiz_%']:.0f}"
            topo = "--" if np.isnan(row["topo3_igual_%"]) else f"{row['topo3_igual_%']:.0f}"
            L.append(rf"{rotulo[nome]} & {row['modelo']} & {_n(row['discordancia_teste_%'], 1)} & {raiz} & "
                     rf"{topo} & {folhas} \\" "\n")
        L.append(r"\midrule" "\n")
    L[-1] = r"\bottomrule" "\n" r"\end{tabular}}" "\n\n"

    # significância
    L.append(r"\newcommand{\tabelaSignificancia}{" "\n" r"\begin{tabular}{llccc}" "\n" r"\toprule" "\n"
             r"Conj. & A vs B & $\Delta$F1 (A$-$B) & IC 95\% & $p$ (McNemar) \\" "\n" r"\midrule" "\n")
    for nome, res in todos.items():
        for _, row in res["significancia"].iterrows():
            abrev = {"Árvore de decisão": "Árvore", "Floresta aleatória": "Floresta", "(MP-I)": "(I)",
                     "Regressão logística": "Reg. log.", "SVM gaussiano": "SVM gaus."}
            a, b = row["modelo_A"], row["modelo_B"]
            for k, v in abrev.items():
                a, b = a.replace(k, v), b.replace(k, v)
            p = "$<10^{-4}$" if row["p_McNemar"] < 1e-4 else _n(row["p_McNemar"], 3)
            L.append(rf"{rotulo[nome]} & {a} vs {b} & {_n(row['dif_F1'])} & "
                     rf"[{_n(row['IC95_inf'])}; {_n(row['IC95_sup'])}] & {p} \\" "\n")
        L.append(r"\midrule" "\n")
    L[-1] = r"\bottomrule" "\n" r"\end{tabular}}" "\n\n"

    pasta = PASTA / "relatorio"
    pasta.mkdir(exist_ok=True)
    (pasta / "resultados.tex").write_text("".join(L), encoding="utf-8")


# ---------------------------------------------------------------- execução
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    refazer = "--refazer" in sys.argv
    PASTA_SAIDAS.mkdir(exist_ok=True)
    todos, curvas_prof, curvas_arv, imps, matrizes_painel = {}, {}, {}, {}, {}
    marcas = {}
    for nome in DATASETS:
        print(f"\n=== {nome} ===")
        arquivo = PASTA_SAIDAS / f"{nome}_resultados.joblib"
        if arquivo.exists() and not refazer:
            res = joblib.load(arquivo)
            if "XGBoost" not in res["modelos"] and XGBClassifier is not None:
                rodar_xgb(nome, res)   # resultados salvos sem XGBoost: acrescenta só essa parte
                joblib.dump(res, arquivo)
        else:
            res = rodar(nome)
            joblib.dump(res, arquivo)
        res["significancia"] = significancia(res, nome)
        todos[nome] = res

        tab = tabela(res)
        salvar_csv(tab.round(4), PASTA_SAIDAS / f"{nome}_metricas.csv")
        salvar_csv(res["curva_floresta"].round(4), PASTA_SAIDAS / f"{nome}_curva_floresta.csv")
        salvar_csv(res["instabilidade"].round(3), PASTA_SAIDAS / f"{nome}_instabilidade.csv")
        salvar_csv(res["significancia"].round(4), PASTA_SAIDAS / f"{nome}_significancia.csv")
        (PASTA_SAIDAS / f"{nome}_arvore.txt").write_text(res["arvore_texto"], encoding="utf-8")
        print(tab[["modelo", "acuracia_treino", "f1_treino", "acuracia_teste", "precisao_teste",
                   "revocacao_teste", "f1_teste", "tempo_treino_s"]].round(3).to_string(index=False))
        print(res["instabilidade"].round(2).to_string(index=False))
        print(res["significancia"].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

        k = len(res["classes"])
        matrizes = {m: confusion_matrix(res["y_teste"], r["pred_teste"], labels=range(k))
                    for m, r in res["modelos"].items()}
        graficos.matrizes_confusao(PASTA_SAIDAS / f"{nome}_matrizes_confusao.svg",
                                   f"{nome}: matrizes de confusão (teste)", matrizes, res["classes"])

        c = res["curva_profundidade"]
        curvas_prof[nome] = [{"nome": "treino (média dos folds)", "x": c["prof"], "y": c["treino"], "cor": 0},
                             {"nome": "validação (CV)", "x": c["prof"], "y": c["validacao"], "cor": 1}]
        cf = res["curva_floresta"]
        series = [{"nome": "F1 treino", "x": cf["n_arvores"], "y": cf["f1_treino"], "cor": 0, "tracejado": True},
                  {"nome": "F1 teste", "x": cf["n_arvores"], "y": cf["f1_teste"], "cor": 0},
                  {"nome": "Acurácia teste", "x": cf["n_arvores"], "y": cf["acuracia_teste"], "cor": 2}]
        if "curva_xgb" in res:
            cx = res["curva_xgb"]
            series += [{"nome": "XGBoost F1 teste", "x": cx["n_arvores"], "y": cx["f1_teste"], "cor": 1}]
        curvas_arv[nome] = series
        marcas[nome] = saturacao(cf)
        print(f"  floresta satura (acurácia no teste estável a ±{TOLERANCIA}) em {marcas[nome]} árvores")
        imps[nome] = res["importancias_floresta"]
        matrizes_painel[f"{nome} ({k} classes)"] = {m: r["teste"] for m, r in res["modelos"].items()}

    graficos2.curvas(PASTA_SAIDAS / "arvore_profundidade.svg", "Árvore de decisão: F1 macro vs profundidade",
                     "GridSearchCV, critério escolhido, min_samples_leaf = 1", curvas_prof, "max_depth")
    graficos2.curvas(PASTA_SAIDAS / "floresta_n_arvores.svg", "Floresta aleatória: métricas vs número de árvores",
                     "Demais hiperparâmetros fixos no melhor valor da busca (eixo x em escala log)", curvas_arv, "número de árvores", titulo_y="métrica",
                     log_x=True, marca_x=marcas)
    graficos2.barras_horizontais(PASTA_SAIDAS / "importancias_floresta.svg",
                                 "Floresta aleatória: importância dos atributos (redução média de impureza)", imps)
    graficos.painel_metricas(PASTA_SAIDAS / "painel_comparacao.svg", matrizes_painel)
    escrever_tex(todos)
    print("\nFiguras e tabelas em", PASTA_SAIDAS, "| tabelas do relatório em relatorio/resultados.tex")


if __name__ == "__main__":
    main()
