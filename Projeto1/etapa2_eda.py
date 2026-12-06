"""Etapa 2: análise exploratória dos dados (EDA).

    python Projeto1/etapa2_eda.py

Implementado até agora:
    2.1  Descrição dos datasets -> saidas/eda_caracterizacao.csv e saidas/eda_<nome>_atributos.csv
    2.2  Distribuição das classes -> saidas/eda_<nome>_classes.csv, saidas/eda_<nome>_linha_base_metricas.csv
         e saidas/eda_desbalanceamento.csv
    2.3  Estatísticas descritivas (só treino) -> saidas/eda_<nome>_descritivas.csv, _binarias.csv,
         _separacao.csv e _selecionadas_por_classe.csv
    2.4  Variáveis categóricas (só treino) -> saidas/eda_<nome>_categorias_frequencia.csv,
         _categorias_por_classe.csv, eda_food_delivery_evidencia_ordem.csv e eda_codificacao_sugerida.csv
    2.5  Qualidade dos dados -> saidas/eda_<nome>_duplicatas.csv, _correlacao_*.csv, _correlacoes_fortes.csv,
         _quase_constantes.csv, eda_diabetes_cdc_perfis_repetidos.csv, eda_food_delivery_relacoes_exatas.csv,
         _canal_zeros.csv, _vazamento.csv e eda_qualidade_problemas.csv (nada é removido ou alterado)
    2.6  Visualizações (só treino) -> saidas/eda_*.svg; as do relatório (eda_classes, eda_por_classe)
         também em relatorio/figuras/<nome>.pdf

Só lê dados e a divisão treino/teste já salva (carregar_split); não altera nada da Etapa 1,
não normaliza, não codifica e não treina modelos.
"""
import sys

import matplotlib

matplotlib.use("Agg")  # grava arquivos sem abrir janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from etapa1_dados import (DATASETS, PASTA_SAIDAS, PASTA_SCRIPT, carregar_dataset, carregar_split, obter_dados,
                          salvar_csv)

TIPOS = ["binária", "categórica", "numérica discreta", "numérica contínua"]


# ---------------------------------------------------------------- 2.1 descrição dos datasets
def tipo_estatistico(coluna):
    """Classifica uma coluna pelo que ela significa, não pelo dtype do pandas.

    Regras, nesta ordem:
      2 valores distintos            -> binária   (0/1, True/False, Sim/Não)
      texto ou bool                  -> categórica
      número só com valores inteiros -> numérica discreta (contagens, notas, códigos de faixa)
      demais números                 -> numérica contínua
    Ordinal x nominal fica para a Etapa 2.4.
    """
    valores = coluna.dropna()
    if valores.nunique() == 2:
        return "binária"
    if not pd.api.types.is_numeric_dtype(valores) or pd.api.types.is_bool_dtype(valores):
        return "categórica"
    if (valores % 1 == 0).all():
        return "numérica discreta"
    return "numérica contínua"


def caracterizar_atributos(X):
    """Uma linha por atributo: tipo do pandas, tipo estatístico, valores distintos e ausentes."""
    return pd.DataFrame({
        "atributo": X.columns,
        "tipo_pandas": [str(X[c].dtype) for c in X.columns],
        "tipo_estatistico": [tipo_estatistico(X[c]) for c in X.columns],
        "valores_distintos": [X[c].nunique() for c in X.columns],
        "ausentes": [int(X[c].isna().sum()) for c in X.columns],
    })


def caracterizar_dataset(nome):
    """Linha-resumo do dataset e tabela de atributos. Usa contagens apenas: nenhum parâmetro é estimado."""
    cfg = DATASETS[nome]
    df_arquivo = carregar_dataset(cfg["arquivo"])        # como está no arquivo, antes de qualquer descarte
    X, y = obter_dados(nome)                             # X sem alvo e sem colunas descartadas
    X_tr, X_te, y_tr, y_te = carregar_split(nome)        # divisão salva na Etapa 1
    atributos = caracterizar_atributos(X)
    tipos = atributos["tipo_estatistico"].value_counts()

    resumo = {
        "dataset": nome,
        "alvo": cfg["alvo"],
        "classes": y.nunique(),
        "tipo_alvo": "binário" if y.nunique() == 2 else "multiclasse",
        "linhas_arquivo": len(df_arquivo),
        "linhas_total": len(y),
        "linhas_treino": len(y_tr),
        "linhas_teste": len(y_te),
        "colunas_arquivo": df_arquivo.shape[1],
        "colunas_descartadas": len(cfg["descartar"]),
        "atributos_X": X.shape[1],
        **{f"n_{t.replace(' ', '_')}": int(tipos.get(t, 0)) for t in TIPOS},
        "ausentes_X": int(X.isna().sum().sum()),
        "ausentes_y": int(y.isna().sum()),
        "ausentes_treino": int(X_tr.isna().sum().sum() + y_tr.isna().sum()),
        "ausentes_teste": int(X_te.isna().sum().sum() + y_te.isna().sum()),
    }
    return resumo, atributos


def etapa_2_1():
    PASTA_SAIDAS.mkdir(exist_ok=True)
    resumos = []
    for nome, cfg in DATASETS.items():
        resumo, atributos = caracterizar_dataset(nome)
        resumos.append(resumo)
        salvar_csv(atributos, PASTA_SAIDAS / f"eda_{nome}_atributos.csv")

        print(f"\n=== 2.1 Descrição: {nome} ===")
        print(f"alvo: {resumo['alvo']} ({resumo['tipo_alvo']}, {resumo['classes']} classes)")
        print(f"linhas: arquivo {resumo['linhas_arquivo']} | usadas {resumo['linhas_total']} "
              f"| treino {resumo['linhas_treino']} | teste {resumo['linhas_teste']}")
        print(f"colunas: arquivo {resumo['colunas_arquivo']} = {resumo['atributos_X']} atributos "
              f"+ 1 alvo + {resumo['colunas_descartadas']} descartadas")
        if cfg["descartar"]:
            print(f"descartadas: {', '.join(cfg['descartar'])}")
        print("tipos estatísticos: " + " | ".join(f"{t}: {resumo['n_' + t.replace(' ', '_')]}" for t in TIPOS))
        print(f"ausentes: X {resumo['ausentes_X']} | y {resumo['ausentes_y']} "
              f"| treino {resumo['ausentes_treino']} | teste {resumo['ausentes_teste']}")
        print("\nAtributos:")
        print(atributos.to_string(index=False))

    tabela = pd.DataFrame(resumos)
    salvar_csv(tabela, PASTA_SAIDAS / "eda_caracterizacao.csv")
    print("\n=== Tabela de caracterização (saidas/eda_caracterizacao.csv) ===")
    print(tabela.set_index("dataset").T.to_string())


# ---------------------------------------------------------------- 2.2 distribuição das classes
def distribuicao_classes(y, y_treino, y_teste):
    """Contagem e % de cada classe no total, treino e teste, da mais para a menos frequente."""
    tabela = pd.DataFrame({
        "n_total": y.value_counts(),
        "pct_total": y.value_counts(normalize=True) * 100,
        "n_treino": y_treino.value_counts(),
        "pct_treino": y_treino.value_counts(normalize=True) * 100,
        "n_teste": y_teste.value_counts(),
        "pct_teste": y_teste.value_counts(normalize=True) * 100,
    }).fillna(0)  # classe ausente em um recorte -> 0
    tabela["dif_treino_teste_pp"] = tabela["pct_treino"] - tabela["pct_teste"]
    tabela = tabela.sort_values("n_total", ascending=False)
    tabela.index.name = "classe"
    return tabela.reset_index()


def desbalanceamento(y, y_teste):
    """Classes majoritária e minoritária, razão entre elas e quantos casos da minoritária há no teste."""
    contagem = y.value_counts()
    maior, menor = contagem.idxmax(), contagem.idxmin()
    return {
        "classe_majoritaria": maior,
        "pct_majoritaria": contagem[maior] / len(y) * 100,
        "classe_minoritaria": menor,
        "pct_minoritaria": contagem[menor] / len(y) * 100,
        "razao_maior_menor": contagem[maior] / contagem[menor],
        "minoritaria_no_teste": int((y_teste == menor).sum()),
    }


def linha_base_majoritaria(y_treino, y_teste):
    """Prevê, para todo o teste, a classe mais frequente do TREINO. Nenhum modelo é treinado.

    Devolve a classe prevista, a acurácia, o F1-macro, a tabela por classe e a matriz de confusão.
    """
    classe = y_treino.value_counts().idxmax()          # escolhida só com o treino
    previsto = pd.Series(classe, index=y_teste.index)
    classes = list(y_treino.value_counts().index)       # ordem: mais -> menos frequente no treino
    precisao, revocacao, f1, suporte = precision_recall_fscore_support(
        y_teste, previsto, labels=classes, zero_division=0)
    por_classe = pd.DataFrame({"classe": classes, "precisao": precisao, "revocacao": revocacao,
                               "f1": f1, "suporte_teste": suporte})
    matriz = pd.DataFrame(confusion_matrix(y_teste, previsto, labels=classes),
                          index=[f"real {c}" for c in classes], columns=[f"prev {c}" for c in classes])
    return {
        "classe_prevista": classe,
        "acuracia": accuracy_score(y_teste, previsto),
        "f1_macro": f1_score(y_teste, previsto, labels=classes, average="macro", zero_division=0),
        "por_classe": por_classe,
        "matriz": matriz,
    }


def etapa_2_2():
    PASTA_SAIDAS.mkdir(exist_ok=True)
    linhas = []
    for nome in DATASETS:
        _, y = obter_dados(nome)
        _, _, y_tr, y_te = carregar_split(nome)
        classes = distribuicao_classes(y, y_tr, y_te)
        desb = desbalanceamento(y, y_te)
        base = linha_base_majoritaria(y_tr, y_te)
        salvar_csv(classes, PASTA_SAIDAS / f"eda_{nome}_classes.csv")
        salvar_csv(base["por_classe"], PASTA_SAIDAS / f"eda_{nome}_linha_base_metricas.csv")
        linhas.append({"dataset": nome, **desb, "linha_base_classe": base["classe_prevista"],
                       "linha_base_acuracia": base["acuracia"], "linha_base_f1_macro": base["f1_macro"]})

        print(f"\n=== 2.2 Distribuição das classes: {nome} ===")
        print(classes.round(2).to_string(index=False))
        print(f"\nmajoritária: {desb['classe_majoritaria']} ({desb['pct_majoritaria']:.2f}%) | "
              f"minoritária: {desb['classe_minoritaria']} ({desb['pct_minoritaria']:.2f}%) | "
              f"razão {desb['razao_maior_menor']:.1f}:1 | minoritária no teste: {desb['minoritaria_no_teste']} casos")
        print(f"maior diferença treino x teste: {classes['dif_treino_teste_pp'].abs().max():.3f} p.p.")
        print(f"\nLinha de base (sempre '{base['classe_prevista']}', escolhida no treino), medida no teste:")
        print(f"acurácia {base['acuracia']:.4f} | F1-macro {base['f1_macro']:.4f}")
        print(base["por_classe"].round(4).to_string(index=False))
        print("\nMatriz de confusão (linhas = real, colunas = previsto):")
        print(base["matriz"].to_string())
        outras = base["por_classe"][base["por_classe"]["classe"] != base["classe_prevista"]]
        n_min = desb["minoritaria_no_teste"]
        print(f"\nDiscussão: prever sempre '{base['classe_prevista']}' dá acurácia de {base['acuracia']:.1%} "
              f"sem aprender nada, mas a revocação das demais classes ({len(outras)}) é "
              f"{outras['revocacao'].max():.0%} e o F1-macro é {base['f1_macro']:.3f}. "
              f"A classe minoritária ({desb['classe_minoritaria']}) tem {n_min} casos no teste: "
              f"cada acerto ou erro nela muda sua revocação em {100 / n_min:.2f} p.p.")

    tabela = pd.DataFrame(linhas)
    salvar_csv(tabela, PASTA_SAIDAS / "eda_desbalanceamento.csv")
    print("\n=== Desbalanceamento (saidas/eda_desbalanceamento.csv) ===")
    print(tabela.set_index("dataset").T.to_string())


# ---------------------------------------------------------------- 2.3 estatísticas descritivas (só treino)
N_SELECIONADAS = 5  # características por dataset no relatório

# Faixas codificadas como inteiros, segundo a descrição do OpenML 46841: a média é só indicativa.
CODIGOS_ORDINAIS = {"diabetes_cdc": ["GenHlth", "Age", "Education", "Income"], "food_delivery": []}


def descritivas(X_num):
    """Uma linha por variável: estatísticas pedidas + assimetria, % de zeros e casos fora de 1,5·IQR."""
    linhas = []
    for c in X_num.columns:
        x = X_num[c].astype(float)
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        linhas.append({
            "variavel": c, "n": len(x), "media": x.mean(), "mediana": x.median(),
            "variancia": x.var(), "desvio_padrao": x.std(),  # ddof=1 (amostral)
            "minimo": x.min(), "q1": q1, "q3": q3, "maximo": x.max(),
            "assimetria": x.skew(), "pct_zeros": (x == 0).mean() * 100,
            "fora_1_5_iqr": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()),
        })
    return pd.DataFrame(linhas)


def eta_quadrado(coluna, y):
    """Fração da variância da variável explicada pela classe: 0 = mesmas médias, 1 = classe determina o valor."""
    x = coluna.astype(float)
    total = ((x - x.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    grupos = x.groupby(y)
    entre = (grupos.size() * (grupos.mean() - x.mean()) ** 2).sum()
    return float(entre / total)


def ordem_de_grandeza(coluna):
    """Potência de 10 do desvio-padrão (ex.: 25 -> 1, 0,3 -> -1). Usada para comparar escalas."""
    desvio = coluna.astype(float).std()
    return int(np.floor(np.log10(desvio))) if desvio > 0 else None


def proporcoes_binarias(X_bin, y):
    """% do valor 'positivo' (1 ou True) de cada binária, no treino e dentro de cada classe."""
    classes = list(y.value_counts().index)
    linhas = []
    for c in X_bin.columns:
        positivo = X_bin[c].max()
        e_positivo = X_bin[c] == positivo
        linha = {"variavel": c, "valor_positivo": positivo, "pct_treino": e_positivo.mean() * 100}
        for classe in classes:
            linha[f"pct_classe_{classe}"] = e_positivo[y == classe].mean() * 100
        linha["eta2"] = eta_quadrado(e_positivo, y)
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("eta2", ascending=False, ignore_index=True)


def selecionar_caracteristicas(separacao, k=N_SELECIONADAS, trocar_por_escala=False):
    """As k de maior η² (padrão adotado no projeto).

    Com trocar_por_escala=True: se as k tiverem a mesma ordem de grandeza, a k-ésima dá lugar à
    melhor de outra ordem de grandeza. Desligado por padrão: no diabetes_cdc a regra trocava Income
    por Education só porque o desvio de Education (0,986) fica logo abaixo de 1.
    `separacao` precisa das colunas variavel, eta2 e ordem_grandeza."""
    ordenada = separacao.sort_values(["eta2", "variavel"], ascending=[False, True], ignore_index=True)
    escolhidas = list(ordenada["variavel"][:k])
    escalas = set(ordenada["ordem_grandeza"][:k])
    if trocar_por_escala and len(escalas) == 1:
        outras = ordenada[~ordenada["ordem_grandeza"].isin(escalas)]
        if len(outras):
            escolhidas[-1] = outras["variavel"].iloc[0]
    return escolhidas


def comparacao_por_classe(X_sel, y):
    """Média, mediana e desvio de cada variável selecionada dentro de cada classe."""
    classes = list(y.value_counts().index)
    linhas = []
    for c in X_sel.columns:
        for classe in classes:
            x = X_sel[c][y == classe].astype(float)
            linhas.append({"variavel": c, "classe": classe, "n": len(x), "media": x.mean(),
                           "mediana": x.median(), "desvio_padrao": x.std()})
    return pd.DataFrame(linhas)


def etapa_2_3():
    PASTA_SAIDAS.mkdir(exist_ok=True)
    for nome in DATASETS:
        X_tr, _, y_tr, _ = carregar_split(nome)  # o teste é descartado aqui: nada desta etapa o usa
        tipos = {c: tipo_estatistico(X_tr[c]) for c in X_tr.columns}
        numericas = [c for c, t in tipos.items() if t.startswith("numérica")]
        binarias = [c for c, t in tipos.items() if t == "binária"]

        desc = descritivas(X_tr[numericas])
        desc.insert(1, "codigo_ordinal", desc["variavel"].isin(CODIGOS_ORDINAIS[nome]))
        separacao = pd.DataFrame({
            "variavel": numericas,
            "eta2": [eta_quadrado(X_tr[c], y_tr) for c in numericas],
            "ordem_grandeza": [ordem_de_grandeza(X_tr[c]) for c in numericas],
        })
        selecionadas = selecionar_caracteristicas(separacao)
        separacao["selecionada"] = separacao["variavel"].isin(selecionadas)
        separacao = separacao.sort_values("eta2", ascending=False, ignore_index=True)
        binarias_tab = proporcoes_binarias(X_tr[binarias], y_tr)
        por_classe = comparacao_por_classe(X_tr[selecionadas], y_tr)

        salvar_csv(desc, PASTA_SAIDAS / f"eda_{nome}_descritivas.csv")
        salvar_csv(binarias_tab, PASTA_SAIDAS / f"eda_{nome}_binarias.csv")
        salvar_csv(separacao, PASTA_SAIDAS / f"eda_{nome}_separacao.csv")
        salvar_csv(por_classe, PASTA_SAIDAS / f"eda_{nome}_selecionadas_por_classe.csv")

        print(f"\n=== 2.3 Estatísticas descritivas (treino, {len(y_tr)} linhas): {nome} ===")
        print(desc.round(3).to_string(index=False))
        print("\nSeparação entre classes (η², treino):")
        print(separacao.round(4).to_string(index=False))
        top = list(separacao["variavel"][:N_SELECIONADAS])
        troca = [v for v in selecionadas if v not in top]
        print(f"\nSelecionadas para o relatório: {', '.join(selecionadas)}")
        print("critério: maiores η²" + (f"; {troca[0]} entrou por ter outra ordem de grandeza" if troca else ""))
        print("\nSelecionadas por classe (treino):")
        print(por_classe.round(3).to_string(index=False))
        print("\nBinárias: % do valor positivo no treino e por classe:")
        print(binarias_tab.round(3).to_string(index=False))


# ---------------------------------------------------------------- 2.4 variáveis categóricas (só treino)
LIMITE_RARA = 1.0  # % do treino abaixo do qual uma categoria é marcada como rara

# Ordem a TESTAR (não suposta): variável -> (ordem proposta, variável numérica de referência).
ORDENS_PROPOSTAS = {
    "diabetes_cdc": {},
    "food_delivery": {
        "restaurant_price_tier": (["$ Budget", "$$ Moderate", "$$$ Premium / Fine Dining"], "order_value_usd"),
        "customer_spending_tier": (["Budget-Saver", "Occasional-Promo-Seeker", "Mid-Tier-Regular",
                                    "High-Roller-Gourmet"], "order_value_usd"),
        # referência: atrito logístico (a distância é 0 em retirada/consumo no local e distorceria a comparação)
        "weather_condition": (["Clear", "Cloudy / Fog", "Rainy", "Heavy Rain / Storm"], "logistics_friction_index"),
    },
}


def frequencias_categorias(X_cat, limite_raro=LIMITE_RARA):
    """Formato longo: variável, categoria, contagem, % e se é rara (< limite_raro % do total)."""
    partes = []
    for c in X_cat.columns:
        contagem = X_cat[c].value_counts()
        partes.append(pd.DataFrame({"variavel": c, "categoria": contagem.index.astype(str),
                                    "n": contagem.values, "pct": contagem.values / len(X_cat) * 100}))
    tabela = pd.concat(partes, ignore_index=True)
    tabela["rara"] = tabela["pct"] < limite_raro
    return tabela


def classes_por_categoria(X_cat, y):
    """% de cada classe dentro de cada categoria (linhas somam 100), com o n da categoria."""
    classes = list(y.value_counts().index)
    partes = []
    for c in X_cat.columns:
        pct = pd.crosstab(X_cat[c], y, normalize="index")[classes] * 100
        pct.columns = [f"pct_classe_{k}" for k in classes]
        pct.insert(0, "n", X_cat[c].value_counts())
        pct.insert(0, "categoria", pct.index.astype(str))
        pct.insert(0, "variavel", c)
        partes.append(pct.reset_index(drop=True))
    return pd.concat(partes, ignore_index=True)


def cramer_v(coluna, y):
    """Associação entre duas variáveis categóricas: 0 = independentes, 1 = uma determina a outra."""
    tabela = pd.crosstab(coluna, y)
    if min(tabela.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(tabela, correction=False)[0]  # sem correção de Yates, para valer a fórmula
    return float(np.sqrt(chi2 / (tabela.values.sum() * (min(tabela.shape) - 1))))


def evidencia_ordem(coluna, referencia, ordem):
    """Testa se a mediana da referência cresce estritamente ao longo da ordem proposta."""
    faltando = set(coluna.unique()) - set(ordem)
    if faltando:
        raise ValueError(f"categorias fora da ordem proposta: {faltando}")
    medianas = referencia.groupby(coluna).median().reindex(ordem)
    crescente = bool((medianas.diff().dropna() > 0).all())
    posicao = coluna.map({c: i for i, c in enumerate(ordem)})
    return {
        "ordem_proposta": " < ".join(ordem),
        "referencia": referencia.name,
        "medianas": " | ".join(f"{c}: {m:.2f}" for c, m in medianas.items()),
        "ordem_pelas_medianas": " < ".join(medianas.sort_values(kind="stable").index),
        "medianas_crescentes": crescente,
        "spearman": float(spearmanr(posicao, referencia).statistic),
        "veredito": "sustentada pelos dados" if crescente else "não comprovada: tratar como nominal",
    }


def codificacao_sugerida(nome, X, y, evidencias):
    """Uma linha por variável binária/categórica/ordinal, com a codificação recomendada e as colunas que gera."""
    linhas = []
    for c in X.columns:
        tipo = tipo_estatistico(X[c])
        categorias = sorted(X[c].unique(), key=str)
        raras = int((X[c].value_counts(normalize=True) * 100 < LIMITE_RARA).sum())
        if tipo == "binária":
            escala, evid = "binária", "-"
            codif = "converter True/False em 1/0" if pd.api.types.is_bool_dtype(X[c]) else "manter 0/1"
            colunas = 1
        elif c in CODIGOS_ORDINAIS[nome]:
            escala, evid = "ordinal", "livro de códigos do BRFSS 2014"
            codif, colunas = f"já codificada como inteiro ({min(categorias)} a {max(categorias)})", 1
        elif c in evidencias:
            ev = evidencias[c]
            evid = f"{ev['veredito']} (Spearman {ev['spearman']:.2f})"
            if ev["medianas_crescentes"]:
                ordem = ORDENS_PROPOSTAS[nome][c][0]
                escala, colunas = "ordinal", 1
                codif = "inteiro na ordem: " + " | ".join(f"{k}={i}" for i, k in enumerate(ordem))
            else:
                escala, colunas = "nominal", len(categorias)
                codif = f"one-hot ({len(categorias)} colunas)"
        elif tipo == "categórica":
            escala, evid, colunas = "nominal", "sem ordem natural", len(categorias)
            codif = f"one-hot ({len(categorias)} colunas)"
        else:
            continue  # numérica de verdade (BMI, tempos, valores): não entra nesta etapa
        linhas.append({"dataset": nome, "variavel": c, "escala": escala, "n_categorias": len(categorias),
                       "categorias_raras": raras, "evidencia_ordem": evid, "cramer_v": cramer_v(X[c], y),
                       "codificacao": codif, "colunas_geradas": colunas})
    return pd.DataFrame(linhas)


def etapa_2_4():
    PASTA_SAIDAS.mkdir(exist_ok=True)
    tabelas = []
    for nome in DATASETS:
        X_tr, _, y_tr, _ = carregar_split(nome)  # só treino
        tipos = {c: tipo_estatistico(X_tr[c]) for c in X_tr.columns}
        categoricas = [c for c, t in tipos.items() if t == "categórica"] + CODIGOS_ORDINAIS[nome]
        X_cat = X_tr[categoricas]

        for c in CODIGOS_ORDINAIS[nome]:  # sequência sem buracos? (1..5, 1..13, ...)
            codigos = sorted(X_tr[c].unique())
            print(f"{nome}.{c}: códigos {codigos[0]}..{codigos[-1]}, "
                  f"contínuos: {codigos == list(range(codigos[0], codigos[-1] + 1))}")

        freq = frequencias_categorias(X_cat)
        por_classe = classes_por_categoria(X_cat, y_tr)
        evidencias = {c: evidencia_ordem(X_tr[c], X_tr[ref], ordem)
                      for c, (ordem, ref) in ORDENS_PROPOSTAS[nome].items()}
        codif = codificacao_sugerida(nome, X_tr, y_tr, evidencias)
        tabelas.append(codif)

        salvar_csv(freq, PASTA_SAIDAS / f"eda_{nome}_categorias_frequencia.csv")
        salvar_csv(por_classe, PASTA_SAIDAS / f"eda_{nome}_categorias_por_classe.csv")
        if evidencias:
            salvar_csv(pd.DataFrame([{"variavel": c, **e} for c, e in evidencias.items()]),
                       PASTA_SAIDAS / f"eda_{nome}_evidencia_ordem.csv")

        print(f"\n=== 2.4 Variáveis categóricas (treino, {len(y_tr)} linhas): {nome} ===")
        print("Frequências (categorias raras: < {:.0f}% do treino):".format(LIMITE_RARA))
        print(freq.round(2).to_string(index=False))
        print("\n% de cada classe dentro de cada categoria:")
        print(por_classe.round(2).to_string(index=False))
        for c, e in evidencias.items():
            print(f"\nOrdem de {c} (referência: {e['referencia']}):")
            print(f"  proposta: {e['ordem_proposta']}")
            print(f"  medianas: {e['medianas']}")
            print(f"  ordem pelas medianas: {e['ordem_pelas_medianas']}")
            print(f"  crescentes: {e['medianas_crescentes']} | Spearman {e['spearman']:.3f} | {e['veredito']}")
        dim = X_tr.shape[1] - len(codif) + codif["colunas_geradas"].sum()
        print(f"\nCodificação sugerida ({nome}):")
        print(codif.drop(columns="dataset").round(4).to_string(index=False))
        print(f"\ndimensão de X: {X_tr.shape[1]} atributos hoje -> {dim} colunas com a codificação sugerida")

    salvar_csv(pd.concat(tabelas, ignore_index=True), PASTA_SAIDAS / "eda_codificacao_sugerida.csv")


# ---------------------------------------------------------------- 2.5 qualidade dos dados
LIMITE_CORRELACAO = 0.9      # |r| a partir do qual um par é considerado fortemente correlacionado
LIMITE_QUASE_CONSTANTE = 95  # % do valor mais frequente a partir da qual a coluna é quase constante
LIMITE_SUSPEITO = 0.5        # associação com o alvo (escala η²) a partir da qual um atributo é suspeito de vazamento

# Fórmulas candidatas (hipóteses a testar no treino): coluna -> (descrição, função que reconstrói a coluna)
RELACOES_CANDIDATAS = {
    "food_delivery": {
        "net_effective_order_price": ("order_value_usd - discount_applied_usd + delivery_fee_usd",
                                      lambda d: d.order_value_usd - d.discount_applied_usd + d.delivery_fee_usd),
        "total_fulfillment_time_min": ("estimated_prep_time_min + actual_delivery_time_min",
                                       lambda d: d.estimated_prep_time_min + d.actual_delivery_time_min),
        "discount_percentage": ("discount_applied_usd / order_value_usd * 100",
                                lambda d: d.discount_applied_usd / d.order_value_usd * 100),
        "delivery_fee_ratio": ("delivery_fee_usd / order_value_usd",
                               lambda d: d.delivery_fee_usd / d.order_value_usd),
        "delivery_speed_km_per_hr": ("delivery_distance_km / (actual_delivery_time_min / 60)",
                                     lambda d: d.delivery_distance_km / (d.actual_delivery_time_min / 60)),
    },
    "diabetes_cdc": {},
}
COLUNAS_ENTREGA = ["delivery_distance_km", "actual_delivery_time_min", "delivery_fee_usd", "delivery_speed_km_per_hr"]


def _hash_linhas(df):
    """Um número por linha, igual para linhas com os mesmos valores (compara linhas inteiras rapidamente)."""
    return pd.util.hash_pandas_object(df, index=False)


def resumo_duplicatas(X, y):
    """Repetições dentro de um conjunto: X e y iguais, só X igual, e perfis de X com classes diferentes."""
    h = _hash_linhas(X)
    classes_por_perfil = y.groupby(h.values).nunique()
    conflitantes = classes_por_perfil[classes_por_perfil > 1].index
    return {
        "linhas": len(X),
        "repetidas_x_y": int(pd.concat([X, y], axis=1).duplicated().sum()),
        "repetidas_x": int(h.duplicated().sum()),
        "perfis_conflitantes": len(conflitantes),
        "linhas_em_perfis_conflitantes": int(h.isin(conflitantes).sum()),
    }


def duplicatas_entre(X_tr, y_tr, X_te, y_te):
    """Quantas linhas do teste repetem, em X (e em X e y), alguma linha do treino. Só contagem."""
    no_treino_x = _hash_linhas(X_te).isin(set(_hash_linhas(X_tr)))
    no_treino_xy = _hash_linhas(pd.concat([X_te, y_te], axis=1)).isin(set(_hash_linhas(pd.concat([X_tr, y_tr], axis=1))))
    return {
        "linhas_teste": len(X_te),
        "teste_com_x_no_treino": int(no_treino_x.sum()),
        "pct_teste_com_x_no_treino": no_treino_x.mean() * 100,
        "teste_com_x_y_no_treino": int(no_treino_xy.sum()),
    }


def perfis_repetidos(X, y, n=10):
    """Os n perfis de X mais repetidos, com quantas vezes aparecem e a % de cada classe."""
    h = pd.Series(_hash_linhas(X).values, index=X.index)
    linhas = []
    for valor, vezes in h.value_counts().head(n).items():
        mascara = h == valor
        perfil = X[mascara].iloc[0].to_dict()
        pct = y[mascara].value_counts(normalize=True) * 100
        linhas.append({"repeticoes": int(vezes), **{f"pct_classe_{k}": pct.get(k, 0.0) for k in sorted(y.unique())},
                       **perfil})
    return pd.DataFrame(linhas)


def casas_decimais(coluna, maximo=6):
    """Menor número de casas decimais que representa todos os valores da coluna."""
    x = coluna.dropna().astype(float).to_numpy()
    for d in range(maximo + 1):
        if np.allclose(x * 10 ** d, np.round(x * 10 ** d), rtol=0, atol=1e-6):
            return d
    return maximo


def testar_relacoes(X, relacoes):
    """Para cada fórmula: erro máximo entre a coluna e a reconstrução. É exata se o erro não passa de
    meia unidade da última casa decimal da coluna (os dados vêm arredondados)."""
    linhas = []
    for coluna, (descricao, formula) in relacoes.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            erro = (X[coluna] - formula(X)).abs()
        validas = np.isfinite(erro)
        casas = casas_decimais(X[coluna])
        tolerancia = 0.5 * 10 ** -casas
        erro_max = float(erro[validas].max())
        linhas.append({"coluna": coluna, "formula": descricao, "linhas_validas": int(validas.sum()),
                       "casas_decimais": casas, "erro_maximo": erro_max,
                       "exata": bool(erro_max <= tolerancia + 1e-9)})
    return pd.DataFrame(linhas)


def zeros_por_canal(X, canal="order_channel", colunas=COLUNAS_ENTREGA):
    """% de zeros de cada coluna de entrega dentro de cada canal de pedido."""
    tabela = X[colunas].eq(0).groupby(X[canal]).mean() * 100
    tabela.insert(0, "n", X[canal].value_counts())
    return tabela.reset_index()


def matriz_correlacao(X, metodo):
    """Correlação entre os atributos numéricos e binários (bool vira 0/1)."""
    numericas = [c for c in X.columns if tipo_estatistico(X[c]) != "categórica"]
    return X[numericas].astype(float).corr(method=metodo)


def correlacoes_fortes(matriz, limite=LIMITE_CORRELACAO):
    """Pares distintos (sem repetir a-b / b-a e sem a diagonal) com |r| >= limite, do mais forte ao mais fraco."""
    superior = matriz.where(np.triu(np.ones(matriz.shape, dtype=bool), k=1))
    pares = superior.stack().rename("r").reset_index()
    pares.columns = ["var_a", "var_b", "r"]
    pares = pares[pares["r"].abs() >= limite]
    return pares.reindex(pares["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def quase_constantes(X, limite=LIMITE_QUASE_CONSTANTE):
    """% do valor mais frequente de cada coluna; marca as que passam do limite."""
    linhas = [{"variavel": c, "valor_mais_frequente": X[c].value_counts().index[0],
               "pct_valor_mais_frequente": X[c].value_counts(normalize=True).iloc[0] * 100} for c in X.columns]
    tabela = pd.DataFrame(linhas).sort_values("pct_valor_mais_frequente", ascending=False, ignore_index=True)
    tabela["quase_constante"] = tabela["pct_valor_mais_frequente"] >= limite
    return tabela


def texto_contem_classe(textos, classes):
    """Para cada linha, se o texto contém o rótulo da própria classe escrito por extenso."""
    return pd.Series([str(c) in str(t) for t, c in zip(textos, classes)], index=textos.index)


def treino_com_descartadas(nome):
    """Linhas de treino do arquivo original, com as colunas descartadas (índices de *_split.npz, só leitura)."""
    cfg = DATASETS[nome]
    df = carregar_dataset(cfg["arquivo"]).dropna(subset=[cfg["alvo"]]).reset_index(drop=True)  # igual a obter_dados
    return df.iloc[np.load(PASTA_SAIDAS / f"{nome}_split.npz")["idx_treino"]]


def investigar_vazamento_descartadas(df_tr, alvo):
    """Confirma, no treino, por que cada coluna descartada do food_delivery não pode entrar em X."""
    y = df_tr[alvo]
    linhas = []
    ids = df_tr["order_id"]
    linhas.append({"coluna": "order_id", "verificacao": "valores distintos / linhas",
                   "valor": ids.nunique() / len(ids), "conclusao": "identificador único: não é atributo"
                   if ids.is_unique else "identificador com repetições"})
    faixas = df_tr.groupby(alvo)["customer_rating"].agg(["min", "max"]).sort_values("min")
    sobrepoe = bool((faixas["min"].iloc[1:].values <= faixas["max"].iloc[:-1].values).any())
    linhas.append({"coluna": "customer_rating", "verificacao": "faixas de nota das classes se sobrepõem?",
                   "valor": float(sobrepoe), "conclusao": "a nota define a classe: vazamento"
                   if not sobrepoe else "faixas se sobrepõem"})
    v = cramer_v(df_tr["primary_satisfaction_driver"], y)
    linhas.append({"coluna": "primary_satisfaction_driver", "verificacao": "V de Cramér com o alvo", "valor": v,
                   "conclusao": "associação forte com o alvo: vazamento" if v ** 2 >= LIMITE_SUSPEITO else
                   "associação moderada: sozinha não entrega a classe; descarte justificado por ser obtida junto "
                   "com a avaliação do cliente (não existe no momento da previsão)"})
    pct = texto_contem_classe(df_tr["cot_market_dynamics_rationale"], y).mean() * 100
    linhas.append({"coluna": "cot_market_dynamics_rationale", "verificacao": "% de textos com o nome da própria classe",
                   "valor": pct, "conclusao": "o texto escreve a resposta: vazamento" if pct > 0 else "sem rótulo no texto"})
    conf = df_tr["confidence_score"]
    linhas.append({"coluna": "confidence_score", "verificacao": "amplitude (máx - mín)",
                   "valor": float(conf.max() - conf.min()),
                   "conclusao": f"quase constante ({conf.min():.3f} a {conf.max():.3f}); metadado da geração dos dados"})
    return pd.DataFrame(linhas)


def associacao_com_alvo(X, y):
    """Força da associação de cada atributo com o alvo na escala do η²: η² para numéricas, V² para as demais."""
    linhas = []
    for c in X.columns:
        tipo = tipo_estatistico(X[c])
        if tipo.startswith("numérica"):
            linhas.append({"variavel": c, "medida": "η²", "associacao": eta_quadrado(X[c], y)})
        else:
            linhas.append({"variavel": c, "medida": "V²", "associacao": cramer_v(X[c], y) ** 2})
    tabela = pd.DataFrame(linhas).sort_values("associacao", ascending=False, ignore_index=True)
    tabela["suspeito"] = tabela["associacao"] >= LIMITE_SUSPEITO
    return tabela


def tabela_problemas(nome, r):
    """Síntese: uma linha por verificação, com evidência calculada e decisão recomendada (nada é executado)."""
    linhas = []

    def add(tipo, colunas, evidencia, impacto, decisao):
        linhas.append({"dataset": nome, "tipo": tipo, "colunas": colunas, "evidencia": evidencia,
                       "impacto": impacto, "decisao_recomendada": decisao})

    add("ausentes", "todas", f"{r['ausentes']} valores ausentes em X e y",
        "nenhum", "nenhuma ação" if r["ausentes"] == 0 else "definir imputação ajustada só no treino")

    d, e = r["dup_total"], r["dup_entre"]
    if d["repetidas_x"]:
        add("duplicatas", "todas",
            f"{d['repetidas_x_y']} linhas repetem X e y ({d['repetidas_x_y'] / d['linhas']:.1%}); "
            f"{d['perfis_conflitantes']} perfis de X aparecem com classes diferentes "
            f"({d['linhas_em_perfis_conflitantes']} linhas); {e['teste_com_x_no_treino']} linhas do teste "
            f"({e['pct_teste_com_x_no_treino']:.1f}%) têm X igual a uma linha do treino",
            "avaliação no teste levemente otimista; perfis conflitantes limitam a acurácia máxima possível",
            "manter (remover exigiria refazer a divisão salva); declarar no relatório")
    else:
        add("duplicatas", "todas", "nenhuma linha repetida", "nenhum", "nenhuma ação")

    for _, rel in r["relacoes"].iterrows():
        if rel["exata"]:
            add("redundância", rel["coluna"], f"= {rel['formula']} (erro máximo {rel['erro_maximo']:.2g}, "
                f"dentro do arredondamento a {rel['casas_decimais']} casa(s) decimal(is))",
                "informação repetida; aumenta a dimensão sem acrescentar informação",
                "considerar remover na etapa de pré-processamento")
    if r["zeros_canal"] is not None:
        z = r["zeros_canal"].set_index("order_channel")
        sem_entrega = [c for c in z.index if (z.loc[c, COLUNAS_ENTREGA] == 100).all()]
        add("redundância", ", ".join(COLUNAS_ENTREGA),
            f"100% de zeros nos canais {', '.join(sem_entrega)}; "
            f"{z.loc['Online Delivery App', COLUNAS_ENTREGA].max():.1f}% no delivery",
            "os zeros repetem a informação do canal; a média dessas colunas mistura dois grupos",
            "manter; considerar na interpretação e na escolha de normalização")

    fortes = r["fortes"]
    if len(fortes):
        pares = "; ".join(f"{a} x {b} ({v:.2f})" for a, b, v in fortes.head(5).itertuples(index=False))
        add("correlação", "ver eda_<nome>_correlacoes_fortes.csv",
            f"{len(fortes)} pares com |r| >= {LIMITE_CORRELACAO} (Pearson, treino); mais fortes: {pares}",
            "colinearidade: coeficientes da regressão logística instáveis; atributos quase repetidos pesam "
            "em dobro na distância do kNN", "considerar remover um de cada par na etapa de pré-processamento")
    else:
        add("correlação", "-", f"nenhum par com |r| >= {LIMITE_CORRELACAO}; maior |r| = {r['maior_r']:.2f}",
            "nenhum", "nenhuma ação")

    qc = r["quase_constantes"]
    qc = qc[qc["quase_constante"]]
    if len(qc):
        add("quase constante", ", ".join(qc["variavel"]),
            "; ".join(f"{v}: {p:.1f}% = {m}" for v, m, p in qc[["variavel", "valor_mais_frequente",
                                                                   "pct_valor_mais_frequente"]].itertuples(index=False)),
            "pouca informação", "manter (custo baixo); citar no relatório")

    if r["vazamento_descartadas"] is not None:
        add("vazamento", "colunas descartadas",
            "; ".join(f"{c}: {v} = {x:.3g}" for c, v, x in
                      r["vazamento_descartadas"][["coluna", "verificacao", "valor"]].itertuples(index=False)),
            "customer_rating e o texto entregam a classe; as demais não são atributos válidos para previsão",
            "já tratado na Etapa 1 (descartadas)")
    a = r["associacao"].iloc[0]
    add("vazamento", a["variavel"],
        f"maior associação de um atributo com o alvo: {a['medida']} = {a['associacao']:.3f} "
        f"(limite de suspeita {LIMITE_SUSPEITO})",
        "nenhum atributo determina a classe sozinho" if not a["suspeito"] else "possível vazamento",
        "nenhuma ação" if not a["suspeito"] else "investigar antes de modelar")
    add("vazamento", "pré-processamento", "normalização e codificação ainda não aplicadas",
        "ajustar no conjunto todo vazaria informação do teste",
        "ajustar só no treino, dentro de um Pipeline (como no projeto1.py)")
    return pd.DataFrame(linhas)


def etapa_2_5():
    PASTA_SAIDAS.mkdir(exist_ok=True)
    problemas = []
    for nome, cfg in DATASETS.items():
        X, y = obter_dados(nome)
        X_tr, X_te, y_tr, y_te = carregar_split(nome)
        r = {"ausentes": int(X.isna().sum().sum() + y.isna().sum())}

        dup = pd.DataFrame([{"conjunto": k, **resumo_duplicatas(a, b)}
                            for k, a, b in [("total", X, y), ("treino", X_tr, y_tr), ("teste", X_te, y_te)]])
        r["dup_total"] = dup.iloc[0].to_dict()
        r["dup_entre"] = duplicatas_entre(X_tr, y_tr, X_te, y_te)
        salvar_csv(dup.assign(**{k: v for k, v in r["dup_entre"].items()}), PASTA_SAIDAS / f"eda_{nome}_duplicatas.csv")
        if r["dup_total"]["repetidas_x"]:
            perfis = perfis_repetidos(X_tr, y_tr)
            salvar_csv(perfis, PASTA_SAIDAS / f"eda_{nome}_perfis_repetidos.csv")

        r["relacoes"] = testar_relacoes(X_tr, RELACOES_CANDIDATAS[nome])
        r["zeros_canal"] = zeros_por_canal(X_tr) if "order_channel" in X_tr else None
        if len(r["relacoes"]):
            salvar_csv(r["relacoes"], PASTA_SAIDAS / f"eda_{nome}_relacoes_exatas.csv")
        if r["zeros_canal"] is not None:
            salvar_csv(r["zeros_canal"], PASTA_SAIDAS / f"eda_{nome}_canal_zeros.csv")

        pearson, spearman = matriz_correlacao(X_tr, "pearson"), matriz_correlacao(X_tr, "spearman")
        salvar_csv(pearson.reset_index(names="variavel"), PASTA_SAIDAS / f"eda_{nome}_correlacao_pearson.csv")
        salvar_csv(spearman.reset_index(names="variavel"), PASTA_SAIDAS / f"eda_{nome}_correlacao_spearman.csv")
        r["fortes"] = correlacoes_fortes(pearson)
        r["maior_r"] = float(correlacoes_fortes(pearson, limite=0)["r"].abs().iloc[0])
        fortes_s = correlacoes_fortes(spearman)
        salvar_csv(pd.concat([r["fortes"].assign(metodo="pearson"), fortes_s.assign(metodo="spearman")],
                             ignore_index=True), PASTA_SAIDAS / f"eda_{nome}_correlacoes_fortes.csv")

        r["quase_constantes"] = quase_constantes(X_tr)
        salvar_csv(r["quase_constantes"], PASTA_SAIDAS / f"eda_{nome}_quase_constantes.csv")
        r["associacao"] = associacao_com_alvo(X_tr, y_tr)
        r["vazamento_descartadas"] = None
        if cfg["descartar"]:
            r["vazamento_descartadas"] = investigar_vazamento_descartadas(treino_com_descartadas(nome), cfg["alvo"])
            salvar_csv(r["vazamento_descartadas"], PASTA_SAIDAS / f"eda_{nome}_vazamento.csv")
        problemas.append(tabela_problemas(nome, r))

        print(f"\n=== 2.5 Qualidade dos dados: {nome} ===")
        print("Duplicatas:")
        print(dup.to_string(index=False))
        e = r["dup_entre"]
        print(f"teste x treino: {e['teste_com_x_no_treino']} de {e['linhas_teste']} linhas do teste "
              f"({e['pct_teste_com_x_no_treino']:.2f}%) têm X igual a alguma linha do treino; "
              f"{e['teste_com_x_y_no_treino']} também com o mesmo y")
        if r["dup_total"]["repetidas_x"]:
            print("\nPerfis de X mais repetidos no treino (só colunas diferentes de 0):")
            for p in perfis.to_dict("records"):
                nao_zero = ", ".join(f"{k}={v:g}" for k, v in p.items()
                                     if not k.startswith(("repeticoes", "pct_")) and v != 0)
                pct = " | ".join(f"{k.removeprefix('pct_')}: {v:.1f}%" for k, v in p.items() if k.startswith("pct_"))
                print(f"  {p['repeticoes']:>3}x  [{pct}]  {nao_zero}")
        if len(r["relacoes"]):
            print("\nRelações exatas testadas (treino):")
            print(r["relacoes"].to_string(index=False))
        if r["zeros_canal"] is not None:
            print("\n% de zeros por canal (treino):")
            print(r["zeros_canal"].round(2).to_string(index=False))
        print(f"\nCorrelações com |r| >= {LIMITE_CORRELACAO} (treino):")
        print("Pearson:", "nenhuma" if r["fortes"].empty else "\n" + r["fortes"].round(3).to_string(index=False))
        print("Spearman:", "nenhuma" if fortes_s.empty else "\n" + fortes_s.round(3).to_string(index=False))
        print(f"maior |r| de Pearson: {r['maior_r']:.3f}")
        qc = r["quase_constantes"]
        print(f"\nQuase constantes (>= {LIMITE_QUASE_CONSTANTE}% num valor): "
              + (", ".join(f"{v} ({p:.1f}%)" for v, p in qc.loc[qc["quase_constante"],
                 ["variavel", "pct_valor_mais_frequente"]].itertuples(index=False)) or "nenhuma"))
        print("\nAssociação dos atributos com o alvo (escala η², 5 maiores):")
        print(r["associacao"].head(5).round(4).to_string(index=False))
        if r["vazamento_descartadas"] is not None:
            print("\nColunas descartadas (treino):")
            print(r["vazamento_descartadas"].round(4).to_string(index=False))

    tabela = pd.concat(problemas, ignore_index=True)
    salvar_csv(tabela, PASTA_SAIDAS / "eda_qualidade_problemas.csv")
    print("\n=== Tabela de problemas (saidas/eda_qualidade_problemas.csv) ===")
    for _, p in tabela.iterrows():
        print(f"\n[{p['dataset']}] {p['tipo']} — {p['colunas']}\n  evidência: {p['evidencia']}\n"
              f"  impacto: {p['impacto']}\n  decisão recomendada: {p['decisao_recomendada']}")


# ---------------------------------------------------------------- 2.6 visualizações (só treino)
PASTA_FIGURAS_RELATORIO = PASTA_SCRIPT / "relatorio" / "figuras"

# Paleta categórica de referência (slots 1-4, em ordem fixa; validada para pares adjacentes no modo claro).
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXTO, TEXTO_2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGENTE = ["#ec4647", "#efefef", "#257de0"]  # -1 vermelho, 0 cinza neutro, +1 azul

# Ordem de exibição das classes (a cor segue a classe, não a posição) e rótulos curtos.
ORDEM_CLASSES = {
    "diabetes_cdc": [0, 1],
    "food_delivery": ["Dissatisfied-ChurRisk-1to2Star", "Neutral-Tolerant-3Star", "Satisfied-4Star",
                      "Delighted-5Star"],
}
ROTULOS_CLASSES = {
    "diabetes_cdc": {0: "0: sem diabetes", 1: "1: pré-diabetes ou diabetes"},
    "food_delivery": {"Dissatisfied-ChurRisk-1to2Star": "Dissatisfied", "Neutral-Tolerant-3Star": "Neutral",
                      "Satisfied-4Star": "Satisfied", "Delighted-5Star": "Delighted"},
}
UNIDADES = {"BMI": "kg/m²", "PhysHlth": "dias", "MentHlth": "dias", "actual_delivery_time_min": "min",
            "total_fulfillment_time_min": "min", "delivery_distance_km": "km", "delivery_fee_usd": "USD",
            "logistics_friction_index": "índice 0–10"}
ESTILO = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": TEXTO, "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2, "axes.edgecolor": EIXO, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": GRADE, "grid.linewidth": 0.6,
    "svg.hashsalt": "eda", "svg.fonttype": "none",
}


def cor_classe(nome, classe):
    return SLOTS[ORDEM_CLASSES[nome].index(classe)]


def _br(valor, casas=1):
    """Número com vírgula decimal (relatório em português)."""
    return f"{valor:.{casas}f}".replace(".", ",")


def salvar_figura(fig, nome_arquivo, relatorio=False):
    """Grava saidas/<nome>.svg; com relatorio=True, também relatorio/figuras/<nome>.pdf (mesma figura)."""
    PASTA_SAIDAS.mkdir(exist_ok=True)
    caminhos = [PASTA_SAIDAS / f"{nome_arquivo}.svg"]
    fig.savefig(caminhos[0], format="svg", bbox_inches="tight", metadata={"Date": None})
    if relatorio:
        PASTA_FIGURAS_RELATORIO.mkdir(parents=True, exist_ok=True)
        caminhos.append(PASTA_FIGURAS_RELATORIO / f"{nome_arquivo}.pdf")
        fig.savefig(caminhos[1], format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return caminhos


def figura_classes(ys):
    """F1: % de cada classe no treino, um painel por dataset. `ys`: {nome: y_treino}."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(ys), figsize=(7.2, 1.9), gridspec_kw={"width_ratios": [2, 4]})
        for ax, (nome, y) in zip(eixos, ys.items()):
            pct = distribuicao_classes(y, y, y).set_index("classe")["pct_total"]
            ordem = ORDEM_CLASSES[nome]
            rotulos = [ROTULOS_CLASSES[nome][c] for c in ordem]
            ax.barh(rotulos, [pct[c] for c in ordem], color=[cor_classe(nome, c) for c in ordem], height=0.6)
            for i, c in enumerate(ordem):
                ax.text(pct[c] + 1.5, i, f"{_br(pct[c])}%", va="center", fontsize=7, color=TEXTO)
            ax.set_xlim(0, 100)
            ax.set_xlabel("% das linhas de treino")
            ax.invert_yaxis()
            ax.tick_params(axis="y", length=0)
            ax.xaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_title(f"{nome} ({len(y)} linhas de treino)\nsempre a maioria → acurácia {_br(pct.max())}%",
                         loc="left")
        fig.tight_layout()
    return fig


def dados_por_classe(X, y, variavel, nome):
    """Valores da variável separados por classe, na ordem de exibição (usado nos boxplots)."""
    return [X.loc[y == c, variavel].to_numpy() for c in ORDEM_CLASSES[nome]]


def figura_por_classe(paineis):
    """F2: as 5 características selecionadas de cada dataset, por classe.
    `paineis`: {nome: (X_treino, y_treino, [variáveis], {variável: η²})}.
    Ordinais codificadas (CODIGOS_ORDINAIS): barras com a % da classe 1 em cada nível; demais: boxplot."""
    with plt.rc_context(ESTILO):
        fig = plt.figure(figsize=(7.2, 5.6))
        for sub, (nome, (X, y, variaveis, eta2)) in zip(fig.subfigures(len(paineis), 1, hspace=0.04), paineis.items()):
            linha = sub.subplots(1, 5)
            titulo = f"{nome}: 5 maiores η² (treino)"
            if any(v in CODIGOS_ORDINAIS[nome] for v in variaveis):
                alvo = ORDEM_CLASSES[nome][-1]
                titulo += (f" · barras: % da classe {alvo} em cada nível; tracejado: % geral "
                           f"({_br((y == alvo).mean() * 100)}%)")
            sub.suptitle(titulo, x=0.01, ha="left", fontsize=8, color=TEXTO)
            for ax, v in zip(linha, variaveis):
                ax.set_title(f"{_quebrar(v)}\nη² = {_br(eta2[v], 3)}", loc="left")
                if v in CODIGOS_ORDINAIS[nome]:
                    pct = classes_por_categoria(X[[v]], y).set_index("categoria")[f"pct_classe_{alvo}"]
                    niveis = sorted(pct.index, key=int)
                    ax.bar(niveis, [pct[n] for n in niveis], color=cor_classe(nome, alvo), width=0.7)
                    ax.axhline((y == alvo).mean() * 100, color=TEXTO_2, linewidth=0.8, linestyle="--")
                    ax.set_xlabel("nível (código)")
                    ax.set_ylabel(f"% classe {alvo}")
                    if len(niveis) > 8:
                        ax.set_xticks(niveis[::2])
                else:
                    grupos = dados_por_classe(X, y, v, nome)
                    caixa = ax.boxplot(grupos, patch_artist=True, showfliers=False, showmeans=True, widths=0.6,
                                       medianprops={"color": TEXTO, "linewidth": 1},
                                       meanprops={"marker": "D", "markerfacecolor": "white",
                                                  "markeredgecolor": TEXTO, "markersize": 3.5},
                                       whiskerprops={"color": TEXTO_2}, capprops={"color": TEXTO_2},
                                       boxprops={"edgecolor": TEXTO, "linewidth": 0.6})
                    for patch, c in zip(caixa["boxes"], ORDEM_CLASSES[nome]):
                        patch.set_facecolor(cor_classe(nome, c))
                    curtos = [str(c) if nome == "diabetes_cdc" else ROTULOS_CLASSES[nome][c][:6] + "."
                              for c in ORDEM_CLASSES[nome]]
                    ax.set_xticks(range(1, len(curtos) + 1), curtos, rotation=0 if nome == "diabetes_cdc" else 45)
                    ax.set_ylabel(UNIDADES.get(v, ""))
                ax.yaxis.grid(True)
                ax.set_axisbelow(True)
            linhas_titulo = max(_quebrar(v).count("\n") for v in variaveis)  # títulos de 2 ou 3 linhas
            sub.subplots_adjust(left=0.07, right=0.99, top=0.78 - 0.06 * linhas_titulo, bottom=0.2, wspace=0.55)
    return fig


def _quebrar(nome, largura=15):
    """Quebra nomes longos nos '_' para caberem no título do painel."""
    linhas, atual = [], ""
    for parte in nome.split("_"):
        candidato = f"{atual}_{parte}" if atual else parte
        if len(candidato) > largura and atual:
            linhas.append(atual + "_")
            atual = parte
        else:
            atual = candidato
    return "\n".join(linhas + [atual])


def figura_correlacao(matriz, titulo):
    """F3: mapa de calor de Pearson, escala divergente simétrica (-1 vermelho, 0 cinza, +1 azul)."""
    n = len(matriz)
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(0.32 * n + 2.2, 0.32 * n + 1.2))
        mapa = LinearSegmentedColormap.from_list("divergente", DIVERGENTE)
        img = ax.imshow(matriz.to_numpy(), cmap=mapa, vmin=-1, vmax=1)
        ax.set_xticks(range(n), matriz.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(n), matriz.index, fontsize=6)
        for i in range(n):
            for j in range(n):
                r = matriz.iat[i, j]
                if i != j and abs(r) >= 0.5:
                    ax.text(j, i, _br(r, 2), ha="center", va="center", fontsize=5, color=TEXTO)
        for lado in ax.spines.values():
            lado.set_visible(False)
        ax.tick_params(length=0)
        barra = fig.colorbar(img, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
        barra.outline.set_visible(False)
        barra.set_label("r de Pearson (treino)")
        ax.set_title(titulo, loc="left")
        fig.tight_layout()
    return fig


def figura_binarias(tabela, nome):
    """F4: % de 'sim' em cada classe para cada binária, ordenadas por η² (maior no topo)."""
    ordem = ORDEM_CLASSES[nome]
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(5.2, 0.27 * len(tabela) + 1.0))
        ys = range(len(tabela))
        a, b = (tabela[f"pct_classe_{c}"].to_numpy() for c in ordem)
        ax.hlines(ys, np.minimum(a, b), np.maximum(a, b), color=EIXO, linewidth=2, zorder=1)
        for c, valores in zip(ordem, (a, b)):
            ax.scatter(valores, ys, s=30, color=cor_classe(nome, c), edgecolor="white", linewidth=0.8,
                       zorder=2, label=ROTULOS_CLASSES[nome][c])
        ax.set_yticks(list(ys), [f"{v}  (η² {_br(e, 3)})" for v, e in zip(tabela["variavel"], tabela["eta2"])])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("% com valor 1 (treino)")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        fig.tight_layout()
    return fig


def figura_categorias(X, y, nome, variaveis):
    """F5: composição das classes (barras 100% empilhadas) dentro de cada categoria."""
    ordem = ORDEM_CLASSES[nome]
    with plt.rc_context(ESTILO):
        alturas = [X[v].nunique() for v in variaveis]
        fig, eixos = plt.subplots(len(variaveis), 1, figsize=(6.4, 0.32 * sum(alturas) + 1.4),
                                  gridspec_kw={"height_ratios": alturas})
        for ax, v in zip(np.atleast_1d(eixos), variaveis):
            tab = classes_por_categoria(X[[v]], y).set_index("categoria")
            if v in ORDENS_PROPOSTAS[nome]:
                tab = tab.reindex(ORDENS_PROPOSTAS[nome][v][0])
            esquerda = np.zeros(len(tab))
            for c in ordem:
                largura = tab[f"pct_classe_{c}"].to_numpy()
                ax.barh(tab.index, largura, left=esquerda, color=cor_classe(nome, c), edgecolor="white",
                        linewidth=1, height=0.65, label=ROTULOS_CLASSES[nome][c])
                esquerda += largura
            menor = tab[f"pct_classe_{ordem[0]}"]
            for i, valor in enumerate(menor):
                ax.text(101, i, f"{ROTULOS_CLASSES[nome][ordem[0]]}: {_br(valor)}%", va="center", fontsize=6.5)
            ax.set_yticks(range(len(tab)), [f"{c} (n={n})" for c, n in zip(tab.index, tab["n"])])
            ax.set_xlim(0, 100)
            ax.invert_yaxis()
            ax.tick_params(axis="y", length=0)
            ax.set_title(v, loc="left")
            ax.set_xlabel("% das linhas da categoria (treino)")
        np.atleast_1d(eixos)[0].legend(loc="lower left", bbox_to_anchor=(0, 1.25), ncol=len(ordem), frameon=False)
        fig.tight_layout()
    return fig


def etapa_2_6():
    dados = {nome: carregar_split(nome) for nome in DATASETS}  # (X_tr, X_te, y_tr, y_te); só o treino é usado
    gerados = []
    gerados += salvar_figura(figura_classes({n: d[2] for n, d in dados.items()}), "eda_classes", relatorio=True)

    paineis = {}
    for nome, (X_tr, _, y_tr, _) in dados.items():
        numericas = [c for c in X_tr.columns if tipo_estatistico(X_tr[c]).startswith("numérica")]
        separacao = pd.DataFrame({"variavel": numericas,
                                  "eta2": [eta_quadrado(X_tr[c], y_tr) for c in numericas],
                                  "ordem_grandeza": [ordem_de_grandeza(X_tr[c]) for c in numericas]})
        selecionadas = selecionar_caracteristicas(separacao)  # mesma seleção da Etapa 2.3
        paineis[nome] = (X_tr, y_tr, selecionadas, dict(zip(separacao["variavel"], separacao["eta2"])))
        gerados += salvar_figura(figura_correlacao(matriz_correlacao(X_tr, "pearson"),
                                                   f"{nome}: correlação de Pearson (treino)"),
                                 f"eda_{nome}_correlacao")
    gerados += salvar_figura(figura_por_classe(paineis), "eda_por_classe", relatorio=True)

    X_tr, _, y_tr, _ = dados["diabetes_cdc"]
    binarias = [c for c in X_tr.columns if tipo_estatistico(X_tr[c]) == "binária"]
    gerados += salvar_figura(figura_binarias(proporcoes_binarias(X_tr[binarias], y_tr), "diabetes_cdc"),
                             "eda_diabetes_cdc_binarias")
    X_tr, _, y_tr, _ = dados["food_delivery"]
    gerados += salvar_figura(figura_categorias(X_tr, y_tr, "food_delivery", ["order_channel", "weather_condition"]),
                             "eda_food_delivery_categorias")

    print("\n=== 2.6 Visualizações (treino) ===")
    for caminho in gerados:
        print(f"  {caminho.relative_to(PASTA_SCRIPT)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # acentos no terminal do Windows
    etapa_2_1()
    etapa_2_2()
    etapa_2_3()
    etapa_2_4()
    etapa_2_5()
    etapa_2_6()


if __name__ == "__main__":
    main()
