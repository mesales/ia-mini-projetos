"""Testes da Etapa 2 (EDA). Não precisa de pytest:

    python Projeto1/teste_etapa2_eda.py

Cada teste usa assert: se algo estiver errado, o script para e mostra qual verificação falhou.
Rode depois de python Projeto1/etapa2_eda.py (os testes de arquivo leem os CSV gerados).
"""
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from etapa1_dados import DATASETS, PASTA_SAIDAS, carregar_split, obter_dados
from etapa2_eda import (CODIGOS_ORDINAIS, ORDEM_CLASSES, PASTA_FIGURAS_RELATORIO, caracterizar_atributos,
                        caracterizar_dataset, casas_decimais, classes_por_categoria, comparacao_por_classe,
                        correlacoes_fortes, cramer_v, dados_por_classe, desbalanceamento, descritivas,
                        distribuicao_classes, duplicatas_entre, eta_quadrado, evidencia_ordem, figura_classes,
                        figura_correlacao, figura_por_classe, frequencias_categorias, linha_base_majoritaria,
                        matriz_correlacao, ordem_de_grandeza, perfis_repetidos, plt, proporcoes_binarias,
                        quase_constantes, resumo_duplicatas, selecionar_caracteristicas, testar_relacoes,
                        texto_contem_classe, tipo_estatistico)


# ---------------------------------------------------------------- 2.1
def teste_tipo_estatistico_com_colunas_conhecidas():
    casos = {
        "binária": [pd.Series([0, 1, 1, 0]), pd.Series([True, False, True]), pd.Series(["Sim", "Não", "Sim"])],
        "categórica": [pd.Series(["a", "b", "c"]), pd.Series(["$", "$$", "$$$", "$"])],
        "numérica discreta": [pd.Series([1, 2, 3, 5]), pd.Series([1.0, 2.0, 30.0])],  # 2.0 é inteiro
        "numérica contínua": [pd.Series([0.5, 1.2, 3.7]), pd.Series([1.0, 2.5, 3.0])],
    }
    for esperado, colunas in casos.items():
        for coluna in colunas:
            obtido = tipo_estatistico(coluna)
            assert obtido == esperado, f"{coluna.tolist()}: esperado {esperado}, obtido {obtido}"


def teste_tipo_estatistico_ignora_ausentes():
    assert tipo_estatistico(pd.Series([0, 1, None, 1])) == "binária"
    assert tipo_estatistico(pd.Series([1.0, 2.0, None, 4.0])) == "numérica discreta"


def teste_caracterizar_atributos_tabela_pequena():
    X = pd.DataFrame({"a": [0, 1, 0, None], "b": ["x", "y", "z", "x"], "c": [0.1, 0.2, 0.3, 0.4]})
    t = caracterizar_atributos(X).set_index("atributo")
    assert t.loc["a", "tipo_estatistico"] == "binária" and t.loc["a", "ausentes"] == 1
    assert t.loc["b", "tipo_estatistico"] == "categórica" and t.loc["b", "valores_distintos"] == 3
    assert t.loc["c", "tipo_estatistico"] == "numérica contínua" and t.loc["c", "ausentes"] == 0


def teste_caracterizacao_e_coerente():
    """As contagens precisam fechar entre si, nos dois datasets."""
    for nome, cfg in DATASETS.items():
        r, atributos = caracterizar_dataset(nome)
        assert r["linhas_total"] == r["linhas_treino"] + r["linhas_teste"], nome
        assert r["linhas_total"] <= r["linhas_arquivo"], nome
        assert r["colunas_arquivo"] == r["atributos_X"] + 1 + r["colunas_descartadas"], nome
        assert sum(r[c] for c in r if c.startswith("n_")) == r["atributos_X"], nome
        assert len(atributos) == r["atributos_X"], nome
        assert cfg["alvo"] not in set(atributos["atributo"]), nome
        assert r["ausentes_X"] == atributos["ausentes"].sum(), nome
        assert r["tipo_alvo"] == ("binário" if r["classes"] == 2 else "multiclasse"), nome


def teste_csv_gravados_com_ponto_e_virgula():
    arquivos = [PASTA_SAIDAS / "eda_caracterizacao.csv"] + [PASTA_SAIDAS / f"eda_{n}_atributos.csv" for n in DATASETS]
    for arquivo in arquivos:
        assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
        cabecalho = arquivo.read_text(encoding="utf-8-sig").splitlines()[0]
        assert ";" in cabecalho and "," not in cabecalho, f"{arquivo.name}: separador não é ';'"
    tabela = pd.read_csv(PASTA_SAIDAS / "eda_caracterizacao.csv", sep=";", encoding="utf-8-sig")
    assert sorted(tabela["dataset"]) == sorted(DATASETS)


# ---------------------------------------------------------------- 2.2
def teste_distribuicao_e_desbalanceamento_com_y_pequeno():
    y_tr = pd.Series(["a"] * 6 + ["b"] * 3 + ["c"] * 1)
    y_te = pd.Series(["a"] * 3 + ["b"] * 1 + ["c"] * 1)
    y = pd.concat([y_tr, y_te], ignore_index=True)        # a: 9, b: 4, c: 2
    t = distribuicao_classes(y, y_tr, y_te).set_index("classe")
    assert list(t.index) == ["a", "b", "c"]               # da mais para a menos frequente
    assert t.loc["a", "n_total"] == 9 and t.loc["c", "n_teste"] == 1
    assert abs(t.loc["a", "pct_treino"] - 60) < 1e-9 and abs(t.loc["c", "pct_teste"] - 20) < 1e-9
    assert abs(t.loc["c", "dif_treino_teste_pp"] - (10 - 20)) < 1e-9
    d = desbalanceamento(y, y_te)
    assert d["classe_majoritaria"] == "a" and d["classe_minoritaria"] == "c"
    assert abs(d["razao_maior_menor"] - 4.5) < 1e-9 and d["minoritaria_no_teste"] == 1


def teste_linha_base_usa_maioria_do_treino():
    """No teste a maioria é 'b', mas a linha de base deve prever 'a', a maioria do treino."""
    y_tr = pd.Series(["a", "a", "a", "b"])
    y_te = pd.Series(["b", "b", "b", "a"])
    base = linha_base_majoritaria(y_tr, y_te)
    assert base["classe_prevista"] == "a"
    assert abs(base["acuracia"] - 0.25) < 1e-9
    pc = base["por_classe"].set_index("classe")
    assert pc.loc["a", "revocacao"] == 1 and pc.loc["b", "revocacao"] == 0
    assert base["matriz"].loc["real b", "prev a"] == 3


def teste_classes_nos_dados_reais():
    for nome in DATASETS:
        _, y = obter_dados(nome)
        _, _, y_tr, y_te = carregar_split(nome)
        t = distribuicao_classes(y, y_tr, y_te)
        for recorte in ["total", "treino", "teste"]:
            assert abs(t[f"pct_{recorte}"].sum() - 100) < 1e-9, (nome, recorte)
        assert (t["n_treino"] + t["n_teste"] == t["n_total"]).all(), nome
        assert t["dif_treino_teste_pp"].abs().max() < 0.1, f"{nome}: divisão não parece estratificada"
        base = linha_base_majoritaria(y_tr, y_te)
        assert abs(base["acuracia"] - (y_te == base["classe_prevista"]).mean()) < 1e-12, nome
        outras = base["por_classe"][base["por_classe"]["classe"] != base["classe_prevista"]]
        assert (outras["revocacao"] == 0).all(), nome


def teste_csv_da_2_2():
    arquivos = [PASTA_SAIDAS / "eda_desbalanceamento.csv"]
    arquivos += [PASTA_SAIDAS / f"eda_{n}_{s}.csv" for n in DATASETS for s in ("classes", "linha_base_metricas")]
    for arquivo in arquivos:
        assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
        cabecalho = arquivo.read_text(encoding="utf-8-sig").splitlines()[0]
        assert ";" in cabecalho and "," not in cabecalho, f"{arquivo.name}: separador não é ';'"


# ---------------------------------------------------------------- 2.3
def teste_descritivas_calculo_a_mao():
    d = descritivas(pd.DataFrame({"x": [1, 2, 3, 4, 100]})).iloc[0]
    assert d["n"] == 5 and d["media"] == 22 and d["mediana"] == 3
    assert d["q1"] == 2 and d["q3"] == 4 and d["minimo"] == 1 and d["maximo"] == 100
    variancia = sum((v - 22) ** 2 for v in [1, 2, 3, 4, 100]) / 4          # ddof = 1
    assert abs(d["variancia"] - variancia) < 1e-9
    assert abs(d["desvio_padrao"] ** 2 - d["variancia"]) < 1e-9
    assert d["fora_1_5_iqr"] == 1                                         # limites [-1, 7]: só o 100
    assert d["pct_zeros"] == 0 and d["assimetria"] > 0


def teste_eta_quadrado_casos_limite():
    y = pd.Series(["a", "a", "b", "b"])
    assert abs(eta_quadrado(pd.Series([1, 1, 5, 5]), y) - 1) < 1e-12        # classe determina o valor
    assert abs(eta_quadrado(pd.Series([1, 5, 1, 5]), y) - 0) < 1e-12        # mesmas médias
    assert eta_quadrado(pd.Series([3, 3, 3, 3]), y) == 0                    # variável constante
    # x = [0, 2, 2, 4]: média 2; médias por classe 1 e 3 -> entre = 2·1 + 2·1 = 4; total = 4+0+0+4 = 8
    assert abs(eta_quadrado(pd.Series([0, 2, 2, 4]), y) - 0.5) < 1e-12


def teste_ordem_de_grandeza():
    assert ordem_de_grandeza(pd.Series([0, 50, 100])) == 1                  # desvio 50
    assert ordem_de_grandeza(pd.Series([0.0, 0.5])) == -1                   # desvio ~0,35
    assert ordem_de_grandeza(pd.Series([7, 7, 7])) is None


def teste_selecionar_caracteristicas():
    sep = pd.DataFrame({"variavel": list("abcdefg"),
                        "eta2": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
                        "ordem_grandeza": [1, 1, 1, 1, 1, 0, 1]})
    # padrão do projeto: só η², mesmo com todas na mesma escala
    assert selecionar_caracteristicas(sep, k=5) == ["a", "b", "c", "d", "e"]
    # regra opcional: as 5 primeiras têm a mesma escala -> a 5ª ('e') dá lugar à melhor de outra escala ('f')
    assert selecionar_caracteristicas(sep, k=5, trocar_por_escala=True) == ["a", "b", "c", "d", "f"]
    sep.loc[1, "ordem_grandeza"] = 2                                       # escalas já variadas
    assert selecionar_caracteristicas(sep, k=5, trocar_por_escala=True) == ["a", "b", "c", "d", "e"]
    assert selecionar_caracteristicas(sep.sample(frac=1, random_state=0), k=5) == ["a", "b", "c", "d", "e"]


def teste_proporcoes_e_comparacao_por_classe():
    X = pd.DataFrame({"b": [1, 0, 1, 1], "v": [10.0, 20.0, 30.0, 50.0]})
    y = pd.Series(["s", "s", "n", "n"])
    p = proporcoes_binarias(X[["b"]], y).iloc[0]
    assert p["pct_treino"] == 75 and p["pct_classe_s"] == 50 and p["pct_classe_n"] == 100
    c = comparacao_por_classe(X[["v"]], y).set_index("classe")
    assert c.loc["s", "media"] == 15 and c.loc["n", "media"] == 40 and c.loc["n", "n"] == 2


def teste_2_3_usa_so_treino_e_e_coerente():
    for nome in DATASETS:
        X_tr, _, y_tr, _ = carregar_split(nome)
        desc = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_descritivas.csv", sep=";", decimal=",", encoding="utf-8-sig")
        assert (desc["n"] == len(X_tr)).all(), f"{nome}: descritivas não foram calculadas só no treino"
        assert (desc["minimo"] <= desc["q1"]).all() and (desc["q1"] <= desc["mediana"]).all()
        assert (desc["mediana"] <= desc["q3"]).all() and (desc["q3"] <= desc["maximo"]).all()
        por_classe = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_selecionadas_por_classe.csv",
                                 sep=";", decimal=",", encoding="utf-8-sig")
        assert por_classe["variavel"].nunique() == 5, nome
        for v, g in por_classe.groupby("variavel"):
            assert g["n"].sum() == len(y_tr), (nome, v)
            media_ponderada = (g["media"] * g["n"]).sum() / g["n"].sum()
            assert abs(media_ponderada - X_tr[v].mean()) < 1e-6, (nome, v)
        sep = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_separacao.csv", sep=";", decimal=",", encoding="utf-8-sig")
        assert sep["selecionada"].sum() == 5 and set(sep.loc[sep["selecionada"], "variavel"]) == set(por_classe["variavel"])
        top5 = set(sep.sort_values("eta2", ascending=False)["variavel"][:5])
        assert set(por_classe["variavel"]) == top5, f"{nome}: seleção não é a das 5 maiores η²"
        assert sep["eta2"].between(0, 1).all(), nome


def teste_csv_da_2_3():
    for n in DATASETS:
        for s in ("descritivas", "binarias", "separacao", "selecionadas_por_classe"):
            arquivo = PASTA_SAIDAS / f"eda_{n}_{s}.csv"
            assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
            cabecalho = arquivo.read_text(encoding="utf-8-sig").splitlines()[0]
            assert ";" in cabecalho and "," not in cabecalho, f"{arquivo.name}: separador não é ';'"


# ---------------------------------------------------------------- 2.4
def teste_cramer_v_casos_limite_e_a_mao():
    y = pd.Series(["s", "s", "n", "n"])
    assert abs(cramer_v(pd.Series(["a", "a", "b", "b"]), y) - 1) < 1e-12      # categoria determina a classe
    assert abs(cramer_v(pd.Series(["a", "b", "a", "b"]), y) - 0) < 1e-12      # mesmas proporções
    assert cramer_v(pd.Series(["a", "a", "a", "a"]), y) == 0                   # uma só categoria
    # tabela a:(s=2, n=1), b:(s=0, n=1): χ² = 2·0,25/1,5 + 2·0,25/0,5 = 4/3 -> V = √(4/3 / 4) = √(1/3)
    assert abs(cramer_v(pd.Series(["a", "a", "a", "b"]), y) - (1 / 3) ** 0.5) < 1e-12


def teste_cramer_v_binaria_igual_raiz_de_eta2():
    """Para duas variáveis binárias, V² = φ² = η²: liga a 2.4 à 2.3."""
    x = pd.Series([1, 1, 0, 0, 1, 0, 1, 1, 0, 0])
    y = pd.Series([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
    assert abs(cramer_v(x, y) ** 2 - eta_quadrado(x, y)) < 1e-12


def teste_evidencia_ordem():
    col = pd.Series(["b", "a", "c", "a", "c", "b"])
    ref = pd.Series([2.0, 1.0, 3.0, 1.2, 3.1, 2.2])
    e = evidencia_ordem(col, ref, ["a", "b", "c"])
    assert e["medianas_crescentes"] and e["veredito"] == "sustentada pelos dados" and e["spearman"] > 0.9
    e = evidencia_ordem(col, ref, ["a", "c", "b"])                            # inversão b/c
    assert not e["medianas_crescentes"] and e["veredito"].startswith("não comprovada")
    assert e["ordem_pelas_medianas"] == "a < b < c"
    ordem_linhas = [5, 2, 0, 4, 1, 3]                                          # embaralhar as linhas
    e2 = evidencia_ordem(col[ordem_linhas], ref[ordem_linhas], ["a", "b", "c"])
    assert e2["medianas_crescentes"] and abs(e2["spearman"] - evidencia_ordem(col, ref, ["a", "b", "c"])["spearman"]) < 1e-12
    try:
        evidencia_ordem(col, ref, ["a", "b"])                                  # 'c' fora da ordem
        assert False, "deveria recusar categoria fora da ordem proposta"
    except ValueError:
        pass


def teste_frequencias_e_classes_por_categoria():
    X = pd.DataFrame({"c": ["x"] * 199 + ["y"]})                              # y = 0,5% -> rara
    f = frequencias_categorias(X).set_index("categoria")
    assert abs(f["pct"].sum() - 100) < 1e-9 and f.loc["y", "rara"] and not f.loc["x", "rara"]
    y = pd.Series(["s"] * 100 + ["n"] * 100)
    p = classes_por_categoria(X, y).set_index("categoria")
    assert p.loc["y", "n"] == 1 and p.loc["y", "pct_classe_n"] == 100
    pct = [c for c in p.columns if c.startswith("pct_classe_")]
    assert (p[pct].sum(axis=1).sub(100).abs() < 1e-9).all()


def teste_2_4_dados_reais():
    codif = pd.read_csv(PASTA_SAIDAS / "eda_codificacao_sugerida.csv", sep=";", decimal=",", encoding="utf-8-sig")
    for nome in DATASETS:
        X_tr, _, _, _ = carregar_split(nome)
        freq = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_categorias_frequencia.csv",
                           sep=";", decimal=",", encoding="utf-8-sig")
        for v, g in freq.groupby("variavel"):
            assert g["n"].sum() == len(X_tr), f"{nome}.{v}: contagens não somam o treino"
        tipos = {c: tipo_estatistico(X_tr[c]) for c in X_tr.columns}
        esperadas = {c for c, t in tipos.items() if t in ("binária", "categórica")} | set(CODIGOS_ORDINAIS[nome])
        tab = codif[codif["dataset"] == nome]
        assert set(tab["variavel"]) == esperadas, nome
        assert tab["cramer_v"].between(0, 1).all(), nome
        for c in CODIGOS_ORDINAIS[nome]:
            codigos = sorted(X_tr[c].unique())
            assert codigos == list(range(codigos[0], codigos[-1] + 1)), f"{nome}.{c}: códigos com buracos"
        one_hot = tab["codificacao"].str.startswith("one-hot")
        assert (tab.loc[one_hot, "colunas_geradas"] == tab.loc[one_hot, "n_categorias"]).all(), nome
        assert (tab.loc[~one_hot, "colunas_geradas"] == 1).all(), nome


def teste_csv_da_2_4():
    arquivos = [PASTA_SAIDAS / "eda_codificacao_sugerida.csv", PASTA_SAIDAS / "eda_food_delivery_evidencia_ordem.csv"]
    arquivos += [PASTA_SAIDAS / f"eda_{n}_{s}.csv" for n in DATASETS
                 for s in ("categorias_frequencia", "categorias_por_classe")]
    for arquivo in arquivos:
        assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
        cabecalho = arquivo.read_text(encoding="utf-8-sig").splitlines()[0]
        assert ";" in cabecalho and "," not in cabecalho, f"{arquivo.name}: separador não é ';'"


# ---------------------------------------------------------------- 2.5
def teste_duplicatas_tabela_pequena():
    X = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [0, 0, 5, 5, 7]})
    y = pd.Series([0, 0, 0, 1, 1])
    # linhas 0 e 1: X e y iguais; linhas 2 e 3: X igual, y diferente
    d = resumo_duplicatas(X, y)
    assert d["repetidas_x_y"] == 1 and d["repetidas_x"] == 2
    assert d["perfis_conflitantes"] == 1 and d["linhas_em_perfis_conflitantes"] == 2
    X_te = pd.DataFrame({"a": [1, 2, 9], "b": [0, 5, 9]})
    y_te = pd.Series([1, 1, 0])
    e = duplicatas_entre(X, y, X_te, y_te)
    assert e["teste_com_x_no_treino"] == 2 and e["teste_com_x_y_no_treino"] == 1   # (2,5,1) existe no treino
    assert abs(e["pct_teste_com_x_no_treino"] - 200 / 3) < 1e-9
    p = perfis_repetidos(X, y, n=1).iloc[0]
    assert p["repeticoes"] == 2


def teste_testar_relacoes_e_casas_decimais():
    assert casas_decimais(pd.Series([1.5, 2.25])) == 2 and casas_decimais(pd.Series([3.0, 4.0])) == 0
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.5, 0.25, 1.0]})
    X["soma"] = (X["a"] + X["b"]).round(2)
    X["ruido"] = X["a"] + X["b"] + pd.Series([0.0, 0.3, 0.0])
    r = testar_relacoes(X, {"soma": ("a + b", lambda d: d.a + d.b),
                            "ruido": ("a + b", lambda d: d.a + d.b)}).set_index("coluna")
    assert r.loc["soma", "exata"] and not r.loc["ruido", "exata"]
    X["div"] = [1.0, 0.0, 2.0]
    r = testar_relacoes(X, {"div": ("a / (b * 0)", lambda d: d.a / (d.b * 0))})  # tudo infinito
    assert r.loc[0, "linhas_validas"] == 0 or not r.loc[0, "exata"]


def teste_correlacoes_fortes_sem_repeticao():
    m = pd.DataFrame([[1, 0.95, -0.92], [0.95, 1, 0.1], [-0.92, 0.1, 1]],
                     index=list("abc"), columns=list("abc"), dtype=float)
    f = correlacoes_fortes(m, limite=0.9)
    assert len(f) == 2                                                        # (a,b) e (a,c); sem diagonal e sem (b,a)
    assert list(f["r"]) == [0.95, -0.92]                                      # ordem por |r|
    assert correlacoes_fortes(m, limite=0.99).empty


def teste_quase_constantes_e_texto_com_classe():
    X = pd.DataFrame({"q": [1] * 96 + [0] * 4, "m": [1] * 50 + [0] * 50})
    t = quase_constantes(X).set_index("variavel")
    assert t.loc["q", "quase_constante"] and not t.loc["m", "quase_constante"]
    textos = pd.Series(["cliente 'Satisfied-4Star' ok", "sem rótulo aqui"])
    assert texto_contem_classe(textos, pd.Series(["Satisfied-4Star", "Neutral-Tolerant-3Star"])).tolist() == [True, False]


def teste_2_5_dados_reais():
    for nome in DATASETS:
        X_tr, _, _, _ = carregar_split(nome)
        dup = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_duplicatas.csv", sep=";", decimal=",",
                          encoding="utf-8-sig").set_index("conjunto")
        assert dup.loc["treino", "repetidas_x_y"] <= dup.loc["total", "repetidas_x_y"]
        assert (dup["repetidas_x_y"] <= dup["repetidas_x"]).all()
        assert dup.loc["total", "teste_com_x_no_treino"] <= dup.loc["teste", "linhas"]
        assert dup.loc["total", "teste_com_x_y_no_treino"] <= dup.loc["total", "teste_com_x_no_treino"]
        for metodo in ("pearson", "spearman"):
            m = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_correlacao_{metodo}.csv", sep=";", decimal=",",
                            encoding="utf-8-sig").set_index("variavel")
            assert (m.values.diagonal() - 1 < 1e-9).all() and ((m - m.T).abs().max().max() < 1e-9), (nome, metodo)
            assert (m.abs() <= 1 + 1e-9).all().all()
            m2 = matriz_correlacao(X_tr, metodo)                                 # recalculado só com o treino
            assert (m2 - m).abs().max().max() < 1e-6, f"{nome}: correlação não é a do treino"
        qc = pd.read_csv(PASTA_SAIDAS / f"eda_{nome}_quase_constantes.csv", sep=";", decimal=",",
                         encoding="utf-8-sig")
        assert set(qc["variavel"]) == set(X_tr.columns)
    probs = pd.read_csv(PASTA_SAIDAS / "eda_qualidade_problemas.csv", sep=";", encoding="utf-8-sig")
    assert set(probs["dataset"]) == set(DATASETS)
    for nome in DATASETS:
        tipos = set(probs.loc[probs["dataset"] == nome, "tipo"])
        assert {"ausentes", "duplicatas", "correlação", "vazamento"} <= tipos, (nome, tipos)


def teste_csv_da_2_5():
    arquivos = [PASTA_SAIDAS / "eda_qualidade_problemas.csv"]
    arquivos += [PASTA_SAIDAS / f"eda_{n}_{s}.csv" for n in DATASETS for s in
                 ("duplicatas", "correlacao_pearson", "correlacao_spearman", "correlacoes_fortes", "quase_constantes")]
    arquivos += [PASTA_SAIDAS / f"eda_food_delivery_{s}.csv" for s in ("relacoes_exatas", "canal_zeros", "vazamento")]
    arquivos += [PASTA_SAIDAS / "eda_diabetes_cdc_perfis_repetidos.csv"]
    for arquivo in arquivos:
        assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
        cabecalho = arquivo.read_text(encoding="utf-8-sig").splitlines()[0]
        assert ";" in cabecalho and "," not in cabecalho, f"{arquivo.name}: separador não é ';'"


# ---------------------------------------------------------------- 2.6
def _paineis_reais():
    paineis = {}
    for nome in DATASETS:
        X, _, y, _ = carregar_split(nome)
        num = [c for c in X.columns if tipo_estatistico(X[c]).startswith("numérica")]
        sep = pd.DataFrame({"variavel": num, "eta2": [eta_quadrado(X[c], y) for c in num],
                            "ordem_grandeza": [ordem_de_grandeza(X[c]) for c in num]})
        paineis[nome] = (X, y, selecionar_caracteristicas(sep), dict(zip(sep["variavel"], sep["eta2"])))
    return paineis


def teste_figura_classes_desenha_as_porcentagens():
    ys = {n: carregar_split(n)[2] for n in DATASETS}
    fig = figura_classes(ys)
    assert len(fig.axes) == 2
    for ax, (nome, y) in zip(fig.axes, ys.items()):
        pct = distribuicao_classes(y, y, y).set_index("classe")["pct_total"]
        larguras = [p.get_width() for p in ax.patches]
        esperado = [pct[c] for c in ORDEM_CLASSES[nome]]
        assert max(abs(a - b) for a, b in zip(larguras, esperado)) < 1e-9, nome
    plt.close(fig)


def teste_figura_por_classe_usa_selecao_e_porcentagens():
    paineis = _paineis_reais()
    fig = figura_por_classe(paineis)
    eixos = [ax for sub in fig.subfigs for ax in sub.axes]
    assert len(eixos) == 10
    for i, (nome, (X, y, variaveis, _)) in enumerate(paineis.items()):
        titulos = [ax.get_title(loc="left").split("\nη²")[0].replace("_\n", "_") for ax in eixos[5 * i: 5 * i + 5]]
        assert titulos == variaveis, (nome, titulos)
        for ax, v in zip(eixos[5 * i: 5 * i + 5], variaveis):
            if v in CODIGOS_ORDINAIS[nome]:                                    # barras = % da classe 1 por nível
                pct = classes_por_categoria(X[[v]], y).set_index("categoria")["pct_classe_1"]
                alturas = [p.get_height() for p in ax.patches]
                esperado = [pct[n] for n in sorted(pct.index, key=int)]
                assert max(abs(a - b) for a, b in zip(alturas, esperado)) < 1e-9, (nome, v)
            else:                                                             # boxplot com todo o treino
                assert sum(len(g) for g in dados_por_classe(X, y, v, nome)) == len(X), (nome, v)
    plt.close(fig)


def teste_figura_correlacao_escala_simetrica():
    X, _, _, _ = carregar_split("food_delivery")
    m = matriz_correlacao(X, "pearson")
    fig = figura_correlacao(m, "teste")
    img = fig.axes[0].images[0]
    assert img.norm.vmin == -1 and img.norm.vmax == 1
    assert np.allclose(img.get_array(), m.to_numpy())
    plt.close(fig)


def teste_arquivos_das_figuras():
    nomes_svg = ["eda_classes", "eda_por_classe", "eda_diabetes_cdc_correlacao", "eda_food_delivery_correlacao",
                 "eda_diabetes_cdc_binarias", "eda_food_delivery_categorias"]
    for nome in nomes_svg:
        arquivo = PASTA_SAIDAS / f"{nome}.svg"
        assert arquivo.is_file(), f"{arquivo.name} não existe: rode etapa2_eda.py antes"
        assert ET.parse(arquivo).getroot().tag.endswith("svg"), arquivo.name
    for nome in ["eda_classes", "eda_por_classe"]:                            # as do relatório: PDF de mesmo nome
        pdf = PASTA_FIGURAS_RELATORIO / f"{nome}.pdf"
        assert pdf.is_file() and pdf.read_bytes()[:4] == b"%PDF", pdf.name
        assert (PASTA_SAIDAS / f"{nome}.svg").is_file()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    testes = [f for n, f in dict(globals()).items() if n.startswith("teste_")]
    for teste in testes:
        teste()
        print(f"ok  {teste.__name__}")
    print(f"\n{len(testes)} testes passaram")
