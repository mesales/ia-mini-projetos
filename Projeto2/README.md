# Projeto 2: árvore de decisão, floresta aleatória e XGBoost

Classificação dos mesmos dois conjuntos do Projeto 1, com a **mesma divisão treino/teste, a mesma
validação cruzada e as mesmas métricas**, para comparar diretamente os métodos dos dois projetos.
O enunciado está em `docs/02-projeto.pdf` e o relatório em `relatorio/relatorio.tex`.

## Dependência do Projeto 1

O Projeto 2 lê (sem alterar) a pasta `Projeto1/` deste repositório:

- os dados e a divisão treino/teste salva (`Projeto1/saidas/*_split.npz`, via `carregar_split`);
- as funções de métricas, subamostragem e significância de `Projeto1/projeto1.py`;
- os resultados do Projeto 1 (`Projeto1/saidas/*_resultados.joblib`), usados na comparação da etapa 5.

Protocolo comum: 5 folds estratificados sem embaralhar, só no treino, com F1 macro como critério, em uma
subamostra estratificada de até 8 000 linhas do treino; métricas de treino numa subamostra de 20 000 linhas
no CDC; teste sempre completo; sem pesos por classe.

## Como reproduzir

Testado com Python 3.14 no Windows. Na raiz do repositório:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; no Linux/macOS: source .venv/bin/activate
python -m pip install -r Projeto2/requirements.txt
```

Depois, na ordem (cada etapa usa os resultados das anteriores):

| Comando | O que faz | Tempo aprox. |
|---|---|---|
| `python Projeto2/etapa1_preparacao.py` | Confere divisão, folds e subamostras; grava `prep_folds.csv` | 10 s |
| `python Projeto2/etapa2_arvore.py` | Árvore de decisão: `GridSearchCV`, treino × teste, curva de profundidade, estrutura, instabilidade | 30 s |
| `python Projeto2/etapa3_floresta.py` | Floresta aleatória: `RandomizedSearchCV`, curva por número de árvores, instabilidade | 7 min (≈ 0,7 GB de memória) |
| `python Projeto2/etapa4_xgboost.py` | XGBoost: `RandomizedSearchCV`, curva por rodadas, comparação com a floresta | 6 min |
| `python Projeto2/etapa5_comparacao.py` | Compara os 3 métodos e os 7 dos dois projetos; matrizes de confusão, painel e significância | 10 s |

Testes (rode depois das etapas, pois alguns conferem os arquivos gerados):

```bash
python Projeto2/teste_etapa1_preparacao.py
python Projeto2/teste_etapa2_arvore.py
python Projeto2/teste_etapa3_floresta.py
python Projeto2/teste_etapa4_xgboost.py
python Projeto2/teste_etapa5_comparacao.py
```

Com semente fixa, as métricas saem iguais às do relatório; só os tempos de execução variam.

## Saídas (`saidas/`)

CSVs com `;` como separador e `,` como decimal; figuras em SVG.

| Prefixo | Conteúdo |
|---|---|
| `prep_` | Classes em cada fold de validação |
| `arvore_` | Busca, métricas, estrutura em texto, importâncias, instabilidade, `arvore_profundidade.svg` |
| `floresta_` | Busca, métricas, curva por número de árvores, importâncias, instabilidade, `floresta_n_arvores.svg` |
| `xgb_` | Busca, métricas, curva por rodadas, importâncias, `xgb_vs_floresta*.csv`, `xgb_n_rodadas.svg` |
| `p2_` | Métricas dos 3 métodos, os 7 métodos dos dois projetos, significância, `p2_matrizes_confusao.svg`, `p2_painel_comparacao.svg` |

Os arquivos `*_resultados.joblib` guardam hiperparâmetros, métricas e previsões do teste de cada método.
