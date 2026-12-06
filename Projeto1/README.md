# Projeto 1: classificação com métodos tradicionais

SVM (linear e gaussiano), regressão logística e k vizinhos mais próximos (kNN), com
scikit-learn, em dois conjuntos de dados. O enunciado está em `docs/01-projeto.pdf`.

## Dados

Os dois arquivos já estão nesta pasta; não é preciso baixar nada.

| Arquivo | Conjunto | Alvo |
|---|---|---|
| `dataset_diabetes` | CDC Diabetes Health Indicators, [OpenML 46841](https://www.openml.org/d/46841) (formato ARFF) | `Diabetes_binary` (2 classes) |
| `dataset_food_delivery.csv` | Global Food Delivery & Restaurant Market 2026, [Kaggle](https://www.kaggle.com/datasets/luthfimuthathohirin/global-food-delivery-restaurant-market-2026) | `customer_satisfaction_tier` (4 classes) |

## Como reproduzir

Testado com Python 3.14 no Windows. Na raiz do repositório:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; no Linux/macOS: source .venv/bin/activate
python -m pip install -r Projeto1/requirements.txt
```

Depois, na ordem:

| Comando | O que faz | Tempo aprox. |
|---|---|---|
| `python Projeto1/etapa1_dados.py` | Lê os dados e salva a divisão treino/teste (80/20, estratificada, semente 42) em `saidas/*_split.npz` | 5 s |
| `python Projeto1/etapa2_eda.py` | Análise exploratória: tabelas `saidas/eda_*.csv` e figuras `saidas/eda_*.svg` | 20 s |
| `python Projeto1/projeto1.py --refazer` | Escolhe hiperparâmetros com `GridSearchCV` (5 folds, F1 macro), treina e avalia os 4 métodos, testa a significância e gera as figuras | 4 min |
| `python Projeto1/teste_etapa1_xy.py` | Testes da etapa 1 (4 testes) | 5 s |
| `python Projeto1/teste_etapa2_eda.py` | Testes da análise exploratória (32 testes) | 20 s |

Sem `--refazer`, o `projeto1.py` reaproveita os modelos salvos em `saidas/*_resultados.joblib`
e só refaz tabelas e figuras.

A divisão treino/teste já está salva no repositório e todas as etapas a reutilizam, então os
resultados saem iguais aos do relatório (só os tempos de execução variam).

## Saídas (`saidas/`)

- `<conjunto>_metricas.csv`: acurácia, precisão, revocação, F1 (macro), revocação da classe rara,
  no teste e no treino, e os hiperparâmetros escolhidos.
- `<conjunto>_significancia.csv`: melhor método contra os demais (bootstrap da diferença de F1 e
  teste de McNemar).
- `<conjunto>_matrizes_confusao.svg`, `<conjunto>_fronteiras.svg`, `painel_comparacao.svg`: figuras
  do relatório.
- `eda_*.csv` e `eda_*.svg`: análise exploratória.

Os CSVs usam `;` como separador e `,` como decimal.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `etapa1_dados.py` | Leitura dos dados, colunas descartadas, divisão treino/teste (`carregar_split`) |
| `etapa1_carregar_xy.py` | Versão didática da separação entre atributos (X) e alvo (y) |
| `etapa2_eda.py` | Análise exploratória |
| `projeto1.py` | Modelos, métricas, significância e regiões de fronteira |
| `graficos.py` | Figuras dos modelos em SVG |
| `teste_*.py` | Testes |
