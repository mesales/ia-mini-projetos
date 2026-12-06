# Mini-projeto II: árvore de decisão, floresta aleatória e XGBoost

Usa a mesma divisão treino/teste, as mesmas métricas e a mesma validação cruzada (k = 5) do Projeto 1.

```bash
python Projeto1/etapa1_dados.py   # só se Projeto1/saidas/*_split.npz ainda não existir
python Projeto2/projeto2.py       # usa resultados salvos; acrescenta o XGBoost se faltar
python Projeto2/projeto2.py --refazer   # refaz todas as buscas
```

- `projeto2.py`: buscas (GridSearchCV na árvore, RandomizedSearchCV na floresta e no XGBoost), métricas
  de treino e teste, curva da floresta vs número de árvores, experimento de instabilidade da árvore,
  testes de significância (McNemar e bootstrap, os mesmos do Projeto 1) e tabelas do relatório.
- `graficos2.py`: gráficos novos em SVG puro (mesmo estilo do `Projeto1/graficos.py`).
- `saidas/`: métricas (CSV, separador `;`), figuras (SVG) e resultados (`.joblib`).
- `relatorio/`: `relatorio.tex` + `resultados.tex` (gerado pelo script) + `figuras/` (PDF das figuras).

Para atualizar as figuras do relatório depois de rodar o script: abrir o `.svg` de `saidas/` no navegador,
Ctrl+P → "Salvar como PDF" e substituir o arquivo de mesmo nome em `relatorio/figuras/`.
