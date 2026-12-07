# Projeto 3: visão computacional com redes neurais (MNIST)

Classificação dos dígitos manuscritos do MNIST com PyTorch: uma rede totalmente conectada (**MLP** com
saída softmax, com profundidade e largura escolhidas numa grade) e uma **CNN** pequena no estilo LeNet,
comparadas em desempenho, número de parâmetros e tempo de treino.
O enunciado está em `docs/03-projeto-visao-simples.pdf` e o relatório em `relatorio/relatorio.tex`.

## Protocolo comum

- Validação estratificada de 10 000 imagens separada do treino (semente 42), salva em
  `saidas/divisao_treino_validacao.npz` e usada pelas duas redes; o teste (10 000) só avalia os modelos finais.
- Normalização com a média e o desvio dos pixels calculados só na parte de treino (50 000 imagens).
- Treino igual para as duas redes: entropia cruzada, SGD puro (taxa 0,1), lotes de 128, 20 épocas;
  o modelo final fica com os pesos da época de menor perda de validação.
- Métricas: acurácia, precisão, revocação e F1 em média macro e matriz de confusão.

## Como reproduzir

Testado com Python 3.14 no Windows, só com CPU. Na raiz do repositório:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; no Linux/macOS: source .venv/bin/activate
python -m pip install -r Projeto3/requirements.txt
```

No Windows, o `torch` do PyPI já é a versão para CPU. No Linux, para evitar baixar a versão com CUDA, use
`python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`
antes do comando acima.

Depois, na ordem (cada etapa usa os resultados das anteriores):

| Comando | O que faz | Tempo aprox. |
|---|---|---|
| `python Projeto3/etapa1_preparacao.py` | Baixa o MNIST para `Projeto3/data/` (só na primeira vez), separa a validação, calcula a normalização, contagem por classe e exemplos | 20 s |
| `python Projeto3/etapa2_mlp.py` | MLP: grade de 9 arquiteturas (1 a 3 camadas × 128, 256, 512 neurônios), curvas de perda, matriz de confusão e pares mais confundidos | 3 min |
| `python Projeto3/etapa3_cnn.py` | CNN (LeNet): treino, curva de perda, métricas e matriz de confusão | 2 min |
| `python Projeto3/etapa4_comparacao.py` | Compara MLP e CNN: desempenho, parâmetros, operações por imagem, tempo, teste de McNemar e figuras | 10 s |

Testes (rode depois das etapas, pois alguns conferem os arquivos gerados):

```bash
python Projeto3/teste_etapa1_preparacao.py
python Projeto3/teste_etapa2_mlp.py
python Projeto3/teste_etapa3_cnn.py
python Projeto3/teste_etapa4_comparacao.py
```

Com semente fixa, as métricas saem iguais às do relatório; só os tempos de treino variam um pouco.

## Saídas (`saidas/`)

CSVs com `;` como separador e `,` como decimal; figuras em SVG.

| Prefixo | Conteúdo |
|---|---|
| `dados_` | Contagem por classe, média e desvio da normalização, `dados_exemplos.svg` |
| `mlp_` | Busca (9 arquiteturas), curvas de perda, métricas, pares mais confundidos, `mlp_perdas.svg`, `mlp_matriz_confusao.svg` |
| `cnn_` | Curva de perda, métricas, pares mais confundidos, `cnn_perdas.svg`, `cnn_matriz_confusao.svg` |
| `comparacao_` | Tabela MLP × CNN, teste de McNemar, `comparacao_perdas.svg`, `comparacao_matrizes.svg`, `comparacao_erros.svg` |

Os arquivos `*_resultados.joblib` guardam os pesos da época escolhida, o tempo de treino e as previsões do
teste de cada rede. Os dados do MNIST (`data/`) não vão para o git: são baixados pela etapa 1.
