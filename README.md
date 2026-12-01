# Previsao de inadimplencia de credito

Projeto de aprendizado para portfolio: explorar dados tabulares, construir
modelos de Machine Learning e comparar com uma rede neural de Deep Learning.
Ate agora o projeto carrega e apresenta os dados e separa treino e teste;
nenhum modelo foi treinado ainda.

## Status

| Etapa | Situacao |
|---|---|
| Download e apresentacao dos dados (`explore_data.py`) | Pronto; testes de validacao dos dados |
| Separacao treino/teste estratificada (`split_data.py`) | Pronto, com testes |
| Exploracao do treino e pipelines com scikit-learn | Proximo passo |
| Baseline, regressao logistica e random forest | Nao iniciado |
| Avaliacao (precision, recall, PR-AUC, ROC-AUC) | Nao iniciado |
| Rede neural e comparacao final | Nao iniciado |

Ainda nao ha resultados nem metricas de modelo para mostrar. Elas entram
aqui quando a avaliacao no conjunto de teste for feita.
## Problema

Prever se um cliente ficara inadimplente no proximo mes usando informacoes
disponiveis sobre credito, pagamentos e faturas anteriores.

- Dataset: [Default of Credit Card Clients, UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
- Fonte: Yeh, I. (2009), DOI: https://doi.org/10.24432/C55S3H.
- Licenca indicada pela UCI: CC BY 4.0.
- 30.000 clientes de Taiwan, com dados de 2005.
- 23 variaveis de entrada; `ID` e um identificador, nao uma feature.
- Alvo: `default payment next month` (1 = inadimplente, 0 = nao inadimplente).

Os dados sao historicos e de uma populacao especifica. Este projeto e
educacional, nao uma ferramenta para tomar decisoes reais de credito.

## Executar no Windows (PowerShell)

Requer Python 3.13. Na pasta do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\explore_data.py
.\.venv\Scripts\python.exe src\split_data.py
```

O primeiro uso baixa o arquivo publico da UCI para `data\raw`.
`split_data.py` separa 80% para treino e 20% para teste, com estratificacao
pelo alvo e semente fixa (`42`), e salva `train.csv` e `test.csv` em
`data\processed`.

Para rodar os testes automatizados:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Os testes com dados sinteticos rodam sempre. Os marcados com `real_data`
usam o dataset baixado e sao pulados se ele ainda nao existir.
Os proximos usos reutilizam o arquivo local. Os dados e o ambiente virtual
nao devem ser enviados ao GitHub.

## Percurso de aprendizado

1. Entender o alvo, as colunas e o desequilibrio entre as classes.
2. Separar treino e teste com estratificacao antes de ajustar transformacoes.
3. Explorar o conjunto de treino e construir pipelines com scikit-learn.
4. Comparar um baseline simples, regressao logistica e random forest.
5. Avaliar precision, recall, PR-AUC, ROC-AUC e matriz de confusao.
6. Adicionar uma rede neural e comparar sob a mesma separacao de dados.

O conjunto de teste deve ficar reservado para a avaliacao final. Ajustes
de modelos e de limiar devem usar apenas treino e validacao.

## Primeira atividade

Execute o script e responda:

1. O que o modelo tentara prever?
2. Por que remover `ID` das entradas?
3. Se sempre prevermos a classe mais comum, qual sera a acuracia?
4. Por que essa acuracia, sozinha, pode ser enganosa?

Antes de avancar para modelos, entenda essas respostas e consulte a
documentacao das variaveis na pagina da UCI.

## Autor

**Pedro Braga de Lima** · [GitHub](https://github.com/Blima-P) ·
[LinkedIn](https://www.linkedin.com/in/pedrobragadelima/) ·
[Portfolio](https://blima-p.github.io/Portfolio/)
