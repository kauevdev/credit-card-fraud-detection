# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning para identificar transações fraudulentas de cartão de crédito com dados reais, do tratamento dos dados à explicação das decisões do modelo.

📓 Notebook: [`deteccao_fraude_cartao.ipynb`](deteccao_fraude_cartao.ipynb)

## O problema

A base tem 284.807 transações feitas por cartões europeus em dois dias de setembro de 2013. Só **492 são fraudes (0,17%)**.

Com esse desbalanceamento, a **acurácia engana**: um modelo que responde "não é fraude" para tudo acerta 99,83% das vezes e não detecta nenhuma fraude. Por isso, a avaliação foca na classe de fraude:

- **Recall:** de todas as fraudes reais, quantas o modelo encontrou.
- **Precision:** de tudo que o modelo marcou como fraude, quanto era mesmo fraude.
- **F1:** equilíbrio entre as duas.
- **Curva Precision-Recall / Average Precision:** desempenho em todos os limiares de decisão. É mais informativa que a curva ROC em bases desbalanceadas.

A base é lida diretamente do link público com `pd.read_csv`; o CSV não está no repositório porque passa do limite de 100 MB do GitHub.

## Preparação dos dados

1. **Exploração:** sem valores ausentes; proporção das classes com `value_counts(normalize=True)`.
2. **`Amount`:** forte assimetria à direita (média 88,35 e mediana 22,00), então apliquei `np.log1p` e criei `Amount_log`.
3. **Divisão treino/teste (80/20)** com `stratify=y`, mantendo 0,17% de fraudes nos dois conjuntos.
4. **Padronização** de `Time` e `Amount_log` com `StandardScaler`, com `fit` só no treino para evitar *data leakage*. (`V1`–`V28` já vêm de um PCA.)
5. **Balanceamento** (só no treino): Random Undersampling, Random Oversampling, SMOTE e `class_weight='balanced'`.

## Comparação dos modelos

Métricas da **classe de fraude** no conjunto de teste (98 fraudes em 56.962 transações), com limiar 0,5:

| Modelo | Precision | Recall | F1 | Fraudes perdidas | Alertas falsos |
|---|---|---|---|---|---|
| Regressão Logística (baseline) | 0,82 | 0,62 | 0,71 | 37 | 13 |
| Reg. Logística + Undersampling | 0,04 | 0,92 | 0,07 | 8 | 2.336 |
| Reg. Logística + Oversampling | 0,06 | 0,92 | 0,11 | 8 | 1.403 |
| Reg. Logística + SMOTE | 0,06 | 0,92 | 0,11 | 8 | 1.466 |
| Reg. Logística + `class_weight='balanced'` | 0,06 | 0,92 | 0,11 | 8 | 1.406 |
| **Random Forest** | **0,94** | **0,82** | **0,87** | 18 | 5 |
| Random Forest + `class_weight='balanced'` | 0,96 | 0,75 | 0,84 | 25 | 3 |
| XGBoost | 0,90 | 0,80 | 0,84 | 20 | 9 |

| Modelo | ROC AUC | Average Precision |
|---|---|---|
| **Random Forest** | 0,963 | **0,873** |
| Random Forest + `class_weight` | 0,953 | 0,854 |
| XGBoost | 0,960 | 0,834 |
| Regressão Logística | 0,957 | 0,739 |
| Reg. Logística + Undersampling | **0,976** | 0,627 |

O undersampling tem o **maior ROC AUC** e a **pior Average Precision**, o que mostra na prática por que a curva Precision-Recall é mais confiável que a ROC num problema desbalanceado.

**Principais conclusões**

- Todas as técnicas de balanceamento levaram o recall da Regressão Logística de 0,62 para 0,92, mas a precision caiu para cerca de 0,05: aproximadamente 20 alertas falsos para cada fraude real.
- O undersampling foi a pior técnica: treinar com apenas 788 linhas gerou 2.336 alertas falsos.
- `class_weight='balanced'` teve o mesmo efeito do oversampling na Regressão Logística, mas **piorou o recall da Random Forest** (0,82 → 0,75).
- Os modelos de árvores (Random Forest e XGBoost) conseguiram precision e recall altos ao mesmo tempo, sem balanceamento.

## Limiar de decisão

Baixar o limiar de 0,5 para **0,3** faz o modelo marcar mais transações como fraude:

| Modelo | Limiar | Precision | Recall | Fraudes perdidas | Alertas falsos |
|---|---|---|---|---|---|
| Random Forest | 0,5 | 0,94 | 0,82 | 18 | 5 |
| Random Forest | 0,4 | 0,93 | 0,86 | 14 | 6 |
| **Random Forest** | **0,3** | **0,86** | **0,88** | **12** | **14** |
| Regressão Logística | 0,5 | 0,82 | 0,62 | 37 | 13 |
| Regressão Logística | 0,3 | 0,74 | 0,67 | 32 | 23 |

**Limiar escolhido: 0,3 na Random Forest.** Em relação ao 0,5, detectou **6 fraudes a mais** (86 de 98) ao custo de **9 alertas falsos a mais** (14 em quase 57 mil transações), e o F1 se manteve (0,874 → 0,869). Numa operação antifraude, uma fraude que passa custa mais caro do que um alerta revisado por um analista. O limiar 0,4 tem o maior F1 (0,894), mas deixa passar 2 fraudes a mais.

No `GridSearchCV` (Regressão Logística em Pipeline, 5 folds, escolhendo pelo recall), os melhores parâmetros foram `C = 0.1` e `class_weight = 'balanced'`. No teste, detectou 90 das 98 fraudes, mas com **1.396 alertas falsos** (precision 0,06). A busca mostrou que o `class_weight` decide quase tudo e o `C` quase não muda o resultado. Pelo F1 ou pela Average Precision, venceriam as combinações sem peso. Escolher só pelo recall favorece um modelo que desconfia de tudo; o melhor é buscar por uma métrica de equilíbrio e depois ajustar o limiar.

## O que o SHAP mostrou

SHAP calculado no XGBoost, numa amostra com todas as fraudes do teste e 2.000 transações legítimas:

- **Variáveis de maior impacto:** V4, V14, V10, V7 e V12.
- **Direção:** valores **altos de V4** e **baixos de V14, V10, V7 e V12** empurram a previsão para fraude.
- **V14 é a mais consistente:** está no topo tanto do SHAP quanto da importância da Random Forest (que tem V17, V14 e V12 como as 3 primeiras).
- **Uma fraude explicada:** na transação do gráfico waterfall, o modelo deu probabilidade de 1,000 de fraude, puxada principalmente por V7, V14 e V4.
- **Limitação:** como V1–V28 vêm de um PCA, não dá para traduzir as variáveis em comportamentos de negócio. `Time` aparecer entre as 10 mais importantes também exige cuidado, porque mede só os segundos desde o início da coleta.

## O que mudei em relação à Expert

- **Tabela única de comparação**, montada a partir das previsões de cada modelo (sem copiar números à mão), e curvas ROC e Precision-Recall dos principais modelos no mesmo gráfico.
- **`class_weight='balanced'` também na Regressão Logística**, como alternativa ao reamostrar os dados.
- **Comparação do `class_weight` na Random Forest**, que mostrou que o peso piora o recall nesse modelo.
- **Tabela de limiares de 0,1 a 0,7**, mostrando o efeito do limiar em fraudes perdidas e alertas falsos, e não só o 0,3.
- **Random Forest no Pipeline com limiar ajustado**, uma das ideias para evoluir.
- **GridSearchCV com várias métricas registradas:** escolhe pelo recall, como pede o desafio, mas mostra precision, F1 e Average Precision de cada combinação para evidenciar o custo dessa escolha.
- **SHAP com gráfico waterfall de uma transação individual**, explicando por que aquela fraude foi marcada.
- - **Uso de IA como apoio:** desenvolvi o notebook seguindo as aulas e usei o Claude (IA da Anthropic) para revisar o código, completar as etapas finais e ajudar na redação das interpretações. Executei tudo com a base real, validei cada resultado e as decisões do modelo (métricas, limiar e modelo final) estão justificadas no notebook.

## Como executar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/).
2. Execute todas as células (*Ambiente de execução → Executar tudo*). A primeira instala `imbalanced-learn`, `xgboost` e `shap`.
3. Tempo total aproximado: 10 a 15 minutos (a maior parte é o treino das Random Forests e o GridSearchCV).

## Tecnologias

Python · pandas · NumPy · Matplotlib · scikit-learn · imbalanced-learn · XGBoost · SHAP
