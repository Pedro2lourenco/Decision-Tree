# Predicao de Medicamentos usando Arvore de Decisao

Este projeto consiste em um script de Machine Learning que utiliza um modelo de Classificacao baseado em Arvore de Decisao (Decision Tree) para prever qual medicamento e o mais adequado para um paciente, com base em suas caracteristicas fisicas e exames clinicos.

---

## Indice

* **Visao Geral**
* **Bibliotecas Utilizadas**
* **Sobre o Conjunto de Dados**
* **Fluxo do Projeto**
* **Resultados Gerados**
* **Como Executar**

---

## Visao Geral

O objetivo principal deste codigo e criar um classificador capaz de recomendar um medicamento especifico (Drug A, B, C, X ou Y) a partir de dados pre-existentes de pacientes. O algoritmo implementado e o `DecisionTreeClassifier` da biblioteca Scikit-Learn, utilizando o criterio de *entropia* para maximizar o ganho de informacao em cada divisao da arvore.

---

## Bibliotecas Utilizadas

Para rodar este projeto, e necessario ter o Python instalado juntamente com as seguintes bibliotecas:

* `numpy` - Suporte a operacoes matematicas.
* `pandas` - Manipulacao e analise de dados (DataFrames).
* `matplotlib` - Geracao de graficos e visualizacao de dados.
* `scikit-learn` - Ferramentas de Machine Learning para pre-processamento, criacao do modelo e metricas de avaliacao.

---

## Sobre o Conjunto de Dados

O dataset (`drug200.csv`) e importado diretamente de um repositorio em nuvem e contem dados medicos. As variaveis presentes incluem:

* **Age**: Idade do paciente (Numerica).
* **Sex**: Genero do paciente (Categorica: F/M).
* **BP**: Niveis de Pressao Arterial (Categorica: LOW, NORMAL, HIGH).
* **Cholesterol**: Niveis de Colesterol (Categorica: NORMAL, HIGH).
* **Na_to_K**: Razao entre Sodio e Potassio no sangue (Numerica).
* **Drug**: Medicamento receitado (Variavel Alvo/Target: drugA, drugB, drugC, drugX, drugY).

---

## Fluxo do Projeto

1. **Coleta de Dados:** Leitura do arquivo CSV via URL.
2. **Pre-processamento de Dados:** * Conversao das variaveis categoricas (`Sex`, `BP`, `Cholesterol`) em representacoes numericas utilizando dicionarios de mapeamento para adequacao ao modelo matematico.
   * Isolamento da variavel alvo (`y`) e das variaveis preditoras (`X`).
3. **Divisao de Treino e Teste:** Particionamento do conjunto de dados em base de treinamento (67%) e base de teste (33%) utilizando a funcao `train_test_split`.
4. **Treinamento do Modelo:** Instanciacao e treinamento da Arvore de Decisao, com limite de profundidade de 4 niveis (`max_depth=4`) para evitar *overfitting*.
5. **Avaliacao:** Realizacao de predicoes com a base de teste e calculo da acuracia do modelo.

---

## Resultados Gerados

Durante a execucao, o script apresenta as seguintes saidas:

1. **Grafico de Barras (Distribuicao):** Uma figura mostrando a quantidade de pacientes associados a cada classe de medicamento no dataset.
2. **Acuracia do Modelo:** A pontuacao de precisao (accuracy score) e impressa no terminal, indicando a taxa de acerto do modelo nos dados de teste.
3. **Diagrama da Arvore de Decisao:** Uma representacao visual do modelo treinado, mostrando as regras de decisao aplicadas em cada no, atributos utilizados, indices de entropia e classificacao final.

---

## Como Executar

1. Salve o codigo fornecido em um arquivo Python, por exemplo, `modelo_arvore.py`.
2. Certifique-se de que as dependencias estao instaladas:
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```
3. Execute o script no seu terminal ou ambiente de desenvolvimento preferido:
   ```bash
   python modelo_arvore.py
   ```