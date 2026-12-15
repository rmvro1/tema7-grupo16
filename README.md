# Deteção de falhas em máquinas: regras vs. aprendizagem automática vs. sistema híbrido

**UC 04914, Introdução à Inteligência Artificial (ISCTE-IUL, 2026/27)**
**Tema 7: Automação Inteligente e Deteção de Falhas** · Grupo n.º 16 (João Gonçalves, Mariana Freire, Martim Silva, Rodrigo Rolo)

Este projeto desenvolve um sistema que avisa quando uma máquina de uma linha de produção simulada está prestes a avariar. O sistema é construído de três formas, que depois se comparam:

| Abordagem | Como decide | Conteúdo da UC |
|---|---|---|
| **Regras** | 8 regras SE–ENTÃO do técnico, e cada alarme indica a regra que o disparou | Sistemas baseados em conhecimento (CP2) |
| **ML** | Regressão Logística, Árvore de Decisão, Random Forest e SVM | Aprendizagem automática (CP4) |
| **Híbrido** | As regras críticas dão alarme direto e o Random Forest decide os restantes casos | Combinação das duas |

## Como reproduzir

```bash
pip install -r requirements.txt
python src/gerar_dados.py          # (re)gera data/dados_tema7.xlsx (semente fixa 42)
jupyter notebook notebooks         # correr os notebooks pela ordem 01 a 04
```

Os notebooks já estão entregues executados, por isso os resultados podem ser vistos diretamente no GitHub sem correr nada.

Os resultados (tabelas em `resultados/`, figuras em `figuras/`) são reproduzíveis: o gerador e os modelos usam sementes fixas.

## Estrutura

```
data/dados_tema7.xlsx           folhas Leituras_Sensores (4800 leituras) e Conhecimento_Dominio (8 regras)
src/gerar_dados.py              gerador do dataset sintético
src/features.py                 imputação causal + features físicas e temporais (só passado)
src/regras.py                   motor de regras (sistema baseado em conhecimento)
src/avaliacao.py                métricas por leitura, por falha (antecedência) e custo
src/modelos.py                  classificadores, grelhas de hiperparâmetros e escolha do limiar
figuras/                        figuras do relatório (01_..., 03_..., 04_...)
resultados/                     tabelas CSV com os resultados de cada notebook
relatorio/                      relatório final (Word e PDF)
notebooks/01_exploracao         passo 1: compreender os dados
notebooks/02_regras             passos 2-3: regras e motor de regras
notebooks/03_ml                 passo 4: classificadores, limiar, curvas PR/ROC, árvore
notebooks/04_hibrido_comparacao passos 5-8: híbrido, comparação, antecedência, custos, discussão
```

## Dados

**Origem.** O dataset foi **gerado pelo grupo** (`src/gerar_dados.py`) seguindo a especificação da ficha do docente para o Tema 7, que descreve 12 máquinas × 400 leituras horárias e as regras de geração de cada falha. O enunciado do Tema 7 admite esta opção: *"gerar dados sintéticos de sensores com regras de falha definidas pelo próprio grupo, documentando claramente essas regras"*. As regras de falha seguem o AI4I 2020 Predictive Maintenance Dataset (Matzka, 2020; UCI, 2020), com uma falha de rolamento (BRG) acrescentada.

| Falha | Regra de geração |
|---|---|
| TWF | desgaste ≥ vida útil da ferramenta (sorteada entre 200 e 240 min) |
| HDF | ΔT (processo − ar) < 8,6 K e rpm < 1380, com probabilidade 0,7 |
| PWF | potência < 3500 W ou > 9000 W, com probabilidade 0,35 |
| OSF | desgaste × binário > 11 000 / 12 000 / 13 000 min·Nm (qualidade L/M/H), com probabilidade 0,6 |
| BRG | índice latente de degradação do rolamento > 1,0 (antes disso, a vibração sobe e a pressão desce) |
| RNF | aleatória, probabilidade 0,1 % por leitura |

Há também ~1 % de picos de sensor que não são falhas (coluna `leitura_anomala_sensor`, nunca usada nos modelos) e ~1 % de valores em falta na vibração, na pressão e na corrente.

**Resultado da geração:** 4800 leituras com 129 falhas (2,7 %): PWF 40, TWF 38, BRG 31, HDF 14, OSF 4, RNF 2. O alvo `falha_nas_proximas_24h` tem 49,5 % de positivos. A ficha do docente indica 140 falhas e 53,9 %; as diferenças vêm da aleatoriedade da simulação.

## Metodologia (resumo)

- **Divisão por máquina:** treino em M01–M09 e teste em M10–M12, máquinas que o modelo nunca viu. Uma divisão aleatória misturaria leituras da mesma falha no treino e no teste, o que é fuga de informação (Kaufman et al., 2012).
- **Features só com o passado:** imputação por última leitura válida, medianas móveis de 6 h (robustas a picos) e variações a 24 h.
- **Hiperparâmetros** escolhidos por procura em grelha com validação cruzada agrupada por máquina (`GroupKFold`).
- **Limiar de decisão** ajustado para maximizar o F1 nas previsões fora-da-amostra do treino (matéria da aula 7).
- **Métricas:** precisão, recall, F1, matriz de confusão, AUC-ROC e AUC-PR. A exatidão é enganadora com classes desequilibradas (Saito & Rehmsmeier, 2015). Também se avalia, para cada falha, se houve alarme antes e com quantas horas de antecedência, e o custo em euros com pressupostos ilustrativos.

## Resultados principais (máquinas de teste M10–M12)

| Tarefa | Abordagem | Precisão | Recall | F1 | Alarmes falsos (leituras) |
|---|---|---|---|---|---|
| Imediata | Regras críticas | 0,16 | 0,97 | 0,27 | 165 |
| Imediata | ML (Random Forest) | 0,36 | 0,50 | 0,42 | 29 |
| Imediata | Híbrido | 0,16 | 0,97 | 0,27 | 165 |
| Antecipada 24 h | Regras (todas) | 0,77 | 0,76 | 0,77 | 118 |
| Antecipada 24 h | **ML (Random Forest)** | **0,85** | 0,75 | **0,80** | **71** |
| Antecipada 24 h | Híbrido | 0,82 | 0,76 | 0,79 | 83 |

O que estes números mostram:

- Na **deteção antecipada**, o ML tem o melhor F1 e cerca de 40 % menos alarmes falsos do que as regras.
- O híbrido dá alarme antes de 29 das 32 falhas de teste (regras e ML: 28). As diferenças estão nas falhas HDF e PWF, que são aleatórias e coincidem com alarmes por acaso.
- Com 10 000 € por falha e 300 € por alarme falso, o híbrido é o mais barato (54 900 €); o ML só compensa se uma falha custar menos de cerca de 3 600 €.
- Na **deteção imediata**, as regras são quase perfeitas em recall porque os limiares coincidem com as regras de geração. É um resultado circular, e no relatório é discutido como limite superior.
- A abordagem mais barata depende do custo de uma falha não detetada (ver `figuras/04_sensibilidade_custo.png`).

## Referências

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. https://doi.org/10.1007/BF00994018
- ISO. (2022). *ISO 20816-3:2022 — Mechanical vibration — Measurement and evaluation of machine vibration — Part 3: Industrial machinery with a power rating above 15 kW and operating speeds between 120 r/min and 30 000 r/min*. International Organization for Standardization.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), Art. 15. https://doi.org/10.1145/2382577.2382579
- Martins, A. (2026). *Aprendizagem Supervisionada* [diapositivos das aulas de 13/10/2026 e 20/10/2026, UC Introdução à Inteligência Artificial]. ISCTE-IUL.
- Matzka, S. (2020). Explainable artificial intelligence for predictive maintenance applications. In *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)* (pp. 69–74). IEEE. https://ieeexplore.ieee.org/document/9253083
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4.ª ed.). Pearson.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- UCI Machine Learning Repository. (2020). *AI4I 2020 Predictive Maintenance Dataset* [conjunto de dados]. https://doi.org/10.24432/C5HS5C

## Relatório

O relatório final está em `relatorio/` (Word e PDF).

## Uso de IA generativa

Ver `ANEXO_USO_IA.md`.
