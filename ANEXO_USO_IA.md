# Anexo: utilização de ferramentas de IA generativa

Exigido pelas regras gerais da UC 04914: *"O uso de ferramentas de IA generativa no desenvolvimento do próprio trabalho deve ser documentado de forma transparente num anexo de utilização de IA."*

## Ferramenta usada

| Ferramenta | Modelo | Período |
|---|---|---|
| Claude (Anthropic) | claude-opus-5-5 | outubro–dezembro de 2026 |

## Como trabalhámos com a IA

O planeamento do trabalho, as decisões de método e a interpretação dos resultados são do grupo. A IA foi usada como ferramenta de apoio à execução: escreveu código e primeiras versões de texto a partir das indicações do grupo, e o grupo reviu, testou e corrigiu esse material antes de o usar.

## Decisões tomadas pelo grupo

- Escolha do Tema 7 e da questão de investigação.
- Comparar três abordagens (regras, aprendizagem automática e sistema híbrido) sobre os mesmos dados.
- Gerar dados sintéticos próprios, porque o ficheiro do docente não estava disponível.
- Divisão por máquina, com M10–M12 como máquinas de teste.
- Custos assumidos na análise económica (10 000 € por falha não detetada, 300 € por alarme falso).
- Interpretação dos resultados, discussão e conclusões.

## Onde a IA apoiou a execução

| Parte do trabalho | Apoio da IA | Verificação feita pelo grupo |
|---|---|---|
| Gerador de dados (`src/gerar_dados.py`) | Escrita do código que implementa as regras de geração descritas na ficha do docente | Contagens de falhas por tipo e rótulo de 24 h conferidos |
| Motor de regras, variáveis e avaliação (`src/`) | Escrita do código | Código lido e testado |
| Referências bibliográficas | Confirmação de dados bibliográficos (DOI, páginas) | Referências conferidas nas fontes originais |
## Contributo de cada elemento

| Elemento | Contributo |
|---|---|
| João Gonçalves | Sistema híbrido, comparação final; redação das secções 4.5, 4.6 e 5.4 a 5.6. |
| Mariana Freire | Coordenação do grupo; definição da base de regras e implementação do motor de inferência (notebook 02); redação das secções 2.1 a 2.4, 4.3 e 5.1. |
| Martim Silva | Pré-processamento, variáveis temporais e treino dos classificadores (notebook 03); redação das secções 4.2, 4.4, 5.2 e 5.3. |
| Rodrigo Rolo | Geração do conjunto de dados e análise exploratória (notebook 01); repositório GitHub e README; antecedência dos alarmes e análise de custos (notebook 04); redação das secções 1 e 3. |

As secções 6 a 8 (discussão, implicações éticas e conclusão) foram escritas em conjunto, e a revisão final do relatório e do código foi feita por todos os elementos.

## Limitações identificadas no uso de IA

O código e o texto gerados foram tratados como rascunho e não como resultado final. Os resultados numéricos vêm da execução real dos notebooks, não do texto gerado pela IA.
