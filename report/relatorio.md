Marketing Score: priorização de contatos em campanhas bancárias

Elvis Cezar Sprot

Especialização em Ciência de Dados
Universidade Tecnológica Federal do Paraná (UTFPR)

elvis_cezar@hotmail.com

Abstract. This study presents a reproducible pilot for ranking bank marketing records by estimated response propensity. Three classifiers were assessed on sequential training, validation and test partitions of the UCI Bank Marketing dataset. Logistic regression, selected on validation average precision, achieved 0.4233 average precision and 2.157 lift in the top test decile. The study supports retrospective prioritization and outlines a business proposal for CRM teams. Temporal distribution shifts and poor calibration limit prospective use.

Resumo. Este trabalho apresenta um piloto reproduzível de priorização de campanhas bancárias. Três classificadores foram avaliados em partições sequenciais da base UCI Bank Marketing. Selecionada na validação, a regressão logística obteve average precision de 0,4233 e lift de 2,157 no primeiro decil do teste. O estudo demonstra concentração retrospectiva de respostas e apresenta uma proposta empresarial para equipes de CRM. Mudanças temporais de distribuição e baixa calibração limitam o uso prospectivo.

## 1. Introdução

Equipes de marketing distribuem uma capacidade limitada de contato entre pessoas com comportamentos distintos. O projeto Marketing Score parte da experiência relatada pelo aluno com campanhas pouco assertivas e propõe utilizar registros históricos para orientar essa priorização. A utilidade depende de atributos disponíveis antes do contato e de uma avaliação compatível com o contexto de aplicação.

O objetivo geral é desenvolver e avaliar um piloto de propensão à contratação de depósito a prazo. Os objetivos específicos são documentar os dados, comparar modelos, medir a concentração de respostas em volumes predefinidos e discutir uma aplicação empresarial. O escopo compreende código Python, notebook, protocolo, evidências experimentais e Canvas.

## 2. Fundamentação e trabalhos relacionados

Moro, Cortez e Rita (2014) investigam a previsão do sucesso de campanhas bancárias de telemarketing. Ładyżyński, Żbikowski e Gawrysiak (2019) estudam campanhas com dados transacionais e modelos de aprendizado de máquina. Esses trabalhos fundamentam a pertinência do problema. A comparação quantitativa exige atenção às diferenças de dados, atributos, alvo e desenho de avaliação.

A regressão logística relaciona atributos a uma estimativa entre zero e um, oferecendo uma referência de estrutura simples. A Random Forest combina árvores com aleatoriedade e pode representar interações e relações não lineares (Breiman, 2001). Neste piloto, ambas são comparadas a uma referência constante baseada na prevalência do treino.

A average precision (AP) resume precisões ponderadas pelos incrementos de recall. Essa definição difere da integração trapezoidal da curva precision-recall. Saito e Rehmsmeier (2015) discutem a interpretação das curvas PR em problemas desequilibrados. O protocolo também informa ROC-AUC, prevalência e métricas em volumes de contato definidos previamente.

A discriminação avalia a ordenação dos exemplos, enquanto a calibração examina a correspondência entre estimativas e frequências observadas (Niculescu-Mizil e Caruana, 2005). Um modelo com ranking útil ainda pode gerar estimativas inadequadas para interpretar como probabilidades individuais. A confiabilidade é examinada por intervalos de score e pelo Brier score.

A revisão bibliográfica foi direcionada ao piloto e utilizou seções e resumos documentados nas fichas do projeto. As fontes apoiam conceitos e escolhas metodológicas. A consulta realizada não corresponde a uma revisão sistemática ou à leitura integral de todas as obras catalogadas.

## 3. Principais concorrentes

| Solução | Abordagem | Relação com a proposta |
| --- | --- | --- |
| Salesforce Einstein Lead Scoring | Prioriza leads a partir de padrões históricos de conversão. | Integração com CRM e operação de vendas. |
| HubSpot Lead Scoring | Combina indicadores de adequação e engajamento. | Apoia qualificação e priorização no CRM. |

A documentação oficial de Salesforce (s.d.) e HubSpot (s.d.) foi utilizada para caracterizar funcionalidades. O estudo não testou os produtos ou verificou preços. A proposta Marketing Score enfatiza configuração explícita do alvo bancário, reprodução do algoritmo e auditoria do protocolo. Superioridade comercial e redução de custos dependem de investigação posterior.

## 4. Metodologia

## 4.1. Dados e divisão temporal

Utilizou-se a versão adicional integral da base Bank Marketing, disponibilizada pela UCI sob licença CC BY 4.0 (Moro, Rita e Cortez, 2014). O arquivo contém 41.188 registros de campanhas de um banco português, ordenados por data segundo a documentação, entre maio de 2008 e novembro de 2010. O alvo y identifica contratação de depósito a prazo. O manifesto registra origem e hashes SHA-256 do pacote e do CSV.

| Partição | Linhas | Positivos | Prevalência |
| --- | --- | --- | --- |
| Treino | 24.712 | 1.188 | 4,81% |
| Validação | 8.238 | 912 | 11,07% |
| Teste | 8.238 | 2.540 | 30,83% |

Os cortes foram fixados por posição original, com 60% iniciais para treino, 20% seguintes para validação e 20% finais para teste. A divisão preserva a sequência, mas a ausência de identificador de cliente impede avaliar independência por pessoa. A mudança de prevalência é relevante para a generalização. As datas exatas de cada registro não foram reconstruídas.

## 4.2. Atributos e processamento

Os cinco atributos selecionados são housing, loan, pdays, previous e poutcome. Representam indicadores de cadastro e campanhas anteriores, cuja disponibilidade pré-contato precisa ser comprovada numa aplicação real. Foram excluídos duration, campos do contato atual, indicadores macroeconômicos sem data de divulgação verificada e outros atributos fora do escopo conservador do protocolo.

O marcador pdays=999 indica ausência de contato anterior. Foi convertido em um indicador específico e em uma variável de dias observados. Valores ausentes permanecem distintos do marcador. As categorias passam por imputação constante e one-hot encoding, com tratamento de categorias inéditas. Variáveis numéricas usam imputação pela mediana e padronização. Todas as estatísticas são ajustadas somente no treino dentro dos pipelines.

A auditoria do treino identificou sete linhas duplicadas exatas e apenas seis registros com pdays diferente de 999. As linhas foram preservadas porque faltam identificadores para distinguir repetições legítimas. A escassez de histórico anterior limita o aprendizado e precisa ser considerada ao interpretar os resultados.

## 4.3. Modelos, seleção e métricas

O modelo de referência é DummyClassifier com strategy=prior. A regressão logística utiliza solver lbfgs, C=1 e máximo de 1.000 iterações. A Random Forest utiliza 200 árvores, profundidade máxima 8, mínimo de 20 registros por folha e uma thread. A semente é 42. Não houve busca de hiperparâmetros, reamostragem ou ajuste posterior no teste.

A maior AP na validação determina o modelo selecionado. Os limiares de classificação maximizam F1 na validação, com desempate pelo maior limiar. O ranking usa o score bruto, com desempate determinístico por hash da semente e posição original. As posições servem à rastreabilidade e ao desempate. A seleção e os modelos permanecem congelados na avaliação final.

Para uma capacidade k, precisão@k corresponde a positivos selecionados/k, gains@k corresponde a positivos selecionados/positivos totais e lift@k divide precisão@k pela prevalência da partição. São avaliados os primeiros 10% e 20%, arredondados para cima. O score de 0–100 é cem vezes a estimativa bruta. A calibração é avaliada descritivamente, sem ajustar um calibrador no teste.

## 4.4. Ferramentas, equipe e plano de evolução

O piloto utiliza Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, matplotlib 3.10.8 e joblib 1.5.3. O notebook reutiliza o módulo do pipeline. Seis testes unitários, a QA de desenvolvimento, a verificação dos artefatos finais e a execução do notebook passaram na retomada. A reprodução manteve os parâmetros e confirmou exatamente as métricas registradas.

O aluno responde pela compreensão, revisão e apresentação do trabalho. Uma futura equipe de produto precisaria reunir ciência de dados, marketing/CRM, engenharia de integração e governança. O cronograma abaixo é uma proposta para um piloto empresarial posterior, condicionada à disponibilidade dos dados e dos responsáveis.

| Fase | Atividade e responsável | Evidência de conclusão |
| --- | --- | --- |
| Fase 1 | Marketing e governança definem alvo, capacidade e uso dos dados. | Requisitos e disponibilidade temporal aprovados. |
| Fase 2 | Dados e engenharia constroem extração e validação. | Base auditada e pipeline reproduzível. |
| Fase 3 | Dados e CRM avaliam estabilidade e desenham piloto controlado. | Métricas e protocolo prospectivo revisados. |
| Fase 4 | Operação e governança acompanham piloto autorizado. | Relatório de qualidade, custos e critérios de continuidade. |

## 5. Resultados experimentais

Na validação, a AP da regressão logística foi 0,1294, acima da referência constante (0,1107) e da Random Forest (0,1180). A regressão logística foi selecionada antes da avaliação final. No teste temporal, a Tabela 4 apresenta os três modelos com a configuração congelada. A AP da referência constante coincide com a prevalência de 30,83%.

| Modelo | AP | ROC-AUC | Brier | F1 |
| --- | --- | --- | --- | --- |
| Referência constante | 0,3083 | 0,5000 | 0,2810 | 0,4713 |
| Regressão logística | 0,4233 | 0,5916 | 0,2639 | 0,4528 |
| Random Forest | 0,3053 | 0,5026 | 0,2816 | 0,4718 |

A regressão logística melhora a ordenação segundo a AP, enquanto a ROC-AUC de 0,5916 indica discriminação global modesta. Seu F1 é inferior ao da referência constante no limiar escolhido na validação. Esse contraste decorre das diferentes propriedades das métricas e da mudança de distribuição. A seleção permaneceu baseada na AP de validação.

![Figura 1. Curvas precision-recall no teste temporal.](../experiments/RUN-001/pr.png)

O teste contém 8.238 registros e 2.540 positivos. Para a logística, o limiar de 0,046736 gerou 1.885 verdadeiros positivos, 655 falsos negativos, 3.901 falsos positivos e 1.797 verdadeiros negativos. Um limiar operacional exigiria custos e capacidade definidos pelo negócio.

## 5.1. Priorização e alcance do ranking

| Fração | Selecionados | Positivos | Precisão | Gains | Lift |
| --- | --- | --- | --- | --- | --- |
| 10% | 824 | 548 | 66,50% | 21,57% | 2,157 |
| 20% | 1.648 | 834 | 50,61% | 32,83% | 1,641 |

No primeiro decil, a logística concentra 548 respostas positivas em 824 registros. Uma seleção aleatória de igual tamanho teria 254,1 positivos em expectativa, calculados pela prevalência do teste. O lift de 2,157 descreve essa concentração histórica. A seleção empírica da referência constante, com desempate determinístico, reuniu 250 positivos nesse volume.

![Figura 2. Fração de positivos capturada ao ampliar o volume priorizado.](../experiments/RUN-001/gains.png)

Ao ampliar o volume para 20%, o ranking recupera 834 positivos, equivalentes a 32,83% do total. A precisão cai para 50,61%, expressando a troca entre alcance e concentração. Os registros foram historicamente contatados. A análise não estima quantas contratações adicionais seriam causadas pela aplicação do ranking em uma campanha nova.

Não foram calculados intervalos de confiança ou testada independência entre clientes. Empates de score dependem da regra de desempate. As métricas são evidências descritivas deste conjunto e protocolo, com necessidade de validação em outra população e período.

## 5.2. Calibração e limitações

![Figura 3. Estimativas médias e taxas observadas por intervalo de score.](../experiments/RUN-001/reliability.png)

A calibração apresenta desvios relevantes. No intervalo de 0 a 0,1 da logística, 7.504 registros têm estimativa média de 0,0436 e taxa observada de 0,2741. No intervalo de 0,9 a 1,0, 224 registros têm estimativa média de 0,9784 e taxa observada de 0,5938. Alguns intervalos possuem poucos exemplos, o que torna suas frequências instáveis.

A referência constante estima a prevalência de treino de 4,81%, enquanto o teste apresenta 30,83%. A mudança temporal ajuda a contextualizar os desvios, mas o estudo não identifica isoladamente suas causas. O Brier score de 0,2639 da logística é menor que o da referência constante, sem estabelecer adequação probabilística para uma operação real.

A base representa um banco português em um período histórico específico e um produto determinado. A transposição para consignado ou outros produtos exige nova definição de alvo, dados autorizados e avaliação. O histórico anterior escasso, os possíveis clientes repetidos e a ausência de publicação temporal verificável de todos os atributos restringem a validade externa.

## 6. Resultados esperados e proposta empresarial

O entregável técnico é um piloto reproduzível com código, notebook, protocolo, métricas e gráficos. A proposta empresarial é apoiar equipes de CRM e marketing de instituições financeiras na avaliação de rankings e na decisão de testar uma campanha. O diferencial proposto é transparência da configuração, rastreabilidade e possibilidade de adaptação do alvo. A aceitação desse diferencial depende de investigação com usuários.

Implantação, licenciamento e acompanhamento recorrente são hipóteses de receita. Benefícios econômicos dependem de custos por contato, margens, restrições operacionais e efeito incremental medido prospectivamente. O Canvas anexo organiza essas hipóteses para revisão do aluno e discussão com potenciais clientes.

## 7. Riscos e plano de mitigação

A Tabela 6 apresenta avaliações qualitativas propostas para uma evolução do piloto. As classificações devem ser revistas quando houver dados e responsáveis de uma implantação concreta.

| Risco | Prob. | Impacto | Mitigação |
| --- | --- | --- | --- |
| Mudança de período ou população | Alta | Alto | Validar em base contemporânea e monitorar estabilidade. |
| Atributos posteriores ao contato | Média | Alto | Auditar disponibilidade e versões dos dados. |
| Clientes repetidos entre partições | Média | Alto | Avaliar separação por cliente quando houver identificador. |
| Histórico anterior escasso | Alta | Alto | Examinar cobertura e desempenho por situações de uso. |
| Interpretação probabilística inadequada | Alta | Alto | Avaliar calibração em dados próprios e orientar usuários. |
| Uso sem autorização ou finalidade definida | Média | Alto | Definir governança, minimização e acesso antes do piloto. |
| Perda de arquivos e falha de reprodução | Média | Alto | Validar hashes, contagens, testes e abertura dos artefatos. |

## 8. Conclusão

O estudo implementou um fluxo de priorização com atributos pré-contato selecionados, divisão temporal e avaliação reproduzível. A regressão logística escolhida na validação obteve AP de 0,4233 e concentrou 548 positivos nos primeiros 824 registros do teste. A calibração inadequada e as limitações da base exigem cautela na interpretação e restringem a aplicação direta.

Os próximos trabalhos incluem validação temporal contemporânea, estudo de estabilidade por população, verificação de disponibilidade dos atributos, avaliação de calibração e experimento controlado sobre efeito incremental. O aluno deve revisar as hipóteses empresariais e demonstrar compreensão do código e dos resultados na apresentação.

## 9. Links e acesso ao piloto

Código e evidências estão em https://github.com/elviscsprot/marketing-score. O repositório reúne o código, a configuração e os resultados reproduzíveis.

A fonte pública da base é https://archive.ics.uci.edu/dataset/222/bank+marketing. O README do piloto documenta instalação, obtenção e verificação do CSV e execução dos testes.

Vídeo da apresentação: [inserir o link da gravação antes da submissão].

## Referências

Breiman, L. (2001). Random Forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324.

HubSpot (s.d.). Overview of the lead scoring tool. https://knowledge.hubspot.com/scoring/understand-the-lead-scoring-tool. Consulta registrada em 7 dez. 2026.

Ładyżyński, P., Żbikowski, K. e Gawrysiak, P. (2019). Direct marketing campaigns in retail banking with the use of deep learning and random forests. Expert Systems with Applications, 134, 28–35. https://doi.org/10.1016/j.eswa.2019.05.020.

Moro, S., Cortez, P. e Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001.

Moro, S., Rita, P. e Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.

Niculescu-Mizil, A. e Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 625–632. https://doi.org/10.1145/1102351.1102430.

Saito, T. e Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432.

Salesforce (s.d.). Understand How Einstein Scores Your Leads. https://help.salesforce.com/s/articleView?id=sf.einstein_sales_els_how_it_works.htm&language=en_US&type=5. Consulta registrada em 7 dez. 2026.

## Anexo A. Business Model Canvas

Marketing Score — hipóteses empresariais para validação pelo aluno. Os nove blocos sintetizam uma proposta de serviço analítico para priorização de campanhas. Receita, parcerias e ganhos econômicos dependem de validação prospectiva.

| Bloco | Hipótese |
| --- | --- |
| 1. Segmentos de clientes | Instituições financeiras, fintechs e equipes de CRM, marketing e inteligência comercial que gerenciam campanhas com base de clientes autorizada. Usuários: analistas e gestores; comprador potencial: responsável comercial ou de CRM. |
| 2. Proposta de valor | Apoiar a priorização de contatos por um score de propensão estimada, com ranking reproduzível, metodologia documentada e acompanhamento de desempenho. Redução de contatos improdutivos é hipótese a validar; não constitui decisão de crédito. |
| 3. Canais | Prospecção B2B, demonstrações e pilotos controlados, eventos setoriais e possível integração futura com fornecedores de CRM. |
| 4. Relacionamento com clientes | Diagnóstico inicial de disponibilidade e qualidade dos dados, configuração do alvo, treinamento de usuários, suporte e revisões periódicas de desempenho. |
| 5. Fontes de receita | Hipótese de assinatura/licenciamento, implantação e serviços de integração e acompanhamento. Preços e disposição a pagar ainda não investigados. |
| 6. Recursos principais | Dados legitimamente disponibilizados, equipe de dados e marketing, metodologia, código reproduzível, infraestrutura futura e governança de acesso. |
| 7. Atividades principais | Preparação de dados, modelagem, teste independente, calibração quando necessária, monitoramento, documentação, manutenção e validação comercial prospectiva. |
| 8. Parcerias principais | Instituições financeiras para validação autorizada, fornecedores de CRM, profissionais de segurança, privacidade e conformidade. Nenhuma parceria firmada é declarada. |
| 9. Estrutura de custos | Horas de engenharia/ciência de dados, suporte, infraestrutura, integração, segurança, conformidade, monitoramento e aquisição de clientes. Valores dependem de escala e orçamento; não estimados neste Canvas. |
