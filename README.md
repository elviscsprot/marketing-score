# Marketing Score

Projeto integrador de Elvis Cezar Sprot. O piloto usa a base pública UCI Bank Marketing para estudar a priorização retrospectiva de registros de campanhas de depósito a prazo. O relatório descreve o método, os resultados e as limitações. Os arquivos deste repositório são o conjunto final para apresentação e reprodução técnica.

## Arquivos de entrega

- `report/Marketing_Score_Relatorio.pdf` e `.docx`: relatório e versão editável, com Canvas anexado.
- `presentation/Marketing_Score_Apresentacao.pdf` e `.pptx`: apresentação e versão editável.
- `canvas/Marketing_Score_Canvas.pdf`: Canvas avulso.
- `pilot/marketing_score.ipynb` e `pilot/workflow.py`: notebook e implementação.
- `experiments/RUN-001/`: métricas, previsões sanitizadas e gráficos do teste final.
- `research/references.bib`: referências bibliográficas estruturadas.

A base original é obtida da UCI conforme `data/README.md`. O CSV bruto não integra o repositório.

## Reproduzir o piloto

Use Python 3.12 a partir da raiz do repositório.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r pilot/requirements.txt
.venv/bin/python data/fetch_data.py
.venv/bin/python -m unittest discover -s pilot/tests -v
.venv/bin/python qa/check_development.py
.venv/bin/python qa/check_final_artifacts.py
```

No Windows, use `.venv\\Scripts\\python.exe` no lugar de `.venv/bin/python`. O download e o conteúdo da base são verificados com os hashes de `data/manifest.json`. A execução final registrada está em `experiments/RUN-001`; o script de QA recalcula as principais métricas a partir dos arquivos exportados.

## Interpretação

O teste contém 8.238 registros, dos quais 2.540 positivos. A regressão logística foi selecionada pela average precision na validação. No primeiro decil do teste, 548 entre 824 registros foram positivos, com precisão de 66,50% e lift de 2,157. O estudo avalia concentração histórica. O relatório discute mudança temporal de prevalência, limites de calibração, ausência de identificador único de cliente e necessidade de nova avaliação para outros produtos e populações.

A fonte da base é Moro, S., Rita, P. e Cortez, P. (2014), *Bank Marketing*, UCI Machine Learning Repository, DOI 10.24432/C5K306, licença CC BY 4.0. O relatório e `research/references.bib` reúnem as demais fontes citadas.

O link da gravação deve ser inserido no relatório editável antes da submissão.
