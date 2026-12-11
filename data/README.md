# Base Bank Marketing

O piloto utiliza `bank-additional-full.csv`, versão adicional integral da base Bank Marketing da UCI, com 41.188 registros. Fonte: https://archive.ics.uci.edu/dataset/222/bank+marketing. Citação: Moro, S., Rita, P. e Cortez, P. (2014), *Bank Marketing*, UCI Machine Learning Repository, DOI 10.24432/C5K306. Licença CC BY 4.0.

Execute `python data/fetch_data.py` na raiz do repositório. O script obtém o pacote oficial, verifica o SHA-256 do pacote externo, do ZIP interno e do CSV segundo `data/manifest.json` e grava `data/bank-additional-full.csv`. Se o arquivo já existir, verifica o hash antes de utilizá-lo. O CSV fica fora do Git.

O alvo `y` indica assinatura de depósito a prazo. Os registros representam campanhas históricas de um banco português entre 2008 e 2010. A base não contém identificador único de cliente; pessoas podem aparecer em mais de um registro.
