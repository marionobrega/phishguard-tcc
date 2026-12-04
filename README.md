# PhishGuard Local: código, dados e resultados do TCC

Este repositório acompanha o Trabalho de Conclusão de Curso **"Detecção de Phishing por URL: Análise da Literatura e Solução de Classificador Lexical"**, de Mário César da Nóbrega de Moraes (Bacharelado em Ciência da Computação, IDP, 2026).

Orientadora: Profa. Ma. Lorena de Souza Bezerra Borges. Defesa: 01/12/2026.

O repositório reúne o código, as configurações, os resultados e os conjuntos de dados usados no experimento e na revisão da literatura. Com ele é possível conferir cada número do texto e repetir as análises.

## Estrutura

| Pasta ou arquivo | Conteúdo |
|---|---|
| `experimento/*.py` | Scripts do estudo piloto, do conjunto ampliado, das análises de sensibilidade, da otimização, do teste estatístico e das análises pedidas pela banca |
| `experimento/phishguard_ampliado.py` | Protótipo de linha de comando (não acessa a rede) |
| `experimento/dados/ampliacao/dataset_ampliado.csv` | Conjunto ampliado (722 URLs) |
| `experimento/resultados/ampliado/` | Modelo congelado (`phishguard_ampliado.joblib`), predições fora da dobra, métricas e hashes do congelamento |
| `experimento/teste_intocado/` | Protocolo, scripts de coleta e avaliação, predições e resultado do teste intocado |
| `experimento/resultados/banca/` | Análises feitas depois da defesa: F2, limiar, *stacking*, prevalência, falsos positivos e busca no Crossref |
| `experimento/rsl/` e `experimento/busca_primarios/` | Decisões, fichas e sínteses da revisão da literatura |
| `ARQUIVOS_NAO_PUBLICADOS.sha256` | Hashes dos arquivos que não podem ser redistribuídos (ver abaixo) |

## Como reproduzir

```bash
python -m venv .venv
.venv/bin/python -m pip install -r experimento/requirements.txt
.venv/bin/python experimento/metricas_classificacao.py
.venv/bin/python experimento/sensibilidade_caminho.py
.venv/bin/python experimento/teste_estatistico.py
.venv/bin/python experimento/relatorio_teste_intocado.py
.venv/bin/python experimento/analises_banca.py
.venv/bin/python experimento/busca_crossref.py
```

No Windows, use `.venv\Scripts\python.exe`. Os demais comandos e a ordem completa estão na Seção 6 do Material Complementar do TCC. O script `experimento_ampliado.py` sobrescreve os artefatos congelados e só deve ser executado em uma cópia. A semente padrão é 42.

## O que não foi publicado

Alguns arquivos usados no trabalho não estão aqui. Os hashes SHA-256 de todos eles estão em `ARQUIVOS_NAO_PUBLICADOS.sha256`, para que uma cópia obtida nas fontes originais possa ser conferida.

- **Cópias integrais dos *feeds* do PhishTank e do OpenPhish** (`openphish.txt`, `fonte_*.bin`, `positivos_fontes.csv` e os `positivos.csv` de cada dia de coleta do teste intocado). Os termos de uso dessas fontes não permitem redistribuí-las. Os conjuntos usados nas análises (`dataset_ampliado.csv` e `teste_intocado/predicoes.csv`) estão incluídos. Sem os *feeds*, não podem ser executados os scripts que montam os conjuntos a partir das coletas brutas: o estudo piloto (`experimento_urls.py`, `auditoria.py`, `teste_externo.py`), a preparação do conjunto ampliado (`preparar_ampliacao.py`, `validar_ampliacao.py`, `experimento_ampliado.py`) e a coleta e a avaliação do teste intocado (`teste_intocado/coletar.py`, `teste_intocado/avaliar.py`). As análises feitas sobre os conjuntos prontos podem ser repetidas.
- **Exportações do Scopus, do IEEE Xplore e da ACM Digital Library**, cujos termos também não permitem redistribuição. Pelo mesmo motivo, a coluna de resumos foi retirada de `busca_primarios/triagem.csv` e `triagem_regras.csv`. A exportação do OpenAlex, de licença aberta, está incluída.

Algumas URLs de phishing continham endereços de e-mail, provavelmente de pessoas visadas pelos golpes. Nesses endereços, as letras foram trocadas por `x` e os dígitos por `0`. Isso preserva o tamanho, o `@` e a proporção de letras e dígitos, mas muda levemente a entropia dessas poucas URLs. Os números do TCC foram calculados com os dados originais.

## Avisos

As URLs de phishing são maliciosas: não as abra. Nenhum script deste repositório visita URLs de phishing. Os rótulos legítimos vêm da lista Tranco, por proveniência, e não foram confirmados manualmente.
