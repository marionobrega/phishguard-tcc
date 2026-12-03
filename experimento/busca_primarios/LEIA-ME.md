# Busca sistemática de estudos primários

Atende ao pedido da orientadora (28/09/2026): "inclua artigos técnicos, com técnicas
diferentes. Depois você compara a sua técnica com a deles", e "adicione Scopus, IEEE e ACM".
Protocolo definido em 15/10/2026, antes da execução das buscas.

## 1. Executar as buscas (no seu computador)

Faça as quatro buscas no mesmo dia e anote a data. Salve cada exportação em `exportacoes/`.
Período: 2020 até a data da busca. Idioma: inglês ou português. Tipos: artigos de periódico
e trabalhos completos de conferência.

| Base | Onde | Consulta (campos de título, resumo e palavras-chave) | Exportar como |
|---|---|---|---|
| Scopus | Portal de Periódicos CAPES (acesso CAFe/IDP) | `TITLE-ABS-KEY ( phishing AND ( url OR urls OR website OR "web page" ) AND ( detection OR classification ) AND ( "machine learning" OR "deep learning" OR "neural network" OR lexical OR features ) ) AND PUBYEAR > 2019 AND ( LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "cp" ) )` | CSV, todos os campos, com resumo → `scopus_AAAA-MM-DD.csv` |
| IEEE Xplore | Portal CAPES ou ieeexplore.ieee.org | Busca avançada, "All Metadata": `phishing AND (URL OR URLs OR website OR "web page") AND (detection OR classification) AND ("machine learning" OR "deep learning" OR "neural network" OR lexical OR features)`; filtros: 2020–2026, Conferences e Journals | CSV (Export → Citations, "All results") → `ieee_AAAA-MM-DD.csv` |
| ACM DL | dl.acm.org | Busca avançada em Abstract: `phishing AND (URL OR website) AND (detection OR classification) AND ("machine learning" OR "deep learning" OR "neural network")`; 2020–2026; Research Article | BibTeX (selecionar todos → Export Citations) → `acm_AAAA-MM-DD.bib` |
| OpenAlex | este script | `python experimento/busca_primarios/buscar_openalex.py` | gera `openalex_bruto.json` sozinho |

Se uma base limitar o número de registros exportados, exporte em lotes (por ano) e salve
todos os arquivos na mesma pasta. Tire um print da tela de resultados de cada base, com o
total e a data, e salve em `exportacoes/` também.

## 2. Juntar e remover duplicatas

    python experimento/busca_primarios/mesclar.py

Gera `triagem.csv` (um estudo por linha, com as bases de origem) e `registro_busca.json`
(contagens para o fluxograma PRISMA).

## 3. Me mandar a pasta `busca_primarios` inteira

Com ela eu faço a triagem preliminar por título e resumo, monto as fichas e atualizo os
Capítulos 3, 5 e 6. Você revisa as decisões, como fez com as 51 fichas.

## Critérios de seleção (fixados antes da busca)

Inclusão: estudo primário que implementa e avalia um detector de phishing que usa a URL
como entrada única ou componente; relata dados e métricas; publicado de 2020 em diante.
Exclusão: revisões e surveys (vão para uma lista separada); detecção só de e-mail ou de
imagem sem uso da URL; sem avaliação experimental; texto integral indisponível
(registrado à parte, como no fluxo original).

Para a leitura integral: se houver até 40 estudos elegíveis, todos são lidos; se houver
mais, sorteiam-se 40, estratificados pela família técnica identificada no resumo
(atributos manuais, sequência/CNN-RNN, transformer/LLM, híbrido com conteúdo), com
semente 42. A regra vale antes de saber quantos estudos haverá.

A ficha de extração é `ficha_extracao_modelo.csv`, com as mesmas colunas usadas para P01–P06.

## Execução (18/10/2026)

- Buscas feitas pelo autor em 18/10/2026: Scopus 2.429, IEEE Xplore 1.431 (exportado em
  dois lotes por ano, limite de 1.000 por exportação), ACM DL 51 (50 recuperados: a edição
  gratuita não exporta citações nem filtra data, então a página de resultados foi salva e
  lida por `mesclar.py`; o período é aplicado na triagem) e OpenAlex 1.909 (com chave de API).
  Prints com os totais em `exportacoes/`.
- `mesclar.py`: 5.821 registros, 1.896 duplicatas, **3.925 únicos** (`triagem.csv`).
- `triar.py`: as regras de título e resumo traduzem os critérios acima; foram calibradas numa
  amostra aleatória de 80 registros e avaliadas noutra amostra independente de 80
  (`validacao_triagem.csv`): nenhum estudo elegível foi excluído pelas regras; 2 de 15 não
  elegíveis passaram (corrigidos na leitura de confirmação). Resultado em `triagem_regras.csv`
  e `registro_triagem.json`.
- Sorteio dos 40 (semente 42, cotas proporcionais por família técnica). Cada sorteado teve o
  resumo lido em ordem (`confirmacao_sorteio.csv`); excluídos foram repostos pelo próximo da
  mesma família: 42 lidos, 2 excluídos, 40 na `amostra_40.csv`.
- Texto integral: o autor não tem acesso institucional ao IEEE Xplore (16 dos 40 sorteados
  são IEEE). Regra adotada em 18/10/2026, antes de qualquer leitura integral: em cada família,
  percorre-se a ordem do sorteio e tenta-se obter o texto (acesso aberto, página da editora,
  Google Scholar); o indisponível é registrado e o próximo da ordem assume a vaga, até a cota.
  Isso favorece estudos de acesso aberto, o que será declarado como limitação.
- Leitura integral concluída em 20/10/2026: 150 registros percorridos, 100 sem texto obtido,
  5 excluídos pelo resumo, 5 no texto integral (`exclusoes_texto.csv`) e 40 incluídos
  (`amostra_final.csv`, `registro_leitura_integral.csv`). Fichas em `extracao_40.csv`;
  síntese gerada por `sintese_primarios.py` (`sintese.tex`, `apendice_tabela.tex`).
- Em Mia et al. (S2123), a queda entre datasets é registrada com os mesmos 20 atributos comuns
  (92% → 51%; 93% → 59%), e não contra o resultado com todos os atributos.
- Decisão de 31/10/2026: S2963 (preprint) e S3023 (registrado no Zenodo como "Working paper";
  as publicações em periódico alegadas, IRJMETS e IJEDR, não puderam ser confirmadas) foram
  excluídos por tipo de documento. Por decisão do autor, as vagas não foram repostas
  (`repor = não` em `exclusoes_texto.csv`): a amostra final tem 38 estudos, e as fichas
  continuam no arquivo `extracao_40.csv`, cujo nome mantém o tamanho do sorteio.
  S3707 e S3569 também têm DOI do Zenodo, mas são artigos de periódico (IJCA e IJERT).
