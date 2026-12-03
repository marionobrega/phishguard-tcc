# Teste intocado do PhishGuard Local

Atende ao pedido da orientadora (28/09/2026): avaliar o modelo congelado em dados
que não existiam durante o desenvolvimento, uma única vez e com janela temporal maior.

O protocolo foi **congelado em 15/10/2026**, antes de qualquer coleta, em `protocolo.json`.
Ele fixa as datas, o modelo, o limiar, as regras de montagem do conjunto e os hashes de
todos os arquivos usados. O avaliador recusa rodar se algum desses arquivos mudar.

## O que fazer

1. **Antes de 17/10**, mande o `protocolo.json` por e-mail para a Lorena. O e-mail serve
   como registro externo de que o protocolo existia antes dos dados.
2. **Coleta de 17/10 a 30/10**, uma vez por dia. Escolha um dos modos:
   - **Automático (recomendado):** dê dois cliques em `preparar_ambiente.bat` (instala as
     bibliotecas; só na primeira vez) e depois em `ativar_coleta_automatica.bat`. O Windows
     passa a rodar a coleta todo dia às 10h; se o computador estiver desligado nesse horário,
     ela roda assim que você ligar e entrar no Windows. Cada execução fica registrada em
     `coletas/log_automatico.txt`. Não mova nem renomeie a pasta do projeto até 30/10.
     A coleta roda escondida (sem janela, com a janela escondida pelo PowerShell) e o log mostra cada site
     visitado; uma coleta interrompida é refeita sozinha 30 minutos depois.
     A tarefa para sozinha depois de 30/10; para removê-la, use `desativar_coleta_automatica.bat`.
   - **Manual:** dois cliques em `coletar_hoje.bat`, uma vez por dia.
   São necessários pelo menos 10 dias diferentes de coleta. Nenhuma URL de phishing é visitada:
   só as listas dos feeds são baixadas. Os sites legítimos visitados respeitam o robots.txt.
3. **A partir de 31/10**, rode `avaliar.bat` uma única vez. Ele grava `resultado.json` e
   `predicoes.csv` nesta pasta. Me mande a pasta `teste_intocado` inteira (com `coletas/`)
   e eu atualizo o Capítulo 6, o resumo e a conclusão.

Não altere nenhum arquivo do projeto entre o congelamento e a avaliação, não rode o
avaliador antes da hora e não apague coletas. Se algo falhar em um dia, apenas siga para
o dia seguinte; a falha fica registrada em `coletas/<data>/registro.json`.

## Regras fixadas

- Positivos: URLs novas do OpenPhish e do PhishTank, ausentes do desenvolvimento.
- Negativos: domínios do Tranco reservados (`sementes_futuras.csv`, nunca usados no
  desenvolvimento), com a página inicial **e** até duas páginas internas de cada um.
- Mesmo número de positivos e negativos entre as URLs com caminho e entre as sem caminho,
  para que a presença de caminho não denuncie a classe (o atalho da Seção 6.7).
- Modelo: LR lexical congelada; limiar 0,5; nenhum reajuste.
