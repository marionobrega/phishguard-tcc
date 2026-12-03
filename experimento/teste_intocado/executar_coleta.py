"""Executa coletar.py (sem alterar o arquivo congelado) com diagnóstico no log.

* imprime início e fim com horário;
* registra cada conexão HTTP (urllib3) para mostrar em que site a coleta está;
* se travar, despeja a pilha de execução no log a cada 15 minutos;
* "coleta de hoje já feita" e "fora da janela" saem com código 0, para o
  Agendador de Tarefas não mostrar (0x1) quando não há nada a fazer.
"""

import faulthandler
import logging
import runpy
import sys
from datetime import datetime
from pathlib import Path

AQUI = Path(__file__).resolve().parent
NORMAIS = ("já foi feita", "Fora da janela")

faulthandler.enable()
faulthandler.dump_traceback_later(900, repeat=True)
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logging.getLogger("urllib3").setLevel(logging.DEBUG)
for barulhento in ("charset_normalizer", "filelock", "matplotlib", "PIL"):
    logging.getLogger(barulhento).setLevel(logging.WARNING)

print(f"Inicio da coleta: {datetime.now():%H:%M:%S}", flush=True)
try:
    runpy.run_path(str(AQUI / "coletar.py"), run_name="__main__")
except SystemExit as saida:
    if isinstance(saida.code, str):
        print(saida.code, flush=True)
        sys.exit(0 if any(t in saida.code for t in NORMAIS) else 1)
    raise
finally:
    faulthandler.cancel_dump_traceback_later()
    print(f"Fim: {datetime.now():%H:%M:%S}", flush=True)
