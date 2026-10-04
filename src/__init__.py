# Importing anything from `src` first puts this Python process under a memory cap (default 4 GB),
# so one runaway script fails with MemoryError instead of crashing the whole laptop (see src/_memguard.py).
from src import _memguard as _memguard

_memguard.install()
