"""
src.live -- the live / paper trading side of the v2 inventory bot.

    broker.py    contract K1: the Broker interface, FakeBroker (tests and dry runs), WebullBroker (paper account stub)
    loop.py      the intraday loop:  python -m src.live.loop --dry-run | --paper [--once]
    executor.py  (built by another job) turns share orders into working limit orders

Nothing is imported here on purpose: importing the package must stay free of side effects.
"""
