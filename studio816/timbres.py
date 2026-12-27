"""Instrumentos: patches FM do Mega Drive e amostras do SNES.

Tudo é sintetizado aqui; nenhum som foi copiado de jogos.
"""
from functools import lru_cache

import numpy as np

from .chips import TAXA_SNES, brr

# alg, fb, depois 4 operadores: mul, dt, tl, rs, ar, d1r, d2r, d1l, rr
_FM = {
    "piano": [5, 5, 1, 0, 30, 1, 31, 12, 4, 4, 7, 1, 0, 14, 1, 31, 10, 6, 3, 7,
              2, 1, 24, 1, 31, 13, 7, 4, 7, 1, -1, 14, 1, 31, 10, 6, 3, 7],
    "sino": [4, 3, 7, 0, 36, 1, 31, 12, 6, 5, 6, 2, 0, 14, 1, 31, 11, 7, 4, 6,
             4, 1, 40, 1, 31, 14, 7, 5, 6, 1, 0, 12, 1, 31, 10, 7, 4, 6],
    "orgao": [7, 2, 1, 0, 18, 0, 31, 0, 0, 0, 9, 2, 1, 20, 0, 31, 0, 0, 0, 9,
              3, 0, 25, 0, 31, 0, 0, 0, 9, 4, -1, 28, 0, 31, 0, 0, 0, 9],
    "guitarra": [2, 6, 3, 0, 32, 1, 31, 10, 5, 3, 8, 1, 1, 36, 1, 31, 9, 4, 3, 8,
                 1, 0, 24, 1, 31, 8, 4, 2, 8, 1, 0, 8, 1, 31, 7, 5, 2, 8],
    "baixo": [0, 5, 1, 0, 33, 1, 31, 12, 4, 4, 9, 3, 0, 40, 1, 31, 14, 5, 5, 9,
              1, 0, 26, 1, 31, 10, 4, 3, 9, 1, 0, 6, 1, 31, 6, 4, 2, 9],
    "cordas": [4, 5, 1, 1, 30, 0, 14, 5, 0, 1, 5, 1, -1, 13, 0, 13, 4, 0, 1, 6,
               2, -1, 36, 0, 14, 5, 0, 1, 5, 1, 1, 13, 0, 13, 4, 0, 1, 6],
    "coral": [4, 2, 1, 1, 38, 0, 13, 4, 0, 1, 5, 1, -1, 12, 0, 12, 4, 0, 1, 6,
              3, 0, 48, 0, 13, 4, 0, 1, 5, 1, 1, 14, 0, 12, 4, 0, 1, 6],
    "metais": [4, 6, 1, 0, 26, 1, 19, 8, 0, 2, 8, 1, 1, 12, 1, 24, 7, 0, 1, 8,
               1, -1, 28, 1, 18, 8, 0, 2, 8, 1, 0, 12, 1, 23, 7, 0, 1, 8],
    "flauta": [4, 1, 2, 0, 46, 0, 18, 6, 0, 2, 8, 1, 0, 11, 0, 17, 5, 0, 1, 8,
               1, 1, 48, 0, 18, 6, 0, 2, 8, 2, 0, 24, 0, 17, 5, 0, 2, 8],
    "sintetizador": [3, 6, 1, 0, 27, 0, 31, 6, 0, 2, 9, 2, 1, 34, 0, 31, 8, 0, 3, 9,
                     1, -1, 30, 0, 31, 6, 0, 2, 9, 1, 0, 8, 0, 31, 5, 0, 1, 9],
}
FM_ID = {nome: i for i, nome in enumerate(_FM)}
FM_PATCHES = np.array(list(_FM.values()), np.int64)

# Percussão -----------------------------------------------------------------
BATERIA = ["bumbo", "caixa", "chimbal", "aberto", "tom", "prato"]


def tipo_bateria(nota: int) -> str:
    if nota in (35, 36):
        return "bumbo"
    if nota in (37, 38, 39, 40):
        return "caixa"
    if nota in (41, 43, 45, 47, 48, 50, 60, 61, 62, 63, 64, 65, 66):
        return "tom"
    if nota == 46:
        return "aberto"
    if nota in (49, 51, 52, 53, 55, 57, 59):
        return "prato"
    return "chimbal"


@lru_cache(maxsize=None)
def amostras_bateria(taxa: int) -> list[np.ndarray]:
    rng = np.random.default_rng(816)

    def t(d):
        return np.arange(int(d * taxa)) / taxa

    def agudo(x):
        return np.diff(x, prepend=0)

    def tambor(d, f0, f1, queda, amort):
        x = t(d)
        return np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-x * queda)) / taxa) * np.exp(-x * amort)

    x = t(.22)
    caixa = (.45 * tambor(.22, 280, 180, 40, 22)
             + .6 * rng.uniform(-1, 1, len(x)) * np.exp(-x * 19))
    sons = [tambor(.26, 190, 48, 32, 13) + .15 * rng.uniform(-1, 1, len(t(.26))) * np.exp(-t(.26) * 160), caixa]
    for d, am in ((.06, 75), (.3, 12)):
        sons.append(.5 * agudo(rng.uniform(-1, 1, len(t(d)))) * np.exp(-t(d) * am))
    sons.append(tambor(.3, 210, 105, 18, 11))
    sons.append(.5 * agudo(rng.uniform(-1, 1, len(t(.8)))) * np.exp(-t(.8) * 4.5))
    return [s / np.abs(s).max() * .95 for s in sons]


# Amostras do SNES ----------------------------------------------------------
def _parciais(nome):
    h = np.arange(1, 33)
    if nome == "piano":
        return 1 / h ** 1.6 * (1 - .5 * (h % 7 == 0))
    if nome == "sino":
        a = np.zeros(32); a[[0, 3, 9]] = 1, .45, .12
        return a
    if nome == "orgao":
        a = np.zeros(32); a[[0, 1, 2, 3, 5, 7]] = 1, .7, .5, .35, .2, .2
        return a
    if nome == "guitarra":
        return np.abs(np.sin(np.pi * h * .18)) / h ** 1.15
    if nome == "baixo":
        return np.abs(np.sin(np.pi * h * .3)) / h ** 1.35
    if nome == "cordas":
        return 1 / h ** 1.1
    if nome == "coral":
        f = h * 262
        return (np.exp(-((f - 700) / 260) ** 2) + .5 * np.exp(-((f - 1150) / 260) ** 2)
                + .12 * np.exp(-((f - 2700) / 400) ** 2) + .4 * (h == 1))
    if nome == "metais":
        return np.exp(-((h - 3.0) / 4.2) ** 2) / h ** .35
    if nome == "flauta":
        a = np.zeros(32); a[:4] = 1, .28, .1, .03
        return a
    return (h % 2) / h                      # sintetizador: quadrada


# ataque, queda, sustentação, queda lenta, soltura (segundos; nível 0..1)
_ADSR = {"piano": (.002, .25, .45, 1.4, .09), "sino": (.002, .3, .4, .9, .25),
         "orgao": (.006, .5, .95, 60, .04), "guitarra": (.002, .2, .55, 1.1, .07),
         "baixo": (.002, .15, .7, 1.6, .05), "cordas": (.07, .5, .85, 60, .14),
         "coral": (.09, .5, .9, 60, .16), "metais": (.018, .12, .75, 60, .06),
         "flauta": (.035, .2, .85, 60, .07), "sintetizador": (.004, .1, .75, 60, .05)}
_DEDILHADOS = {"piano", "guitarra", "baixo"}


@lru_cache(maxsize=1)
def banco_snes() -> dict:
    """Cada instrumento tem uma amostra grave e uma aguda, ambas em BRR."""
    dados, ini, fim, laco, raiz, adsr, ids = [], [], [], [], [], [], {}
    pos = 0

    def juntar(x, lc, r, env):
        nonlocal pos
        y = brr(x, lc)
        dados.append(y); ini.append(pos); pos += len(y); fim.append(pos)
        laco.append(lc); raiz.append(r); adsr.append(env)
        return len(ini) - 1

    rng = np.random.default_rng(16)
    for nome, env in _ADSR.items():
        for ciclos_base, faixa in ((1, "grave"), (4, "agudo")):
            grosso = nome in ("cordas", "coral")
            comp = 4096 if grosso else 256
            ciclos = 16 * ciclos_base if grosso else ciclos_base
            amp = _parciais(nome)
            usa = [(h + 1, a) for h, a in enumerate(amp)
                   if a > 1e-3 and (h + 1) * ciclos < comp * .42]
            t = np.arange(comp) / comp
            seno = lambda k, fs: np.sin(2 * np.pi * (k * t + fs))
            if grosso:                     # três vozes levemente desafinadas
                onda = sum(a * seno(h * ciclos + d, rng.random())
                           for h, a in usa for d in (-1, 0, 1))
            else:
                onda = sum(a * seno(h * ciclos, .03 * h * h % 1) for h, a in usa)
            if nome in _DEDILHADOS:        # ataque brilhante que decai até o laço
                voltas = 6
                tt = np.arange(comp * voltas) / comp
                queda = 1 - tt / voltas
                corpo = sum(a * (1 + 1.6 * queda ** 2 * min(h, 6) / 3)
                            * np.sin(2 * np.pi * (h * ciclos * tt + .03 * h * h % 1))
                            for h, a in usa)
                x, lc = np.concatenate([corpo, onda]), comp * voltas
            else:
                x, lc = onda, 0
            x = x / np.abs(x).max() * .9
            ids[(nome, faixa)] = juntar(x, lc, TAXA_SNES * ciclos / comp, env)
    for nome, x in zip(BATERIA, amostras_bateria(16000)):
        ids[nome] = juntar(x, -1, 16000.0, (.001, 9., 1., 60., .2))
    return dict(dados=np.concatenate(dados), ini=np.array(ini), fim=np.array(fim),
                laco=np.array(laco), raiz=np.array(raiz), adsr=np.array(adsr), ids=ids)
