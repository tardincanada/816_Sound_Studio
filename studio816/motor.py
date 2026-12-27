"""Escreve os registradores de cada canal e gera o áudio."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import chips, timbres
from .arranjo import Arranjo, Pista
from .chips import FPS, POR_QUADRO, TAXA


@dataclass
class Resultado:
    arranjo: Arranjo
    canais: np.ndarray       # int16 [amostras, canais], cada canal separado
    ganhos: np.ndarray       # [canais, 2] volume esquerdo e direito

    def misturar(self, a=0, b=None, mudos=()) -> np.ndarray:
        g = self.ganhos.copy()
        g[list(mudos)] = 0
        return self.canais[a:b].astype(np.float32) @ g


# (nível inicial, nível sustentado, quadros até sustentar, queda por segundo)
_ENV = {"piano": (1, .6, 8, 1.3), "sino": (1, .45, 10, 2.2), "orgao": (.85, .85, 1, 0),
        "guitarra": (1, .65, 5, 1.5), "baixo": (1, .8, 4, .7), "cordas": (.45, .8, 10, 0),
        "coral": (.35, .8, 14, 0), "metais": (1, .75, 7, .1), "flauta": (.7, .85, 5, 0),
        "sintetizador": (1, .8, 6, .1)}
_DUTY = {"piano": 1, "sino": 0, "orgao": 2, "guitarra": 0, "baixo": 1, "cordas": 2,
         "coral": 2, "metais": 1, "flauta": 2, "sintetizador": 1}


def _idade(p: Pista):
    """Quadros desde o último ataque."""
    i = np.arange(p.q)
    return i - np.maximum.accumulate(np.where(p.disparo, i, 0))


def _freq(p: Pista, vibrato: bool, idade):
    h = p.altura.copy()
    ult = np.maximum.accumulate(np.where(h >= 0, np.arange(p.q), 0))
    h = h[ult]                       # a soltura continua na última altura
    if vibrato and p.papel in ("solo", "eco"):
        prof = np.clip((idade - 16) / 20, 0, 1) * .22
        h = h + prof * np.sin(2 * np.pi * 5.6 * idade / FPS)
    return 440 * 2 ** ((h - 69) / 12)


def _envelope(p: Pista, idade):
    """Volume por quadro, com uma soltura curta de 4 quadros."""
    nivel = np.zeros(p.q)
    for fam in set(p.familia) - {""}:
        a, s, n, cai = _ENV[fam]
        m = p.familia == fam
        t = idade[m]
        nivel[m] = np.where(t < n, a + (s - a) * t / n, s * np.exp(-cai * (t - n) / FPS))
    nivel *= p.vel * (p.altura >= 0)
    for f in np.flatnonzero((p.altura[1:] < 0) & (p.altura[:-1] >= 0)) + 1:
        for k in range(4):
            if f + k >= p.q or p.altura[f + k] >= 0:
                break
            nivel[f + k] = nivel[f - 1] * (.45, .25, .12, .05)[k]
    return nivel


# Percussão no ruído: (índice do período, volumes de 0 a 15 quadro a quadro)
_RUIDO_NES = {"bumbo": (14, [13, 10, 6, 3]), "caixa": (6, [14, 13, 10, 8, 6, 5, 3, 2, 1]),
              "chimbal": (2, [7, 4, 1]), "aberto": (2, [8, 7, 6, 5, 4, 4, 3, 3, 2, 2, 1, 1]),
              "tom": (11, [12, 10, 8, 5, 3, 2]),
              "prato": (4, [12, 11, 10, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1])}
_RUIDO_PSG = {"bumbo": 2, "caixa": 1, "chimbal": 0, "aberto": 0, "tom": 2, "prato": 0}


def _ruido(p: Pista, psg):
    ind, vol = np.zeros(p.q, np.int64), np.zeros(p.q)
    for f, tipo, v in p.batidas:
        per, env = _RUIDO_NES[tipo]
        ind[f:] = _RUIDO_PSG[tipo] if psg else per
        vol[f:] = 0
        n = min(len(env), p.q - f)
        vol[f:f + n] = np.array(env[:n]) * (.4 + .6 * v)
    return ind, vol


def _aten_psg(nivel):
    """0..1 para os 16 passos de 2 dB do PSG (15 = mudo)."""
    return np.where(nivel < .03, 15,
                    np.clip(np.round(-10 * np.log10(np.maximum(nivel, 1e-3))), 0, 14)).astype(np.int64)




def gerar(arr: Arranjo, vibrato=True, eco=True, progresso=lambda x: None) -> Resultado:
    q, pistas = arr.q, arr.pistas
    if arr.console == "snes":
        timbres.banco_snes()                # monta uma vez, antes das threads
    canais = np.zeros((q * POR_QUADRO, len(pistas)), np.int16)
    ganhos = np.ones((len(pistas), 2), np.float32)
    batidas_nes = [b for p in pistas for b in p.batidas] if arr.console == "nes" else []

    def canal(c):
        p = pistas[c]
        idade = _idade(p)
        vazia = not p.batidas and not (p.altura >= 0).any()
        pan, escala = (1, 1), 1.0
        if vazia or (p.papel == "percussao" and not p.batidas):
            return
        if arr.console == "nes":
            freq = _freq(p, vibrato, idade)
            if p.papel == "percussao":
                ind, vol = _ruido(p, False)
                x = chips.nes_ruido(ind, np.round(vol))
            elif p.papel == "baixo":
                ligado = p.altura >= 0
                for f, tipo, _ in batidas_nes:   # bumbo e tom roubam o triângulo
                    if tipo in ("bumbo", "tom"):
                        seq = (165, 98, 62) if tipo == "bumbo" else (220, 165, 131, 110)
                        for k, hz in enumerate(seq[:q - f]):
                            freq[f + k], ligado[f + k] = hz, True
                x = chips.nes_triangulo(chips.periodo_nes(freq, True), ligado)
            else:
                vol = np.round(15 * np.minimum(1, _envelope(p, idade) * 1.1))
                duty = np.array([_DUTY.get(f, 1) for f in p.familia])
                if p.papel == "harmonia":
                    vol = np.round(vol * .72)
                x = chips.nes_pulso(chips.periodo_nes(freq), vol, duty)
            escala = 2.2
        elif arr.console == "sms" or "PSG" in p.nome:
            no_md = arr.console == "md"
            escala = .30 if no_md else .45
            if p.papel == "percussao":
                ind, vol = _ruido(p, True)
                x = chips.psg_ruido(ind, _aten_psg(vol / 15))
            else:
                nivel = np.minimum(1, _envelope(p, idade) * 1.1)
                nivel *= {"harmonia": .6, "eco": .5}.get(p.papel, 1)
                x = chips.psg_quadrada(chips.periodo_psg(_freq(p, vibrato, idade)), _aten_psg(nivel))
        elif arr.console == "md":
            if p.papel == "percussao":
                ids = [(f, timbres.BATERIA.index(t), .5 + .5 * v) for f, t, v in p.batidas]
                x = chips.dac_amostras(q, ids, timbres.amostras_bateria(16000))
                escala = .8
            else:
                patch = np.array([timbres.FM_ID.get(f, 0) for f in _familia_continua(p)])
                tl = np.round((1 - np.clip(p.vel, 0, 1)) * 22) + (6 if p.papel == "harmonia" else 0)
                tl = tl[np.maximum.accumulate(np.where(p.altura >= 0, np.arange(q), 0))]
                x = chips.fm_canal(_freq(p, vibrato, idade), p.disparo, p.altura >= 0,
                                   patch, tl, timbres.FM_PATCHES)
                escala = .75
                if p.nome in ("FM 2", "FM 3"):    # o Mega Drive só tem E, D ou centro
                    pan = (1.25, 0) if p.nome == "FM 2" else (0, 1.25)
        else:
            x, pan = _voz_snes(p, idade, vibrato, eco)
            escala = .8
        n = min(len(x), len(canais))
        canais[:n, c] = np.clip(x[:n] * escala * 32000, -32768, 32767).astype(np.int16)
        ganhos[c] = pan

    # Os chips rodam fora do GIL: canais em paralelo, com folga para a interface.
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 2))) as pool:
        for i, _ in enumerate(pool.map(canal, range(len(pistas)))):
            progresso((i + 1) / len(pistas))
    ganhos /= 32768
    # Volume final: pico da mistura completa em -1 dB.
    pico = max((np.abs(canais[i:i + TAXA * 10].astype(np.float32) @ ganhos).max()
                for i in range(0, len(canais), TAXA * 10)), default=0)
    if pico > 0:
        ganhos *= .89 / pico
    progresso(1.0)
    return Resultado(arr, canais, ganhos.astype(np.float32))


def _familia_continua(p):
    ult = np.maximum.accumulate(np.where(p.familia != "", np.arange(p.q), 0))
    return p.familia[ult]


def _voz_snes(p, idade, vibrato, eco):
    banco = timbres.banco_snes()
    q, ids = p.q, banco["ids"]
    if p.papel == "percussao":
        disparo, inst = np.zeros(q, bool), np.zeros(q, np.int64)
        vol, freq = np.zeros(q), np.full(q, 16000.0)
        for f, tipo, v in p.batidas:
            disparo[f] = True
            inst[f:], vol[f:] = ids[tipo], (.45 + .55 * v) * (1 if p.nome == "Voz 7" else .5)
        x = chips.snes_voz(q, freq, disparo, np.ones(q, bool), inst, vol, banco, False)
        return x, ((1, 1) if p.nome == "Voz 7" else (.75, 1.1))
    freq = _freq(p, vibrato, idade)
    fam = _familia_continua(p)
    inst = np.array([ids[(f or "piano", "agudo" if hz > 300 else "grave")]
                     for f, hz in zip(fam, freq)])
    # O vibrato não pode trocar de amostra no meio da nota.
    inst = inst[np.maximum.accumulate(np.where(p.disparo, np.arange(q), 0))]
    ult = np.maximum.accumulate(np.where(p.altura >= 0, np.arange(q), 0))
    vol = p.vel[ult] * {"solo": .85, "baixo": .9}.get(p.papel, .48)
    pan = {"Voz 3": (1.2, .5), "Voz 4": (.5, 1.2), "Voz 5": (1.1, .7), "Voz 6": (.7, 1.1)}.get(p.nome, (1, 1))
    x = chips.snes_voz(q, freq, p.disparo, p.altura >= 0, inst, vol, banco,
                       eco and p.papel != "baixo")
    return x, pan
