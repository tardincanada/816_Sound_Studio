"""Emulação dos chips de som. Cada função recebe os registradores de um canal,
um valor por quadro de 1/60 s, e devolve o áudio desse canal em 44,1 kHz.

NES   RP2A03: 2 pulsos, 1 triângulo, 1 ruído
SMS   SN76489 (PSG): 3 ondas quadradas, 1 ruído
SNES  S-DSP: 8 vozes de amostras BRR com filtro gaussiano
MD    YM2612: 6 canais FM de 4 operadores (o 6º vira DAC) + PSG
"""
from __future__ import annotations

import sys

import numpy as np
from numba import njit
from scipy import signal

CACHE = not getattr(sys, "frozen", False)   # no .exe o Numba não tem onde guardar
TAXA = 44100
FPS = 60
POR_QUADRO = TAXA // FPS          # 735 exatos
SOBRE = 8                         # sobreamostragem dos geradores de onda
CLOCK_NES = 1789772.5
CLOCK_PSG = 3579545.0
TAXA_FM = 7670453.0 / 144         # ~53267 Hz
TAXA_SNES = 32000

_FIR = signal.firwin(8 * SOBRE * 2 + 1, 0.9 / SOBRE).astype(np.float32)

DUTIES = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0],
                   [0, 1, 1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1, 1, 1]], np.float32)
TRIANGULO = np.array([list(range(15, -1, -1)) + list(range(16))], np.float32)
QUADRADA = np.array([[1, 0]], np.float32)
PERIODOS_RUIDO = np.array([4, 8, 16, 32, 64, 96, 128, 160, 202, 254,
                           380, 508, 762, 1016, 2034, 4068])
VOL_PSG = np.array([10 ** (-2 * a / 20) for a in range(15)] + [0.0])


# ------------------------------------------------- conversão de registradores
def periodo_nes(freq, triangulo=False):
    """Registrador de 11 bits; o triângulo soa uma oitava abaixo do pulso."""
    div = 32 if triangulo else 16
    return np.clip(np.round(CLOCK_NES / (div * np.maximum(freq, 1e-3))) - 1, 8, 2047)


def freq_nes(periodo, triangulo=False):
    return CLOCK_NES / ((32 if triangulo else 16) * (periodo + 1))


def periodo_psg(freq):
    """Registrador de 10 bits: nada abaixo de ~109 Hz."""
    return np.clip(np.round(CLOCK_PSG / (32 * np.maximum(freq, 1e-3))), 1, 1023)


def freq_psg(periodo):
    return CLOCK_PSG / (32 * periodo)


def fnum_fm(freq):
    """(fnum de 11 bits, bloco de 3 bits) do YM2612."""
    f = np.maximum(freq, 1e-3) * 2 ** 21 / TAXA_FM
    bloco = np.clip(np.ceil(np.log2(f / 1300.0)), 0, 7)
    return (np.clip(np.round(f / 2 ** bloco), 0, 2047).astype(np.int64),
            bloco.astype(np.int64))


# --------------------------------------------------------- pulsos e ruído
@njit(cache=CACHE, nogil=True)
def _filtrar(buf, fir, saida, base):
    n = len(fir)
    for i in range(POR_QUADRO):
        s = 0.0
        o = i * SOBRE
        for j in range(n):
            s += buf[o + j] * fir[j]
        saida[base + i] = s
    buf[:n] = buf[POR_QUADRO * SOBRE:POR_QUADRO * SOBRE + n].copy()


@njit(cache=CACHE, nogil=True)
def _onda(freq, vol, forma, tabelas, fir):
    """Freq 0 congela a fase, como o triângulo do NES faz ao calar."""
    q, n = len(freq), len(fir)
    passos = tabelas.shape[1]
    saida = np.zeros(q * POR_QUADRO, np.float32)
    buf = np.zeros(POR_QUADRO * SOBRE + n, np.float32)
    fase = 0.0
    for f in range(q):
        inc = freq[f] * passos / (TAXA * SOBRE)
        for i in range(POR_QUADRO * SOBRE):
            fase += inc
            if fase >= passos:
                fase -= passos * int(fase / passos)
            buf[n + i] = tabelas[forma[f], int(fase)] * vol[f]
        _filtrar(buf, fir, saida, f * POR_QUADRO)
    return saida


@njit(cache=CACHE, nogil=True)
def _ruido(freq, vol, psg, fir):
    q, n = len(freq), len(fir)
    saida = np.zeros(q * POR_QUADRO, np.float32)
    buf = np.zeros(POR_QUADRO * SOBRE + n, np.float32)
    reg = 0x8000 if psg else 1
    fase = 0.0
    for f in range(q):
        inc = freq[f] / (TAXA * SOBRE)
        for i in range(POR_QUADRO * SOBRE):
            fase += inc
            while fase >= 1:
                fase -= 1
                if psg:           # 16 bits, realimentação nos bits 0 e 3
                    b = (reg ^ (reg >> 3)) & 1
                    reg = (reg >> 1) | (b << 15)
                else:             # 15 bits, realimentação nos bits 0 e 1
                    b = (reg ^ (reg >> 1)) & 1
                    reg = (reg >> 1) | (b << 14)
            bit = (reg & 1) if psg else 1 - (reg & 1)
            buf[n + i] = bit * vol[f]
        _filtrar(buf, fir, saida, f * POR_QUADRO)
    return saida


def _sem_dc(x, corte=30.0):
    a = np.exp(-2 * np.pi * corte / TAXA)
    return signal.lfilter([1, -1], [1, -a], x).astype(np.float32)


def nes_pulso(periodo, vol, duty):
    x = _onda(np.where(vol > 0, freq_nes(periodo), 0), vol.astype(np.float64),
              duty.astype(np.int64), DUTIES, _FIR)
    x = np.maximum(x, 0)
    return _sem_dc(95.88 * x / (8128 + 100 * x))        # mixer não linear


def nes_triangulo(periodo, ligado):
    x = _onda(np.where(ligado, freq_nes(periodo, True), 0), np.ones(len(periodo)),
              np.zeros(len(periodo), np.int64), TRIANGULO, _FIR)
    x = np.maximum(x, 0)
    return _sem_dc(159.79 * x / (8227 + 100 * x))


def nes_ruido(indice, vol):
    x = _ruido(CLOCK_NES / PERIODOS_RUIDO[indice], vol.astype(np.float64), False, _FIR)
    x = np.maximum(x, 0)
    return _sem_dc(159.79 * x / (12241 + 100 * x))


def psg_quadrada(periodo, aten):
    v = VOL_PSG[aten]
    return _sem_dc(_onda(np.where(v > 0, freq_psg(periodo), 0), v,
                         np.zeros(len(v), np.int64), QUADRADA, _FIR))


def psg_ruido(indice, aten):
    """indice 0, 1, 2: relógio / 512, 1024, 2048."""
    return _sem_dc(_ruido(CLOCK_PSG / (512 * 2.0 ** indice), VOL_PSG[aten], True, _FIR))


# ------------------------------------------------------------------ YM2612
_i = np.arange(256)
LOGSIN = np.round(-np.log2(np.sin((2 * _i + 1) * np.pi / 1024)) * 256).astype(np.int64)
EXP = np.round((2 ** (1 - (_i + 1) / 256)) * 1024).astype(np.int64)
EG_INC = np.array(
    [[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 1, 0, 1], [0, 1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1],
     [1] * 8, [1, 1, 1, 2, 1, 1, 1, 2], [1, 2] * 4, [1, 2, 2, 2, 1, 2, 2, 2]], np.int64)
DETUNE = np.array([
    [0] * 32,
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8],
    [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 16, 16, 16],
    [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 22, 22, 22, 22]],
    np.int64)
PORTADORAS = np.array([[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1],
                       [0, 1, 0, 1], [0, 1, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]], np.int64)


@njit(cache=CACHE, nogil=True)
def _op(fase, mod, env, logsin, expo):
    if env >= 1023:
        return 0
    p = (fase + mod) & 1023
    q = p & 255
    if p & 256:
        q = 255 - q
    a = logsin[q] + (env << 2)
    e = a >> 8
    if e > 13:
        return 0
    v = (expo[a & 255] << 2) >> e
    return -v if p & 512 else v


@njit(cache=CACHE, nogil=True)
def _fm(fnum, bloco, disparo, segura, patch, tl_extra, patches,
        logsin, expo, eg_inc, detune, portadoras, razao):
    """patch: [alg, fb, (mul, dt, tl, rs, ar, d1r, d2r, d1l, rr) x 4 operadores]"""
    q = len(fnum)
    total = int(q * razao)
    saida = np.zeros(total, np.float32)
    fase, nivel = np.zeros(4, np.int64), np.full(4, 1023, np.int64)
    estado = np.full(4, 3, np.int64)       # 0 ataque, 1 decai, 2 sustenta, 3 solta
    inc, taxa = np.zeros(4, np.int64), np.zeros((4, 4), np.int64)
    tl, sl = np.zeros(4, np.int64), np.zeros(4, np.int64)
    fb1 = fb2 = 0
    relogio, conta = 0, 0
    o = np.zeros(4, np.int64)
    n = 0
    for f in range(q):
        p = patches[patch[f]]
        alg, fb = p[0], p[1]
        fn = fnum[f]
        n4 = (fn >> 10) & 1
        b9, b8, b7 = (fn >> 9) & 1, (fn >> 8) & 1, (fn >> 7) & 1
        n3 = (b9 | b8 | b7) if n4 else (b9 & b8 & b7)
        kc = (bloco[f] << 2) | (n4 << 1) | n3
        for k in range(4):
            b = 2 + 9 * k
            base = (fn << bloco[f]) >> 1
            d = p[b + 1]
            base = max(0, base + (-detune[-d, kc] if d < 0 else detune[d, kc]))
            inc[k] = base * p[b] if p[b] else base >> 1
            tl[k] = min(127, p[b + 2] + (tl_extra[f] if portadoras[alg, k] else 0)) << 3
            rks = kc >> (3 - p[b + 3])
            for r in range(3):
                v = p[b + 4 + r]
                taxa[k, r] = min(63, 2 * v + rks) if v else 0
            taxa[k, 3] = min(63, 4 * p[b + 8] + 2 + rks)
            sl[k] = 992 if p[b + 7] == 15 else p[b + 7] << 5
            if disparo[f]:
                fase[k] = 0
                estado[k] = 0
                if taxa[k, 0] >= 62:
                    nivel[k] = 0
            elif not segura[f]:
                estado[k] = 3
        ate = int((f + 1) * razao)
        while n < ate:
            relogio += 1
            if relogio == 3:               # o envelope anda a 1/3 da taxa
                relogio = 0
                conta += 1
                for k in range(4):
                    r = taxa[k, estado[k]]
                    if r == 0:
                        continue
                    desl = max(0, 11 - (r >> 2))
                    if conta & ((1 << desl) - 1):
                        continue
                    ciclo = (conta >> desl) & 7
                    if r < 48:
                        ad = eg_inc[r & 3, ciclo]
                    elif r < 60:
                        ad = eg_inc[4 + (r & 3), ciclo] << ((r >> 2) - 12)
                    else:
                        ad = 8
                    if estado[k] == 0:
                        if r >= 62:
                            nivel[k] = 0
                        else:
                            nivel[k] += (~nivel[k] * ad) >> 4
                        if nivel[k] <= 0:
                            nivel[k] = 0
                            estado[k] = 1
                    else:
                        nivel[k] = min(1023, nivel[k] + ad)
                    if estado[k] == 1 and nivel[k] >= sl[k]:
                        estado[k] = 2
            for k in range(4):
                fase[k] = (fase[k] + inc[k]) & 0xFFFFF
            m = (fb1 + fb2) >> (10 - fb) if fb else 0
            o[0] = _op(fase[0] >> 10, m, min(1023, nivel[0] + tl[0]), logsin, expo)
            fb2, fb1 = fb1, o[0]
            if alg == 0 or alg == 3 or alg == 4 or alg == 5 or alg == 6:
                m2 = o[0]
            else:
                m2 = 0
            o[1] = _op(fase[1] >> 10, m2 >> 1, min(1023, nivel[1] + tl[1]), logsin, expo)
            if alg == 0 or alg == 2:
                m3 = o[1]
            elif alg == 1:
                m3 = o[0] + o[1]
            elif alg == 5:
                m3 = o[0]
            else:
                m3 = 0
            o[2] = _op(fase[2] >> 10, m3 >> 1, min(1023, nivel[2] + tl[2]), logsin, expo)
            if alg == 0 or alg == 1 or alg == 4:
                m4 = o[2]
            elif alg == 2:
                m4 = o[0] + o[2]
            elif alg == 3:
                m4 = o[1] + o[2]
            elif alg == 5:
                m4 = o[0]
            else:
                m4 = 0
            o[3] = _op(fase[3] >> 10, m4 >> 1, min(1023, nivel[3] + tl[3]), logsin, expo)
            s = 0
            for k in range(4):
                if portadoras[alg, k]:
                    s += o[k] >> 5         # DAC de 9 bits: a aspereza do Mega Drive
            saida[n] = min(255, max(-256, s)) / 256.0
            n += 1
    return saida


@njit(cache=CACHE, nogil=True)
def _reamostrar(x, taxa, n_saida, nucleo, resol):
    """Interpolação sinc janelada de qualquer taxa para 44,1 kHz."""
    meia = (len(nucleo) - 1) // (2 * resol)
    y = np.zeros(n_saida, np.float32)
    passo = taxa / TAXA
    for i in range(n_saida):
        c = i * passo
        k0 = int(c)
        s = 0.0
        for k in range(max(0, k0 - meia + 1), min(len(x), k0 + meia + 1)):
            s += x[k] * nucleo[int((k - c + meia) * resol + 0.5)]
        y[i] = s
    return y


def _nucleo(corte, meia=16, resol=512):
    t = np.arange(-meia * resol, meia * resol + 1) / resol
    return (corte * np.sinc(corte * t) * np.kaiser(len(t), 7)).astype(np.float32), resol


_NUC_FM = _nucleo(0.79)
_NUC_SNES = _nucleo(0.95)


def fm_canal(freq, disparo, segura, patch, tl_extra, patches):
    fn, bl = fnum_fm(freq)
    x = _fm(fn, bl, disparo, segura, patch.astype(np.int64), tl_extra.astype(np.int64),
            patches, LOGSIN, EXP, EG_INC, DETUNE, PORTADORAS, TAXA_FM / FPS)
    return _sem_dc(_reamostrar(x, TAXA_FM, len(freq) * POR_QUADRO, *_NUC_FM))


@njit(cache=CACHE, nogil=True)
def _dac(q, quadros, ids, vols, dados, ini, fim, taxa):
    """Canal 6 do Mega Drive tocando amostras de 8 bits, uma por vez."""
    saida = np.zeros(q * POR_QUADRO, np.float32)
    for e in range(len(quadros)):
        a = quadros[e] * POR_QUADRO
        b = quadros[e + 1] * POR_QUADRO if e + 1 < len(quadros) else len(saida)
        for i in range(a, b):
            p = ini[ids[e]] + int((i - a) * taxa / TAXA)
            if p >= fim[ids[e]]:
                break
            saida[i] = np.round(dados[p] * vols[e] * 127) / 128
    return saida


def dac_amostras(q, eventos, banco, taxa=16000):
    dados = np.concatenate(banco).astype(np.float32)
    fim = np.cumsum([len(b) for b in banco])
    ini = fim - [len(b) for b in banco]
    ev = np.array(eventos, float).reshape(-1, 3)
    return _dac(q, ev[:, 0].astype(np.int64), ev[:, 1].astype(np.int64), ev[:, 2],
                dados, ini, fim, taxa)


# ------------------------------------------------------------------- S-DSP
@njit(cache=CACHE, nogil=True)
def _brr(x, laco):
    """Codifica e decodifica em BRR (9 bytes para cada 16 amostras)."""
    y = np.zeros(len(x), np.int64)
    p1 = p2 = 0
    tent = np.zeros(16, np.int64)
    melhor = np.zeros(16, np.int64)
    for b in range(0, len(x), 16):
        erro_min = 1e30
        for filtro in range(4):
            if filtro and (b == 0 or b == laco):
                continue                   # sem histórico no começo e no laço
            for desl in range(13):
                a1, a2, erro = p1, p2, 0.0
                for i in range(16):
                    if filtro == 0:
                        prev = 0
                    elif filtro == 1:
                        prev = (a1 * 15) >> 4
                    elif filtro == 2:
                        prev = (a1 * 61 >> 5) - (a2 * 15 >> 4)
                    else:
                        prev = (a1 * 115 >> 6) - (a2 * 13 >> 4)
                    alvo = x[b + i] - prev
                    passo = 1 << desl
                    nib = int(np.round(alvo / passo))
                    nib = max(-8, min(7, nib))
                    v = max(-32768, min(32767, prev + nib * passo))
                    tent[i] = v
                    erro += float(v - x[b + i]) ** 2
                    a2, a1 = a1, v
                if erro < erro_min:
                    erro_min = erro
                    melhor[:] = tent
        y[b:b + 16] = melhor
        p1, p2 = melhor[15], melhor[14]
    return y


def brr(x, laco=-1):
    x = np.asarray(x)
    x = np.pad(x, (0, -len(x) % 16))
    return _brr(np.round(np.clip(x, -1, 1) * 30000).astype(np.int64), laco).astype(np.float32) / 32768


@njit(cache=CACHE, nogil=True)
def _snes(q, passo, disparo, segura, inst, vol, dados, ini, fim, laco, adsr):
    por = TAXA_SNES / FPS
    saida = np.zeros(int(q * por), np.float32)
    pos, env, estado, at = 0.0, 0.0, 3, 0
    n, ligado = 0, False
    v = 0.0
    for f in range(q):
        if disparo[f]:
            at, pos, env, estado, ligado = inst[f], 0.0, 0.0, 0, True
        elif not segura[f]:
            estado = 3
        a, d, s, sr, r = adsr[at]
        ka, kd = 1 / (a * TAXA_SNES), np.exp(-1 / (d * TAXA_SNES))
        ks, kr = np.exp(-1 / (sr * TAXA_SNES)), np.exp(-1 / (r * TAXA_SNES))
        i0, comp, lc = ini[at], fim[at] - ini[at], laco[at]
        ate = int((f + 1) * por)
        while n < ate:
            v += (vol[f] - v) * 0.01
            if ligado:
                if estado == 0:
                    env += ka
                    if env >= 1:
                        env, estado = 1.0, 1
                elif estado == 1:
                    env *= kd
                    if env <= s:
                        estado = 2
                elif estado == 2:
                    env *= ks
                else:
                    env *= kr
                k = int(pos)
                fr = pos - k
                soma = peso = 0.0
                for j in range(-1, 3):     # janela gaussiana de 4 pontos
                    g = np.exp(-(j - fr) ** 2 / 0.8)
                    kk = k + j
                    if kk >= comp:
                        kk = kk - comp + lc if lc >= 0 else -1
                    if kk >= 0:
                        soma += g * dados[i0 + kk]
                    peso += g
                saida[n] = soma / peso * int(env * 2047) / 2048 * v
                pos += passo[f]
                if pos >= comp:
                    if lc < 0:
                        ligado = False
                    else:
                        pos = lc + (pos - lc) % (comp - lc)
            n += 1
    return saida


@njit(cache=CACHE, nogil=True)
def _eco(x, atraso, volta, nivel):
    """Eco do S-DSP: linha de atraso com um filtro que escurece cada repetição."""
    y = x.copy()
    linha = np.zeros(atraso, np.float32)
    h1 = h2 = 0.0
    for i in range(len(x)):
        p = i % atraso
        e = linha[p]
        fe = 0.25 * h2 + 0.5 * h1 + 0.25 * e
        h2, h1 = h1, e
        y[i] = x[i] + nivel * fe
        linha[p] = x[i] + volta * fe
    return y


def snes_voz(q, freq, disparo, segura, inst, vol, banco, eco):
    passo = np.minimum(freq / banco["raiz"][inst], 0x3FFF / 0x1000)
    x = _snes(q, passo, disparo, segura, inst.astype(np.int64), vol.astype(np.float64),
              banco["dados"], banco["ini"], banco["fim"], banco["laco"], banco["adsr"])
    if eco:
        x = _eco(x, int(0.160 * TAXA_SNES), 0.35, 0.32)
    return _sem_dc(_reamostrar(x, float(TAXA_SNES), q * POR_QUADRO, *_NUC_SNES))
