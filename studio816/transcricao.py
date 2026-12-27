"""Transforma áudio gravado em notas.

As notas vêm do modelo Basic Pitch (Spotify, Apache 2.0), rodando localmente.
A percussão, que o modelo ignora, é detectada pela energia em três faixas.
"""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from .modelo import ErroDeArquivo, Musica, Nota

TAXA, SALTO, JANELA, SOBRA = 22050, 256, 43844, 30
MODELO = Path(__file__).parent / "modelos" / "basic_pitch.onnx"
DURACAO_MAX = 10 * 60


def carregar_audio(caminho) -> np.ndarray:
    try:
        with sf.SoundFile(str(caminho)) as f:
            if f.frames / f.samplerate > DURACAO_MAX:
                raise ErroDeArquivo("O áudio passa de 10 minutos. Use um trecho menor.")
            x, sr = f.read(dtype="float32", always_2d=True), f.samplerate
    except sf.LibsndfileError as e:
        raise ErroDeArquivo("Não consegui abrir este áudio. Use WAV, MP3, FLAC ou OGG.") from e
    x = x.mean(axis=1)
    if sr != TAXA:
        g = gcd(sr, TAXA)
        x = signal.resample_poly(x, TAXA // g, sr // g).astype(np.float32)
    if len(x) < TAXA // 4 or not np.any(np.abs(x) > 1e-4):
        raise ErroDeArquivo("O áudio está vazio ou em silêncio.")
    return x


def _inferir(x, progresso):
    import onnxruntime as ort
    op = ort.SessionOptions()
    op.log_severity_level = 3
    sessao = ort.InferenceSession(str(MODELO), op, providers=["CPUExecutionProvider"])
    passo = JANELA - SOBRA * SALTO
    y = np.concatenate([np.zeros(SOBRA // 2 * SALTO, np.float32), x])
    inicios = range(0, len(y), passo)
    notas, ataques, tempos = [], [], []
    for k, i in enumerate(inicios):
        w = y[i:i + JANELA]
        w = np.pad(w, (0, JANELA - len(w)))[None, :, None]
        n, a = sessao.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                          {"serving_default_input_2:0": w})
        # Só os quadros que pertencem a este passo, para os tempos não se sobreporem.
        t = (i + np.arange(172 - SOBRA) * SALTO) / TAXA
        usa = t < (i + passo) / TAXA
        corte = slice(SOBRA // 2, -(SOBRA // 2))
        notas.append(n[0, corte][usa])
        ataques.append(a[0, corte][usa])
        tempos.append(t[usa])
        progresso((k + 1) / len(inicios))
    return np.concatenate(notas), np.concatenate(ataques), np.concatenate(tempos)


def _decodificar(quadros, ataques, tempos, limiar_ataque, limiar_nota, min_quadros=6, tol=11):
    n = len(quadros)
    difs = [np.pad(quadros, ((d, 0), (0, 0)))[:n] for d in (1, 2)]
    dif = np.maximum(np.min([quadros - d for d in difs], axis=0), 0)
    dif[:2] = 0
    if dif.max() > 0:
        ataques = np.maximum(ataques, dif * ataques.max() / dif.max())
    ti, fi = signal.argrelmax(np.pad(ataques, ((1, 1), (0, 0))), axis=0)
    ti = ti - 1
    forte = ataques[ti, fi] >= limiar_ataque
    ti, fi = ti[forte], fi[forte]
    ordem = np.argsort(ti)[::-1]
    resta, saida = quadros.copy(), []

    def fim_da_nota(i, f, passo):
        k = 0
        while 0 < i < n - 1 and k < tol:
            k = k + 1 if resta[i, f] < limiar_nota else 0
            i += passo
        return i - k * passo

    def registrar(a, b, f):
        if b - a <= min_quadros:
            return
        saida.append((tempos[a], tempos[min(b, n - 1)], f + 21, float(quadros[a:b, f].mean())))

    for a, f in zip(ti[ordem], fi[ordem]):
        if a >= n - 1:
            continue
        b = fim_da_nota(a + 1, f, 1)
        if b - a <= min_quadros:
            continue
        registrar(a, b, f)
        resta[a:b, max(0, f - 1):f + 2] = 0
    # Notas sustentadas cujo ataque passou despercebido.
    for _ in range(20_000):
        m, f = np.unravel_index(np.argmax(resta), resta.shape)
        if resta[m, f] <= limiar_nota:
            break
        a, b = fim_da_nota(m - 1, f, -1) + 1, fim_da_nota(m + 1, f, 1)
        a = max(0, min(a, m))
        registrar(a, b, f)
        resta[a:max(b, m + 1), max(0, f - 1):f + 2] = 0
    return saida


def _percussao(x) -> list[Nota]:
    """Separa a parte percussiva (filtro de mediana) e classifica os ataques."""
    f, t, z = signal.stft(x, TAXA, nperseg=1024, noverlap=1024 - SALTO)
    mag = np.abs(z).astype(np.float32)
    harm = ndimage.median_filter(mag, size=(1, 17))
    perc = ndimage.median_filter(mag, size=(17, 1))
    p = mag * (perc ** 2 / (perc ** 2 + harm ** 2 + 1e-10))
    total = float(np.sqrt((mag ** 2).mean())) + 1e-9
    if float(np.sqrt((p ** 2).mean())) / total < 0.22:
        return []                      # praticamente sem bateria
    faixas = {36: (30, 130), 38: (1200, 5000), 42: (7000, 11000)}
    picos = {}
    for nota, (a, b) in faixas.items():
        banda = np.log1p(200 * p[(f >= a) & (f < b)] / total).mean(axis=0)
        fluxo = np.maximum(np.diff(banda, prepend=banda[0]), 0)
        base = ndimage.uniform_filter1d(fluxo, 87)
        alto = np.percentile(fluxo, 99.5)
        if alto < 0.15:
            continue
        idx, _ = signal.find_peaks(fluxo - base, height=0.35 * alto, distance=7)
        picos[nota] = [(t[i], min(1.0, 0.45 + 0.5 * fluxo[i] / alto)) for i in idx]
    # Caixa e bumbo também têm agudos: o chimbal só conta quando está sozinho.
    fortes = np.array(sorted(s for k in (36, 38) for s, _ in picos.get(k, [])))
    notas = []
    for k, lista in picos.items():
        for s, v in lista:
            if k == 42 and len(fortes) and np.abs(fortes - s).min() < 0.035:
                continue
            notas.append(Nota(float(s), float(s) + 0.08, k, float(v), 1, -1, True))
    return notas


def transcrever(caminho, sensibilidade: float = 0.5, detectar_bateria: bool = True,
                progresso=lambda p: None) -> Musica:
    """sensibilidade: 0 = só as notas mais claras, 1 = tudo o que o modelo ouvir."""
    x = carregar_audio(caminho)
    q, a, t = _inferir(x, lambda p: progresso(0.9 * p))
    s = float(np.clip(sensibilidade, 0, 1))
    eventos = _decodificar(q, a, t, 0.7 - 0.4 * s, 0.42 - 0.24 * s)
    if not eventos:
        raise ErroDeArquivo("Não reconheci notas neste áudio. "
                            "Tente aumentar a sensibilidade da transcrição.")
    topo = np.percentile([e[3] for e in eventos], 95)
    notas = [Nota(float(i), float(f), int(h), float(np.clip(0.35 + 0.6 * v / topo, 0.3, 1)))
             for i, f, h, v in eventos]
    if detectar_bateria:
        notas += _percussao(x)
    progresso(1.0)
    notas.sort(key=lambda n: (n.inicio, n.altura))
    return Musica(Path(caminho).stem, notas, {0: "Áudio", 1: "Percussão"},
                  ["Notas reconhecidas automaticamente: confira de ouvido."])
