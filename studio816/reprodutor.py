"""Toca o resultado misturando os canais ao vivo (mudo e solo são imediatos)."""
from __future__ import annotations

import numpy as np

from .chips import TAXA


class Reprodutor:
    def __init__(self):
        self.r, self.mudos, self.volume = None, frozenset(), .8
        self.pos, self.tocando, self._fluxo = 0, False, None

    def carregar(self, r, pos: int):
        self.r, self.pos = r, max(0, min(pos, len(r.canais) - 1))

    def _chamada(self, saida, n, _tempo, _status):
        saida[:] = 0
        r, pos = self.r, self.pos
        if not self.tocando or r is None:
            return
        x = r.misturar(pos, pos + n, self.mudos) * self.volume
        saida[:len(x)] = np.clip(x, -1, 1)
        if self.pos == pos and self.r is r:   # não desfaz um salto feito agora
            self.pos = pos + len(x)
        if len(x) < n:
            self.tocando, self.pos = False, 0

    def tocar(self):
        """Pode levantar sounddevice.PortAudioError se não houver saída de som."""
        if self._fluxo is None:
            import sounddevice as sd
            f = sd.OutputStream(samplerate=TAXA, channels=2, dtype="float32",
                                latency=.06, callback=self._chamada)
            f.start()
            self._fluxo = f
        self.tocando = True

    def pausar(self):
        self.tocando = False

    def fechar(self):
        self.tocando = False
        if self._fluxo:
            self._fluxo.close()
            self._fluxo = None
