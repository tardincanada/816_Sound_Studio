import numpy as np
import pytest

from studio816 import chips, timbres
from studio816.arranjo import Opcoes, arranjar, pista_para_notas
from studio816.chips import TAXA
from studio816.exemplo import musica_exemplo
from studio816.modelo import FAMILIAS, Musica, Nota
from studio816.motor import gerar

GM = dict(zip(FAMILIAS, (0, 11, 19, 27, 33, 48, 52, 56, 73, 81)))
CONSOLES = ["nes", "sms", "snes", "md"]


def tom(x, esperado):
    """(erro em cents, correlação no período) por autocorrelação."""
    x = x - x.mean()
    n = 2 ** 16
    ac = np.fft.irfft(np.abs(np.fft.rfft(x, n)) ** 2)[:n // 2]
    ac = ac / ac[0] / (1 - np.arange(n // 2) / len(x)).clip(.05)
    lag = TAXA / esperado
    a, b = int(lag / 1.06), int(np.ceil(lag * 1.06)) + 1
    k = a + int(np.argmax(ac[a:b]))
    y0, y1, y2 = ac[k - 1:k + 2]
    k += .5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return 1200 * np.log2(TAXA / k / esperado), ac[round(k)], ac[round(k / 2)]


@pytest.mark.parametrize("console", CONSOLES)
@pytest.mark.parametrize("fam", FAMILIAS)
def test_afinacao(console, fam):
    for h in (48, 60, 72, 81):
        m = Musica("t", [Nota(0, 1, h, .9, 0, GM[fam])])
        # Uma parte só: abaixo de 55 a nota vai para o canal de baixo.
        r = gerar(arranjar(m, console, Opcoes(eco=False, vibrato=False)), False, False)
        toca = [p for p in r.arranjo.pistas if (p.altura >= 0).any()]
        assert len(toca) == 1
        x = r.misturar()[int(.12 * TAXA):int(.75 * TAXA)].sum(1)
        assert np.sqrt((x ** 2).mean()) > .02, (h, "sem som")
        cents, no_periodo, na_metade = tom(x, 440 * 2 ** ((h - 69) / 12))
        assert abs(cents) < 14, (h, cents)
        assert no_periodo > .6, (h, no_periodo)
        assert na_metade < no_periodo - .02, (h, "soa uma oitava acima")


@pytest.mark.parametrize("console,canais", [("nes", 4), ("sms", 4), ("snes", 8), ("md", 10)])
def test_exemplo(console, canais):
    r = gerar(arranjar(musica_exemplo(), console))
    x = r.misturar()
    assert r.canais.shape[1] == canais
    assert np.isfinite(x).all() and .85 < np.abs(x).max() < .92
    assert abs(x.mean()) < .003
    assert np.abs(x[-TAXA // 10:]).max() < .02            # termina em silêncio
    solo = r.arranjo.pistas[0]
    alturas = [n.altura for n in pista_para_notas(solo)]
    assert alturas[:5] == [76, 81, 79, 76, 72]            # a melodia sobrevive


def test_registradores_no_limite():
    # Acima da nota 115 o YM2612 real também não alcança (máximo ~6,6 kHz).
    f = 440 * 2 ** ((np.arange(0, 116) - 69) / 12)
    assert chips.periodo_nes(f).max() <= 2047 and chips.periodo_psg(f).max() <= 1023
    fn, bl = chips.fnum_fm(f)
    assert fn.max() < 2048 and bl.max() <= 7
    real = fn * 2.0 ** bl * chips.TAXA_FM / 2 ** 21
    assert np.abs(1200 * np.log2(real / f)).max() < 2


def test_amostras_cabem_na_memoria_do_snes():
    b = timbres.banco_snes()
    eco = 10 * 2048                                       # 160 ms
    assert len(b["dados"]) / 16 * 9 + eco < 64 * 1024


def test_arpejo_alterna_as_notas():
    ns = [Nota(0, 1, h, .8, 0, 81) for h in (84,)] + [Nota(0, 1, h, .7, 1, 48) for h in (60, 64, 67)]
    p = arranjar(Musica("t", ns, {0: "Solo", 1: "Cordas"}), "nes", Opcoes(arpejo=2)).pistas[1]
    assert p.altura[:8].tolist() == [60, 60, 64, 64, 67, 67, 60, 60]


def test_md_estereo_e_canal_mudo():
    r = gerar(arranjar(musica_exemplo(), "md"))
    assert r.ganhos[1, 1] == 0 and r.ganhos[2, 0] == 0
    todos = range(r.canais.shape[1])
    assert not r.misturar(0, TAXA, todos).any()


def test_opcoes():
    m = musica_exemplo()
    a, b = arranjar(m, "snes"), arranjar(m, "snes", Opcoes(velocidade=2, transpor=2, percussao=False))
    assert b.q < a.q * .55
    assert pista_para_notas(b.pistas[0])[0].altura == 78
    assert not any(p.batidas for p in b.pistas)
    assert m.notas[0].inicio == 0 and m.duracao > 25      # não altera o original
