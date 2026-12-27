import zipfile

import numpy as np
import pytest
import soundfile as sf

from studio816.modelo import ErroDeArquivo, Musica, Nota
from studio816.partituras import ler_midi, ler_musicxml, salvar_midi
from studio816.projeto import abrir, exportar_audio, exportar_midi, produzir
from studio816.arranjo import Opcoes
from studio816.exemplo import musica_exemplo


def test_midi_ida_e_volta(tmp_path):
    m = musica_exemplo()
    salvar_midi(tmp_path / "a.mid", [("Solo", [n for n in m.notas if n.parte == 0]),
                                     ("Bateria", [n for n in m.notas if n.bateria])])
    v = ler_midi(tmp_path / "a.mid")
    assert len(v.notas) == sum(n.parte in (0, 3) for n in m.notas)
    solo = [n for n in v.notas if not n.bateria]
    for a, b in zip([n for n in m.notas if n.parte == 0], solo):
        assert a.altura == b.altura and abs(a.inicio - b.inicio) < .002 and abs(a.fim - b.fim) < .002


def test_midi_tempo_e_pedal(tmp_path):
    import mido
    f = mido.MidiFile(ticks_per_beat=100)
    t = mido.MidiTrack(); f.tracks.append(t)
    M = mido.Message
    t += [mido.MetaMessage("set_tempo", tempo=500000), M("control_change", control=64, value=127),
          M("note_on", note=60, velocity=90), M("note_off", note=60, time=100),
          mido.MetaMessage("set_tempo", tempo=1000000),
          M("note_on", note=64, velocity=90), M("note_off", note=64, time=100),
          M("control_change", control=64, value=0, time=100)]
    f.save(tmp_path / "p.mid")
    a, b = ler_midi(tmp_path / "p.mid").notas
    assert (a.inicio, b.inicio) == (0, .5)
    assert a.fim == pytest.approx(2.5) and b.fim == pytest.approx(2.5)


def n(p, o, d, extra=""):
    return f"<note>{extra}<pitch><step>{p}</step><octave>{o}</octave></pitch><duration>{d}</duration></note>"


XML = f"""<?xml version="1.0"?><score-partwise><movement-title>Teste</movement-title>
<part-list><score-part id="P1"><part-name>Voz</part-name></score-part></part-list><part id="P1">
<measure number="1"><attributes><divisions>2</divisions></attributes><sound tempo="60"/>
<barline location="left"><repeat direction="forward"/></barline>
{n('C', 5, 4)}{n('E', 5, 4, '<chord/>')}{n('D', 5, 4)}<backup><duration>8</duration></backup>{n('C', 3, 8)}</measure>
<measure number="2"><barline location="left"><ending number="1" type="start"/></barline>{n('F', 5, 8)}
<barline location="right"><ending number="1" type="stop"/><repeat direction="backward"/></barline></measure>
<measure number="3"><barline location="left"><ending number="2" type="start"/></barline>
<note><pitch><step>G</step><octave>5</octave></pitch><duration>8</duration><tie type="start"/></note>
<barline location="right"><ending number="2" type="stop"/></barline></measure>
<measure number="4"><note><pitch><step>G</step><octave>5</octave></pitch><duration>8</duration><tie type="stop"/></note></measure>
</part></score-partwise>"""


def test_musicxml(tmp_path):
    (tmp_path / "a.musicxml").write_text(XML)
    with zipfile.ZipFile(tmp_path / "a.mxl", "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="p.xml"/></rootfiles></container>')
        z.writestr("p.xml", XML)
    for nome in ("a.musicxml", "a.mxl"):
        m = ler_musicxml(tmp_path / nome)
        assert m.titulo == "Teste"
        # compassos 1, 2, 1, 3, 4 a 60 bpm
        assert [(x.inicio, x.altura) for x in m.notas] == [
            (0, 48), (0, 72), (0, 76), (2, 74), (4, 77),
            (8, 48), (8, 72), (8, 76), (10, 74), (12, 79)]
        assert m.notas[-1].fim == pytest.approx(20)       # ligadura entre compassos


@pytest.mark.parametrize("nome,conteudo", [("a.mid", b"nada"), ("a.musicxml", b"<x"), ("a.xml", b"<x/>"),
                                          ("a.mxl", b"PK"), ("a.wav", b"nada"), ("a.txt", b"")])
def test_arquivo_ruim_tem_mensagem(tmp_path, nome, conteudo):
    (tmp_path / nome).write_bytes(conteudo)
    with pytest.raises(ErroDeArquivo):
        abrir(tmp_path / nome)


def test_transcricao(tmp_path):
    """Um piano simples, com notas conhecidas, volta como as mesmas notas."""
    sr, seq = 44100, [60, 64, 67, 72, 71, 67, 65, 62, 64, 60]
    certas = [(i * .5, h) for i, h in enumerate(seq)] + [(i * 1.0, h) for i, h in enumerate((36, 43, 41, 43, 36))]
    x = np.zeros(int(sr * 5.6))
    for t0, h in certas:
        t = np.arange(int(sr * (.45 if h > 50 else .9))) / sr
        f = 440 * 2 ** ((h - 69) / 12)
        s = sum(np.sin(2 * np.pi * f * k * t) / k ** 1.5 * np.exp(-t * (2 + k)) for k in range(1, 9))
        i = int(t0 * sr)
        x[i:i + len(t)] += s * np.minimum(1, (t[-1] - t) / .02) * .2
    sf.write(tmp_path / "p.wav", x, sr)
    m = abrir(tmp_path / "p.wav")
    t0 = min(n.inicio for n in m.notas)
    assert t0 < .06
    achadas = [(n.inicio, n.altura) for n in m.notas if not n.bateria]
    acertos = sum(any(abs(a - t) < .06 and h == b for a, b in achadas) for t, h in certas)
    assert acertos >= .85 * len(certas), achadas
    assert len(achadas) <= 1.4 * len(certas), achadas
    assert not any(n.bateria for n in m.notas)


def test_percussao(tmp_path):
    r = produzir(Musica("b", [Nota(i * .5, i * .5 + .1, (36, 38)[i % 2], .9, 0, 0, True) for i in range(12)]
                        + [Nota(0, 6, 60, .4, 1, 19)]), "snes", Opcoes())
    exportar_audio(r, tmp_path / "b.wav")
    bat = [n for n in abrir(tmp_path / "b.wav").notas if n.bateria]
    for i in range(12):
        assert any(abs(n.inicio - i * .5) < .05 and n.altura == (36, 38)[i % 2] for n in bat), (i, bat)


@pytest.mark.parametrize("ext", ["wav", "mp3", "flac"])
def test_exporta(tmp_path, ext):
    r = produzir(musica_exemplo(), "nes", Opcoes())
    exportar_audio(r, tmp_path / f"s.{ext}")
    x, sr = sf.read(tmp_path / f"s.{ext}")
    assert sr == 44100 and abs(len(x) - len(r.canais)) < 5000 and np.abs(x).max() > .5
    exportar_midi(r, tmp_path / "s.mid")
    assert len(ler_midi(tmp_path / "s.mid").notas) > 100
