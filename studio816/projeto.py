"""Fluxo completo: abrir arquivo, arranjar, gerar e exportar."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from .arranjo import Opcoes, arranjar, pista_para_notas
from .chips import TAXA
from .modelo import ErroDeArquivo, Musica
from .motor import Resultado, gerar
from .partituras import ler_midi, ler_musicxml, salvar_midi

PARTITURAS = {".mid": ler_midi, ".midi": ler_midi, ".musicxml": ler_musicxml,
              ".xml": ler_musicxml, ".mxl": ler_musicxml}
AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".aif", ".aiff"}


def pastas() -> tuple[Path, Path]:
    """(Entrada, Saída), criadas se faltarem.

    O .exe fica em dist\\..., que é refeita a cada geração; por isso ele procura
    primeiro as pastas do projeto acima dele. Sozinho, usa a própria pasta.
    """
    if getattr(sys, "frozen", False):
        aqui = Path(sys.executable).resolve().parent
        base = next((p for p in (aqui, *list(aqui.parents)[:2]) if (p / "Entrada").is_dir()), aqui)
    else:
        base = Path(__file__).resolve().parent.parent
    try:
        for nome in ("Entrada", "Saída"):
            (base / nome).mkdir(exist_ok=True)
    except OSError:                        # ex.: instalado em Program Files
        base = Path.home() / "Music" / "816 Sound Studio"
        for nome in ("Entrada", "Saída"):
            (base / nome).mkdir(parents=True, exist_ok=True)
    return base / "Entrada", base / "Saída"


def abrir(caminho, sensibilidade=.5, bateria=True, progresso=lambda p: None) -> Musica:
    ext = Path(caminho).suffix.lower()
    if ext in PARTITURAS:
        m = PARTITURAS[ext](caminho)
    elif ext in AUDIO:
        from .transcricao import transcrever
        m = transcrever(caminho, sensibilidade, bateria, progresso)
    else:
        raise ErroDeArquivo(f"O formato {ext or 'desconhecido'} não é suportado. "
                            "Use MIDI, MusicXML, WAV, MP3, FLAC ou OGG.")
    if m.duracao > 15 * 60:
        raise ErroDeArquivo("A música passa de 15 minutos. Use um trecho menor.")
    return m


def produzir(musica: Musica, console: str, op: Opcoes, progresso=lambda p: None) -> Resultado:
    return gerar(arranjar(musica, console, op), op.vibrato, op.eco, progresso)


def exportar_audio(r: Resultado, caminho, mudos=()) -> None:
    with sf.SoundFile(str(caminho), "w", TAXA, 2) as f:
        for i in range(0, len(r.canais), TAXA * 10):
            f.write(np.clip(r.misturar(i, i + TAXA * 10, mudos), -1, 1))


def exportar_midi(r: Resultado, caminho) -> None:
    salvar_midi(caminho, [(p.nome, ns) for p in r.arranjo.pistas if (ns := pista_para_notas(p))])
