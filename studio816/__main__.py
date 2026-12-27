"""Sem opções abre a janela; com --console e -o converte direto."""
import argparse
import sys


def main() -> int:
    a = argparse.ArgumentParser(prog="816 Sound Studio")
    a.add_argument("arquivo", nargs="?", help="MIDI, MusicXML, WAV, MP3, FLAC ou OGG")
    a.add_argument("--console", choices=["nes", "sms", "snes", "md"], default="nes")
    a.add_argument("-o", "--saida", help="WAV, MP3, FLAC ou MID; converte sem abrir a janela")
    op = a.parse_args()
    if op.saida:
        from .arranjo import Opcoes
        from .exemplo import musica_exemplo
        from .modelo import ErroDeArquivo
        from .projeto import abrir, exportar_audio, exportar_midi, produzir
        try:
            r = produzir(abrir(op.arquivo) if op.arquivo else musica_exemplo(), op.console, Opcoes())
        except ErroDeArquivo as e:
            print(e, file=sys.stderr)
            return 1
        (exportar_midi if op.saida.lower().endswith(".mid") else exportar_audio)(r, op.saida)
        return 0
    from .interface import executar
    return executar(op.arquivo)


if __name__ == "__main__":
    sys.exit(main())
