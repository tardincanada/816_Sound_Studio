# 816 Sound Studio

Interpreta músicas (partitura ou áudio gravado) no som dos consoles de 8 e 16 bits.

- **Abrir o programa:** `dist\816 Sound Studio\816 Sound Studio.exe`
- **Rodar pelo código:** `.venv\Scripts\python iniciar.py`
- **Converter sem janela:** `.venv\Scripts\python iniciar.py musica.mid --console snes -o saida.wav`
- **Gerar o .exe:** `gerar_exe.bat`
- **Testes:** `.venv\Scripts\python -m pytest testes`

Coloque as músicas em `Entrada`; as exportações vão para `Saída`. O programa começa por elas.

Entrada: MIDI, MusicXML (.musicxml, .xml, .mxl), WAV, MP3, FLAC, OGG, AIFF.
Saída: WAV, MP3, FLAC e o arranjo em MIDI.

## Como funciona
`partituras.py` / `transcricao.py` → notas → `arranjo.py` (poucos canais, 60 quadros/s)
→ `motor.py` (registradores) → `chips.py` (emulação) → `interface.py`

## Simplificações conhecidas
- NES: mixer não linear aplicado por canal; canal DMC não usado.
- YM2612: sem LFO nem SSG-EG. S-DSP: envelopes aproximados, gaussiana calculada.

## Terceiros
Basic Pitch (Spotify, Apache 2.0), licença em `studio816/modelos`. PySide6/Qt (LGPL).
Instrumentos e música de exemplo são originais.
