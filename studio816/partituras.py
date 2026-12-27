"""Leitura de MIDI e MusicXML (.musicxml, .xml, .mxl)."""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mido

from .modelo import ErroDeArquivo, Musica, Nota

LIMITE_XML = 100_000_000


# ---------------------------------------------------------------- MIDI
def ler_midi(caminho: str | Path) -> Musica:
    try:
        arq = mido.MidiFile(str(caminho), clip=True)
    except Exception as e:
        raise ErroDeArquivo(f"Não consegui ler este MIDI: {e}") from e
    if arq.ticks_per_beat <= 0:
        raise ErroDeArquivo("MIDI com tempo SMPTE não é suportado.")

    eventos, nomes = [], {}
    for i, trilha in enumerate(arq.tracks):
        t = 0
        for m in trilha:
            t += m.time
            if m.type == "track_name":
                nomes[i] = m.name.strip()
            eventos.append((t, i, m))
    eventos.sort(key=lambda e: e[0])  # estável: preserva a ordem no mesmo tick

    partes, rotulos, notas = {}, {}, []
    abertas: dict[tuple, list] = {}
    presas: dict[int, list] = {}      # notas soltas mas seguras pelo pedal
    programa, volume, expressao = [0] * 16, [100 / 127] * 16, [1.0] * 16
    pedal = [False] * 16
    seg, tick_ant, tempo = 0.0, 0, 500_000

    def fechar(item, fim):
        ini, altura, vel, parte, prog, bat = item
        notas.append(Nota(ini, max(fim, ini + 0.03), altura, vel, parte, prog, bat))

    for tick, trilha, m in eventos:
        seg += (tick - tick_ant) * tempo / 1e6 / arq.ticks_per_beat
        tick_ant = tick
        if m.type == "set_tempo":
            tempo = m.tempo
        elif m.type == "program_change":
            programa[m.channel] = m.program
        elif m.type == "control_change":
            c = m.channel
            if m.control == 7:
                volume[c] = m.value / 127
            elif m.control == 11:
                expressao[c] = m.value / 127
            elif m.control == 64:
                pedal[c] = m.value >= 64
                if not pedal[c]:
                    for item in presas.pop(c, []):
                        fechar(item, seg)
        elif m.type in ("note_on", "note_off"):
            c, chave = m.channel, (trilha, m.channel, m.note)
            if m.type == "note_on" and m.velocity > 0:
                # Repetir uma nota segura pelo pedal encerra a anterior.
                for item in [x for x in presas.get(c, []) if x[1] == m.note]:
                    presas[c].remove(item)
                    fechar(item, seg)
                p = partes.setdefault((trilha, c), len(partes))
                rotulos[p] = nomes.get(trilha) or f"Canal {c + 1}"
                vel = min(1.0, (m.velocity / 127) * (0.4 + 0.76 * volume[c]) * expressao[c])
                abertas.setdefault(chave, []).append(
                    (seg, m.note, vel, p, programa[c], c == 9))
            elif abertas.get(chave):
                item = abertas[chave].pop(0)
                if pedal[c] and c != 9:
                    presas.setdefault(c, []).append(item)
                else:
                    fechar(item, seg)
    for lista in list(abertas.values()) + list(presas.values()):
        for item in lista:
            fechar(item, seg)
    return _pronta(Path(caminho).stem, notas, rotulos)


# ------------------------------------------------------------ MusicXML
PASSOS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
DINAMICAS = {"ppp": .25, "pp": .35, "p": .48, "mp": .6, "mf": .72,
             "f": .85, "ff": .95, "fff": 1.0}


def _raiz_xml(caminho: Path) -> ET.Element:
    try:
        if zipfile.is_zipfile(caminho):
            with zipfile.ZipFile(caminho) as z:
                nome = None
                if "META-INF/container.xml" in z.namelist():
                    rf = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile")
                    nome = rf.get("full-path") if rf is not None else None
                nome = nome or next((n for n in z.namelist()
                                     if n.endswith((".xml", ".musicxml"))
                                     and not n.startswith("META-INF")), None)
                if nome is None:
                    raise ErroDeArquivo("O arquivo .mxl não contém uma partitura.")
                if z.getinfo(nome).file_size > LIMITE_XML:
                    raise ErroDeArquivo("A partitura é grande demais.")
                raiz = ET.fromstring(z.read(nome))
        else:
            raiz = ET.parse(caminho).getroot()
    except (ET.ParseError, zipfile.BadZipFile, KeyError, OSError) as e:
        raise ErroDeArquivo(f"Não consegui ler esta partitura: {e}") from e
    for el in raiz.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return raiz


def _ordem_compassos(compassos: list[ET.Element]) -> list[int]:
    """Desdobra ritornelos e casas 1/2 na ordem em que são tocados."""
    info, casa = [], None
    for c in compassos:
        inicio, fim, vezes = False, False, 2
        fecha_casa = False
        for b in c.findall("barline"):
            r, e = b.find("repeat"), b.find("ending")
            if e is not None:
                if e.get("type") == "start":
                    casa = {int(x) for x in e.get("number", "1").replace(" ", ",").split(",")
                            if x.isdigit()} or {1}
                else:
                    fecha_casa = True
            if r is not None:
                if r.get("direction") == "forward":
                    inicio = True
                else:
                    fim, vezes = True, int(r.get("times") or 2)
        info.append((inicio, fim, max(1, min(vezes, 16)), casa))
        if fecha_casa:
            casa = None

    ordem, i, volta_para, passada = [], 0, 0, 1
    while i < len(info) and len(ordem) < 20_000:
        inicio, fim, vezes, casa = info[i]
        if inicio and volta_para != i:
            volta_para, passada = i, 1
        if casa and passada not in casa:
            i += 1
            continue
        ordem.append(i)
        limite = max(vezes, max(casa) + 1 if casa else 0)
        if fim and passada < limite:
            passada += 1
            i = volta_para
            continue
        if fim:
            volta_para, passada = i + 1, 1
        i += 1
    return ordem


def ler_musicxml(caminho: str | Path) -> Musica:
    caminho = Path(caminho)
    raiz = _raiz_xml(caminho)
    if raiz.tag != "score-partwise":
        raise ErroDeArquivo("Só partituras MusicXML do tipo 'partwise' são suportadas. "
                            "Exporte novamente pelo editor de partituras.")
    titulo = (raiz.findtext("work/work-title") or raiz.findtext("movement-title")
              or caminho.stem).strip()

    nomes, programas, percussao = {}, {}, {}
    for sp in raiz.findall("part-list/score-part"):
        pid = sp.get("id")
        nomes[pid] = (sp.findtext("part-name") or pid or "").strip()
        for mi in sp.findall("midi-instrument"):
            if mi.findtext("midi-program"):
                programas.setdefault(pid, int(mi.findtext("midi-program")) - 1)
            if mi.findtext("midi-channel") == "10":
                programas[pid] = "bateria"
            if mi.findtext("midi-unpitched"):
                percussao[(pid, mi.get("id"))] = int(mi.findtext("midi-unpitched")) - 1

    partes = raiz.findall("part")
    if not partes:
        raise ErroDeArquivo("A partitura não tem nenhuma parte.")
    ordem = _ordem_compassos(partes[0].findall("measure"))

    # Tempo em semínimas; os andamentos viram segundos no fim.
    brutas, andamentos, tamanhos = [], [(0.0, 120.0)], {}
    for ip, parte in enumerate(partes):
        pid, compassos = parte.get("id"), parte.findall("measure")
        divisoes, transp, dinamica = 1.0, 0, 0.72
        pos = 0.0
        ligadas: dict[tuple, list] = {}
        prog = programas.get(pid, -1)
        for io, ic in enumerate(ordem):
            if ic >= len(compassos):
                pos += tamanhos.get(io, 4.0)
                continue
            t = maior = ult_ini = 0.0
            for el in compassos[ic]:
                if el.tag == "attributes":
                    if el.findtext("divisions"):
                        divisoes = float(el.findtext("divisions")) or 1.0
                    tr = el.find("transpose")
                    if tr is not None:
                        transp = (int(float(tr.findtext("chromatic") or 0))
                                  + 12 * int(tr.findtext("octave-change") or 0))
                elif el.tag in ("direction", "sound"):
                    som = el if el.tag == "sound" else el.find("sound")
                    desloc = float(el.findtext("offset") or 0) / divisoes
                    if som is not None and som.get("tempo"):
                        andamentos.append((pos + t + desloc, float(som.get("tempo"))))
                    elif el.find(".//metronome/per-minute") is not None:
                        try:
                            bpm = float(el.findtext(".//metronome/per-minute"))
                            un = {"half": 2, "eighth": .5, "16th": .25, "whole": 4}.get(
                                el.findtext(".//metronome/beat-unit"), 1)
                            if el.find(".//metronome/beat-unit-dot") is not None:
                                un *= 1.5
                            andamentos.append((pos + t + desloc, bpm * un))
                        except ValueError:
                            pass  # ex.: "ca. 120"
                    din = el.find(".//dynamics")
                    if din is not None and len(din):
                        dinamica = DINAMICAS.get(din[0].tag, dinamica)
                elif el.tag == "backup":
                    t = max(0.0, t - float(el.findtext("duration") or 0) / divisoes)
                elif el.tag == "forward":
                    t += float(el.findtext("duration") or 0) / divisoes
                elif el.tag == "note":
                    dur = float(el.findtext("duration") or 0) / divisoes
                    if el.find("grace") is not None:
                        continue
                    acorde = el.find("chord") is not None
                    ini = ult_ini if acorde else t
                    if not acorde:
                        ult_ini = t
                        t += dur
                    passo, sem_altura = el.find("pitch"), el.find("unpitched")
                    if el.find("rest") is None and el.find("cue") is None:
                        bat = prog == "bateria" or sem_altura is not None
                        altura = None
                        if passo is not None:
                            altura = (PASSOS[passo.findtext("step")]
                                      + round(float(passo.findtext("alter") or 0))
                                      + 12 * (int(passo.findtext("octave")) + 1)
                                      + (0 if bat else transp))
                        if sem_altura is not None:
                            inst = el.find("instrument")
                            altura = percussao.get(
                                (pid, inst.get("id") if inst is not None else None), 38)
                        if altura is not None and 0 <= altura <= 127:
                            lig = {x.get("type") for x in el.findall("tie")}
                            chave = (altura, el.findtext("voice"))
                            if "stop" in lig and chave in ligadas:
                                ligadas[chave][1] = pos + ini + dur
                                if "start" not in lig:
                                    ligadas.pop(chave)
                            else:
                                corte = .5 if el.find(".//staccato") is not None else .96
                                nota = [pos + ini, pos + ini + dur * (1 if "start" in lig else corte),
                                        altura, dinamica, ip,
                                        -1 if prog == "bateria" else prog, bat]
                                brutas.append(nota)
                                if "start" in lig:
                                    ligadas[chave] = nota
                maior = max(maior, t)
            tamanhos[io] = max(maior, tamanhos.get(io, 0.0)) if ip == 0 else tamanhos.get(io, maior)
            pos += tamanhos[io]

    andamentos.sort(key=lambda a: a[0])

    marcos, seg = [], 0.0
    for q, bpm in andamentos:
        if marcos:
            seg += (q - marcos[-1][0]) * 60 / marcos[-1][2]
        marcos.append((q, seg, max(10.0, bpm)))
    inicios = [m[0] for m in marcos]

    from bisect import bisect_right

    def segundos(q):
        q0, s0, bpm = marcos[max(0, bisect_right(inicios, q) - 1)]
        return s0 + (q - q0) * 60 / bpm

    notas = []
    for a, b, altura, vel, ip, prog, bat in brutas:
        sa, sb = segundos(a), segundos(b)
        notas.append(Nota(sa, max(sb, sa + .03), altura, vel, ip, prog, bat))
    return _pronta(titulo, notas, {i: nomes.get(p.get("id"), f"Parte {i + 1}")
                                   for i, p in enumerate(partes)})


def _pronta(titulo, notas, partes) -> Musica:
    if not notas:
        raise ErroDeArquivo("Este arquivo não tem nenhuma nota.")
    notas.sort(key=lambda n: (n.inicio, n.altura))
    zero = notas[0].inicio
    for n in notas:                   # tira o silêncio inicial
        n.inicio -= zero
        n.fim -= zero
    return Musica(titulo, notas, partes)


# --------------------------------------------------------- exportação
def salvar_midi(caminho: str | Path, faixas: list[tuple[str, list[Nota]]]) -> None:
    arq = mido.MidiFile(ticks_per_beat=480)
    canais = [c for c in range(16) if c != 9]
    for i, (nome, notas) in enumerate(faixas):
        trilha = mido.MidiTrack()
        arq.tracks.append(trilha)
        trilha.append(mido.MetaMessage("track_name", name=nome.encode("latin-1", "replace").decode("latin-1")))
        prog = next((n.programa for n in notas if n.programa >= 0 and not n.bateria), None)
        if prog is not None:
            trilha.append(mido.Message("program_change", channel=canais[i % 15], program=prog))
        ev = []
        for n in notas:
            c = 9 if n.bateria else canais[i % 15]
            ev.append((round(n.inicio * 960), 1, c, n))
            ev.append((round(n.fim * 960), 0, c, n))
        ev.sort(key=lambda e: e[:2])
        ant = 0
        for t, liga, c, n in ev:
            trilha.append(mido.Message("note_on" if liga else "note_off", channel=c,
                                       note=n.altura, time=t - ant,
                                       velocity=max(1, min(127, round(n.vel * 127))) if liga else 0))
            ant = t
    arq.save(str(caminho))
