"""Reduz uma música qualquer aos poucos canais de cada console.

Tudo acontece em quadros de 1/60 s, como nos programas de som originais:
o jogo só mexia nos registradores do chip uma vez por quadro de vídeo.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .chips import FPS
from .modelo import Musica, Nota, familia
from .timbres import tipo_bateria

CONSOLES = {
    "nes": dict(nome="NES", chip="Ricoh 2A03", bits=8, ano=1983,
                resumo="2 pulsos, 1 triângulo, 1 ruído"),
    "sms": dict(nome="Master System", chip="SN76489", bits=8, ano=1985,
                resumo="3 ondas quadradas, 1 ruído"),
    "snes": dict(nome="Super Nintendo", chip="S-DSP / SPC700", bits=16, ano=1990,
                 resumo="8 vozes de amostras, eco"),
    "md": dict(nome="Mega Drive", chip="YM2612 + PSG", bits=16, ano=1988,
               resumo="6 canais FM, 4 canais PSG"),
}


@dataclass
class Opcoes:
    transpor: int = 0
    velocidade: float = 1.0
    arpejo: int = 2            # quadros por nota; 0 = desligado
    vibrato: bool = True
    eco: bool = True
    percussao: bool = True
    timbre_solo: str = ""      # "" = automático


@dataclass
class Pista:
    """Um canal do chip, com um valor por quadro."""
    nome: str
    papel: str                 # solo, harmonia, baixo, percussao, eco
    q: int
    altura: np.ndarray = None  # -1 = calado
    disparo: np.ndarray = None
    vel: np.ndarray = None
    familia: list = None
    batidas: list = field(default_factory=list)   # (quadro, tipo, vel)

    def __post_init__(self):
        self.altura = np.full(self.q, -1.0)
        self.disparo = np.zeros(self.q, bool)
        self.vel = np.zeros(self.q)
        self.familia = np.full(self.q, "", dtype=object)

    def tocar(self, a, b, altura, vel, fam):
        self.altura[a:b] = altura
        self.disparo[a:b] = False
        self.disparo[a] = True
        self.vel[a:b] = vel
        self.familia[a:b] = fam


@dataclass
class Arranjo:
    console: str
    q: int
    pistas: list[Pista]
    avisos: list[str]


def _dobrar(h, lo, hi):
    """Traz a nota para a faixa do chip mudando só a oitava."""
    while h < lo:
        h += 12
    while h > hi:
        h -= 12
    return h


def papeis(notas: list[Nota], nomes: dict[int, str]) -> dict[str, list[Nota]]:
    """Separa solo, baixo e harmonia."""
    por_parte = defaultdict(list)
    for n in notas:
        por_parte[n.parte].append(n)
    saida = {"solo": [], "baixo": [], "harmonia": []}
    if not notas:
        return saida

    baixo = solo = None
    if len(por_parte) > 1:
        fim = max(n.fim for n in notas)

        def dados(ns):
            soma = sum(n.fim - n.inicio for n in ns)
            uniao, ate = 0.0, 0.0
            for n in sorted(ns, key=lambda n: n.inicio):
                uniao += max(0.0, n.fim - max(ate, n.inicio))
                ate = max(ate, n.fim)
            return (np.mean([n.altura for n in ns]), soma / max(uniao, .01), uniao / fim,
                    np.mean([n.vel for n in ns]))

        info = {p: dados(ns) for p, ns in por_parte.items()}

        def nota_baixo(p):
            nome = nomes.get(p, "").lower()
            return ((familia(por_parte[p][0].programa) == "baixo") * 30
                    + any(k in nome for k in ("bass", "baixo", "cello", "tuba")) * 15
                    - info[p][0] - 8 * (info[p][1] - 1) + 10 * info[p][2])

        def nota_solo(p):
            nome = nomes.get(p, "").lower()
            return (any(k in nome for k in ("melod", "lead", "solo", "voc", "voice", "voz", "canto")) * 40
                    + min(info[p][0], 84) * .6 - 14 * (info[p][1] - 1)
                    + 30 * min(info[p][2], .7) + 20 * info[p][3])

        cand = max(por_parte, key=nota_baixo)
        if info[cand][0] < 55 and info[cand][1] < 1.7:
            baixo = cand
        resto = [p for p in por_parte if p != baixo]
        if resto:
            solo = max(resto, key=nota_solo)

    def monofonica(ns, topo):
        """Num mesmo ataque fica só a nota mais aguda (ou mais grave)."""
        fica, sobra, grupo = [], [], []
        for n in ns + [None]:
            if grupo and (n is None or n.inicio - grupo[0].inicio > .03):
                m = (max if topo else min)(grupo, key=lambda x: x.altura)
                fica.append(m)
                sobra += [x for x in grupo if x is not m]
                grupo = []
            if n is not None:
                grupo.append(n)
        return fica, sobra

    if solo is not None:
        saida["solo"], sobra = monofonica(por_parte[solo], True)
        saida["harmonia"] += sobra
    if baixo is not None:
        saida["baixo"], sobra = monofonica(por_parte[baixo], False)
        saida["harmonia"] += sobra
    livres = [n for p, ns in por_parte.items() if p not in (solo, baixo) for n in ns]
    livres.sort(key=lambda n: (n.inicio, n.altura))
    if solo is None or baixo is None:
        # Piano ou áudio: a linha de cima vira solo, a de baixo vira baixo.
        ativas: list[Nota] = []
        resto = []
        for i, n in enumerate(livres):
            ativas = [a for a in ativas if a.fim > n.inicio + .04]
            juntas = []
            for j in range(i + 1, len(livres)):
                if livres[j].inicio - n.inicio > .03:
                    break
                juntas.append(livres[j])
            outras = [a for a in ativas if a.fim - n.inicio > .12] + juntas
            if solo is None and n.altura >= 55 and all(n.altura >= a.altura for a in outras):
                saida["solo"].append(n)
            elif baixo is None and n.altura < 57 and all(n.altura <= a.altura for a in outras):
                saida["baixo"].append(n)
            else:
                resto.append(n)
            ativas.append(n)
        livres = resto
    saida["harmonia"] = sorted(saida["harmonia"] + livres, key=lambda n: (n.inicio, n.altura))
    for k in ("solo", "baixo"):
        saida[k].sort(key=lambda n: n.inicio)
    return saida


def _faixa(n: Nota, q):
    a = min(int(round(n.inicio * FPS)), q - 1)
    return a, min(q, max(a + 2, int(round(n.fim * FPS))))


def _linha(pista, notas, lo, hi, fam_padrao, fam_forcada=""):
    """Linha monofônica: cada nota nova corta a anterior."""
    for n in notas:
        a, b = _faixa(n, pista.q)
        pista.altura[a:] = -1
        pista.tocar(a, b, _dobrar(n.altura, lo, hi), n.vel,
                    fam_forcada or familia(n.programa) or fam_padrao)


def _distribuir(pistas, notas, lo, hi, fam_padrao) -> int:
    """Espalha a harmonia por várias vozes; devolve quantas notas não couberam."""
    ate, nota_de, perdidas = [0] * len(pistas), [None] * len(pistas), 0
    for n in sorted(notas, key=lambda n: (n.inicio, -n.vel, -n.altura)):
        a, b = _faixa(n, pistas[0].q)
        h = _dobrar(n.altura, lo, hi)
        dobra = [i for i in range(len(pistas)) if ate[i] > a and nota_de[i][0] == h]
        if dobra and nota_de[dobra[0]][1] == a:
            continue                         # uníssono: já está soando
        livres = dobra or [i for i in range(len(pistas)) if ate[i] <= a]
        if livres:
            i = livres[0]
        else:
            i = min(range(len(pistas)), key=lambda i: nota_de[i][1])
            perdidas += 1
            if nota_de[i][1] >= a - 1:
                continue                     # acorde maior que o número de vozes
            pistas[i].altura[a:] = -1
        pistas[i].tocar(a, b, h, n.vel, familia(n.programa) or fam_padrao)
        ate[i], nota_de[i] = b, (h, a)
    return perdidas


def _arpejo(pista, notas, lo, hi, quadros, fam_padrao) -> None:
    """Um só canal alterna depressa as notas do acorde: o truque dos 8 bits."""
    q = pista.q
    muda = defaultdict(list)
    for n in notas:
        a, b = _faixa(n, q)
        muda[a].append((1, n))
        muda[b].append((0, n))
    ativas: list[Nota] = []
    marcos = sorted(muda) + [q]
    for a, b in zip(marcos, marcos[1:]):
        novas = [n for liga, n in muda[a] if liga]
        for liga, n in muda[a]:
            if not liga:
                ativas = [x for x in ativas if x is not n]
        ativas += novas
        if not ativas or b <= a:
            continue
        alturas = sorted({_dobrar(n.altura, lo, hi) for n in ativas})
        if quadros and len(alturas) > 1:
            alturas = alturas[-4:]
            passo = (np.arange(a, b) - a) // quadros % len(alturas)
            linha = np.array(alturas, float)[passo]
        else:
            linha = alturas[-1]
        ref = max(novas or ativas, key=lambda n: n.vel)
        pista.altura[a:b] = linha
        pista.vel[a:b] = ref.vel
        pista.familia[a:b] = familia(ref.programa) or fam_padrao
        pista.disparo[a] = bool(novas)


def _eco_no_vazio(origem, destino, atraso, nivel):
    """Repete o solo, atrasado e baixinho, quando o canal está livre."""
    q = origem.q
    for f in range(atraso, q):
        if destino.altura[f] < 0 and origem.altura[f - atraso] >= 0:
            destino.altura[f] = origem.altura[f - atraso]
            destino.vel[f] = origem.vel[f - atraso] * nivel
            destino.familia[f] = origem.familia[f - atraso]
            destino.disparo[f] = (origem.disparo[f - atraso] or destino.altura[f - 1] < 0)


PRIORIDADE = {"caixa": 5, "bumbo": 4, "prato": 3, "tom": 2, "aberto": 1, "chimbal": 0}


def _batidas(notas, q, aceita=None):
    """No máximo uma batida por quadro, a mais importante."""
    melhor = {}
    for n in notas:
        tipo, f = tipo_bateria(n.altura), min(int(round(n.inicio * FPS)), q - 1)
        if aceita and tipo not in aceita:
            continue
        if f not in melhor or PRIORIDADE[tipo] > PRIORIDADE[melhor[f][0]]:
            melhor[f] = (tipo, n.vel)
    return [(f, *melhor[f]) for f in sorted(melhor)]


def arranjar(musica: Musica, console: str, op: Opcoes | None = None) -> Arranjo:
    op = op or Opcoes()
    vel = float(np.clip(op.velocidade, .25, 4))
    notas = []
    for n in musica.notas:
        n = copy.copy(n)
        n.inicio, n.fim = n.inicio / vel, n.fim / vel
        if not n.bateria:
            n.altura += op.transpor
        notas.append(n)
    q = int(np.ceil((max(n.fim for n in notas) + 1.2) * FPS))
    bateria = [n for n in notas if n.bateria] if op.percussao else []
    p = papeis([n for n in notas if not n.bateria], musica.partes)
    avisos, perdidas = [], 0
    P = lambda nome, papel: Pista(nome, papel, q)

    if console == "nes":
        solo, harm = P("Pulso 1", "solo"), P("Pulso 2", "harmonia")
        baixo, bat = P("Triângulo", "baixo"), P("Ruído", "percussao")
        _linha(solo, p["solo"], 45, 96, "metais", op.timbre_solo)
        _arpejo(harm, p["harmonia"], 45, 88, op.arpejo, "guitarra")
        _linha(baixo, p["baixo"], 28, 67, "baixo")
        bat.batidas = _batidas(bateria, q)
        if op.eco:
            _eco_no_vazio(solo, harm, 9, .4)
        pistas = [solo, harm, baixo, bat]
    elif console == "sms":
        solo, harm = P("Quadrada 1", "solo"), P("Quadrada 2", "harmonia")
        baixo, bat = P("Quadrada 3", "baixo"), P("Ruído", "percussao")
        _linha(solo, p["solo"], 45, 96, "metais", op.timbre_solo)
        _arpejo(harm, p["harmonia"], 48, 88, op.arpejo, "guitarra")
        _linha(baixo, p["baixo"], 45, 67, "baixo")
        bat.batidas = _batidas(bateria, q)
        if op.eco:
            _eco_no_vazio(solo, harm, 9, .4)
        pistas = [solo, harm, baixo, bat]
        if any(n.altura < 45 for n in p["baixo"]):
            avisos.append("O Master System não alcança notas abaixo de 109 Hz: "
                          "o baixo subiu de oitava onde foi preciso.")
    elif console == "md":
        solo = P("FM 1", "solo")
        harm = [P(f"FM {i}", "harmonia") for i in (2, 3, 4)] + [P(f"PSG {i}", "harmonia") for i in (1, 2)]
        baixo, dac = P("FM 5", "baixo"), P("FM 6 / DAC", "percussao")
        eco, ruido = P("PSG 3", "eco"), P("PSG ruído", "percussao")
        _linha(solo, p["solo"], 36, 100, "metais", op.timbre_solo)
        perdidas = _distribuir(harm, p["harmonia"], 45, 91, "cordas")
        _linha(baixo, p["baixo"], 26, 60, "baixo")
        dac.batidas = _batidas(bateria, q, ("bumbo", "caixa", "tom"))
        ruido.batidas = _batidas(bateria, q, ("chimbal", "aberto", "prato"))
        if op.eco:
            grave = P("", "eco")
            _linha(grave, p["solo"], 45, 100, "metais", op.timbre_solo)
            _eco_no_vazio(grave, eco, 11, .55)
        pistas = [solo, *harm[:3], baixo, dac, *harm[3:], eco, ruido]
    elif console == "snes":
        solo, baixo = P("Voz 1", "solo"), P("Voz 2", "baixo")
        harm = [P(f"Voz {i}", "harmonia") for i in (3, 4, 5, 6)]
        b1, b2 = P("Voz 7", "percussao"), P("Voz 8", "percussao")
        _linha(solo, p["solo"], 36, 96, "flauta", op.timbre_solo)
        perdidas = _distribuir(harm, p["harmonia"], 36, 94, "cordas")
        _linha(baixo, p["baixo"], 24, 60, "baixo")
        b1.batidas = _batidas(bateria, q, ("bumbo", "caixa", "tom"))
        b2.batidas = _batidas(bateria, q, ("chimbal", "aberto", "prato"))
        pistas = [solo, baixo, *harm, b1, b2]
    else:
        raise ValueError(f"Console desconhecido: {console}")
    if perdidas:
        avisos.append(f"{perdidas} notas de harmonia foram cortadas: acordes maiores "
                      "que o número de canais.")
    return Arranjo(console, q, pistas, avisos)


def pista_para_notas(p: Pista) -> list[Nota]:
    """Volta de quadros para notas (piano roll e exportação MIDI)."""
    if p.batidas:
        mapa = {"bumbo": 36, "caixa": 38, "chimbal": 42, "aberto": 46, "tom": 45, "prato": 49}
        return [Nota(f / FPS, f / FPS + .08, mapa[t], v, bateria=True) for f, t, v in p.batidas]
    corte = np.flatnonzero((np.diff(p.altura) != 0) | p.disparo[1:]) + 1
    lim = [0, *corte.tolist(), p.q]
    return [Nota(a / FPS, b / FPS, int(p.altura[a]), float(p.vel[a]))
            for a, b in zip(lim, lim[1:]) if b > a and p.altura[a] >= 0]
