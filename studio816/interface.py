"""Janela principal do 816 Sound Studio."""
from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import (QObject, QPointF, QRectF, QRunnable, QSize, Qt,
                            QThreadPool, QTimer, Signal)
from PySide6.QtGui import (QColor, QFont, QKeySequence, QPainter, QPalette, QPen,
                           QPolygonF, QShortcut)
from PySide6.QtWidgets import (QAbstractButton, QApplication, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from .arranjo import CONSOLES, Opcoes, pista_para_notas
from .chips import TAXA
from .exemplo import musica_exemplo
from .modelo import ErroDeArquivo
from .projeto import AUDIO, PARTITURAS, abrir, exportar_audio, exportar_midi, pastas, produzir
from .reprodutor import Reprodutor

FUNDO, PAINEL, LINHA, TEXTO, APAGADO = "#14161f", "#1d202c", "#30354a", "#ecebe4", "#9da3b6"
DESTAQUE = {"nes": "#ee5a4f", "sms": "#4c9bff", "snes": "#a98bff", "md": "#f2b632"}
COR_PAPEL = {"solo": "#ffd166", "harmonia": "#6cb8ff", "baixo": "#ff7f96",
             "percussao": "#b4bacb", "eco": "#63d4b2"}
NOME_PAPEL = {"solo": "Solo", "harmonia": "Harmonia", "baixo": "Baixo",
              "percussao": "Percussão", "eco": "Eco"}
TIMBRES = [("Automático", ""), ("Metais", "metais"), ("Flauta", "flauta"), ("Piano", "piano"),
           ("Sino", "sino"), ("Órgão", "orgao"), ("Guitarra", "guitarra"), ("Cordas", "cordas"),
           ("Coral", "coral"), ("Sintetizador", "sintetizador")]

ESTILO = f"""
* {{ font-family: 'Segoe UI'; font-size: 13px; color: {TEXTO}; }}
QMainWindow, QWidget#raiz {{ background: {FUNDO}; }}
QFrame#painel {{ background: {PAINEL}; border-radius: 8px; }}
QLabel#titulo {{ font-family: 'Bahnschrift'; font-size: 26px; font-weight: 700; }}
QLabel#musica {{ font-size: 15px; font-weight: 600; }}
QLabel#apagado {{ color: {APAGADO}; }}
QLabel#secao {{ font-family: 'Bahnschrift'; font-size: 15px; font-weight: 600; }}
QPushButton {{ background: #2a2f42; border: 1px solid {LINHA}; border-radius: 6px; padding: 7px 14px; }}
QPushButton:hover {{ background: #363c54; }}
QPushButton:pressed {{ background: #232738; }}
QPushButton:disabled {{ color: #666c80; background: #1f2230; }}
QPushButton:focus, QComboBox:focus {{ border: 1px solid {TEXTO}; }}
QPushButton#mini {{ padding: 0; min-width: 24px; max-width: 24px; min-height: 22px; max-height: 22px; border-radius: 4px; }}
QPushButton#mini:checked {{ background: {TEXTO}; color: {FUNDO}; }}
QComboBox {{ background: #2a2f42; border: 1px solid {LINHA}; border-radius: 6px; padding: 5px 8px; }}
QComboBox:disabled, QLabel:disabled {{ color: #666c80; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {PAINEL}; selection-background-color: #3a4160; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QCheckBox {{ spacing: 8px; padding: 2px 0; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINHA}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {TEXTO}; }}
QSlider::handle:horizontal:focus {{ background: #ffd166; }}
QProgressBar {{ background: {LINHA}; border: none; border-radius: 2px; max-height: 4px; }}
QToolTip {{ background: {PAINEL}; color: {TEXTO}; border: 1px solid {LINHA}; }}
"""


class Tarefa(QRunnable):
    class Sinais(QObject):
        pronto, erro, progresso = Signal(object), Signal(str), Signal(float)

    def __init__(self, funcao, *args):
        super().__init__()
        self.funcao, self.args, self.s = funcao, args, self.Sinais()

    def run(self):
        try:
            self.s.pronto.emit(self.funcao(*self.args, self.s.progresso.emit))
        except ErroDeArquivo as e:
            self.s.erro.emit(str(e))
        except Exception as e:
            traceback.print_exc()
            self.s.erro.emit(f"Algo deu errado: {e}")


class CartaoConsole(QAbstractButton):
    def __init__(self, chave):
        super().__init__()
        self.chave, self.info = chave, CONSOLES[chave]
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName(self.info["nome"])
        self.setToolTip(f"{self.info['nome']} ({self.info['ano']})")

    def sizeHint(self):
        return QSize(210, 84)

    def minimumSizeHint(self):
        return QSize(180, 84)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        cor, ativo = QColor(DESTAQUE[self.chave]), self.isChecked()
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor(TEXTO), 2) if self.hasFocus() and not ativo else Qt.NoPen)
        p.setBrush(cor if ativo else QColor("#262b3c" if self.underMouse() else PAINEL))
        p.drawRoundedRect(r, 8, 8)
        frente = QColor("#14161f") if ativo else QColor(TEXTO)
        p.setPen(frente if ativo else cor)
        p.setFont(QFont("Bahnschrift", 26, QFont.Bold))
        p.drawText(r.adjusted(0, 0, -14, 0), Qt.AlignRight | Qt.AlignVCenter, str(self.info["bits"]))
        p.setPen(frente)
        p.setFont(QFont("Bahnschrift", 13, QFont.DemiBold))
        p.drawText(r.adjusted(14, 10, -50, 0), Qt.AlignLeft | Qt.AlignTop, self.info["nome"])
        p.setPen(frente if ativo else QColor(APAGADO))
        f = QFont("Segoe UI")
        f.setPixelSize(12)
        p.setFont(f)
        p.drawText(r.adjusted(14, 36, -52, -4), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                   self.info["resumo"])


class Osciloscopio(QWidget):
    def __init__(self, cor):
        super().__init__()
        self.cor, self.dados = QColor(cor), None
        self.setMinimumWidth(60)
        self.setFixedHeight(30)

    def mostrar(self, x):
        self.dados = x
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        if self.dados is None or len(self.dados) < 700:
            p.setPen(QPen(QColor(LINHA), 1))
            p.drawLine(0, h // 2, w, h // 2)
            return
        x = self.dados
        # Gatilho na subida pelo zero, para a onda ficar parada na tela.
        sobe = np.flatnonzero((x[:-601] < 0) & (x[1:-600] >= 0))
        i = int(sobe[0]) if len(sobe) else 0
        y = x[i:i + 600:3]
        px = np.linspace(0, w, len(y))
        p.setPen(QPen(self.cor, 1.5))
        p.drawPolyline(QPolygonF([QPointF(a, h / 2 - b * h * .46) for a, b in zip(px, y)]))


class TiraCanal(QFrame):
    mudou = Signal()

    def __init__(self, pista):
        super().__init__()
        cor = COR_PAPEL[pista.papel]
        nome, papel = QLabel(pista.nome), QLabel(NOME_PAPEL[pista.papel])
        nome.setStyleSheet("font-weight:600")
        papel.setStyleSheet(f"color:{cor}; font-size:12px")
        self.onda = Osciloscopio(cor)
        self.mudo, self.solo = QPushButton("M"), QPushButton("S")
        for b, dica in ((self.mudo, "Silenciar"), (self.solo, "Ouvir só este canal")):
            b.setObjectName("mini")
            b.setCheckable(True)
            b.setToolTip(dica)
            b.setAccessibleName(f"{dica}: {pista.nome}")
            b.toggled.connect(self.mudou)
        g = QGridLayout(self)
        g.setContentsMargins(4, 3, 4, 3)
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(0)
        g.addWidget(nome, 0, 0)
        g.addWidget(papel, 1, 0)
        g.addWidget(self.onda, 0, 1, 2, 1)
        g.addWidget(self.mudo, 0, 2, 2, 1)
        g.addWidget(self.solo, 0, 3, 2, 1)
        g.setColumnMinimumWidth(0, 88)
        g.setColumnStretch(1, 1)


class RoloNotas(QWidget):
    saltar = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 220)
        self.setCursor(Qt.PointingHandCursor)
        self.pos, self.dur, self.janela = 0.0, 0.0, 9.0
        self.canais, self.mudos = [], frozenset()
        self.lo, self.hi = 40, 80

    def carregar(self, r):
        self.canais, alturas = [], []
        for p in r.arranjo.pistas:
            ns = pista_para_notas(p)
            bat = bool(p.batidas)
            self.canais.append((np.array([n.inicio for n in ns]), np.array([n.fim for n in ns]),
                                np.array([n.altura for n in ns]), COR_PAPEL[p.papel], bat))
            if not bat:
                alturas += [n.altura for n in ns]
        self.dur = r.arranjo.q / 60
        if alturas:
            self.lo, self.hi = min(alturas) - 2, max(max(alturas) + 2, min(alturas) + 20)
        self.update()

    def _inicio(self):
        return max(0.0, min(self.pos - self.janela * .3, max(0.0, self.dur - self.janela)))

    def paintEvent(self, _):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(PAINEL))
        p.setRenderHint(QPainter.Antialiasing)
        p.drawRoundedRect(self.rect(), 8, 8)
        p.setRenderHint(QPainter.Antialiasing, False)
        mapa_h, bat_h = 34, 48
        area = h - mapa_h - bat_h
        t0, esc = self._inicio(), w / self.janela
        alt = area / (self.hi - self.lo + 1)
        y = lambda nota: area - (nota - self.lo + 1) * alt
        p.setPen(QColor(APAGADO))
        f = QFont("Segoe UI")
        f.setPixelSize(11)
        p.setFont(f)
        for nota in range(self.lo, self.hi + 1):
            if nota % 12 == 0:
                p.setPen(QColor(LINHA))
                p.drawLine(0, int(y(nota) + alt), w, int(y(nota) + alt))
                p.setPen(QColor(APAGADO))
                p.drawText(6, int(y(nota) + alt) - 3, f"Dó {nota // 12 - 1}")
        p.setPen(QColor(LINHA))
        p.drawLine(0, area, w, area)
        ordem = sorted(range(len(self.canais)),
                       key=lambda i: self.canais[i][3] == COR_PAPEL["solo"])
        for i in ordem:
            a, b, n, cor, bat = self.canais[i]
            if not len(a):
                continue
            c = QColor(cor)
            c.setAlphaF(.18 if i in self.mudos else .95)
            brilho = QColor("white") if i not in self.mudos else c
            for k in np.flatnonzero((b >= t0) & (a <= t0 + self.janela)):
                x, larg = (a[k] - t0) * esc, max(2.0, (b[k] - a[k]) * esc - 1)
                agora = a[k] <= self.pos < b[k]
                if bat:
                    faixa = {36: 2, 45: 2, 38: 1}.get(int(n[k]), 0)
                    p.fillRect(QRectF(x, area + 5 + faixa * 14, 5, 10), brilho if agora else c)
                else:
                    p.fillRect(QRectF(x, y(n[k]), larg, max(3, alt - 1)), brilho if agora else c)
        # Mapa da música inteira
        base = h - mapa_h
        p.fillRect(QRectF(0, base, w, mapa_h), QColor("#181b26"))
        if self.dur:
            em = w / self.dur
            for i in ordem:
                a, b, n, cor, bat = self.canais[i]
                if bat or i in self.mudos:
                    continue
                c = QColor(cor)
                c.setAlphaF(.7)
                p.setPen(c)
                passo = max(1, len(a) // 1500)
                for k in range(0, len(a), passo):
                    yy = int(base + mapa_h - 4 - (n[k] - self.lo) / (self.hi - self.lo) * (mapa_h - 8))
                    p.drawLine(int(a[k] * em), yy, int(b[k] * em), yy)
            v = QColor("white")
            v.setAlphaF(.10)
            p.fillRect(QRectF(t0 * em, base, self.janela * em, mapa_h), v)
            p.setPen(QPen(QColor(TEXTO), 1.5))
            p.drawLine(int(self.pos * em), base, int(self.pos * em), h)
            xp = int((self.pos - t0) * esc)
            p.drawLine(xp, 0, xp, base)

    def _clicar(self, e):
        if not self.dur:
            return
        x = min(max(e.position().x(), 0), self.width())
        if self._no_mapa:
            t = x / self.width() * self.dur
        else:
            t = self._t0 + x / self.width() * self.janela
        self.saltar.emit(min(t, self.dur - .05))

    def mousePressEvent(self, e):
        self._no_mapa, self._t0 = e.position().y() > self.height() - 34, self._inicio()
        self._clicar(e)

    def mouseMoveEvent(self, e):
        if self._no_mapa:
            self._clicar(e)

    def wheelEvent(self, e):
        self.janela = float(np.clip(self.janela * (.85 if e.angleDelta().y() > 0 else 1.18), 2, 60))
        self.update()


def _tempo(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def _rotulo(texto, nome):
    r = QLabel(texto)
    r.setObjectName(nome)
    return r


class Janela(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("816 Sound Studio")
        self.resize(1240, 780)
        self.setMinimumSize(960, 620)
        self.setAcceptDrops(True)
        # Cada abertura do programa começa por estas; depois segue a última usada.
        self.entrada, self.saida = pastas()
        self.musica = self.resultado = self.arquivo = None
        self.console, self.versao, self.tiras = "nes", 0, []
        self.abrindo = False
        self.rep, self.fila = Reprodutor(), QThreadPool()
        self.fila.setMaxThreadCount(1)
        self._montar()
        self.espera = QTimer(self, singleShot=True, interval=300, timeout=self.gerar)
        self.relogio = QTimer(self, interval=33, timeout=self._tique)
        self.relogio.start()
        self.carregar_exemplo()

    # ------------------------------------------------------------ montagem
    def _montar(self):
        raiz = QWidget(objectName="raiz")
        self.setCentralWidget(raiz)
        tudo = QVBoxLayout(raiz)
        tudo.setContentsMargins(16, 12, 16, 14)
        tudo.setSpacing(12)

        topo = QHBoxLayout()
        topo.setSpacing(10)
        topo.addWidget(_rotulo("816 Sound Studio", "titulo"))
        topo.addSpacing(16)
        self.r_musica, self.r_estado = _rotulo("", "musica"), _rotulo("", "apagado")
        nomes = QVBoxLayout()
        nomes.setSpacing(0)
        nomes.addWidget(self.r_musica)
        nomes.addWidget(self.r_estado)
        topo.addLayout(nomes, 1)
        b_ex, b_abrir = QPushButton("Ouvir exemplo"), QPushButton("Abrir música…")
        self.b_exportar = QPushButton("Exportar…")
        b_ex.clicked.connect(self.carregar_exemplo)
        b_abrir.clicked.connect(self.escolher)
        self.b_exportar.clicked.connect(self.exportar)
        b_abrir.setToolTip("Partitura (MIDI, MusicXML) ou áudio (WAV, MP3, FLAC, OGG)  ·  Ctrl+O")
        for b in (b_ex, b_abrir, self.b_exportar):
            topo.addWidget(b)
        tudo.addLayout(topo)

        self.barra = QProgressBar(textVisible=False, maximum=1000)
        pol = self.barra.sizePolicy()
        pol.setRetainSizeWhenHidden(True)
        self.barra.setSizePolicy(pol)
        self.barra.hide()

        linha = QHBoxLayout()
        linha.setSpacing(10)
        self.cartoes = {}
        for i, k in enumerate(("nes", "sms", "snes", "md")):
            c = CartaoConsole(k)
            c.setAutoExclusive(True)
            c.clicked.connect(lambda _=0, k=k: self.trocar_console(k))
            QShortcut(QKeySequence(str(i + 1)), self, lambda c=c: c.click())
            self.cartoes[k] = c
            linha.addWidget(c)
        self.cartoes["nes"].setChecked(True)
        tudo.addLayout(linha)
        tudo.addWidget(self.barra)

        meio = QHBoxLayout()
        meio.setSpacing(12)
        painel = QFrame(objectName="painel")
        painel.setFixedWidth(282)
        pl = QVBoxLayout(painel)
        pl.setContentsMargins(8, 10, 8, 8)
        pl.addWidget(_rotulo("  Canais do chip", "secao"))
        rol = QScrollArea(widgetResizable=True)
        rol.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        dentro = QWidget()
        self.lista = QVBoxLayout(dentro)
        self.lista.setContentsMargins(0, 0, 0, 0)
        self.lista.setSpacing(0)
        self.lista.addStretch()
        rol.setWidget(dentro)
        pl.addWidget(rol)
        meio.addWidget(painel)
        self.rolo = RoloNotas()
        self.rolo.saltar.connect(self.saltar)
        meio.addWidget(self.rolo, 1)
        meio.addWidget(self._opcoes())
        tudo.addLayout(meio, 1)

        baixo = QHBoxLayout()
        baixo.setSpacing(12)
        self.b_tocar = QPushButton("Tocar")
        self.b_tocar.setFixedWidth(96)
        self.b_tocar.clicked.connect(self.tocar)
        self.b_tocar.setToolTip("Barra de espaço")
        b_ini = QPushButton("Do início")
        b_ini.clicked.connect(lambda: self.saltar(0))
        QShortcut(QKeySequence(Qt.Key_Space), self, self.tocar)
        QShortcut(QKeySequence.Open, self, self.escolher)
        self.r_tempo = QLabel("0:00 / 0:00")
        self.r_aviso = _rotulo("", "apagado")
        self.r_aviso.setWordWrap(True)
        vol = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=80)
        vol.setFixedWidth(130)
        vol.setAccessibleName("Volume")
        vol.valueChanged.connect(lambda v: setattr(self.rep, "volume", v / 100))
        for w in (self.b_tocar, b_ini, self.r_tempo):
            baixo.addWidget(w)
        baixo.addWidget(self.r_aviso, 1)
        baixo.addWidget(QLabel("Volume"))
        baixo.addWidget(vol)
        tudo.addLayout(baixo)

    def _opcoes(self):
        painel = QFrame(objectName="painel")
        painel.setFixedWidth(236)
        fora = QVBoxLayout(painel)
        fora.setContentsMargins(0, 6, 0, 6)
        rol, dentro = QScrollArea(widgetResizable=True), QWidget()
        rol.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rol.setWidget(dentro)
        fora.addWidget(rol)
        v = QVBoxLayout(dentro)
        v.setContentsMargins(14, 4, 14, 6)
        v.setSpacing(6)
        v.addWidget(_rotulo("Interpretação", "secao"))

        def deslizante(texto, lo, hi, val, fmt):
            r, s = QLabel(), QSlider(Qt.Horizontal, minimum=lo, maximum=hi, value=val)
            mostra = lambda x: r.setText(f"{texto}: {fmt(x)}")
            mostra(val)
            s.setAccessibleName(texto)
            s.valueChanged.connect(mostra)
            v.addWidget(r)
            v.addWidget(s)
            return s

        v.addWidget(QLabel("Timbre do solo"))
        self.o_timbre = QComboBox()
        for nome, chave in TIMBRES:
            self.o_timbre.addItem(nome, chave)
        v.addWidget(self.o_timbre)
        self.r_arpejo = QLabel("Acordes no NES e Master System")
        self.r_arpejo.setWordWrap(True)
        v.addWidget(self.r_arpejo)
        self.o_arpejo = QComboBox()
        for nome, q in (("Arpejo rápido", 2), ("Arpejo médio", 4), ("Arpejo lento", 7), ("Só a nota aguda", 0)):
            self.o_arpejo.addItem(nome, q)
        v.addWidget(self.o_arpejo)
        self.o_transpor = deslizante("Tom", -12, 12, 0, lambda x: f"{x:+d} semitons" if x else "original")
        self.o_vel = deslizante("Velocidade", 50, 150, 100, lambda x: f"{x}%")
        self.o_vibrato, self.o_eco = QCheckBox("Vibrato no solo"), QCheckBox("Eco")
        self.o_perc = QCheckBox("Percussão")
        for c in (self.o_vibrato, self.o_eco, self.o_perc):
            c.setChecked(True)
            c.toggled.connect(self._mexeu)
            v.addWidget(c)
        for s in (self.o_transpor, self.o_vel):
            s.valueChanged.connect(self._mexeu)
        for s in (self.o_timbre, self.o_arpejo):
            s.currentIndexChanged.connect(self._mexeu)

        self.g_audio = QWidget()
        va = QVBoxLayout(self.g_audio)
        va.setContentsMargins(0, 8, 0, 0)
        va.setSpacing(6)
        va.addWidget(_rotulo("Transcrição do áudio", "secao"))
        va.addWidget(QLabel("Sensibilidade às notas"))
        self.o_sens = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=50)
        self.o_sens.setToolTip("Menos: só as notas claras. Mais: ouve detalhes, com mais erros.")
        va.addWidget(self.o_sens)
        b = QPushButton("Transcrever de novo")
        b.clicked.connect(lambda: self.abrir_arquivo(self.arquivo))
        va.addWidget(b)
        self.g_audio.hide()
        v.addWidget(self.g_audio)
        v.addStretch()
        return painel

    # --------------------------------------------------------------- ações
    def opcoes(self) -> Opcoes:
        return Opcoes(self.o_transpor.value(), self.o_vel.value() / 100, self.o_arpejo.currentData(),
                      self.o_vibrato.isChecked(), self.o_eco.isChecked(), self.o_perc.isChecked(),
                      self.o_timbre.currentData())

    def _mexeu(self, *_):
        self.espera.start()

    def trocar_console(self, k):
        self.console = k
        for w in (self.o_arpejo, self.r_arpejo):
            w.setEnabled(CONSOLES[k]["bits"] == 8)
        self.gerar()

    def carregar_exemplo(self):
        self._nova_musica(musica_exemplo(), None)

    def escolher(self):
        def filtro(exts):
            return " ".join("*" + e for e in sorted(exts))
        c, _ = QFileDialog.getOpenFileName(
            self, "Abrir música", str(self.entrada),
            f"Partituras e áudio ({filtro(set(PARTITURAS) | AUDIO)});;"
            f"Partituras ({filtro(PARTITURAS)});;Áudio ({filtro(AUDIO)})")
        if c:
            self.abrir_arquivo(c)

    def abrir_arquivo(self, caminho):
        self.entrada = Path(caminho).parent
        audio = Path(caminho).suffix.lower() in AUDIO
        sens = self.o_sens.value() / 100
        self.versao += 1
        self.espera.stop()
        self.abrindo = True
        self._rodar(lambda prog: abrir(caminho, sens, True, prog),
                    lambda m: self._nova_musica(m, caminho),
                    "Ouvindo e transcrevendo o áudio…" if audio else "Lendo a partitura…")

    def _nova_musica(self, m, caminho):
        self.abrindo = False
        self.rep.pausar()
        self.rep.pos = 0
        self.musica, self.arquivo = m, caminho
        self.r_musica.setText(m.titulo)
        self.g_audio.setVisible(bool(caminho) and Path(caminho).suffix.lower() in AUDIO)
        self.gerar()

    def gerar(self):
        self.espera.stop()
        if self.musica is None or self.abrindo:
            return                    # ao abrir, as opções novas já entram
        self.versao += 1
        k = self.console
        self._rodar(lambda prog, m=self.musica, op=self.opcoes(): produzir(m, k, op, prog),
                    self._pronto, f"Tocando no {CONSOLES[k]['nome']}…")

    def _rodar(self, funcao, pronto, texto):
        """Roda fora da interface; só o pedido mais recente é aproveitado."""
        v = self.versao
        self.fila.clear()
        t = Tarefa(funcao)
        t.setAutoDelete(False)
        self._tarefa = t
        self.r_estado.setText(texto)
        self.barra.setValue(0)
        self.barra.show()

        def se_atual(f):
            return lambda x: f(x) if v == self.versao else None

        def erro(msg):
            self.barra.hide()
            self.r_estado.setText("")
            abria, self.abrindo = self.abrindo, False
            QMessageBox.warning(self, "816 Sound Studio", msg)
            if abria:
                self.gerar()          # continua com a música anterior

        def fim(x):
            self.barra.hide()
            pronto(x)
        t.s.progresso.connect(se_atual(lambda p: self.barra.setValue(int(p * 1000))), Qt.QueuedConnection)
        t.s.pronto.connect(se_atual(fim), Qt.QueuedConnection)
        t.s.erro.connect(se_atual(erro), Qt.QueuedConnection)
        self.fila.start(t)

    def _pronto(self, r):
        antigo = self.resultado
        frac = self.rep.pos / len(antigo.canais) if antigo is not None else 0
        mesmo = antigo is not None and antigo.arranjo.console == r.arranjo.console
        estado = [(t.mudo.isChecked(), t.solo.isChecked()) for t in self.tiras] if mesmo else None
        self.resultado = r
        for t in self.tiras:
            self.lista.removeWidget(t)
            t.hide()
            t.deleteLater()
        self.tiras = []
        for i, p in enumerate(r.arranjo.pistas):
            t = TiraCanal(p)
            if estado:
                t.mudo.setChecked(estado[i][0])
                t.solo.setChecked(estado[i][1])
            t.mudou.connect(self._mudos)
            self.lista.insertWidget(i, t)
            self.tiras.append(t)
        self.rolo.carregar(r)
        self._mudos()
        self.rep.carregar(r, int(frac * len(r.canais)))
        i = CONSOLES[r.arranjo.console]
        self.r_estado.setText(f"{len(self.musica.notas)} notas no {i['nome']}, chip {i['chip']}")
        self.r_aviso.setText("  ".join(self.musica.avisos + r.arranjo.avisos))
        cor = DESTAQUE[r.arranjo.console]
        self.b_tocar.setStyleSheet(f"background:{cor}; color:{FUNDO}; font-weight:700; border:none;")
        self.barra.setStyleSheet(f"QProgressBar::chunk {{ background:{cor}; border-radius:2px; }}")

    def _mudos(self):
        solos = {i for i, t in enumerate(self.tiras) if t.solo.isChecked()}
        m = {i for i, t in enumerate(self.tiras)
             if t.mudo.isChecked() or (solos and i not in solos)}
        self.rep.mudos = self.rolo.mudos = frozenset(m)
        self.rolo.update()

    def tocar(self):
        if self.resultado is None:
            return
        if self.rep.tocando:
            self.rep.pausar()
            return
        try:
            self.rep.tocar()
        except Exception as e:
            QMessageBox.warning(self, "816 Sound Studio", f"Não consegui usar a saída de som: {e}")

    def saltar(self, t):
        if self.resultado is not None:
            self.rep.pos = int(max(0, t) * TAXA)

    def _tique(self):
        self.b_tocar.setText("Pausar" if self.rep.tocando else "Tocar")
        if self.resultado is None:
            return
        pos = self.rep.pos
        if pos / TAXA != self.rolo.pos:
            self.rolo.pos = pos / TAXA
            self.rolo.update()
        self.r_tempo.setText(f"{_tempo(pos / TAXA)} / {_tempo(len(self.resultado.canais) / TAXA)}")
        for i, t in enumerate(self.tiras):
            if self.rep.tocando and i not in self.rep.mudos:
                x = self.resultado.canais[pos:pos + 1800, i] * (self.resultado.ganhos[i].max() * 2.2)
                t.onda.mostrar(np.clip(x, -1, 1))
            elif t.onda.dados is not None:
                t.onda.mostrar(None)

    def exportar(self):
        r = self.resultado
        if r is None:
            return
        nome = re.sub(r'[<>:"/\\|?*]', "", self.musica.titulo).strip() or "musica"
        c, _ = QFileDialog.getSaveFileName(
            self, "Exportar", str(self.saida / f"{nome} ({CONSOLES[r.arranjo.console]['nome']}).wav"),
            "Áudio WAV (*.wav);;Áudio MP3 (*.mp3);;Áudio FLAC (*.flac);;Arranjo em MIDI (*.mid)")
        if not c:
            return
        self.saida = Path(c).parent
        try:
            if c.lower().endswith(".mid"):
                exportar_midi(r, c)
            else:
                exportar_audio(r, c, self.rep.mudos)
            self.r_aviso.setText(f"Exportado: {c}")
        except Exception as e:
            QMessageBox.warning(self, "816 Sound Studio", f"Não consegui salvar: {e}")

    # -------------------------------------------------------------- janela
    def dragEnterEvent(self, e):
        u = e.mimeData().urls()
        if u and Path(u[0].toLocalFile()).suffix.lower() in set(PARTITURAS) | AUDIO:
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.abrir_arquivo(e.mimeData().urls()[0].toLocalFile())

    def closeEvent(self, e):
        self.versao += 1
        self.fila.clear()
        self.rep.fechar()
        self.fila.waitForDone(5000)
        e.accept()


def aplicar_tema(app):
    app.setStyle("Fusion")
    p = QPalette()
    for papel, cor in ((QPalette.Window, FUNDO), (QPalette.Base, FUNDO), (QPalette.Button, "#2a2f42"),
                       (QPalette.Text, TEXTO), (QPalette.WindowText, TEXTO), (QPalette.ButtonText, TEXTO),
                       (QPalette.Highlight, "#4a5378"), (QPalette.Accent, "#4a5378"),
                       (QPalette.HighlightedText, TEXTO)):
        p.setColor(papel, QColor(cor))
    app.setPalette(p)
    app.setStyleSheet(ESTILO)


def executar(arquivo=None) -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    aplicar_tema(app)
    j = Janela()
    j.show()
    if arquivo:
        j.abrir_arquivo(arquivo)
    return app.exec()
