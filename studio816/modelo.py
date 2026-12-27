"""Representação comum da música, venha ela de partitura ou de áudio."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Nota:
    inicio: float          # segundos
    fim: float
    altura: int            # número MIDI
    vel: float = 0.8       # 0..1
    parte: int = 0
    programa: int = -1     # programa General MIDI; -1 = desconhecido
    bateria: bool = False  # se True, altura segue o mapa de percussão GM


@dataclass
class Musica:
    titulo: str
    notas: list[Nota]
    partes: dict[int, str] = field(default_factory=dict)
    avisos: list[str] = field(default_factory=list)

    @property
    def duracao(self) -> float:
        return max((n.fim for n in self.notas), default=0.0)


class ErroDeArquivo(Exception):
    """Problema no arquivo do usuário, com mensagem pronta para mostrar."""


FAMILIAS = ["piano", "sino", "orgao", "guitarra", "baixo", "cordas",
            "coral", "metais", "flauta", "sintetizador"]


def familia(programa: int) -> str | None:
    if programa < 0:
        return None
    for limite, nome in ((8, "piano"), (16, "sino"), (24, "orgao"), (32, "guitarra"),
                         (40, "baixo"), (52, "cordas"), (56, "coral"), (72, "metais"),
                         (80, "flauta"), (88, "sintetizador"), (104, "cordas"),
                         (112, "guitarra"), (120, "sino")):
        if programa < limite:
            return nome
    return "sintetizador"
