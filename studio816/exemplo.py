"""Música original de demonstração, para ouvir os consoles sem abrir arquivo."""
from .modelo import Musica, Nota


def musica_exemplo() -> Musica:
    b = 60 / 138
    notas = []

    def por(t, d, h, v, parte, prog, bat=False):
        notas.append(Nota(t * b, (t + d) * b, h, v, parte, prog, bat))

    acordes = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62),
               (57, 60, 64), (53, 57, 60), (50, 53, 57), (52, 56, 59)]
    tema = [[(0, 1, 76), (1, .5, 81), (1.5, .5, 79), (2, 1, 76), (3, 1, 72)],
            [(0, 1.5, 77), (1.5, .5, 76), (2, 1, 74), (3, 1, 72)],
            [(0, 1, 79), (1, .5, 76), (1.5, .5, 79), (2, 2, 84)],
            [(0, .5, 83), (.5, .5, 81), (1, 1, 79), (2, 2, 74)],
            [(0, 1, 76), (1, .5, 81), (1.5, .5, 83), (2, 1, 84), (3, 1, 81)],
            [(0, 1, 81), (1, 1, 77), (2, 1.5, 84), (3.5, .5, 81)],
            [(0, .5, 77), (.5, .5, 81), (1, 1, 86), (2, 1, 84), (3, 1, 81)],
            [(0, 1, 80), (1, 1, 83), (2, 2, 88)]]
    for volta in range(2):
        for c, (ac, frase) in enumerate(zip(acordes, tema)):
            t = (volta * 8 + c) * 4
            for i, d, h in frase:
                por(t + i, d * .92, h, .9, 0, 81)
            for h in ac:
                por(t, 1.8, h, .6, 1, 48)
                por(t + 2, 1.8, h, .55, 1, 48)
            for k in range(8):
                por(t + k * .5, .42, ac[0] - 24 + 12 * (k % 2), .85, 2, 38)
                por(t + k * .5, .1, 46 if k == 7 else 42, .55, 3, 0, True)
            for k in (0, 1.5, 2):
                por(t + k, .1, 36, .95, 3, 0, True)
            for k in (1, 3):
                por(t + k, .1, 38, .9, 3, 0, True)
        por(volta * 32, .1, 49, .8, 3, 0, True)
    por(64, 3, 81, .9, 0, 81)
    por(64, 3, 33, .85, 2, 38)
    for h in (57, 60, 64):
        por(64, 3, h, .6, 1, 48)
    notas.sort(key=lambda n: (n.inicio, n.altura))
    return Musica("Exemplo: Fase 1", notas, {0: "Solo", 1: "Cordas", 2: "Baixo", 3: "Bateria"})
