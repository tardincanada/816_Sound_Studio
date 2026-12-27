import sys
from pathlib import Path

from studio816 import projeto


def test_pelo_codigo():
    raiz = Path(projeto.__file__).parent.parent
    assert projeto.pastas() == (raiz / "Entrada", raiz / "Saída")


def test_exe_no_projeto_e_sozinho(tmp_path, monkeypatch):
    dist = tmp_path / "dist" / "816"
    dist.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(dist / "816.exe"))
    (tmp_path / "Entrada").mkdir()
    assert projeto.pastas() == (tmp_path / "Entrada", tmp_path / "Saída")
    assert (tmp_path / "Saída").is_dir()
    (tmp_path / "Entrada").rmdir()
    assert projeto.pastas() == (dist / "Entrada", dist / "Saída")


def test_janelas_comecam_pelas_pastas(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog
    from studio816 import interface
    app = QApplication.instance() or QApplication([])
    vistos = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (vistos.append(Path(a[2])), ("", ""))[1])
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (vistos.append(Path(a[2])), ("", ""))[1])
    j = interface.Janela()
    j.fila.waitForDone()
    for _ in range(20):
        app.processEvents()
    j.escolher()
    j.exportar()
    j.close()
    entrada, saida = projeto.pastas()
    assert vistos == [entrada, saida / "Exemplo Fase 1 (NES).wav"]
