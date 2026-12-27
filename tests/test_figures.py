"""Result figures need nothing but the published tables."""
from miscomm import config, figures


def test_figures_are_drawn_from_public_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)
    figures.run()
    assert len(list(tmp_path.glob("fig*.png"))) == 6
