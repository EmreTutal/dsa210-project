"""Specificity lexicons on synthetic Turkish and English prompts."""
import numpy as np
import pandas as pd
import pytest

from miscomm.features import SpecificityIndex, count_referents, specificity_counts, specificity_table


@pytest.mark.parametrize("text, n", [
    ("Fix the login page", 0),
    ("Rename user_id to userId in src/app/models.py", 3),
    ("Use exactly 3 bullets and 120 words", 2),
    ('Change "Save" to "Submit" on https://example.org/form', 3),
    ("Tabloyu ve/veya grafiği güncelle", 0),  # and/or is not a path
    ("Ahmet'in notu ve Ayşe'nin notu", 0),  # apostrophes are not quotes
    ("error error 42 42", 1),  # distinct
])
def test_referents(text, n):
    assert count_referents(text) == n


@pytest.mark.parametrize("text, n", [
    ("Only change the header, don't touch the footer.", 2),
    ("Sadece başlığı değiştir, şemaya dokunma.", 2),
    ("sadece basligi degistir, semaya dokunma", 2),  # typed without Turkish letters
    ("Testleri bozmadan yap", 1),
    ("Kısa bir açıklama.", 0),  # noun
    ("Yeni bir ekleme yap", 0),  # verbal noun, not a negated imperative
    ("Bu sisteme bak", 0),  # dative, not a negated imperative
    ("Kısa olsun", 1),
])
def test_constraints(text, n):
    assert specificity_counts(text)["n_constraints"] == n


@pytest.mark.parametrize("text, present", [
    ("Use a warm colour, e.g. orange", True),
    ("Mesela kırmızı bir buton", True),
    ("elma, armut gibi meyveler", True),
    ("Eskisi gibi yap", False),
    ("Give me an answer", False),
])
def test_example(text, present):
    assert specificity_counts(text)["has_example"] is present


def test_deictic_rate_and_folding_collisions():
    assert specificity_counts("bunu böyle yap")["deictic_rate"] == pytest.approx(2 / 3)
    assert specificity_counts("şunu düzelt")["deictic_rate"] == pytest.approx(1 / 2)
    assert specificity_counts("bana su ve söyle")["deictic_rate"] == 0  # water / say
    assert specificity_counts("Make sure that tests pass")["deictic_rate"] == 0
    assert specificity_counts("")["deictic_rate"] == 0


def test_vague_terms():
    assert specificity_counts("Make it better somehow")["n_vague"] == 2
    assert specificity_counts("biraz daha iyi yap, bir şeyler ekle")["n_vague"] == 3
    assert specificity_counts("Bunu detaylı bir şekilde anlat")["n_vague"] == 0  # "in a detailed way"


def test_index_orders_prompts_and_scales_on_training_rows_only():
    texts = pd.Series([
        "In src/app/login.py, only change validate_email(), e.g. reject 'a@b'. Don't touch the tests.",
        "Add a logout button to the page",
        "bunu biraz düzelt",
    ])
    counts = specificity_table(texts)
    index = SpecificityIndex.fit(counts)
    si = index.transform(counts)
    assert si[0] > si[1] > si[2] and abs(si.mean()) < 1e-9
    assert index.transform(counts.iloc[[2]]).iloc[0] == pytest.approx(si[2])  # no refit on new rows
    assert np.isfinite(SpecificityIndex.fit(counts.iloc[[1]]).transform(counts)).all()  # zero SD is safe
