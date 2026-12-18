"""
Tests for the GOP scoring core using synthetic CTC emissions, so they run
without downloading the wav2vec2 model.

Run from flask-server/:  python -m pytest test_pronunciation.py
"""

import numpy as np
import pytest
import torch

from pronunciation import ARPABET, R_COLORED, PhoneInventory, Word, score_emissions


def make_vocab():
    symbols = {"<pad>"}
    for _, candidates, extras in ARPABET.values():
        symbols.update(candidates)
        symbols.update(extras)
    for combined, extras in R_COLORED.values():
        symbols.add(combined)
        symbols.update(extras)
    vocab = {"<pad>": 0}
    for s in sorted(symbols - {"<pad>"}):
        vocab[s] = len(vocab)
    return vocab


VOCAB = make_vocab()
INV = PhoneInventory(VOCAB)


def emissions_for(spoken, frames_per_phone=3, gap=2):
    """Peaky CTC-like log-posteriors that 'say' the given IPA tokens."""
    V = len(VOCAB)
    rows = []

    def frame(token_id, p=0.9):
        row = np.full(V, (1 - p) / (V - 1))
        row[token_id] = p
        return row

    for _ in range(gap):
        rows.append(frame(0))
    for sym in spoken:
        for _ in range(frames_per_phone):
            rows.append(frame(VOCAB[sym]))
        for _ in range(gap):
            rows.append(frame(0))
    return torch.log(torch.tensor(np.array(rows), dtype=torch.float32))


def word(text, arpa):
    return Word(text=text, phones=INV.phones(arpa))


CAT = [word("cat", ["K", "AE1", "T"])]


def phones_of(result):
    return [p for w in result["words"] for p in w["phones"]]


def test_correct_pronunciation_scores_high():
    res = score_emissions(emissions_for(["k", "æ", "t"]), CAT, INV)
    assert all(p["status"] == "good" for p in phones_of(res))
    assert res["score"] >= 90
    assert res["heard"] == "k æ t"


def test_substitution_is_flagged_with_heard_phone():
    res = score_emissions(emissions_for(["k", "ɛ", "t"]), CAT, INV)
    k, vowel, t = phones_of(res)
    assert vowel["status"] == "poor"
    assert vowel["heard"] == "ɛ"
    assert vowel["gop"] < 0
    assert k["status"] == "good" and t["status"] == "good"


def test_deletion_is_flagged():
    res = score_emissions(emissions_for(["k", "æ"]), CAT, INV)
    t = phones_of(res)[2]
    assert t["status"] == "poor"
    assert t["heard"] == "∅"


def test_accepted_variant_is_not_penalised():
    # Flapped T (as in American "butter") is a normal variant of /t/.
    words = [word("butter", ["B", "AH1", "T", "ER0"])]
    res = score_emissions(emissions_for(["b", "ʌ", "ɾ", "ɚ"]), words, INV)
    assert all(p["status"] == "good" for p in phones_of(res))


def test_multiword_timings_and_scores():
    words = [word("the", ["DH", "AH0"]), word("cat", ["K", "AE1", "T"])]
    res = score_emissions(emissions_for(["ð", "ə", "k", "æ", "t"]), words, INV)
    the, cat = res["words"]
    assert the["word"] == "the" and cat["word"] == "cat"
    assert 0 <= the["start"] < the["end"] <= cat["start"] < cat["end"]
    assert the["status"] == cat["status"] == "good"


def test_th_fronting_reports_substitute():
    # Common learner error: /θ/ -> /s/ ("sink" for "think").
    words = [word("think", ["TH", "IH1", "NG", "K"])]
    res = score_emissions(emissions_for(["s", "ɪ", "ŋ", "k"]), words, INV)
    th = phones_of(res)[0]
    assert th["status"] == "poor" and th["heard"] == "s"


def test_too_short_recording_raises():
    words = [word("cat", ["K", "AE1", "T"])] * 5
    with pytest.raises(ValueError):
        score_emissions(emissions_for(["k"], frames_per_phone=1, gap=0), words, INV)


def test_stress_specific_mapping():
    assert INV.phone("AH0").ipa == "ə"
    assert INV.phone("AH1").ipa == "ʌ"
    assert INV.phone("ER0").ipa == "ɚ"
    assert INV.phone("IY1").primary == (VOCAB["iː"],)


def test_r_colored_vowel_is_merged_and_split_form_accepted():
    clear = word("clear", ["K", "L", "IH1", "R"])
    assert [p.ipa for p in clear.phones] == ["k", "l", "ɪr"]
    for spoken in (["k", "l", "ɪɹ"], ["k", "l", "ɪ", "ɹ"]):
        res = score_emissions(emissions_for(spoken), [clear], INV)
        assert all(p["status"] == "good" for p in phones_of(res)), spoken


def test_dropped_r_is_flagged():
    car = word("car", ["K", "AA1", "R"])
    res = score_emissions(emissions_for(["k", "ɑː"]), [car], INV)
    vowel_r = phones_of(res)[1]
    assert vowel_r["status"] == "poor" and vowel_r["heard"] == "ɑː"
