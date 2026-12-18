"""
Phoneme-level pronunciation scoring with a CTC phoneme recognizer.

Pipeline
--------
1. Target text -> expected phonemes (ARPAbet via g2p_en), mapped onto the
   phoneme vocabulary of a wav2vec2 CTC model.
2. User audio -> frame-level phoneme log-posteriors from the wav2vec2 model.
3. Goodness of Pronunciation (GOP) for every expected phoneme, computed as a
   CTC likelihood ratio:

       GOP(i) = log P(audio | canonical sequence, phone i = best accepted variant)
              - max over q of log P(audio | canonical sequence, phone i -> q)

   where q ranges over every other English phoneme plus deletion of phone i.
   A positive GOP means the expected phoneme explains the audio better than
   any substitution or omission; a negative GOP means some other phoneme
   (reported back as what was "heard") fits better. This substitution-based
   formulation avoids the frame-averaging of classic GOP, which is unreliable
   for CTC models because their posteriors are "peaky" (mostly blank frames).
   Scoring runs twice: the first pass picks which accepted variant the speaker
   used at each position, the second rescores with those variants as context.
4. Viterbi forced alignment of the canonical sequence gives word timings.

Phoneme variants that are normal in General American English (flapped T,
reduced vowels, cot/caught merger, ...) are treated as correct, so a native
speaker is not penalised for them.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch

MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
SAMPLE_RATE = 16000
FRAME_SECONDS = 0.02  # wav2vec2 downsamples 16 kHz audio by 320 -> 20 ms frames

# ARPAbet -> (display IPA, candidate model tokens in order of preference,
# extra variants accepted as correct). Keys ending in a digit are
# stress-specific and take precedence over the bare phone.
ARPABET = {
    "AA": ("ɑ", ["ɑː", "ɑ"], ["ɔː", "ɔ", "ɒ"]),
    "AE": ("æ", ["æ"], ["a"]),
    "AH0": ("ə", ["ə"], ["ɐ", "ᵻ", "ɪ", "ʌ"]),
    "AH": ("ʌ", ["ʌ"], ["ə", "ɐ"]),
    "AO": ("ɔ", ["ɔː", "ɔ"], ["ɑː", "ɑ", "ɒ"]),
    "AW": ("aʊ", ["aʊ"], []),
    "AY": ("aɪ", ["aɪ"], []),
    "EH": ("ɛ", ["ɛ"], ["e"]),
    "ER0": ("ɚ", ["ɚ"], ["ɜː", "ɝ", "ə"]),
    "ER": ("ɝ", ["ɜː", "ɝ", "ɚ"], ["ɚ", "ɝ", "ɜː", "ɜ"]),
    "EY": ("eɪ", ["eɪ"], ["e"]),
    "IH": ("ɪ", ["ɪ"], ["ᵻ", "i"]),
    "IY0": ("i", ["i", "iː"], ["iː", "ɪ"]),
    "IY": ("i", ["iː", "i"], ["i"]),
    "OW": ("oʊ", ["oʊ", "əʊ", "o"], ["oː", "o"]),
    "OY": ("ɔɪ", ["ɔɪ"], []),
    "UH": ("ʊ", ["ʊ"], []),
    "UW": ("u", ["uː", "u"], ["u"]),
    "B": ("b", ["b"], []),
    "CH": ("tʃ", ["tʃ", "ʧ"], []),
    "D": ("d", ["d"], ["ɾ"]),
    "DH": ("ð", ["ð"], []),
    "F": ("f", ["f"], []),
    "G": ("g", ["ɡ", "g"], []),
    "HH": ("h", ["h"], []),
    "JH": ("dʒ", ["dʒ", "ʤ"], []),
    "K": ("k", ["k"], []),
    "L": ("l", ["l"], ["ɫ"]),
    "M": ("m", ["m"], []),
    "N": ("n", ["n"], []),
    "NG": ("ŋ", ["ŋ"], []),
    "P": ("p", ["p"], []),
    "R": ("r", ["ɹ", "r"], []),
    "S": ("s", ["s"], []),
    "SH": ("ʃ", ["ʃ"], []),
    "T": ("t", ["t"], ["ɾ", "ʔ"]),
    "TH": ("θ", ["θ"], []),
    "V": ("v", ["v"], []),
    "W": ("w", ["w"], []),
    "Y": ("j", ["j"], []),
    "Z": ("z", ["z"], []),
    "ZH": ("ʒ", ["ʒ"], []),
}

# The espeak-trained model has single tokens for many vowel + R sequences
# ("clear" -> k l ɪɹ). Pairs of ARPAbet phones are merged into one phone when
# the model has such a token; the split form (vowel, then R) is accepted too.
# (first, second) -> (combined token, other combined tokens also accepted)
R_COLORED = {
    ("IH", "R"): ("ɪɹ", []),
    ("IY", "R"): ("ɪɹ", []),
    ("EH", "R"): ("ɛɹ", []),
    ("EY", "R"): ("ɛɹ", []),
    ("UH", "R"): ("ʊɹ", ["ɔːɹ", "oːɹ"]),
    ("UW", "R"): ("ʊɹ", ["ɔːɹ", "oːɹ"]),
    ("AA", "R"): ("ɑːɹ", []),
    ("AO", "R"): ("ɔːɹ", ["oːɹ"]),
    ("OW", "R"): ("oːɹ", ["ɔːɹ"]),
    ("AY", "ER"): ("aɪɚ", ["aɪə"]),
}

Tokens = tuple  # a phone as a tuple of model token ids (usually length 1)


@dataclass
class Phone:
    arpa: str
    ipa: str
    primary: Tokens
    accepted: list  # list[Tokens], primary first


@dataclass
class Word:
    text: str
    phones: list = field(default_factory=list)


class PhoneInventory:
    """Maps ARPAbet phones onto a CTC model's token vocabulary."""

    def __init__(self, vocab: dict):
        self.vocab = vocab
        self.id_to_token = {i: t for t, i in vocab.items()}
        self.blank_id = vocab.get("<pad>", 0)

        self.entries = {}  # arpa key -> (ipa, primary tokens, accepted list)
        for key, (ipa, candidates, extras) in ARPABET.items():
            resolved = [r for r in (self._resolve(c) for c in candidates) if r]
            if not resolved:
                raise ValueError(f"No model token found for ARPAbet phone {key}")
            primary = resolved[0]
            accepted = [primary]
            for alt in resolved[1:] + [self._resolve(e) for e in extras]:
                if alt and alt not in accepted:
                    accepted.append(alt)
            self.entries[key] = (ipa, primary, accepted)

        # Vowel + R pairs the model has a single token for.
        self.r_colored = {}
        for pair, (combined, extras) in R_COLORED.items():
            if combined in vocab:
                others = [(vocab[e],) for e in extras if e in vocab]
                self.r_colored[pair] = ((vocab[combined],), others)

        # Every phone the scorer may propose as a substitution.
        self.competitors = []
        candidates = [a for _, _, acc in self.entries.values() for a in acc]
        candidates += [c for c, _ in self.r_colored.values()]
        for toks in candidates:
            if toks not in self.competitors:
                self.competitors.append(toks)

    def _resolve(self, symbol: str):
        if symbol in self.vocab:
            return (self.vocab[symbol],)
        # Fall back to spelling a multi-character phone out of single tokens.
        if len(symbol) > 1 and all(ch in self.vocab for ch in symbol):
            return tuple(self.vocab[ch] for ch in symbol)
        return None

    def phone(self, arpa_with_stress: str) -> Phone:
        base = arpa_with_stress.rstrip("012")
        stress = arpa_with_stress[len(base):]
        key = base + "0" if stress == "0" and base + "0" in self.entries else base
        if key not in self.entries:
            raise KeyError(f"Unknown ARPAbet phone {arpa_with_stress}")
        ipa, primary, accepted = self.entries[key]
        return Phone(arpa=base, ipa=ipa, primary=primary, accepted=list(accepted))

    def phones(self, arpa_sequence: list) -> list:
        """ARPAbet phones of one word -> Phones, merging vowel + R pairs."""
        phones, i = [], 0
        while i < len(arpa_sequence):
            first = self.phone(arpa_sequence[i])
            if i + 1 < len(arpa_sequence):
                second = self.phone(arpa_sequence[i + 1])
                merged = self.r_colored.get((first.arpa, second.arpa))
                if merged:
                    combined, others = merged
                    accepted = [combined] + others
                    for v in first.accepted[:2]:
                        split = v + second.primary
                        if split not in accepted:
                            accepted.append(split)
                    phones.append(Phone(arpa=f"{first.arpa} {second.arpa}",
                                        ipa=first.ipa + second.ipa,
                                        primary=combined, accepted=accepted))
                    i += 2
                    continue
            phones.append(first)
            i += 1
        return phones

    def label(self, toks: Tokens) -> str:
        if not toks:
            return "∅"
        # Use the same symbols as the expected-phone display (r, g).
        return "".join(self.id_to_token[t] for t in toks).replace("ɹ", "r").replace("ɡ", "g")


# --------------------------------------------------------------------------
# Scoring core (model-independent, so it can be unit-tested on synthetic data)
# --------------------------------------------------------------------------

def gop_to_score(gop: float) -> float:
    """Map a log-likelihood ratio to 0-100 (50 = tie with best alternative)."""
    return 100.0 / (1.0 + math.exp(-gop))


def status_for(score: float) -> str:
    if score >= 70:
        return "good"
    if score >= 40:
        return "fair"
    return "poor"


def _sequence_log_likelihoods(log_probs: torch.Tensor, sequences: list, blank: int,
                              batch_size: int = 256) -> np.ndarray:
    """log P(audio | sequence) under CTC for many token sequences at once."""
    T = log_probs.shape[0]
    out = np.empty(len(sequences), dtype=np.float64)
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        lengths = torch.tensor([len(s) for s in chunk], dtype=torch.long)
        max_len = max(1, int(lengths.max()))
        targets = torch.full((len(chunk), max_len), blank, dtype=torch.long)
        for row, seq in enumerate(chunk):
            if seq:
                targets[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        lp = log_probs.unsqueeze(1).expand(T, len(chunk), log_probs.shape[1])
        nll = torch.nn.functional.ctc_loss(
            lp, targets, torch.full((len(chunk),), T, dtype=torch.long), lengths,
            blank=blank, reduction="none", zero_infinity=False,
        )
        out[start:start + len(chunk)] = -nll.double().numpy()
    return out


def _viterbi_align(log_probs: np.ndarray, tokens: list, blank: int):
    """CTC Viterbi forced alignment. Returns (first_frame, last_frame) per token."""
    T, L = log_probs.shape[0], len(tokens)
    if L == 0 or T < L:
        return None
    ext = [blank]
    for t in tokens:
        ext += [t, blank]
    S = len(ext)
    neg = -np.inf
    dp = np.full((T, S), neg)
    back = np.zeros((T, S), dtype=np.int64)
    dp[0, 0] = log_probs[0, ext[0]]
    dp[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + log_probs[t, ext[s]]
            back[t, s] = arg
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if not np.isfinite(dp[T - 1, s]):
        return None
    spans = [[None, None] for _ in tokens]
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            k = s // 2
            spans[k][0] = t
            if spans[k][1] is None:
                spans[k][1] = t
        s = back[t, s]
    return [tuple(sp) for sp in spans]


def greedy_decode(log_probs: torch.Tensor, inventory: PhoneInventory) -> str:
    ids = log_probs.argmax(dim=-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != inventory.blank_id:
            out.append(inventory.id_to_token.get(i, ""))
        prev = i
    return " ".join(out)


def score_emissions(log_probs: torch.Tensor, words: list, inventory: PhoneInventory) -> dict:
    """
    Score expected words against frame-level log-posteriors.

    log_probs: [T, V] log-softmax output of the CTC model.
    words: list[Word] with phones filled in.
    """
    phones = [p for w in words for p in w.phones]
    if not phones:
        raise ValueError("Target text contains no scorable words")

    # Restrict the CTC computation to blank + English phone tokens: this keeps
    # memory small when scoring thousands of hypotheses in one batch.
    used = sorted({inventory.blank_id}
                  | {t for c in inventory.competitors for t in c}
                  | {t for p in phones for a in p.accepted for t in a})
    remap = {tok: i for i, tok in enumerate(used)}
    sub_lp = log_probs[:, used].float()
    blank = remap[inventory.blank_id]

    def flatten(choice):
        return [remap[t] for toks in choice for t in toks]

    shared = inventory.competitors + [()]  # () = phone deleted
    # Each position is scored against the shared competitors plus any of its
    # own accepted variants (e.g. a split vowel + R) not already among them.
    position_candidates = [shared + [a for a in p.accepted if a not in shared]
                           for p in phones]

    if sub_lp.shape[0] < len(flatten([p.primary for p in phones])):
        raise ValueError("Recording is too short for the target sentence")

    def score_positions(context):
        """CTC log-likelihood of every candidate at every position, with the
        rest of the sentence fixed to `context`."""
        sequences, offsets = [flatten(context)], []
        for i, candidates in enumerate(position_candidates):
            offsets.append(len(sequences))
            for cand in candidates:
                sequences.append(flatten(context[:i] + [cand] + context[i + 1:]))
        ll = _sequence_log_likelihoods(sub_lp, sequences, blank)
        if not np.isfinite(ll[0]):
            raise ValueError("Recording is too short for the target sentence")
        return [ll[o: o + len(c)] for o, c in zip(offsets, position_candidates)]

    def best_accepted(rows):
        return [p.accepted[int(np.argmax([row[cands.index(a)] for a in p.accepted]))]
                for p, row, cands in zip(phones, rows, position_candidates)]

    # Pass 1 picks the accepted variant the speaker used at each position
    # (e.g. flapped vs. released T); pass 2 rescores with those variants as
    # context, so a legitimate variant doesn't lower its neighbours' scores.
    rows = score_positions([p.primary for p in phones])
    best_variant = best_accepted(rows)
    rows = score_positions(best_variant)
    best_variant = best_accepted(rows)

    phone_results = []
    for phone, row, candidates, variant in zip(phones, rows, position_candidates, best_variant):
        acc_ll = row[candidates.index(variant)]
        rejected = [(row[j], cand) for j, cand in enumerate(candidates)
                    if cand not in phone.accepted]
        rej_ll, rej_cand = max(rejected, key=lambda x: x[0])

        gop = float(np.clip(acc_ll - rej_ll, -50.0, 50.0))
        score = gop_to_score(gop)
        heard = variant if gop >= 0 else rej_cand
        phone_results.append({
            "arpa": phone.arpa,
            "expected": phone.ipa,
            "heard": inventory.label(heard),
            "gop": round(gop, 2),
            "score": round(score),
            "status": status_for(score),
        })

    # Word timings from forced alignment of the best accepted variants.
    flat = [t for toks in best_variant for t in toks]
    spans = _viterbi_align(sub_lp.numpy(), [remap[t] for t in flat], blank)
    phone_spans = []
    if spans:
        k = 0
        for toks in best_variant:
            first, last = spans[k][0], spans[k + len(toks) - 1][1]
            phone_spans.append((first, last))
            k += len(toks)

    results, k = [], 0
    for word in words:
        n = len(word.phones)
        word_phones = phone_results[k:k + n]
        entry = {
            "word": word.text,
            "score": round(sum(p["score"] for p in word_phones) / n),
            "phones": word_phones,
        }
        entry["status"] = status_for(entry["score"])
        if phone_spans:
            entry["start"] = round(phone_spans[k][0] * FRAME_SECONDS, 2)
            entry["end"] = round((phone_spans[k + n - 1][1] + 1) * FRAME_SECONDS, 2)
        results.append(entry)
        k += n

    overall = sum(p["score"] for p in phone_results) / len(phone_results)
    return {
        "score": round(overall),
        "words": results,
        "heard": greedy_decode(log_probs, inventory),
    }


# --------------------------------------------------------------------------
# Model wrapper
# --------------------------------------------------------------------------

class PronunciationScorer:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        from g2p_en import G2p
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # The vocab is read directly: the model's own tokenizer class would
        # require the espeak/phonemizer system dependency, which we don't need.
        with open(hf_hub_download(model_id, "vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        self.inventory = PhoneInventory(vocab)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id).to(self.device).eval()
        self.g2p = G2p()

    def expected_words(self, text: str) -> list:
        words = []
        for token in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text):
            arpa = [p for p in self.g2p(token) if p[:1].isalpha()]
            phones = self.inventory.phones(arpa)
            # Accept the dictionary's other pronunciations of the word when they
            # line up phone for phone ("and": /ənd/ or /ænd/).
            for alt in self.g2p.cmu.get(token.lower(), []):
                alt_phones = self.inventory.phones(alt)
                if len(alt_phones) != len(phones):
                    continue
                for phone, alt_phone in zip(phones, alt_phones):
                    for variant in alt_phone.accepted:
                        if variant not in phone.accepted:
                            phone.accepted.append(variant)
            if phones:
                words.append(Word(text=token, phones=phones))
        return words

    @torch.inference_mode()
    def emissions(self, audio: np.ndarray) -> torch.Tensor:
        inputs = self.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        logits = self.model(inputs.input_values.to(self.device)).logits[0]
        return torch.log_softmax(logits.float(), dim=-1).cpu()

    def score(self, audio: np.ndarray, text: str) -> dict:
        """audio: mono float32 waveform at 16 kHz."""
        words = self.expected_words(text)
        result = score_emissions(self.emissions(audio), words, self.inventory)
        result["text"] = text
        return result


def load_wav(path: str) -> np.ndarray:
    """Read a 16 kHz mono WAV file as float32 in [-1, 1]."""
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {rate} Hz")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    return data.astype(np.float32)
