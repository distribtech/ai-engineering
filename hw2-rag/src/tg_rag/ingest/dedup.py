"""Дедуплікація постів по всьому корпусу: точні копії (хеш нормалізованого тексту) і
майже-дублікати (MinHash по 5-словних шинглах + LSH), напр. репост того самого збору з іншою
першою фразою чи доданим «Актуально!». Лишаємо найраніший пост, решту записуємо в таблицю duplicates."""

import hashlib
import re
from collections import defaultdict

import numpy as np

_URL = re.compile(r"https?://\S+")
_NON_WORD = re.compile(r"[^\w\s]+")
NUM_PERM, BANDS = 128, 32  # 32 смуги по 4 рядки: поріг спрацювання ~ (1/32)^(1/4) ≈ 0.42, далі точна перевірка
_MERSENNE = (1 << 61) - 1
_rng = np.random.default_rng(42)
_A = _rng.integers(1, _MERSENNE, NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, _MERSENNE, NUM_PERM, dtype=np.uint64)


def norm_for_hash(text: str) -> str:
    t = _URL.sub(" ", text.lower())
    t = _NON_WORD.sub(" ", t)
    return " ".join(t.split())


def exact_key(text: str) -> str:
    return hashlib.sha1(norm_for_hash(text).encode()).hexdigest()


def shingles(text: str, k: int = 5) -> set[int]:
    w = norm_for_hash(text).split()
    if len(w) < k:
        return {int(hashlib.md5(" ".join(w).encode()).hexdigest()[:15], 16)} if w else set()
    return {int(hashlib.md5(" ".join(w[i:i + k]).encode()).hexdigest()[:15], 16) for i in range(len(w) - k + 1)}


def minhash(sh: set[int]) -> np.ndarray:
    x = np.fromiter(sh, dtype=np.uint64)
    # (a*x + b) mod p по всіх перестановках; переповнення uint64 тут допустиме як хеш-функція
    return ((np.outer(_A, x) + _B[:, None]) % np.uint64(_MERSENNE)).min(axis=1)


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dedup(posts: list, threshold: float, min_words: int = 12):
    """posts: впорядковані за датою (найраніший перший). Повертає (унікальні, дублікати).

    Дублікат — dict: post, kind (exact|near), original (пост, що лишився), similarity."""
    keep, dups = [], []
    seen: dict[str, object] = {}
    buckets: dict[tuple, list[int]] = defaultdict(list)
    kept_sh: list[set[int]] = []
    rows = NUM_PERM // BANDS
    for p in posts:
        if not norm_for_hash(p.text):
            keep.append(p)  # пост без тексту (лише фото/відео) дублікатом не вважаємо; chunk його відкине
            kept_sh.append(set())
            continue
        key = exact_key(p.text)
        if key in seen:
            dups.append({"post": p, "kind": "exact", "original": seen[key], "similarity": 1.0})
            continue
        sh = shingles(p.text)
        near = None
        if len(norm_for_hash(p.text).split()) >= min_words:
            sig = minhash(sh)
            bands = [(b, sig[b * rows:(b + 1) * rows].tobytes()) for b in range(BANDS)]
            cand = {i for band in bands for i in buckets.get(band, [])}
            best = max(((jaccard(sh, kept_sh[i]), i) for i in cand), default=(0.0, -1))
            if best[0] >= threshold:
                near = best
            else:
                for band in bands:
                    buckets[band].append(len(keep))
        seen[key] = p
        if near:
            dups.append({"post": p, "kind": "near", "original": keep[near[1]], "similarity": round(near[0], 3)})
            continue
        keep.append(p)
        kept_sh.append(sh)  # короткі пости в LSH не кладемо: на них Jaccard нестабільний
    return keep, dups
