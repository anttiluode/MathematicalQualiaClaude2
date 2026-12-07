"""Fix the word groups for steer_transfer.py BEFORE any steering is run (made in the cloud, pushed).
static   = concrete nouns (WordNet noun.artifact/animal/food/plant/body/object/substance)
changing = verbs (any verb.* supersense)
Dominant supersense >= 60% of SemCor-weighted senses (as in supersense.py); words single-token in all
three models; each changing word paired with the closest-frequency static word (Zipf, wordfreq),
without replacement, |dZipf| <= 0.25. 20 further words (10 + 10) are kept apart for choosing the
steering strength only."""
import json
import numpy as np
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency
from fingerprints import word_ids
from supersense import supersense, CONCRETE

tags = ["Qwen3-1.7B", "SmolLM2-1.7B", "OLMo-2-1B"]
ids = {t: word_ids("runs", t) for t in tags}
shared = sorted(set.intersection(*[set(v) for v in ids.values()]))
stat, chg = [], []
for w in shared:
    if len(w) < 3:
        continue
    ss, share = supersense(w, wn)
    if not ss or share < 0.6:
        continue
    z = zipf_frequency(w, "en")
    if z <= 0:
        continue
    if ss in CONCRETE:
        stat.append((w, z))
    elif ss.startswith("verb."):
        chg.append((w, z))
rng = np.random.default_rng(0)
rng.shuffle(stat)
rng.shuffle(chg)
calib = {"static": [w for w, _ in stat[:10]], "changing": [w for w, _ in chg[:10]]}
stat, chg = stat[10:], chg[10:]
pairs, used = [], set()
for w, z in sorted(chg, key=lambda x: -x[1]):
    best = min((s for s in stat if s[0] not in used), key=lambda s: abs(s[1] - z), default=None)
    if best and abs(best[1] - z) <= 0.25:
        pairs.append({"changing": w, "static": best[0], "zipf_changing": round(z, 2), "zipf_static": round(best[1], 2)})
        used.add(best[0])
    if len(pairs) >= 120:
        break
json.dump({"pairs": pairs, "calibration": calib}, open("runs/steer_groups.json", "w"), indent=1)
print(len(pairs), "frequency-matched pairs;", "calibration", calib)
print("examples:", [(p["static"], p["changing"]) for p in pairs[:12]])
