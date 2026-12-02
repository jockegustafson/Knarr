"""knarr AUDIO WORDS [--model knarr|knarr_v2|knarr_e|f4n2] [--channel N] [--no-gate] [--context] [--relative] [--device cuda|cpu] [-o out.tsv]

WORDS: a Praat TextGrid (the first interval tier, or --tier NAME; empty intervals skipped) or a TSV/CSV: with a header naming the columns
start, end and optionally word (any order, so this tool's own output works), or without a header: start, end[, word]. Writes TSV: word, start, end, score, status, n_support.
--context adds a column `context`: how likely creak is on the word from what leads into it alone (knarr.context; needs pyreaper).
--relative adds `rel_z` and `rel_pct`: the word's score relative to this speaker's other words (see relative_scores; give one speaker's
words per call, e.g. one channel, and at least 100 of them)."""
import argparse
import csv
import sys


def read_words(path, tier=None):
    if str(path).lower().endswith(".textgrid"):
        import re
        txt = open(path, encoding="utf-8", errors="replace").read()
        tiers = re.split(r'item \[\d+\]:', txt)[1:]
        for t in tiers:
            name = re.search(r'name = "(.*?)"', t).group(1)
            if 'IntervalTier' not in t or (tier and name != tier): continue
            iv = re.findall(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "(.*?)"', t, re.S)
            return [(w.strip(), float(a), float(b)) for a, b, w in iv if w.strip()]
        sys.exit(f"no interval tier {tier or ''} in {path}")
    rows = [r for r in csv.reader(open(path, encoding="utf-8"), delimiter="\t" if str(path).endswith(".tsv") else ",") if r]
    head = [c.strip().lower() for c in rows[0]] if rows else []
    if "start" in head and "end" in head:                 # a header names the columns (any order; "word" or "label" optional)
        i, j = head.index("start"), head.index("end"); k = head.index("word") if "word" in head else head.index("label") if "label" in head else None
        return [(r[k] if k is not None else None, float(r[i]), float(r[j])) for r in rows[1:]]
    out = []
    for r in rows:                                        # no header: start, end[, word]
        try: out.append((r[2] if len(r) >= 3 else None, float(r[0]), float(r[1])))
        except ValueError: continue
    return out


def relative_scores(scores, min_words=100):
    """Speaker-relative readout: the logit of each word's score as a z-score among all scored words of the call, and its percentile there.
    The score is absolute (is this word creaky?); habitual creakers score high on most words, so it cannot say which of their words are
    creakier than usual. On the lab's Round 8 labels (11 speakers, 2,939 words rated -1/0/+1/+2 relative to the speaker's habit) pooled
    "more than usual" AUC rises from 0.758 (score) to 0.783 (rel_z; 0.782 with the speaker statistics from only 100 of their words) and
    0.777 (rel_pct); within one speaker the order is unchanged. None when fewer than min_words words were scored."""
    import numpy as np
    v = np.array([np.nan if s is None else s for s in scores], float); ok = np.isfinite(v)
    if ok.sum() < min_words: return None
    p = np.clip(v, 1e-6, 1 - 1e-6); lg = np.log(p / (1 - p)); mu, sd = lg[ok].mean(), lg[ok].std() + 1e-9; ref = np.sort(lg[ok])
    return [(float((x - mu) / sd), float(np.searchsorted(ref, x, side="right") / len(ref))) if o else (None, None) for x, o in zip(lg, ok)]


def main():
    ap = argparse.ArgumentParser(description="Knarr / F4N2 creak word detector"); ap.add_argument("audio"); ap.add_argument("words")
    ap.add_argument("--channel", type=int); ap.add_argument("--tier"); ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--device"); ap.add_argument("-o", "--out"); ap.add_argument("--model", default="knarr", choices=["f4n2", "knarr", "knarr_v2", "knarr_e"])
    ap.add_argument("--context", action="store_true", help="add the context model's creak expectation per word (needs pyreaper)")
    ap.add_argument("--relative", action="store_true", help="add rel_z / rel_pct: the score relative to the other words of this call (one speaker, >= 100 words)")
    a = ap.parse_args()
    from . import CreakDetector
    det = CreakDetector(device=a.device, gate=False if a.no_gate else None, model=a.model); res = det.score_file(a.audio, read_words(a.words, a.tier), channel=a.channel)
    ctx = None
    if a.context:
        from .context import context_scores
        ctx = context_scores(a.audio, [(r["label"], r["start"], r["end"]) for r in res], channel=a.channel)
    rel = relative_scores([r["score"] for r in res]) if a.relative else None
    if a.relative and rel is None:
        print(f"knarr: --relative needs >= 100 scored words, got {sum(r['score'] is not None for r in res)}; rel_z / rel_pct left empty", file=sys.stderr)
    f = open(a.out, "w", newline="") if a.out else sys.stdout; w = csv.writer(f, delimiter="\t")
    w.writerow(["word", "start", "end", "score", "status", "n_support"] + (["context"] if ctx is not None else []) + (["rel_z", "rel_pct"] if a.relative else []))
    for k, r in enumerate(res):
        w.writerow([r["label"] or "", f'{r["start"]:.3f}', f'{r["end"]:.3f}', "" if r["score"] is None else f'{r["score"]:.4f}', r["status"], r["n_support"]]
                   + ([f"{ctx[k]:.4f}"] if ctx is not None else [])
                   + ([f"{rel[k][0]:.3f}" if rel and rel[k][0] is not None else "", f"{rel[k][1]:.3f}" if rel and rel[k][1] is not None else ""] if a.relative else []))


if __name__ == "__main__":
    main()
