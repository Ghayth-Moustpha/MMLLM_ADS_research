"""BLEU-1..4 / ROUGE-L / METEOR for the open-ended justification run (Table 12).

nltk corpus BLEU (no smoothing, single reference), nltk METEOR (needs wordnet),
rouge-score ROUGE-L F-measure. Reported x100 like the thesis.
"""

from __future__ import annotations


def caption_metrics(preds: list[str], refs: list[str]) -> dict:
    import nltk
    from nltk.translate.bleu_score import corpus_bleu
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer

    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    tok = lambda s: s.lower().replace(".", " ").replace(",", " ").split()  # noqa: E731
    P = [tok(p) for p in preds]
    R = [[tok(r)] for r in refs]
    out = {}
    for n in range(1, 5):
        w = tuple([1.0 / n] * n)
        out[f"BLEU-{n}"] = 100 * corpus_bleu(R, P, weights=w)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    out["ROUGE-L"] = 100 * sum(sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)) / len(preds)
    out["METEOR"] = 100 * sum(meteor_score(r, p) for p, r in zip(P, R)) / len(preds)
    return out
