"""Build BDD-X-MCQ + frame cache + retrieval neighbours.

  python -m mmllm_ads.experiments.bddx.prepare [--workers 8] [--limit N]

Writes .data/processed/bddx/{train,test}.jsonl and caches per clip:
  sensor-guided 4 frames (s0..s3), uniform 4 frames (u0..u3),
  open-ended: top-2 sensor-score frames among 16 uniform (o0..o1, chronological) and the
  single top-1 frame (o_top) for the 1-frame rows of Table 12; first-frame colour signature.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

from ...common.paths import PROCESSED, RESULTS
from ...common.utils import seed_everything, write_json, write_jsonl
from . import frames as F
from .data import EXPECTED, build_mcq, load_records, split_by_clip

OUT = PROCESSED / "bddx"


def _cache_frames(rec: dict) -> dict:
    d = OUT / "frames" / rec["id"].replace("/", "__")
    paths = {"sensor": [str(d / f"s{i}.jpg") for i in range(4)],
             "uniform": [str(d / f"u{i}.jpg") for i in range(4)],
             "open2": [str(d / f"o{i}.jpg") for i in range(2)],
             "open1": [str(d / "o_top.jpg")]}
    first = d / "f0.jpg"
    try:
        if not all(Path(p).exists() for v in paths.values() for p in v) or not first.exists():
            d.mkdir(parents=True, exist_ok=True)
            n = F.n_frames(rec["video"])
            if n <= 0:
                raise RuntimeError("video has no decodable frames")
            s_idx = F.sensor_indices(rec["car_info"], n, 4)
            u_idx = F.uniform_indices(n, 4)
            u16 = F.uniform_indices(n, 16)
            fs = F.frame_scores(rec["car_info"], n)
            sub = [fs[j] for j in u16]
            o_idx = [u16[i] for i in F.select_by_score(sub, 2, min_gap=1)]  # chronological
            o_top = [u16[i] for i in F.select_by_score(sub, 1)]  # single highest-score frame
            want = s_idx + u_idx + o_idx + o_top + [0]
            assert len(want) == 4 + 4 + 2 + 1 + 1, want
            imgs = F.read_frames(rec["video"], want)
            for img, p in zip(imgs, paths["sensor"] + paths["uniform"] + paths["open2"] + paths["open1"]
                              + [str(first)]):
                img.save(p, quality=95)
            rec["frame_idx"] = {"n": n, "sensor": s_idx, "uniform": u_idx, "open2": o_idx, "open1": o_top}
        from PIL import Image

        from .retrieval import color_signature

        rec["color_sig"] = [round(x, 4) for x in color_signature(Image.open(first))]
        rec["frames"] = paths
    except Exception as e:  # unreadable video: drop the sample, report it
        rec["error"] = repr(e)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group", choices=["clip", "source"], default="clip")
    p.add_argument("--limit", type=int, help="only first N records (smoke test)")
    p.add_argument("--no-retrieval", action="store_true")
    a = p.parse_args()
    seed_everything(a.seed)

    recs = load_records()
    if a.limit:
        recs = recs[: a.limit]
    print(f"[bddx] records: {len(recs)} (thesis: {EXPECTED['total']:,})")
    train, test = split_by_clip(recs, 0.2, a.seed, a.group)
    print(f"[bddx] split: train={len(train)} test={len(test)} "
          f"(thesis: {EXPECTED['train']:,}/{EXPECTED['test']:,})")

    with Pool(a.workers) as pool:
        train = list(pool.imap(_cache_frames, train, chunksize=16))
        test = list(pool.imap(_cache_frames, test, chunksize=16))
    bad = [r for r in train + test if "error" in r]
    if bad:
        print(f"[bddx] WARNING {len(bad)} unreadable clips dropped, e.g. {bad[0]['clip']}: {bad[0]['error']}")
    train = [r for r in train if "error" not in r]
    test = [r for r in test if "error" not in r]

    train = build_mcq(train, train, a.seed)
    test = build_mcq(test, test, a.seed + 1)

    if not a.no_retrieval:
        from .retrieval import SbertRetriever, open_ended_topk_batch

        ret = SbertRetriever(train)
        if test:  # per-query latency of the MCQ retriever (thesis L8836-8838: "less than 10 ms")
            write_json(RESULTS / "bddx" / "retrieval_latency.json", ret.query_latency(test, 3))
        for split in (train, test):
            for r, hits in zip(split, ret.topk_batch(split, 3)):
                r["rag"] = [{"action": train[i]["action"], "justification": train[i]["justification"]}
                            for i in hits]
        # open-ended retriever (colour signature + action words), test only
        for r, hits in zip(test, open_ended_topk_batch(test, train, 3)):
            r["rag_open"] = [{"action": train[i]["action"], "justification": train[i]["justification"]}
                             for i in hits]

    for r in train + test:
        r.pop("car_info", None)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "test.jsonl", test)
    # read by run.py / llava_baseline.py: results from a --limit split get a _limitprepN tag
    write_json(OUT / "prep_meta.json", {"limit": a.limit, "train": len(train), "test": len(test)})
    print(f"[bddx] wrote {OUT}/train.jsonl ({len(train)}) and test.jsonl ({len(test)})")


if __name__ == "__main__":
    main()
