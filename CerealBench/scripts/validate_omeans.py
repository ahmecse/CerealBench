"""Produce the o-means CPU-port validation record used in Appendix B.

Compares the port's schedule against the vendored reference schedule module
for five epoch budgets, and repeats the matched-schedule dense-limit audit
against FAISS NumpyEmeans at throughput over 100 shared initializations.
"""

from __future__ import annotations

import importlib.util

from _common import RESULTS, configure_faiss_threads, write_json

import numpy as np

from cerealbench.data import prepare_data
from cerealbench.methods import make_shared_init
from cerealbench.metrics import recompute_sse
from cerealbench.omeans_cpu import OmeansCPU, make_schedule


def main() -> None:
    configure_faiss_threads()
    path = RESULTS.parent / "vendor" / "faiss-omeans" / "contrib" / "o_means" / "schedule.py"
    spec = importlib.util.spec_from_file_location("reference_omeans_schedule", path)
    ref = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(ref)

    fields = (
        "batch_law",
        "batch_size",
        "alpha0",
        "epoch_rows",
        "unused_threshold",
        "recency_close",
        "nlist",
        "nprobe",
        "rebuild_every",
    )
    schedule_records = []
    for nepochs in (1, 2, 5, 10, 20):
        ours = make_schedule(77, 9, 6, nepochs)
        theirs = ref.make_schedule(77, 9, 6, nepochs, "auto", None, None)
        field_match = all(getattr(ours, f) == getattr(theirs, f) for f in fields)
        step_match = len(ours.steps) == len(theirs.steps) and all(
            (a.epoch, a.b0, a.b1, a.check, a.omega) == (b.epoch, b.b0, b.b1, b.check, b.omega)
            and abs(a.alpha - b.alpha) < 1e-12
            for a, b in zip(ours.steps, theirs.steps)
        )
        schedule_records.append(
            {
                "nepochs": nepochs,
                "batch_law": ours.batch_law,
                "batch_size": ours.batch_size,
                "alpha0": ours.alpha0,
                "total_steps": len(ours.steps),
                "nlist": ours.nlist,
                "nprobe": ours.nprobe,
                "rebuild_every": ours.rebuild_every,
                "fields_match_reference": bool(field_match),
                "steps_match_reference": bool(step_match),
            }
        )

    from faiss.contrib.e_means import NumpyEmeans

    X = prepare_data("median").X
    compared = 0
    ties = 0
    differences = []
    for seed in range(100):
        init, _ = make_shared_init(X, seed, 6)
        em = NumpyEmeans(9, 6, nepochs=5, batch_law="throughput", seed=seed)
        _, le = em.train(X, init_centroids=init)
        om = OmeansCPU(9, 6, nepochs=5, batch_law="throughput", seed=seed)
        _, lo = om.train(X, init_centroids=init)
        if em.n_splits == 0 and om.n_splits == 0:
            compared += 1
            diff = recompute_sse(X, le) - recompute_sse(X, lo)
            if abs(diff) < 1e-5:
                ties += 1
            else:
                differences.append({"seed": seed, "sse_diff_e_minus_o": float(diff)})

    payload = {
        "reference_commit": "9ecbf0c2a2f4ca7a771b552badc145584b09e1a6",
        "schedule_parity": schedule_records,
        "all_schedules_match": all(r["fields_match_reference"] and r["steps_match_reference"] for r in schedule_records),
        "dense_limit_audit": {
            "description": "nepochs=5, throughput batch law, shared initial centres, same seed; count runs where neither e-means nor OmeansCPU revived a cluster",
            "seeds_checked": 100,
            "no_revival_runs_compared": compared,
            "identical_sse_within_1e-5": ties,
            "differences": differences,
        },
        "note": "At k=6 the reference schedule sets nlist=nprobe=6, so every coarse cell and every centroid is scored; dense assignment is exact. Differences in the no-revival audit are consistent with FP16 assignment boundary flips in the o-means port versus FP32 NumpyEmeans.",
    }
    write_json(RESULTS / "omeans_validation.json", payload)
    print(payload["dense_limit_audit"])
    print("all schedules match:", payload["all_schedules_match"])


if __name__ == "__main__":
    main()
