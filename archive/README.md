# archive/

Files kept for the record but **not part of the final pipeline** (tag `v6-final`). Nothing in `src/`, `app/` or
`scripts/` imports them.

| File | Why it is here |
|---|---|
| `RoomGen3D_stub.ipynb` | The original one-cell placeholder `notebooks/RoomGen3D.ipynb` (environment check only); replaced by `RoomGen3D_Final.ipynb` at the repository root. |
| `eval_v6_final.py` | Unfinished post-freeze re-measurement of the v6 panorama (final prompt order + window repair vs v5, and the post-hoc ranking rule on held-out rooms). The run was stopped for low system memory after 24 of 26 panoramas; no metric was computed (`PROGRESS.md`, "Post-freeze re-measurement"). It imports helpers from `scripts/` (`v5_common.py`, `eval_v6_pano.py`), so run it from the repo root with `scripts/` on the path if it is ever resumed. |

Older experiment scripts (v2-v5 evaluations) stay in `scripts/`: they produced the tables in `results/tables/` that
the README and `PAPER_HANDOFF.md` report, so they are the provenance of those numbers.
