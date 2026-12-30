# Scaling laws on GoL data

Study of how GoL next-step / rollout performance scales with **model size**,
**dataset size**, and **compute** — i.e. fitting power laws of the form
`L(N) ≈ A·N^(-α) + L_∞`, `L(D) ≈ B·D^(-β) + L_∞`, and the compute-optimal
trade-off between N and D.

## Starting points from existing work

| Model | arch | d_model | heads | layers | params | val_loss | notes |
|-------|------|---------|-------|--------|--------|----------|-------|
| V8  | CNNTransformerV4 | 64  | 4 | 4 | 291,888   | 0.20064 | warm-started from V7 |
| V10 | CNNTransformerV4 | 128 | 8 | 6 | 1,504,240 | 0.19852 | trained from scratch |

- Same class (`CNNTransformerV4` in `nn/models.py`), different constructor args —
  a natural family to sweep `d_model` / `layers` over.
- V9 (5× more high-density data) was *worse* on tail errors → data **mix**,
  not just data **amount**, matters; keep the distribution fixed when sweeping D.
- val_loss includes label smoothing (ε=0.1), so it has a nonzero floor; prefer an
  unsmoothed metric (raw BCE, per-cell error rate, per-grid exact-match) for fits.
- GoL is deterministic and data is unlimited (`nn/data_gen.py`) — we can generate
  fresh data for every run and cleanly separate the data-limited and model-limited regimes.

## Questions

- (fill in)

## Layout

- `data/`    — generated datasets (gitignore large files)
- `results/` — per-run metrics, fitted curves, figures
