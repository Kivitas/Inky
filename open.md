# Open items

What is still left after the quality pass described in `changes.md`.

## Verification
- **Full test suite not run in one go.** Test files were run individually (some are slow under load). Run `pytest -q` end to end on a quiet machine and fix anything that surfaces.
- **No GPU runs.** Nothing has been run on CUDA, so GPU speedups are unmeasured.
- **Pinned-memory path untested.** `pkm_pin_memory` stages gathers through a pinned buffer on CUDA; it falls back safely without CUDA and has only been exercised on the fallback.

## Performance
- **No Triton/fused kernels.** The chunked GatedDeltaNet prefill and SSM scan are pure PyTorch (2.4–2.7x and ~6.7x faster on CPU). GPU gains are expected to be larger but are not measured.
- **Dense MoE dispatch not benchmarked.** It was judged matmul-bound and left unchanged.
- **Chunked distillation peak memory not measured.** It checkpoints chunks under grad, but memory was never profiled.
- **PKM routing/fetch have no baseline.** CPU timings (~350 ms route, ~330 ms fetch for 1024 tokens, int4, S=512, top-K 8) exist with nothing to compare against.

## Training and quality
- **Nothing is trained.** No corpus, compute budget or training run exists (see `PLAN.md`), so none of the features (reasoning modes, style engine, PKM, JEPA, GRPO) has been shown to improve writing quality. Ablations that show each feature helps are still to be run.

## Known minor issues
- `generate`: if a caller passes `None` explicitly it is treated as "not provided" (by design), so there is no way to force a value of `None` over a style profile.
- `PonderHalting` and the mode tables still live in two places (`REASONING_MODES` in config and the resolved loop count in `modeling.py` / `grpo.py`); keep them in sync if modes change.
