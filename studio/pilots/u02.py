"""Atlas u02. Which resolution fits the budget?

--check uses integer arithmetic and the standard library only.
--bench adds a small NumPy CPU measurement, one image at a time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

SIDES = (128, 256, 512)
WIDTH = 32
PATCH = 16
PROMPT = 64
BUDGET = 40_000_000
POOL = 10_880


@dataclass(frozen=True)
class Cost:
    tokens: int
    projections: int
    attention: int
    encoder: int

    @property
    def block(self) -> int:
        return self.projections + self.attention

    @property
    def total(self) -> int:
        return self.block + self.encoder

    def batch(self, budget: int) -> int:
        n = budget // self.total
        if n < 1:
            raise ValueError("The budget cannot accommodate a single image.")
        return n


def costs(side: int, merged: bool = False) -> Cost:
    if side <= 0 or side % PATCH or (merged and (side // PATCH) % 2):
        raise ValueError("The patch grid must tile the image and any 2 by 2 merge.")
    patches = (side // PATCH) ** 2
    n = PROMPT + patches // (4 if merged else 1)
    # Q,K,V,out and two MLP maps of widths d -> 4d -> d.
    linear = 12 * n * WIDTH**2
    pairs = 2 * n * n * WIDTH
    # Flatten and linearly project each RGB patch BEFORE a possible 2 by 2 mean.
    encoder = patches * (PATCH**2 * 3) * WIDTH
    return Cost(n, linear, pairs, encoder)


def check() -> None:
    cross = 6 * WIDTH
    assert cross == 192 and 12 * cross * WIDTH**2 == 2 * cross**2 * WIDTH
    expected = [
        (128, 2621440, 9),
        (320, 10485760, 2),
        (1088, 89128960, 0),
        (80, 1392640, 13),
        (128, 2621440, 4),
        (320, 10485760, 1),
    ]
    print("Forward matrix multiply-accumulates (MACs), one image plus 64 text tokens.")
    print("side merge tokens projections attention encoder total batch@40M")
    for merged in (False, True):
        for side in SIDES:
            c = costs(side, merged)
            tokens, block, batch = expected.pop(0)
            assert c.tokens == tokens and c.block == block
            assert c.encoder == 3 * side**2 * WIDTH
            assert c.attention * cross == c.projections * c.tokens
            try:
                b = c.batch(BUDGET)
                assert b * c.total <= BUDGET < (b + 1) * c.total
            except ValueError:
                assert c.total > BUDGET
                b = 0
            assert b == batch
            print(
                side,
                4 if merged else 1,
                c.tokens,
                c.projections,
                c.attention,
                c.encoder,
                c.total,
                b or "infeasible",
            )
    print("Same 10,880 transformer tokens without merging. Matrix work for the decoder block only.")
    for side, images, total in zip(
        SIDES, (85, 34, 10), (222822400, 356515840, 891289600), strict=True
    ):
        c = costs(side)
        assert images * c.tokens == POOL and images * c.block == total
        assert images * c.projections == 12 * WIDTH**2 * POOL
        print(
            f"{side}: {images} images, {total:,} block MACs, {images * c.encoder:,} encoder MACs."
        )
    assert costs(512).encoder == costs(512, True).encoder
    # At equal total tokens the projection terms cancel, but block costs differ fourfold.
    assert 10 * costs(512).block == 4 * 85 * costs(128).block
    print("Passed. Crossover at 192 tokens. Merging preserves patch projection cost.")
    print("Optional --bench measures one CPU forward pass at a time using NumPy.")


def bench() -> None:
    import os
    import platform
    import statistics
    import time

    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "The optional timing needs NumPy. Use --check for the arithmetic."
        ) from exc

    rng = np.random.default_rng(42)

    def matrix(rows: int, cols: int):
        return rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(rows**-0.5)

    d = WIDTH
    projection = matrix(PATCH * PATCH * 3, d)
    qkv, out, up, down = matrix(d, 3 * d), matrix(d, d), matrix(d, 4 * d), matrix(4 * d, d)
    prompt = matrix(PROMPT, d)

    def forward(patches, merged: bool):
        # Input rows are neighboring 2 by 2 groups packed consecutively.
        x = patches @ projection
        if merged:
            x = x.reshape(-1, 4, d).mean(axis=1)
        x = np.concatenate((prompt, x))
        q, k, v = np.split(x @ qkv, 3, axis=-1)
        scores = (q @ k.T) * np.float32(d**-0.5)
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        x = x + ((scores @ v) @ out)
        return x + np.maximum(x @ up, 0) @ down

    print(
        f"CPU {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}, float32, requested 1 BLAS thread."
    )
    print(
        "Synthetic one-head forward including patch projection, optional merging, dense softmax, residuals and ReLU."
    )
    print(
        "No norms, causal mask, compilation, backpropagation, optimizer or data loading. Batch size 1."
    )
    print("side merge tokens warmup_ms(3 total) median_ms(9 runs) tokens_per_second")
    for side in SIDES:
        patches = matrix((side // PATCH) ** 2, PATCH * PATCH * 3)
        for merged in (False, True):
            n = costs(side, merged).tokens
            durations = []
            for _ in range(12):
                start = time.perf_counter_ns()
                result = forward(patches, merged)
                durations.append(time.perf_counter_ns() - start)
                if result.shape != (n, d) or not np.isfinite(result).all():
                    raise RuntimeError("The toy forward produced invalid outputs.")
            median = statistics.median(durations[3:]) / 1e9
            print(
                side,
                4 if merged else 1,
                n,
                f"{sum(durations[:3]) / 1e6:.3f}",
                f"{median * 1000:.3f}",
                round(n / median),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Widen the image while keeping text length and width fixed."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="verify the shape arithmetic")
    group.add_argument(
        "--bench", action="store_true", help="measure optional NumPy CPU forward throughput"
    )
    args = parser.parse_args()
    if args.check:
        if not __debug__:
            parser.error("Use --check without -O so assertions run.")
        check()
    elif args.bench:
        bench()
    else:
        print(
            "One image at 128, 256 or 512 pixels square. Use 16-pixel RGB patches, width 32 and 64 text tokens."
        )
        print(
            "Count a patch projection and one dense attention block with a 4x MLP. Can 40M MACs fit one image?"
        )
        print(
            "Predict again when each 2 by 2 group of projected patches becomes one token. Then run --check."
        )
