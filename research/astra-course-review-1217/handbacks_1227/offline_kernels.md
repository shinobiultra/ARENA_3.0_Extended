# Offline GPU kernels: five lessons with USE_HUB_KERNELS=0, 27 Dec

Without cached GPU kernels, `device_map=` loads and `.train()` raise offline; `USE_HUB_KERNELS=0` fixes that.

| Lesson | Run | Peak MiB | Differences | Key |
|---|---|---|---|---|
| 1.6 | 101 s | 6,584 | CPU rounding, random demo | matches |
| 9.7 | 280 s | 14,752 | two probe accuracies (0.18→0.15, 0.50→0.48; cause unchecked), timing | matches |
| 10.3 | missing | | | |
| 15.2 | 565 s | 4,676 | none | matches |
| 15.3 | 120 s | 780 | none | matches |

All four runs also print a newer quiz hint.

10.3: proven only on a tiny random Qwen3.5; its notebook needs an unapproved 9.3 GB download. 9.4: ran, per Codex. 15.1: untested by me.

GELU kernel on/off: logits within 4e-5. Rotary/FLA never compared.

Change: add `os.environ.setdefault("USE_HUB_KERNELS", "0")` (with `import os`) to `infrastructure/extension/ipykernel_pipe_fix/kernel_config/etc/ipython/ipython_kernel_config.py`.
Patch (adds README notes): `/home/bitwise/.cache/arena-lessons/scratch/offline/use_hub_kernels_0.patch`

Deleted before your correction: everything in `scratch/offline/logits/` (22 `.pt` files, `tiny_qwen35/`).
