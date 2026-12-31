"""Re-create the support illustration from the supplied synthetic pair."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

import tiles


def plot(path):
    dark, teal, amber, fog = "#102f46", "#107675", "#faab49", "#e7f2ef"
    a, b = tiles.inputs()[:2]
    h, w = 112, 168
    changed = (tiles.resized(a, (h, w)) != tiles.resized(b, (h, w))).any(2)
    src = (a != b).any(2)
    mask = Image.fromarray(src).resize((w, h), Image.Resampling.NEAREST)
    y, x = np.where(mask)
    count = changed.reshape(4, 28, 6, 28).sum((1, 3))
    assert src.sum() == 49 and count.sum() == 107 and count[2, 2] == 1
    assert np.asarray(mask)[y.min():y.max()+1, x.min():x.max()+1].all()

    with mpl.rc_context({"text.color": dark, "xtick.color": dark, "ytick.color": dark,
                          "axes.titlecolor": dark, "font.size": 10}):
        fig = plt.figure(figsize=(10.5, 3.4), facecolor="white")
        for mid, title, caption in (
            (.179, "A   Source edit", "49 RGB pixels in a 101 × 161 raster"),
            (.5, "B   Paired output", "107 changed pixels   /   112 × 168"),
            (.82, "C   Counts by group", "28 × 28 cells   /   four affected groups"),
        ):
            fig.text(mid, .9, title, ha="center", weight="bold", fontsize=13)
            fig.text(mid, .815, caption, ha="center", fontsize=10)
        left = fig.add_axes((.034, .16, .29, .60))
        left.imshow(b, extent=(0, 161, 101, 0), interpolation="nearest")
        t, l, bottom, right = tiles.BOX
        left.add_patch(Rectangle((l, t), right-l, bottom-t, fill=False, ec="white", lw=1.2))
        left.annotate("7 × 7", (right + 1, t + 2), xytext=(86, 24),
                      arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1),
                      color="white", weight="bold", size=12)
        left.axis("off")

        center = fig.add_axes((.385, .16, .23, .6))
        center.imshow(changed, cmap=ListedColormap([fog, teal]), extent=(0, w, h, 0),
                      interpolation="nearest")
        center.set(xlim=(43, 61), ylim=(61, 43), xticks=[56], yticks=[56])
        center.tick_params(length=0, pad=2, labelsize=9)
        center.add_patch(Rectangle((x.min(), y.min()), np.ptp(x)+1, np.ptp(y)+1,
                                   fc="none", ec=amber, lw=2))
        center.axhline(56, color=dark, lw=1.2)
        center.axvline(56, color=dark, lw=1.2)
        center.add_patch(Rectangle((56,56), 1, 1, fc=amber, ec=dark, lw=1))

        right = fig.add_axes((.675, .16, .29, .60))
        for (r, c), n in np.ndenumerate(count):
            face = fog if not n else amber if n == 1 else teal
            right.add_patch(Rectangle((c, r), 1, 1, fc=face, ec="white", lw=1.4))
            if n:
                right.text(c+.5, r+.5, str(n), color=dark if n==1 else "white",
                           ha="center", va="center", weight="bold", size=14)
        right.set(xlim=(0,6), ylim=(4,0), aspect="equal")
        right.axis("off")
        for spine in center.spines.values():
            spine.set_visible(False)
        fig.text(.179, .036, "Rows 43–49, columns 46–52", ha="center", fontsize=9.5)
        fig.text(.5, .036, "Orange outline shows the nearest mask", ha="center", fontsize=9.5)
        fig.text(.82, .036, "One pixel reaches a fourth group", ha="center", fontsize=9.5)
        fig.savefig(path, dpi=135)
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).with_name("map.png"))
