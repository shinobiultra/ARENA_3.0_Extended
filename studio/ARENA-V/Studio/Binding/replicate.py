"""Small paired replication experiment. Prints CSV, writes no files."""
import csv
from itertools import product
import sys
import torch
import glyphs as g


def criterion(logits, y):
    return (logits.logsumexp(-1) - logits.gather(1, y[:, None]).squeeze(1)).mean()


@torch.no_grad()
def evaluate(model, style):
    c = torch.tensor(list(product(range(4), repeat=4))).repeat_interleave(4, dim=0)
    q = torch.arange(4).repeat(256)
    o = torch.arange(4).expand_as(c)
    logits = model(g.render(o, c, style), q)
    truth = g.labels(o, c, q)
    idx = torch.arange(len(q))
    correct = logits.argmax(1) == truth
    target = (c[:, 0] == 0) & (q == 0)
    distractor = (c[:, 0] == 0) & (q != 0)
    assert target.sum() == 64 and distractor.sum() == 192
    margin = logits[idx, truth] - logits.scatter(1, truth[:, None], -torch.inf).amax(1)
    return {
        "familiar_correct_of_768": int(correct[c[:, 0] != 0].sum()),
        "target_correct_of_64": int(correct[target].sum()),
        "other_correct_of_192": int(correct[distractor].sum()),
        "target_min_margin": round(float(margin[target].min()), 5),
    }


def main():
    torch.set_num_threads(1)
    writer = None
    for i in range(6):
        seed = 9 + i
        stream = 10000 + 1000*i
        for style in ["swatch", "ink"]:
            model, _ = g.fit(style, seed, loss_fn=criterion, stream=stream)
            row = dict(seed=seed, stream=stream, style=style, **evaluate(model, style))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
