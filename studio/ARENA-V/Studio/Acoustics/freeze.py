"""Exploratory readout intervention after observing the main panel. No download."""
from replay import (HERE, N, PROMPTS, Path, argparse, assets, csv, features, json, load, models,
                    np, require, sha, source)


def collect(model, processor, tokenizer, measured):
    import torch
    import torch.nn.functional as F
    text = F.normalize(model.get_text_features(**tokenizer(list(PROMPTS),padding=True,
                                                           return_tensors="pt")).double(),dim=-1)
    d = (text[1::2]-text[0::2]).mean(0)
    layer = model.audio_projection
    records = []
    for i in range(N):
        _,_,_,clips = source(i)
        endpoints = []
        errors = []
        for j,k in enumerate("AB"):
            h = model.audio_model(**features(processor,clips[k])).pooler_output[0]
            z = layer.linear1(h)
            # Same-endpoint sham must reproduce both the untouched layer and main panel.
            v = layer.linear2((z>0)*z)
            torch.testing.assert_close(v,layer(h),atol=0.,rtol=0.)
            current = (text @ F.normalize(v.double(),dim=0)).reshape(3,2).numpy()
            np.testing.assert_allclose(current,measured[i,j],atol=2e-6,rtol=0.)
            errors.append(float(np.max(abs(current-measured[i,j]))))
            endpoints.append((h,z))
        (ha,za),(hb,zb) = endpoints
        mask_a, mask_b = za>0, zb>0
        p = layer.linear2.weight.double() @ (mask_a*(layer.linear1.weight.double() @ (hb-ha).double()))

        def margin(hidden):
            v = layer.linear2(hidden).double()
            require(v.norm()>0 and torch.isfinite(v).all(), "Degenerate readout")
            return float(d @ F.normalize(v,dim=0))

        # Signed continuation allows negatives. The second intervention removes only openings.
        records.append(dict(source=i, p_squared=float(p @ p), held=margin(mask_a*zb),
                            no_open=margin(mask_a*zb.relu()), opened=int((~mask_a & mask_b).sum()),
                            closed=int((mask_a & ~mask_b).sum()), endpoint_error=max(errors)))
    return records


def run(cache, evidence, output):
    require(not output.exists(), "Use a fresh output directory")
    scores, head, _ = load(evidence)
    assets(cache)
    rows = collect(*models(cache),scores)
    for i,row in enumerate(rows):
        require(row["opened"]+row["closed"] == head["switches"][i], "Switch count disagrees")
        a = (scores[i,0,:,1]-scores[i,0,:,0]).mean()
        r = head["rA"][i]
        length = np.sqrt(r**2 + 2*head["v_dot_tangent"][i] + row["p_squared"])
        pred = (a*r + head["d_dot_tangent"][i])/length
        np.testing.assert_allclose(pred, row["held"], atol=2e-6, rtol=0.)
    output.mkdir(parents=True)
    with (output/"Gates.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info = {"status":"exploratory follow-up", "primary_run":sha(evidence/"Run.json"),
            "freeze.py":sha(HERE/"freeze.py"), "Gates.csv":sha(output/"Gates.csv")}
    (output/"Followup.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Validated",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True, help="Primary replay directory")
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    run(opt.cache,opt.evidence,opt.output)
