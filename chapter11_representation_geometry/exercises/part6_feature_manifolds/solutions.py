# %%


import gc
import itertools
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float, Int
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter11_representation_geometry"
section = "part6_feature_manifolds"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part6_feature_manifolds.tests as tests
import part6_feature_manifolds.utils as utils

MAIN = __name__ == "__main__"
DAYS, MONTHS = utils.DAYS, utils.MONTHS

# %%

def cyclic_coordinates(indices: Tensor, period: int) -> Float[Tensor, "n 2"]:
    """Points on the unit circle at angles 2*pi*index/period, in float64."""
    angles = 2 * math.pi * t.as_tensor(indices, dtype=t.float64) / period
    return t.stack([angles.cos(), angles.sin()], dim=-1)


if MAIN:
    tests.test_cyclic_coordinates(cyclic_coordinates)

# %%

day_ids = t.arange(7)
plane_6d = t.linalg.qr(t.randn(6, 2, generator=t.Generator().manual_seed(0), dtype=t.float64)).Q.T  # (2, 6), orthonormal rows
calendar = cyclic_coordinates(day_ids, 7) @ plane_6d  # (7, 6): a ring in a random plane
simplex = t.eye(7, dtype=t.float64)  # (7, 7): seven points, all sqrt(2) apart

# %%

def pca_plane(points: Float[Tensor, "n d"], rank: int = 2) -> tuple[Float[Tensor, "d"], Float[Tensor, "rank d"]]:
    """The mean of the points and their top `rank` principal directions (as rows)."""
    center = points.mean(0)
    _, _, Vh = t.linalg.svd(points - center, full_matrices=False)
    return center, Vh[:rank]


if MAIN:
    tests.test_pca_plane(pca_plane)

# %%

if MAIN:
    calendar_center, calendar_basis = pca_plane(calendar, 2)
    calendar_view = (calendar - calendar_center) @ calendar_basis.T  # (7, 2)

    print("Simplex singular values:", t.linalg.svdvals(simplex - simplex.mean(0)).round(decimals=4).tolist())
    chosen_basis = (cyclic_coordinates(day_ids, 7) * math.sqrt(2 / 7)).T  # (2, 7): orthonormal rows, chosen using the labels
    simplex_view = (simplex - simplex.mean(0)) @ chosen_basis.T  # (7, 2)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    utils.label_points(axes[0], calendar_view, DAYS, "Calendar, top two PCs")
    utils.label_points(axes[1], simplex_view, DAYS, "Simplex, a label-chosen plane")
    plt.show()

# %%

def pairwise_distances(points: Float[Tensor, "n d"]) -> Float[Tensor, "n n"]:
    """Euclidean distance between every pair of rows."""
    return (points[:, None, :] - points[None, :, :]).pow(2).sum(-1).sqrt()


if MAIN:
    tests.test_pairwise_distances(pairwise_distances)

# %%

def distance_stress(full: Float[Tensor, "n n"], view: Float[Tensor, "n n"]) -> float:
    """sqrt(sum_{i<j} (full - view)^2 / sum_{i<j} full^2)."""
    i, j = t.triu_indices(len(full), len(full), offset=1)
    return ((full[i, j] - view[i, j]).pow(2).sum() / full[i, j].pow(2).sum()).sqrt().item()


if MAIN:
    tests.test_distance_stress(distance_stress)

# %%

def cyclic_neighbor_score(distances: Float[Tensor, "n n"], labels: Int[Tensor, "n"], period: int) -> float:
    """Fraction of each point's two nearest other points that are its cyclic neighbours (label -1 or +1 mod period)."""
    hits = []
    for row, label in enumerate(labels.tolist()):
        nearest = [j for j in distances[row].argsort(stable=True).tolist() if j != row][:2]
        wanted = {(label - 1) % period, (label + 1) % period}
        hits += [int(labels[j]) in wanted for j in nearest]
    return sum(hits) / len(hits)


if MAIN:
    tests.test_cyclic_neighbor_score(cyclic_neighbor_score)

# %%

if MAIN:
    toys = {"calendar": (calendar, calendar_view), "simplex": (simplex, simplex_view)}
    rows = []
    for name, (full, view) in toys.items():
        rows.append({
            "toy": name,
            "neighbour score, full space": cyclic_neighbor_score(pairwise_distances(full), day_ids, 7),
            "neighbour score, 2-D view": cyclic_neighbor_score(pairwise_distances(view), day_ids, 7),
            "stress of the view": distance_stress(pairwise_distances(full), pairwise_distances(view)),
        })
    toy_table = pd.DataFrame(rows).set_index("toy").round(3)
    display(toy_table)
    simplex_centered = simplex - simplex.mean(0)
    simplex_energy = (simplex_centered @ chosen_basis.T).pow(2).sum() / simplex_centered.pow(2).sum()
    print(f"Fraction of the simplex's variance inside the chosen plane: {simplex_energy:.3f}")

# %%

if MAIN:
    gpt2 = utils.load_gpt2(device)
    sae = utils.ResidualSAE(layer=7, device=device)
    print(f"SAE at {sae.hook_name}: W_dec {tuple(sae.W_dec.shape)}")

# %%

def decoder_cosine_clusters(W_dec: Float[Tensor, "n_latents d_model"], tau: float, chunk: int = 4096) -> Int[Tensor, "n_latents"]:
    """Connected components of the graph joining latents whose decoder directions have cosine similarity >= tau."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    W = F.normalize(W_dec.float(), dim=-1)
    rows, cols = [], []
    for start in range(0, len(W), chunk):
        i, j = (W[start : start + chunk] @ W.T >= tau).nonzero(as_tuple=True)
        rows.append((i + start).cpu())
        cols.append(j.cpu())
    r, c = t.cat(rows).numpy(), t.cat(cols).numpy()
    adjacency = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(W), len(W)))
    _, labels = connected_components(adjacency, directed=False)
    return t.as_tensor(labels, dtype=t.long)


if MAIN:
    tests.test_decoder_cosine_clusters(decoder_cosine_clusters)

# %%

TAU = 0.6
if MAIN:
    cluster_ids = decoder_cosine_clusters(sae.W_dec, TAU)
    sizes = t.bincount(cluster_ids)
    print(f"{len(sizes)} clusters; sizes: {(sizes == 1).sum().item()} singletons, "
          f"{((sizes >= 2) & (sizes <= 2)).sum().item()} pairs, {((sizes >= 3) & (sizes <= 100)).sum().item()} with 3 to 100 latents, "
          f"largest {sizes.max().item()}")

# %%

if MAIN:
    weekday_cluster = (cluster_ids == utils.address_cluster(gpt2, sae, cluster_ids, DAYS)).nonzero().squeeze(-1)
    print(f"The weekday cluster has {len(weekday_cluster)} latents: {weekday_cluster.tolist()}")

    # Control: the same number of latents, drawn at random from the latents that also fire on the weekday words
    # (so the control isn't trivially silent), excluding the cluster itself
    candidates = utils.latents_active_on(gpt2, sae, DAYS, exclude=weekday_cluster)
    g = t.Generator().manual_seed(0)
    random_cluster = candidates[t.randperm(len(candidates), generator=g)[: len(weekday_cluster)]].sort().values
    print(f"Random control: {len(random_cluster)} latents drawn from {len(candidates)} that also fire on weekday words")

# %%

def sae_acts_for_tokens(model, sae, tokens: Int[Tensor, "batch seq"], latents: Int[Tensor, "k"]) -> Float[Tensor, "batch_seq k"]:
    """Activations of the chosen SAE latents at every token of the batch."""
    latents = latents.to(sae.W_enc.device)
    with t.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=sae.hook_name, stop_at_layer=sae.layer + 1)
        x = cache[sae.hook_name].flatten(0, 1)
        return F.relu((x - sae.b_dec) @ sae.W_enc[:, latents] + sae.b_enc[latents])


if MAIN:
    tests.test_sae_acts_for_tokens(sae_acts_for_tokens, gpt2, sae)

# %%

if MAIN:
    windows = utils.pile_windows(gpt2.tokenizer, 8000)
    corpus = utils.cluster_activations_over_corpus(
        sae_acts_for_tokens, gpt2, sae, windows, {"weekday": weekday_cluster, "random": random_cluster},
        always_keep=utils.word_token_ids(gpt2, DAYS),  # keep every weekday name, even where a cluster is off
    )
    for name, entry in corpus.items():
        on = (entry["acts"] > 0).any(-1)
        print(f"{name} cluster: on at {int(on.sum())} of {windows.numel()} tokens; most common:")
        print("   ", utils.top_tokens(gpt2, entry["tokens"][on], 12))

# %%

def cluster_reconstruction(acts: Float[Tensor, "n k"], sae, cluster: Int[Tensor, "k"]) -> Float[Tensor, "n d_model"]:
    """The SAE reconstruction from the cluster's latents alone (no decoder bias)."""
    return acts @ sae.W_dec[cluster].to(acts.device, acts.dtype)


if MAIN:
    tests.test_cluster_reconstruction(cluster_reconstruction)

# %%

if MAIN:
    weekday = corpus["weekday"]
    weekday_rec = cluster_reconstruction(weekday["acts"].double(), sae, weekday_cluster.cpu())
    weekday_labels = utils.token_labels(gpt2, weekday["tokens"], DAYS)
    weekday_centroids = utils.class_centroids(weekday_rec, weekday_labels, 7)
    print("Weekday tokens per day:", t.bincount(weekday_labels[weekday_labels >= 0], minlength=7).tolist())

    weekday_score = cyclic_neighbor_score(pairwise_distances(weekday_centroids), day_ids, 7)
    # Shuffled-label control: every one of the 7! = 5040 orders of the days
    orders = [t.tensor(order) for order in itertools.permutations(range(7))]
    weekday_null = t.tensor([cyclic_neighbor_score(pairwise_distances(weekday_centroids), order, 7) for order in orders])
    print(f"Weekday cluster, full-space neighbour score: {weekday_score:.3f}")
    print(f"Shuffled day orders: mean {weekday_null.mean():.3f}; {(weekday_null >= weekday_score).float().mean():.4f} "
          f"of the 5040 orders score at least as high")

# %%

def separability_score(points: Float[Tensor, "n 2"], n_angles: int = 36, bins: int = 12) -> float:
    """Minimum over rotations of the binned mutual information between the two coordinates (nats)."""
    points = points.double() - points.double().mean(0)
    scores = []
    for k in range(n_angles):
        angle = math.pi / 2 * k / n_angles
        rotation = t.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=t.float64)
        rotated = (points @ rotation).float()
        joint = t.histogramdd(rotated, bins=bins)[0]
        p = joint / joint.sum()
        px, py = p.sum(1, keepdim=True), p.sum(0, keepdim=True)
        nonzero = p > 0
        scores.append((p[nonzero] * (p[nonzero] / (px * py)[nonzero]).log()).sum().item())
    return min(scores)


if MAIN:
    tests.test_separability_score(separability_score)

# %%

if MAIN:
    random_entry = corpus["random"]
    random_rec = cluster_reconstruction(random_entry["acts"].double(), sae, random_cluster.cpu())
    random_labels = utils.token_labels(gpt2, random_entry["tokens"], DAYS)
    random_centroids = utils.class_centroids(random_rec, random_labels, 7)
    random_score = cyclic_neighbor_score(pairwise_distances(random_centroids), day_ids, 7)

    views = {}
    for name, rec, labels, centroids, score in [
        ("weekday cluster", weekday_rec, weekday_labels, weekday_centroids, weekday_score),
        ("random cluster, same size", random_rec, random_labels, random_centroids, random_score),
    ]:
        center, plane = pca_plane(centroids, 2)
        on_day = labels >= 0
        token_view = (rec[on_day] - center) @ plane.T
        centroid_view = (centroids - center) @ plane.T
        views[name] = {
            "tokens": token_view, "labels": labels[on_day], "centroids": centroid_view, "score": score,
            "separability": separability_score(token_view),
            "stress": distance_stress(pairwise_distances(centroids), pairwise_distances(centroid_view)),
            "n_tokens": int(on_day.sum()),
        }
        print(f"{name}: neighbour score {score:.3f}, separability {views[name]['separability']:.3f} nats, "
              f"stress of the centroid plane {views[name]['stress']:.3f}, {views[name]['n_tokens']} weekday tokens")
    utils.plot_cluster_rings(views, DAYS)

# %%

if MAIN:
    del gpt2, sae
    gc.collect()
    t.cuda.empty_cache()

    cities, people = utils.load_cities(), utils.load_people()
    display(cities.sample(5, random_state=0))
    display(people.sample(5, random_state=0))

# %%

if MAIN:
    tokenizer, mistral = utils.load_mistral()
    N_LAYERS = mistral.config.num_hidden_layers
    print(f"Mistral 7B: {N_LAYERS} layers, d_model = {mistral.config.hidden_size}")

# %%

def collect_last_token_resid(model, tokenizer, prompts: list[str], batch_size: int = 64) -> Float[Tensor, "n layers d_model"]:
    """The residual stream at each prompt's last token, at every layer (embeddings first)."""
    out = []
    with t.inference_mode():
        for start in range(0, len(prompts), batch_size):
            encoded = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True).to(model.device)
            hidden = model(**encoded, output_hidden_states=True).hidden_states
            out.append(t.stack([h[:, -1] for h in hidden], dim=1).float().cpu())
    return t.cat(out)


if MAIN:
    tests.test_collect_last_token_resid(collect_last_token_resid, mistral, tokenizer)

# %%

if MAIN:
    city_acts = collect_last_token_resid(mistral, tokenizer, cities["name"].tolist())
    people_acts = collect_last_token_resid(mistral, tokenizer, people["name"].tolist())
    print("cities:", tuple(city_acts.shape), " people:", tuple(people_acts.shape))

# %%

def ridge_probe(X: Float[Tensor, "n d"], Y: Tensor, lam: float) -> tuple[Tensor, Tensor]:
    """Ridge regression with an unpenalised intercept: returns (w, b) with Y ~ X @ w + b."""
    x_mean, y_mean = X.mean(0), Y.mean(0)
    Xc, Yc = X - x_mean, Y - y_mean
    n, d = Xc.shape
    if n < d:
        w = Xc.T @ t.linalg.solve(Xc @ Xc.T + lam * t.eye(n, dtype=X.dtype, device=X.device), Yc)
    else:
        w = t.linalg.solve(Xc.T @ Xc + lam * t.eye(d, dtype=X.dtype, device=X.device), Xc.T @ Yc)
    return w, y_mean - x_mean @ w


def r2_score(pred: Tensor, Y: Tensor) -> Tensor:
    """Coefficient of determination per column."""
    return 1 - (pred - Y).pow(2).sum(0) / (Y - Y.mean(0)).pow(2).sum(0)


if MAIN:
    tests.test_ridge_probe(ridge_probe)
    tests.test_r2_score(r2_score)

# %%

SWEEP_LAYERS = [0, 6, 12, 18, 24, 30, 32]
if MAIN:
    coords = t.tensor(cities[["latitude", "longitude"]].to_numpy(), dtype=t.float64)
    death_year = t.tensor(people[["death_year"]].to_numpy(), dtype=t.float64)
    city_folds = utils.group_folds(cities["country"].tolist(), 4, seed=0)
    people_folds = utils.group_folds(list(range(len(people))), 4, seed=0)
    # Fold 0 of these same countries chooses the penalty at layer 16.
    LAM = utils.choose_lambda(ridge_probe, r2_score, city_acts[:, 16], coords, cities["country"].tolist())
    print(f"lambda = {LAM:g}")

    def sweep(acts, targets, folds, shuffle_seed=None):
        return t.stack([r2_score(utils.cross_val_predict(ridge_probe, acts[:, L], targets, folds, LAM, shuffle_seed), targets)
                        for L in SWEEP_LAYERS])

    r2_city, r2_city_shuffled = sweep(city_acts, coords, city_folds), sweep(city_acts, coords, city_folds, shuffle_seed=0)
    r2_year, r2_year_shuffled = sweep(people_acts, death_year, people_folds), sweep(people_acts, death_year, people_folds, shuffle_seed=0)
    random_city = utils.random_token_features(tokenizer, cities["name"].tolist())
    random_people = utils.random_token_features(tokenizer, people["name"].tolist())
    r2_city_random = r2_score(utils.cross_val_predict(ridge_probe, random_city, coords, city_folds, LAM), coords)
    r2_year_random = r2_score(utils.cross_val_predict(ridge_probe, random_people, death_year, people_folds, LAM), death_year)

    BEST = SWEEP_LAYERS[int(r2_city.mean(1).argmax())]  # selected on the same four folds we plot below
    r2_city_mlp = r2_score(utils.mlp_cross_val_predict(city_acts[:, BEST], coords, city_folds), coords)
    r2_year_mlp = r2_score(utils.mlp_cross_val_predict(people_acts[:, BEST], death_year, people_folds), death_year)

    sweep_table = pd.DataFrame({
        "latitude": r2_city[:, 0], "longitude": r2_city[:, 1], "death year": r2_year[:, 0],
        "latitude (shuffled)": r2_city_shuffled[:, 0], "longitude (shuffled)": r2_city_shuffled[:, 1],
        "death year (shuffled)": r2_year_shuffled[:, 0],
    }, index=pd.Index(SWEEP_LAYERS, name="layer")).round(3)
    display(sweep_table)
    print(f"Best layer (mean of latitude and longitude R²): {BEST}")
    print(f"Random token features: latitude {r2_city_random[0]:.3f}, longitude {r2_city_random[1]:.3f}, death year {r2_year_random[0]:.3f}")
    print(f"MLP probe at layer {BEST}: latitude {r2_city_mlp[0]:.3f}, longitude {r2_city_mlp[1]:.3f}, death year {r2_year_mlp[0]:.3f}")

# %%

if MAIN:
    city_pred = utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, city_folds, LAM)
    city_pred_shuffled = utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, city_folds, LAM, shuffle_seed=0)
    utils.plot_signature(cities, coords, city_pred, city_pred_shuffled, BEST, SWEEP_LAYERS, r2_city, r2_city_shuffled,
                         r2_year, r2_year_shuffled, r2_city_random, r2_year_random)

# %%

if MAIN:
    places = ["Atlantis", "Gotham", "Narnia", "Mordor", "Wakanda", "El Dorado", "Timbuktu", "Springfield", "Kathmandu", "Reykjavik"]
    X_all, X_new = utils.standardize(city_acts[:, BEST].double(), collect_last_token_resid(mistral, tokenizer, places)[:, BEST].double())
    w_all, b_all = ridge_probe(X_all, coords, LAM)
    where = X_new @ w_all + b_all
    display(pd.DataFrame({"place": places, "latitude": where[:, 0], "longitude": where[:, 1]}).round(1))

# %%

def knn_overlap(dist_a: Float[Tensor, "n n"], dist_b: Float[Tensor, "n n"], k: int) -> float:
    """Mean fraction of each point's k nearest neighbours under A that are also among its k nearest under B."""
    n = len(dist_a)
    order_a = dist_a.argsort(dim=1, stable=True)
    order_b = dist_b.argsort(dim=1, stable=True)
    total = 0.0
    for i in range(n):
        near_a = [j for j in order_a[i, : k + 1].tolist() if j != i][:k]
        near_b = [j for j in order_b[i, : k + 1].tolist() if j != i][:k]
        total += len(set(near_a) & set(near_b)) / k
    return total / n


if MAIN:
    tests.test_knn_overlap(knn_overlap)

# %%

K = 10
if MAIN:
    globe = utils.sphere(coords[:, 0], coords[:, 1])
    globe_d = pairwise_distances(globe)
    country_index = t.tensor(pd.factorize(cities["country"])[0])
    acts_best = utils.standardize(city_acts[:, BEST].double())[0]

    def country_mean(x):
        means = t.zeros(int(country_index.max()) + 1, x.shape[1], dtype=x.dtype).index_add_(0, country_index, x)
        return (means / t.bincount(country_index)[:, None])[country_index]

    shuffled = globe[t.randperm(len(globe), generator=t.Generator().manual_seed(0))]
    representations = {
        "Mistral activations": acts_best,
        "country lookup (mean activation)": country_mean(acts_best),
        "true country centre": utils.sphere(*country_mean(coords).T),
        "probe's map (Part 3)": utils.sphere(city_pred[:, 0], city_pred[:, 1]),
        "shuffled cities": shuffled,
    }
    overlap = {name: knn_overlap(globe_d, pairwise_distances(rep), K) for name, rep in representations.items()}
    display(pd.Series(overlap, name=f"{K}-NN overlap with the globe").round(3).to_frame())

    within, chance, counted = 0.0, 0.0, 0
    for c in range(int(country_index.max()) + 1):
        members = (country_index == c).nonzero().squeeze(-1)
        if len(members) < 5:
            continue
        within += knn_overlap(globe_d[members][:, members], pairwise_distances(acts_best[members]), 1) * len(members)
        chance += len(members) / (len(members) - 1)
        counted += len(members)
    print(f"Within-country nearest neighbour ({counted} cities in countries with 5+): "
          f"Mistral {within / counted:.3f}, chance {chance / counted:.3f}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B = C"
    "Q4": "",
    "Q5a": "",  # "yes" or "no"
    "Q5b": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5a": "",
    "Q5b": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

quiz = Quiz(
    {
        "Q1": Interval("d", points=2),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("C < A < B"),
        "Q4": Interval("b", points=4),
        "Q5a": Word("yes", points=2, choices=("yes", "no")),
        "Q5b": Interval("e", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.15, 0.3, 0.45, 0.7],
        "Q2": [0.45, 0.6, 0.75, 0.9],
        "Q4": [-5, -2, -0.5, 0.3],
        "Q5b": [0.4, 0.55, 0.7, 0.85],
    }
    q = {}
    
    # Q1: layer 4, folds by country (and two other ways of dealing the countries into folds, to show the spread)
    q1_spread = [
        r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, 4], coords, utils.group_folds(cities["country"].tolist(), 4, seed=s), LAM), coords)[1].item()
        for s in (0, 1, 2)
    ]
    q["Q1"] = q1_spread[0]
    
    # Q3: three longitude probes at the best layer
    random_folds = utils.group_folds(list(range(len(cities))), 4, seed=0)
    q3 = {
        "A": r2_city[SWEEP_LAYERS.index(BEST), 1].item(),
        "B": r2_score(utils.cross_val_predict(ridge_probe, city_acts[:, BEST], coords, random_folds, LAM), coords)[1].item(),
        "C": r2_score(utils.cross_val_predict(ridge_probe, random_city, coords, random_folds, LAM), coords)[1].item(),
    }
    
    # Q4: Europe -> Asia
    europe = t.tensor((cities["continent"] == "EU").to_numpy())
    asia = t.tensor((cities["continent"] == "AS").to_numpy())
    X_eu, X_as = utils.standardize(city_acts[europe, BEST].double(), city_acts[asia, BEST].double())
    w_eu, b_eu = ridge_probe(X_eu, coords[europe], LAM)
    q4_pred = X_as @ w_eu + b_eu
    q["Q4"] = r2_score(q4_pred, coords[asia])[1].item()
    
    # Q2 and Q5: back to GPT-2. Free Mistral first: the probes above only need its cached activations
    del mistral
    gc.collect()
    t.cuda.empty_cache()
    gpt2 = utils.load_gpt2(device)
    quiz_runs = {}
    for layer, words, period in [(7, MONTHS, 12), (2, DAYS, 7)]:
        sae_q = utils.ResidualSAE(layer=layer, device=device)
        ids_q = decoder_cosine_clusters(sae_q.W_dec, TAU)
        cluster_q = (ids_q == utils.address_cluster(gpt2, sae_q, ids_q, words)).nonzero().squeeze(-1)
        entry = utils.cluster_activations_over_corpus(sae_acts_for_tokens, gpt2, sae_q, windows, {"q": cluster_q},
                                                      always_keep=utils.word_token_ids(gpt2, words))["q"]
        fires = (entry["acts"] > 0).any(-1)
        labels_q = utils.token_labels(gpt2, entry["tokens"], words)
        centroids_q = utils.class_centroids(cluster_reconstruction(entry["acts"].double(), sae_q, cluster_q.cpu()), labels_q, period)
        in_corpus = (utils.token_labels(gpt2, windows, words) >= 0).sum().item()
        quiz_runs[layer] = {
            "size": len(cluster_q),
            "score": cyclic_neighbor_score(pairwise_distances(centroids_q), t.arange(period), period),
            "coverage": ((labels_q >= 0) & fires).sum().item() / in_corpus,
            "top": utils.top_tokens(gpt2, entry["tokens"][fires], 8),
        }
        del sae_q
    q["Q2"] = quiz_runs[7]["score"]
    q["Q5b"] = quiz_runs[2]["score"]
    q5a = "yes" if quiz_runs[2]["coverage"] >= 0.5 else "no"
    del gpt2
    gc.collect()
    t.cuda.empty_cache()
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    print(f"Q4: Asian cities' predicted longitude: mean {q4_pred[:, 1].mean():.1f}, true mean {coords[asia, 1].mean():.1f}")
    print("Q1 with the countries dealt into folds three ways:", [round(v, 3) for v in q1_spread])
    assert all(letter(v, EDGES["Q1"]) == quiz.questions["Q1"].key for v in q1_spread)
    q3_key = Ranking.from_values(q3, eps=0.05).key_text
    print("Q3:", {k: round(v, 3) for k, v in q3.items()}, "->", q3_key)
    assert q3_key == quiz.questions["Q3"].key_text
    print(f"Q5a: layer-2 cluster of {quiz_runs[2]['size']} latents, on at {quiz_runs[2]['coverage']:.0%} of the weekday-name tokens -> {q5a}")
    assert q5a == quiz.questions["Q5a"].key
    for layer, run in quiz_runs.items():
        print(f"layer {layer} cluster: {run['size']} latents; most common tokens: {run['top']}")
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1": [(f"layer {L}", r2_city[i, 1].item()) for i, L in enumerate(SWEEP_LAYERS) if L in (0, 6)],
        "Q2": [("weekdays", weekday_score)],
        "Q4": [("by country", q3["A"])],
        "Q5b": [("layer 7", weekday_score)],
    }
    utils.plot_quiz_runs(q, EDGES, REFERENCE, letter)
    print("The written key matches these runs.")

# %%

class RingSAE(t.nn.Module):
    def __init__(self, d: int, n_latents: int):
        super().__init__()
        self.W_enc = t.nn.Parameter(0.3 * t.randn(d, n_latents))
        self.b_enc = t.nn.Parameter(t.zeros(n_latents))
        self.W_dec = t.nn.Parameter(F.normalize(t.randn(n_latents, d), dim=-1))
        self.b_dec = t.nn.Parameter(t.zeros(d))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        return z, z @ self.W_dec + self.b_dec


def train_ring_sae(x: Float[Tensor, "n d"], n_latents: int, l1: float, steps: int = 3000, seed: int = 0) -> RingSAE:
    """Train a ReLU SAE on the points with a decoder-norm-weighted L1 penalty."""
    t.manual_seed(seed)
    model = RingSAE(x.shape[1], n_latents)
    optimizer = t.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        z, x_hat = model(x)
        loss = (x_hat - x).pow(2).sum(-1).mean() + l1 * (z * model.W_dec.norm(dim=-1)).sum(-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

# %%

if MAIN:
    ring_x, ring_theta = utils.ring_points(4096)
    ring_rows, ring_acts = [], {}
    for n_latents in (2, 8, 32):
        ring_sae = train_ring_sae(ring_x, n_latents, l1=0.1)
        with t.no_grad():
            z, x_hat = ring_sae(ring_x)
        alive = (z > 0).any(0)
        ring_acts[n_latents] = z[:, alive]
        ring_rows.append({
            "latents": n_latents,
            "alive": int(alive.sum()),
            "on per point": (z > 0).float().sum(-1).mean().item(),
            "arc per live latent": (z[:, alive] > 0).float().mean(0).mean().item(),
            "unexplained variance": ((x_hat - ring_x).pow(2).sum() / (ring_x - ring_x.mean(0)).pow(2).sum()).item(),
        })
    display(pd.DataFrame(ring_rows).set_index("latents").round(3))
    utils.plot_ring_tiling(ring_theta, ring_acts)

# %%

def great_circle_km(lat1: Tensor, lon1: Tensor, lat2: Tensor, lon2: Tensor) -> Tensor:
    """Haversine distance in km between points given in degrees."""
    lat1, lon1, lat2, lon2 = (x.double() * math.pi / 180 for x in (lat1, lon1, lat2, lon2))
    a = ((lat2 - lat1) / 2).sin().pow(2) + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2).sin().pow(2)
    return 2 * 6371 * a.sqrt().clamp(max=1).asin()


if MAIN:
    tests.test_great_circle_km(great_circle_km)

if MAIN:
    errors = great_circle_km(coords[:, 0], coords[:, 1], city_pred[:, 0], city_pred[:, 1])
    scored = cities.assign(error_km=errors.numpy(), predicted_lat=city_pred[:, 0].numpy(), predicted_lon=city_pred[:, 1].numpy())
    rho = scored["error_km"].rank().corr(scored["population"].rank())
    print(f"Median error {scored['error_km'].median():.0f} km; Spearman correlation of error with population: {rho:.3f}")
    display(scored.nlargest(10, "error_km")[["name", "country", "latitude", "longitude", "predicted_lat", "predicted_lon", "error_km"]].round(1))
    display(scored.groupby("country")["error_km"].median().nlargest(10).round(0).to_frame("median error (km)"))

# %%
