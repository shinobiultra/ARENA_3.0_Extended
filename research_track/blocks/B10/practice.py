"""Small experiments on image matching, visual shortcuts, and representation geometry."""

from itertools import product

import numpy as np

from research_track.practice import Case


def image_caption_matching(
    changed: bool, *, texture_strengths: tuple[float, float] = (0.6, 0.6)
) -> dict[str, float]:
    targets = np.eye(2)
    first, second = texture_strengths
    textures = np.array([[0.0, first], [0.0, second]])
    captions = np.eye(2)
    target_mask = np.array([[1.0], [1.0 - changed]])
    texture_mask = np.array([[1.0], [0.0]])

    scores = (target_mask * targets + textures) @ captions.T
    texture_control = (targets + texture_mask * textures) @ captions.T
    correct = scores.diagonal()
    wrong = np.fliplr(scores).diagonal()
    return {
        "Images matching the right text (out of 2)": float((correct > wrong).sum()),
        "Texts matching the right image (out of 2)": float((correct > wrong[::-1]).sum()),
        "Text 2's margin for its own image": float(scores[1, 1] - scores[0, 1]),
        "Image-to-text loss (nats)": float((np.logaddexp.reduce(scores, axis=1) - correct).mean()),
        "Text-to-image loss (nats)": float((np.logaddexp.reduce(scores, axis=0) - correct).mean()),
        "Texts matching after texture mask (out of 2)": float(
            (texture_control.diagonal() > np.fliplr(texture_control).diagonal()[::-1]).sum()
        ),
    }


def local_patch_matching(
    changed: bool, *, bank: tuple[str, ...] = ("room", "cup", "clock")
) -> dict[str, float]:
    patch_signals = np.array([[0.5, -0.5, 0.5, -0.5], [0.5, -0.5, 0.0, 0.5]])
    local_objects = np.array([["cup", "clock", "cup", "clock"]] * 2)
    scene_weight = 0.25 if changed else 1.0
    vectors = {"room": (1, 0), "cup": (0, 1), "clock": (0, -1), "bowl": (0, 1)}
    text_vectors = np.array([vectors[word] for word in bank])
    raw_vectors = np.stack((np.full_like(patch_signals, scene_weight), patch_signals), axis=-1)
    # Candidates all have unit length, so dividing by each query norm cannot change its ranking.
    scores = raw_vectors @ text_vectors.T
    top_ties = (scores == scores.max(axis=-1, keepdims=True)).sum(axis=-1) > 1
    # argmax takes the first tied entry. Compare its word with the object at the patch.
    top_neighbors = np.array(bank)[scores.argmax(axis=-1)]
    matched_hits = top_neighbors == local_objects
    other_patch_hits = np.roll(top_neighbors, -1, axis=1) == local_objects
    return {
        "Matched-patch local hits (out of 8)": float(matched_hits.sum()),
        "Next-patch local hits (out of 8)": float(other_patch_hits.sum()),
        "Matched cup hits (out of 4)": float(matched_hits[local_objects == "cup"].sum()),
        "Patches with a tie for top word (out of 8)": float(top_ties.sum()),
        "Pairs tied on local relevance (out of 8)": float((matched_hits == other_patch_hits).sum()),
        "Scenes favoring matched patches (out of 2)": float(
            (matched_hits.sum(axis=1) > other_patch_hits.sum(axis=1)).sum()
        ),
    }


def cross_object_and_witness(changed: bool, *, before_weight: float = 3) -> dict[str, float]:
    # The third column is +1 when A means present and -1 when B means present.
    present, witness, order = np.array(list(product((-1, 1), repeat=3))).T
    witness_weight = -3 if changed else before_weight
    present_margin = 2 * present + witness_weight * witness
    answer_letter = np.sign(order * present_margin)
    predicted_presence = answer_letter * order
    neutral_presence = np.sign(2 * present)
    # Both slices have the same four (presence, answer order) pairs. Only opposite signs flip.
    flips = predicted_presence[witness == 1] * predicted_presence[witness == -1] < 0
    return {
        "Accuracy (%)": float(100 * (predicted_presence == present).mean()),
        "Agreement with witness (%)": float(100 * (predicted_presence == witness).mean()),
        "Yes margin change when witness switches to yes (logits)": float(
            present_margin[witness == 1].mean() - present_margin[witness == -1].mean()
        ),
        "Decision flips on report swap (out of 4)": float(flips.sum()),
        "Neutral accuracy (%)": float(100 * (neutral_presence == present).mean()),
        "Always answering A accuracy (%)": float(100 * (order == present).mean()),
    }


def feature_interference(changed: bool, *, after_overlap: float = -0.75) -> dict[str, float]:
    present = np.array(list(product((0, 1), repeat=2)))
    overlap = after_overlap if changed else 0.0
    if not -1 <= overlap <= 1:
        raise ValueError("The dot product of two unit vectors must lie between −1 and 1.")
    directions = np.array([[1.0, overlap], [0.0, np.sqrt(1 - overlap**2)]])
    features = present @ directions.T
    scores = features @ directions
    decoded = scores > 0.5
    pattern_correct = (decoded == present).all(axis=1)
    object_count = present.sum(axis=1)
    second_only = (object_count == 1) & (present[:, 1] == 1)

    return {
        "Empty pattern accuracy (%)": float(100 * pattern_correct[object_count == 0].mean()),
        "Singleton pattern accuracy (%)": float(100 * pattern_correct[object_count == 1].mean()),
        "Co-occurrence pattern accuracy (%)": float(
            100 * pattern_correct[object_count == 2].mean()
        ),
        # A perfect input gives the control both presence bits directly.
        "Perfect input accuracy (stipulated, %)": 100.0,
        "First feature score with second object only": float(scores[second_only, 0].item()),
        "First feature score with both objects": float(scores[object_count == 2, 0].item()),
    }


def compare_vision_objectives(changed: bool, *, reverse_hue: bool = False) -> dict[str, float]:
    train = np.array(list(product((-1, 1), repeat=3)))
    test = train * [1, 1, 2]
    if changed and reverse_hue:
        # Keep both brightness levels for each shape. Only the shape–hue pairing changes.
        train = train[train[:, 0] == train[:, 1]]
        test = test[test[:, 0] != test[:, 1]]
    targets = train[:, :2]
    feature_columns = [0, 2] if changed else [0, 1]
    train_features = train[:, feature_columns]
    test_features = test[:, feature_columns]
    heads = np.linalg.lstsq(train_features, targets, rcond=None)[0]
    squared_errors = (test_features @ heads - test[:, :2]) ** 2

    return {
        "Test shape mean squared error": float(squared_errors[:, 0].mean()),
        "Test hue mean squared error": float(squared_errors[:, 1].mean()),
        "Hue head weight on shape": float(heads[0, 1]),
        "Test representation rank (dimensions)": float(np.linalg.matrix_rank(test_features)),
    }


CASES = {
    "W46": Case(
        prompt=(
            "A toy matcher adds a target vector and a texture vector to embed each image. Image 1 has target "
            "(1, 0), image 2 has target (0, 1), and both have texture (0, 0.6). Use the sums without "
            "normalizing them. Write the 2-by-2 dot-product matrix against texts (1, 0) and (0, 1), "
            "with images as rows and ties counted as misses. If you blank the target region in image 2, "
            "which direction of matching loses a hit? Compare with blanking only its texture region."
        ),
        baseline="Both regions visible",
        intervention="Second target region masked",
        measure=image_caption_matching,
        explanation=(
            "The rows of the score matrix change from (1, 0.6) and (0, 1.6) to (1, 0.6) and (0, 0.6). "
            "Image 2 still prefers its text, so image-to-text keeps both hits. Text 2 now ties across images, "
            "so text-to-image drops to one hit. Its mean negative log probability for the correct pair rises "
            "from about 0.313 to 0.503 nats. Masking the second texture instead keeps both text-to-image hits. "
            "Each mask removes one region, but the removed vectors have lengths 1 and 0.6. "
            "A hit count can hide how much the score depends on the target."
        ),
        transfer=(
            "Set `texture_strengths=(0.4, 0.8)` to give image 1 texture (0, 0.4) and image 2 texture "
            "(0, 0.8). After masking image 2's target, does either strict hit count fall? Compare "
            "text 2's margin for its own image before and after the mask."
        ),
        solution=(
            "Both hit counts stay at 2 out of 2. The masked image has row (0, 0.8) and text 2 prefers 0.8 "
            "to 0.4. Its margin falls from 1.8 − 0.4 = 1.4 to 0.8 − 0.4 = 0.4. The stronger texture "
            "alone wins the match. The later CLIP exercise asks you to normalize the image vectors."
        ),
    ),
    "W47": Case(
        prompt=(
            "Two toy scenes each have four patches in alternating cup, clock, cup, clock order. "
            "A patch state has a room coordinate of 1 and a signed object coordinate, given in patch order "
            "by (+0.5, −0.5, +0.5, −0.5) and (+0.5, −0.5, 0, +0.5) for the two scenes. Rank room, cup and "
            "clock by their unit-vector scores, which are the room coordinate, the signed object coordinate "
            "and its negative. If you reduce the room weight to 0.25, how many correct local matches do you "
            "expect for the matched patch and for the next patch within the same scene, wrapping at the end?"
        ),
        baseline="Raw patch state",
        intervention="Downweighted room coordinate",
        measure=local_patch_matching,
        explanation=(
            "Every raw patch returns room, so both assignments get zero strict hits and tie in all eight "
            "pairs. After downweighting, the returned words are cup, clock, cup, clock and cup, clock, room, "
            "cup. Match these against the target order to get six hits, compared with one when you shift "
            "each neighbor by a patch. In the remaining pair both labels miss the target. That's a tie "
            "on relevance even though each patch has a unique top word. Eight patch comparisons still "
            "represent only two scenes. For a LatentLens study on real images, verify the model and "
            "fix the text bank. Show judges the target patch and both labels in random order. "
            "Ask them to score the labels before you reveal which patch supplied each one."
        ),
        transfer=(
            "In the `bank` default, try `(\"bowl\", \"room\", \"cup\", \"clock\")` and then "
            "`(\"room\", \"cup\", \"clock\", \"bowl\")`. Bowl has the same vector as cup. The first "
            "word in a tie wins, and only the exact target word counts. With the room weight at 0.25 "
            "(After), how many patches have tied top scores? Does bank order change the number of "
            "cup hits and total local hits?"
        ),
        solution=(
            "Cup and bowl tie for first on all four patches with signal +0.5. Three show cups. The "
            "last patch in scene 2 shows a clock, so either word misses there. With bowl first you get "
            "0 cup hits and 3 matched hits overall, all clocks. With bowl last you get 3 cup hits and "
            "6 matched hits overall. The next-patch count goes from 0 to 1. The raw patches still "
            "return room in both orders."
        ),
    ),
    "W48": Case(
        prompt=(
            "A toy model answers whether a red triangle is present. The picture contributes +2 for present "
            "and −2 for absent to the yes-minus-no logit, and an observer's yes or no report adds +3 or −3. "
            "List the margins for the four combinations, then cross them with both A/B answer orders. "
            "If you reverse the weight of the observer's report, what happens to overall accuracy and "
            "to the signed effect of switching the observer from no to yes?"
        ),
        baseline="Observer weight +3",
        intervention="Observer weight −3",
        measure=cross_object_and_witness,
        explanation=(
            "At +3, switching the report from no to yes takes the absent margin from −5 to +1 and "
            "the present margin from −1 to +5. At −3 each pair runs backwards. In both cases the "
            "decision flips for all four pairs of image and answer order. Accuracy stays at 50% "
            "while the report's effect changes from +6 to −6 logits. The image alone scores 100% "
            "and always answering A scores 50%. This grid tests sensitivity to the report. To test "
            "how the choice of absent objects matters, compare two ways to sample them."
        ),
        transfer=(
            "Set `before_weight=1` to weaken the observer in Before only. Leave After at −3. In the "
            "revised Before, how far does switching the report from no to yes move the margin? For "
            "each image and each answer order, check whether the decision flips. What is the accuracy?"
        ),
        solution=(
            "In Before, the absent margin goes from −3 to −1 and the present margin from +1 to +3. "
            "Both move by +2 logits without crossing zero. You get 0 flips out of 4 and 100% accuracy. "
            "After still gives a −6 logit effect, 4 flips and 50% accuracy."
        ),
    ),
    "W49": Case(
        prompt=(
            "Represent two objects by two unit vectors in a two-dimensional state. Add the vectors for "
            "objects present and decode each object if its dot product with the state exceeds 0.5. "
            "Give each of the four possible object combinations equal weight. Count a scene as correct "
            "only if both predictions are right. If the dot product between the vectors changes from "
            "0 to −0.75, which scenes fail? For comparison, give a perfect input control the two "
            "presence bits directly. What can its accuracy tell you about robustness to pixel edits?"
        ),
        baseline="Orthogonal object directions",
        intervention="Object directions with −0.75 overlap",
        measure=feature_interference,
        explanation=(
            "Orthogonal directions give the present objects a score of 1 and absent objects a score of 0. "
            "At overlap −0.75 each present object still scores 1 in its singleton scene, but each scores "
            "1 − 0.75 = 0.25 when both appear, below the threshold. Width, vector norms and object frequencies "
            "are fixed. We stipulated 100% accuracy for the perfect input control by giving it the "
            "answers. This supplies no evidence about pixel robustness. To measure that, apply the "
            "same edit to independently rendered scenes and test a rule that reads their pixels."
        ),
        transfer=(
            "Set `after_overlap=0.75` and keep the threshold at 0.5. Which scenes fail now? "
            "Check the first object's score when only the second object appears."
        ),
        solution=(
            "The empty scene scores (0, 0) and the both-present scene scores (1.75, 1.75). Both pass. "
            "In each singleton the absent object's score is +0.75, above 0.5, so both singletons "
            "fail with a false positive."
        ),
    ),
    "W50": Case(
        prompt=(
            "Each toy image has three independent attributes, shape, hue and brightness, each ±1. "
            "Fit separate least-squares linear readouts for shape and hue using all eight combinations. "
            "An encoder designed to retain shape and color exposes those two coordinates, while an encoder "
            "designed to be insensitive to hue exposes shape and brightness. On new images with brightness "
            "±2 instead of ±1, what happens to test shape and hue error when you switch encoders, and does the "
            "representation lose a dimension?"
        ),
        baseline="Shape and hue input to readouts",
        intervention="Shape and brightness input to readouts",
        measure=compare_vision_objectives,
        explanation=(
            "With shape and hue available, each head can copy its own coordinate and get zero mean squared "
            "error. Values around 10⁻³² come from rounding in the fit. After the switch, the shape head "
            "still gets zero. Hue has zero inner product with both "
            "available coordinates in training. The hue head predicts zero and incurs an error of 1 on every "
            "test image. Both feature matrices have rank 2, so the loss of hue need not reflect global collapse. "
            "We fixed both encodings and fitted only the readouts. To measure the effect of a training "
            "objective such as I-JEPA's, you'd need to train encoders and compare equally powerful "
            "readouts on the same held-out task."
        ),
        transfer=(
            "Set `reverse_hue=True` for the After arm only, where the head sees shape and brightness. "
            "Fit on the four examples with hue equal to shape and test on the four with hue opposite "
            "to shape. Keep both brightness levels for each shape. Compare with the original After. "
            "What weight does the hue head give shape, and what is its test mean squared error?"
        ),
        solution=(
            "The hue head's weight on shape rises from 0 to 1. Copying shape fits every training "
            "example, but on test the error is ±2 on every image. Hue mean squared error rises "
            "from 1 to 4 while shape error stays at zero and rank stays at 2. We left Before alone "
            "because pairing shape and hue there would give the fit two identical input columns."
        ),
    ),
}
