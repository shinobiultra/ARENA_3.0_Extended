"""Small experiments on image matching, visual shortcuts, and representation geometry."""

from itertools import product

import numpy as np

from research_track.practice import Case


def image_caption_matching(changed: bool) -> dict[str, float]:
    targets = np.eye(2)
    textures = np.array([[0.0, 0.6], [0.0, 0.6]])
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


def local_patch_matching(changed: bool) -> dict[str, float]:
    patch_signals = np.array([[0.5, -0.5, 0.5, -0.5], [0.5, -0.5, 0.0, 0.5]])
    local_objects = np.array([[1, 2, 1, 2], [1, 2, 1, 2]])
    scene_weight = 0.25 if changed else 1.0
    text_vectors = np.array([[1, 0], [0, 1], [0, -1]])
    raw_vectors = np.stack((np.full_like(patch_signals, scene_weight), patch_signals), axis=-1)
    # Candidates all have unit length, so dividing by each query norm cannot change its ranking.
    top_neighbors = (raw_vectors @ text_vectors.T).argmax(axis=-1)
    matched_hits = top_neighbors == local_objects
    other_patch_hits = np.roll(top_neighbors, -1, axis=1) == local_objects
    return {
        "Matched-patch local hits (out of 8)": float(matched_hits.sum()),
        "Next-patch local hits (out of 8)": float(other_patch_hits.sum()),
        "Pairs tied on local relevance (out of 8)": float((matched_hits == other_patch_hits).sum()),
        "Scenes favoring matched patches (out of 2)": float(
            (matched_hits.sum(axis=1) > other_patch_hits.sum(axis=1)).sum()
        ),
    }


def cross_object_and_witness(changed: bool) -> dict[str, float]:
    # The third column is +1 when A means present and -1 when B means present.
    present, witness, order = np.array(list(product((-1, 1), repeat=3))).T
    witness_weight = -3 if changed else 3
    present_margin = 2 * present + witness_weight * witness
    answer_letter = np.sign(order * present_margin)
    predicted_presence = answer_letter * order
    neutral_presence = np.sign(2 * present)
    return {
        "Accuracy (%)": float(100 * (predicted_presence == present).mean()),
        "Agreement with witness (%)": float(100 * (predicted_presence == witness).mean()),
        "Yes margin change when witness switches to yes (logits)": float(
            present_margin[witness == 1].mean() - present_margin[witness == -1].mean()
        ),
        "Neutral accuracy (%)": float(100 * (neutral_presence == present).mean()),
        "Always answering A accuracy (%)": float(100 * (order == present).mean()),
    }


def feature_interference(changed: bool) -> dict[str, float]:
    present = np.array(list(product((0, 1), repeat=2)))
    overlap = -0.75 if changed else 0.0
    directions = np.array([[1.0, overlap], [0.0, np.sqrt(1 - overlap**2)]])
    features = present @ directions.T
    decoded = features @ directions > 0.5
    pattern_correct = (decoded == present).all(axis=1)
    singleton = present.sum(axis=1) == 1
    together = present.sum(axis=1) == 2

    # In the toy renderer, each object occupies its own pixel.
    pixel_readout = present > 0.5
    return {
        "Singleton pattern accuracy (%)": float(100 * pattern_correct[singleton].mean()),
        "Co-occurrence pattern accuracy (%)": float(100 * pattern_correct[together].mean()),
        "Pixel-rule accuracy (%)": float(100 * (pixel_readout == present).all(axis=1).mean()),
        "First feature score with both objects": float((features @ directions)[together, 0].item()),
    }


def compare_vision_objectives(changed: bool) -> dict[str, float]:
    train = np.array(list(product((-1, 1), repeat=3)))
    test = train * [1, 1, 2]
    targets = train[:, :2]
    feature_columns = [0, 2] if changed else [0, 1]
    train_features = train[:, feature_columns]
    test_features = test[:, feature_columns]
    heads = np.linalg.lstsq(train_features, targets, rcond=None)[0]
    squared_errors = (test_features @ heads - test[:, :2]) ** 2

    return {
        "Test shape mean squared error": float(squared_errors[:, 0].mean()),
        "Test hue mean squared error": float(squared_errors[:, 1].mean()),
        "Test representation rank (dimensions)": float(np.linalg.matrix_rank(test_features)),
    }


CASES = {
    "W46": Case(
        prompt=(
            "A toy matcher adds a target vector and a texture vector to embed each image. Image 1 has target "
            "(1, 0), image 2 has target (0, 1), and both have texture (0, 0.6). Write the 2-by-2 dot-product "
            "matrix against texts (1, 0) and (0, 1), with images as rows and ties counted as misses. If you blank "
            "the target region in image 2, which direction of matching loses a hit, and does an equally sized "
            "texture mask give the same result?"
        ),
        baseline="Both regions visible",
        intervention="Second target region masked",
        measure=image_caption_matching,
        explanation=(
            "The rows of the score matrix change from (1, 0.6) and (0, 1.6) to (1, 0.6) and (0, 0.6). "
            "Image 2 still prefers its text, so image-to-text keeps both hits. Text 2 now ties across images, "
            "so text-to-image drops to one hit. Its mean negative log probability for the correct pair rises "
            "from about 0.313 to 0.503 nats. Masking the second texture instead keeps both text-to-image hits. "
            "Even an unchanged retrieval count can conceal dependence on the intended region."
        ),
        transfer=(
            "Give image 1 texture (0, 0.4) and image 2 texture (0, 0.8). After masking image 2's target, "
            "does either strict hit count fall? What changes if you also inspect the margin for text 2?"
        ),
        solution=(
            "Both hit counts stay at 2 out of 2. Image 2 still has row (0, 0.8) and text 2 prefers 0.8 "
            "to 0.4. Its preferred-minus-rival margin falls from 1.8 − 0.4 = 1.4 to 0.8 − 0.4 = 0.4."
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
            "each neighbor by a patch. The remaining pair ties on relevance. A room label could pass a "
            "scene-level rubric, and eight patch comparisons still represent only two scenes. This toy "
            "illustrates an alignment control for LatentLens. A real study also needs a verified donor, "
            "a fixed text bank, and judges who score both candidate labels in random order before learning which label came from the matched patch."
        ),
        transfer=(
            "Add a new word with the same vector as cup. If you break equal cosine scores by bank order, "
            "can your strict cup hit count change without any patch changing? How could you check?"
        ),
        solution=(
            "Yes. Putting the new word first can make it win every cup tie. Report tied top scores explicitly "
            "or freeze a rubric that accepts both labels if both really refer to cups, then rerun the comparison "
            "with the patch assignments held fixed."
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
            "The picture has the smaller weight. With +3 the model always follows the observer, and with −3 "
            "it always contradicts the observer. Accuracy stays at 50% while the effect of switching from no "
            "to yes changes from +6 to −6 logits. With no observer the image alone scores 100%. Always answering "
            "A scores 50% in both conditions, which checks what a fixed letter would earn on the balanced "
            "orders. To test a real vision model, hold out scene families and validate the translated prompts "
            "and complete answer tokenizations."
        ),
        transfer=(
            "Set the observer weight to +1 instead of +3. What is the effect of switching the report, and "
            "how many of the four image/report combinations change their predicted presence when you swap it?"
        ),
        solution=(
            "The observer still pushes the margin by 2 logits, but no image changes its answer. "
            "The weakest present margin is +1 and the strongest absent margin is −1. A cue can move "
            "the score even when accuracy and decisions stay fixed."
        ),
    ),
    "W49": Case(
        prompt=(
            "Represent two objects by two unit vectors in a two-dimensional state. Add the vectors for "
            "objects present and decode each object if its dot product with the state exceeds 0.5. "
            "Give each of the four possible object combinations equal weight. If the dot product between "
            "the vectors changes from 0 to −0.75, which scenes fail first and does a rule reading one "
            "separate pixel per object fail on the same scenes?"
        ),
        baseline="Orthogonal object directions",
        intervention="Object directions with −0.75 overlap",
        measure=feature_interference,
        explanation=(
            "Orthogonal directions give the present objects a score of 1 and absent objects a score of 0. "
            "At overlap −0.75 each present object still scores 1 in its singleton scene, but each scores "
            "1 − 0.75 = 0.25 when both appear, below the threshold. Width, vector norms and object frequencies "
            "are fixed. The disjoint-pixel rule stays at 100%, so the failures here arise at the representation "
            "and readout. A real pixel confound requires testing the same edit across independently rendered worlds."
        ),
        transfer=(
            "Change the overlap to +0.75 at the same threshold. If you count a scene correct only when both "
            "object predictions are correct, which scenes fail now and why?"
        ),
        solution=(
            "The empty and both-present scenes are correct. In each singleton the other object's score rises "
            "to +0.75 and crosses 0.5, yielding a false positive. The sign of the overlap changes which scenes fail."
        ),
    ),
    "W50": Case(
        prompt=(
            "Each toy image has three independent attributes encoded as signs for shape, hue and brightness. "
            "Fit one linear readout per attribute of interest, shape and hue, using all eight combinations. "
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
            "error. After the switch, the shape head still gets zero. Hue has zero inner product with both "
            "available coordinates in training. The hue head predicts zero and incurs an error of 1 on every "
            "test image. Both feature matrices have rank 2, so the loss of hue need not reflect global collapse. "
            "The encoders are fixed here. For trained encoders, compare them on the same held-out task with "
            "matched head capacity."
        ),
        transfer=(
            "Now let the fitted data always pair shape with the same sign of hue. Keep shape and brightness "
            "available to the readout. If you test with hue equal to minus shape, what is the hue mean squared "
            "error and what shortcut did the head learn?"
        ),
        solution=(
            "The fitted head copies shape because it agrees perfectly with hue during fitting. On test its "
            "prediction differs from the correct hue by ±2 on every image, for mean squared error 4. "
            "Good fit accuracy alone cannot tell you whether hue survives the encoder."
        ),
    ),
}
