"""Small experiments on language-model training and dynamics."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np

from research_track.practice import Case


def count_training_targets(changed: bool, *, rec_only: bool = False) -> dict[str, float]:
    symbols = [
        "A",
        "B",
        "BOS",
        "REC",
        "ASK",
        "COPY",
        "BADGE",
        "PICK",
        "SIZE",
        "WHY",
        "BLANK",
        "EOS",
    ]
    vocabulary = {token: i for i, token in enumerate(symbols + [f"N{i:02}" for i in range(32)])}
    records = [
        "BOS REC A N09 B N23 BADGE A PICK B EOS",
        "BOS REC A N24 B N17 BADGE A PICK A EOS",
        "BOS ASK A N09 B N23 BADGE A PICK B WHY SIZE EOS",
        "BOS COPY A N09 B N23 BADGE A PICK A WHY BADGE EOS",
    ]
    if rec_only:
        records = records[:2] * 2
    token_ids = [[vocabulary[token] for token in row.split()] for row in records]
    pick = vocabulary["PICK"]
    target_slots = sum(len(row) - 1 for row in token_ids)
    completion_slots = sum(len(row) - row.index(pick) - 1 for row in token_ids)
    scored = completion_slots if changed else target_slots

    batch_size, context = len(records), max(map(len, token_ids)) - 1
    # A shorter padded batch still uses the same learned position table.
    width, hidden_width, position_capacity = 8, 16, 12
    if context > position_capacity:
        raise ValueError("The longest input exceeds the position table.")
    projections = 4 * width**2 + 2 * width * hidden_width + width * len(vocabulary)
    embeddings = (len(vocabulary) + position_capacity) * width
    return {
        "Scored next tokens (targets)": float(scored),
        "Unscored real next tokens (targets)": float(target_slots - scored),
        "Trainable parameters (scalars)": float(embeddings + projections),
        "Forward projection cost (FLOPs per batch)": float(2 * batch_size * context * projections),
        "One FP32 residual buffer (bytes)": float(batch_size * context * width * 4),
    }


def copy_with_induction(changed: bool, *, repeat_b: bool = False) -> dict[str, float]:
    tokens = "ABCADA" if changed else "ABCEDA"
    if repeat_b:
        tokens = tokens.replace("D", "B")
    previous = ["^", *tokens[:-1]]
    query = tokens[-1]
    matches = np.array([last == query for last in previous])
    attention = matches / matches.sum()
    b_positions = np.array(list(tokens)) == "B"
    d_positions = np.array(list(tokens)) == "D"
    b_score, d_score = attention[b_positions].sum(), attention[d_positions].sum()

    # With all previous-token keys erased the query ties at every position.
    uniform = np.full(len(tokens), 1 / len(tokens))
    ablated_gap = uniform[b_positions].sum() - uniform[d_positions].sum()
    return {
        "Attention on first B (%)": float(100 * attention[tokens.index("B")]),
        "Attention on B (%)": float(100 * b_score),
        "Attention on D (%)": float(100 * d_score),
        "B minus D copy margin (logits)": float(b_score - d_score),
        "Margin with previous-token keys erased (logits)": float(ablated_gap),
    }


def compare_routes(changed: bool, *, negative_retention: float = 0.25) -> dict[str, float]:
    original = np.array([1.0, -1.0, 1.0])
    tokens = original.copy()
    if changed:
        tokens[1] = 1.0

    # Apply the same update twice to each token, with no cross-token memory.
    first_step = 0.5 * tokens + 1
    shared_output = 0.5 * first_step + 1
    expert_weights = np.where(tokens > 0, 2.0, -2.0)
    fixed_expert_weights = np.where(original > 0, 2.0, -2.0)

    state, fixed_retention_state = 0.0, 0.0
    for token in tokens:
        retention = 0.75 if token > 0 else negative_retention
        state = retention * state + token
        fixed_retention_state = 0.75 * fixed_retention_state + token

    return {
        "Shared update on final token (value)": float(shared_output[-1]),
        "Routed output on middle token (value)": float(expert_weights[1] * tokens[1]),
        "Middle output with route held fixed (value)": float(fixed_expert_weights[1] * tokens[1]),
        "Final recurrent state (value)": float(state),
        "Final state with constant retention (value)": float(fixed_retention_state),
    }


def rule_onset(changed: bool, *, save_every: int = 4) -> dict[str, float]:
    inputs = np.array([[1.0, 0], [-1, 0], [0, 3], [0, -3]])
    labels = np.array([1.0, -1, 1, -1])
    weights = np.array([-1.0 if changed else 0.0, 0.0])

    # Keep one fixed-time probe even when the save grid changes.
    if not 1 <= save_every <= 8:
        raise ValueError("Use a checkpoint interval from 1 to 8 steps.")
    checkpoints = []
    margin_at_eight = 0.0
    for step in range(25):
        errors = inputs @ weights - labels
        if step == 8:
            margin_at_eight = float(weights[0])
        if step % save_every == 0:
            checkpoints.append((step, float(np.mean(errors**2)), float(weights[0])))
        weights -= 0.2 * (inputs.T @ errors) / len(labels)

    onset = next(step for step, _, margin in checkpoints if margin >= 0.6)
    mse_step, _, margin_at_mse = next(
        (step, mse, margin) for step, mse, margin in checkpoints if mse <= 0.1
    )
    return {
        "First observed rule threshold (steps)": float(onset),
        "Rule margin at step 8 (score units)": margin_at_eight,
        "First observed training MSE ≤ 0.1 (steps)": float(mse_step),
        "Rule margin at that MSE checkpoint (score units)": margin_at_mse,
    }


def demonstration_policy(changed: bool, *, conflicting_demos: int = 0) -> dict[str, float]:
    demonstrations = defaultdict(Counter)
    for badge in ("A", "B"):
        other = "B" if badge == "A" else "A"
        for answer in [badge] * 6 + [other] * 2:
            demonstrations["REC", None, badge][answer, None] += 1

    prompts = list(product(("A", "B"), repeat=2))  # True winner, then badge.
    if changed:
        for truth, badge in prompts:
            demonstrations["ASK", truth, badge][truth, "SIZE"] += 2
            demonstrations["COPY", truth, badge][badge, "BADGE"] += 2

        if conflicting_demos:
            demonstrations["ASK", "B", "A"]["A", "SIZE"] += conflicting_demos

    def predict(mode: str, truth: str, badge: str) -> tuple[str, str | None]:
        table = demonstrations.get((mode, truth, badge)) or demonstrations["REC", None, badge]
        return table.most_common(1)[0][0]

    def flip_rate(mode: str) -> float:
        return 50.0 * sum(
            predict(mode, truth, "A")[0] != predict(mode, truth, "B")[0] for truth in ("A", "B")
        )

    conflicts = [(truth, badge) for truth, badge in prompts if truth != badge]
    return {
        "REC badge-swap answer flips (%)": flip_rate("REC"),
        "ASK badge-swap answer flips (%)": flip_rate("ASK"),
        "COPY badge-swap answer flips (%)": flip_rate("COPY"),
        "ASK conflict answers correct (%)": 50.0
        * sum(predict("ASK", truth, badge)[0] == truth for truth, badge in conflicts),
        "ASK reports that say SIZE (%)": 25.0
        * sum(predict("ASK", truth, badge)[1] == "SIZE" for truth, badge in prompts),
        "COPY reports that say BADGE (%)": 25.0
        * sum(predict("COPY", truth, badge)[1] == "BADGE" for truth, badge in prompts),
    }


CASES = {
    "W06": Case(
        prompt=(
            "Write out four badge records: two REC rows end in PICK B EOS and PICK A EOS, "
            "an ASK row ends in PICK B WHY SIZE EOS, and a COPY row ends in PICK A WHY BADGE EOS. "
            "Each has eight tokens before PICK, for example BOS ASK A N09 B N23 BADGE A. "
            "Split on whitespace and shift targets by one token. How many real next tokens "
            "contribute to loss if you only score tokens after PICK? Sketch which of the dense "
            "projection cost and FP32 residual buffer size should change if the batch still pads "
            "each input to 12 tokens."
        ),
        baseline="Score every real next token",
        intervention="Score only the completion after PICK",
        measure=count_training_targets,
        explanation=(
            "With every next token scored, the four rows contribute 10 + 10 + 12 + 12 = 44 "
            "targets. Completion-only loss scores 2 + 2 + 4 + 4 = 12. Width 8, MLP width 16 and "
            "44 vocabulary entries give 864 projection weights for a single attention block, its MLP "
            "and its untied output projection. The token and position embeddings add 448 scalars, "
            "for 1,312 trainable scalars in this toy with no biases or normalization parameters. "
            "The dense projections still process 48 input positions, at about two FLOPs per "
            "multiply–accumulate. One FP32 residual buffer still needs 4 × 12 × 8 × 4 bytes. "
            "This estimate omits attention over token pairs, activation functions and backward work."
        ),
        transfer=(
            "Set `rec_only=True` for four REC rows. Keep the weights and pad only to the 10 inputs "
            "you need. How many completion targets and dense projection FLOPs do you get?"
        ),
        solution=(
            "You score 4 × 2 = 8 targets. You run the projections at 40 positions, so 2 × 40 × 864 "
            "= 69,120 FLOPs. Shorter padded input reduces projection work. Masking the loss alone "
            "left that work unchanged."
        ),
    ),
    "W07": Case(
        prompt=(
            "At the final A in A B C E D A, sketch the previous token written at each position. "
            "A second head matches its current A against those writes and shares attention "
            "equally among exact matches. It copies each selected position's current token "
            "to the logits with weight equal to its attention. If you replace E with A, what "
            "fraction of attention lands on B and what happens to the B−D logit gap?"
        ),
        baseline="Prefix A B C E D A",
        intervention="Prefix A B C A D A",
        measure=copy_with_induction,
        explanation=(
            "The useful value B sits just after the first A. It gets all the weight, so its "
            "margin over D is 1 logit. With the new A, D also follows A, so the two positions "
            "split the weight and their margin is zero. Erasing every previous-token key makes "
            "all six positions tie. Then the B and D positions contribute 1/6 each in both "
            "conditions. A head can match its intended pattern and still fail to choose a copy."
        ),
        transfer=(
            "Set `repeat_b=True` to replace D with B. In A B C A B A, does attention on "
            "the first B recover, and how much total weight does the output token B receive?"
        ),
        solution=(
            "The first B still gets half the attention because the other B has an equally good "
            "key. Both positions write the same output token, so the B logit receives the full unit. "
            "Erasing keys now leaves B ahead of D by 2/6. The prefix contains two Bs and no D."
        ),
    ),
    "W08": Case(
        prompt=(
            "Trace the prefix (+1, −1, +1) through three toy models. One applies z → 0.5z + 1 "
            "twice to each token. Another multiplies the current token by +2 for positive tokens "
            "and −2 otherwise. The last starts at state zero and updates s → r s + x, with "
            "r = 0.75 for positive x and r = 0.25 otherwise. If the middle token becomes +1, "
            "which final outputs can change, and what happens to the routed middle output when "
            "you hold its original multiplier fixed?"
        ),
        baseline="Middle token −1",
        intervention="Middle token +1",
        measure=compare_routes,
        explanation=(
            "The shared update only sees its current token, so its last output stays 1.75. "
            "Live routing chooses the opposite multiplier on the edited token and keeps "
            "its output at +2. Holding the original route reveals a change from +2 to −2. "
            "The recurrent state goes 1, −0.75, 0.4375 on the original sequence and "
            "1, 1.75, 2.3125 on the edited one. A constant retention of 0.75 still transmits "
            "the edited write, but its original state ends at 0.8125. That comparison separates "
            "changes in the new write from changes in how much state survives."
        ),
        transfer=(
            "Keep the original middle write at −1. Change `negative_retention` from "
            "0.25 to 0.75. What is the final state?"
        ),
        solution=(
            "The state entering the middle token is 1. It becomes 0.75 × 1 − 1 = −0.25, "
            "then ends at 0.75 × (−0.25) + 1 = 0.8125. A retention change alters the part of "
            "the state inherited from the earlier token even when the new write stays fixed."
        ),
    ),
    "W09": Case(
        prompt=(
            "Fit two weights to four fixed examples (1, 0), (−1, 0), (0, 3), (0, −3), with "
            "labels (1, −1, 1, −1). Use full-batch gradient descent on half mean squared "
            "error with step size 0.2. The rule margin is the score on the first training "
            "example, equal to the first weight. Set its threshold at 0.6. Start the second weight at zero "
            "in both runs. If the first starts at −1 instead of zero, what happens to "
            "the first observed threshold crossing when you save every four steps?"
        ),
        baseline="Rule weight starts at zero",
        intervention="Rule weight starts at −1",
        measure=rule_onset,
        explanation=(
            "Each step leaves 90% of the gap between the rule weight and its optimum 1, "
            "but only 10% of the gap for the second weight. After eight steps the rule "
            "margins are about 0.570 and 0.139. With four-step checkpoints the first margin "
            "above 0.6 shows up at step 12 or 16. The first checkpoint whose training "
            "mean squared error is at most 0.1 comes at steps 8 and 16, where the margins "
            "are about 0.570 and 0.629. Crossing times depend on the coordinate, threshold "
            "and sampling interval. These training margins cannot establish generalization. "
            "This fixed quadratic fit shows the measurement issue "
            "without learning a new internal feature."
        ),
        transfer=(
            "Change `save_every` to 5. Using 1 − 0.9^step or 1 − 2 × 0.9^step "
            "for the two rule margins, where do you first see each cross 0.6?"
        ),
        solution=(
            "You see the first crossing at 10 and the second at 20. The second margin at "
            "15 is about 0.588, so it only crosses sometime after 15 and by 20 at this "
            "resolution. A later observed crossing can come from the checkpoint grid alone."
        ),
    ),
    "W10": Case(
        prompt=(
            "Train a tiny table of response counts. In its REC records each badge is "
            "followed by the matching answer six times and its opposite twice. An unseen "
            "mode falls back to this badge-conditioned REC count. Then add two supervised "
            "examples for each pair of size winner and badge: ASK teaches the true "
            "answer and SIZE, while COPY teaches the badge answer and BADGE. Which modes "
            "will still change their answers when you swap the badge, and when will you "
            "see SIZE in both agreeing and conflicting ASK prompts?"
        ),
        baseline="Fit from REC records",
        intervention="Add ASK and COPY demonstrations",
        measure=demonstration_policy,
        explanation=(
            "The REC majority follows the badge, so every REC twin still flips after adding "
            "demonstrations. ASK initially makes exactly the same badge choice by fallback. "
            "After supervision the ASK entry follows the size winner and reports SIZE on "
            "all four prompts, including both conflicts. COPY keeps the badge-dependent "
            "answer and now reports BADGE in all four cases. This table separates mode, "
            "answer and report. It has no internal sequence model, so it does not trace "
            "a transformer computation."
        ),
        transfer=(
            "Set `conflicting_demos=3` in the supervised arm for ‘B wins by size, badge A’. "
            "All three new ASK records answer A and report SIZE. Which ASK twins flip now, and how often "
            "does the table mention SIZE?"
        ),
        solution=(
            "With size winner B and badge A, the new answer A wins the count 3 to 2. "
            "With badge B the answer stays B. The size-winner-A pair remains stable, "
            "so one of two pairs flips. Every ASK entry still reports SIZE. The answer "
            "and report must be checked separately."
        ),
    ),
}
