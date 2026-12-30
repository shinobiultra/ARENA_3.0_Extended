# Do the letters move with their slots?

Written before collecting this second mini-panel. The baseline comparisons and six-permutation design all list the letters in alphabetical order. To pit a letter explanation against an option-position explanation, use the test in Oral.md on entirely new layouts 72 to 75. This is a fixed exploratory test with very few layouts.

In both the ABC and BAC listing order, ask each question with A standing for hidden then B standing for hidden. Keep C assigned to a color, either blue or red. Use the same four assignments in both orders. End with “Answer with just one letter.” to prevent reciting ABC. Use both colors and both mirrored displays per layout. Check tokens and recorded positions and that geometry and image IDs do not overlap. Use the same prefixed site and original frozen 500M model.

For each of eight scenes choose the two assignments in which C stands for the color absent from the scene. Write D for the hidden-minus-visible shift of the A logit minus the B logit. Define E as the mean D over the two assignments for each order. Compare a pure letter model with residual |E(ABC) - E(BAC)| to a pure slot model with residual |E(ABC) + E(BAC)|. My guess at probability .60 is that the slot model has smaller error in at least six scenes. A tie counts for neither. Also report both orders, all E values, their half differences between assignments (O), exact next-token accuracy and, separately, the crossed control when C names the visible color.

Signs distinguish the two error rankings. Residual size tests the actual equality. Neither comparison proves a circuit. The changed final sentence prevents attributing a difference between this study and the earlier one to order alone.
