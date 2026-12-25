# Optional seminar | Eight papers that change how you run an experiment

Read one of these alongside the corresponding ARENA lab. Give yourself 45 minutes for the historical paper and a separate session for the experiment. Before looking at the authors’ conclusion, draw the simplest figure that would make you abandon their explanation. Keep that figure in your notes even when the experiment agrees with them.

The exercises below are proposed adaptations. Each borrows a research move from the original paper. The first and fourth share a dataset you can generate in a few lines.

<a id="h1"></a>

## 1948 · Shannon | What loss could an ideal predictor attain?

**Math refresher** [M01](math.md#m01).

[A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) develops entropy rates for sources with memory. Read the finite-state source section. Notice how specifying a generative process makes a quantitative prediction possible before any training.

Draw two independent fair bits $a,b$, append their exclusive OR $a\oplus b$, and concatenate 50,000 such triples. Every individual bit has entropy one. A predictor that knows the phase spends one bit on each of the first two positions and zero on the last. Derive the entropy rate of $2/3$ bits per token. Calculate the optimal expected loss of a bigram model and a phase-aware model using the two preceding bits. Explain why a unigram histogram cannot distinguish this stream from fair noise. Compare held-out losses in bits by dividing natural-log loss by $\ln 2$.

<a id="h2"></a>

## 1965 · Cover | When should a probe fit nonsense?

**Math refresher** [M06](math.md#m06).

[Geometrical and Statistical Properties of Systems of Linear Inequalities with Applications in Pattern Recognition](https://www-isl.stanford.edu/people/cover/papers/paper2.pdf) counts labelings separated by a hyperplane. Read the function-counting theorem. Write down its general-position assumption before applying it to model activations.

Generate $n$ Gaussian points in 16 dimensions and independent random signs. For a homogeneous probe, the probability of perfect separation is $2^{1-n}\sum_{k=0}^{15}\binom{n-1}{k}$. At $n=32$ the answer is exactly one half. Verify it over 200 trials by checking feasibility of $y_iw^\top x_i\ge1$ with unrestricted weights and no intercept. Then add an intercept and derive the changed count. Repeat on residuals from templated prompts. Check duplicates and rank before interpreting deviations. Keep out-of-sample performance on random labels beside the impressive training score.

<a id="h3"></a>

## 1986 · Rumelhart, Hinton and Williams | What does a shared hidden layer force?

**Math refresher** [M07](math.md#m07).

Read Figure 2 of [Learning representations by back-propagating errors](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf). Two family trees share a relational structure under different names. That gives you a natural comparison for what a hidden representation could encode.

Build two isomorphic grids of fictional cities. Train a small multilayer perceptron to predict the destination from the city and a direction. Hold out eastward edges in one row of the second grid. Give each city its own one-hot input and output class. Compare a shared relation embedding against per-grid embeddings, and use a third run with independently permuted destination labels for each relation. Test missing-edge accuracy and hidden-state similarity across matched coordinates. If alignment appears only after fitting a rotation on every city, repeat the alignment with the held-out row excluded.

<a id="h4"></a>

## 1990 · Elman | Which computation persists between steps?

**Math refresher** [M22](math.md#m22).

In [Finding Structure in Time](https://www.amlap.org/~crocker/Teaching/Connectionist/CogSci90-Elman.pdf), start with the temporal XOR experiment. Reuse Shannon’s stream. Train an Elman recurrent network to predict each next bit. Compare a tiny hidden state and a wider one. Evaluate prediction loss separately at the three phases. A global average obscures whether the model has learned the predictable position.

After reading $a$, swap in the state from another triple with opposite $a$ and matched phase. Feed the original $b$. Score how often the prediction moves toward the donor’s parity. Use same-$a$ swaps and a state reset as controls. Decode phase and bit value separately. If a probe recovers $a$ and the swap disrupts phase too, you still need an intervention that isolates the remembered bit. Apply that standard when studying hidden reasoning loops.

<a id="h5"></a>

## 1995 · Pearl | What would happen if this feature changed?

**Math refresher** [M13](math.md#m13).

Read section 3.1 of [Causal diagrams for empirical research](https://bayes.cs.ucla.edu/R218-B.pdf). Construct a network with a fair binary scene variable $S$. Its caption feature $C$ copies $S$ with probability 0.9. Its answer $Y$ copies $S$ exactly through a separate path. There is no edge from $C$ to $Y$.

Derive $P(Y=1\mid C=1)=0.9$ and $P(Y=1\mid do(C=1))=0.5$. Verify both by enumeration, then recover the latter by adjusting for $S$. Set the copying probability to one. What observation do you now lack inside each scene stratum? Draw the corresponding graph for a visual question-answering model. Name every other message an activation patch would alter if $C$ shared a vector with shape information.

<a id="h6"></a>

## 1999 · Lee and Seung | When does a dictionary recover parts?

**Math refresher** [M10](math.md#m10).

[Learning the parts of objects by non-negative matrix factorization](https://www.cs.columbia.edu/~blei/fogm/readings/LeeSeung1999.pdf) asks what constraints make features combine additively. Inspect the basis images before reading their interpretation.

Make six nonnegative image stamps of equal norm. Generate scenes by summing three distinct stamps. Compare two training sets with identical single-stamp frequencies. In one, stamps A and B always occur together or are both absent. In the other, sample triples uniformly. Fit rank-six nonnegative matrix factorization and rank-six uncentered SVD. Match learned atoms to stamps by maximum total absolute cosine under one-to-one assignment. Compare recovery with reconstruction on scenes that separate A and B. Show algebraically why the training observations in the coupled condition constrain only their sum. Bring that identifiability objection to your next sparse autoencoder result.

<a id="h7"></a>

## 2003 · Bengio, Ducharme, Vincent and Jauvin | Which training example helped?

**Math refresher** [M15](math.md#m15).

Read the architecture in [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf). The claim about sharing statistical strength across neighboring contexts suggests a concrete influence experiment.

Build a tiny corpus where “scarlet” and “crimson” occur with the same objects except that “crimson kite” is withheld. Train a fixed-window neural language model and a smoothed count baseline. Predict the log probability of “kite” after “crimson”. Remove “scarlet kite” examples and replace them with a frequency-preserving swap of adjective–noun pairings. Retrain from paired initializations. Does the effect exceed an equally frequent unrelated swap? Test whether nearest-neighbor distance predicts that signed effect across 30 held-out pairs. This distinguishes geometric similarity from evidence that one example helped another.

<a id="h8"></a>

## 2013 preprint · Szegedy and colleagues | Could a random direction tell the same story?

**Math refresher** [M11](math.md#m11).

Focus on section 3 of [Intriguing properties of neural networks](https://arxiv.org/abs/1312.6199). The unit-analysis experiment is an excellent challenge to modern feature galleries.

Take a vision encoder’s penultimate representations. Sample 50 coordinate axes and 50 random unit directions. For each, show a blinded rater its nine strongest images from a discovery split. Ask for a short label. Test each label on a fresh set of high-scoring and random images, hiding direction type and ranking. Compare agreement and label precision. Then whiten using discovery statistics only and repeat. If the advantage disappears, separate the role of variance from semantic selectivity. A final matched-norm intervention can test whether the most nameable directions actually control the classifier.

**Seminar exit.** Bring one modern figure to a colleague. Explain which assumption from these eight papers it needs, where that assumption might break, and the cheapest experiment that would change your mind.
