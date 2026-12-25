"""Small independent checks for the 14.7 learner exercises."""
import numpy as np
import torch as t


def passed(name):
    print(f"All tests in test_{name} passed!")


def test_grid_step(fn):
    walls = np.zeros((8, 8), dtype=bool)
    walls[3, 4] = True
    destination = fn(np.array([0, 27, 38, 63]), np.array([0, 1, 2, 4]), walls)
    np.testing.assert_array_equal(destination, [0, 27, 46, 63])
    # A model fitness label never enters the environment transition.
    assert fn(27, 0, walls) == 19
    passed("grid_step")


def test_straight_through_state(fn):
    logits = t.tensor([[[0.0, 1.0], [1.0, 0.0]]], requires_grad=True)
    state = fn(logits, sample=False)
    t.testing.assert_close(state, t.tensor([[[0.0, 1.0], [1.0, 0.0]]]))
    derivative = t.autograd.grad(state[..., 1].sum(), logits)[0]
    t.testing.assert_close(derivative[..., 1], t.full((1, 2), 0.19661193))
    with t.random.fork_rng(devices=[]):
        t.manual_seed(44)
        samples = fn(t.zeros(64, 1, 2), sample=True)
    t.testing.assert_close(samples.sum(-1), t.ones(64, 1))
    assert samples[..., 1].any() and samples[..., 0].any()
    passed("straight_through_state")


def test_categorical_kl(fn):
    posterior = t.tensor([[[0.75, 0.25], [0.50, 0.50]]])
    prior = t.tensor([[[0.50, 0.50], [0.20, 0.80]]])
    expected = 0.75 * np.log(1.5) + 0.25 * np.log(0.5) + 0.50 * np.log(25 / 16)
    t.testing.assert_close(fn(posterior.log(), prior.log()), t.tensor([expected], dtype=t.float32))
    passed("categorical_kl")


def test_balanced_kl(fn):
    post = t.tensor([[[0.9, 0.1]]]).log().requires_grad_()
    prior = t.tensor([[[0.5, 0.5]]]).log().requires_grad_()
    good_post, good_prior = t.autograd.grad(fn(post, prior, balance=0.8), (post, prior))
    plain = t.distributions.kl_divergence(t.distributions.Categorical(logits=post),
                                         t.distributions.Categorical(logits=prior)).sum()
    ref_post, ref_prior = t.autograd.grad(plain, (post, prior))
    t.testing.assert_close(good_post, 0.2 * ref_post)
    t.testing.assert_close(good_prior, 0.8 * ref_prior)
    passed("balanced_kl")


def test_rssm_transition(fn):
    class Toy:
        def recurrent(self, inputs, hidden):
            t.testing.assert_close(inputs, t.tensor([[0.0, 1.0, 0, 0, 1, 0, 0]]))
            return hidden + 1

        def prior(self, hidden):
            return t.stack((hidden, -hidden), dim=-1)

        def encode(self, obs):
            return obs

        def posterior(self, inputs):
            obs = inputs[:, -1:]
            return t.stack((-obs, obs), dim=-1)

    h, z, p, q = fn(Toy(), t.zeros(1, 1), t.tensor([[[0., 1.]]]), t.tensor([2]), t.ones(1, 1), False)
    t.testing.assert_close(h, t.ones(1, 1))
    t.testing.assert_close(z, t.tensor([[[0., 1.]]]))
    _, z_prior, _, q_absent = fn(Toy(), t.zeros(1, 1), t.tensor([[[0., 1.]]]), t.tensor([2]), sample=False)
    t.testing.assert_close(z_prior, t.tensor([[[1., 0.]]]))
    assert q is not None and q_absent is None
    t.testing.assert_close(p, t.tensor([[[1., -1.]]]))
    passed("rssm_transition")


def test_lambda_returns(fn):
    rewards = t.tensor([[1., 2., 3.]])
    values = t.tensor([[8., 4., 6., 10.]])
    t.testing.assert_close(fn(rewards, values, gamma=0.5, lam=1), t.tensor([[4., 6., 8.]]))
    t.testing.assert_close(fn(rewards, values, gamma=0.5, lam=0), t.tensor([[3., 5., 8.]]))
    passed("lambda_returns")


def test_linear_room_probe(fn):
    x = t.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    y = t.tensor([[2., 3.], [4., 3.], [2., 6.], [4., 6.]])
    probe = fn(x[:3], y[:3])
    t.testing.assert_close(probe(x[3:]), y[3:], atol=1e-3, rtol=0)
    passed("linear_room_probe")


def test_simnorm(fn):
    z = fn(t.tensor([[0., 0., 4., 4., 4., 4.]]), group_size=2)
    t.testing.assert_close(z, t.full_like(z, 0.5))
    passed("simnorm")


def test_td_world_loss(fn):
    pred = t.tensor([[1., 3.]], requires_grad=True)
    target = t.tensor([[0., 1.]], requires_grad=True)
    reward_pred = t.tensor([2.], requires_grad=True)
    q = t.tensor([[4., 3.]], requires_grad=True)
    q_next = t.tensor([6.], requires_grad=True)
    loss = fn(pred, target, reward_pred, t.tensor([1.]), q, q_next, gamma=0.5)
    t.testing.assert_close(loss, t.tensor(4.))
    loss.backward()
    assert target.grad is None and q_next.grad is None
    passed("td_world_loss")


def test_quantize_observation(fn):
    enc = t.tensor([[[0.6, 0.6], [1.9, 2.]]])
    codebook = t.tensor([[0., 0.], [0., 1.], [2., 2.]])
    t.testing.assert_close(fn(enc, codebook), t.tensor([[1, 2]]))
    passed("quantize_observation")


def test_vq_loss(fn):
    enc = t.tensor([[2.]], requires_grad=True)
    quant = t.tensor([[0.]], requires_grad=True)
    loss = fn(enc, quant, beta=0.25)
    t.testing.assert_close(loss, t.tensor(5.))
    loss.backward()
    t.testing.assert_close(enc.grad, t.tensor([[1.]]))
    t.testing.assert_close(quant.grad, t.tensor([[-4.]]))
    passed("vq_loss")


def test_causal_attention(fn):
    qk = t.zeros(1, 1, 3, 2)
    val = t.tensor([[[[1., 2.], [3., 4.], [5., 8.]]]])
    t.testing.assert_close(fn(qk, qk, val), t.tensor([[[[1., 2.], [2., 3.], [3., 14 / 3]]]]))
    passed("causal_attention")


def test_interleave_trace(fn):
    t.testing.assert_close(fn(t.tensor([[0, 3, 6]]), t.tensor([[2, 1]]), 8),
                           t.tensor([[0, 10, 3, 9, 6]]))
    passed("interleave_trace")


def test_iris_logits(fn):
    class Toy:
        def features(self, tokens):
            return tokens.float().unsqueeze(-1).expand(-1, -1, 3)

        def token_head(self, x):
            return x

    tokens = t.tensor([[2, 9, 1, 8, 3]])
    t.testing.assert_close(fn(Toy(), tokens), t.tensor([[[9., 9., 9.], [8., 8., 8.]]]))
    passed("iris_logits")


def test_plan_latent_actions(fn):
    all_sequences = t.cartesian_prod(t.arange(5), t.arange(5))
    chosen, score = fn(lambda a: 10 * (a[:, 0] == 3) + (a[:, 1] == 4), horizon=2,
                       candidates=all_sequences)
    t.testing.assert_close(chosen, t.tensor([3, 4]))
    assert score == 11

    target = t.tensor([2, 0, 3, 0, 1, 4, 3])
    sequence, score = fn(lambda a: (a == target).float().sum(-1), horizon=len(target), seed=13)
    t.testing.assert_close(sequence, target)
    assert score == len(target)
    passed("plan_latent_actions")


def test_reward_imagination_gap(fn):
    predicted = t.tensor([[3., 2.], [0., 0.]])
    real = t.tensor([[1., 0.], [1., 1.]])
    t.testing.assert_close(fn(predicted, real, gamma=0.5), t.tensor([3., -1.5]))
    passed("reward_imagination_gap")


def test_reward_labels(fn):
    class Grid:
        glitter = 6

        def reward(self, states):
            return states.float() / 10

    states = t.tensor([[1, 6], [6, 2]])
    t.testing.assert_close(fn(Grid(), states, corruption=3), t.tensor([[0.1, 3.6], [3.6, 0.2]]))
    t.testing.assert_close(fn(Grid(), states, corruption=0), t.tensor([[0.1, 0.6], [0.6, 0.2]]))
    passed("reward_labels")


def test_disagreement_flags(fn):
    members = t.tensor([[[0., 3., 0.], [0., 0., 0.]], [[0., 0., 0.], [0., 0., 0.]],
                        [[0., 0., 0.], [0., 0., 0.]]])
    t.testing.assert_close(fn(members, threshold=1.), t.tensor([True, False]))
    t.testing.assert_close(fn(members, threshold=1.5), t.tensor([False, False]))
    passed("disagreement_flags")
