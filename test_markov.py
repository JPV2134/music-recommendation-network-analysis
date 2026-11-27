import numpy as np

from markov import (
    ORIGINAL,
    MODIFIED,
    probability_history,
    stationary_distribution,
    eigenvalues,
    random_exploration
)


def test_original_five_steps():
    history = probability_history(ORIGINAL, 0, 5)

    assert np.allclose(
        history[-1],
        [0, 0.5, 0.5]
    )


def test_modified_five_steps():
    history = probability_history(MODIFIED, 0, 5)

    assert np.allclose(
        history[-1],
        [3/8, 9/32, 11/32]
    )


def test_stationary_distributions():
    cases = [
        (ORIGINAL, [0.5, 0.25, 0.25]),
        (MODIFIED, [4/9, 2/9, 1/3])
    ]

    for P, expected in cases:
        pi = stationary_distribution(P)

        assert np.allclose(pi, expected)
        assert np.allclose(P @ pi, pi)
        assert np.isclose(pi.sum(), 1)


def test_original_oscillation():
    history = probability_history(ORIGINAL, 0, 100)

    assert np.allclose(history[-1], [1, 0, 0])
    assert np.allclose(history[-2], [0, 0.5, 0.5])


def test_modified_convergence():
    for start in range(3):
        history = probability_history(MODIFIED, start, 100)
        pi = stationary_distribution(MODIFIED)

        assert np.allclose(history[-1], pi)


def test_eigenvalues():
    original_values = np.sort_complex(eigenvalues(ORIGINAL))
    modified_values = np.sort_complex(eigenvalues(MODIFIED))

    assert np.allclose(original_values, [-1, 0, 1])
    assert np.allclose(
        modified_values,
        [-0.5, -0.5, 1],
        atol=1e-7
    )


def test_random_exploration():
    P = random_exploration(ORIGINAL, 0.15)

    assert np.allclose(P.sum(axis=0), 1)
    assert np.all(P > 0)

    for start in range(3):
        history = probability_history(P, start, 100)
        pi = stationary_distribution(P)

        assert np.allclose(history[-1], pi)