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


from networks import (
    SONGS,
    BASELINE_EDGES,
    build_transition_matrix,
    get_scenario,
    genre_distribution
)


def test_expanded_matrix():

    P = build_transition_matrix(
        list(SONGS),
        BASELINE_EDGES
    )

    assert P.shape == (8, 8)
    assert np.all(P >= 0)
    assert np.allclose(P.sum(axis=0), 1)


def test_expanded_stationary_distribution():

    P = build_transition_matrix(
        list(SONGS),
        BASELINE_EDGES
    )

    pi = stationary_distribution(P)

    expected = np.array([
        3, 3, 2, 2, 4, 3, 3, 2
    ]) / 22

    assert np.allclose(pi, expected)
    assert np.allclose(P @ pi, pi)
    assert np.isclose(pi.sum(), 1)


def test_expanded_convergence():

    P = build_transition_matrix(
        list(SONGS),
        BASELINE_EDGES
    )

    pi = stationary_distribution(P)

    for start in range(8):

        history = probability_history(
            P,
            start,
            200
        )

        assert np.allclose(history[-1], pi)


def test_added_recommendation():

    edges = get_scenario(
        "Added Cross-Genre Link"
    )

    P = build_transition_matrix(
        list(SONGS),
        edges
    )

    assert ("C", "F") in edges
    assert np.isclose(P[5, 2], 0.5)
    assert np.allclose(P.sum(axis=0), 1)


def test_genre_probabilities():

    P = build_transition_matrix(
        list(SONGS),
        BASELINE_EDGES
    )

    pi = stationary_distribution(P)

    totals = genre_distribution(pi)

    assert np.isclose(sum(totals.values()), 1)
    assert len(totals) == 4


def test_no_outgoing_recommendations():

    P = build_transition_matrix(
        ["A", "B"],
        [("A", "B")]
    )

    assert np.isclose(P[1, 1], 1)
    assert np.allclose(P.sum(axis=0), 1)


def test_expanded_random_exploration():

    P = build_transition_matrix(
        list(SONGS),
        BASELINE_EDGES
    )

    P = random_exploration(P, 1)

    assert np.allclose(
        P,
        np.ones((8, 8)) / 8
    )

    assert np.allclose(
        stationary_distribution(P),
        np.ones(8) / 8
    )

from simulation import (
    simulate_walks,
    simulation_error,
    expected_visit_distribution
)


def test_simulation_initial_state():

    result = simulate_walks(
        ORIGINAL,
        start=0,
        steps=0,
        trials=1000
    )

    assert np.allclose(
        result["final_distribution"],
        [1, 0, 0]
    )


def test_simulation_probability_sum():

    result = simulate_walks(
        MODIFIED,
        start=0,
        steps=20,
        trials=1000
    )

    assert np.allclose(
        result["history"].sum(axis=1),
        1
    )

    assert np.isclose(
        result["visit_distribution"].sum(),
        1
    )


def test_simulation_original_periodicity():

    result = simulate_walks(
        ORIGINAL,
        start=0,
        steps=10,
        trials=1000
    )

    assert np.allclose(
        result["final_distribution"],
        [1, 0, 0]
    )


def test_simulation_matches_theory():

    theoretical = probability_history(
        MODIFIED,
        0,
        20
    )[-1]

    result = simulate_walks(
        MODIFIED,
        start=0,
        steps=20,
        trials=20000,
        seed=42
    )

    error = simulation_error(
        theoretical,
        result["final_distribution"]
    )

    assert error < 0.03


def test_simulation_reproducibility():

    first = simulate_walks(
        MODIFIED, 0, 10, 1000, 42
    )

    second = simulate_walks(
        MODIFIED, 0, 10, 1000, 42
    )

    assert np.array_equal(
        first["history"],
        second["history"]
    )


def test_average_visit_distribution():

    theoretical = probability_history(
        ORIGINAL,
        0,
        99
    )

    average = expected_visit_distribution(
        theoretical
    )

    assert np.allclose(
        average,
        [0.5, 0.25, 0.25]
    )


def test_zero_simulation_error():

    probabilities = [0.5, 0.25, 0.25]

    assert simulation_error(
        probabilities,
        probabilities
    ) == 0