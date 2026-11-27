import numpy as np

from markov import validate_matrix


def simulate_walks(P, start, steps, trials=10000, seed=42):

    P = validate_matrix(P)

    n = len(P)

    if not 0 <= start < n:
        raise ValueError("Invalid starting song.")

    if steps < 0 or trials < 1:
        raise ValueError("Invalid number of steps or trials.")

    rng = np.random.default_rng(seed)

    # Every listener begins at the same song
    states = np.full(trials, start, dtype=int)

    history = np.zeros((steps + 1, n))

    visit_counts = np.bincount(
        states,
        minlength=n
    )

    history[0] = visit_counts / trials

    for t in range(1, steps + 1):

        next_states = np.empty_like(states)

        for song in range(n):

            mask = states == song

            count = np.count_nonzero(mask)

            if count > 0:

                next_states[mask] = rng.choice(
                    n,
                    size=count,
                    p=P[:, song]
                )

        states = next_states

        counts = np.bincount(
            states,
            minlength=n
        )

        history[t] = counts / trials

        visit_counts += counts

    return {
        "history": history,
        "final_distribution": history[-1],
        "visit_distribution": (
            visit_counts / (trials * (steps + 1))
        )
    }


def simulation_error(theoretical, experimental):

    return float(
        np.linalg.norm(
            np.asarray(theoretical)
            - np.asarray(experimental)
        )
    )


def expected_visit_distribution(history):

    return np.mean(
        history,
        axis=0
    )