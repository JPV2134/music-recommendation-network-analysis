import numpy as np


# Original three-song network
ORIGINAL = np.array([
    [0,   1, 1],
    [0.5, 0, 0],
    [0.5, 0, 0]
])

# Modified network: added recommendation B -> C
MODIFIED = np.array([
    [0,   0.5, 1],
    [0.5, 0,   0],
    [0.5, 0.5, 0]
])


def validate_matrix(P):
    P = np.asarray(P, dtype=float)

    if P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] == 0:
        raise ValueError("Matrix must be nonempty and square.")

    if not np.all(np.isfinite(P)) or np.any(P < 0) or not np.allclose(P.sum(axis=0), 1):
        raise ValueError("Columns must contain probabilities summing to one.")

    return P


def probability_history(P, start, steps):
    P = validate_matrix(P)
    n = len(P)

    if not 0 <= start < n or steps < 0:
        raise ValueError("Invalid starting song or step count.")

    x = np.eye(n)[:, start]
    history = [x.copy()]

    for _ in range(steps):
        x = P @ x
        history.append(x.copy())

    return np.array(history)


def stationary_distribution(P):
    P = validate_matrix(P)
    n = len(P)

    A = np.vstack((P - np.eye(n), np.ones(n)))
    b = np.append(np.zeros(n), 1)

    if np.linalg.matrix_rank(A) < n:
        raise ValueError("Stationary distribution is not unique.")

    pi = np.linalg.lstsq(A, b, rcond=None)[0]

    return pi


def eigenvalues(P):
    return np.linalg.eigvals(validate_matrix(P))


def random_exploration(P, alpha):
    P = validate_matrix(P)

    if not 0 <= alpha <= 1:
        raise ValueError("Exploration must be between zero and one.")

    U = np.ones_like(P) / len(P)

    return (1 - alpha) * P + alpha * U