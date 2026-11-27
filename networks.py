import numpy as np


SONGS = {
    "A": {"name": "Midnight City Lights", "genre": "Pop"},
    "B": {"name": "Golden Hour", "genre": "Pop"},
    "C": {"name": "Urban Echoes", "genre": "Hip-Hop"},
    "D": {"name": "City Rhythm", "genre": "Hip-Hop"},
    "E": {"name": "Noche Latina", "genre": "Latin"},
    "F": {"name": "Bajo las Estrellas", "genre": "Latin"},
    "G": {"name": "After Hours", "genre": "EDM"},
    "H": {"name": "Neon Horizon", "genre": "EDM"}
}


GENRE_COLORS = {
    "Pop": "#3B82F6",
    "Hip-Hop": "#A855F7",
    "Latin": "#10B981",
    "EDM": "#F59E0B"
}


BASELINE_EDGES = [
    ("A", "B"),
    ("B", "A"),
    ("B", "C"),
    ("C", "D"),
    ("D", "C"),
    ("D", "H"),
    ("E", "F"),
    ("F", "E"),
    ("E", "A"),
    ("G", "H"),
    ("H", "G"),
    ("G", "F"),
    ("B", "G"),
    ("G", "E")
]


def build_transition_matrix(nodes, edges):
    n = len(nodes)
    index = {node: i for i, node in enumerate(nodes)}

    P = np.zeros((n, n))

    for source, target in edges:
        P[index[target], index[source]] = 1

    for j in range(n):
        total = P[:, j].sum()

        if total == 0:
            P[j, j] = 1
        else:
            P[:, j] /= total

    return P


def get_scenario(name):
    edges = BASELINE_EDGES.copy()

    if name == "Added Cross-Genre Link":
        edges.append(("C", "F"))

    elif name == "Removed Cross-Genre Link":
        edges.remove(("B", "C"))

    elif name == "Popularity Bias":
        for source in ["A", "C", "D", "H"]:
            edges.append((source, "F"))

    return edges


def genre_distribution(probabilities):
    totals = {}

    for song, probability in zip(SONGS, probabilities):
        genre = SONGS[song]["genre"]

        totals[genre] = (
            totals.get(genre, 0) + probability
        )

    return totals