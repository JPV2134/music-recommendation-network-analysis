import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from pathlib import Path

from markov import (
    ORIGINAL,
    MODIFIED,
    probability_history,
    stationary_distribution,
    eigenvalues,
    random_exploration
)

from networks import (
    SONGS,
    BASELINE_EDGES,
    build_transition_matrix,
    get_scenario,
    genre_distribution
)

from simulation import (
    simulate_walks,
    simulation_error
)


# Research configuration

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(exist_ok=True)

NODES = list(SONGS)
STEPS = 100

SCENARIOS = [
    "Baseline",
    "Added Cross-Genre Link",
    "Removed Cross-Genre Link",
    "Popularity Bias"
]

COLORS = [
    "#2563EB",
    "#7C3AED",
    "#059669",
    "#D97706"
]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def save_table(df, name):

    df.to_csv(
        RESULTS / f"{name}.csv",
        index=False
    )


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        RESULTS / f"{name}.png",
        bbox_inches="tight"
    )

    plt.close(fig)


# EXPERIMENT 1
# Convergence and oscillation

def experiment_1():

    print("\nExperiment 1: Convergence and Oscillation")

    rows = []
    spectral_rows = []

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4),
        sharey=True
    )

    for ax, (name, P) in zip(
        axes,
        [
            ("Original", ORIGINAL),
            ("Modified", MODIFIED)
        ]
    ):

        history = probability_history(
            P, 0, STEPS
        )

        pi = stationary_distribution(P)

        for t, distribution in enumerate(history):

            rows.append({
                "Network": name,
                "Step": t,
                "A": distribution[0],
                "B": distribution[1],
                "C": distribution[2],
                "Distance to Stationarity":
                    np.linalg.norm(distribution - pi)
            })

        for value in eigenvalues(P):

            spectral_rows.append({
                "Network": name,
                "Real Part": value.real,
                "Imaginary Part": value.imag,
                "Magnitude": abs(value)
            })

        for i, song in enumerate(["A", "B", "C"]):

            ax.plot(
                range(21),
                history[:21, i],
                label=f"Song {song}",
                color=COLORS[i],
                marker="o",
                markersize=3
            )

        ax.set_title(f"{name} Network")
        ax.set_xlabel("Transitions")
        ax.set_ylim(0, 1.05)
        ax.legend()

    axes[0].set_ylabel("Listening Probability")

    save_table(
        pd.DataFrame(rows),
        "01_convergence"
    )

    save_table(
        pd.DataFrame(spectral_rows),
        "01_eigenvalues"
    )

    save_figure(
        fig,
        "01_convergence"
    )


# EXPERIMENT 2
# Starting-song sensitivity

def experiment_2():

    print("\nExperiment 2: Starting-Song Sensitivity")

    P8 = build_transition_matrix(
        NODES,
        BASELINE_EDGES
    )

    cases = [
        ("Original", ORIGINAL),
        ("Modified", MODIFIED),
        ("Eight-Song Baseline", P8)
    ]

    rows = []

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 4),
        sharey=True
    )

    for ax, (name, P) in zip(axes, cases):

        pi = stationary_distribution(P)

        for start in range(len(P)):

            history = probability_history(
                P, start, STEPS
            )

            distances = np.linalg.norm(
                history - pi,
                axis=1
            )

            song = chr(65 + start)

            for t in [1, 5, 10, 20, 50, 100]:

                rows.append({
                    "Network": name,
                    "Starting Song": song,
                    "Transitions": t,
                    "Distance to Stationarity":
                        distances[t]
                })

            ax.plot(
                distances[:51],
                label=song
            )

        ax.set_title(name)
        ax.set_xlabel("Transitions")
        ax.legend(fontsize=8)

    axes[0].set_ylabel(
        "Euclidean Distance to Stationarity"
    )

    save_table(
        pd.DataFrame(rows),
        "02_starting_song"
    )

    save_figure(
        fig,
        "02_starting_song"
    )


# EXPERIMENT 3
# Sensitivity to recommendation changes

def experiment_3():

    print("\nExperiment 3: Recommendation Changes")

    baseline_P = build_transition_matrix(
        NODES,
        BASELINE_EDGES
    )

    baseline_pi = stationary_distribution(
        baseline_P
    )

    song_rows = []
    genre_rows = []
    network_rows = []

    for scenario in SCENARIOS:

        edges = get_scenario(scenario)

        P = build_transition_matrix(
            NODES,
            edges
        )

        pi = stationary_distribution(P)

        G = nx.DiGraph()
        G.add_nodes_from(NODES)
        G.add_edges_from(edges)

        connected = nx.is_strongly_connected(G)

        network_rows.append({
            "Scenario": scenario,
            "Links": len(edges),
            "Strongly Connected": connected,
            "Aperiodic": (
                nx.is_aperiodic(G)
                if connected else "Not assessed"
            ),
            "Nullity": (
                len(P) - np.linalg.matrix_rank(
                    P - np.eye(len(P))
                )
            ),
            "Ranking Distance":
                np.linalg.norm(pi - baseline_pi),
            "Stationary Residual":
                np.linalg.norm(P @ pi - pi)
        })

        for i, song in enumerate(NODES):

            song_rows.append({
                "Scenario": scenario,
                "Song": song,
                "Name": SONGS[song]["name"],
                "Genre": SONGS[song]["genre"],
                "Probability": pi[i],
                "Change (pp)":
                    (pi[i] - baseline_pi[i]) * 100
            })

        for genre, probability in (
            genre_distribution(pi).items()
        ):

            genre_rows.append({
                "Scenario": scenario,
                "Genre": genre,
                "Probability": probability
            })

    song_df = pd.DataFrame(song_rows)
    genre_df = pd.DataFrame(genre_rows)

    save_table(song_df, "03_song_rankings")
    save_table(genre_df, "03_genre_rankings")

    save_table(
        pd.DataFrame(network_rows),
        "03_network_properties"
    )

    song_pivot = song_df.pivot(
        index="Song",
        columns="Scenario",
        values="Probability"
    )[SCENARIOS]

    ax = song_pivot.plot(
        kind="bar",
        figsize=(12, 5),
        color=COLORS
    )

    ax.set_title(
        "Effect of Recommendation Changes on Song Rankings"
    )

    ax.set_ylabel("Stationary Probability")
    ax.tick_params(axis="x", rotation=0)

    save_figure(
        ax.get_figure(),
        "03_song_rankings"
    )

    genre_pivot = genre_df.pivot(
        index="Genre",
        columns="Scenario",
        values="Probability"
    )[SCENARIOS]

    ax = genre_pivot.plot(
        kind="bar",
        figsize=(11, 5),
        color=COLORS
    )

    ax.set_title(
        "Long-Run Genre Exposure by Network Scenario"
    )

    ax.set_ylabel("Stationary Probability")
    ax.tick_params(axis="x", rotation=0)

    save_figure(
        ax.get_figure(),
        "03_genre_rankings"
    )

    print(
        genre_pivot.round(4).to_string()
    )


# EXPERIMENT 4
# Random exploration and genre concentration

def experiment_4():

    print("\nExperiment 4: Random Exploration")

    rows = []

    for scenario in SCENARIOS:

        P = build_transition_matrix(
            NODES,
            get_scenario(scenario)
        )

        for alpha in np.linspace(0, 1, 21):

            Q = random_exploration(P, alpha)

            pi = stationary_distribution(Q)

            genres = genre_distribution(pi)

            g = np.array(
                list(genres.values())
            )

            # Distance from equal genre exposure
            imbalance = np.linalg.norm(
                g - np.ones(4) / 4
            )

            # Remove the stationary eigenvalue
            values = eigenvalues(Q)

            stationary_index = np.argmin(
                np.abs(values - 1)
            )

            remaining = np.delete(
                values,
                stationary_index
            )

            slem = np.max(np.abs(remaining))

            rows.append({
                "Scenario": scenario,
                "Exploration": alpha,
                "Pop": genres["Pop"],
                "Hip-Hop": genres["Hip-Hop"],
                "Latin": genres["Latin"],
                "EDM": genres["EDM"],
                "Genre Imbalance": imbalance,
                "SLEM": slem
            })

    df = pd.DataFrame(rows)

    save_table(df, "04_random_exploration")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for i, scenario in enumerate(SCENARIOS):

        subset = df[
            df["Scenario"] == scenario
        ]

        axes[0].plot(
            subset["Exploration"],
            subset["Genre Imbalance"],
            label=scenario,
            color=COLORS[i]
        )

        axes[1].plot(
            subset["Exploration"],
            subset["SLEM"],
            label=scenario,
            color=COLORS[i]
        )

    axes[0].set_title("Genre Exposure Imbalance")
    axes[0].set_ylabel("Distance from Equal Exposure")

    axes[1].set_title("Nonstationary Eigenvalue Magnitude")
    axes[1].set_ylabel("SLEM")

    for ax in axes:

        ax.set_xlabel("Random Exploration Probability")
        ax.legend(fontsize=8)

    save_figure(
        fig,
        "04_random_exploration"
    )


# EXPERIMENT 5
# Monte Carlo accuracy

def experiment_5():

    print("\nExperiment 5: Monte Carlo Accuracy")

    P = build_transition_matrix(
        NODES,
        BASELINE_EDGES
    )

    steps = 50
    trials_list = [100, 1000, 10000, 100000]
    seeds = range(42, 52)

    theoretical = probability_history(
        P, 0, steps
    )[-1]

    rows = []

    for trials in trials_list:

        for seed in seeds:

            result = simulate_walks(
                P,
                start=0,
                steps=steps,
                trials=trials,
                seed=seed
            )

            error = simulation_error(
                theoretical,
                result["final_distribution"]
            )

            rows.append({
                "Listeners": trials,
                "Seed": seed,
                "Steps": steps,
                "Euclidean Error": error,
                "Squared Error": error ** 2
            })

        print(
            f"Completed 10 repetitions "
            f"with {trials:,} listeners"
        )

    df = pd.DataFrame(rows)

    summary = df.groupby(
        "Listeners"
    ).agg(
        Mean_Error=("Euclidean Error", "mean"),
        Std_Error=("Euclidean Error", "std"),
        Mean_Squared_Error=("Squared Error", "mean")
    ).reset_index()

    summary["RMSE"] = np.sqrt(
        summary["Mean_Squared_Error"]
    )

    summary["Theoretical_RMSE"] = np.sqrt(
        (1 - np.sum(theoretical ** 2))
        / summary["Listeners"]
    )

    save_table(df, "05_simulation_raw")
    save_table(summary, "05_simulation_summary")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.loglog(
        summary["Listeners"],
        summary["RMSE"],
        marker="o",
        color=COLORS[0],
        label="Observed RMSE"
    )

    ax.loglog(
        summary["Listeners"],
        summary["Theoretical_RMSE"],
        linestyle="--",
        color=COLORS[2],
        label="Theoretical RMSE"
    )

    ax.set_xlabel("Number of Simulated Listeners")
    ax.set_ylabel("Root Mean Squared Euclidean Error")
    ax.set_title("Monte Carlo Error vs. Sample Size")

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "05_simulation_accuracy"
    )

    print(summary.round(6).to_string(index=False))


# Run every experiment

def main():

    print("=" * 55)
    print("MUSICRANK - RESEARCH EXPERIMENTS")
    print("=" * 55)

    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()

    print("\nAll experiments completed.")
    print(f"Results saved to: {RESULTS}")


if __name__ == "__main__":
    main()