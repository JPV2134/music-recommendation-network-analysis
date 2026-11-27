from research import render_research

import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import plotly.express as px

from simulation import (
    simulate_walks,
    simulation_error,
    expected_visit_distribution
)

from markov import (
    probability_history,
    stationary_distribution,
    eigenvalues,
    random_exploration
)

from networks import (
    SONGS,
    GENRE_COLORS,
    BASELINE_EDGES,
    build_transition_matrix,
    get_scenario,
    genre_distribution
)

from visualization import draw_network


st.set_page_config(
    page_title="MusicRank",
    page_icon="🎵",
    layout="wide"
)


# Project information

st.title("🎵 MusicRank")
st.subheader("The Math Behind Your Next Song")

st.caption(
    "Columbia University | MATH UN2015 | Fall 2026 | Group 11"
)

st.write("Juan Pablo Vega Rojas | Aviv Dankner | David Li")

st.divider()


# Sidebar settings

st.sidebar.header("Experiment Settings")

network_type = st.sidebar.selectbox(
    "Network Size",
    [
        "Original Three-Song Network",
        "Expanded Eight-Song Network"
    ],
    index=1
)


# Network selection

if network_type == "Original Three-Song Network":

    song_info = {
        "A": {"name": "Song A", "genre": "Pop"},
        "B": {"name": "Song B", "genre": "Hip-Hop"},
        "C": {"name": "Song C", "genre": "Latin"}
    }

    scenario = st.sidebar.selectbox(
        "Network Scenario",
        ["Original", "Modified"]
    )

    baseline_edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "A"),
        ("C", "A")
    ]

    edges = baseline_edges.copy()

    if scenario == "Modified":
        edges.append(("B", "C"))

else:

    song_info = SONGS

    scenario = st.sidebar.selectbox(
        "Network Scenario",
        [
            "Baseline",
            "Added Cross-Genre Link",
            "Removed Cross-Genre Link",
            "Popularity Bias"
        ]
    )

    baseline_edges = BASELINE_EDGES.copy()

    edges = get_scenario(scenario)


nodes = list(song_info.keys())

n = len(nodes)


# Custom recommendation links

st.sidebar.divider()

st.sidebar.subheader("Customize Recommendations")

customize = st.sidebar.checkbox(
    "Edit recommendation links"
)

if customize:

    selected_source = st.sidebar.selectbox(
        "Song to edit",
        nodes
    )

    current_targets = [
        target
        for source, target in edges
        if source == selected_source
    ]

    new_targets = st.sidebar.multiselect(
        "Recommended songs",
        nodes,
        default=current_targets,
        key=f"{network_type}-{scenario}-{selected_source}"
    )

    edges = [
        (source, target)
        for source, target in edges
        if source != selected_source
    ]

    edges.extend([
        (selected_source, target)
        for target in new_targets
    ])


# Experiment parameters

st.sidebar.divider()

starting_song = st.sidebar.selectbox(
    "Starting Song",
    nodes,
    format_func=lambda node: (
        f"{node} - {song_info[node]['name']}"
    )
)

steps = st.sidebar.slider(
    "Number of Transitions",
    min_value=1,
    max_value=200,
    value=50
)

alpha = st.sidebar.slider(
    "Random Exploration Probability",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05
)

st.sidebar.caption(
    "Random exploration allows a listener to jump "
    "uniformly to any song."
)


# Mathematical calculations

P = build_transition_matrix(nodes, edges)

P = random_exploration(P, alpha)

baseline_P = build_transition_matrix(
    nodes,
    baseline_edges
)

baseline_P = random_exploration(
    baseline_P,
    alpha
)

start = nodes.index(starting_song)

history = probability_history(
    P,
    start,
    steps
)

values = eigenvalues(P)

try:
    pi = stationary_distribution(P)
except ValueError:
    pi = None

baseline_pi = stationary_distribution(baseline_P)


# Network properties

G = nx.DiGraph()

G.add_nodes_from(nodes)

for j, source in enumerate(nodes):
    for i, target in enumerate(nodes):

        if P[i, j] > 0:
            G.add_edge(source, target)

strongly_connected = nx.is_strongly_connected(G)

aperiodic = (
    nx.is_aperiodic(G)
    if strongly_connected
    else None
)


# Overview

col1, col2, col3, col4 = st.columns(4)

col1.metric("Songs", n)

col2.metric("Recommendation Links", len(edges))

col3.metric("Transitions", steps)

col4.metric("Random Exploration", f"{alpha:.0%}")


# Application tabs

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Network",
    "Probability Evolution",
    "Rankings",
    "Linear Algebra",
    "Verification",
    "Monte Carlo Simulation",
    "Research Findings"
])


# TAB 1: Recommendation network

with tab1:

    st.header("Recommendation Network")

    graph_col, info_col = st.columns([2, 1])

    with graph_col:

        displayed_edges = edges.copy()

        for j, node in enumerate(nodes):

            if not any(
                source == node
                for source, target in edges
            ):
                displayed_edges.append((node, node))

        fig = draw_network(
            nodes,
            displayed_edges,
            song_info,
            history[-1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Arrows represent recommendation links, not "
            "additional random-exploration transitions. "
            "Node size represents current listening probability."
        )

    with info_col:

        st.subheader("Song Information")

        for node in nodes:

            name = song_info[node]["name"]
            genre = song_info[node]["genre"]

            st.write(f"**{node} — {name}**")
            st.caption(genre)

    st.subheader("Recommendation Connections")

    edge_df = pd.DataFrame(
        edges,
        columns=["Source Song", "Recommended Song"]
    )

    st.dataframe(edge_df)

    if strongly_connected:

        st.success(
            "Every song is reachable from every other song "
            "in the effective transition network."
        )

    else:

        st.warning(
            "Some songs cannot be reached from certain "
            "starting songs."
        )


# TAB 2: Probability evolution

with tab2:

    st.header("Probability Evolution")

    st.latex(r"x_t=P^tx_0")

    history_df = pd.DataFrame(
        history,
        columns=nodes
    )

    history_df.index.name = "Transition"

    fig = px.line(
        history_df,
        labels={
            "value": "Listening Probability",
            "variable": "Song"
        }
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.05]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        f"Distribution After {steps} Transitions"
    )

    current_df = pd.DataFrame({
        "Song": nodes,
        "Name": [
            song_info[node]["name"]
            for node in nodes
        ],
        "Genre": [
            song_info[node]["genre"]
            for node in nodes
        ],
        "Probability": history[-1]
    })

    fig = px.bar(
        current_df,
        x="Song",
        y="Probability",
        color="Genre",
        color_discrete_map=GENRE_COLORS,
        hover_data=["Name"]
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.download_button(
        "Download Probability History",
        history_df.to_csv(),
        file_name="probability_history.csv",
        mime="text/csv"
    )


# TAB 3: Stationary rankings

with tab3:

    st.header("Long-Run Song Rankings")

    st.latex(r"P\pi=\pi")

    if pi is None:

        st.warning(
            "This network has no unique stationary "
            "distribution. Try restoring a recommendation "
            "or introducing random exploration."
        )

    else:

        ranking_df = pd.DataFrame({
            "Song": nodes,
            "Name": [
                song_info[node]["name"]
                for node in nodes
            ],
            "Genre": [
                song_info[node]["genre"]
                for node in nodes
            ],
            "Stationary Probability": pi,
            "Baseline Probability": baseline_pi
        })

        ranking_df["Change (pp)"] = (
            (pi - baseline_pi) * 100
        )

        ranking_df = ranking_df.sort_values(
            "Stationary Probability",
            ascending=False
        )

        fig = px.bar(
            ranking_df,
            x="Song",
            y=[
                "Baseline Probability",
                "Stationary Probability"
            ],
            barmode="group",
            title="Baseline vs. Current Network"
        )

        fig.update_yaxes(tickformat=".0%")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            ranking_df.round(4),
            hide_index=True
        )

        if network_type == "Expanded Eight-Song Network":

            st.subheader("Long-Run Exposure by Genre")

            genres = genre_distribution(pi)

            genre_df = pd.DataFrame({
                "Genre": list(genres.keys()),
                "Probability": list(genres.values())
            })

            fig = px.pie(
                genre_df,
                names="Genre",
                values="Probability",
                color="Genre",
                color_discrete_map=GENRE_COLORS,
                hole=0.45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "Download Stationary Rankings",
            ranking_df.to_csv(index=False),
            file_name="stationary_rankings.csv",
            mime="text/csv"
        )


# TAB 4: Linear algebra

with tab4:

    st.header("Transition Matrix")

    st.latex(r"x_{t+1}=Px_t")

    matrix_df = pd.DataFrame(
        P,
        index=nodes,
        columns=nodes
    )

    st.dataframe(matrix_df.round(4))

    st.caption(
        "Columns represent the current song. "
        "Rows represent the next song."
    )

    fig = px.imshow(
        matrix_df,
        text_auto=".2f",
        color_continuous_scale="Blues",
        zmin=0,
        zmax=1,
        aspect="equal"
    )

    fig.update_layout(
        xaxis_title="Current Song",
        yaxis_title="Next Song"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.header("Eigenvalue Analysis")

    st.latex(r"Pv=\lambda v")

    eigenvalue_df = pd.DataFrame({
        "Real Part": values.real,
        "Imaginary Part": values.imag,
        "Magnitude": np.abs(values)
    })

    st.dataframe(
        eigenvalue_df.round(6),
        hide_index=True
    )

    fig = px.scatter(
        eigenvalue_df,
        x="Real Part",
        y="Imaginary Part",
        hover_data=["Magnitude"],
        title="Eigenvalues in the Complex Plane"
    )

    theta = np.linspace(0, 2 * np.pi, 200)

    fig.add_scatter(
        x=np.cos(theta),
        y=np.sin(theta),
        mode="lines",
        name="Unit Circle",
        line=dict(dash="dash")
    )

    fig.update_traces(
        marker=dict(size=11),
        selector=dict(mode="markers")
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1,
        range=[-1.2, 1.2]
    )

    fig.update_xaxes(
        range=[-1.2, 1.2]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Rank and Nullity")

    A = P - np.eye(n)

    rank = np.linalg.matrix_rank(A)

    nullity = n - rank

    st.latex(r"(P-I)\pi=0")

    col1, col2 = st.columns(2)

    col1.metric("Rank of P - I", rank)

    col2.metric("Nullity of P - I", nullity)


# TAB 5: Verification

with tab5:

    st.header("Mathematical Verification")

    if np.allclose(P.sum(axis=0), 1):

        st.success(
            "All transition matrix columns sum to one."
        )

    if np.allclose(history.sum(axis=1), 1):

        st.success(
            "All probability distributions sum to one."
        )

    if pi is not None:

        residual = np.linalg.norm(
            P @ pi - pi
        )

        distance = np.linalg.norm(
            history[-1] - pi
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Stationary Equation Residual",
            f"{residual:.2e}"
        )

        col2.metric(
            "Distance to Stationary Distribution",
            f"{distance:.6f}"
        )

        st.latex(r"\|P\pi-\pi\|_2")

        st.latex(r"\|x_t-\pi\|_2")

        distances = np.linalg.norm(
            history - pi,
            axis=1
        )

        distance_df = pd.DataFrame({
            "Transition": range(steps + 1),
            "Distance": distances
        })

        fig = px.line(
            distance_df,
            x="Transition",
            y="Distance",
            title="Convergence Toward Stationarity"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if strongly_connected and aperiodic:

        st.success(
            "The effective network is strongly connected "
            "and aperiodic. It converges to a unique "
            "stationary distribution from every starting song."
        )

    elif strongly_connected:

        st.warning(
            "The effective network is periodic. "
            "A unique stationary distribution exists, "
            "but fixed-step probabilities may oscillate."
        )

    else:

        st.info(
            "The network is reducible. Convergence and "
            "uniqueness require further analysis."
        )

    st.divider()

    st.subheader("Model Assumptions")

    st.markdown("""
    - Songs and recommendations are synthetic.
    - Listeners choose uniformly among outgoing recommendations.
    - The next song depends only on the current song.
    - Recommendation links remain fixed during an experiment.
    - Songs without outgoing recommendations repeat themselves.
    - Random exploration selects uniformly from all songs.
    """)


st.divider()

st.caption(
    "MusicRank | Columbia University | Linear Algebra and Probability"
)

# TAB 6: Monte Carlo simulation

with tab6:

    st.header("Monte Carlo Simulation")

    st.write(
        "Compare theoretical probabilities obtained "
        "through matrix multiplication with the "
        "observed behavior of simulated listeners."
    )

    col1, col2 = st.columns(2)

    with col1:

        trials = st.select_slider(
            "Number of Simulated Listeners",
            options=[
                100,
                1000,
                5000,
                10000,
                50000,
                100000
            ],
            value=10000
        )

    with col2:

        seed = st.number_input(
            "Random Seed",
            min_value=0,
            value=42,
            step=1
        )

    st.caption(
        f"Starting song: {starting_song} | "
        f"Transitions: {steps} | "
        f"Exploration: {alpha:.0%}"
    )

    @st.cache_data
    def run_simulation(P, start, steps, trials, seed):

        return simulate_walks(
            P,
            start,
            steps,
            trials,
            seed
        )

    result = run_simulation(
        P,
        start,
        steps,
        trials,
        int(seed)
    )

    empirical = result["final_distribution"]

    theoretical = history[-1]

    error = simulation_error(
        theoretical,
        empirical
    )

    max_error = np.max(
        np.abs(theoretical - empirical)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Simulated Listeners",
        f"{trials:,}"
    )

    col2.metric(
        "Euclidean Error",
        f"{error:.6f}"
    )

    col3.metric(
        "Maximum Song Error",
        f"{max_error * 100:.3f} pp"
    )

    st.latex(r"E=\|\hat{x}_t-x_t\|_2")

    comparison_df = pd.DataFrame({
        "Song": nodes,
        "Theoretical": theoretical,
        "Simulated": empirical
    })

    comparison_df["Absolute Error"] = np.abs(
        theoretical - empirical
    )

    fig = px.bar(
        comparison_df,
        x="Song",
        y=["Theoretical", "Simulated"],
        barmode="group",
        title="Theoretical vs. Simulated Final Distribution"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison_df.round(6),
        hide_index=True
    )

    st.divider()

    st.subheader("Average Listening Exposure")

    st.write(
        "This comparison measures the average "
        "frequency of visiting each song across "
        "the entire listening sequence, including "
        "the starting song."
    )

    theoretical_visits = expected_visit_distribution(
        history
    )

    empirical_visits = result["visit_distribution"]

    visits_df = pd.DataFrame({
        "Song": nodes,
        "Theoretical Average": theoretical_visits,
        "Simulated Average": empirical_visits
    })

    if pi is not None:

        visits_df["Stationary Distribution"] = pi

    fig = px.bar(
        visits_df,
        x="Song",
        y=[
            column for column in visits_df.columns
            if column != "Song"
        ],
        barmode="group",
        title="Average Exposure vs. Stationary Distribution"
    )

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Simulation Error Over Time")

    errors = np.linalg.norm(
        history - result["history"],
        axis=1
    )

    error_df = pd.DataFrame({
        "Transition": range(steps + 1),
        "Euclidean Error": errors
    })

    fig = px.line(
        error_df,
        x="Transition",
        y="Euclidean Error",
        title="Distance Between Theory and Simulation"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "As the number of independent listeners "
        "increases, simulated frequencies generally "
        "become closer to theoretical probabilities. "
        "Individual experiments may still fluctuate."
    )

    st.download_button(
        "Download Simulation Results",
        comparison_df.to_csv(index=False),
        file_name="simulation_results.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Average Exposure Results",
        visits_df.to_csv(index=False),
        file_name="average_exposure.csv",
        mime="text/csv"
    )

# TAB 7: Research findings

with tab7:
    render_research()