import subprocess
import sys
from pathlib import Path

from streamlit.runtime.scriptrunner import get_script_run_ctx


if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    app_path = Path(__file__).resolve()
    command = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.headless=false", *sys.argv[1:]
    ]
    try:
        raise SystemExit(subprocess.call(command, cwd=app_path.parent))
    except KeyboardInterrupt:
        raise SystemExit(130) from None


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
    "Network",
    [
        "Original Three-Song Network",
        "Expanded Eight-Song Network",
        "Custom Network"
    ],
    index=1
)
is_custom = network_type == "Custom Network"


# Network selection

if is_custom:
    max_songs = 30
    song_count = st.sidebar.number_input(
        "Number of Songs",
        min_value=1,
        max_value=max_songs,
        value=12,
        step=1,
        key="custom_song_count",
        help="Reducing this number removes links involving the removed songs."
    )

    def add_custom_song():
        st.session_state.custom_song_count = min(st.session_state.custom_song_count + 1, max_songs)

    st.sidebar.button("Add song", on_click=add_custom_song, disabled=song_count == max_songs)
    song_info = {
        f"S{i}": {"name": f"Song {i}", "genre": "Unspecified"}
        for i in range(1, song_count + 1)
    }
    scenario = None
    edges = []

elif network_type == "Original Three-Song Network":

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

if is_custom:
    for key in ("custom_song_to_edit", "custom_starting_song"):
        selected = st.session_state.get(key)
        st.session_state[key] = selected if selected in song_info else nodes[0]

# Custom recommendation links

st.sidebar.divider()

st.sidebar.subheader("Customize Recommendations")

customize = is_custom or st.sidebar.checkbox(
    "Edit recommendation links"
)

if customize:
    all_edits = st.session_state.setdefault("recommendation_edits", {})
    network_key = (network_type, scenario)
    edits = {
        source: [target for target in targets if target in song_info]
        for source, targets in all_edits.get(network_key, {}).items()
        if source in song_info
    }
    selected_source = st.sidebar.selectbox(
        "Song to edit",
        nodes,
        key="custom_song_to_edit" if is_custom else None
    )

    current_targets = edits.get(selected_source, [
        target for source, target in edges if source == selected_source
    ])

    edits[selected_source] = st.sidebar.multiselect(
        "Recommended songs",
        nodes,
        default=current_targets,
        key=f"recommendations-{network_type}-{scenario}-{n}-{selected_source}"
    )
    all_edits[network_key] = edits

    edges = [
        (source, target)
        for source, target in edges
        if source not in edits
    ]

    edges.extend(
        (source, target)
        for source, targets in edits.items()
        for target in targets
    )

if is_custom:
    saved_baselines = st.session_state.setdefault("custom_baselines", {})
    if st.sidebar.button("Save links for comparison"):
        saved_baselines[n] = edges.copy()
    baseline_edges = saved_baselines.get(n)
    if baseline_edges is not None:
        st.sidebar.caption(f"Comparison network has {len(baseline_edges)} saved links.")


# Experiment parameters

st.sidebar.divider()

starting_song = st.sidebar.selectbox(
    "Starting Song",
    nodes,
    key="custom_starting_song" if is_custom else None,
    format_func=lambda node: (
        f"{node} - {song_info[node]['name']}"
    )
)

if is_custom:
    steps = st.sidebar.number_input(
        "Number of Transitions", min_value=1, max_value=500, value=50, step=1
    )
    step_key = "custom_inspected_step"
    st.session_state[step_key] = min(st.session_state.get(step_key, 0), steps)
    inspected_step = st.sidebar.slider("Inspect Step", 0, steps, key=step_key)
    previous, following = st.sidebar.columns(2)
    previous.button(
        "Previous step",
        disabled=inspected_step == 0,
        on_click=st.session_state.update,
        args=({step_key: inspected_step - 1},)
    )
    following.button(
        "Next step",
        disabled=inspected_step == steps,
        on_click=st.session_state.update,
        args=({step_key: inspected_step + 1},)
    )
else:
    steps = st.sidebar.slider(
        "Number of Transitions", min_value=1, max_value=200, value=50
    )
    inspected_step = steps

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

baseline_history = None
baseline_pi = None
if baseline_edges is not None:
    baseline_P = random_exploration(build_transition_matrix(nodes, baseline_edges), alpha)
    if is_custom:
        baseline_history = probability_history(baseline_P, start, steps)
    else:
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
    "Long-Run Analysis" if is_custom else "Rankings",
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
            history[inspected_step]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            f"Node size shows the listening probability at step {inspected_step}. "
            "Arrows show recommendations and repeat plays, excluding random exploration."
        )

    with info_col:

        if is_custom:
            st.subheader(f"Probabilities at Step {inspected_step}")
            st.dataframe(
                {"Song": nodes, "Probability": history[inspected_step]},
                hide_index=True,
                column_config={"Probability": st.column_config.NumberColumn(format="percent")}
            )
        else:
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
    if is_custom:
        st.download_button(
            "Download Recommendation Links",
            edge_df.to_csv(index=False),
            file_name="recommendation_links.csv",
            mime="text/csv"
        )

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
    if is_custom:
        fig.add_vline(x=inspected_step, line_dash="dot")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader(
        f"Distribution at Step {inspected_step}"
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
        "Probability": history[inspected_step]
    })

    if baseline_history is not None:
        current_df["Saved Network"] = baseline_history[inspected_step]
        fig = px.bar(
            current_df.rename(columns={"Probability": "Current Network"}),
            x="Song",
            y=["Saved Network", "Current Network"],
            barmode="group",
            labels={"value": "Probability", "variable": "Network"}
        )
        current_df["Change (pp)"] = (
            (current_df["Probability"] - current_df["Saved Network"]) * 100
        )
        st.dataframe(
            current_df[["Song", "Saved Network", "Probability", "Change (pp)"]].round(5),
            hide_index=True
        )
    else:
        fig = px.bar(
            current_df,
            x="Song",
            y="Probability",
            color=None if is_custom else "Genre",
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

    st.header("Long-Run Analysis" if is_custom else "Long-Run Song Rankings")

    if not is_custom:
        st.latex(r"P\pi=\pi")

    if is_custom:
        reachable = nx.descendants(G, starting_song) | {starting_song}
        condensation = nx.condensation(G.subgraph(reachable))
        periodic_classes = [
            members
            for component, members in condensation.nodes(data="members")
            if condensation.out_degree(component) == 0
            and not nx.is_aperiodic(G.subgraph(members))
        ]
        if not periodic_classes:
            st.success(f"Step probabilities converge from {starting_song}.")
        elif any(starting_song in members for members in periodic_classes):
            st.warning(f"Step probabilities keep oscillating from {starting_song}.")
        else:
            st.info(
                f"A periodic group of songs is reachable from {starting_song}. "
                "Step probabilities can oscillate, depending on how listeners enter that group."
            )

        reachable_indices = [i for i, node in enumerate(nodes) if node in reachable]
        if pi is None:
            reachable_matrix = P[np.ix_(reachable_indices, reachable_indices)]
            try:
                reachable_pi = stationary_distribution(reachable_matrix)
            except ValueError:
                reachable_pi = None
        else:
            reachable_pi = pi[reachable_indices]

        running_average = history.cumsum(axis=0) / np.arange(1, steps + 2)[:, None]
        song = st.selectbox("Song to Track", nodes, index=start, key="custom_long_run_song")
        song_index = nodes.index(song)
        trend_df = pd.DataFrame({
            "Transition": range(steps + 1),
            "Probability at This Step": history[:, song_index],
            "Average Exposure Through This Step": running_average[:, song_index]
        })
        if baseline_history is not None:
            trend_df["Saved Network Step Probability"] = baseline_history[:, song_index]
        st.caption(
            "Step probability describes the song playing at that step. "
            "Average exposure counts all plays from step 0 through that step."
        )
        fig = px.line(
            trend_df,
            x="Transition",
            y=trend_df.columns.drop("Transition").tolist(),
            labels={"value": "Probability", "variable": "Measure"}
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Song Exposure Rankings")
        ranking_df = pd.DataFrame({
            "Song": nodes,
            "Probability at Final Step": history[-1],
            "Average Exposure": running_average[-1]
        })
        if baseline_history is not None:
            ranking_df["Saved Network Average"] = expected_visit_distribution(baseline_history)
            ranking_df["Change in Average (pp)"] = (
                (ranking_df["Average Exposure"] - ranking_df["Saved Network Average"]) * 100
            )
        if reachable_pi is not None:
            stationary = np.zeros(n)
            stationary[reachable_indices] = reachable_pi
            ranking_df["Stationary Probability"] = stationary
        else:
            st.caption(
                "A unique stationary distribution could not be determined for the reachable songs. "
                "The table ranks songs by average exposure over the chosen number of steps."
            )
        ranking_df = ranking_df.sort_values("Average Exposure", ascending=False)
        st.dataframe(ranking_df.round(6), hide_index=True)
        st.download_button(
            "Download Song Exposure Rankings",
            ranking_df.to_csv(index=False),
            file_name="song_exposure_rankings.csv",
            mime="text/csv"
        )
    elif pi is None:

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

def render_monte_carlo(P, nodes, start, history, pi, alpha, inspected_step, *, run_on_load):
    steps = len(history) - 1
    starting_song = nodes[start]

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

    if not run_on_load:
        settings = (P.tobytes(), start, steps, trials, seed)
        if st.button("Run Monte Carlo Simulation"):
            st.session_state["custom_simulation_settings"] = settings
        if st.session_state.get("custom_simulation_settings") != settings:
            st.caption("Run the simulation to generate sampled probabilities for this network.")
            return

    @st.cache_data(max_entries=32)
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

    empirical = result["history"][inspected_step]
    theoretical = history[inspected_step]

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
        title=f"Theoretical vs. Simulated Distribution at Step {inspected_step}"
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
    if not run_on_load:
        simulation_df = pd.DataFrame(result["history"], columns=nodes)
        simulation_df.index.name = "Transition"
        st.download_button(
            "Download Simulated Probability History",
            simulation_df.to_csv(),
            file_name="simulated_probability_history.csv",
            mime="text/csv"
        )


with tab6:
    render_monte_carlo(
        P, nodes, start, history, pi, alpha, inspected_step, run_on_load=not is_custom
    )

# TAB 7: Research findings

with tab7:
    render_research()
