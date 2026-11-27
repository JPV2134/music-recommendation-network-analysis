import streamlit as st
import pandas as pd

from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def display_figure(filename, caption):

    path = RESULTS / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption
        )

    else:

        st.warning(
            f"Research figure not found: {filename}"
        )


def display_dataset(filename):

    path = RESULTS / filename

    if path.exists():

        df = pd.read_csv(path)

        st.dataframe(
            df.round(6),
            hide_index=True
        )

        st.download_button(
            label=f"Download {filename}",
            data=path.read_bytes(),
            file_name=filename,
            mime="text/csv",
            key=filename
        )

    else:

        st.warning(
            f"Research dataset not found: {filename}"
        )


def render_research():

    st.header("Research Findings")

    st.write(
        "Five reproducible experiments investigating "
        "the relationship between recommendation "
        "network structure and listening behavior."
    )

    cols = st.columns(4)

    cols[0].metric("Experiments", "5")
    cols[1].metric("Network Sizes", "3 & 8")
    cols[2].metric("Simulation Runs", "40")
    cols[3].metric("Listening Sequences", "1.111M")

    st.divider()

    experiment = st.selectbox(
        "Select a Research Experiment",
        [
            "1. Convergence and Oscillation",
            "2. Starting-Song Sensitivity",
            "3. Recommendation Changes",
            "4. Random Exploration",
            "5. Monte Carlo Accuracy"
        ],
        key="research_experiment"
    )

    if experiment.startswith("1."):

        st.subheader("Convergence and Oscillation")

        st.latex(r"x_t=P^tx_0")

        st.write(
            "Adding a single recommendation changes "
            "the original periodic network into "
            "an aperiodic network that converges "
            "to a unique stationary distribution."
        )

        display_figure(
            "01_convergence.png",
            "Probability evolution over the first 20 transitions."
        )

        st.subheader("Eigenvalue Comparison")

        display_dataset("01_eigenvalues.csv")

        with st.expander("Complete Probability Dataset"):

            display_dataset("01_convergence.csv")

    elif experiment.startswith("2."):

        st.subheader("Starting-Song Sensitivity")

        st.latex(r"d_t=\|P^tx_0-\pi\|_2")

        st.write(
            "Starting songs influence short-term behavior. "
            "The modified three-song network and the "
            "eight-song baseline converge to their "
            "respective stationary distributions "
            "from every starting song."
        )

        display_figure(
            "02_starting_song.png",
            "Distance to stationarity for different starting songs."
        )

        with st.expander("Complete Experiment Dataset"):

            display_dataset("02_starting_song.csv")

    elif experiment.startswith("3."):

        st.subheader("Recommendation Changes")

        col1, col2 = st.columns(2)

        col1.metric(
            "Latin Exposure Under Popularity Bias",
            "60.52%",
            "+28.70 pp"
        )

        col2.metric(
            "Hip-Hop Exposure After Link Removal",
            "0.00%",
            "-18.18 pp"
        )

        st.write(
            "Even small changes in recommendation "
            "structure can substantially alter the "
            "stationary distribution."
        )

        display_figure(
            "03_genre_rankings.png",
            "Stationary genre exposure across four network scenarios."
        )

        display_figure(
            "03_song_rankings.png",
            "Stationary song rankings across network scenarios."
        )

        with st.expander("Genre Rankings Dataset"):

            display_dataset("03_genre_rankings.csv")

        with st.expander("Song Rankings Dataset"):

            display_dataset("03_song_rankings.csv")

        with st.expander("Network Properties and Verification"):

            display_dataset("03_network_properties.csv")

    elif experiment.startswith("4."):

        st.subheader("Random Exploration")

        st.latex(
            r"P_{\alpha}=(1-\alpha)P+\alpha U"
        )

        st.write(
            "Introducing random exploration reduces "
            "genre imbalance in the investigated "
            "networks and scales the nonstationary "
            "eigenvalue magnitudes."
        )

        st.latex(
            r"\lambda_{\alpha}=(1-\alpha)\lambda"
        )

        display_figure(
            "04_random_exploration.png",
            "Genre imbalance and spectral behavior under random exploration."
        )

        with st.expander("Complete Exploration Dataset"):

            display_dataset("04_random_exploration.csv")

    elif experiment.startswith("5."):

        st.subheader("Monte Carlo Accuracy")

        st.latex(
            r"\mathrm{RMSE}="
            r"\sqrt{\frac{1-\|p\|_2^2}{N}}"
        )

        st.write(
            "Observed simulation error approximately "
            "follows the predicted inverse-square-root "
            "relationship with sample size."
        )

        display_figure(
            "05_simulation_accuracy.png",
            "Observed and theoretical simulation error."
        )

        st.subheader("Simulation Summary")

        display_dataset("05_simulation_summary.csv")

        with st.expander("All 40 Simulation Runs"):

            display_dataset("05_simulation_raw.csv")

    st.divider()

    st.info(
        "All findings are based on synthetic music "
        "recommendation networks. They illustrate "
        "mathematical properties of the model, "
        "not measured behavior on actual streaming platforms."
    )

    st.markdown(
        "[View the project repository]"
        "(https://github.com/JPV2134/"
        "music-recommendation-network-analysis)"
    )