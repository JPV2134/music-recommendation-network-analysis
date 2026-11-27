import streamlit as st
import numpy as np
import pandas as pd

from markov import (
    ORIGINAL,
    MODIFIED,
    probability_history,
    stationary_distribution,
    eigenvalues,
    random_exploration
)


st.set_page_config(
    page_title="MusicRank",
    page_icon="🎵",
    layout="wide"
)


# Project information

st.title("MusicRank")
st.subheader("The Math Behind Your Next Song")

st.caption(
    "Columbia University | MATH UN2015 | Fall 2026 | Group 11"
)

st.write("Juan Pablo Vega Rojas | Aviv Dankner | David Li")


# Song labels

songs = [
    "A - Pop",
    "B - Hip-Hop",
    "C - Latin"
]


# Sidebar controls

st.sidebar.header("Experiment Settings")

network = st.sidebar.selectbox(
    "Recommendation Network",
    ["Original Network", "Modified Network"]
)

starting_song = st.sidebar.selectbox(
    "Starting Song",
    songs
)

steps = st.sidebar.slider(
    "Number of Transitions",
    min_value=1,
    max_value=100,
    value=20
)

alpha = st.sidebar.slider(
    "Random Exploration Probability",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05
)


# Mathematical calculations

P = ORIGINAL.copy() if network == "Original Network" else MODIFIED.copy()

P = random_exploration(P, alpha)

start = songs.index(starting_song)

history = probability_history(P, start, steps)

pi = stationary_distribution(P)

values = eigenvalues(P)


# Transition matrix

st.divider()
st.header("1. Transition Matrix")

st.latex(r"x_{t+1}=Px_t")

matrix_df = pd.DataFrame(
    P,
    index=songs,
    columns=songs
)

st.dataframe(matrix_df.round(4))

st.caption(
    "Columns represent the current song. "
    "Rows represent the next song."
)


# Probability evolution

st.divider()
st.header("2. Probability Evolution")

st.latex(r"x_t=P^tx_0")

history_df = pd.DataFrame(
    history,
    columns=songs
)

history_df.index.name = "Transition"

st.line_chart(history_df)

st.subheader(f"Distribution after {steps} transitions")

columns = st.columns(3)

for i in range(3):
    columns[i].metric(
        songs[i],
        f"{history[-1][i] * 100:.2f}%"
    )


# Stationary distribution

st.divider()
st.header("3. Stationary Distribution")

st.latex(r"P\pi=\pi")

st.latex(r"(P-I)\pi=0")

stationary_df = pd.DataFrame({
    "Song": songs,
    "Probability": pi
}).set_index("Song")

st.bar_chart(stationary_df)

columns = st.columns(3)

for i in range(3):
    columns[i].metric(
        songs[i],
        f"{pi[i] * 100:.2f}%"
    )


# Eigenvalue analysis

st.divider()
st.header("4. Eigenvalue Analysis")

st.latex(r"Pv=\lambda v")

eigenvalue_df = pd.DataFrame({
    "Eigenvalue": [
        f"λ{i + 1}" for i in range(len(values))
    ],
    "Real Part": values.real,
    "Imaginary Part": values.imag,
    "Magnitude": np.abs(values)
})

st.dataframe(eigenvalue_df.round(6))

if network == "Original Network" and alpha == 0:
    st.warning(
        "The original network is periodic. "
        "Its probability distribution oscillates "
        "instead of converging from an individual starting song."
    )
else:
    st.success(
        "The probability distribution converges "
        "to a unique stationary distribution."
    )


# Mathematical verification

st.divider()
st.header("5. Mathematical Verification")

residual = np.linalg.norm(P @ pi - pi)

distance = np.linalg.norm(history[-1] - pi)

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

st.caption(
    "A stationary equation residual close to zero "
    "confirms numerical consistency with Pπ = π."
)

st.latex(r"\|x_t-\pi\|_2")

st.caption(
    "The second norm measures the distance between "
    "the current probability distribution and "
    "the stationary distribution."
)