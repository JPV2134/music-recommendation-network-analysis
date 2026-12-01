# MusicRank
### The Math Behind Your Next Song

A computational investigation of music recommendation networks using linear algebra, probability, Markov chains, and random walk simulations.

**Columbia University**  
MATH UN2015 — Linear Algebra and Probability  
Fall 2026 | Group 11

**Authors**
- Juan Pablo Vega Rojas
- Aviv Dankner
- David Li

---

## Research Question

How do changes in music recommendation networks affect short-term listening probabilities, long-run song rankings, and the convergence of listener distributions?

## Project Overview

MusicRank models a simplified music recommendation system as a directed network. Songs are represented by nodes, while recommendations are represented by directed edges.

The project investigates how network structure influences listening behavior through mathematical analysis and computational experiments.

## Features

- Three-song and eight-song recommendation networks
- Custom networks with 1–30 songs and up to 500 transitions
- Interactive directed network visualization
- Custom recommendation links
- Adjustable starting songs and transition counts
- Step-by-step probability and simulation results for custom networks
- Transition matrix construction
- Stationary distributions and song rankings
- Eigenvalue analysis
- Rank and nullity calculations
- Random exploration
- Monte Carlo random walk simulations
- Reproducible research experiments
- Automated mathematical verification

## Mathematical Framework

The probability distribution after t transitions is:

$$
x_t=P^tx_0
$$

A stationary distribution satisfies:

$$
P\pi=\pi
$$

Equivalently:

$$
(P-I)\pi=0
$$

Random exploration is introduced through:

$$
P_{\alpha}=(1-\alpha)P+\alpha U
$$

Simulation accuracy is measured using the Euclidean norm:

$$
E=\|\hat{x}_t-x_t\|_2
$$

## Research Experiments

### 1. Convergence and Oscillation

Comparison of the original and modified three-song networks.

![Convergence](results/01_convergence.png)

### 2. Starting-Song Sensitivity

Analysis of how initial listening conditions affect convergence.

![Starting-Song Sensitivity](results/02_starting_song.png)

### 3. Recommendation Changes

Investigation of how added and removed recommendations affect long-run song and genre exposure.

![Genre Rankings](results/03_genre_rankings.png)

### 4. Random Exploration

Analysis of genre exposure imbalance and nonstationary eigenvalue magnitudes under random exploration.

![Random Exploration](results/04_random_exploration.png)

### 5. Monte Carlo Accuracy

Comparison of theoretical probabilities with simulated listening sequences across four sample sizes and ten repetitions per size.

![Simulation Accuracy](results/05_simulation_accuracy.png)

## Selected Findings

- Adding one recommendation transforms the original periodic three-song network into a convergent network.
- Removing one cross-genre recommendation reduces stationary hip-hop exposure from 18.18% to zero in the synthetic eight-song network.
- The popularity-bias scenario increases Latin music exposure from 31.82% to 60.52%.
- Uniform random exploration reduces genre exposure imbalance in the investigated scenarios.
- Monte Carlo sampling error approximately follows the theoretical inverse-square-root relationship with sample size.

## Installation

Install Git and Python before starting. Python 3.12 is recommended. On Linux, use a Bash terminal and make sure Python's `venv` module is available. On Windows, install Git for Windows, add Python to your PATH, and run all commands below in **Git Bash**.

### 1. Clone the Repository

If you already cloned the repository, open your terminal in the project directory and skip to step 2.

```bash
git clone https://github.com/JPV2134/music-recommendation-network-analysis.git
cd music-recommendation-network-analysis
```

Private repository access and GitHub authentication may be required.

### 2. Create and Activate a Virtual Environment

Follow the instructions for your operating system, then continue to step 3.

#### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows (Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 3. Install Dependencies (Both Platforms)

With the virtual environment active, run:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

From the project directory, keep the virtual environment active for the application, experiments, and tests on both platforms.

```bash
python app.py
```

The app starts Streamlit and opens your default browser automatically. Press `Ctrl+C` in the terminal to stop it.

### Explore a Custom Network

1. Choose **Custom Network** under **Network**. Enter a **Number of Songs** or use **Add song** to add one song at a time.
2. Pick a **Song to edit** and select its outgoing **Recommended songs**. Links from previously edited songs stay in place when you switch songs.
3. Set the starting song and transition count. Use **Inspect Step**, **Previous step**, or **Next step** to see the probability distribution at a particular step.
4. Open **Long-Run Analysis** to compare a song's probability at each step with its average exposure through that step. Run the experiment in **Monte Carlo Simulation** to compare sampled results with the matrix predictions.

To see oscillation, set up two songs with links in both directions and leave random exploration at zero. Save the links for comparison, then add a link from the first song to itself. The original probabilities keep alternating, while the edited network converges. The network and result tabs provide CSV downloads.

## Reproduce the Research Experiments

```bash
python experiments.py
```

Generated CSV datasets and figures are saved in the `results/` directory.

## Run Mathematical Tests

```bash
python -m pytest -v
```

## Repository Structure

| File | Description |
| --- | --- |
| app.py | Interactive Streamlit application |
| markov.py | Core linear algebra calculations |
| networks.py | Network definitions and transition matrices |
| visualization.py | Directed network visualization |
| simulation.py | Monte Carlo random walk simulations |
| experiments.py | Automated research experiments |
| test_markov.py | Mathematical verification tests |
| requirements.txt | Python dependencies |
| results/ | Research datasets and figures |

## Model Assumptions and Limitations

- All songs and recommendation networks are synthetic.
- Listeners choose uniformly among available recommendations.
- Listening decisions depend only on the current song.
- Recommendation links remain fixed during each experiment.
- Songs without outgoing recommendations repeat themselves.
- Random exploration selects uniformly from all songs.

MusicRank is an educational mathematical model and does not reproduce the proprietary recommendation systems of Spotify, Apple Music, or other streaming platforms.

## References

1. Grinstead, C. M., and Snell, J. L. Introduction to Probability. Chapter 11: Markov Chains.
2. Manning, C. D., Raghavan, P., and Schütze, H. Introduction to Information Retrieval. Chapter 21: Link Analysis.
3. Columbia University. MATH UN2015 course materials, Fall 2026.
4. Columbia University. MATH UN2015 Group Project Instructions, Direction 3: Random Walks and Network Rankings.

## AI Assistance

AI tools assisted with mathematical explanations, Python implementation, testing strategies, experimental design, and documentation. The implementation and generated results are subject to review and verification by the group.

---

Developed as part of the Fall 2026 Linear Algebra and Probability group project at Columbia University.

## Live Interactive Application

[Launch MusicRank](https://musicrank-columbia.streamlit.app/)

Explore recommendation networks, modify transition
probabilities, run simulations, and examine the
complete research findings directly in your browser.
