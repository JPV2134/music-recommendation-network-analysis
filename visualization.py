import numpy as np
import networkx as nx
import plotly.graph_objects as go

from networks import GENRE_COLORS


def draw_network(nodes, edges, song_info, probabilities=None):

    G = nx.DiGraph()

    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    positions = nx.circular_layout(G)

    fig = go.Figure()
    loops = []
    arrows = []

    for source, target in G.edges():

        x0, y0 = positions[source]
        x1, y1 = positions[target]

        if source == target:
            loops.append(dict(
                type="circle",
                x0=x0 - 0.10,
                y0=y0,
                x1=x0 + 0.10,
                y1=y0 + 0.20,
                line=dict(color="#94A3B8")
            ))
            continue

        dx = x1 - x0
        dy = y1 - y0

        length = np.hypot(dx, dy)

        ux = dx / length
        uy = dy / length

        offset = 0.025

        if G.has_edge(target, source):
            x0 -= uy * offset
            x1 -= uy * offset
            y0 += ux * offset
            y1 += ux * offset

        arrows.append(dict(
            x=x1 - ux * 0.10,
            y=y1 - uy * 0.10,
            ax=x0 + ux * 0.10,
            ay=y0 + uy * 0.10,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=1.5,
            arrowcolor="#94A3B8"
        ))

    node_x = []
    node_y = []
    colors = []
    sizes = []
    labels = []

    for i, node in enumerate(nodes):

        x, y = positions[node]

        node_x.append(x)
        node_y.append(y)

        genre = song_info[node]["genre"]
        name = song_info[node]["name"]

        colors.append(GENRE_COLORS.get(genre, "#3B82F6"))

        if probabilities is not None:
            p = probabilities[i]

            sizes.append(32 + 65 * p)

            labels.append(
                f"{name}<br>"
                f"Genre: {genre}<br>"
                f"Probability: {p:.2%}"
            )

        else:
            sizes.append(40)

            labels.append(
                f"{name}<br>Genre: {genre}"
            )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=nodes,
            textposition="middle center",
            textfont=dict(
                color="white",
                size=15
            ),
            hovertext=labels,
            hoverinfo="text",
            marker=dict(
                size=sizes,
                color=colors,
                line=dict(
                    width=1.5,
                    color="white"
                )
            )
        )
    )

    fig.update_layout(
        shapes=loops,
        annotations=arrows,
        height=500,
        showlegend=False,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            visible=False,
            range=[-1.35, 1.35]
        ),
        yaxis=dict(
            visible=False,
            range=[-1.35, 1.35],
            scaleanchor="x",
            scaleratio=1
        )
    )

    return fig
