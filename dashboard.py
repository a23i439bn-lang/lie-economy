from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mvs.simulation import Simulation


DEFAULT_LOG_PATH = Path("logs/transactions.jsonl")
PERSONALITY_COLORS = {
    "Opportunist": "#f97316",
    "Idealist": "#22c55e",
    "Manipulator": "#a855f7",
    "Pragmatist": "#0ea5e9",
}
EMOTION_BORDER_COLORS = {
    "greed": "#b45309",
    "fear": "#2563eb",
    "frustration": "#dc2626",
    "attachment": "#16a34a",
}


def main() -> None:
    st.set_page_config(page_title="Lie Economy Dashboard", layout="wide")
    st.title("Lie Economy Dashboard")

    with st.sidebar:
        st.header("Simulation")
        agent_count = st.number_input("Agents", min_value=5, max_value=300, value=50, step=5)
        rounds = st.number_input("Rounds", min_value=1, max_value=10000, value=200, step=50)
        seed = st.number_input("Seed", min_value=0, max_value=1_000_000, value=42, step=1)
        log_path = Path(st.text_input("Transaction log", str(DEFAULT_LOG_PATH)))
        run_clicked = st.button("Run simulation", type="primary")

    if run_clicked or "metrics_df" not in st.session_state:
        simulation = Simulation(
            agent_count=int(agent_count),
            rounds=int(rounds),
            seed=int(seed),
            transaction_log_path=log_path,
        )
        summary = simulation.run()
        st.session_state.metrics_df = pd.DataFrame(simulation.metrics)
        st.session_state.summary = summary
        st.session_state.log_path = log_path

    metrics_df: pd.DataFrame = st.session_state.metrics_df
    transactions_df = load_transactions(st.session_state.log_path)
    emotion_df = build_emotion_timeseries(transactions_df)

    show_event_banners(metrics_df)
    show_summary(st.session_state.summary)

    top_left, top_right = st.columns([1.1, 0.9])
    with top_left:
        st.subheader("Trust Network")
        if transactions_df.empty:
            st.info("No transaction logs found.")
        else:
            st.plotly_chart(
                plot_transaction_network(transactions_df, int(agent_count)),
                use_container_width=True,
            )

    with top_right:
        st.subheader("Mean Trust")
        st.plotly_chart(plot_mean_trust(metrics_df), use_container_width=True)

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.subheader("Emotional State")
        if emotion_df.empty:
            st.info("No emotional data found in the transaction log.")
        else:
            st.plotly_chart(plot_emotions(emotion_df), use_container_width=True)

    with lower_right:
        st.subheader("Strategy Share")
        st.plotly_chart(plot_strategy_share(metrics_df), use_container_width=True)

    st.subheader("Live Transaction Logs")
    if transactions_df.empty:
        st.info("No transaction logs found.")
    else:
        st.dataframe(
            transactions_df.sort_values("round", ascending=False).head(100),
            use_container_width=True,
            hide_index=True,
        )


def show_event_banners(metrics_df: pd.DataFrame) -> None:
    if metrics_df.empty:
        return

    latest = metrics_df.sort_values("round").iloc[-1]
    if float(latest.get("mean_trust", 1.0)) < 0.2:
        st.error("Market Collapse")
    if float(latest.get("full_lie_share", 0.0)) > 0.6:
        st.warning("Information War")


def show_summary(summary: dict[str, float]) -> None:
    cols = st.columns(4)
    cols[0].metric("Mean Trust", f"{summary['mean_trust']:.3f}")
    cols[1].metric("Lie Rate", f"{summary['lie_rate']:.3f}")
    cols[2].metric("Mean Wealth", f"{summary['mean_wealth']:.3f}")
    cols[3].metric("Round", f"{summary['round']:.0f}")


def load_transactions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        return pd.DataFrame()
    return pd.json_normalize(rows)


def build_emotion_timeseries(transactions_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "round",
        "seller_emotion.greed",
        "seller_emotion.fear",
        "seller_emotion.frustration",
        "buyer_emotion.greed",
        "buyer_emotion.fear",
        "buyer_emotion.frustration",
    }
    if transactions_df.empty or not required.issubset(transactions_df.columns):
        return pd.DataFrame()

    rows = []
    for item in transactions_df.to_dict("records"):
        rows.append(
            {
                "round": item["round"],
                "greed": (item["seller_emotion.greed"] + item["buyer_emotion.greed"]) / 2,
                "fear": (item["seller_emotion.fear"] + item["buyer_emotion.fear"]) / 2,
                "frustration": (
                    item["seller_emotion.frustration"] + item["buyer_emotion.frustration"]
                )
                / 2,
            }
        )

    return pd.DataFrame(rows).groupby("round", as_index=False).mean()


def plot_mean_trust(metrics_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=metrics_df["round"],
            y=metrics_df["mean_trust"],
            mode="lines",
            name="Mean Trust",
            line={"color": "#2563eb", "width": 3},
        )
    )
    fig.update_layout(
        height=360,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis={"range": [0, 1], "title": "Mean Trust"},
        xaxis={"title": "Round"},
    )
    return fig


def plot_strategy_share(metrics_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    styles = {
        "truth_share": ("Truth", "#22c55e"),
        "partial_lie_share": ("Partial Lie", "#f59e0b"),
        "full_lie_share": ("Full Lie", "#ef4444"),
    }
    for column, (label, color) in styles.items():
        fig.add_trace(
            go.Scatter(
                x=metrics_df["round"],
                y=metrics_df[column],
                mode="lines",
                name=label,
                line={"color": color, "width": 3},
            )
        )
    fig.update_layout(
        height=360,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis={"range": [0, 1], "title": "Share"},
        xaxis={"title": "Round"},
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def plot_emotions(emotion_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    styles = {
        "greed": ("Mean Greed", "#b45309"),
        "fear": ("Mean Fear", "#2563eb"),
        "frustration": ("Mean Frustration", "#dc2626"),
    }
    for column, (label, color) in styles.items():
        fig.add_trace(
            go.Scatter(
                x=emotion_df["round"],
                y=emotion_df[column],
                mode="lines",
                name=label,
                line={"color": color, "width": 3},
            )
        )
    fig.update_layout(
        height=360,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        yaxis={"range": [0, 1], "title": "Mean Emotion"},
        xaxis={"title": "Round"},
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def plot_transaction_network(transactions_df: pd.DataFrame, agent_count: int) -> go.Figure:
    max_round = int(transactions_df["round"].max())
    frame_rounds = select_frame_rounds(max_round)
    positions = build_network_positions(transactions_df, agent_count)
    frames = [
        go.Frame(
            data=network_frame_traces(transactions_df, positions, frame_round),
            name=str(frame_round),
        )
        for frame_round in frame_rounds
    ]

    fig = go.Figure(data=frames[0].data if frames else [], frames=frames)
    fig.update_layout(
        height=540,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        showlegend=True,
        xaxis={"visible": False},
        yaxis={"visible": False},
        plot_bgcolor="white",
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.01,
                "y": 1.02,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 240, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 80},
                            },
                        ],
                    }
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "Round "},
                "steps": [
                    {
                        "label": str(frame_round),
                        "method": "animate",
                        "args": [
                            [str(frame_round)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    }
                    for frame_round in frame_rounds
                ],
            }
        ],
    )
    return fig


def select_frame_rounds(max_round: int, target_frames: int = 60) -> list[int]:
    if max_round <= target_frames:
        return list(range(max_round + 1))

    step = max(1, max_round // target_frames)
    rounds = list(range(0, max_round + 1, step))
    if rounds[-1] != max_round:
        rounds.append(max_round)
    return rounds


def build_network_positions(transactions_df: pd.DataFrame, agent_count: int) -> dict[int, tuple[float, float]]:
    graph = nx.Graph()
    graph.add_nodes_from(range(agent_count))
    for item in transactions_df.to_dict("records"):
        graph.add_edge(int(item["buyer_id"]), int(item["seller_id"]))
    return nx.spring_layout(graph, seed=42)


def network_frame_traces(
    transactions_df: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    frame_round: int,
) -> list[go.Scatter]:
    current = transactions_df[transactions_df["round"] <= frame_round]
    graph = build_frame_graph(current, positions)
    traces: list[go.Scatter] = []

    for buyer_id, seller_id, attrs in graph.edges(data=True):
        x0, y0 = positions[buyer_id]
        x1, y1 = positions[seller_id]
        trust = float(attrs["trust"])
        traces.append(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"width": 0.5 + trust * 5.0, "color": edge_color(trust)},
                opacity=0.65,
                hoverinfo="text",
                text=f"Buyer {buyer_id} → Seller {seller_id}<br>trust={trust:.2f}",
                showlegend=False,
            )
        )

    traces.extend(personality_legend_traces())
    traces.append(node_trace(graph, positions))
    return traces


def build_frame_graph(transactions_df: pd.DataFrame, positions: dict[int, tuple[float, float]]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(positions)
    for item in transactions_df.to_dict("records"):
        buyer_id = int(item["buyer_id"])
        seller_id = int(item["seller_id"])
        graph.add_edge(buyer_id, seller_id, trust=float(item["trust_after"]))
        update_node_state(graph, buyer_id, item, "buyer")
        update_node_state(graph, seller_id, item, "seller")
    return graph


def update_node_state(graph: nx.DiGraph, agent_id: int, item: dict[str, object], role: str) -> None:
    graph.nodes[agent_id]["personality"] = item.get(f"{role}_personality", "Unknown")
    graph.nodes[agent_id]["wealth"] = float(item.get(f"{role}_wealth", 0.0))
    emotions = {
        "greed": float(item.get(f"{role}_emotion.greed", 0.0)),
        "fear": float(item.get(f"{role}_emotion.fear", 0.0)),
        "frustration": float(item.get(f"{role}_emotion.frustration", 0.0)),
        "attachment": float(item.get(f"{role}_emotion.attachment", 0.0)),
    }
    graph.nodes[agent_id]["dominant_emotion"] = max(emotions, key=emotions.get)
    graph.nodes[agent_id]["emotions"] = emotions


def node_trace(graph: nx.DiGraph, positions: dict[int, tuple[float, float]]) -> go.Scatter:
    ids = list(positions)
    wealth_values = [float(graph.nodes[agent_id].get("wealth", 0.0)) for agent_id in ids]
    min_wealth = min(wealth_values) if wealth_values else 0.0
    sizes = [12 + max(wealth - min_wealth, 0.0) * 6 for wealth in wealth_values]

    colors = [
        PERSONALITY_COLORS.get(str(graph.nodes[agent_id].get("personality", "Unknown")), "#94a3b8")
        for agent_id in ids
    ]
    border_colors = [
        EMOTION_BORDER_COLORS.get(str(graph.nodes[agent_id].get("dominant_emotion", "fear")), "#334155")
        for agent_id in ids
    ]
    hover_text = []
    for agent_id in ids:
        attrs = graph.nodes[agent_id]
        emotions = attrs.get("emotions", {})
        hover_text.append(
            "Agent {agent}<br>personality={personality}<br>wealth={wealth:.2f}"
            "<br>dominant emotion={emotion}<br>greed={greed:.2f}, fear={fear:.2f}, "
            "frustration={frustration:.2f}".format(
                agent=agent_id,
                personality=attrs.get("personality", "Unknown"),
                wealth=float(attrs.get("wealth", 0.0)),
                emotion=attrs.get("dominant_emotion", "Unknown"),
                greed=float(emotions.get("greed", 0.0)),
                fear=float(emotions.get("fear", 0.0)),
                frustration=float(emotions.get("frustration", 0.0)),
            )
        )

    return go.Scatter(
        x=[positions[agent_id][0] for agent_id in ids],
        y=[positions[agent_id][1] for agent_id in ids],
        mode="markers+text",
        text=[str(agent_id) for agent_id in ids],
        textposition="middle center",
        textfont={"size": 9, "color": "white"},
        marker={
            "size": sizes,
            "color": colors,
            "line": {"width": 3, "color": border_colors},
            "sizemode": "diameter",
        },
        hoverinfo="text",
        hovertext=hover_text,
        showlegend=False,
    )


def personality_legend_traces() -> list[go.Scatter]:
    return [
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"size": 10, "color": color},
            name=personality,
        )
        for personality, color in PERSONALITY_COLORS.items()
    ]


def edge_color(trust: float) -> str:
    red = int(239 * (1 - trust) + 34 * trust)
    green = int(68 * (1 - trust) + 197 * trust)
    blue = int(68 * (1 - trust) + 94 * trust)
    return f"rgb({red},{green},{blue})"


if __name__ == "__main__":
    main()
