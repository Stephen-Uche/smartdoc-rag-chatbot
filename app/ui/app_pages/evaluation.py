from datetime import datetime

import streamlit as st


def format_timestamp(value: str) -> str:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def calculate_linear_metrics(activity: dict) -> dict[str, float]:
    reliability = 100.0 if activity["succeeded"] else 0.0
    retrieval = min(activity["source_count"] / 4, 1.0) * 100
    latency = max(0.0, 100.0 - activity["response_seconds"] * 10)
    overall = (reliability + retrieval + latency) / 3
    return {
        "overall": overall,
        "reliability": reliability,
        "retrieval": retrieval,
        "latency": latency,
    }


def render_chat_activity() -> None:
    activity = st.session_state.get("chat_activity", [])

    with st.container(border=True):
        st.subheader("Latest chat activity")
        st.caption(
            "Metrics for the most recent question in this browser session."
        )

        if not activity:
            st.info(
                "Ask a question on the Chat page to create live activity.",
                title="No chat activity in this browser session",
            )
            return

        latest = activity[-1]
        metrics = calculate_linear_metrics(latest)
        with st.container(horizontal=True):
            st.metric(
                "Overall score",
                f"{metrics['overall']:.0f}/100",
                border=True,
            )
            st.metric(
                "Reliability",
                f"{metrics['reliability']:.0f}/100",
                border=True,
            )
            st.metric(
                "Retrieval",
                f"{metrics['retrieval']:.0f}/100",
                border=True,
            )
            st.metric(
                "Latency",
                f"{metrics['latency']:.0f}/100",
                border=True,
            )

        st.caption(
            "Linear scoring: reliability is 100 for a successful response; "
            "retrieval gains 25 points per passage up to four; latency starts "
            "at 100 and loses 10 points per second. The overall score is the "
            "mean of the three. This measures operation, not answer accuracy."
        )

        with st.container(border=True):
            st.subheader("Metrics")
            metric_data = [
                {"Metric": "Overall", "Score": metrics["overall"]},
                {
                    "Metric": "Reliability",
                    "Score": metrics["reliability"],
                },
                {"Metric": "Retrieval", "Score": metrics["retrieval"]},
                {"Metric": "Latency", "Score": metrics["latency"]},
            ]
            st.bar_chart(
                metric_data,
                x="Metric",
                y="Score",
                color="#0068C9",
                x_label="Metric",
                y_label="Score (0–100)",
                alt="Blue bar chart of the latest chat activity scores",
            )

        st.markdown(f"**Latest question:** {latest['question']}")
        st.markdown(latest["answer"])
        source_text = ", ".join(latest["sources"]) or "No sources retrieved"
        st.caption(
            f"Answered {format_timestamp(latest['asked_at'])} · "
            f"Sources: {source_text} · "
            f"Response time: {latest['response_seconds']:.2f} s · "
            f"Retrieved passages: {latest['source_count']}"
        )

        activity_rows = [
            {
                "Time": format_timestamp(item["asked_at"]),
                "Question": item["question"],
                "Status": "Succeeded" if item["succeeded"] else "Failed",
                "Sources": ", ".join(item["sources"]) or "None",
                "Response time": item["response_seconds"],
            }
            for item in reversed(activity[-10:])
        ]
        st.dataframe(
            activity_rows,
            hide_index=True,
            alt="Recent chat activity for this browser session",
            column_config={
                "Response time": st.column_config.NumberColumn(
                    "Response time (s)",
                    format="%.2f",
                )
            },
        )


st.title("Evaluation dashboard")
st.caption(
    "Live response status, retrieval activity, and latency."
)

render_chat_activity()
