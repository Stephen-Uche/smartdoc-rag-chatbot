import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation.run_evaluation import write_evaluation_report


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"


@st.cache_data
def load_results(modified_at: float) -> dict:
    # modified_at makes the cache refresh when the file changes.
    del modified_at
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def format_timestamp(value: str) -> str:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def render_chat_activity() -> None:
    activity = st.session_state.get("chat_activity", [])

    with st.container(border=True):
        st.subheader("Latest chat activity")
        st.caption(
            "Live session telemetry is separate from the labeled benchmark "
            "below. Accuracy is not calculated without an expected answer."
        )

        if not activity:
            st.info(
                "Ask a question on the Chat page to create live activity.",
                title="No chat activity in this browser session",
            )
            return

        latest = activity[-1]
        with st.container(horizontal=True):
            st.metric(
                "Latest response time",
                f"{latest['response_seconds']:.2f} s",
                border=True,
            )
            st.metric(
                "Retrieved passages",
                str(latest["source_count"]),
                border=True,
            )
            st.metric(
                "Response status",
                "Succeeded" if latest["succeeded"] else "Failed",
                border=True,
            )

        st.markdown(f"**Latest question:** {latest['question']}")
        st.markdown(latest["answer"])
        source_text = ", ".join(latest["sources"]) or "No sources retrieved"
        st.caption(
            f"Answered {format_timestamp(latest['asked_at'])} · "
            f"Sources: {source_text}"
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
    "Answer quality, retrieval performance, latency, and test health."
)

st.caption(
    "Running an evaluation calls OpenAI for every test question and may incur "
    "API charges."
)

with st.container(horizontal=True):
    run_requested = st.button(
        "Run evaluation",
        key="run_evaluation",
        type="primary",
        icon=":material/play_arrow:",
        help="Regenerate the report using the current evaluation questions.",
    )
    refresh_requested = st.button(
        "Refresh report",
        key="refresh_evaluation_report",
        icon=":material/refresh:",
        help="Reload a report generated outside this Streamlit session.",
    )

if run_requested:
    status = st.status("Running evaluation…", expanded=True)
    try:
        with status:
            st.write(
                "Evaluating retrieval, generated answers, response time, "
                "and automated tests…"
            )
            write_evaluation_report()
            st.write("Saved the updated evaluation report.")
            load_results.clear()
        status.update(
            label="Evaluation complete",
            state="complete",
            expanded=False,
        )
        st.success("The evaluation dashboard has been updated.")
    except Exception as error:
        status.update(
            label="Evaluation failed",
            state="error",
            expanded=True,
        )
        st.error(f"Evaluation failed: {error}")

if refresh_requested:
    load_results.clear()
    st.success("The saved evaluation report has been reloaded.")

render_chat_activity()

st.subheader("Labeled benchmark")
st.caption(
    "These metrics use the expected sources and answer terms defined in "
    "evaluation/test_questions.json."
)

if not RESULTS_PATH.exists():
    st.info(
        "Run `python -m evaluation.run_evaluation` to generate the report.",
        title="No evaluation report found",
    )
    st.stop()

report = load_results(RESULTS_PATH.stat().st_mtime)
summary = report["summary"]
code_quality = report["code_quality"]

st.caption(
    f"Last evaluated: {format_timestamp(report['generated_at'])} · "
    f"{summary['questions_evaluated']} questions"
)

with st.container(horizontal=True):
    st.metric(
        "Answer accuracy",
        f"{summary['answer_accuracy']:.1%}",
        border=True,
    )
    st.metric(
        "Retrieval quality",
        f"{summary['retrieval_hit_rate']:.1%}",
        border=True,
    )
    st.metric(
        "Average response time",
        f"{summary['average_response_seconds']:.2f} s",
        border=True,
    )
    st.metric(
        "Code quality",
        f"{code_quality['pass_rate']:.1%}",
        border=True,
    )

with st.container(border=True):
    st.subheader("Response time")

    response_data = pd.DataFrame(
        {
            "Question": [
                item["question"] for item in report["details"]
            ],
            "Response time": [
                item["response_seconds"] for item in report["details"]
            ],
        }
    )

    st.bar_chart(
        response_data,
        x="Question",
        y="Response time",
        x_label="Question",
        y_label="Seconds",
        alt="Response time for each evaluation question",
    )

    st.caption(
        f"Mean: {summary['average_response_seconds']:.2f} seconds · "
        f"P95: {summary['p95_response_seconds']:.2f} seconds"
    )

with st.container(border=True):
    st.subheader("Evaluation details")

    detail_rows = []

    for item in report["details"]:
        detail_rows.append(
            {
                "Question": item["question"],
                "Answer result": (
                    "Pass" if item["answer_passed"] else "Fail"
                ),
                "Retrieval result": (
                    "Pass" if item["retrieval_passed"] else "Fail"
                ),
                "Expected source": item["expected_source"],
                "Retrieved sources": ", ".join(
                    item["retrieved_sources"]
                ),
                "Response time": item["response_seconds"],
            }
        )

    st.dataframe(
        detail_rows,
        hide_index=True,
        alt="Results for each evaluated question",
        column_config={
            "Response time": st.column_config.NumberColumn(
                "Response time (s)",
                format="%.2f",
            ),
        },
    )

with st.container(border=True):
    st.subheader("Automated tests")

    st.table(
        {
            "Passing tests": str(code_quality["passed"]),
            "Failed tests": str(code_quality["failed"]),
            "Errors": str(code_quality["errors"]),
            "Test pass rate": f"{code_quality['pass_rate']:.1%}",
        },
        border="horizontal",
        width="content",
    )

with st.container(border=True):
    st.subheader("Generated answers")

    for index, item in enumerate(report["details"], start=1):
        status = "Pass" if item["answer_passed"] else "Fail"

        with st.expander(
            f"{index}. {item['question']} — {status}"
        ):
            st.markdown(item["answer"])
            st.caption(
                "Expected terms: "
                + ", ".join(item["expected_terms"])
            )
