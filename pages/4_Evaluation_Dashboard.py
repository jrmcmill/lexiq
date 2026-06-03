import streamlit as st
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.evaluation.benchmarks import BENCHMARK_CASES, run_benchmarks
from src.evaluation.eval_store import EvalStore
from src.evaluation.metrics import breakdown_by_source_type, compute_aggregate_metrics, load_all_run_metrics

st.set_page_config(page_title="Evaluation Dashboard", layout="wide")
st.title("📊 Evaluation Dashboard")
st.write("Run benchmarks and evaluate LexIQ performance on legal research tasks.")

benchmark_runs_df = load_all_run_metrics()
benchmark_aggregate = compute_aggregate_metrics(benchmark_runs_df) if not benchmark_runs_df.empty else {
    'mean_faithfulness': 0.0,
    'mean_relevance': 0.0,
    'mean_completeness': 0.0,
    'mean_citation_accuracy': 0.0,
    'mean_grounding_pct': 0.0,
    'pass_rate': 0.0,
}


def _normalize_topic(topic: object) -> str:
    return str(topic or "").strip().lower()


def _topic_matches_text(topic: str, text: str) -> bool:
    return bool(topic) and topic in _normalize_topic(text)


def _case_topic_proxy(row: dict, metric: str) -> float | None:
    expected_topics = [topic for topic in (row.get("expected_topics") or []) if _normalize_topic(topic)]
    retrieved_texts = [text for text in (row.get("retrieved_texts") or []) if _normalize_topic(text)]
    if not expected_topics or not retrieved_texts:
        return None

    match_count = sum(
        1
        for retrieved_text in retrieved_texts
        if any(_topic_matches_text(topic, retrieved_text) for topic in expected_topics)
    )

    if metric == "precision@k":
        return match_count / len(retrieved_texts) if retrieved_texts else None
    if metric == "recall@k":
        return min(1.0, match_count / len(expected_topics))
    if metric == "mrr":
        reciprocal_ranks = []
        for topic in expected_topics:
            rank = next((index + 1 for index, retrieved_text in enumerate(retrieved_texts) if _topic_matches_text(topic, retrieved_text)), 0)
            reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        return sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else None
    return None


def _format_proxy_metric(metric: str) -> str:
    labels = {
        "precision@k": "Precision@k",
        "recall@k": "Recall@k",
        "mrr": "MRR",
    }
    return labels.get(metric, metric)


def _style_breakdown_value(value: object) -> str:
    try:
        score = float(value)
    except Exception:
        return ""
    if score < 2.5:
        return "background-color: #ffd6d6; color: #7f1d1d;"
    if score <= 3.5:
        return "background-color: #fff3bf; color: #713f12;"
    return "background-color: #d3f9d8; color: #14532d;"

top_metrics = st.columns(6)
with top_metrics[0]:
    st.metric("Faithfulness", f"{benchmark_aggregate['mean_faithfulness']:.2f}")
with top_metrics[1]:
    st.metric("Relevance", f"{benchmark_aggregate['mean_relevance']:.2f}")
with top_metrics[2]:
    st.metric("Completeness", f"{benchmark_aggregate['mean_completeness']:.2f}")
with top_metrics[3]:
    st.metric("Citation Accuracy", f"{benchmark_aggregate['mean_citation_accuracy']:.2f}")
with top_metrics[4]:
    st.metric(
        "Answer Grounding %",
        f"{benchmark_aggregate['mean_grounding_pct']:.2f}%",
        help="Fraction of answer sentences with high cosine similarity to retrieved sources.",
    )
with top_metrics[5]:
    st.metric("Pass Rate", f"{benchmark_aggregate['pass_rate'] * 100.0:.2f}%")

eval_store = EvalStore()
run_history_df = eval_store.list_runs()

tab1, tab2 = st.tabs(["Run Benchmarks", "View Results"])

# Run Benchmarks Tab
with tab1:
    st.subheader("Benchmark Configuration")
    if st.button("Run Benchmarks", type="primary"):
        with st.spinner(f"Running {len(BENCHMARK_CASES)} benchmark cases..."):
            current_results = run_benchmarks()
        st.session_state.current_benchmark_results = current_results
        run_history_df = eval_store.list_runs()
        st.success(f"✓ Completed {len(current_results)} benchmark cases")

    current_results = st.session_state.get("current_benchmark_results", [])
    if current_results:
        st.subheader("Current Run Results")
        st.dataframe(
            [
                {
                    "case_id": row.get("id"),
                    "question": row.get("question"),
                    "source_type": row.get("source_type"),
                    "faithfulness": (row.get("score") or {}).get("faithfulness"),
                    "relevance": (row.get("score") or {}).get("relevance"),
                    "completeness": (row.get("score") or {}).get("completeness"),
                    "citation_accuracy": (row.get("score") or {}).get("citation_accuracy"),
                    "grounding_pct": row.get("grounding_pct"),
                    "latency_s": row.get("latency_s"),
                }
                for row in current_results
            ],
            use_container_width=True,
        )

# View Results Tab
with tab2:
    st.subheader("Benchmark History")
    if not run_history_df.empty:
        run_history_df = run_history_df.sort_values(["timestamp", "run_id"], ascending=False)
        latest_run_id = run_history_df.iloc[0]["run_id"]
        selected_run_id = st.selectbox(
            "Select run",
            run_history_df["run_id"].tolist(),
            format_func=lambda value: f"{value} — {run_history_df.loc[run_history_df['run_id'] == value, 'timestamp'].iloc[0]}",
        )
        selected_run = run_history_df[run_history_df["run_id"] == selected_run_id].iloc[0]
        st.write(f"**Model:** {selected_run['model']}  ")
        st.write(f"**Cases:** {int(selected_run['total_cases'])}")
        st.write(f"**Run ID:** {selected_run['run_id']}")

        case_average_grounding = None
        case_df = eval_store.list_cases(selected_run_id)
        if not case_df.empty and "grounding_pct" in case_df.columns:
            grounding_values = [float(value) for value in case_df["grounding_pct"].tolist() if value is not None and value == value]
            if grounding_values:
                case_average_grounding = sum(grounding_values) / len(grounding_values)

        col1, col2, col3, col4, col5, col6, col7 = st.columns(7)
        with col1:
            st.metric("Faithfulness", f"{float(selected_run['avg_faithfulness']):.2f}")
        with col2:
            st.metric("Relevance", f"{float(selected_run['avg_relevance']):.2f}")
        with col3:
            st.metric("Completeness", f"{float(selected_run['avg_completeness']):.2f}")
        with col4:
            st.metric("Citation Accuracy", f"{float(selected_run['avg_citation_accuracy']):.2f}" if "avg_citation_accuracy" in selected_run and selected_run['avg_citation_accuracy'] is not None else "0.00")
        with col5:
            st.metric(
                "Answer Grounding %",
                f"{case_average_grounding:.2f}%" if case_average_grounding is not None else "0.00%",
                help="Fraction of answer sentences with high cosine similarity to retrieved sources.",
            )
        with col6:
            st.metric("Pass Rate", f"{float(selected_run['pass_rate']) * 100.0:.2f}%")
        with col7:
            avg_latency = None
            if not case_df.empty and "latency_s" in case_df.columns:
                latency_values = [float(value) for value in case_df["latency_s"].tolist() if value is not None and value == value]
                if latency_values:
                    avg_latency = sum(latency_values) / len(latency_values)
            st.metric("Avg Latency", f"{avg_latency:.2f}s" if avg_latency is not None else "0.00s")

        st.divider()
        selected_rows = benchmark_runs_df[benchmark_runs_df["run_id"] == selected_run_id].copy()
        source_breakdown_df = breakdown_by_source_type(selected_run_id)
        if not source_breakdown_df.empty:
            styled_breakdown = source_breakdown_df.style.applymap(
                _style_breakdown_value,
                subset=["faithfulness", "relevance", "completeness", "citation_accuracy"],
            )
            st.dataframe(
                styled_breakdown,
                use_container_width=True,
                column_config={
                    "source_type": st.column_config.TextColumn("Source Type"),
                    "faithfulness": st.column_config.NumberColumn("Faithfulness", format="%.2f"),
                    "relevance": st.column_config.NumberColumn("Relevance", format="%.2f"),
                    "completeness": st.column_config.NumberColumn("Completeness", format="%.2f"),
                    "citation_accuracy": st.column_config.NumberColumn("Citation Accuracy", format="%.2f"),
                },
            )

        if selected_run_id == latest_run_id and len(run_history_df) > 1:
            previous_run = run_history_df.iloc[1]
            threshold = float(getattr(__import__('src.config', fromlist=['Config']).Config, 'REGRESSION_THRESHOLD', 0.3))
            regressed_dimensions = []
            dimension_pairs = [
                ("faithfulness", float(previous_run.get("avg_faithfulness") or 0.0), float(selected_run.get("avg_faithfulness") or 0.0)),
                ("relevance", float(previous_run.get("avg_relevance") or 0.0), float(selected_run.get("avg_relevance") or 0.0)),
                ("completeness", float(previous_run.get("avg_completeness") or 0.0), float(selected_run.get("avg_completeness") or 0.0)),
                ("citation_accuracy", float(previous_run.get("avg_citation_accuracy") or 0.0), float(selected_run.get("avg_citation_accuracy") or 0.0)),
            ]
            for dimension, previous_score, current_score in dimension_pairs:
                if (current_score - previous_score) < -threshold:
                    regressed_dimensions.append(f"{dimension} ({previous_score:.2f} -> {current_score:.2f})")
            if regressed_dimensions:
                st.warning("Regressions detected: " + ", ".join(regressed_dimensions))

        proxy_rows = selected_rows[selected_rows["expected_topics"].apply(lambda value: bool(value))] if not selected_rows.empty and "expected_topics" in selected_rows.columns else selected_rows.iloc[0:0]
        if not selected_rows.empty and not proxy_rows.empty:
            proxy_metric = st.selectbox(
                "Topic Coverage Proxy Metric",
                ["precision@k", "recall@k", "mrr"],
                format_func=_format_proxy_metric,
                key=f"proxy_metric_{selected_run_id}",
            )
            case_proxies = []
            for _, row in selected_rows.iterrows():
                proxy_value = _case_topic_proxy(row, proxy_metric)
                if proxy_value is not None:
                    case_proxies.append(proxy_value)
            if case_proxies:
                st.metric(
                    f"Topic Coverage Proxy ({_format_proxy_metric(proxy_metric)})",
                    f"{sum(case_proxies) / len(case_proxies):.2f}",
                    help="Proxy metrics based on topic mentions in retrieved sources. These are not ground-truth IR scores.",
                )
                proxy_preview = []
                for _, row in selected_rows.iterrows():
                    proxy_value = _case_topic_proxy(row, proxy_metric)
                    proxy_preview.append({
                        "case_id": row.get("id"),
                        "question": row.get("question"),
                        "source_type": row.get("source_type"),
                        _format_proxy_metric(proxy_metric): None if proxy_value is None else round(proxy_value, 3),
                    })
                st.dataframe(proxy_preview, use_container_width=True)
        if not case_df.empty:
            if selected_run_id == latest_run_id and len(run_history_df) > 1:
                previous_cases = eval_store.list_cases(run_history_df.iloc[1]["run_id"])
                if not previous_cases.empty:
                    threshold = float(getattr(__import__('src.config', fromlist=['Config']).Config, 'REGRESSION_THRESHOLD', 0.3))
                    merged_cases = case_df.merge(previous_cases, on="case_id", how="left", suffixes=("", "_previous"))

                    def _case_regression_flag(row):
                        regressed_dims = []
                        for dimension in ("faithfulness", "relevance", "completeness", "citation_accuracy"):
                            current_value = float(row.get(dimension) or 0.0)
                            previous_value = float(row.get(f"{dimension}_previous") or 0.0)
                            if previous_value and (current_value - previous_value) < -threshold:
                                regressed_dims.append(dimension)
                        return "🔴" if regressed_dims else ""

                    merged_cases["regression"] = merged_cases.apply(_case_regression_flag, axis=1)
                    st.dataframe(merged_cases, use_container_width=True)
                else:
                    st.dataframe(case_df, use_container_width=True)
            else:
                st.dataframe(case_df, use_container_width=True)
            st.caption("Stored benchmark cases and judge scores")
    else:
        st.info("No benchmark results yet. Run benchmarks to populate the persistent history.")

st.divider()
st.subheader("About Benchmarks")
st.write("""
LexIQ benchmark runs score answer quality against the benchmark suite.

The current evaluation flow runs fixed benchmark cases, judges the generated answers, stores the results in SQLite, and keeps JSONL output for compatibility.
""")
