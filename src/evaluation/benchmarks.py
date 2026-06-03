from datetime import datetime
import json
import os
from time import perf_counter
import pandas as pd
from src.evaluation.judge import LLMJudge
from src.evaluation.eval_store import EvalStore
from src.evaluation.metrics import breakdown_by_source_type, compute_aggregate_metrics, load_all_run_metrics
from src.agent.graph import run_query
from src.config import Config
from src.observability.logger import get_logger

logger = get_logger(__name__)

BENCHMARK_CASES = [
    {"id": "case_1", "question": "What did Brown v. Board hold?", "expected_topics": ["Brown v. Board"], "source_type": "case"},
    {"id": "case_2", "question": "What is the holding in Miranda?", "expected_topics": ["Miranda"], "source_type": "case"},
    {"id": "case_3", "question": "Standard for summary judgment?", "expected_topics": ["summary judgment"], "source_type": "case"},
    {"id": "case_4", "question": "What is Chevron deference?", "expected_topics": ["Chevron"], "source_type": "case"},
    {"id": "case_5", "question": "What constitutes probable cause?", "expected_topics": ["probable cause"], "source_type": "case"},
    {"id": "stat_1", "question": "What does 42 U.S.C. § 1983 provide?", "expected_topics": ["42 U.S.C. § 1983"], "source_type": "statute"},
    {"id": "stat_2", "question": "Title VII prohibits what?", "expected_topics": ["Title VII"], "source_type": "statute"},
    {"id": "stat_3", "question": "What is the ADA's definition of disability?", "expected_topics": ["ADA"], "source_type": "statute"},
    {"id": "stat_4", "question": "What does 26 U.S.C. say about deductions?", "expected_topics": ["26 U.S.C."], "source_type": "statute"},
    {"id": "stat_5", "question": "What remedies does the Fair Housing Act provide?", "expected_topics": ["Fair Housing Act"], "source_type": "statute"},
    {"id": "reg_1", "question": "What does 12 C.F.R. § 226.1 cover?", "expected_topics": ["12 C.F.R. § 226.1"], "source_type": "regulation"},
    {"id": "reg_2", "question": "What is the FMLA eligibility?", "expected_topics": ["FMLA"], "source_type": "regulation"},
    {"id": "reg_3", "question": "Truth in Lending regulation basics?", "expected_topics": ["Truth in Lending"], "source_type": "regulation"},
    {"id": "mix_1", "question": "Does case X interpret 42 U.S.C. § 1983 in this way?", "expected_topics": ["1983","case law"], "source_type": "mixed"},
    {"id": "mix_2", "question": "How does regulation Y interact with statute Z?", "expected_topics": ["regulation","statute"], "source_type": "mixed"},
]

def run_benchmarks(graph=None):
    judge = LLMJudge()
    eval_store = EvalStore()
    results = []
    timestamp = datetime.utcnow().isoformat() + 'Z'
    run_id = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    for case in BENCHMARK_CASES:
        try:
            started = perf_counter()
            state = run_query(case['question'], session_id='bench', history=[], court_filter=None)
            latency_s = state.get('total_latency_s') or round(perf_counter() - started, 3)
            answer = state.get('final_answer','')
            retrieved_sources = (
                state.get('retrieved_cases', [])
                + state.get('retrieved_statutes', [])
                + state.get('retrieved_regs', [])
                + state.get('retrieved_textbooks', [])
                + state.get('retrieved_session', [])
            )
            retrieved_texts = [r.get('text', '') for r in retrieved_sources if isinstance(r, dict)]
            context = '\n'.join(retrieved_texts)
            score = judge.score(case['question'], context, answer, case_id=case['id'])
            grounding_pct = state.get('answer_grounding_percentage')
            out = {
                **case,
                'answer': answer,
                'score': score,
                'timestamp': timestamp,
                'run_id': run_id,
                'latency_s': latency_s,
                'retrieved_texts': retrieved_texts,
                'citation_accuracy': score.get('citation_accuracy'),
                'grounding_pct': grounding_pct,
            }
            results.append(out)
        except Exception as e:
            logger.error(str(e))
    logpath = os.path.join(os.getcwd(), 'logs', f"benchmark_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.jsonl")
    os.makedirs(os.path.dirname(logpath), exist_ok=True)
    with open(logpath, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    current_rows = []
    for item in results:
        score = item.get('score') if isinstance(item.get('score'), dict) else {}
        current_rows.append({
            'run_id': run_id,
            'case_id': item.get('id'),
            'question': item.get('question'),
            'source_type': item.get('source_type'),
            'faithfulness': score.get('faithfulness'),
            'relevance': score.get('relevance'),
            'completeness': score.get('completeness'),
            'citation_accuracy': score.get('citation_accuracy'),
            'grounding_pct': item.get('grounding_pct'),
            'passed': int(
                float(score.get('faithfulness') or 0) >= 3
                and float(score.get('relevance') or 0) >= 3
                and float(score.get('completeness') or 0) >= 3
            ),
            'latency_s': item.get('latency_s'),
        })

    current_df = pd.DataFrame(results)
    current_aggregate = compute_aggregate_metrics(current_df) if not current_df.empty else {
        'mean_faithfulness': 0.0,
        'mean_relevance': 0.0,
        'mean_completeness': 0.0,
        'pass_rate': 0.0,
    }
    eval_store.record_run({
        'run_id': run_id,
        'timestamp': timestamp,
        'model': Config.OLLAMA_MODEL,
        'total_cases': len(results),
        'avg_faithfulness': current_aggregate.get('mean_faithfulness', 0.0),
        'avg_relevance': current_aggregate.get('mean_relevance', 0.0),
        'avg_completeness': current_aggregate.get('mean_completeness', 0.0),
        'avg_citation_accuracy': current_aggregate.get('mean_citation_accuracy', 0.0),
        'avg_grounding_pct': current_aggregate.get('mean_grounding_pct', 0.0),
        'pass_rate': current_aggregate.get('pass_rate', 0.0),
    })

    if current_rows:
        eval_store.record_cases(current_rows)

    previous_runs_df = eval_store.list_runs()
    if not previous_runs_df.empty:
        sorted_runs = previous_runs_df.sort_values(["timestamp", "run_id"], ascending=False).reset_index(drop=True)
        current_index = sorted_runs.index[sorted_runs["run_id"] == run_id]
        if len(current_index):
            current_position = int(current_index[0])
            if current_position + 1 < len(sorted_runs):
                previous_run = sorted_runs.iloc[current_position + 1]
                threshold = float(getattr(Config, 'REGRESSION_THRESHOLD', 0.3))
                comparisons = {
                    'faithfulness': (
                        float(previous_run.get('avg_faithfulness') or 0.0),
                        float(current_aggregate.get('mean_faithfulness', 0.0)),
                    ),
                    'relevance': (
                        float(previous_run.get('avg_relevance') or 0.0),
                        float(current_aggregate.get('mean_relevance', 0.0)),
                    ),
                    'completeness': (
                        float(previous_run.get('avg_completeness') or 0.0),
                        float(current_aggregate.get('mean_completeness', 0.0)),
                    ),
                    'citation_accuracy': (
                        float(previous_run.get('avg_citation_accuracy') or 0.0),
                        float(current_aggregate.get('mean_citation_accuracy', 0.0)),
                    ),
                }
                for dimension, (previous_score, current_score) in comparisons.items():
                    delta = current_score - previous_score
                    if delta < -threshold:
                        logger.warning(
                            "Benchmark regression detected for %s: previous=%.2f, new=%.2f, delta=%.2f",
                            dimension,
                            previous_score,
                            current_score,
                            delta,
                        )

    all_runs_df = load_all_run_metrics()
    if not all_runs_df.empty:
        aggregate = compute_aggregate_metrics(all_runs_df)
        logger.info(
            "Benchmark aggregate — faithfulness: %.2f, relevance: %.2f, completeness: %.2f, pass_rate: %.2f%%",
            aggregate.get('mean_faithfulness', 0.0),
            aggregate.get('mean_relevance', 0.0),
            aggregate.get('mean_completeness', 0.0),
            aggregate.get('pass_rate', 0.0) * 100.0,
        )
    else:
        logger.info(
            "Benchmark aggregate — faithfulness: 0.00, relevance: 0.00, completeness: 0.00, pass_rate: 0.00%%"
        )

    source_breakdown = breakdown_by_source_type(run_id, Config.EVAL_DB_PATH)
    if not source_breakdown.empty:
        for _, row in source_breakdown.iterrows():
            logger.info(
                "Benchmark source breakdown — %s: faithfulness %.2f, relevance %.2f, completeness %.2f, citation_accuracy %.2f",
                row.get('source_type'),
                float(row.get('faithfulness') or 0.0),
                float(row.get('relevance') or 0.0),
                float(row.get('completeness') or 0.0),
                float(row.get('citation_accuracy') or 0.0),
            )
    return results

if __name__ == '__main__':
    run_benchmarks()
