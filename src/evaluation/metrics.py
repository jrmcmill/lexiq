import pandas as pd
import os
import json
import sqlite3
from glob import glob

from src.config import Config


def load_benchmark_results(path: str) -> pd.DataFrame:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def compute_aggregate_metrics(df: pd.DataFrame) -> dict:
    if df is None or df.empty or 'score' not in df.columns:
        scores = []
    else:
        scores = df['score'].apply(lambda s: s if isinstance(s, dict) else {
        'faithfulness': 0,
        'relevance': 0,
        'completeness': 0,
        'citation_accuracy': 0,
        }).tolist()

    faith = [s.get('faithfulness', 0) for s in scores]
    rel = [s.get('relevance', 0) for s in scores]
    comp = [s.get('completeness', 0) for s in scores]
    cit = [s.get('citation_accuracy', 0) for s in scores]
    grounding_values = []
    if 'grounding_pct' in df.columns:
        grounding_values = [float(value) for value in df['grounding_pct'].tolist() if value is not None and pd.notna(value)]
    elif 'answer_grounding_percentage' in df.columns:
        grounding_values = [float(value) for value in df['answer_grounding_percentage'].tolist() if value is not None and pd.notna(value)]
    mean_f = sum(faith)/len(faith) if faith else 0
    mean_r = sum(rel)/len(rel) if rel else 0
    mean_c = sum(comp)/len(comp) if comp else 0
    mean_cit = sum(cit)/len(cit) if cit else 0
    mean_grounding = sum(grounding_values)/len(grounding_values) if grounding_values else 0
    pass_rate = sum(1 for s in scores if s.get('faithfulness', 0) >= 3 and s.get('relevance', 0) >= 3 and s.get('completeness', 0) >= 3) / len(scores) if len(scores) else 0
    return {
        'mean_faithfulness': mean_f,
        'mean_relevance': mean_r,
        'mean_completeness': mean_c,
        'mean_citation_accuracy': mean_cit,
        'mean_grounding_pct': mean_grounding,
        'pass_rate': pass_rate,
    }


def load_all_run_metrics() -> pd.DataFrame:
    files = glob(os.path.join(os.getcwd(), 'logs', 'benchmark_*.jsonl'))
    all_rows = []
    for fpath in files:
        df = load_benchmark_results(fpath)
        df['run_file'] = os.path.basename(fpath)
        all_rows.append(df)
    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)


def breakdown_by_source_type(run_id: str, db_path: str | None = None) -> pd.DataFrame:
    path = db_path or Config.EVAL_DB_PATH
    if not run_id:
        return pd.DataFrame()

    conn = sqlite3.connect(path)
    try:
        query = """
            SELECT
                source_type,
                AVG(COALESCE(faithfulness, 0)) AS faithfulness,
                AVG(COALESCE(relevance, 0)) AS relevance,
                AVG(COALESCE(completeness, 0)) AS completeness,
                AVG(COALESCE(citation_accuracy, 0)) AS citation_accuracy
            FROM benchmark_cases
            WHERE run_id = ?
            GROUP BY source_type
            ORDER BY source_type
        """
        df = pd.read_sql_query(query, conn, params=(run_id,))
        return df
    finally:
        conn.close()
