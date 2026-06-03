#!/usr/bin/env python3
"""Refresh treatment signals on the existing citation graph without rebuilding nodes."""
import argparse
import os
import sys
from datetime import datetime

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import Config
from src.rag.citation_graph import CitationGraph


def main():
    parser = argparse.ArgumentParser(description='Refresh LexIQ citation-graph treatment signals')
    parser.add_argument('--cases-parquet', type=str, default=None, help='Path to processed cases parquet')
    parser.add_argument('--statutes-parquet', type=str, default=None, help='Path to processed statutes parquet')
    parser.add_argument('--regs-parquet', type=str, default=None, help='Path to processed regulations parquet')
    parser.add_argument('--raw-cases-dir', type=str, default=None, help='Path to raw CourtListener JSON files')
    parser.add_argument('--persist-dir', type=str, default=None, help='Directory for the persisted citation graph')
    args = parser.parse_args()

    processed_dir = os.path.join(os.getcwd(), 'data', 'processed')
    raw_cases_dir = args.raw_cases_dir or os.path.join(os.getcwd(), 'data', 'raw', 'courtlistener')

    cases_parquet = args.cases_parquet or os.path.join(processed_dir, 'cases.parquet')
    statutes_parquet = args.statutes_parquet or os.path.join(processed_dir, 'statutes.parquet')
    regs_parquet = args.regs_parquet or os.path.join(processed_dir, 'regulations.parquet')
    persist_dir = args.persist_dir or Config.CHROMA_PERSIST_DIR

    start = datetime.utcnow()
    print(f"Starting treatment refresh at {start.isoformat()}Z")

    graph = CitationGraph(persist_dir=persist_dir)
    graph.load()
    stats = graph.refresh_treatment_signals(
        cases_parquet=cases_parquet,
        statutes_parquet=statutes_parquet,
        regs_parquet=regs_parquet,
        raw_cases_dir=raw_cases_dir,
    )

    end = datetime.utcnow()
    print(f"Updated {stats.get('updated_edges', 0)} treatment edge(s) at {stats.get('path')} ")
    print(f"Completed treatment refresh at {end.isoformat()}Z — duration: {end - start}")


if __name__ == '__main__':
    main()