"""Latency and budget under a slow LLM provider (fake LLM, no network, no accuracy claim).

Every LLM call sleeps 0.5-3.0 s, so most calls blow the 1.5 s deadline.

    python scripts/simulate_llm_latency.py --model artifacts/model_sep_oct.joblib --from-date 2026-11-01
"""
import argparse
import os
import random
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import model_store  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.llm import _HTTPClient  # noqa: E402
from app.pipeline import TriagePipeline  # noqa: E402
from app.schemas import TicketIn  # noqa: E402
from app.training import created_before, load_tickets  # noqa: E402

rng = random.Random(0)


class SlowFakeLLM(_HTTPClient):
    def _call(self, prep):
        time.sleep(rng.uniform(0.5, 3.0))
        return '{"team": "Technical", "priority": "P3", "action": "human", "confidence": 0.8, "reason": "simulated"}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tickets.csv")
    ap.add_argument("--model", default="artifacts/model_sep_oct.joblib")
    ap.add_argument("--from-date", default="2026-11-01")
    args = ap.parse_args()
    df = load_tickets(args.data)
    df = df[~created_before(df, args.from_date)]
    for line in (None, 0.95):
        s = replace(load_settings(), llm_provider="openai", llm_model="fake", llm_api_key="x",
                    llm_timeout_s=1.5, escalate_below=line)
        pipe = TriagePipeline(model_store.load(args.model), SlowFakeLLM(s), s)
        lat, attempted = [], 0
        for _, r in df.iterrows():
            t0 = time.perf_counter()
            out = pipe.triage(TicketIn(subject=r.subject or None, body=r.body))
            lat.append((time.perf_counter() - t0) * 1000)
            attempted += out.handled_by == "llm" or "LLM unavailable" in out.reason
        lat = np.array(lat)
        print(f"line {pipe.escalate_below:.2f}: LLM attempted for {attempted / len(df):.1%} of {len(df)} tickets; "
              f"p50 {np.percentile(lat, 50):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms, max {lat.max():.0f} ms")


if __name__ == "__main__":
    main()
