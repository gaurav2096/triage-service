"""Evaluate the triage service on a labeled CSV.

    python evaluate.py --data tickets.csv                  # uses the running server if it answers, else in-process
    python evaluate.py --data tickets.csv --mode local     # in-process pipeline (no server needed)
    python evaluate.py --data tickets.csv --mode http --url http://127.0.0.1:8000

Honest held-out numbers (the shipped model was trained on all of tickets.csv,
so evaluating it on tickets.csv measures memorization, and this script warns):

    python train.py --train-before 2026-11-01 --out artifacts/model_sep_oct.joblib
    python evaluate.py --data tickets.csv --mode local --model artifacts/model_sep_oct.joblib --from-date 2026-11-01
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = {
    "team": ["Account", "Billing", "Sales", "Shipping", "Technical"],
    "priority": ["P1", "P2", "P3", "P4"],
    "action": ["auto_reply", "human"],
}


DEFAULT_MODEL = os.getenv("MODEL_PATH", "artifacts/model.joblib")


def _payload(row) -> dict:
    p = {"ticket_id": row.get("ticket_id") or None, "subject": row.get("subject") or None, "body": row["body"]}
    if row.get("created_at"):
        p["created_at"] = row["created_at"]
    return p


def _failed(row, err) -> dict:
    """Placeholder for a ticket the service rejected; counted as a human hand-off."""
    return {"ticket_id": row.get("ticket_id"), "team": "", "priority": "", "action": "human",
            "confidence": 0.0, "handled_by": "error", "reason": f"rejected: {str(err)[:200]}"}


def run_local(df: pd.DataFrame, model_path: str, data_path: str):
    from app import model_store
    from app.config import load_settings
    from app.llm import make_llm
    from app.pipeline import TriagePipeline
    from app.schemas import TicketIn

    settings = load_settings()
    model = model_store.load_or_train(model_path, data_path)
    pipe = TriagePipeline(model, make_llm(settings), settings)
    pipe.triage(TicketIn(body="How do I reset my password?"))  # warm-up
    pipe.budget.reset()
    out, lat = [], []
    for _, row in df.iterrows():
        t0 = time.perf_counter()
        try:
            out.append(pipe.triage(TicketIn(**_payload(row))).model_dump())
        except Exception as exc:  # invalid row: count it, don't abort the run
            out.append(_failed(row, exc))
        lat.append((time.perf_counter() - t0) * 1000)
    desc = f"in-process, model {model_path}, LLM: {pipe.llm.name if pipe.llm else 'disabled'}"
    return out, lat, model.meta, desc


def run_http(df: pd.DataFrame, url: str):
    import httpx

    client = httpx.Client(base_url=url, timeout=30)
    info = client.get("/health").json()
    out, lat = [], []
    for _, row in df.iterrows():
        t0 = time.perf_counter()
        r = client.post("/triage", json=_payload(row))
        lat.append((time.perf_counter() - t0) * 1000)
        out.append(r.json() if r.status_code == 200 else _failed(row, f"HTTP {r.status_code}"))
    desc = f"HTTP {url} (model trained {info.get('model_trained_at')}, LLM: {info.get('llm') or 'disabled'})"
    return out, lat, None, desc


def server_up(url: str) -> bool:
    try:
        import httpx

        return httpx.get(f"{url}/health", timeout=0.5).status_code == 200
    except Exception:
        return False


def pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def report(df: pd.DataFrame, pred: pd.DataFrame, lat: list[float]) -> dict:
    n = len(df)
    res: dict = {"n": n}
    print(f"\n=== Classification ({n} tickets) ===")
    for t in ("team", "priority", "action"):
        acc = accuracy_score(df[t], pred[t])
        f1 = f1_score(df[t], pred[t], average="macro", labels=LABELS[t], zero_division=0)
        res[f"{t}_acc"], res[f"{t}_macro_f1"] = acc, f1
        print(f"{t:9s} accuracy {pct(acc)}   macro-F1 {f1:.3f}")

    human = pred.action == "human"
    deferred = pred.reason.str.startswith("Low confidence")
    auto = ~human
    res["human_share"] = human.mean()
    print("\n=== Routing ===")
    print(f"sent to a human                 {pct(human.mean())}  ({human.sum()})")
    print(f"  of which low-confidence defer {pct(deferred.mean())}  ({deferred.sum()})")
    print(f"auto-replied                    {pct(auto.mean())}  ({auto.sum()})")
    llm = pred.handled_by == "llm"
    llm_tried = llm | pred.reason.str.contains("LLM unavailable")
    res["llm_share"] = llm_tried.mean()
    print(f"sent to the LLM                 {pct(llm_tried.mean())}  ({llm_tried.sum()}; "
          f"{llm.sum()} answered, {(llm_tried & ~llm).sum()} failed -> human)")

    print("\n=== Tickets handled automatically (auto_reply) ===")
    if auto.any():
        a, d = pred[auto], df[auto]
        ok_action = (d.action == "auto_reply").mean()
        ok_all = ((a.team == d.team) & (a.priority == d.priority) & (d.action == "auto_reply")).mean()
        res["auto_action_precision"], res["auto_exact_acc"] = ok_action, ok_all
        print(f"truly auto-replyable (action correct)  {pct(ok_action)}")
        print(f"team correct                           {pct((a.team == d.team).mean())}")
        print(f"priority correct                       {pct((a.priority == d.priority).mean())}")
        print(f"team + priority + action all correct   {pct(ok_all)}")
        wrong = a[d.action != "auto_reply"]
        if len(wrong):
            print(f"  {len(wrong)} auto-replies went to tickets labeled 'human' (see --out file)")
    else:
        print("none")

    kept = ~deferred
    if kept.any():
        k = ((pred.team == df.team) & (pred.priority == df.priority) & (pred.action == df.action))[kept].mean()
        print(f"\nall three fields correct on confident (non-deferred) tickets  {pct(k)}")

    print("\n=== Safety ===")
    p1 = df.priority == "P1"
    if p1.any():
        p1_recall = (pred.priority[p1] == "P1").mean()
        p1_low = pred.priority[p1].isin(["P3", "P4"]).sum()
        print(f"P1 recall {pct(p1_recall)};  P1 tickets predicted P3/P4: {p1_low};  "
              f"P1 tickets auto-replied: {(auto & p1).sum()}")

    lat_arr = np.array(lat)
    res["p95_ms"] = float(np.percentile(lat_arr, 95))
    print("\n=== Latency per ticket ===")
    print(f"p50 {np.percentile(lat_arr, 50):.1f} ms   p95 {res['p95_ms']:.1f} ms   "
          f"p99 {np.percentile(lat_arr, 99):.1f} ms   max {lat_arr.max():.1f} ms")

    print("\n=== Confusion matrices (rows = true, cols = predicted) ===")
    for t in ("team", "priority"):
        cm = pd.DataFrame(confusion_matrix(df[t], pred[t], labels=LABELS[t]), index=LABELS[t], columns=LABELS[t])
        print(cm.to_string(), "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["auto", "local", "http"], default="auto")
    ap.add_argument("--url", default=os.getenv("TRIAGE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="model file for --mode local (default: the shipped model; retrained if missing)")
    ap.add_argument("--train-data", default=os.getenv("DATA_PATH", "tickets.csv"),
                    help="CSV used to train a model if --model does not exist")
    ap.add_argument("--from-date", help="only evaluate tickets created on/after this date (YYYY-MM-DD)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="artifacts/eval_predictions.csv")
    args = ap.parse_args()

    from app.training import created_before, load_tickets

    df = load_tickets(args.data)
    missing = {"team", "priority", "action"} - set(df.columns)
    if missing:
        sys.exit(f"{args.data} needs label columns {sorted(missing)} for evaluation")
    if args.from_date:
        df = df[~created_before(df, args.from_date)]
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)

    if args.model != DEFAULT_MODEL and not os.path.exists(args.model):
        sys.exit(f"{args.model} not found. Train it first, e.g.\n  python train.py --train-before 2026-11-01 "
                 f"--out {args.model}")

    mode = args.mode
    if mode == "auto":
        mode = "http" if server_up(args.url) else "local"
    if mode == "http":
        out, lat, meta, desc = run_http(df, args.url)
    else:
        out, lat, meta, desc = run_local(df, args.model, args.train_data)
    print(f"Evaluated {len(df)} tickets from {args.data} via {desc}")

    if meta is None and os.path.exists(args.model):
        try:
            from app import model_store
            meta = model_store.load(args.model).meta
        except Exception:
            meta = None
    if meta and "ticket_id" in df:
        seen = set(meta.get("train_ticket_ids", []))
        overlap = df.ticket_id.isin(seen).mean()
        if overlap > 0:
            print(f"\nWARNING: {overlap:.1%} of these tickets were in the model's training data, so the numbers "
                  "below are optimistic.\nFor held-out numbers see the README (time-based split) or run the "
                  "two commands in this script's docstring.")

    pred = pd.DataFrame(out)
    n_err = (pred.handled_by == "error").sum()
    if n_err:
        print(f"\nNOTE: {n_err} tickets were rejected by the service (counted as wrong, sent to human)")
    report(df, pred, lat)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        cols = [c for c in ("ticket_id", "subject", "body", "team", "priority", "action") if c in df]
        merged = df[cols].join(pred.drop(columns=["ticket_id"], errors="ignore").add_prefix("pred_"))
        merged["latency_ms"] = np.round(lat, 2)
        merged.to_csv(args.out, index=False)
        print(f"per-ticket predictions written to {args.out}")


if __name__ == "__main__":
    main()
