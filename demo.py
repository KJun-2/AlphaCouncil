"""Local synthetic walkthrough. Use `uv run --frozen python demo.py --help` for commands."""
import argparse
import json
import os
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

for var in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[var] = "false"

from langgraph.checkpoint.sqlite import SqliteSaver

from src.alphacouncil.contracts import AgentState
from src.alphacouncil.pipeline import build
from src.alphacouncil.report import render

OUT = Path(__file__).resolve().parent / "runs"
CASES = ("ok", "invalid", "missing", "risk-fail")


def run(folder, case, rounds):
    if case not in CASES or rounds not in (1, 2):
        raise ValueError("지원하지 않는 사례 또는 라운드")
    run_id = uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    now = datetime.now(timezone.utc).isoformat()
    with SqliteSaver.from_conn_string(str(folder / "checkpoints.db")) as saver:
        result = build(saver).invoke(
            {"run_id": run_id, "case": case, "max_rounds": rounds},
            config={"configurable": {"thread_id": run_id}, "max_concurrency": 1},
        )
    state = AgentState.model_validate_json(result["terminal"])
    elapsed = round((time.perf_counter() - start) * 1000)
    with closing(sqlite3.connect(folder / "audit.db")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS runs(
            run_id TEXT PRIMARY KEY, started_at TEXT, ticker TEXT, as_of TEXT, example TEXT,
            status TEXT, verdict TEXT, elapsed_ms INTEGER, attempts_json TEXT, state_json TEXT,
            report_md TEXT)""")
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
            run_id, now, state.snapshot.ticker, str(state.snapshot.as_of), case, state.status,
            state.risk.verdict, elapsed, json.dumps(result["attempts"]), result["terminal"], result["report"],
        ))
    target = folder / run_id
    target.mkdir()
    (target / "report.md").write_text(result["report"], encoding="utf-8", newline="\n")
    (target / "state.json").write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return state


def history(folder, run_id):
    path = folder / "audit.db"
    if not path.is_file():
        raise ValueError("아직 실행 기록이 없습니다.")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if not run_id:
            return "\n".join(" · ".join(row) for row in db.execute(
                "SELECT run_id,started_at,example,status FROM runs ORDER BY started_at DESC"))
        row = db.execute("SELECT state_json,report_md FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not row:
            raise ValueError("실행 ID가 없습니다.")
        if render(AgentState.model_validate_json(row[0])) != row[1]:
            raise ValueError("저장된 보고서와 현 버전의 재생 결과가 다릅니다.")
        return row[1]


def main():
    parser = argparse.ArgumentParser(description="AlphaCouncil · 합성 데이터 전용")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", choices=CASES, default="ok")
    group.add_argument("--history", action="store_true")
    group.add_argument("--show", metavar="RUN_ID")
    parser.add_argument("--rounds", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    try:
        if args.history or args.show:
            print(history(OUT, args.show))
        else:
            state = run(OUT, args.case, args.rounds)
            print(state.run_id, state.status, state.risk.verdict or "NO_VERDICT")
            print(OUT / state.run_id / "report.md")
    except (OSError, sqlite3.Error, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
