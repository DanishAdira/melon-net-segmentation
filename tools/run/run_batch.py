"""
コマンド一覧(txt)を逐次実行するバッチランナー
使い方:
  nohup python run_batch.py commands.txt > runner.log 2>&1 &
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path


def load_commands(path: Path) -> list[str]:
    """txtから有効なコマンド行だけ抽出。空行と#で始まる行はスキップ。"""
    commands = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            commands.append(s)
    return commands


def run_one(cmd: str, log_dir: Path, idx: int, total: int) -> tuple[int, float]:
    """コマンドを1つ実行し、ログを個別ファイルに保存。(終了コード, 秒) を返す。"""
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"cmd_{idx:03d}_{ts}.log"

    print(f"\n{'='*70}")
    print(f"[{idx}/{total}] START {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"CMD: {cmd}")
    print(f"LOG: {log_path}")
    print(f"{'='*70}", flush=True)

    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as logf:
        logf.write(f"# command: {cmd}\n")
        logf.write(f"# start:   {dt.datetime.now().isoformat()}\n\n")
        logf.flush()
        proc = subprocess.run(
            cmd,
            shell=True,
            stdout=logf,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
        )
        elapsed = time.time() - t0
        logf.write(f"\n# end:      {dt.datetime.now().isoformat()}\n")
        logf.write(f"# elapsed:  {elapsed:.1f}s\n")
        logf.write(f"# rc:       {proc.returncode}\n")

    status = "OK" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
    print(f"[{idx}/{total}] {status} elapsed={elapsed:.1f}s", flush=True)
    return proc.returncode, elapsed


def main():
    p = argparse.ArgumentParser(description="Sequential command runner")
    p.add_argument("commands_file", help="コマンド一覧のtxtファイル")
    p.add_argument("--log-dir", default="batch_logs",
                   help="各コマンドのログ出力先ディレクトリ (default: batch_logs)")
    p.add_argument("--stop-on-error", action="store_true",
                   help="失敗時にそこで停止する(既定: 失敗しても次へ進む)")
    args = p.parse_args()

    cmds_path = Path(args.commands_file).resolve()
    if not cmds_path.exists():
        print(f"[ERROR] file not found: {cmds_path}", file=sys.stderr)
        sys.exit(1)

    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)

    commands = load_commands(cmds_path)
    if not commands:
        print("[ERROR] no commands to run", file=sys.stderr)
        sys.exit(1)

    print(f"=== Batch runner started ===")
    print(f"commands file: {cmds_path}")
    print(f"log dir:       {log_dir}")
    print(f"total:         {len(commands)} commands")
    print(f"started:       {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"PID:           {os.getpid()}", flush=True)

    results = []
    total_start = time.time()
    for i, cmd in enumerate(commands, start=1):
        rc, elapsed = run_one(cmd, log_dir, i, len(commands))
        results.append((i, cmd, rc, elapsed))
        if rc != 0 and args.stop_on_error:
            print(f"[STOP] command {i} failed and --stop-on-error is set",
                  flush=True)
            break

    total_elapsed = time.time() - total_start

    print(f"\n{'='*70}")
    print(f"=== Summary ===")
    print(f"total elapsed: {total_elapsed/60:.1f} min ({total_elapsed:.0f}s)")
    print(f"finished:      {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    ok = sum(1 for _, _, rc, _ in results if rc == 0)
    ng = len(results) - ok
    print(f"OK:   {ok}")
    print(f"FAIL: {ng}")
    if ng > 0:
        print("\nFailed commands:")
        for i, cmd, rc, _ in results:
            if rc != 0:
                print(f"  [{i}] rc={rc}  {cmd}")
    print(f"{'='*70}", flush=True)


if __name__ == "__main__":
    main()