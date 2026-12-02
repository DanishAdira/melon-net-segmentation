import subprocess
from concurrent.futures import ThreadPoolExecutor
import os
import argparse

# 入力ファイル（各行に実行したいコマンドを書く）
parser = argparse.ArgumentParser()
parser.add_argument("--input_file", type=str, required=True, help="各行に実行コマンドを書いたtxtファイル")
input_file = parser.parse_args().input_file

# 結果を保存するディレクトリ
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# 最大スレッド数
MAX_THREADS = 4

# 並列実行の関数
def run_command(line, index):
    line = line.strip()
    if not line:
        return  # 空行をスキップ

    output_file = os.path.join(output_dir, f"output_{index}.txt")
    print(f"Starting: {line}")

    try:
        with open(output_file, "w") as outfile:
            result = subprocess.run(line, shell=True, stdout=outfile, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"[SUCCESS] Command completed: {line}")
        else:
            print(f"[FAILED] Command failed: {line}")
    except Exception as e:
        print(f"[ERROR] Command execution error: {line}, Error: {e}")

# 入力ファイルを読み込み
with open(input_file, "r") as f:
    commands = f.readlines()

# 並列実行
with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
    for idx, command in enumerate(commands):
        executor.submit(run_command, command, idx)

print("All tasks have been submitted. Wait for completion.")