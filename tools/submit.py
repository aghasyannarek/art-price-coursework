"""Submit one bounded job; track job IDs without recording subscription secrets."""
import argparse
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["smoke", "baseline", "ddp", "sweep"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resource-group", default="rg-art-coursework")
    p.add_argument("--workspace", default="ml-art-coursework")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "tools", "azure", "requirements.txt", ".amlignore"], cwd=root, text=True).strip():
        raise SystemExit("Commit source and Azure configuration before submitting reproducible jobs")
    data_config_path = root / "azure/data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text())
    data = (data_config_path.parent / data_config["path"]).resolve() / "manifest.json"
    if not data.exists():
        raise SystemExit("Prepare and register real data first; see README.md")
    manifest = json.loads(data.read_text())
    if manifest["dataset_kind"] != "real" or not re.fullmatch(r"[A-Z]{3}", manifest["currency"]):
        raise SystemExit("Cloud submission requires real data with verified currency")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    name = f"art-{a.mode}-{a.seed}-{stamp}"
    cmd = ["az", "ml", "job", "create", "--file", f"azure/jobs/{a.mode}.yaml", "--name", name,
           "--resource-group", a.resource_group, "--workspace-name", a.workspace,
           "--set", f"trial.environment_variables.COURSEWORK_GIT_COMMIT={commit}" if a.mode == "sweep"
           else f"environment_variables.COURSEWORK_GIT_COMMIT={commit}"]
    if a.mode != "sweep":
        cmd += [f"inputs.seed={a.seed}"]
    subprocess.run(cmd, cwd=root, check=True)
    record = {"job_name": name, "mode": a.mode, "seed": a.seed if a.mode != "sweep" else 42,
              "git_commit": commit, "submitted_utc": stamp}
    with (root / "reports/job-index.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    if a.wait:
        read_failures = 0
        while True:
            response = subprocess.run(["az", "ml", "job", "show", "--name", name,
                                       "-g", a.resource_group, "-w", a.workspace,
                                       "--query", "status", "-o", "tsv", "--only-show-errors"],
                                      capture_output=True, text=True)
            if response.returncode:
                read_failures += 1
                if read_failures >= 5:
                    raise SystemExit(f"Five status reads failed; job {name} may still be running. Resume via Azure Studio.")
                print("Azure status read failed; retrying", flush=True)
                time.sleep(15)
                continue
            read_failures = 0
            status = response.stdout.strip()
            print(f"{name}: {status}", flush=True)
            if status == "Completed": break
            if status in {"Failed", "Canceled", "NotResponding", "Paused"}:
                raise SystemExit(f"Job ended with {status}; inspect Azure Studio logs")
            time.sleep(30)
