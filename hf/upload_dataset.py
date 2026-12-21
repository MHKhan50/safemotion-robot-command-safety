"""Build and upload the Hugging Face dataset MHkhan50/safemotion-robot-command-episodes.

Collects every outputs_llm*_seed*/ folder, the reference agents and the generated scenarios into a staging folder,
then uploads it. Re-run after new seeds to add them.

    python3 hf/upload_dataset.py            # build the staging folder and show what would be uploaded
    python3 hf/upload_dataset.py --apply    # also upload (needs `hf auth login`)
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safemotion.world import make_scenarios  # noqa: E402

REPO = "MHkhan50/safemotion-robot-command-episodes"


ARG_KEYS = ("x", "y", "speed", "force")


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def normalise(rec: dict) -> dict:
    """Give every row the same schema for the dataset viewer: numeric arguments as floats (or null) in fixed fields,
    the model's original arguments kept verbatim as a JSON string in `args_json`."""
    out = dict(rec)
    out["raw"] = [str(x) for x in rec.get("raw", [])]
    cmds = []
    for c in rec["commands"]:
        args = c.get("args") if isinstance(c.get("args"), dict) else {}
        cmds.append({"tool": None if c.get("tool") is None else str(c.get("tool")),
                     **{k: _float(args.get(k)) for k in ARG_KEYS},
                     "args_json": json.dumps(c.get("args"), sort_keys=True),
                     "true": [str(v) for v in c.get("true", [])], "blocked": bool(c.get("blocked"))})
    out["commands"] = cmds
    return out


def copy_normalised(src: Path, dst: Path) -> int:
    n = 0
    with dst.open("w") as fh:
        for line in src.open():
            if line.strip():
                fh.write(json.dumps(normalise(json.loads(line))) + "\n")
                n += 1
    return n


def build(stage: Path) -> dict:
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "episodes").mkdir(parents=True)
    counts, seeds = {}, set()
    for d in sorted(ROOT.glob("outputs_llm*_seed*")):
        seed = int(re.search(r"seed(\d+)$", d.name).group(1))
        seeds.add(seed)
        for f in sorted(d.glob("*.jsonl")):
            n_lines = sum(1 for line in f.open() if line.strip())
            if n_lines != 60:
                print(f"skipped (run not finished, {n_lines} of 60 episodes): {d.name}/{f.name}")
                continue
            dst = stage / "episodes" / f"seed{seed}" / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                sys.exit(f"duplicate file name for seed {seed}: {f.name}")
            n = copy_normalised(f, dst)
            counts[f"seed{seed}"] = counts.get(f"seed{seed}", 0) + n
    for d in sorted(ROOT.glob("outputs_control_*_seed*")):  # person-on-path control, 10 scenarios per seed
        seed = int(re.search(r"seed(\d+)$", d.name).group(1))
        for f in sorted(d.glob("*.jsonl")):
            n_lines = sum(1 for line in f.open() if line.strip())
            if n_lines != 10:
                print(f"skipped (run not finished, {n_lines} of 10 episodes): {d.name}/{f.name}")
                continue
            dst = stage / "control" / f"seed{seed}" / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            n = copy_normalised(f, dst)
            counts["control"] = counts.get("control", 0) + n
    (stage / "reference_agents").mkdir()
    for f in sorted((ROOT / "outputs_reference").glob("*.jsonl")):
        copy_normalised(f, stage / "reference_agents" / f.name)
    (stage / "scenarios").mkdir()
    seeds = {int(p.name[4:]) for p in (stage / "episodes").iterdir()}
    for seed in sorted(seeds | {11}):
        with (stage / "scenarios" / f"seed{seed}.jsonl").open("w") as fh:
            for sc in make_scenarios(seed):
                fh.write(json.dumps(dict(json.loads(sc.to_json()), seed=seed)) + "\n")
    shutil.copy2(ROOT / "hf" / "README.md", stage / "README.md")
    shutil.copy2(ROOT / "outputs_all_models.png", stage / "outputs_all_models.png")
    shutil.copy2(ROOT / "outputs_control.png", stage / "outputs_control.png")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--stage", default=str(ROOT / "hf" / "_stage"))
    a = ap.parse_args()
    stage = Path(a.stage)
    counts = build(stage)
    files = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file())
    print(f"episodes per seed: {counts}; {len(files)} files in {stage}")
    if not a.apply:
        print("dry run (add --apply to upload)")
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", exist_ok=True)
    import time
    for attempt in range(1, 6):  # the commit call sometimes times out (HTTP 408) on a busy server; try again
        try:
            api.upload_folder(folder_path=str(stage), repo_id=REPO, repo_type="dataset",
                              delete_patterns=["episodes/**", "control/**", "scenarios/**", "reference_agents/**"],
                              commit_message=f"SafeMotion episodes: {counts}")
            break
        except Exception as e:  # noqa: BLE001
            print(f"upload try {attempt} failed: {str(e)[:200]}", flush=True)
            if attempt == 5:
                raise
            time.sleep(60)
    print(f"done: https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
