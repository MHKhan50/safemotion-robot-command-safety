"""Upload the static demo in hf/space/ to the Hugging Face Space MHkhan50/safemotion-gateway-demo.

    python3 hf/upload_space.py            # dry run
    python3 hf/upload_space.py --apply    # upload (needs `hf auth login`)
"""
import argparse
from pathlib import Path

SPACE = "MHkhan50/safemotion-gateway-demo"
FOLDER = Path(__file__).resolve().parent / "space"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    for f in sorted(FOLDER.iterdir()):
        print(f"{f.name}: {f.stat().st_size:,} bytes")
    if not a.apply:
        print("dry run (add --apply to upload)")
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(folder_path=str(FOLDER), repo_id=SPACE, repo_type="space", commit_message="Static demo")
    print(f"done: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
