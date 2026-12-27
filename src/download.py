"""Download the parts of PTB-XL this project uses into data/raw/.

Run with ``python -m src.download``. It is safe to interrupt and re-run: files whose SHA-256
already matches the published checksum are skipped.
"""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from src.data import RAW_DIR

BASE_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
CSV_FILES = ("ptbxl_database.csv", "scp_statements.csv")
N_WORKERS = 32


def parse_checksums(text: str) -> dict[str, str]:
    """Return {relative path: sha256} for the metadata CSVs and the 100 Hz records."""
    wanted = {}
    for line in text.splitlines():
        digest, _, name = line.strip().partition(" ")
        name = name.strip().lstrip("*")
        if name in CSV_FILES or name.startswith("records100/"):
            wanted[name] = digest
    return wanted


def is_valid(path: Path, digest: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def fetch(session: requests.Session, name: str, digest: str, raw_dir: Path) -> None:
    path = raw_dir / name
    if is_valid(path, digest):
        return
    response = session.get(BASE_URL + name, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)


def main(raw_dir: Path = RAW_DIR) -> int:
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(pool_maxsize=N_WORKERS, max_retries=retries))

    response = session.get(BASE_URL + "SHA256SUMS.txt", timeout=60)
    response.raise_for_status()
    wanted = parse_checksums(response.text)

    failed = []
    with ThreadPoolExecutor(N_WORKERS) as pool:
        jobs = {
            name: pool.submit(fetch, session, name, digest, raw_dir)
            for name, digest in wanted.items()
        }
        for name, job in tqdm(jobs.items(), desc="PTB-XL", mininterval=5):
            try:
                job.result()
            except (requests.RequestException, ValueError, OSError) as error:
                failed.append(f"{name}: {error}")

    print(f"{len(wanted) - len(failed)} of {len(wanted)} files present and verified in {raw_dir}")
    for message in failed[:10]:
        print("FAILED", message)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
