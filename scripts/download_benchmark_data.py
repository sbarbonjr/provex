#!/usr/bin/env python3
"""Download benchmark datasets for the ProVEx journal experiments."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "raw"
USER_AGENT = "Mozilla/5.0 (compatible; provex-benchmark-downloader/1.0)"


DATASETS = {
    "bpi_2017": {
        "raw_dir": "bpi_2017",
        "url": "https://data.4tu.nl/ndownloader/items/34c3f44b-3101-4ea9-8281-e38905c68b8d/versions/1",
        "expected_files": {"BPI Challenge 2017.xes.gz", "DATA.xml"},
    },
    "sepsis": {
        "raw_dir": "sepsis",
        "url": "https://data.4tu.nl/file/33632f3c-5c48-40cf-8d8f-2db57f5a6ce7/643dccf2-985a-459e-835c-a82bce1c0339",
        "expected_files": {"Sepsis Cases - Event Log.xes.gz"},
    },
    "bpi_2020": {
        "raw_dir": "bpi_challenge_2020_request_for_payment",
        "url": "https://data.4tu.nl/file/533f66a4-8911-4ac7-8612-1235d65d1f37/3276db7f-8bee-4f2b-88ee-92dbffb5a893",
        "expected_files": {"RequestForPayment.xes.gz"},
        "is_direct_file": True,
    },
    "road_fines": {
        "raw_dir": "road_fines",
        "url": "https://data.4tu.nl/file/c575fb6d-d696-48e9-9b6a-0f9d4287e679/8196e6a8-fef5-4d4e-b800-87f2e09f9d49",
        "expected_files": {"Road_Traffic_Fine_Management_Process.xes.gz"},
    },
}


def _download_response(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request)


def _content_filename(response, fallback: str) -> str:
    disposition = response.headers.get("Content-Disposition", "")
    if "filename*=" in disposition:
        return unquote(disposition.split("filename*=")[-1].split("''")[-1].strip('"'))
    if "filename=" in disposition:
        return unquote(disposition.split("filename=")[-1].strip('"'))
    return fallback


def download_dataset(name: str, *, force: bool = False) -> None:
    config = DATASETS[name]
    dataset_dir = DATA_ROOT / config["raw_dir"]
    dataset_dir.mkdir(parents=True, exist_ok=True)

    url = config["url"]
    print(f"[DOWNLOAD] {name}: {url}")

    # Check if this is a direct file (not an archive to extract)
    is_direct_file = config.get("is_direct_file", False)

    with _download_response(url) as response:
        content_type = (response.headers.get("Content-Type") or "").lower()
        remote_name = _content_filename(response, fallback=f"{name}.bin")

        if is_direct_file:
            # Direct file download (e.g., .xes.gz)
            # Use expected filename if available
            if config["expected_files"]:
                output_filename = list(config["expected_files"])[0]
            else:
                output_filename = Path(remote_name).name
            output_path = dataset_dir / output_filename

            if output_path.exists() and not force:
                print(f"[SKIP] {output_path} already exists.")
                return
            with output_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            print(f"[OK] Saved file to {output_path}")
        elif "zip" in content_type or remote_name.lower().endswith(".zip"):
            zip_path = dataset_dir / "source.zip"
            if zip_path.exists() and not force:
                print(f"[SKIP] {zip_path} already exists.")
            else:
                with zip_path.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
                print(f"[OK] Saved archive to {zip_path}")
            extract_selected(zip_path, dataset_dir, config["expected_files"], force=force)
        else:
            output_path = dataset_dir / Path(remote_name).name
            if output_path.exists() and not force:
                print(f"[SKIP] {output_path} already exists.")
                return
            with output_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            print(f"[OK] Saved file to {output_path}")


def extract_selected(
    zip_path: Path,
    destination_dir: Path,
    expected_files: set[str],
    *,
    force: bool = False,
) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            base_name = Path(member.filename).name
            if base_name not in expected_files:
                continue

            output_path = destination_dir / base_name
            if output_path.exists() and not force:
                print(f"[SKIP] {output_path} already exists.")
                continue

            with archive.open(member) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            print(f"[OK] Extracted {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["all", "bpi_2017", "sepsis", "bpi_2020", "road_fines"],
        default="all",
        help="Dataset subset to download.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload files even if they already exist.",
    )
    args = parser.parse_args()

    selected = ["bpi_2017", "sepsis", "bpi_2020", "road_fines"] if args.dataset == "all" else [args.dataset]
    for dataset_name in selected:
        download_dataset(dataset_name, force=args.force)

    print("\nBenchmark download procedure completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
