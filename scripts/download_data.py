import argparse
import csv
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import xlrd

DATASET_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
CSV_NAME = "credit_card_default.csv"
XLS_NAME = "default_of_credit_card_clients.xls"


def download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def extract_spreadsheet(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        name = next((n for n in archive.namelist() if n.lower().endswith(".xls")), None)
        if name is None:
            raise FileNotFoundError(f"No .xls file found in {archive_path.name}")
        with archive.open(name) as source, destination.open("wb") as out:
            shutil.copyfileobj(source, out)


def spreadsheet_to_csv(xls_path: Path, csv_path: Path) -> int:
    sheet = xlrd.open_workbook(xls_path).sheet_by_index(0)
    with csv_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        # Row 0 holds the X1..X23/Y codes; the real column names are in row 1.
        writer.writerow(sheet.row_values(1))
        for index in range(2, sheet.nrows):
            writer.writerow(int(value) for value in sheet.row_values(index))
    return sheet.nrows - 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the UCI Default of Credit Card Clients dataset.")
    parser.add_argument("--url", default=DATASET_URL, help="dataset archive to download")
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR, help="where to write the .xls and .csv files")
    parser.add_argument("--force", action="store_true", help="download again even if the CSV already exists")
    args = parser.parse_args()

    csv_path = args.output_dir / CSV_NAME
    if csv_path.exists() and not args.force:
        print(f"{csv_path} already exists; pass --force to download it again.")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    xls_path = args.output_dir / XLS_NAME
    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / "dataset.zip"
        print(f"Downloading {args.url}")
        download(args.url, archive_path)
        extract_spreadsheet(archive_path, xls_path)

    rows = spreadsheet_to_csv(xls_path, csv_path)
    print(f"Wrote {rows} rows to {csv_path}")


if __name__ == "__main__":
    main()
