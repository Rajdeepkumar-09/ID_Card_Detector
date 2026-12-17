import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def extract(image_path):
    image_path = Path(image_path).resolve()

    with tempfile.TemporaryDirectory() as temp_dir:
        report_path = Path(temp_dir) / "report.json"

        subprocess.run(
            [
                sys.executable,
                str(BASE_DIR / "verification_2.py"),
                "--image", str(image_path),
                "--out", str(report_path)
            ],
            check=True,
            stdout=sys.stderr
        )

        with open(report_path) as f:
            report = json.load(f)

    return {
        "document_type": report["document"]["type"],
        "confidence": report["document"]["confidence"],
        "fields": {
            key: field["value"]
            for key, field in report["extracted_fields"].items()
        },
        "warnings": report["warnings"],
        "processing_time_sec": report["processing_time_sec"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = extract(args.image)
    output = json.dumps(result, indent=2, ensure_ascii=False)

    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")

    print(output)
