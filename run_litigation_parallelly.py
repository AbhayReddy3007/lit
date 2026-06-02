"""Run litigation analysis for multiple drugs in parallel.

This script supports three input modes for drug selection:
1. Explicit list via --drugs
2. Built-in GLP-1 query via --use-default-glp1-query
3. Custom BigQuery SQL via --drug-query

Usage examples:
    python ip_dimensions/litigation_analysis/run_litigation_parallel.py \
        --drugs semaglutide tirzepatide --max-workers 2

    python ip_dimensions/litigation_analysis/run_litigation_parallel.py \
        --use-default-glp1-query --max-workers 4

    python ip_dimensions/litigation_analysis/run_litigation_parallel.py \
        --drug-query "SELECT DISTINCT cleaned_generic_name FROM project.dataset.table" \
        --max-workers 4
"""

import argparse
import asyncio
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

from litigation_analysis import list_all_litigations


DEFAULT_DRUG_QUERY = """
SELECT DISTINCT cleaned_generic_name
FROM `cognito-prod-394707.cognito_prod_datamart.vw_drug_details_full`
WHERE
(
    UPPER(cleaned_Target) LIKE '%GLUCAGON LIKE PEPTIDE 1%'
    OR UPPER(cleaned_Target) LIKE '%GLP-1%'
    OR UPPER(cleaned_Target) LIKE '%GLUCAGON LIKE PEPTIDE-1%'
    OR (
        data_source = 'IPD'
        AND Mechanism_of_Action = 'Glucagon-like peptide-1 (GLP-1) agonist'
    )
)
AND Mechanism_of_Action IS NOT NULL
AND LOWER(Mechanism_of_Action) NOT LIKE '%antagonist%'
"""


def _run_litigation_for_drug(drug_name: str, run_timestamp: str, output_dir: str) -> dict:
    drug_name_for_file = drug_name.strip()
    output_path = Path(output_dir) / drug_name_for_file
    output_path.mkdir(parents=True, exist_ok=True)

    result = asyncio.run(list_all_litigations(drug_name))

    json_file = output_path / f"{drug_name_for_file}_litigation_analysis_{run_timestamp}.json"
    with json_file.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    litigations = result.get("litigations", []) if isinstance(result, dict) else []
    litigations_df = pd.DataFrame(litigations)
    excel_file = output_path / f"{drug_name_for_file}_litigation_analysis_{run_timestamp}.xlsx"
    litigations_df.to_excel(excel_file, index=False)

    return {
        "drug_name": drug_name,
        "json_file": str(json_file),
        "excel_file": str(excel_file),
        "total_litigations": len(litigations),
    }


def _get_bigquery_client():
    from google.cloud import bigquery

    bq_service_account = os.getenv("BQ_SERVICE_ACCOUNT")
    if bq_service_account:
        sa_path = Path(bq_service_account)
        if sa_path.exists():
            return bigquery.Client.from_service_account_json(str(sa_path))
        print(f"Warning: BQ_SERVICE_ACCOUNT path does not exist: {sa_path}. Falling back to default credentials.")

    return bigquery.Client()


def _fetch_drugs_from_query(query: str) -> list[str]:
    if not query or not query.strip():
        return []

    client = _get_bigquery_client()
    print("Fetching drug list from BigQuery query...")
    rows = list(client.query(query).result())

    drugs = []
    seen = set()
    for row in rows:
        value = row[0] if len(row) > 0 else None
        if value is None:
            continue
        drug_name = str(value).strip()
        if not drug_name:
            continue
        key = drug_name.lower()
        if key in seen:
            continue
        seen.add(key)
        drugs.append(drug_name)

    print(f"Fetched {len(drugs)} unique drug(s) from BigQuery.")
    return drugs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run litigation analysis for multiple drugs in parallel using multiprocessing."
    )
    parser.add_argument(
        "--drugs",
        nargs="+",
        default=None,
        help="List of drug names. Example: --drugs semaglutide tirzepatide",
    )
    parser.add_argument(
        "--drug-query",
        default=None,
        help="Custom BigQuery SQL to fetch drugs from the first selected column.",
    )
    parser.add_argument(
        "--use-default-glp1-query",
        action="store_true",
        help="Fetch drugs using the built-in GLP-1 BigQuery query.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Number of worker processes (default: min(cpu_count, number of drugs)).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    drugs = [d.strip() for d in (args.drugs or []) if d and d.strip()]

    query_drugs = []
    if args.use_default_glp1_query:
        query_drugs = _fetch_drugs_from_query(DEFAULT_DRUG_QUERY)
    elif args.drug_query:
        query_drugs = _fetch_drugs_from_query(args.drug_query)

    if query_drugs:
        existing_keys = {d.lower() for d in drugs}
        for drug in query_drugs:
            if drug.lower() not in existing_keys:
                drugs.append(drug)
                existing_keys.add(drug.lower())

    if not drugs:
        raise ValueError(
            "Provide --drugs, or use --use-default-glp1-query, or provide --drug-query."
        )

    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    worker_count = args.max_workers or min(len(drugs), os.cpu_count() or 1)
    worker_count = max(1, min(worker_count, len(drugs)))

    print("=" * 80)
    print("Parallel Litigation Analysis")
    print(f"Drugs         : {', '.join(drugs)}")
    print(f"Output folder : {output_dir}")
    print(f"Timestamp     : {run_timestamp}")
    print(f"Workers       : {worker_count}")
    print("=" * 80)

    successes = []
    failures = []

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_drug = {
            executor.submit(_run_litigation_for_drug, drug, run_timestamp, str(output_dir)): drug
            for drug in drugs
        }

        completed = 0
        total = len(future_to_drug)

        for future in as_completed(future_to_drug):
            drug = future_to_drug[future]
            completed += 1
            try:
                outcome = future.result()
                successes.append(outcome)
                print(
                    f"[{completed}/{total}] {drug}: success | "
                    f"litigations={outcome['total_litigations']} | "
                    f"json={outcome['json_file']} | xlsx={outcome['excel_file']}"
                )
            except Exception as exc:
                failures.append({"drug_name": drug, "error": str(exc)})
                print(f"[{completed}/{total}] {drug}: failed | {exc}")
                traceback.print_exc()

    print("\n" + "=" * 80)
    print("Run Summary")
    print(f"Successful: {len(successes)}")
    print(f"Failed    : {len(failures)}")
    if failures:
        print("Failures:")
        for failure in failures:
            print(f"  - {failure['drug_name']}: {failure['error']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
