import asyncio
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.api_core.exceptions import ResourceExhausted, InternalServerError, ServiceUnavailable
from google.genai import types
from json_repair import repair_json

from constants import (
    BQ_PROJECT_ID,
    BQ_DATASET,
    BQ_TABLE,
    GEMINI_BRAND_AND_INNOVATOR_MODEL,
    GEMINI_LITIGATION_SEARCH_MODEL,
    LITIGATION_SEARCH_TEMPERATURE,
    BRAND_LOOKUP_TEMPERATURE,
    PATENTS_PER_LLM_CALL,
    PATENT_GROUP_THREAD_BATCH_SIZE,
)
from prompts import BRAND_AND_INNOVATOR_PROMPT, LITIGATION_SEARCH_PROMPT

load_dotenv()


gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Retriable errors for Gemini API
RETRIABLE_ERRORS_ALL = (ResourceExhausted, InternalServerError, ServiceUnavailable)
RETRIABLE_ERRORS_RATE_LIMIT = (ResourceExhausted,)


async def list_all_litigations(
    drug_name: str,
) -> dict:
    """
    Find all patent litigations and court cases for a drug.

    Searches for:
    - ANDA Paragraph IV patent challenges (US)
    - Inter Partes Review (IPR) at PTAB
    - European Patent Office (EPO) oppositions
    - India patent litigation (Delhi High Court)
    - Compounding pharmacy lawsuits

    Args:
        drug_name: Drug molecule name (e.g., "semaglutide")

    Returns:
        dict: {
            "drug_name": str,
            "brand_names": list,
            "innovator": str,
            "litigations": list of litigation dicts,
            "litigations_by_type": dict grouped by case type,
            "markdown_tables": dict of markdown tables by type,
            "summary": str,
            "analysis_date": str,
            "search_time_seconds": float,
            "statistics": {
                "total_cases": int,
                "by_type": dict,
                "unique_challengers": int
            }
        }
    """
    t0 = time.time()
    print(f"[Patent Litigation] Finding litigation/court cases for {drug_name}...")

    tools = [types.Tool(googleSearch=types.GoogleSearch())]

    brand_lookup_config = types.GenerateContentConfig(
        tools=tools, 
        temperature=BRAND_LOOKUP_TEMPERATURE
        )

    litigation_search_config = types.GenerateContentConfig(
        tools=tools,
        temperature=LITIGATION_SEARCH_TEMPERATURE,
    )

    # ── STEP 1: Get brand names and innovator ──
    brand_names, innovator = await _get_brand_and_innovator(drug_name, brand_lookup_config)

    # ── STEP 2: Get the list of patents for the drug from BigQuery ──
    print(f"[Patent Litigation] Step 2: Retrieving patents from BigQuery...")
    patents = _get_patent_numbers_from_bigquery(drug_name)
    print(f"[Patent Litigation] Found {len(patents)} patents for {drug_name}")

    # ── STEP 3: Search litigation for grouped patents across all categories ──
    print(f"[Patent Litigation] Step 3: Searching litigation for grouped patents...")
    all_litigations = await _patent_level_litigation_search(
        patents=patents,
        drug_name=drug_name,
        innovator=innovator,
        config=litigation_search_config,
    )

    print(f"[Patent Litigation] Found {len(all_litigations)} unique cases across {len(patents)} patents")

    # ── STEP 4: Consolidate and organize results ──
    print(f"[Patent Litigation] Step 4: Consolidating results...")
    all_litigations, cases_by_type = await _consolidate_litigation_results(all_litigations)

    # ── STEP 6: Generate summary ──
    print(f"[Patent Litigation] Step 6: Generating summary...")
    summary = _generate_summary(all_litigations, cases_by_type)

    # ── STEP 7: Compile results ──
    litigation_data = {
        "drug_name": drug_name,
        "brand_names": brand_names,
        "innovator": innovator,
        "litigations": all_litigations,
        "litigations_by_type": cases_by_type,
        "summary": summary,
        "analysis_date": datetime.now().strftime("%Y-%m-%d"),
        "search_time_seconds": round(time.time() - t0, 1),
        "statistics": {
            "total_cases": len(all_litigations),
            "by_type": {k: len(v) for k, v in cases_by_type.items()},
            "unique_challengers": len(set(lit.get("challenger", "") for lit in all_litigations if lit.get("challenger"))),
        },
    }

    print(f"[Patent Litigation] Found {len(all_litigations)} total litigation(s) in {time.time()-t0:.1f}s")
    return litigation_data


async def _gemini_generate_with_retry(
    model: str,
    contents,
    config,
    max_retries: int = 3,
    base_delay: float = 2.0,
    rate_limit_only: bool = False,
):
    """
    Wrapper for gemini_client.aio.models.generate_content with exponential backoff retry.

    Args:
        rate_limit_only: If True, only retry on ResourceExhausted (429).
                        If False, also retry on InternalServerError (500), ServiceUnavailable (503).
    """
    retriable_errors = RETRIABLE_ERRORS_RATE_LIMIT if rate_limit_only else RETRIABLE_ERRORS_ALL
    last_exception = None

    for attempt in range(max_retries + 1):
        try:
            return await gemini_client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except retriable_errors as e:
            last_exception = e
            if attempt == max_retries:
                print(f"[Gemini Retry] All {max_retries} retries exhausted: {type(e).__name__}")
                raise

            delay = base_delay * (2 ** attempt) * (1 + random.uniform(0, 0.25))
            print(f"[Gemini Retry] Attempt {attempt + 1}/{max_retries} failed: {type(e).__name__}. Retrying in {delay:.1f}s...")
            await asyncio.sleep(delay)

    raise last_exception


def _gemini_generate_with_retry_sync(
    model: str,
    contents,
    config,
    max_retries: int = 3,
    base_delay: float = 2.0,
    rate_limit_only: bool = False,
):
    """Sync wrapper for gemini_client.models.generate_content with exponential backoff retry."""
    retriable_errors = RETRIABLE_ERRORS_RATE_LIMIT if rate_limit_only else RETRIABLE_ERRORS_ALL
    last_exception = None

    for attempt in range(max_retries + 1):
        try:
            return gemini_client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except retriable_errors as e:
            last_exception = e
            if attempt == max_retries:
                print(f"[Gemini Retry] All {max_retries} retries exhausted: {type(e).__name__}")
                raise

            delay = base_delay * (2 ** attempt) * (1 + random.uniform(0, 0.25))
            print(f"[Gemini Retry] Attempt {attempt + 1}/{max_retries} failed: {type(e).__name__}. Retrying in {delay:.1f}s...")
            time.sleep(delay)

    raise last_exception


async def _get_brand_and_innovator(drug_name: str, config: types.GenerateContentConfig) -> tuple:
    """Retrieve brand names and innovator for a drug.
    
    Args:
        drug_name: Drug molecule name
        config: Gemini API configuration
    
    Returns:
        tuple: (brand_names list, innovator string)
    """
    print(f"[Patent Litigation] Step 1: Finding brand names and innovator...")
    
    brand_names = []
    innovator = ""
    try:
        brand_resp = await _gemini_generate_with_retry(
            model=GEMINI_BRAND_AND_INNOVATOR_MODEL,
            contents=BRAND_AND_INNOVATOR_PROMPT.format(drug_name=drug_name), 
            config=config
        )
        brand_json = _extract_json_from_response(brand_resp.text.strip())
        if brand_json:
            brand_data = repair_json(brand_json)
            if isinstance(brand_data, str):
                brand_data = json.loads(brand_data)
            brand_names = brand_data.get("brand_names", []) or []
            innovator = brand_data.get("innovator", "") or ""
            print(f"[Patent Litigation] Found brands: {', '.join(brand_names) if brand_names else 'none'}, Innovator: {innovator}")
    except Exception as e:
        print(f"[Patent Litigation] Brand lookup error: {e}")
    
    return brand_names, innovator


async def _patent_level_litigation_search(
    patents: list,
    drug_name: str,
    innovator: str,
    config: types.GenerateContentConfig,
) -> list:
    """Run grouped litigation search with semaphore-controlled concurrency."""
    if not patents:
        return []

    total_patents = len(patents)
    patent_groups = [
        patents[i:i + PATENTS_PER_LLM_CALL]
        for i in range(0, len(patents), PATENTS_PER_LLM_CALL)
    ]
    semaphore = asyncio.Semaphore(PATENT_GROUP_THREAD_BATCH_SIZE)

    async def _run_patent_group(patent_group: list) -> tuple[int, list]:
        async with semaphore:
            group_litigations = await asyncio.to_thread(
                _search_litigation_for_patent_group_sync,
                patent_group,
                drug_name,
                innovator,
                config,
            )
            return len(patent_group), group_litigations

    print(
        f"[Patent Litigation] Concurrency limit: {PATENT_GROUP_THREAD_BATCH_SIZE} patent-group task(s) at a time, "
        f"with up to {PATENTS_PER_LLM_CALL} patents per call..."
    )
    progress_interval_patents = 10 if total_patents >= 50 else 5
    print(
        f"[Patent Litigation] Progress updates every {progress_interval_patents} patents "
        f"for {total_patents} total patents..."
    )

    tasks = [asyncio.create_task(_run_patent_group(patent_group)) for patent_group in patent_groups]
    all_litigations = []
    completed_patents = 0
    completed_groups = 0
    total_groups = len(patent_groups)
    next_progress_milestone = min(progress_interval_patents, total_patents)

    for task in asyncio.as_completed(tasks):
        group_patent_count, group_litigations = await task
        completed_patents += group_patent_count
        completed_groups += 1
        all_litigations.extend(group_litigations)

        should_print_progress = (
            completed_patents >= next_progress_milestone
            or completed_patents == total_patents
        )
        if should_print_progress:
            completion_pct = (completed_patents / total_patents) * 100
            print(
                f"[Patent Litigation] Progress: {completed_patents}/{total_patents} patents "
                f"({completion_pct:.1f}%) processed across {completed_groups}/{total_groups} groups"
            )
            while next_progress_milestone <= completed_patents:
                next_progress_milestone += progress_interval_patents

    return all_litigations


def _search_litigation_for_patent_group_sync(
    patent_numbers: list,
    drug_name: str,
    innovator: str,
    config: types.GenerateContentConfig,
) -> list:
    """Search all litigation categories for a group of patents using one LLM call.
    
    Args:
        patent_numbers: Patent numbers to search in one call
        drug_name: The drug molecule name
        innovator: The patent holder/innovator company
        config: Gemini API configuration
    
    Returns:
        list: Flat list of litigation dicts for all patents in the group
    """
    if not patent_numbers:
        return []

    patent_numbers_text = "\n".join(f"- {p}" for p in patent_numbers)
    prompt = LITIGATION_SEARCH_PROMPT.format(
        drug_name=drug_name,
        innovator=innovator,
        patent_numbers=patent_numbers_text,
    )

    try:
        resp = _gemini_generate_with_retry_sync(
            model=GEMINI_LITIGATION_SEARCH_MODEL,
            contents=prompt,
            config=config,
        )
        if not resp.text:
            return []
        json_str = _extract_json_from_response(resp.text.strip())
        if json_str:
            data = repair_json(json_str)
            if isinstance(data, str):
                data = json.loads(data)

            # Ensure data is a list and only includes requested patents.
            if isinstance(data, list):
                requested_patents = {str(p) for p in patent_numbers}
                return [
                    item
                    for item in data
                    if isinstance(item, dict)
                    and str(item.get("patent_number", "")) in requested_patents
                ]
            return []
    except Exception as e:
        print(f"[Patent Litigation] Search error for patent group {patent_numbers}: {e}")
    return []


async def _consolidate_litigation_results(
    patent_results: list
) -> list:
    """Consolidate and organize litigation results by case type.
    
    Args:
        patent_results: List of litigation dicts from all patents
    
    Returns:
        tuple: (all_litigations list, cases_by_type dict)
    """
    cases_by_type = {}
    
    for lit in patent_results:
        case_type = lit.get("case_type", "Other")
        if case_type not in cases_by_type:
            cases_by_type[case_type] = []
        cases_by_type[case_type].append(lit)
    
    return patent_results, cases_by_type


def _generate_summary(all_litigations: list, cases_by_type: dict) -> str:
    """Generate a summary of litigation findings.
    
    Args:
        all_litigations: All litigation records
        cases_by_type: Litigation records grouped by type
    
    Returns:
        str: Summary text
    """
    summary = f"Found {len(all_litigations)} litigation cases across {len(cases_by_type)} categories. "
    challengers = set(lit.get('challenger', '') for lit in all_litigations if lit.get('challenger'))
    summary += f"Key challengers: {', '.join(list(challengers)[:5])}"
    return summary


def _extract_json_from_response(text: str) -> str:
    """Extract JSON object/array from Gemini response text."""
    if not text or not text.strip():
        return ""

    text = text.strip()

    # Remove markdown code blocks
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    # Find first JSON structure (object or array)
    obj_start = text.find('{')
    arr_start = text.find('[')

    # Determine which comes first
    if obj_start == -1 and arr_start == -1:
        return ""
    elif obj_start == -1:
        start = arr_start
        opening, closing = '[', ']'
    elif arr_start == -1:
        start = obj_start
        opening, closing = '{', '}'
    else:
        start = min(obj_start, arr_start)
        opening, closing = ('{', '}') if start == obj_start else ('[', ']')

    # Track depth to find matching close
    depth = 0
    in_string = False
    escape_next = False

    for i in range(start, len(text)):
        char = text[i]

        if escape_next:
            escape_next = False
            continue

        if char == '\\':
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if not in_string:
            if char == opening:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]

    # If we didn't find a match, return what we have
    return text[start:]


def _get_patent_numbers_from_bigquery(molecule_name: str) -> list:
    """Query BigQuery for distinct patent numbers matching the given molecule name.
    Args:
        molecule_name: The molecule name to search for
    Returns:
        list: List of distinct patent numbers
    """
    BQ_SERVICE_ACCOUNT = os.getenv("BQ_SERVICE_ACCOUNT")
    if not BQ_SERVICE_ACCOUNT:
        print("⚠️  BQ_SERVICE_ACCOUNT not set in .env -- skipping BigQuery.")
        return []
    bq_sa_path = Path(BQ_SERVICE_ACCOUNT)
    if not bq_sa_path.exists():
        print(f"⚠️  Key file not found: {bq_sa_path}")
        return []
    try:
        from google.cloud import bigquery
        client = bigquery.Client.from_service_account_json(str(bq_sa_path))
    except Exception as e:
        print(f"⚠️  BigQuery auth failed: {e}")
        return []

    sql = f"""
        SELECT DISTINCT patent_number
        FROM `{BQ_PROJECT_ID}.{BQ_DATASET}.{BQ_TABLE}`
        WHERE LOWER(molecule_name) = '{molecule_name.lower().strip()}'
        ORDER BY patent_number
    """
    print("Executing BigQuery query for distinct patent numbers...")
    try:
        rows = [row.patent_number for row in client.query(sql).result()]
        print(f"✓ Retrieved {len(rows)} distinct patent numbers from BigQuery")
        return rows
    except Exception as e:
        print(f"⚠️  BigQuery query error: {e}")
        return []
