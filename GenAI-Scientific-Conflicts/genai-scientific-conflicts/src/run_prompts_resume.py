import argparse
import json
import os
import time
from pathlib import Path
from typing import Literal
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError
from pydantic import BaseModel, Field

ConflictType = Literal[
    "methodological_disagreement",
    "contradictory_results",
    "scope_or_generalizability_mismatch",
    "terminological_or_definitional_shift",
    "baseline_or_metric_mismatch",
    "interpretation_or_causal_claim_dispute",
]


class ConflictDetectionOutput(BaseModel):
    conflicting_claim: str = Field(
        description="Concise summary of the core conflicting claim between Paper A and Paper B."
    )
    conflict_type: ConflictType = Field(
        description="Primary conflict category from the six allowed snake_case types."
    )
    explanation: str = Field(
        description="2 to 4 sentences explaining the disagreement, supporting evidence, and any shared ground."
    )


SYSTEM_INSTRUCTION = (
    "You are a rigorous scientific conflict-detection analyst. "
    "Analyze the provided excerpts from Paper A and Paper B accurately without inventing facts, "
    "select the single best conflict_type from the allowed schema enum, and write an explanation "
    "of strictly 2 to 4 sentences."
)

STRATEGIES = {
    "strategy1_zeroshot": (
        "Pair ID: {pair_id}\nDomain: {domain}\n\n"
        "Paper A:\n{paper_a}\n\n"
        "Paper B:\n{paper_b}\n\n"
        "Identify the conflicting claim, classify the primary conflict_type, "
        "and provide a 2-4 sentence explanation."
    ),
    "strategy2_contrastive": (
        "Pair ID: {pair_id}\nDomain: {domain}\n\n"
        "Paper A:\n{paper_a}\n\n"
        "Paper B:\n{paper_b}\n\n"
        "Contrast Paper A and Paper B explicitly across: (1) evaluation/validation methodology or "
        "metrics/scope, and (2) whether the disagreement is a direct result clash vs. a "
        "methodological/metric/scope mismatch. Choose the single best conflict_type and write a "
        "2-4 sentence explanation grounded in specific details from both papers."
    ),
}


def generate_with_retry(
    client: genai.Client,
    model_name: str,
    prompt: str,
    max_retries: int = 5,
) -> ConflictDetectionOutput:
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=ConflictDetectionOutput,
                    temperature=0.0,
                ),
            )
            return ConflictDetectionOutput.model_validate_json(response.text)
        except ServerError as exc:
            if attempt == max_retries:
                raise
            wait_s = 2 ** attempt
            print(f"[RETRY {attempt}/{max_retries}] ServerError ({exc.code}); waiting {wait_s}s...")
            time.sleep(wait_s)
        except APIError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                wait_s = 2 ** attempt
                print(f"[RETRY {attempt}/{max_retries}] APIError ({exc.code}); waiting {wait_s}s...")
                time.sleep(wait_s)
            else:
                raise
    raise RuntimeError("Unreachable retry loop exit.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume scientific conflict prompting runs.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output JSON files.")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in your environment before running.")

    repo_root = Path(__file__).resolve().parent.parent
    input_path = repo_root / "data" / "paper_inputs.json"
    out_dir = repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")

    pairs = json.loads(input_path.read_text(encoding="utf-8"))

    for pair in pairs:
        for strategy_name, template in STRATEGIES.items():
            out_file = out_dir / f"{pair['pair_id']}_{strategy_name}.json"
            if out_file.exists() and not args.force:
                print(f"[SKIP] {out_file.name} already exists")
                continue

            prompt = template.format(
                pair_id=pair["pair_id"],
                domain=pair["domain"],
                paper_a=pair["paper_a_excerpt"].strip(),
                paper_b=pair["paper_b_excerpt"].strip(),
            )
            parsed = generate_with_retry(client, model_name, prompt)
            payload = {
                "pair_id": pair["pair_id"],
                "strategy": strategy_name,
                "model": model_name,
                **parsed.model_dump(),
            }
            out_file.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"[OK] {out_file.name} -> {parsed.conflict_type}")


if __name__ == "__main__":
    main()