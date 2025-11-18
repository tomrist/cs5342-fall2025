"""Claim extraction and fact-checking module."""

from typing import Dict, Optional
from openai import OpenAI
import json
import time

from .fda_lookup import get_fda_labeling

try:
    from .automated_labeler import LLM_MODEL
except ImportError:
    LLM_MODEL = "gpt-5-mini"

_openai_client = None

def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client

def extract_claim(text: str, drug_name: str) -> Dict:
    """Extract indication claim (what condition drug treats).
    
    Args:
        text: Post content text
        drug_name: Name of the drug
        
    Returns:
        Dict with keys: "has_claim" (bool), "claim_text" (str)
    """
    start = time.time()
    
    prompt = f"""Does this post make a specific claim about what condition {drug_name} treats?

Post: {text}

Extract ONLY claims about what disease/condition the drug treats. Ignore dosage, safety, interactions, side effects.

Output JSON:
{{"has_claim": true/false, "claim_text": "claim text or empty string"}}"""
    
    client = _get_openai_client()
    response = client.responses.create(model=LLM_MODEL, input=prompt)
    
    elapsed = time.time() - start
    print(f"    ⏱️  extract_claim({drug_name}): {elapsed:.2f}s")
    
    try:
        return json.loads(response.output_text.strip())
    except json.JSONDecodeError:
        return {"has_claim": False, "claim_text": ""}


def fact_check_claim(claim_text: str, drug_name: str, threshold: float = 0.5, labeling: Optional[Dict] = None) -> Dict:
    """Fact-check if claim matches FDA-approved indication.
    
    Args:
        claim_text: The claim to fact-check
        drug_name: Name of the drug
        threshold: Confidence threshold for support (default: 0.5)
        labeling: Optional pre-fetched FDA labeling dict (avoids API call if provided)
        
    Returns:
        Dict with keys: "supported" (bool/None), "evidence" (str)
    """
    
    start = time.time()
    
    prep_start = time.time()
    if labeling is None:
        labeling = get_fda_labeling(drug_name)
    indications = labeling.get("indications", []) if labeling else []
    
    if not indications:
        elapsed = time.time() - start
        print(f"    ⏱️  fact_check_claim({drug_name}): {elapsed:.2f}s")
        return {"supported": None, "evidence": "No FDA indication data"}
    
    fda_text = "\n".join(f"- {ind}" for ind in indications[:2])
    if len(fda_text) > 1500:
        fda_text = fda_text[:1500] + "\n... (truncated)"
    
    prompt = f"""Claim: {claim_text}

FDA-approved uses for {drug_name}:
{fda_text}

Does the claim match FDA uses? Output JSON:
{{"confidence": 0.0-1.0, "contradicted": true/false, "evidence": "brief"}}"""
    
    prep_time = time.time() - prep_start
    print(f"      ⏱️  Prompt prep: {prep_time:.3f}s (prompt: {len(prompt)} chars, {len(prompt.split())} words)")
    
    llm_start = time.time()
    client = _get_openai_client()
    response = client.responses.create(model=LLM_MODEL, input=prompt)
    llm_time = time.time() - llm_start
    print(f"      ⏱️  LLM API call: {llm_time:.2f}s")
    
    elapsed = time.time() - start
    print(f"    ⏱️  fact_check_claim({drug_name}): {elapsed:.2f}s")
    
    try:
        result = json.loads(response.output_text.strip())
        if result.get("contradicted"):
            return {"supported": False, "evidence": result.get("evidence", "")}
        return {
            "supported": float(result.get("confidence", 0.0)) >= threshold,
            "evidence": result.get("evidence", "")
        }
    except (json.JSONDecodeError, ValueError, KeyError):
        return {"supported": None, "evidence": "Could not verify claim"}