from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from google.api_core.exceptions import ResourceExhausted
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.graph.state import ResearchState
from app.utils.logger import logger


llm = ChatGoogleGenerativeAI(
    model=settings.gemini.GEMINI_FACTCHECKER_MODEL,
    google_api_key=settings.gemini.GOOGLE_API_KEY,
    temperature=0.1,
    convert_system_message_to_human=True,
)


def _build_sources_corpus(search_results: List[Dict[str, Any]]) -> str:
    """
    Build a textual corpus from search_results for fact-checking.
    """
    if not search_results:
        return "No external sources available."

    blocks: List[str] = []
    for idx, item in enumerate(search_results, start=1):
        url = item.get("url") or ""
        title = item.get("title") or ""
        content = item.get("content") or ""
        blocks.append(
            f"[SOURCE {idx}]\n"
            f"URL: {url}\n"
            f"TITLE: {title}\n"
            f"CONTENT:\n{content}\n"
        )
    return "\n\n".join(blocks)


def _build_factcheck_prompt(report: str, sources_corpus: str) -> str:
    return (
        "You are the Fact-Checker Agent in an autonomous research system.\n\n"
        "You will receive:\n"
        "1) A research report in Markdown.\n"
        "2) A set of source documents.\n\n"
        "Your tasks:\n"
        "- Extract every factual claim from the report (numbers, dates, rankings, "
        "comparisons, concrete statements about reality).\n"
        "- For each claim, cross-reference the provided sources.\n"
        "- Label each claim with one of:\n"
        "  * 'VERIFIED' (supported by the sources),\n"
        "  * 'UNVERIFIED' (not clearly supported),\n"
        "  * 'CONTRADICTED' (explicitly contradicted by the sources).\n"
        "- Assign a confidence score between 0.0 and 1.0 based on how strong the "
        "support or contradiction is.\n\n"
        "Respond ONLY as compact JSON in this format:\n"
        '{\n'
        '  "claims": [\n'
        '    {\n'
        '      "text": "exact claim text from the report",\n'
        '      "label": "VERIFIED|UNVERIFIED|CONTRADICTED",\n'
        '      "confidence": 0.0\n'
        "    },\n"
        "    ...\n"
        "  ]\n"
        "}\n\n"
        "REPORT (Markdown):\n"
        f"{report}\n\n"
        "SOURCES:\n"
        f"{sources_corpus}\n\n"
        "Now produce the JSON."
    )


def _parse_claims(raw_text: str) -> List[Dict[str, Any]]:
    raw_text = raw_text.strip()

    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return []

    claims = data.get("claims") or []
    if not isinstance(claims, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for c in claims:
        if not isinstance(c, dict):
            continue
        text = str(c.get("text") or "").strip()
        if not text:
            continue
        label = str(c.get("label") or "UNVERIFIED").upper()
        if label not in {"VERIFIED", "UNVERIFIED", "CONTRADICTED"}:
            label = "UNVERIFIED"
        try:
            confidence = float(c.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        normalized.append(
            {
                "text": text,
                "label": label,
                "confidence": max(0.0, min(confidence, 1.0)),
            }
        )
    return normalized


def _inject_labels_into_report(report: str, claims: List[Dict[str, Any]]) -> str:
    """
    Inject verification labels inline into the report.
    We annotate the first occurrence of each claim text with a short marker.
    """
    updated = report
    for claim in claims:
        text = claim["text"]
        label = claim["label"]

        if label == "VERIFIED":
            marker = " [VERIFIED ✓]"
        elif label == "CONTRADICTED":
            marker = " [CONTRADICTED ✗]"
        else:
            marker = " [UNVERIFIED ⚠️]"

        # Replace only the first occurrence to avoid overly noisy annotations.
        idx = updated.find(text)
        if idx == -1:
            continue
        replacement = text + marker
        updated = updated[:idx] + replacement + updated[idx + len(text) :]

    return updated


async def run_fact_checker(state: ResearchState) -> ResearchState:
    """
    Fact-Checker Agent:
    - Extracts factual claims from the draft report.
    - Cross-references them against search_results.
    - Labels each claim and computes an overall confidence score.
    - Injects labels back into the report and optionally prepends a low-confidence
      warning banner.
    """
    draft_report = state.get("draft_report") or ""
    search_results: List[Dict[str, Any]] = state.get("search_results") or []
    if not draft_report:
        logger.warning("fact_checker_missing_report")
        state["error"] = "Missing draft report for fact-checking."
        return state

    sources_corpus = _build_sources_corpus(search_results)
    prompt = _build_factcheck_prompt(draft_report, sources_corpus)

    start_ms = int(time.monotonic() * 1000)
    status = "success"
    model_used = settings.gemini.GEMINI_FACTCHECKER_MODEL
    claims: List[Dict[str, Any]] = []

    for attempt in range(2):  # initial + one retry on ResourceExhausted
        try:
            response = await llm.ainvoke(prompt)
            text = response.content if hasattr(response, "content") else str(response)
            claims = _parse_claims(text)
            break
        except ResourceExhausted as exc:
            logger.warning(
                "fact_checker_resource_exhausted",
                attempt=attempt + 1,
                error=str(exc),
            )
            if attempt == 0:
                await asyncio.sleep(60)
                continue
            status = "failed"
            state["error"] = "Fact-checker API quota exhausted."
            break
        except Exception as exc:  # noqa: BLE001
            logger.error("fact_checker_unexpected_error", error=str(exc))
            status = "failed"
            state["error"] = "Unexpected error in fact-checker agent."
            break

    if not claims:
        # If we couldn't parse any claims, keep the original report and set low confidence.
        confidence_score = 0.0
        verified_report = draft_report
    else:
        total_claims = len(claims)
        verified_count = sum(1 for c in claims if c["label"] == "VERIFIED")
        confidence_score = verified_count / total_claims if total_claims else 0.0

        annotated_report = _inject_labels_into_report(draft_report, claims)

        if confidence_score < 0.6:
            banner = (
                f"> ⚠️ LOW CONFIDENCE WARNING: Score is {confidence_score * 100:.1f}%."
                " Please verify sources independently.\n\n"
            )
            verified_report = banner + annotated_report
        else:
            verified_report = annotated_report

    state["verified_report"] = verified_report
    state["confidence_score"] = confidence_score

    duration_ms = int(time.monotonic() * 1000) - start_ms
    agent_logs = state.get("agent_logs") or []
    agent_logs.append(
        {
            "agent_name": "fact_checker",
            "model_used": model_used,
            "action": "verify_claims",
            "timestamp": "",
            "duration_ms": duration_ms,
            "status": status,
        }
    )
    state["agent_logs"] = agent_logs

    if status == "success":
        state["status"] = "completed"

    return state

