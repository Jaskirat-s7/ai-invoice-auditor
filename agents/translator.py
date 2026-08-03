"""Translator agent — renders invoice line items into English.

Previously this made **two** sequential Groq calls per invoice: one to
translate, then a second whose entire job was to return a single confidence
float. That second round-trip cost a full network hop and a model turn to
produce one number the translating model already knew.

Both are now a single structured-output call: the model returns the translated
line items *and* its confidence in one response, validated against a Pydantic
schema. This takes the pipeline from 4 sequential Groq calls per invoice to 3.
"""

import os
from typing import List

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

import cache
from graph_utils.instrumentation import timed_llm_invoke


class TranslatedLineItem(BaseModel):
    """Mirrors the extractor's LineItem shape so downstream consumers are unchanged."""
    item_code: str = Field(default="", description="SKU / item code, unchanged from source")
    description: str = Field(default="", description="Line description, translated to English")
    qty: str = Field(default="", description="Quantity, numerically unchanged")
    unit_price: str = Field(default="", description="Unit price, numerically unchanged")
    total: str = Field(default="", description="Line total, numerically unchanged")


class TranslationResult(BaseModel):
    """Translation plus self-reported confidence, returned in one call."""
    translation: List[TranslatedLineItem] = Field(
        default_factory=list,
        description="The translated line items, same count and order as the input.",
    )
    translation_confidence: float = Field(
        default=1.0,
        description=(
            "Confidence in the translation, 0 to 1. Return exactly 1.0 when the "
            "source text is already English and was copied through unchanged."
        ),
    )


# Uses the REASON model, not the small BASE model, and that choice is load-bearing:
# llama-3.1-8b-instant cannot emit a nested array through Groq's tool-call API.
# Measured 9/9 failures with `/translation: expected array, but got string` —
# it returns the array as a JSON *string*. llama-3.3-70b-versatile handles the
# same schema correctly. See BENCHMARKS.md "Translation was silently broken".
_TRANSLATOR_MODEL = os.environ.get("GROQ_REASON_MODEL", "llama-3.3-70b-versatile")

# temperature=0: translating structured invoice rows is a deterministic
# transformation, not a creative task. Sampling only adds variance to numbers
# that are then validated arithmetically downstream.
_translator_llm = ChatGroq(
    model=_TRANSLATOR_MODEL,
    temperature=0,
    api_key=os.environ.get("GROQ_API_KEY"),
)
_translator_structured = _translator_llm.with_structured_output(
    TranslationResult,
    method="function_calling",
    include_raw=True,
)


SYSTEM_PROMPT = """\
You are a professional financial-document translation system.
Translate the given invoice line items into English.

Rules:
1. Preserve numbers, currency symbols and formatting exactly. Never convert
   amounts or change decimal separators.
2. Translate the remaining text (descriptions, units).
3. Do not add, remove or reorder line items. Return the same count, same order.
4. Set translation_confidence to your confidence in the translation, 0 to 1.
   If the source is already English and passes through unchanged, return 1.0."""


def translate(state):
    print("[INFO] Translating extracted data")
    invoice = state.setdefault("invoice_json", {})
    line_items = invoice.get("line_item") or []
    if not line_items:
        invoice["line_item"] = []
        invoice["translation_confidence"] = 1.0
        return state
    transres = translation(line_items)
    invoice["line_item"] = transres["translation"]
    invoice["translation_confidence"] = transres["translation_confidence"]
    return state


def translation(text) -> dict:
    """Translate line items and report confidence in a single LLM call.

    On failure the source rows pass through untranslated, but confidence is set
    to 0.0, NOT 1.0.

    This is a deliberate behaviour change. The previous version returned 1.0 on
    the fallback path, and 1.0 is the sentinel meaning "source was already
    English". A failed translation of a German invoice therefore scored as a
    perfectly confident English one and sailed past the
    `auto_approve_confidence_threshold` check in reporting_agent, auto-approving
    an invoice nobody had translated. 0.0 routes it to manual review instead.
    For a financial auditing tool, failing to a human is the safe direction.
    """
    prompt = f"{SYSTEM_PROMPT}\n\nInvoice line items:\n{text}"
    return cache.get_or_compute(
        cache.llm_key(_TRANSLATOR_MODEL, prompt),
        lambda: _translate_uncached(prompt, text),
        cache.TTL_LLM,
    )


def _translate_uncached(prompt: str, text) -> dict:
    try:
        envelope = timed_llm_invoke(
            _translator_structured, prompt, "translate.text",
            model=_TRANSLATOR_MODEL, temperature=0,
        )
        result = envelope.get("parsed") if isinstance(envelope, dict) else envelope
        if result is None:
            raise ValueError("no parsed translation result")
        items = [li.model_dump() for li in result.translation]
        if not items:
            raise ValueError("empty translation")
        confidence = float(result.translation_confidence)
        # Clamp: models occasionally emit percentages or out-of-range values.
        confidence = min(max(confidence, 0.0), 1.0)
        return {"translation": items, "translation_confidence": confidence}
    except Exception as e:
        print(f"[translate] FAILED, passing source through untranslated and "
              f"flagging for review: {type(e).__name__}: {e}")
        return {"translation": text, "translation_confidence": 0.0}
