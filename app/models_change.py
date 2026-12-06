"""Pydantic models for email change requests and the content/spec sheet."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChangeRequest(BaseModel):
    id: str  # "E1".."En"
    element: str  # e.g. "Net quantity", "Ingredient: oil", "Marketing copy", "Barcode"
    action: Literal["replace", "remove", "add", "hold"]  # LLM "keep" is dropped upstream
    current_value_hint: str | None = None  # what it is today per the email
    new_value: str | None = None  # None for hold / remove-without-replacement
    source_quote: str  # VERBATIM substring of the email
    quote_verified: bool = False
    confidence: float  # 0..1
    notes: str | None = None
    # False when new_value / current_value_hint do not appear in the email text (see
    # email_parser.verify_changes); such changes have confidence capped at 0.3.
    value_grounded: bool = True


class KeepRequest(BaseModel):
    """The email asks to leave something exactly as it is: a constraint on the brief, not a change."""

    target: str  # what to keep, as the email names it ("GOLDEN GRAIN", "WHOLESOME MORNINGS", "barcode")
    element: str = ""  # the kind of thing, when the email says it ("logo", "tagline", "net weight")
    source_quote: str  # verbatim clause from the email


class EmailExtraction(BaseModel):
    changes: list[ChangeRequest]
    unclear_points: list[str] = Field(default_factory=list)
    extractor: Literal["llm", "rules"]
    keep: list[KeepRequest] = Field(default_factory=list)


class SpecSheet(BaseModel):
    fields: dict[str, str]  # label -> value ("UPC / Barcode" -> "1 20000 00003 6")
    field_notes: dict[str, str] = Field(default_factory=dict)
    nutrition: dict[str, dict[str, str]]  # nutrient -> {"amount": "15g", "dv": "2.2%*"}
    source: str
    # nutrient -> basis label (e.g. "250g", "480g") -> {"amount", "dv"}. `nutrition` above is the
    # column exactly as printed in col B, i.e. the primary basis.
    nutrition_by_basis: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict)
    nutrition_primary_basis: str = ""  # header of col B, e.g. "250g"
    portions_selected: str = ""  # "Portions Selected" field, e.g. "480g"
