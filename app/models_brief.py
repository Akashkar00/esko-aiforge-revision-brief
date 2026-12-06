"""Pydantic v2 models for the revision brief (Phase 2)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.models_artwork import BBox

SourceType = Literal["email", "rule", "user", "spec", "ai", "auto"]
# How an indirect (derived) row was found: the AI proposed it and a rule confirmed it, a rule
# caught it that the AI missed, or only the AI proposed it (no rule backs it: human review).
Verification = Literal["verified", "rule_only", "ai_only", "rules_mode"]
Category = Literal["explicit", "derived"]
Status = Literal["proposed", "needs_input", "hold", "accepted", "edited", "rejected"]


class BriefRow(BaseModel):
    id: str  # "R1".."Rn"
    element: str
    current_value: str  # exact artwork text, or "—" if new / absent
    new_value: str  # or "TBC — <what is awaited>"
    location: str  # "<panel> — <where in panel>"
    rects: list[BBox] = Field(default_factory=list)  # PDF points; [] if not on artwork
    reason: str
    source: str  # email quote | rule citation | "User answer: ..." | "Content sheet: <field>"
    source_type: SourceType
    category: Category
    status: Status = "proposed"
    confidence: float = 0.8
    question_ids: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)  # short machine-checkable facts
    ai_suggested: bool = False
    # extras for the UI / do-not-change bookkeeping
    key: str = ""  # stable rule key, e.g. "E1", "D6"
    element_ids: list[str] = Field(default_factory=list)  # artwork element ids this row touches
    # set when an answer knowingly keeps a non-compliant state (e.g. net quantity off the PDP,
    # NO ADDED SUGAR kept with sugar ingredients); None otherwise
    compliance_risk: str | None = None
    # business-language one-liner shown first in the UI (the cited `reason` stays the full text)
    plain_reason: str = ""
    # regulation / rule citation behind a derived row (kept even when the source becomes an answer)
    citation: str = ""
    # derived rows only: how the row was found (None for rows requested in the email)
    verification: Verification | None = None
    ai_note: str = ""  # what the AI said about this impact, when it found it
    # confirmed = ready to apply (email instruction or rule-verified consequence);
    # needs_info = genuine missing information (an open question or a hold);
    # recommendation = optional good practice the designer may skip
    tier: Literal["confirmed", "needs_info", "recommendation"] | None = None
    optional: bool = False  # set by the builder: this row is advice, not a required change
    # keys of the rows this row's value is computed from; an open one keeps this row open too
    depends_on: list[str] = Field(default_factory=list)


class Question(BaseModel):
    id: str
    text: str
    why: str  # 1 sentence + citation
    options: list[str] = Field(default_factory=list)
    allow_free_text: bool = True
    affects: list[str] = Field(default_factory=list)  # row ids
    answer: str | None = None
    # "user" = answered by the person, "auto" = a rulebook default the person can override
    answered_by: Literal["user", "auto"] | None = None
    # True when no rule or input can decide it: only the business can answer
    essential: bool = True
    auto_reason: str = ""  # plain-language reason for the default, when answered_by == "auto"


class Finding(BaseModel):
    id: str  # "C1".. conflicts, "N1".. noticed
    kind: Literal["conflict", "noticed"]
    title: str
    detail: str
    evidence: list[str] = Field(default_factory=list)
    citation: str | None = None
    question_id: str | None = None


class KeepItem(BaseModel):
    element: str
    current_value: str
    location: str
    reason: str


class Brief(BaseModel):
    rows: list[BriefRow] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    conflicts: list[Finding] = Field(default_factory=list)
    noticed: list[Finding] = Field(default_factory=list)
    do_not_change: list[KeepItem] = Field(default_factory=list)
    related_documents: list[str] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict)  # llm mode, model, inputs, generated_at
