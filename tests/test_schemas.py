"""Pydantic schemas enforce the brief's contract."""
import pytest
from pydantic import ValidationError

from agent.schemas import BriefDraft, ClarityAssessment, HiringOutlook


def test_clarity_keeps_at_most_three_questions():
    c = ClarityAssessment(is_clear=False, role="Engineer", country_code="us", questions=["a", "b", "c", "d", " "])
    assert c.questions == ["a", "b", "c"]


def test_outlook_must_be_one_of_three():
    HiringOutlook(rating="Hard to fill", reason="x")
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Easy", reason="x")


def test_brief_draft_requires_fields():
    with pytest.raises(ValidationError):
        BriefDraft(summary="x", insights=[])
