"""PIA issue 4 - LLM suggestions for a document without owner see all documents.

Privacy requirement: the context sent to the external LLM (content of "similar
documents") only contains documents that belong to the user concerned, and
never text of other patients' letters.

Finding: a workflow requests suggestions with ``document.owner`` as the user
(documents/workflows/ai.py). If that is ``None``, ``get_taxonomy_context``
treats it as "no restriction" and the vector search is not filtered: text of
other GPs' documents can end up in the prompt.
LINDDUN: Data disclosure, Unawareness and unintervenability.
GDPR: Art. 5(1)(c), Art. 28, Chapter V.
"""

from __future__ import annotations

from unittest import mock

import pytest

from paperless_ai.ai_classifier import get_taxonomy_context

pytestmark = [pytest.mark.pia, pytest.mark.django_db]

RETRIEVE = "paperless_ai.ai_classifier.retrieve_similar_nodes"


@pytest.fixture
def vector_search_enabled(settings):
    settings.LLM_EMBEDDING_BACKEND = "huggingface"


def _allowed_ids(mocked_retrieve) -> list[int] | None:
    return mocked_retrieve.call_args.kwargs["document_ids"]


class TestIssue4LlmContext:
    # Control: for a document with an owner the search is limited to what
    # that user may see (the GP's own document is included, the other
    # GP's document is not).
    def test_owned_document_search_is_restricted(
        self, gp_a, gp_b, discharge_letter_gp_a, vector_search_enabled
    ):
        from paperless_testing.factories import DocumentFactory

        other_patient = DocumentFactory(
            title="Letter of a patient of GP B", content="fictitious", owner=gp_b
        )
        with mock.patch(RETRIEVE, return_value=[]) as retrieve:
            get_taxonomy_context(discharge_letter_gp_a, user=gp_a)
        allowed = _allowed_ids(retrieve)
        assert allowed is not None
        assert discharge_letter_gp_a.pk in allowed
        assert other_patient.pk not in allowed

    def test_unowned_document_does_not_pull_other_gps_documents(
        self, gp_a, unowned_lab_result, discharge_letter_gp_a, vector_search_enabled
    ):
        # This is how documents/workflows/ai.py calls it: user = document.owner = None.
        assert unowned_lab_result.owner is None
        with mock.patch(RETRIEVE, return_value=[]) as retrieve:
            get_taxonomy_context(unowned_lab_result, user=unowned_lab_result.owner)
        allowed = _allowed_ids(retrieve)
        assert allowed is not None, (
            "document_ids=None: the vector search is not restricted; documents of "
            "all GPs can end up in the prompt sent to the external LLM."
        )
        assert discharge_letter_gp_a.pk not in allowed


# --- End-to-end: what actually ends up in the prompt sent to the LLM? -------

SECRET_MARKER = "SECRET-DIAGNOSIS-OF-GP-B"


@pytest.fixture
def prompt_sent_to_llm(gp_b, vector_search_enabled):
    """Runs the workflow call with a mocked vector store (which respects the
    document_ids filter) and a mocked LLM. Returns the prompt the LLM would
    receive."""
    from paperless_ai.ai_classifier import get_ai_document_classification
    from paperless_testing.factories import DocumentFactory

    other = DocumentFactory(
        title="File of a patient of GP B",
        content=f"Fictitious file. {SECRET_MARKER}",
        owner=gp_b,
    )

    def fake_retrieve(document, top_k=5, document_ids=None):
        if document_ids is not None and other.pk not in set(document_ids):
            return []
        node = mock.Mock(metadata={"document_id": other.pk}, score=0.9)
        return [node]

    def run(document):
        captured = {}

        def fake_llm(self, prompt, **kwargs):
            captured.setdefault("prompt", prompt)
            return {}

        with (
            mock.patch(RETRIEVE, side_effect=fake_retrieve),
            mock.patch("paperless_ai.ai_classifier.AIClient.__init__", return_value=None),
            mock.patch("paperless_ai.ai_classifier.AIClient.run_llm_query", fake_llm),
        ):
            get_ai_document_classification(document, document.owner, None)
        return captured["prompt"]

    return run


class TestIssue4EndToEnd:
    # Control: for a document of GP A the prompt contains nothing of GP B.
    def test_owned_document_prompt_has_no_other_gps_text(
        self, discharge_letter_gp_a, prompt_sent_to_llm
    ):
        assert SECRET_MARKER not in prompt_sent_to_llm(discharge_letter_gp_a)

    def test_unowned_document_prompt_has_no_other_gps_text(
        self, unowned_lab_result, prompt_sent_to_llm
    ):
        assert SECRET_MARKER not in prompt_sent_to_llm(unowned_lab_result)


class TestIssue4OtherPatientsInPrompt:
    """Core of issue 4: even with an owner and a correct permission filter, the
    prompt for patient X must not contain text from letters of other patients
    that the GP may see, because that text is sent to the external LLM provider."""

    def test_prompt_for_patient_x_contains_no_text_of_patient_y(
        self, gp_a, vector_search_enabled
    ):
        from paperless_ai.ai_classifier import get_ai_document_classification
        from paperless_testing.factories import DocumentFactory

        letter_x = DocumentFactory(
            title="Letter patient X", content="Fictitious letter about patient X.", owner=gp_a
        )
        letter_y = DocumentFactory(
            title="Letter patient Y",
            content="Fictitious letter about patient Y. DIAGNOSIS-PATIENT-Y",
            owner=gp_a,
        )

        def fake_retrieve(document, top_k=5, document_ids=None):
            # GP A may see both letters, so the permission filter lets Y through.
            if document_ids is not None:
                assert letter_y.pk in set(document_ids)
            return [mock.Mock(metadata={"document_id": letter_y.pk}, score=0.9)]

        captured = {}

        def fake_llm(self, prompt, **kwargs):
            captured.setdefault("prompt", prompt)
            return {}

        with (
            mock.patch(RETRIEVE, side_effect=fake_retrieve),
            mock.patch("paperless_ai.ai_classifier.AIClient.__init__", return_value=None),
            mock.patch("paperless_ai.ai_classifier.AIClient.run_llm_query", fake_llm),
        ):
            get_ai_document_classification(letter_x, gp_a, None)
        assert "DIAGNOSIS-PATIENT-Y" not in captured["prompt"]
        assert "Letter patient Y" not in captured["prompt"]
