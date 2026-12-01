"""PIA issue 3 - Health data are sent to external OCR and LLM providers.

Privacy requirement: documents with health data only go to a third party when
that is a deliberate choice per document, and only over an encrypted connection.

Finding: once Azure Document Intelligence is configured, ``remote_ocr_mode`` is
``always``: every scan is sent to Azure. Endpoint validation also accepts
``http://``, and the prompt for the external LLM contains identifiers unchanged.
LINDDUN: Data disclosure, Unawareness and unintervenability.
GDPR: Art. 9, 28, 32, Chapter V.
"""

from __future__ import annotations

import pytest
from django.test import override_settings

from paperless.config import RemoteOCRConfig

pytestmark = [pytest.mark.pia, pytest.mark.django_db]

AZURE = {
    "REMOTE_OCR_ENGINE": "azureai",
    "REMOTE_OCR_API_KEY": "fictieve-sleutel",
    "REMOTE_OCR_ENDPOINT": "https://praktijk-demo.cognitiveservices.azure.com",
}


class TestIssue3RemoteOcr:
    # Control: without an Azure configuration nothing leaves the practice.
    def test_without_azure_no_remote_engine_is_configured(self):
        assert RemoteOCRConfig().remote_ocr_engine is None

    @override_settings(**AZURE)
    def test_azure_is_not_used_for_every_document_by_default(self):
        assert RemoteOCRConfig().remote_ocr_by_default is False

    # Control: an https endpoint is accepted (so the validation itself works).
    def test_https_endpoint_is_accepted(self, client_for, practice_manager):
        response = client_for(practice_manager).patch(
            "/api/config/1/",
            {
                "remote_ocr_engine": "azureai",
                "remote_ocr_endpoint": "https://ocr.example.org",
            },
            format="json",
        )
        assert response.status_code == 200, response.content

    def test_plain_http_endpoint_is_rejected(self, client_for, practice_manager):
        response = client_for(practice_manager).patch(
            "/api/config/1/",
            {
                "remote_ocr_engine": "azureai",
                "remote_ocr_endpoint": "http://ocr.example.org",
            },
            format="json",
        )
        assert response.status_code == 400


# --- LLM part of issue 3: document text sent to an external LLM provider ----


class TestIssue3ExternalLlm:
    # Control: an https endpoint for the LLM is accepted.
    def test_https_llm_endpoint_is_accepted(self, client_for, practice_manager):
        from unittest import mock

        with mock.patch("paperless.serialisers.validate_outbound_http_url"):
            response = client_for(practice_manager).patch(
                "/api/config/1/",
                {"llm_backend": "openai-like", "llm_endpoint": "https://llm.example.org"},
                format="json",
            )
        assert response.status_code == 200, response.content

    def test_plain_http_llm_endpoint_is_rejected(
        self, client_for, practice_manager, settings
    ):
        settings.LLM_ALLOW_INTERNAL_ENDPOINTS = False
        response = client_for(practice_manager).patch(
            "/api/config/1/",
            {"llm_backend": "openai-like", "llm_endpoint": "http://93.184.216.34"},
            format="json",
        )
        assert response.status_code == 400

    @pytest.mark.xfail(
        strict=True,
        reason="PIA issue 3: identifying data (national register number) are sent "
        "unchanged in the prompt to the LLM; masking is not implemented (residual risk)",
    )
    def test_prompt_does_not_contain_national_number(self, unowned_lab_result):
        from unittest import mock

        from paperless_ai.ai_classifier import get_ai_document_classification

        unowned_lab_result.content = (
            "Patient Test Persoon, rijksregisternummer 00.00.00-000.00, CRP 45."
        )
        unowned_lab_result.save()
        captured = {}

        def fake_llm(self, prompt, **kwargs):
            captured.setdefault("prompt", prompt)
            return {}

        with (
            mock.patch(
                "paperless_ai.ai_classifier.get_taxonomy_context",
                return_value=({"tags": [], "document_types": [], "correspondents": [], "storage_paths": []}, ""),
            ),
            mock.patch("paperless_ai.ai_classifier.AIClient.__init__", return_value=None),
            mock.patch("paperless_ai.ai_classifier.AIClient.run_llm_query", fake_llm),
        ):
            get_ai_document_classification(unowned_lab_result, None, None)
        assert "00.00.00-000.00" not in captured["prompt"]
