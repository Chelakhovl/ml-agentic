"""Local schema checks for Azure's self-contained binary-image scorer."""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

from agentic_mlops.azure_jobs import score


def image_request() -> str:
    data = BytesIO()
    Image.new("RGB", (8, 6)).save(data, format="PNG")
    return json.dumps({"image_base64": base64.b64encode(data.getvalue()).decode(), "conf": 0.4})


def test_decoder_passes_pixels_and_returns_loaded_identity(monkeypatch):
    def predict(*, source, conf, verbose):
        assert source.mode == "RGB" and source.size == (8, 6)
        assert conf == 0.4 and not verbose
        return [SimpleNamespace(boxes=None)]

    monkeypatch.setattr(score, "model", SimpleNamespace(predict=predict))
    digest = hashlib.sha256(b"weight bytes").hexdigest()
    monkeypatch.setattr(score, "_model_sha256", digest)
    assert score.run(image_request()) == {"detections": [], "model_sha256": digest}


def test_invalid_image_is_reported_as_bad_request(monkeypatch):
    monkeypatch.setattr(score, "model", object())
    monkeypatch.setattr(score, "_error_response", lambda message, status: (message, status))
    message, status = score.run(json.dumps({"image_base64": "not a valid image"}))
    assert status == 400 and message == "invalid image request"


def test_pixel_limit_rejects_nonconforming_images(monkeypatch):
    monkeypatch.setattr(score, "model", object())
    monkeypatch.setattr(score, "_MAX_IMAGE_PIXELS", 10)
    monkeypatch.setattr(score, "_error_response", lambda message, status: (message, status))
    _, status = score.run(image_request())
    assert status == 400


def test_real_inference_server_error_response_is_json_object_when_available():
    import pytest

    aml = pytest.importorskip("azureml_inference_server_http.api.aml_response")
    response = score._error_response("invalid image request", 400)
    assert isinstance(response, aml.AMLResponse)
    assert response.status_code == 400
    assert response.get_json() == {"error": "invalid image request"}
