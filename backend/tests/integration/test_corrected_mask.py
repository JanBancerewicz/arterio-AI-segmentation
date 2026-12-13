from io import BytesIO
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
import pytest

from app import main, worker
from test_pipeline import create


def encode(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def corrected(size=(512, 512), mode="RGBA"):
    image = Image.new(mode, size, (0, 0, 0, 255) if mode == "RGBA" else 0)
    ImageDraw.Draw(image).line((20, 100, 490, 100), fill=(255, 255, 255, 255) if mode == "RGBA" else 255, width=8)
    return encode(image)


def upload(client, url, data):
    return client.put(url + "/files/corrected", files={"file": ("mask.png", data, "image/png")})


@pytest.fixture
def completed(client):
    analysis = create(client)
    worker_id = uuid4()
    worker.process_job(worker.claim_job(worker_id), worker_id)
    return f"/api/v1/analyses/{analysis['id']}"


def test_save_replace_and_restore(client, completed):
    before = client.get(completed).json()
    assert before["files"]["corrected"] is None and before["correctedAt"] is None
    assert client.get(completed + "/files/corrected").status_code == 404
    model_mask = client.get(completed + "/files/mask").content
    response = upload(client, completed, corrected())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["files"]["corrected"] == completed + "/files/corrected"
    assert result["correctedAt"] is not None
    saved = client.get(completed + "/files/corrected")
    assert saved.status_code == 200 and saved.headers["content-type"] == "image/png"
    with Image.open(BytesIO(saved.content)) as image:
        assert image.mode == "L" and image.size == (512, 512)
        assert image.getextrema() == (0, 255)
        assert image.getpixel((100, 100)) == 255 and image.getpixel((100, 300)) == 0
    assert client.get(completed + "/files/mask").content == model_mask
    assert upload(client, completed, corrected(mode="L")).status_code == 200
    with Image.open(BytesIO(client.get(completed + "/files/corrected").content)) as image:
        assert image.getpixel((100, 100)) == 255
    response = client.delete(completed + "/files/corrected")
    assert response.status_code == 200
    assert response.json()["files"]["corrected"] is None and response.json()["correctedAt"] is None
    assert client.get(completed + "/files/corrected").status_code == 404
    assert not (main.STORAGE_DIR / completed.rsplit("/", 1)[-1] / "corrected.png").exists()
    assert client.delete(completed + "/files/corrected").status_code == 200


def test_rejects_invalid_masks(client, completed):
    grey = Image.new("L", (512, 512), 0)
    grey.putpixel((5, 5), 128)
    transparent = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
    transparent.putpixel((5, 5), (255, 255, 255, 0))
    coloured = Image.new("RGB", (512, 512), (0, 0, 0))
    coloured.putpixel((5, 5), (255, 0, 0))
    for data, status, code in (
        (corrected((256, 512)), 422, "MASK_SIZE_MISMATCH"),
        (encode(grey), 422, "INVALID_MASK"),
        (encode(transparent), 422, "INVALID_MASK"),
        (encode(coloured), 422, "INVALID_MASK"),
        (b"GIF89a", 415, "UNSUPPORTED_FILE_TYPE"),
        (b"", 422, "INVALID_IMAGE"),
    ):
        response = upload(client, completed, data)
        assert response.status_code == status and response.json()["error"]["code"] == code
    assert client.get(completed).json()["files"]["corrected"] is None
    assert not (main.STORAGE_DIR / completed.rsplit("/", 1)[-1] / "corrected.png").exists()


def test_requires_completed_owned_analysis_and_origin(client, completed):
    import secrets
    from app import users
    queued = f"/api/v1/analyses/{create(client)['id']}"
    response = upload(client, queued, corrected())
    assert response.status_code == 409 and response.json()["error"]["code"] == "RESULT_NOT_READY"
    assert client.delete(queued + "/files/corrected").status_code == 409
    assert upload(client, f"/api/v1/analyses/{uuid4()}", corrected()).status_code == 404
    response = client.put(completed + "/files/corrected", headers={"Origin": "https://untrusted.example"},
                          files={"file": ("mask.png", corrected(), "image/png")})
    assert response.status_code == 403
    password = secrets.token_urlsafe(24)
    users.create_user("mask.other", "Other", password)
    with TestClient(main.app) as other:
        assert other.post("/api/v1/auth/login", json={"username": "mask.other", "password": password}).status_code == 200
        assert upload(other, completed, corrected()).status_code == 404
        assert other.delete(completed + "/files/corrected").status_code == 404
    assert client.get(completed).json()["files"]["corrected"] is None
