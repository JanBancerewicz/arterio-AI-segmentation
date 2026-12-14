from io import BytesIO

from PIL import Image
import pytest

from app import config, worker
from app.execution import JobExecutor
from app.inference import ModelLoadError, OutOfMemoryError


def upload_unet(client):
    image = BytesIO()
    Image.new("L", (256, 256), 128).save(image, format="PNG")
    return client.post("/api/v1/analyses", data={"modelId": "unet-resnet34"},
                       files={"file": ("unet.png", image.getvalue(), "image/png")})


def test_unet_without_checkpoint_unavailable(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "UNET_CHECKPOINT_PATH", tmp_path / "missing.pth")
    models = client.get("/api/v1/models").json()
    unet = next(model for model in models if model["id"] == "unet-resnet34")
    assert unet["available"] is False and unet["isDefault"] is False
    assert unet["description"].startswith("Brak pliku z wagami")
    assert sum(model["isDefault"] for model in models) == 1
    response = upload_unet(client)
    assert response.status_code == 503 and response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_model_snapshot_does_not_follow_configuration(client, tmp_path, monkeypatch):
    path = tmp_path / "configured.pth"
    path.write_bytes(b"test preflight only; not trained weights")
    monkeypatch.setattr(config, "UNET_CHECKPOINT_PATH", path)
    monkeypatch.setattr(config, "UNET_MODEL_VERSION", "snapshot-1")
    models = client.get("/api/v1/models").json()
    assert next(model for model in models if model["id"] == "unet-resnet34")["isDefault"] is True
    response = upload_unet(client)
    assert response.status_code == 201
    analysis = response.json()
    assert analysis["modelName"] == "U-Net (ResNet-34)" and analysis["modelVersion"] == "snapshot-1"
    monkeypatch.setattr(config, "UNET_MODEL_VERSION", "snapshot-2")
    assert client.get(f"/api/v1/analyses/{analysis['id']}").json()["modelVersion"] == "snapshot-1"


def load_failure(row, worker_id):
    raise ModelLoadError("Synthetic load failure")


def memory_failure(row, worker_id):
    raise OutOfMemoryError("Synthetic out of memory")


def test_child_preserves_model_error_codes(client):
    from uuid import uuid4
    from test_pipeline import create
    for task, expected in ((load_failure, "MODEL_LOAD_FAILED"), (memory_failure, "OUT_OF_MEMORY")):
        analysis = create(client)
        worker_id = uuid4()
        row = worker.claim_job(worker_id)
        executor = JobExecutor(worker.STORAGE_DIR, task=task)
        try:
            worker.process_job(row, worker_id, executor=executor)
            result = client.get(f"/api/v1/analyses/{analysis['id']}").json()
            assert result["status"] == "failed" and result["errorCode"] == expected
        finally:
            executor.close()


def upload_qwen(client):
    image = BytesIO()
    Image.new("L", (256, 256), 128).save(image, format="PNG")
    return client.post("/api/v1/analyses", data={"modelId": "qwen3vl-lora-deepstack"},
                       files={"file": ("qwen.png", image.getvalue(), "image/png")})


def qwen_files(folder, processor=True):
    path = folder / "qwen_seg.pth"
    path.write_bytes(b"test preflight only; not trained weights")
    if processor:
        (folder / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    return path


def test_qwen_needs_checkpoint_and_processor(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QWEN_CHECKPOINT_PATH", qwen_files(tmp_path, processor=False))
    qwen = next(model for model in client.get("/api/v1/models").json() if model["id"] == "qwen3vl-lora-deepstack")
    assert qwen["available"] is False and qwen["isDefault"] is False
    assert qwen["description"].startswith("Brak pliku z wagami")
    response = upload_qwen(client)
    assert response.status_code == 503 and response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_qwen_is_never_the_default_model(client, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QWEN_CHECKPOINT_PATH", qwen_files(tmp_path))
    monkeypatch.setattr(config, "QWEN_MODEL_VERSION", "qwen-1")
    models = client.get("/api/v1/models").json()
    qwen = next(model for model in models if model["id"] == "qwen3vl-lora-deepstack")
    assert qwen["available"] is True and qwen["isDefault"] is False
    assert qwen["name"].startswith("CAVIAR") and "Brak" not in qwen["description"]
    response = upload_qwen(client)
    assert response.status_code == 201
    assert response.json()["modelVersion"] == "qwen-1"


def test_worker_refuses_qwen_job_for_other_version(client, tmp_path, monkeypatch):
    from uuid import uuid4
    monkeypatch.setattr(config, "QWEN_CHECKPOINT_PATH", qwen_files(tmp_path))
    monkeypatch.setattr(config, "QWEN_MODEL_VERSION", "qwen-1")
    analysis = upload_qwen(client).json()
    worker_id = uuid4()
    row = worker.claim_job(worker_id)
    monkeypatch.setattr(config, "QWEN_MODEL_VERSION", "qwen-2")
    with pytest.raises(ModelLoadError, match="version"):
        worker.run_inference(row, worker_id)
    assert not (worker.STORAGE_DIR / analysis["id"] / "mask.png").exists()
