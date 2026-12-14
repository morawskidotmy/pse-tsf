"""Tests for the HF Hub upload (HfApi is faked; nothing leaves the machine)."""

from __future__ import annotations

import pandas as pd
import pytest

from psetsf import upload


class FakeApi:
    instances: list[FakeApi] = []

    def __init__(self):
        self.created = []
        self.uploaded = []
        FakeApi.instances.append(self)

    def whoami(self):
        return {"name": "tester"}

    def create_repo(self, repo_id, repo_type="model", private=False, exist_ok=True):
        self.created.append((repo_id, repo_type, private))

    def upload_folder(self, folder_path, repo_id, repo_type="model"):
        self.uploaded.append((str(folder_path), repo_id))


@pytest.fixture
def fake_hf(monkeypatch):
    import huggingface_hub

    FakeApi.instances.clear()
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return FakeApi


def _scores():
    return pd.DataFrame(
        {
            "series": ["load", "price"],
            "model": ["chronos3-ft", "chronos3-ft"],
            "mae": [120.5, 30.0],
            "rmse": [200.0, 60.0],
            "mase": [0.4, 0.9],
            "pinball": [0.2, 0.5],
            "coverage80": [0.81, 0.77],
            "mae_vs_baseline": [0.62, 0.88],
        }
    )


def test_push_uploads_model_and_card(tmp_path, fake_hf):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    report_dir = tmp_path / "reports"
    (report_dir / "assets").mkdir(parents=True)
    (report_dir / "assets" / "forecast_load.png").write_bytes(b"png")

    url = upload.push(
        model_dir=model_dir,
        repo_id="tester/chronos-3-tiny-pse",
        meta={"model_id": "amazon/chronos-3-tiny", "steps": 300, "lr": 5e-5},
        scores=_scores(),
        report_dir=report_dir,
        images=["forecast_load.png"],
        log=lambda *a, **k: None,
    )

    api = fake_hf.instances[-1]
    assert url == "https://huggingface.co/tester/chronos-3-tiny-pse"
    assert api.created == [("tester/chronos-3-tiny-pse", "model", False)]
    assert [target for _, target in api.uploaded] == ["tester/chronos-3-tiny-pse"] * 2
    card = (tmp_path / "hub-card" / "README.md").read_text()
    assert "chronos-3-tiny-pse" in card
    assert "| load | 120.5 | 200.0 | 0.400 | 0.200 | 81% | 0.62× |" in card
    assert (tmp_path / "hub-card" / "images" / "forecast_load.png").exists()
    assert "images/forecast_load.png" in card


def test_push_requires_login(tmp_path, monkeypatch):
    import huggingface_hub

    class NotLoggedIn(FakeApi):
        def whoami(self):
            raise RuntimeError("no token")

    monkeypatch.setattr(huggingface_hub, "HfApi", NotLoggedIn)
    with pytest.raises(RuntimeError, match="hf auth login"):
        upload.push(
            model_dir=tmp_path,
            repo_id="tester/x",
            meta={},
            scores=_scores(),
            report_dir=tmp_path,
            log=lambda *a, **k: None,
        )
