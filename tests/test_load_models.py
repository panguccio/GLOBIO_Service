from unittest.mock import MagicMock

import pytest

import inference.load_models as lm


@pytest.fixture
def fake_download(monkeypatch):
    def _download(doi, output_dir, file_glob="*", **kw):
        for name in file_glob:
            (output_dir / name).touch()
    mock = MagicMock(side_effect=_download)
    monkeypatch.setattr(lm, "download", mock)
    return mock


def test_import_does_not_download():
    # if the module downloaded at import time, collecting this test would already hit the network
    assert callable(lm.download_weights)


def test_downloads_only_missing(tmp_path, fake_download):
    (tmp_path / "a.pt").touch()
    paths = lm.download_weights(["a.pt", "b.pt"], output_dir=tmp_path)
    assert [p.name for p in paths] == ["a.pt", "b.pt"]
    fake_download.assert_called_once()
    assert fake_download.call_args.kwargs["file_glob"] == ("b.pt",)


def test_nothing_missing_no_download(tmp_path, fake_download):
    (tmp_path / "a.pt").touch()
    lm.download_weights(["a.pt"], output_dir=tmp_path)
    fake_download.assert_not_called()


def test_force_redownloads(tmp_path, fake_download):
    (tmp_path / "a.pt").touch()
    lm.download_weights(["a.pt"], output_dir=tmp_path, force=True)
    assert fake_download.call_args.kwargs["file_glob"] == ("a.pt",)


def test_file_not_in_record_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(lm, "download", MagicMock())
    with pytest.raises(FileNotFoundError, match="c.pt"):
        lm.download_weights(["c.pt"], output_dir=tmp_path)
