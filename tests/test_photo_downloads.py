"""The lessons' photo loaders must survive a server that stops answering or breaks off, instead of hanging forever."""

import http.server
import importlib
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PHOTO = b"a whole photo" * 1000

LOADERS = {
    "11.4": (
        "chapter11_representation_geometry",
        "part4_concept_erasure.typographic_data",  # this lesson has no utils.py
        lambda u, folder: u._download(["cat.jpg"], folder),
    ),
    "12.2": ("chapter12_vlm_interpretability", "part2_clip_saes_typographic", lambda u, folder: u._download([{"file_name": "cat.jpg"}], folder)),
    "12.4": ("chapter12_vlm_interpretability", "part4_visual_token_flow", lambda u, folder: u._download(["cat.jpg"], folder)),
    "12.5": ("chapter12_vlm_interpretability", "part5_object_hallucination", lambda u, folder: u._download([{"file_name": "cat.jpg"}], folder)),
    "12.6": ("chapter12_vlm_interpretability", "part6_multimodal_sparse_features", lambda u, folder: u._download(["cat.jpg"], folder)),
    "12.7": ("chapter12_vlm_interpretability", "part7_dense_vision_features", lambda u, folder: u._download([{"file_name": "cat.jpg"}], folder)),
    "12.8": ("chapter12_vlm_interpretability", "part8_adversarial_images", lambda u, folder: u._fetch("cat.jpg", folder)),
    "14.4": (
        "chapter14_jepa_world_models",
        "part4_jepa_family",
        lambda u, folder: u._download_photos(
            SimpleNamespace(itertuples=lambda *a, **k: iter([SimpleNamespace(filename="cat.jpg", url=u.TEST_URL)])), folder
        ),
    ),
}


@pytest.fixture
def server():
    """Request 1 hangs, request 2 sends half a photo, request 3 sends all of it."""
    requests, release = [], threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if len(requests) == 1:
                release.wait(30)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(PHOTO)))
            self.end_headers()
            self.wfile.write(PHOTO[: len(PHOTO) // 2] if len(requests) == 2 else PHOTO)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/{{}}", requests
    release.set()
    httpd.shutdown()


@pytest.mark.parametrize("lesson", LOADERS)
def test_loader_survives_a_dead_connection(lesson, server, tmp_path, monkeypatch):
    url, requests = server
    chapter, section, download = LOADERS[lesson]
    monkeypatch.syspath_prepend(str(ROOT / chapter / "exercises"))
    monkeypatch.syspath_prepend(str(ROOT))
    module = section if "." in section else f"{section}.utils"
    utils = importlib.import_module(module)
    monkeypatch.setattr(utils, "COCO_IMAGE_URL", url, raising=False)
    monkeypatch.setattr(utils, "TEST_URL", url.format("cat.jpg"), raising=False)
    monkeypatch.setattr(utils, "DOWNLOAD_TIMEOUT", 0.5, raising=False)
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)

    result = []
    worker = threading.Thread(target=lambda: result.append(download(utils, tmp_path)), daemon=True)
    start = time.time()
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), "the loader still waits for a dead connection after 10 s"
    assert result and time.time() - start < 10
    assert (tmp_path / "cat.jpg").read_bytes() == PHOTO
    assert len(requests) == 3
    sys.modules.pop(module, None)
