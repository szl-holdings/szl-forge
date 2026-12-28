"""Check inventory startup in isolation from tests that already imported torch."""
from pathlib import Path
import subprocess
import sys


def test_inventory_does_not_load_model_runtime():
    subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve())],
                   check=True, timeout=30)


if __name__ == "__main__":
    # Exercise this checkout even when another copy of Model Lab is installed.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from fastapi.testclient import TestClient
    from szl_model_lab.app import Settings, create_app

    token = "inventory-test-" + "x" * 32
    auth = ("operator", token)
    app = create_app(Settings(token, {}, {}))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/healthz").json()["model_readiness"] == "NOT_ASSERTED"
        assert client.get("/api/catalog").status_code == 401
        tracks = client.get("/api/catalog", auth=auth).json()["tracks"]
        assert tracks and all(track["ready"] is False for track in tracks)
        assert client.get("/compute", auth=auth).status_code == 200
        assert client.get("/api/nodes", auth=auth).json()["nodes"] == []
        response = client.post("/api/score/router", auth=auth,
                               json={"normalization_id": "test", "features": {}})
        assert response.status_code == 409
        assert response.json()["detail"] == "no_usable_local_research_candidate"

    forbidden = {"torch", "safetensors", "szl_model_lab.artifacts", "szl_model_lab.models"}
    loaded = forbidden.intersection(sys.modules)
    assert not loaded, f"Inventory loaded model dependencies: {sorted(loaded)}"
