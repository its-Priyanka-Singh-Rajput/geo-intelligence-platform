import pytest
from fastapi.testclient import TestClient

from app.api.main import REGIONS_JSON, app

client = TestClient(app)

requires_regions = pytest.mark.skipif(
    not REGIONS_JSON.exists(), reason="regions.json not built yet (run training first)"
)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@requires_regions
def test_list_regions_returns_nonempty_list_with_expected_fields():
    resp = client.get("/api/regions")
    assert resp.status_code == 200
    regions = resp.json()
    assert isinstance(regions, list)
    assert len(regions) >= 4
    for r in regions:
        assert "id" in r
        assert "lat" in r
        assert "lon" in r
        assert 0.0 <= r["iou"] <= 1.0


@requires_regions
def test_get_region_detail_has_image_urls():
    regions = client.get("/api/regions").json()
    first_id = regions[0]["id"]
    resp = client.get(f"/api/regions/{first_id}")
    assert resp.status_code == 200
    detail = resp.json()
    assert detail["id"] == first_id
    for key in ["before", "after", "mask_gt", "mask_pred", "overlay_pred"]:
        assert key in detail["images"]
        assert detail["images"][key].startswith("/static/regions/")


def test_get_unknown_region_returns_404():
    resp = client.get("/api/regions/does-not-exist")
    assert resp.status_code == 404


@requires_regions
def test_static_image_files_are_served():
    regions = client.get("/api/regions").json()
    first_id = regions[0]["id"]
    detail = client.get(f"/api/regions/{first_id}").json()
    img_resp = client.get(detail["images"]["before"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] in ("image/png", "image/x-png")
