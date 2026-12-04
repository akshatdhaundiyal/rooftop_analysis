import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import defects

KEY = "test-key-value-12345"


class FakeClient:
    def __init__(self, respond):
        self.respond = respond
        self.calls = []
        self.models = self

    def generate_content(self, model, contents, config):
        data = contents[0].inline_data.data
        crop = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.calls.append({"model": model, "crop_shape": crop.shape})
        return SimpleNamespace(text=self.respond(len(self.calls)))


def _answer(*items):
    return json.dumps({"summary": "ok", "defects": [
        {"category": c, "severity": s, "note": "n"} for c, s in items
    ]})


def _roof(roof_id, x, y, size):
    ring = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]
    return {
        "type": "Feature",
        "properties": {"id": roof_id, "label": "rooftop", "confidence": 0.9,
                       "area_px": float(size * size), "pixel_ring": ring},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
    }


def _setup(tmp_path, roofs, width=800, height=800):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), np.full((height, width, 3), 120, np.uint8))
    collection = {
        "type": "FeatureCollection",
        "features": roofs,
        "rooftop_meta": {"image_name": "scene.png", "image_width": width, "image_height": height,
                         "gsd_m_per_px": 0.075, "georeferenced": True, "model_type": "unet"},
    }
    geojson_path = tmp_path / "pred.geojson"
    geojson_path.write_text(json.dumps(collection))
    return str(geojson_path), str(image_path), str(tmp_path / "labelled.geojson")


@pytest.fixture(autouse=True)
def key_in_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(defects, "ENV_PATH", str(tmp_path / "missing.env"))


def _run(tmp_path, roofs, client, **kwargs):
    geojson, image, out = _setup(tmp_path, roofs)
    kwargs.setdefault("client_factory", lambda key: client)
    defects.label_defects(geojson, image, out, **kwargs)
    return json.loads(open(out).read())


def _props(collection, roof_id):
    return next(f["properties"] for f in collection["features"] if f["properties"]["id"] == roof_id)


def test_missing_key_stops_before_any_call(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY")
    client = FakeClient(lambda n: _answer(("none", "low")))
    geojson, image, out = _setup(tmp_path, [_roof(1, 10, 10, 150)])
    with pytest.raises(defects.MissingApiKeyError, match="GEMINI_API_KEY"):
        defects.label_defects(geojson, image, out, client_factory=lambda key: client)
    assert client.calls == []


def test_key_is_read_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text(f"GEMINI_API_KEY={KEY}\n")
    monkeypatch.setattr(defects, "ENV_PATH", str(env_file))
    assert defects.load_api_key() == KEY


def test_cap_sends_the_largest_roofs_only(tmp_path):
    roofs = [_roof(i + 1, 10, 10, 100 + 20 * i) for i in range(5)]
    client = FakeClient(lambda n: _answer(("debris", "low")))
    result = _run(tmp_path, roofs, client, max_roofs=2)
    assert len(client.calls) == 2
    assert "defects" in _props(result, 5) and "defects" in _props(result, 4)
    for roof_id in (1, 2, 3):
        assert "defects" not in _props(result, roof_id)


def test_roof_under_minimum_size_is_not_sent(tmp_path):
    client = FakeClient(lambda n: _answer(("none", "low")))
    result = _run(tmp_path, [_roof(1, 10, 10, 20)], client)
    assert client.calls == []
    assert _props(result, 1)["defect_status"] == "too_small"


def test_sent_crop_short_side_is_at_least_512(tmp_path):
    client = FakeClient(lambda n: _answer(("none", "low")))
    _run(tmp_path, [_roof(1, 200, 200, 150)], client)
    height, width, _ = client.calls[0]["crop_shape"]
    assert min(height, width) >= 512


def test_crop_includes_margin_around_roof_bounding_box():
    image = np.zeros((400, 400, 3), np.uint8)
    image[100:200, 100:200] = 255
    ring = [[100, 100], [200, 100], [200, 200], [100, 200]]
    crop = defects.crop_roof(image, ring)
    assert crop[0, 0].sum() == 0
    assert crop[crop.shape[0] // 2, crop.shape[1] // 2].sum() == 255 * 3
    assert (crop[crop.shape[0] // 2] > 0).any() and (crop[crop.shape[0] // 2] == 0).any()


def test_defects_are_written_with_category_severity_and_note(tmp_path):
    client = FakeClient(lambda n: _answer(("cracked_or_broken", "high"), ("debris", "low")))
    result = _run(tmp_path, [_roof(1, 10, 10, 150)], client, model="gemini-test")
    props = _props(result, 1)
    assert props["defects"] == [
        {"category": "cracked_or_broken", "severity": "high", "note": "n"},
        {"category": "debris", "severity": "low", "note": "n"},
    ]
    assert props["defect_model"] == "gemini-test"
    assert client.calls[0]["model"] == "gemini-test"


def test_category_outside_configured_list_marks_roof_failed(tmp_path):
    client = FakeClient(lambda n: _answer(("graffiti", "low")))
    result = _run(tmp_path, [_roof(1, 10, 10, 150)], client)
    assert _props(result, 1)["defect_status"] == "failed"
    assert "defects" not in _props(result, 1)


def _three_roofs():
    return [_roof(1, 10, 10, 150), _roof(2, 200, 10, 140), _roof(3, 400, 10, 130)]


def test_failure_on_one_roof_does_not_stop_the_others(tmp_path):
    def respond(n):
        if n == 2:
            raise RuntimeError("boom")
        return _answer(("none", "low"))

    result = _run(tmp_path, _three_roofs(), FakeClient(respond))
    assert "defects" in _props(result, 1)
    assert _props(result, 2)["defect_status"] == "failed"
    assert "defects" in _props(result, 3)


def test_rerun_sends_only_failed_roof_and_force_sends_all(tmp_path):
    def respond(n):
        if n == 2:
            raise RuntimeError("boom")
        return _answer(("none", "low"))

    geojson, image, out = _setup(tmp_path, _three_roofs())
    defects.label_defects(geojson, image, out, client_factory=lambda key: FakeClient(respond))

    second = FakeClient(lambda n: _answer(("none", "low")))
    out2 = str(tmp_path / "second.geojson")
    defects.label_defects(out, image, out2, client_factory=lambda key: second)
    assert len(second.calls) == 1
    assert "defect_status" not in _props(json.loads(open(out2).read()), 2)

    third = FakeClient(lambda n: _answer(("none", "low")))
    defects.label_defects(out, image, str(tmp_path / "third.geojson"), force=True, client_factory=lambda key: third)
    assert len(third.calls) == 3


def test_key_never_appears_in_output_or_console(tmp_path, capsys):
    def respond(n):
        raise RuntimeError(f"request failed for key {KEY}")

    geojson, image, out = _setup(tmp_path, [_roof(1, 10, 10, 150)])
    defects.label_defects(geojson, image, out, client_factory=lambda key: FakeClient(respond))
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err
    assert KEY not in open(out).read()


def test_file_without_pixel_ring_or_meta_is_rejected(tmp_path):
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), np.zeros((50, 50, 3), np.uint8))
    bare = tmp_path / "bare.geojson"
    bare.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    with pytest.raises(ValueError, match="predict"):
        defects.label_defects(str(bare), str(image_path), str(tmp_path / "o.geojson"),
                              client_factory=lambda key: FakeClient(lambda n: "{}"))
