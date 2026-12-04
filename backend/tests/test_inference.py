import json

import cv2
import numpy as np
import pytest

import inference
import train_unet
from synthetic import generate_scene


def test_undecodable_image_error_names_the_path(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="broken.png"):
        inference.load_image(str(bad))


def test_trained_checkpoint_goes_through_predict_into_schema(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_unet.main(epochs=1, batch_size=2, img_size=64, seed=0)
    image, _ = generate_scene(size=64, seed=3)
    image_path = tmp_path / "scene.png"
    cv2.imwrite(str(image_path), image)

    out_dir = tmp_path / "out"
    inference.run_unet_inference(
        model_path=str(tmp_path / "checkpoints" / "unet_synth.pth"),
        image_path=str(image_path),
        output_dir=str(out_dir),
        threshold=0.0,
        img_size=64,
    )
    collection = json.loads((out_dir / "output_boundaries.geojson").read_text())
    assert collection["type"] == "FeatureCollection"
    assert collection["rooftop_meta"]["image_width"] == 64
    assert collection["rooftop_meta"]["model_type"] == "unet"
    assert len(collection["features"]) >= 1
    properties = collection["features"][0]["properties"]
    assert {"id", "label", "confidence", "area_px", "pixel_ring"} <= set(properties)
    assert 0.0 <= properties["confidence"] <= 1.0
    assert np.array(properties["pixel_ring"]).shape[1] == 2
