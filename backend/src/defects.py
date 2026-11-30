import json
import os

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BACKEND_DIR, '.env')

DEFAULT_MODEL = 'gemini-3.8-flash'
DEFAULT_MAX_ROOFS = 25
DEFAULT_CATEGORIES = [
    'cracked_or_broken', 'missing_section', 'rust_or_corrosion', 'moss_or_vegetation',
    'staining_or_ponding', 'debris', 'tarp_or_patch', 'none',
]
SEVERITIES = ['low', 'medium', 'high']
MARGIN = 0.25
MIN_SIDE_PX = 32
MIN_CROP_SHORT_SIDE = 512


class MissingApiKeyError(ValueError):
    pass


def load_api_key():
    """Read GEMINI_API_KEY from the environment, falling back to backend/.env."""
    load_dotenv(ENV_PATH)
    return os.environ.get('GEMINI_API_KEY') or None


def _redact(text, key):
    return str(text).replace(key, '***') if key else str(text)


def _bounding_box(ring):
    xs = [point[0] for point in ring]
    ys = [point[1] for point in ring]
    return min(xs), min(ys), max(xs), max(ys)


def is_too_small(ring):
    x0, y0, x1, y1 = _bounding_box(ring)
    return min(x1 - x0, y1 - y0) < MIN_SIDE_PX


def crop_roof(image, ring, margin=MARGIN, min_short_side=MIN_CROP_SHORT_SIDE):
    """Crop a roof with a margin around its bounding box, enlarged so the short side reaches min_short_side."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = _bounding_box(ring)
    pad = margin * max(x1 - x0, y1 - y0)
    left, top = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    right, bottom = min(width, int(x1 + pad) + 1), min(height, int(y1 + pad) + 1)
    crop = image[top:bottom, left:right]

    scale = min_short_side / min(crop.shape[:2])
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def _response_schema(categories):
    return {
        'type': 'object',
        'properties': {
            'summary': {'type': 'string'},
            'defects': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'category': {'type': 'string', 'enum': categories},
                        'severity': {'type': 'string', 'enum': SEVERITIES},
                        'note': {'type': 'string'},
                    },
                    'required': ['category', 'severity', 'note'],
                },
            },
        },
        'required': ['summary', 'defects'],
    }


def _prompt(categories):
    return (
        'This is a close-up aerial image of one building roof. List any visible roof defects. '
        f"Use only these categories: {', '.join(categories)}. "
        'Give each defect a severity of low, medium or high and a short note. '
        'If the roof looks sound, return the single category none.'
    )


def label_roof(client, model, crop, categories):
    """Send one roof crop to Gemini and return its validated {summary, defects} answer."""
    ok, encoded = cv2.imencode('.png', crop)
    if not ok:
        raise ValueError('Could not encode the roof crop')
    response = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=encoded.tobytes(), mime_type='image/png'), _prompt(categories)],
        config=types.GenerateContentConfig(
            response_mime_type='application/json',
            response_json_schema=_response_schema(categories),
        ),
    )
    answer = json.loads(response.text)
    for defect in answer['defects']:
        if defect['category'] not in categories:
            raise ValueError(f"Gemini returned a category outside the configured list: {defect['category']}")
        if defect['severity'] not in SEVERITIES:
            raise ValueError(f"Gemini returned an unknown severity: {defect['severity']}")
    return {
        'summary': str(answer['summary']),
        'defects': [{'category': d['category'], 'severity': d['severity'], 'note': str(d['note'])}
                    for d in answer['defects']],
    }


def _read_collection(geojson_path):
    with open(geojson_path) as handle:
        collection = json.load(handle)
    features = collection.get('features', [])
    if 'rooftop_meta' not in collection or any('pixel_ring' not in f.get('properties', {}) for f in features):
        raise ValueError(f"{geojson_path} is missing rooftop_meta or pixel_ring; create it with the predict command")
    return collection


def _eligible(properties, force):
    if force:
        return True
    if 'defects' in properties or properties.get('defect_status') == 'too_small':
        return False
    return True


def _write(collection, path):
    temporary = path + '.tmp'
    with open(temporary, 'w') as handle:
        json.dump(collection, handle, indent=2)
    os.replace(temporary, path)


def label_defects(geojson_path, image_path, output_path, max_roofs=DEFAULT_MAX_ROOFS, model=None,
                  categories=None, force=False, client_factory=None):
    """
    Add Gemini defect labels to the roofs of a predict output and write the result to output_path.
    The output is rewritten after every roof so an interrupted run keeps its progress.
    To resume, run again with that output file as geojson_path: labelled roofs are skipped.
    """
    key = load_api_key()
    if not key:
        raise MissingApiKeyError('GEMINI_API_KEY is not set. Put it in the environment or in backend/.env.')
    model = model or os.environ.get('GEMINI_MODEL') or DEFAULT_MODEL
    categories = categories or DEFAULT_CATEGORIES

    collection = _read_collection(geojson_path)
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    meta = collection['rooftop_meta']
    if image.shape[1] != meta['image_width'] or image.shape[0] != meta['image_height']:
        raise ValueError(f"{image_path} is {image.shape[1]} x {image.shape[0]} but {geojson_path} was made for "
                         f"{meta['image_width']} x {meta['image_height']}")

    candidates = sorted(
        (f['properties'] for f in collection['features'] if _eligible(f['properties'], force)),
        key=lambda properties: properties.get('area_px', 0),
        reverse=True,
    )
    to_send = []
    for properties in candidates:
        if is_too_small(properties['pixel_ring']):
            properties['defect_status'] = 'too_small'
            properties.pop('defects', None)
        elif len(to_send) < max_roofs:
            to_send.append(properties)
    _write(collection, output_path)

    print(f"Sending {len(to_send)} roof crop(s) to Gemini model {model}")
    client = client_factory(key) if client_factory else genai.Client(api_key=key)
    for number, properties in enumerate(to_send, start=1):
        roof_id = properties.get('id')
        try:
            answer = label_roof(client, model, crop_roof(image, properties['pixel_ring']), categories)
            properties['defects'] = answer['defects']
            properties['defect_summary'] = answer['summary']
            properties['defect_model'] = model
            properties.pop('defect_status', None)
            print(f"[{number}/{len(to_send)}] roof {roof_id}: {len(answer['defects'])} defect(s)")
        except Exception as error:
            properties['defect_status'] = 'failed'
            for stale in ('defects', 'defect_summary', 'defect_model'):
                properties.pop(stale, None)
            print(f"[{number}/{len(to_send)}] roof {roof_id}: failed ({_redact(error, key)})")
        _write(collection, output_path)

    print(f"Wrote defect labels to {output_path}")
    return collection
