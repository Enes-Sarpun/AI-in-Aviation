"""
Teknofest sunucu JSON ciktisini olusturur ve gonderir.

Hedef format (sartnamedeki ornek):
{
  "user": "http://localhost/users/4/",
  "frame": "http://localhost/frames/4000/",
  "detected_objects": [
     {"cls": ".../classes/1/", "landing_status": "-1", "motion_status": "-1",
      "top_left_x": ..., "top_left_y": ..., "bottom_right_x": ..., "bottom_right_y": ...}
  ],
  "detected_translations": [{"translation_x":..,"translation_y":..,"translation_z":..}],
  "detected_undefined_objects": [{"object_id":1,"top_left_x":..,...}]
}
"""
import json

try:
    import config as C
except ModuleNotFoundError:
    from .. import config as C

try:
    import requests
except ImportError:
    requests = None


def _cls_field(class_id):
    server_id = C.SERVER_CLASS_IDS.get(class_id, class_id)
    if C.CLS_AS_URL:
        return C.CLASS_URL_TEMPLATE.format(id=server_id)
    return server_id


def build_payload(frame_id, detected_objects, translation, undefined_objects):
    """
    detected_objects: list[dict(class_id, landing_status, motion_status, bbox)]
    translation: dict(translation_x, y, z) veya None
    undefined_objects: list[dict(object_id, bbox)]
    """
    objs = []
    for d in detected_objects:
        x1, y1, x2, y2 = d["bbox"]
        objs.append({
            "cls": _cls_field(d["class_id"]),
            "landing_status": str(d["landing_status"]),
            "motion_status": str(d["motion_status"]),
            "top_left_x": round(float(x1), 2),
            "top_left_y": round(float(y1), 2),
            "bottom_right_x": round(float(x2), 2),
            "bottom_right_y": round(float(y2), 2),
        })

    undef = []
    for u in undefined_objects:
        x1, y1, x2, y2 = u["bbox"]
        undef.append({
            "object_id": u["object_id"],
            "top_left_x": round(float(x1), 2),
            "top_left_y": round(float(y1), 2),
            "bottom_right_x": round(float(x2), 2),
            "bottom_right_y": round(float(y2), 2),
        })

    translations = []
    if translation is not None:
        translations.append(translation)

    return {
        "user": C.SERVER_USER_URL,
        "frame": C.FRAME_URL_TEMPLATE.format(id=frame_id),
        "detected_objects": objs,
        "detected_translations": translations,
        "detected_undefined_objects": undef,
    }


def send_payload(payload, endpoint=None):
    """Payload'i yarisma sunucusuna POST eder. Donus: (ok, info)."""
    if requests is None:
        return False, "requests kurulu degil (pip install requests)"
    url = (endpoint or (C.SERVER_BASE_URL + C.SERVER_SEND_ENDPOINT))
    headers = {"Content-Type": "application/json"}
    if C.SERVER_AUTH_TOKEN:
        headers["Authorization"] = C.SERVER_AUTH_TOKEN
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=C.SERVER_TIMEOUT)
        return resp.ok, f"HTTP {resp.status_code}"
    except Exception as e:
        return False, str(e)


if __name__ == "__main__":
    sample = build_payload(
        frame_id=4000,
        detected_objects=[{
            "class_id": 1, "landing_status": -1, "motion_status": -1,
            "bbox": [262.87, 734.47, 405.2, 847.3],
        }],
        translation={"translation_x": 0.02, "translation_y": 0.01, "translation_z": 0.03},
        undefined_objects=[{"object_id": 1, "bbox": [262.87, 734.47, 405.2, 847.3]}],
    )
    print(json.dumps(sample, indent=2, ensure_ascii=False))
