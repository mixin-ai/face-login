import base64
import json
import logging
import os
from typing import Any, Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("face-engine")


class ExtractRequest(BaseModel):
    imageBase64: str = Field(..., description="Base64 image string")


class VerifyRequest(BaseModel):
    imageBase64: str = Field(..., description="Base64 image string")
    faceEmbedding: str = Field(..., description="Embedding serialized as JSON array or comma separated string")


class ModelUnavailableError(RuntimeError):
    pass


class FaceEngine:
    def __init__(self) -> None:
        self.threshold = float(os.getenv("FACE_THRESHOLD", "0.80"))
        self.liveness_threshold = float(os.getenv("LIVENESS_THRESHOLD", "0.50"))
        self.liveness_live_class = int(os.getenv("LIVENESS_LIVE_CLASS", "0"))
        self.embed_session = self._load_session("EMBED_MODEL_PATH")
        self.liveness_session = self._load_session("LIVENESS_MODEL_PATH")
        self.face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def _load_session(self, env_key: str) -> Optional[ort.InferenceSession]:
        model_path = os.getenv(env_key, "").strip()
        if not model_path:
            return None
        if not os.path.exists(model_path):
            return None
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "2"))
        so.inter_op_num_threads = int(os.getenv("ORT_INTER_THREADS", "1"))
        providers = ["CPUExecutionProvider"]
        return ort.InferenceSession(model_path, sess_options=so, providers=providers)

    @staticmethod
    def _decode_image(image_base64: str) -> np.ndarray:
        if "," in image_base64 and image_base64.startswith("data:"):
            image_base64 = image_base64.split(",", 1)[1]
        try:
            raw = base64.b64decode(image_base64)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid base64 image") from exc
        image_np = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("unable to decode image")
        return img

    @staticmethod
    def _quality_score(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        score = min(100.0, max(0.0, lap_var / 8.0))
        return round(float(score), 2)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        values = logits.astype(np.float32)
        exp = np.exp(values - np.max(values))
        return exp / np.sum(exp)

    def _detect_face_bbox(self, img: np.ndarray) -> tuple[int, int, int, int]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))
        if len(faces) == 0:
            raise ValueError("no face detected")
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        return int(x), int(y), int(w), int(h)

    @staticmethod
    def _crop_face(img: np.ndarray, bbox: tuple[int, int, int, int], scale: float) -> np.ndarray:
        x, y, w, h = bbox
        center_x = x + w / 2.0
        center_y = y + h / 2.0
        side = max(w, h) * scale
        x1 = max(int(center_x - side / 2.0), 0)
        y1 = max(int(center_y - side / 2.0), 0)
        x2 = min(int(center_x + side / 2.0), img.shape[1])
        y2 = min(int(center_y + side / 2.0), img.shape[0])
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError("invalid face crop")
        return crop

    @staticmethod
    def _crop_face_reflect(img: np.ndarray, bbox: tuple[int, int, int, int], scale: float) -> np.ndarray:
        image_height, image_width = img.shape[:2]
        x, y, w, h = bbox
        center_x = x + w / 2.0
        center_y = y + h / 2.0
        crop_size = int(max(w, h) * scale)
        x1 = int(center_x - crop_size / 2.0)
        y1 = int(center_y - crop_size / 2.0)
        x2 = x1 + crop_size
        y2 = y1 + crop_size

        crop_x1 = max(0, x1)
        crop_y1 = max(0, y1)
        crop_x2 = min(image_width, x2)
        crop_y2 = min(image_height, y2)
        crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            raise ValueError("invalid face crop")

        top = max(0, -y1)
        left = max(0, -x1)
        bottom = max(0, y2 - image_height)
        right = max(0, x2 - image_width)
        return cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REFLECT_101)

    @staticmethod
    def _letterbox(img: np.ndarray, size: int) -> np.ndarray:
        old_height, old_width = img.shape[:2]
        ratio = float(size) / max(old_height, old_width)
        new_height = int(old_height * ratio)
        new_width = int(old_width * ratio)
        interpolation = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(img, (new_width, new_height), interpolation=interpolation)
        delta_w = size - new_width
        delta_h = size - new_height
        top = delta_h // 2
        bottom = delta_h - top
        left = delta_w // 2
        right = delta_w - left
        return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_REFLECT_101)

    @staticmethod
    def _require_session(session: Optional[ort.InferenceSession], model_name: str) -> ort.InferenceSession:
        if session is None:
            raise ModelUnavailableError(f"{model_name} model is not loaded")
        return session

    def _extract_embedding_onnx(self, img: np.ndarray, face_bbox: tuple[int, int, int, int]) -> np.ndarray:
        session = self._require_session(self.embed_session, "embedding")
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        face = self._crop_face(img, face_bbox, 1.3)
        tensor = cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA).astype(np.float32)
        tensor = (tensor / 255.0 - 0.5) / 0.5
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        out = session.run([output_name], {input_name: tensor})[0]
        emb = out[0].astype(np.float32)
        norm = np.linalg.norm(emb) + 1e-12
        return emb / norm

    def _liveness_predict(self, img: np.ndarray, face_bbox: tuple[int, int, int, int]) -> tuple[bool, float, int, list[float]]:
        session = self._require_session(self.liveness_session, "liveness")
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        input_shape = session.get_inputs()[0].shape
        input_size = int(input_shape[2]) if len(input_shape) >= 4 and isinstance(input_shape[2], int) else 80
        output_shape = session.get_outputs()[0].shape
        output_classes = int(output_shape[1]) if len(output_shape) >= 2 and isinstance(output_shape[1], int) else 3

        if output_classes == 2:
            face = self._crop_face_reflect(img, face_bbox, 1.5)
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            resized = self._letterbox(face, input_size)
        else:
            face = self._crop_face(img, face_bbox, 2.7)
            resized = cv2.resize(face, (input_size, input_size), interpolation=cv2.INTER_AREA)

        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        out = session.run([output_name], {input_name: tensor})[0]
        if out.ndim == 2 and out.shape[1] == 2:
            real_logit = float(out[0][0])
            spoof_logit = float(out[0][1])
            logit_diff = real_logit - spoof_logit
            threshold_logit = float(np.log(self.liveness_threshold / (1.0 - self.liveness_threshold)))
            liveness_class = 0 if logit_diff >= threshold_logit else 1
            return liveness_class == 0, logit_diff, liveness_class, [round(real_logit, 6), round(spoof_logit, 6)]
        if out.ndim == 2 and out.shape[1] >= 3:
            probabilities = self._softmax(out[0])
            liveness_class = int(np.argmax(probabilities))
            live_score = float(probabilities[self.liveness_live_class])
            scores = [round(float(value), 6) for value in probabilities.tolist()]
            return (
                liveness_class == self.liveness_live_class and live_score >= self.liveness_threshold,
                live_score,
                liveness_class,
                scores,
            )
        live_score = float(out.reshape(-1)[0])
        return live_score >= self.liveness_threshold, live_score, -1, [round(live_score, 6)]

    @staticmethod
    def _serialize_embedding(emb: np.ndarray) -> str:
        return json.dumps([round(float(v), 6) for v in emb.tolist()])

    @staticmethod
    def _parse_embedding(raw: str) -> np.ndarray:
        raw = raw.strip()
        if raw.startswith("["):
            data = json.loads(raw)
            emb = np.array(data, dtype=np.float32)
        else:
            emb = np.array([float(x) for x in raw.split(",") if x.strip()], dtype=np.float32)
        norm = np.linalg.norm(emb) + 1e-12
        return emb / norm

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape[0] != b.shape[0]:
            m = min(a.shape[0], b.shape[0])
            a = a[:m]
            b = b[:m]
        score = float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))
        return max(-1.0, min(1.0, score))

    def extract(self, req: ExtractRequest) -> Dict[str, Any]:
        img = self._decode_image(req.imageBase64)
        face_bbox = self._detect_face_bbox(img)
        emb = self._extract_embedding_onnx(img, face_bbox)
        liveness, liveness_score, liveness_class, liveness_scores = self._liveness_predict(img, face_bbox)
        quality_score = self._quality_score(img)
        logger.info(
            "extract liveness=%s class=%s score=%.6f scores=%s bbox=%s image=%sx%s",
            liveness,
            liveness_class,
            liveness_score,
            liveness_scores,
            face_bbox,
            img.shape[1],
            img.shape[0],
        )
        return {
            "embedding": self._serialize_embedding(emb),
            "qualityScore": quality_score,
            "liveness": liveness,
            "livenessScore": round(liveness_score, 6),
            "livenessScores": liveness_scores,
            "livenessClass": liveness_class,
            "threshold": self.threshold,
        }

    def verify(self, req: VerifyRequest) -> Dict[str, Any]:
        img = self._decode_image(req.imageBase64)
        face_bbox = self._detect_face_bbox(img)
        emb_live = self._extract_embedding_onnx(img, face_bbox)
        emb_ref = self._parse_embedding(req.faceEmbedding)
        score = self._cosine_similarity(emb_live, emb_ref)
        liveness, liveness_score, liveness_class, liveness_scores = self._liveness_predict(img, face_bbox)
        passed = bool(liveness and score >= self.threshold)
        logger.info(
            "verify pass=%s score=%.6f liveness=%s class=%s livenessScore=%.6f livenessScores=%s bbox=%s image=%sx%s",
            passed,
            score,
            liveness,
            liveness_class,
            liveness_score,
            liveness_scores,
            face_bbox,
            img.shape[1],
            img.shape[0],
        )
        return {
            "score": round(score, 6),
            "threshold": self.threshold,
            "liveness": liveness,
            "livenessScore": round(liveness_score, 6),
            "livenessScores": liveness_scores,
            "livenessClass": liveness_class,
            "pass": passed,
        }


app = FastAPI(title="Face Engine Service", version="0.1.0")
engine = FaceEngine()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "code": 200,
        "msg": "ok",
        "data": {
            "status": "UP",
            "embedModelLoaded": engine.embed_session is not None,
            "livenessModelLoaded": engine.liveness_session is not None,
            "ready": engine.embed_session is not None and engine.liveness_session is not None,
            "threshold": engine.threshold,
            "livenessThreshold": engine.liveness_threshold,
            "livenessLiveClass": engine.liveness_live_class,
        },
    }


@app.post("/engine/extract")
def extract(req: ExtractRequest) -> Dict[str, Any]:
    try:
        data = engine.extract(req)
        return {"code": 200, "msg": "success", "data": data}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"extract error: {exc}") from exc


@app.post("/engine/verify")
def verify(req: VerifyRequest) -> Dict[str, Any]:
    try:
        data = engine.verify(req)
        return {"code": 200, "msg": "success", "data": data}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"verify error: {exc}") from exc
