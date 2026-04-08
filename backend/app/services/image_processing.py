from io import BytesIO

import mediapipe as mp
import numpy as np
from PIL import Image


def image_bytes_to_array(image_bytes: bytes) -> np.ndarray:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return np.array(image)


def extract_face_mesh_landmarks(image_bytes: bytes) -> list[float] | None:
    image_array = image_bytes_to_array(image_bytes)
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True
    ) as face_mesh:
        results = face_mesh.process(image_array)

    if not results.multi_face_landmarks:
        return None

    landmarks = results.multi_face_landmarks[0].landmark
    return [
        coord
        for landmark in landmarks
        for coord in (landmark.x, landmark.y, landmark.z)
    ]

