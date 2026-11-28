import cv2
import math
import os
import time
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_FILE = "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

VISIBILIDADE_MIN = 0.5
COR_LINHA = (0, 255, 0)       # verde
COR_ARTICULACAO = (0, 200, 255)  # amarelo-alaranjado
ESPESSURA = 4

# Braços e pernas (índices dos 33 pontos do MediaPipe Pose)
MEMBROS = [
    (11, 13), (13, 15),          # braço esquerdo
    (12, 14), (14, 16),          # braço direito
    (23, 25), (25, 27), (27, 31), # perna e pé esquerdos
    (24, 26), (26, 28), (28, 32), # perna e pé direitos
]
ARTICULACOES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def garantir_modelo():
    """Baixa o modelo Pose Landmarker se ele ainda não existir na pasta."""
    if not os.path.exists(MODEL_FILE):
        print("Baixando modelo de pose (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print("Download concluído.")


def desenhar_stickman(tela, landmarks):
    """Desenha cabeça, tronco, membros e articulações no estilo stick man."""
    h, w = tela.shape[:2]

    def ponto(idx):
        lm = landmarks[idx]
        vis = lm.visibility if lm.visibility is not None else 1.0
        if vis < VISIBILIDADE_MIN:
            return None
        return (int(lm.x * w), int(lm.y * h))

    def meio(p1, p2):
        if p1 and p2:
            return ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        return None

    def linha(p1, p2):
        if p1 and p2:
            cv2.line(tela, p1, p2, COR_LINHA, ESPESSURA, cv2.LINE_AA)

    nariz = ponto(0)
    orelha_esq, orelha_dir = ponto(7), ponto(8)
    ombro_esq, ombro_dir = ponto(11), ponto(12)
    quadril_esq, quadril_dir = ponto(23), ponto(24)

    centro_ombros = meio(ombro_esq, ombro_dir)
    centro_quadril = meio(quadril_esq, quadril_dir)

    # Cabeça proporcional à largura das orelhas ou dos ombros
    if nariz:
        if orelha_esq and orelha_dir:
            raio = int(math.dist(orelha_esq, orelha_dir) * 0.65)
        elif ombro_esq and ombro_dir:
            raio = int(math.dist(ombro_esq, ombro_dir) * 0.35)
        else:
            raio = 30
        raio = max(15, min(raio, 120))

        cv2.circle(tela, nariz, raio, COR_LINHA, ESPESSURA, cv2.LINE_AA)

        # Pescoço ligando a borda da cabeça ao centro dos ombros
        if centro_ombros:
            dx = centro_ombros[0] - nariz[0]
            dy = centro_ombros[1] - nariz[1]
            dist = math.hypot(dx, dy)
            if dist > raio:
                borda_cabeca = (
                    int(nariz[0] + dx * raio / dist),
                    int(nariz[1] + dy * raio / dist),
                )
                linha(borda_cabeca, centro_ombros)

    # Tronco (ombros, coluna e quadril)
    linha(ombro_esq, ombro_dir)
    linha(centro_ombros, centro_quadril)
    linha(quadril_esq, quadril_dir)

    # Braços e pernas
    for i, j in MEMBROS:
        linha(ponto(i), ponto(j))

    # Pontos nas articulações
    for idx in ARTICULACOES:
        p = ponto(idx)
        if p:
            cv2.circle(tela, p, 6, COR_ARTICULACAO, -1, cv2.LINE_AA)


def main():
    garantir_modelo()

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        return

    fundo_preto = False
    ultimo_ts = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ret, frame = cam.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)  # espelha a câmera
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                ts_ms = max(int(time.monotonic() * 1000), ultimo_ts + 1)
                ultimo_ts = ts_ms

                resultado = landmarker.detect_for_video(mp_image, ts_ms)

                tela = np.zeros_like(frame) if fundo_preto else frame

                if resultado.pose_landmarks:
                    desenhar_stickman(tela, resultado.pose_landmarks[0])

                cv2.putText(
                    tela,
                    "F: alternar fundo preto | Q: sair",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Stick Man", tela)

                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord("q"):
                    break
                elif tecla == ord("f"):
                    fundo_preto = not fundo_preto
        finally:
            cam.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
