import cv2
import math
import os
import re
import json
import time
import urllib.request
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_DISPONIVEL = True
except ImportError:
    MEDIAPIPE_DISPONIVEL = False

# ---------- Configurações: Reconhecimento Facial ----------
DATA_DIR = "data"                       # pasta com as amostras de rosto
FACE_MODEL_FILE = "lbph_classifier.yml" # modelo LBPH treinado
NOMES_FILE = "pessoas.json"             # arquivo com id -> nome
FACE_SIZE = (200, 200)                  # tamanho padrão dos recortes
THRESHOLD = 70                          # menor = mais parecido; ajuste testando
PADRAO_ARQUIVO = re.compile(r"^subject(\d+)\..+\.jpg$")

# ---------- Configurações: Stick Man (MediaPipe Pose) ----------
POSE_MODEL_FILE = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
VISIBILIDADE_MIN = 0.5
COR_LINHA = (0, 255, 0)          # verde
COR_ARTICULACAO = (0, 200, 255)  # amarelo-alaranjado
ESPESSURA = 4

MEMBROS = [
    (11, 13), (13, 15),           # braço esquerdo
    (12, 14), (14, 16),           # braço direito
    (23, 25), (25, 27), (27, 31), # perna e pé esquerdos
    (24, 26), (26, 28), (28, 32), # perna e pé direitos
]
ARTICULACOES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# ---------- Inicialização OpenCV ----------
if not hasattr(cv2, "face"):
    raise ImportError(
        "Módulo cv2.face não encontrado. Desinstale 'opencv-python' e "
        "instale 'opencv-contrib-python'."
    )

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if detector.empty():
    raise IOError("Não foi possível carregar o haarcascade.")

# Normalização local de contraste para reduzir o impacto de mudanças de iluminação
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocessar_rosto(cinza, x, y, w, h):
    """Recorta, redimensiona e equaliza a iluminação do rosto."""
    rosto = cv2.resize(cinza[y:y+h, x:x+w], FACE_SIZE)
    return clahe.apply(rosto)


# ---------- Arquivo de pessoas (id -> nome) ----------

def carregar_pessoas():
    if os.path.exists(NOMES_FILE):
        with open(NOMES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def salvar_pessoas(pessoas):
    with open(NOMES_FILE, "w", encoding="utf-8") as f:
        json.dump(pessoas, f, ensure_ascii=False, indent=4)


def novo_id(pessoas):
    return max((int(k) for k in pessoas), default=0) + 1


# ---------- Cadastro e Treino Facial ----------

def capturar_amostras(subject_id, n_amostras=30):
    """Captura amostras do rosto da pessoa pela webcam e devolve o total salvo."""
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        return 0

    os.makedirs(DATA_DIR, exist_ok=True)
    count = 0

    try:
        while count < n_amostras:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao ler frame da webcam.")
                break

            cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                cinza, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
            )

            for (x, y, w, h) in faces[:1]:
                count += 1
                rosto = preprocessar_rosto(cinza, x, y, w, h)
                nome_arq = f"subject{subject_id:02d}.{int(time.time() * 1000)}_{count:02d}.jpg"
                cv2.imwrite(os.path.join(DATA_DIR, nome_arq), rosto)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(
                frame, f"Amostras: {count}/{n_amostras} (Q para cancelar)",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            cv2.imshow("Cadastro", frame)

            if cv2.waitKey(100) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

    return count


def fluxo_cadastro():
    pessoas = carregar_pessoas()
    nome = input("Nome da pessoa: ").strip()
    if not nome:
        print("O nome não pode ser vazio.")
        return

    subject_id = next(
        (int(k) for k, v in pessoas.items() if v.casefold() == nome.casefold()),
        None,
    )
    eh_novo = subject_id is None

    if eh_novo:
        subject_id = novo_id(pessoas)
        print(f"Iniciando cadastro de {nome} (id {subject_id})...")
    else:
        nome_existente = pessoas[str(subject_id)]
        print(
            f"{nome_existente} já está cadastrado(a) com o id {subject_id}. "
            "Novas amostras serão adicionadas."
        )

    capturadas = capturar_amostras(subject_id, n_amostras=30)
    if capturadas == 0:
        print("Nenhuma amostra capturada. Cadastro cancelado.")
        return

    if eh_novo:
        pessoas[str(subject_id)] = nome
        salvar_pessoas(pessoas)
        print(f"{nome} foi adicionado(a) com o id {subject_id} ({capturadas} amostras).")
    else:
        print(f"{capturadas} novas amostras adicionadas para {pessoas[str(subject_id)]}.")

    treinar()


def treinar():
    """Treina o LBPH com todas as amostras válidas da pasta data."""
    if not os.path.isdir(DATA_DIR):
        print(f"Pasta '{DATA_DIR}' não encontrada.")
        return

    faces, ids = [], []
    for nome_arq in os.listdir(DATA_DIR):
        match = PADRAO_ARQUIVO.match(nome_arq)
        if not match:
            continue

        img = cv2.imread(os.path.join(DATA_DIR, nome_arq), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        if img.shape != (FACE_SIZE[1], FACE_SIZE[0]):
            img = cv2.resize(img, FACE_SIZE)

        ids.append(int(match.group(1)))
        faces.append(img)

    if not faces:
        print("Nenhuma amostra válida encontrada para treinar.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(FACE_MODEL_FILE)
    print(f"Modelo treinado com {len(faces)} amostras.")


# ---------- Stick Man ----------

def garantir_modelo_pose():
    """Baixa o modelo Pose Landmarker se ele ainda não existir na pasta."""
    if not os.path.exists(POSE_MODEL_FILE):
        print("Baixando modelo de pose (~6 MB)...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_FILE)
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

    if nariz:
        if orelha_esq and orelha_dir:
            raio = int(math.dist(orelha_esq, orelha_dir) * 0.65)
        elif ombro_esq and ombro_dir:
            raio = int(math.dist(ombro_esq, ombro_dir) * 0.35)
        else:
            raio = 30
        raio = max(15, min(raio, 120))

        cv2.circle(tela, nariz, raio, COR_LINHA, ESPESSURA, cv2.LINE_AA)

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

    linha(ombro_esq, ombro_dir)
    linha(centro_ombros, centro_quadril)
    linha(quadril_esq, quadril_dir)

    for i, j in MEMBROS:
        linha(ponto(i), ponto(j))

    for idx in ARTICULACOES:
        p = ponto(idx)
        if p:
            cv2.circle(tela, p, 6, COR_ARTICULACAO, -1, cv2.LINE_AA)


# ---------- Execução em Tempo Real (Facial, Stick Man ou Ambos) ----------

def executar_rastreamento(usar_rosto=True, usar_stickman=True):
    """Executa reconhecimento facial, stick man ou ambos simultaneamente."""
    recognizer = None
    pessoas = {}
    if usar_rosto:
        if not os.path.exists(FACE_MODEL_FILE):
            print("Modelo facial não encontrado. Cadastre uma pessoa primeiro.")
            return
        pessoas = carregar_pessoas()
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(FACE_MODEL_FILE)

    landmarker = None
    if usar_stickman:
        if not MEDIAPIPE_DISPONIVEL:
            print("Erro: biblioteca 'mediapipe' não instalada. Rode: pip install mediapipe")
            return
        garantir_modelo_pose()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_FILE),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        if landmarker is not None:
            landmarker.close()
        return

    fundo_preto = False
    ultimo_ts = 0

    if usar_rosto and usar_stickman:
        titulo = "Reconhecimento Facial + Stick Man"
    elif usar_rosto:
        titulo = "Reconhecimento Facial"
    else:
        titulo = "Stick Man"

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao ler frame da webcam.")
                break

            tela = np.zeros_like(frame) if (fundo_preto and usar_stickman) else frame.copy()

            # 1) Rastreamento do corpo (Stick Man)
            if usar_stickman and landmarker is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(int(time.monotonic() * 1000), ultimo_ts + 1)
                ultimo_ts = ts_ms

                resultado = landmarker.detect_for_video(mp_image, ts_ms)
                if resultado.pose_landmarks:
                    desenhar_stickman(tela, resultado.pose_landmarks[0])

            # 2) Reconhecimento facial
            if usar_rosto and recognizer is not None:
                cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(
                    cinza, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
                )

                for (x, y, w, h) in faces:
                    rosto = preprocessar_rosto(cinza, x, y, w, h)
                    id_pred, conf = recognizer.predict(rosto)

                    if conf < THRESHOLD:
                        nome = pessoas.get(str(id_pred), f"Id {id_pred}")
                        texto, cor = f"{nome} ({conf:.0f})", (0, 255, 0)
                    else:
                        texto, cor = f"Desconhecido ({conf:.0f})", (0, 0, 255)

                    y_texto = max(y - 10, 25)
                    if not fundo_preto:
                        cv2.rectangle(tela, (x, y), (x+w, y+h), cor, 2)
                    cv2.putText(
                        tela, texto, (x, y_texto),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2, cv2.LINE_AA
                    )

            atalhos = "F: fundo preto | Q: voltar" if usar_stickman else "Q: voltar"
            cv2.putText(
                tela, atalhos, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
            )
            cv2.imshow(titulo, tela)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("f") and usar_stickman:
                fundo_preto = not fundo_preto
    finally:
        if landmarker is not None:
            landmarker.close()
        cam.release()
        cv2.destroyAllWindows()


# ---------- Menu ----------

def menu():
    while True:
        print("\n1 - Cadastrar pessoa")
        print("2 - Reconhecimento facial + Stick Man (juntos)")
        print("3 - Apenas reconhecimento facial")
        print("4 - Apenas Stick Man")
        print("5 - Sair")
        escolha = input("Escolha uma opção (1 a 5): ").strip()

        if escolha == "1":
            fluxo_cadastro()
        elif escolha == "2":
            executar_rastreamento(usar_rosto=True, usar_stickman=True)
        elif escolha == "3":
            executar_rastreamento(usar_rosto=True, usar_stickman=False)
        elif escolha == "4":
            executar_rastreamento(usar_rosto=False, usar_stickman=True)
        elif escolha == "5":
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    menu()
