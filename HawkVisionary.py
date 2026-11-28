import csv
import json
import math
import os
import re
import threading
import time
import urllib.request
from collections import Counter, deque
from datetime import datetime

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_DISPONIVEL = True
except ImportError:
    MEDIAPIPE_DISPONIVEL = False

try:
    import joblib
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    SKLEARN_DISPONIVEL = True
except ImportError:
    SKLEARN_DISPONIVEL = False

# ---------- Configurações ----------
DATA_DIR = "data"
FACE_MODEL_FILE = "lbph_classifier.yml"
NOMES_FILE = "pessoas.json"
FACE_SIZE = (200, 200)
THRESHOLD = 70
PADRAO_ARQUIVO = re.compile(r"^subject(\d+)\..+\.jpg$")

POSE_MODEL_FILE = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSES_CSV = "poses.csv"
MLP_MODEL_FILE = "mlp_poses.joblib"
POSE_CONF_MIN = 0.75
JANELA_SUAVIZACAO = 10
COOLDOWN_ALERTA_SEG = 5.0

VISIBILIDADE_MIN = 0.5
COR_LINHA = (0, 255, 0)
COR_ARTICULACAO = (0, 200, 255)
ESPESSURA = 4

MEMBROS = [
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 31),
    (24, 26), (26, 28), (28, 32),
]
ARTICULACOES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
INDICES_FEATURES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
PARES_ANGULOS = [
    (11, 13, 15),
    (12, 14, 16),
    (23, 11, 13),
    (24, 12, 14),
    (23, 25, 27),
    (24, 26, 28),
]

CV2_FACE_DISPONIVEL = hasattr(cv2, "face")


# ---------- Configuração WebRTC (STUN / TURN via Secrets) ----------

def obter_rtc_configuration():
    """Monta a lista de servidores ICE lendo credenciais TURN de st.secrets com fallback seguro."""
    ice_servers = [
        {"urls": ["stun:stun.relay.metered.ca:80", "stun:stun.l.google.com:19302"]}
    ]
    turn_ativo = False

    try:
        user = st.secrets.get("TURN_USERNAME", "")
        cred = st.secrets.get("TURN_CREDENTIAL", "")
    except Exception:
        user, cred = "", ""

    if user and cred:
        turn_ativo = True
        ice_servers.extend([
            {
                "urls": "turn:global.relay.metered.ca:80",
                "username": user,
                "credential": cred,
            },
            {
                "urls": "turn:global.relay.metered.ca:80?transport=tcp",
                "username": user,
                "credential": cred,
            },
            {
                "urls": "turn:global.relay.metered.ca:443",
                "username": user,
                "credential": cred,
            },
            {
                "urls": "turns:global.relay.metered.ca:443?transport=tcp",
                "username": user,
                "credential": cred,
            },
        ])

    return {"iceServers": ice_servers}, turn_ativo


# ---------- Recursos em Cache ----------

@st.cache_resource
def carregar_detector_facial():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


@st.cache_resource
def carregar_landmarker():
    if not MEDIAPIPE_DISPONIVEL:
        return None, "Biblioteca mediapipe não instalada."
    try:
        if not os.path.exists(POSE_MODEL_FILE):
            urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_FILE)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_FILE),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return vision.PoseLandmarker.create_from_options(options), None
    except Exception as exc:
        return None, f"Falha ao inicializar MediaPipe: {exc}"


@st.cache_resource
def carregar_modelo_facial():
    if not CV2_FACE_DISPONIVEL or not os.path.exists(FACE_MODEL_FILE):
        return None
    rec = cv2.face.LBPHFaceRecognizer_create()
    rec.read(FACE_MODEL_FILE)
    return rec


@st.cache_resource
def carregar_modelo_mlp():
    if not SKLEARN_DISPONIVEL or not os.path.exists(MLP_MODEL_FILE):
        return None
    return joblib.load(MLP_MODEL_FILE)


# ---------- Funções Puras / Auxiliares ----------

def decodificar_imagem(arquivo_carregado):
    dados = np.asarray(bytearray(arquivo_carregado.getvalue()), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def preprocessar_rosto(cinza, x, y, w, h, clahe_obj=None):
    """Recorta, redimensiona para FACE_SIZE e aplica equalização CLAHE."""
    if clahe_obj is None:
        clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    rosto = cv2.resize(cinza[y:y + h, x:x + w], FACE_SIZE)
    return clahe_obj.apply(rosto)


def carregar_pessoas(caminho=NOMES_FILE):
    if os.path.exists(caminho):
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def salvar_pessoas(pessoas, caminho=NOMES_FILE):
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(pessoas, f, ensure_ascii=False, indent=4)


def novo_id(pessoas):
    return max((int(k) for k in pessoas), default=0) + 1


def treinar_facial():
    if not CV2_FACE_DISPONIVEL:
        return False, "Módulo cv2.face indisponível. Verifique opencv-contrib-python-headless."
    if not os.path.isdir(DATA_DIR):
        return False, f"Pasta '{DATA_DIR}' não encontrada."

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
        return False, "Nenhuma amostra facial válida encontrada."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(FACE_MODEL_FILE)
    carregar_modelo_facial.clear()
    return True, f"Modelo facial LBPH treinado com {len(faces)} amostra(s)."


def calcular_angulo_3d(a, b, c):
    """Calcula o ângulo (em graus) formado pelos pontos 3D a-b-c no vértice b."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_ang = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return math.degrees(math.acos(cos_ang))


def extrair_features_pose(world_landmarks):
    """Converte world_landmarks (3D) em vetor fixo de 45 features (39 coords + 6 ângulos)."""
    pts = {
        idx: np.array(
            [world_landmarks[idx].x, world_landmarks[idx].y, world_landmarks[idx].z],
            dtype=np.float32,
        )
        for idx in INDICES_FEATURES
    }
    centro_quadril = (pts[23] + pts[24]) / 2.0
    centro_ombros = (pts[11] + pts[12]) / 2.0
    escala = max(
        float(np.linalg.norm(centro_ombros - centro_quadril)),
        float(np.linalg.norm(pts[11] - pts[12])),
        1e-4,
    )

    features = []
    for idx in INDICES_FEATURES:
        rel = (pts[idx] - centro_quadril) / escala
        features.extend(rel.tolist())

    for a, b, c in PARES_ANGULOS:
        features.append(calcular_angulo_3d(pts[a], pts[b], pts[c]))

    return features


def desenhar_stickman(tela, landmarks):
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


def salvar_amostras_pose(classe, amostras, caminho=POSES_CSV):
    arquivo_novo = not os.path.exists(caminho) or os.path.getsize(caminho) == 0
    n_features = len(amostras[0])
    with open(caminho, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if arquivo_novo:
            writer.writerow(["classe"] + [f"f{i}" for i in range(n_features)])
        for vetor in amostras:
            writer.writerow([classe] + [round(v, 5) for v in vetor])


def treinar_mlp():
    if not SKLEARN_DISPONIVEL:
        return False, "Biblioteca scikit-learn não instalada."
    if not os.path.exists(POSES_CSV):
        return False, f"Arquivo '{POSES_CSV}' não encontrado. Cadastre posições primeiro."

    X, y = [], []
    with open(POSES_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for linha in reader:
            if len(linha) < 2:
                continue
            y.append(linha[0])
            X.append([float(v) for v in linha[1:]])

    if not X:
        return False, "Nenhuma amostra encontrada no arquivo de poses."

    contagem = Counter(y)
    if len(contagem) < 2:
        return False, "Cadastre pelo menos 2 posições diferentes (ex.: 'normal' e 'rendicao')."

    X_np = np.array(X, dtype=np.float32)
    y_np = np.array(y)

    def novo_pipeline():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=0.001,
                max_iter=500,
                random_state=42,
            )),
        ])

    msg_acc = ""
    if min(contagem.values()) >= 5:
        X_treino, X_teste, y_treino, y_teste = train_test_split(
            X_np, y_np, test_size=0.2, stratify=y_np, random_state=42
        )
        avaliador = novo_pipeline()
        avaliador.fit(X_treino, y_treino)
        acc = avaliador.score(X_teste, y_teste) * 100
        msg_acc = f" Acurácia em teste: {acc:.1f}%."

    modelo = novo_pipeline()
    modelo.fit(X_np, y_np)
    joblib.dump(modelo, MLP_MODEL_FILE)
    carregar_modelo_mlp.clear()
    return True, f"Modelo MLP treinado com {len(X_np)} amostras.{msg_acc}"


def registar_alerta(alertas_lista, lock, origem, detalhe, latencia_ms):
    registro = {
        "Horário": datetime.now().strftime("%H:%M:%S"),
        "Totem": "TOTEM-REC-01 (Boa Vista)",
        "Gatilho": origem,
        "Detalhe": detalhe,
        "Latência (ms)": round(latencia_ms, 1),
        "Estado": "Despachado à Central",
    }
    with lock:
        alertas_lista.insert(0, registro)


# ---------- Interface Principal Streamlit ----------

def main():
    st.set_page_config(
        page_title="HawkVisionary — POC Totem Inteligente",
        page_icon="🛡️",
        layout="wide",
    )

    if "alertas" not in st.session_state:
        st.session_state["alertas"] = []

    if "rtc_state" not in st.session_state:
        st.session_state["rtc_state"] = {
            "lock": threading.Lock(),
            "mp_lock": threading.Lock(),
            "usar_stickman": True,
            "usar_mlp": True,
            "usar_rosto": True,
            "fundo_preto": False,
            "historico_probs": deque(maxlen=JANELA_SUAVIZACAO),
            "ultimo_alerta_ts": 0.0,
        }

    rtc_configuration, turn_ativo = obter_rtc_configuration()
    detector = carregar_detector_facial()
    landmarker, erro_landmarker = carregar_landmarker()
    recognizer = carregar_modelo_facial()
    modelo_mlp = carregar_modelo_mlp()
    pessoas = carregar_pessoas()

    st.title("🛡️ HawkVisionary — POC de Monitorização em Tempo Real")
    st.caption(
        "Totens inteligentes com IA na borda (OpenCV LBPH + MediaPipe Stick Man + MLP) "
        "e canal direto de emergência."
    )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Estado do Totem", "Online" if turn_ativo else "STUN (sem TURN)")
    col_m2.metric("Modelo Facial", "Ativo" if recognizer is not None else "Sem treino")
    col_m3.metric("Modelo MLP (Poses)", "Ativo" if modelo_mlp is not None else "Sem treino")
    col_m4.metric("Alertas Despachados", len(st.session_state["alertas"]))

    if erro_landmarker:
        st.warning(f"Stick Man indisponível neste ambiente ({erro_landmarker}). Facial e Botão de Pânico seguem ativos.")

    aba_monit, aba_rosto, aba_pose, aba_central = st.tabs([
        "📹 Monitorização em Tempo Real",
        "👤 Cadastrar Rosto",
        "🧍 Cadastrar Pose (MLP)",
        "🚨 Central Tática (Logs)",
    ])

    # --- ABA 1: MONITORIZAÇÃO EM TEMPO REAL (WEBRTC) ---
    with aba_monit:
        c_esq, c_dir = st.columns([1, 2])

        with c_esq:
            st.subheader("Controlo do Totem")
            usar_stickman = st.checkbox("Ativar Stick Man (MediaPipe)", value=True)
            usar_mlp = st.checkbox("Ativar Classificação de Pose (MLP)", value=True)
            usar_rosto = st.checkbox("Ativar Reconhecimento Facial (LBPH)", value=True)
            fundo_preto = st.checkbox("Modo Privacidade (fundo preto)", value=False)

            rtc_state = st.session_state["rtc_state"]
            with rtc_state["lock"]:
                rtc_state["usar_stickman"] = usar_stickman
                rtc_state["usar_mlp"] = usar_mlp
                rtc_state["usar_rosto"] = usar_rosto
                rtc_state["fundo_preto"] = fundo_preto

            st.divider()
            st.subheader("Canal Direto de Emergência")
            if st.button("🚨 Acionar Botão de Pânico", type="primary", use_container_width=True):
                t0 = time.perf_counter()
                lat = (time.perf_counter() - t0) * 1000
                registar_alerta(
                    st.session_state["alertas"],
                    rtc_state["lock"],
                    "Botão Físico",
                    "Pedido de socorro imediato no totem",
                    lat,
                )
                st.error("Alerta de pânico enviado para a Central Tática!")

            if st.button("🔄 Atualizar contagem de alertas", use_container_width=True):
                st.rerun()

        with c_dir:
            alertas_lista = st.session_state["alertas"]
            clahe_local = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

            def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
                t_inicio = time.perf_counter()
                img = frame.to_ndarray(format="bgr24")

                with rtc_state["lock"]:
                    flag_stick = rtc_state["usar_stickman"]
                    flag_mlp = rtc_state["usar_mlp"]
                    flag_rosto = rtc_state["usar_rosto"]
                    flag_preto = rtc_state["fundo_preto"]

                tela = np.zeros_like(img) if (flag_preto and flag_stick) else img.copy()
                alerta_disparado = False
                texto_alerta_pose = ""
                nomes_detetados = []

                # 1) Stick Man + MLP
                if flag_stick and landmarker is not None:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    with rtc_state["mp_lock"]:
                        resultado = landmarker.detect(mp_image)

                    if resultado.pose_landmarks:
                        desenhar_stickman(tela, resultado.pose_landmarks[0])

                        if flag_mlp and modelo_mlp is not None and resultado.pose_world_landmarks:
                            vetor = extrair_features_pose(resultado.pose_world_landmarks[0])
                            probs = modelo_mlp.predict_proba([vetor])[0]
                            rtc_state["historico_probs"].append(probs)

                            media_probs = np.mean(rtc_state["historico_probs"], axis=0)
                            idx_max = int(np.argmax(media_probs))
                            classe_pred = modelo_mlp.classes_[idx_max]
                            conf_pose = float(media_probs[idx_max])

                            if conf_pose >= POSE_CONF_MIN:
                                eh_alerta = classe_pred != "normal"
                                cor_pose = (0, 0, 255) if eh_alerta else (0, 255, 0)
                                prefixo = "ALERTA: " if eh_alerta else "Pose: "
                                texto_pose = f"{prefixo}{classe_pred.upper()} ({conf_pose * 100:.0f}%)"
                                if eh_alerta:
                                    alerta_disparado = True
                                    texto_alerta_pose = texto_pose
                            else:
                                cor_pose = (200, 200, 200)
                                texto_pose = f"Pose: indefinida ({conf_pose * 100:.0f}%)"

                            cv2.putText(
                                tela, texto_pose, (10, 35),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_pose, 2, cv2.LINE_AA
                            )
                    else:
                        rtc_state["historico_probs"].clear()

                # 2) Reconhecimento Facial LBPH
                if flag_rosto and recognizer is not None:
                    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = detector.detectMultiScale(
                        cinza, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
                    )
                    for (x, y, w, h) in faces:
                        rosto = preprocessar_rosto(cinza, x, y, w, h, clahe_local)
                        id_pred, conf = recognizer.predict(rosto)
                        if conf < THRESHOLD:
                            nome = pessoas.get(str(id_pred), f"Id {id_pred}")
                            texto, cor = f"{nome} ({conf:.0f})", (0, 255, 0)
                        else:
                            texto, cor = f"Desconhecido ({conf:.0f})", (0, 0, 255)
                        nomes_detetados.append(texto)

                        y_texto = max(y - 10, 25)
                        if not flag_preto:
                            cv2.rectangle(tela, (x, y), (x + w, y + h), cor, 2)
                        cv2.putText(
                            tela, texto, (x, y_texto),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2, cv2.LINE_AA
                        )

                latencia_ms = (time.perf_counter() - t_inicio) * 1000
                cv2.putText(
                    tela, f"Latencia: {latencia_ms:.0f} ms", (10, tela.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
                )

                agora = time.monotonic()
                if alerta_disparado and (agora - rtc_state["ultimo_alerta_ts"]) >= COOLDOWN_ALERTA_SEG:
                    rtc_state["ultimo_alerta_ts"] = agora
                    rosto_str = ", ".join(nomes_detetados) if nomes_detetados else "Sem rosto"
                    registar_alerta(
                        alertas_lista,
                        rtc_state["lock"],
                        "IA de Borda (MLP)",
                        f"{texto_alerta_pose} | Rosto: {rosto_str}",
                        latencia_ms,
                    )

                return av.VideoFrame.from_ndarray(tela, format="bgr24")

            if not turn_ativo:
                st.warning(
                    "TURN_USERNAME / TURN_CREDENTIAL não detetados em Secrets. "
                    "No Streamlit Cloud, configure-os em Manage app → Settings → Secrets."
                )

            st.info("Clique em **START** abaixo e autorize a câmara para iniciar a análise ao vivo.")
            webrtc_streamer(
                key="hawkvisionary-live",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=rtc_configuration,
                video_frame_callback=video_frame_callback,
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 640},
                        "height": {"ideal": 480},
                        "frameRate": {"ideal": 15},
                    },
                    "audio": False,
                },
                async_processing=True,
            )

    # --- ABA 2: CADASTRAR ROSTO ---
    with aba_rosto:
        st.subheader("Registo Facial (LBPH)")
        nome_pessoa = st.text_input("Nome da pessoa:")
        fotos_rosto = st.file_uploader(
            "Carregue 1 ou mais imagens com o rosto visível",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="upload_rosto",
        )
        if st.button("Salvar amostras e treinar LBPH"):
            if not nome_pessoa.strip() or not fotos_rosto:
                st.warning("Indique o nome e envie pelo menos uma imagem.")
            else:
                pessoas_atuais = carregar_pessoas()
                subject_id = next(
                    (int(k) for k, v in pessoas_atuais.items() if v.casefold() == nome_pessoa.strip().casefold()),
                    None,
                )
                if subject_id is None:
                    subject_id = novo_id(pessoas_atuais)
                    pessoas_atuais[str(subject_id)] = nome_pessoa.strip()
                    salvar_pessoas(pessoas_atuais)

                os.makedirs(DATA_DIR, exist_ok=True)
                clahe_cad = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                salvas = 0
                for idx, arq in enumerate(fotos_rosto, start=1):
                    img = decodificar_imagem(arq)
                    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = detector.detectMultiScale(cinza, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
                    for (x, y, w, h) in faces[:1]:
                        rosto = preprocessar_rosto(cinza, x, y, w, h, clahe_cad)
                        nome_arq = f"subject{subject_id:02d}.{int(time.time() * 1000)}_{idx:02d}.jpg"
                        cv2.imwrite(os.path.join(DATA_DIR, nome_arq), rosto)
                        salvas += 1

                if salvas > 0:
                    ok, msg = treinar_facial()
                    st.success(f"{salvas} amostra(s) gravada(s). {msg}") if ok else st.error(msg)
                else:
                    st.error("Nenhum rosto detetado nas imagens enviadas.")

    # --- ABA 3: CADASTRAR POSE ---
    with aba_pose:
        st.subheader("Registo de Posturas e Treino do MLP")
        classe_pose = st.text_input("Nome da classe (ex.: normal, rendicao, mira):").strip().lower()
        fotos_pose = st.file_uploader(
            "Carregue imagens de exemplo desta postura",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="upload_pose",
        )
        if st.button("Extrair features e salvar no dataset"):
            if not classe_pose or not fotos_pose:
                st.warning("Indique o nome da classe e envie pelo menos uma imagem.")
            elif landmarker is None:
                st.error("MediaPipe não disponível.")
            else:
                amostras = []
                for arq in fotos_pose:
                    img = decodificar_imagem(arq)
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = landmarker.detect(mp_image)
                    if res.pose_world_landmarks:
                        amostras.append(extrair_features_pose(res.pose_world_landmarks[0]))

                if amostras:
                    salvar_amostras_pose(classe_pose, amostras)
                    st.success(f"{len(amostras)} amostra(s) da classe '{classe_pose}' guardadas em {POSES_CSV}.")
                else:
                    st.error("Não foi possível extrair pontos corporais das imagens enviadas.")

        if st.button("Treinar / Retreinar Classificador MLP"):
            ok, msg = treinar_mlp()
            st.success(msg) if ok else st.warning(msg)

    # --- ABA 4: CENTRAL TÁTICA ---
    with aba_central:
        st.subheader("Registo de Ocorrências e Telemetria (Simulação de Despacho)")
        if st.button("🔄 Recarregar logs"):
            st.rerun()
        if st.session_state["alertas"]:
            st.dataframe(st.session_state["alertas"], use_container_width=True)
            if st.button("Limpar histórico da sessão"):
                st.session_state["alertas"] = []
                st.rerun()
        else:
            st.info(
                "Nenhum alerta registado nesta sessão. Acione o Botão de Pânico ou "
                "realize uma postura de risco em frente à câmara."
            )


if __name__ == "__main__":
    main()
