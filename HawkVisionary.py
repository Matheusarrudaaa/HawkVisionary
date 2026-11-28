import csv
import cv2
import math
import os
import re
import json
import time
import urllib.request
from collections import Counter, deque
import numpy as np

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

# ---------- Configurações: Reconhecimento Facial ----------
DATA_DIR = "data"                       # pasta com as amostras de rosto
FACE_MODEL_FILE = "lbph_classifier.yml" # modelo LBPH treinado
NOMES_FILE = "pessoas.json"             # arquivo com id -> nome
FACE_SIZE = (200, 200)                  # tamanho padrão dos recortes
THRESHOLD = 70                          # menor = mais parecido; ajuste testando
PADRAO_ARQUIVO = re.compile(r"^subject(\d+)\..+\.jpg$")

# ---------- Configurações: Stick Man e MLP de Poses ----------
POSE_MODEL_FILE = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSES_CSV = "poses.csv"                 # dataset das posições salvas
MLP_MODEL_FILE = "mlp_poses.joblib"     # modelo MLP treinado
POSE_CONF_MIN = 0.75                    # confiança mínima (0 a 1) para exibir alerta
JANELA_SUAVIZACAO = 10                  # nº de frames para estabilizar a predição

VISIBILIDADE_MIN = 0.5
COR_LINHA = (0, 255, 0)                 # verde
COR_ARTICULACAO = (0, 200, 255)         # amarelo-alaranjado
ESPESSURA = 4

MEMBROS = [
    (11, 13), (13, 15),                 # braço esquerdo
    (12, 14), (14, 16),                 # braço direito
    (23, 25), (25, 27), (27, 31),       # perna e pé esquerdos
    (24, 26), (26, 28), (28, 32),       # perna e pé direitos
]
ARTICULACOES = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# 13 pontos principais (x, y, z) = 39 features + 6 ângulos = 45 features
INDICES_FEATURES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
PARES_ANGULOS = [
    (11, 13, 15),  # cotovelo esquerdo
    (12, 14, 16),  # cotovelo direito
    (23, 11, 13),  # ombro esquerdo
    (24, 12, 14),  # ombro direito
    (23, 25, 27),  # joelho esquerdo
    (24, 26, 28),  # joelho direito
]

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
            cv2.imshow("Cadastro Facial", frame)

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

    treinar_facial()


def treinar_facial():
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
    print(f"Modelo facial treinado com {len(faces)} amostras.")


# ---------- Stick Man e Extração de Features ----------

def garantir_modelo_pose():
    """Baixa o modelo Pose Landmarker se ele ainda não existir na pasta."""
    if not os.path.exists(POSE_MODEL_FILE):
        print("Baixando modelo de pose (~6 MB)...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_FILE)
        print("Download concluído.")


def criar_landmarker():
    garantir_modelo_pose()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_FILE),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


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
    """
    Converte pose_world_landmarks (3D) em um vetor fixo de 45 números:
    - 13 articulações (x, y, z) centralizadas no quadril e normalizadas pela escala do tronco
    - 6 ângulos das principais articulações (cotovelos, ombros e joelhos)
    """
    pts = {
        idx: np.array(
            [world_landmarks[idx].x, world_landmarks[idx].y, world_landmarks[idx].z],
            dtype=np.float32,
        )
        for idx in INDICES_FEATURES
    }

    centro_quadril = (pts[23] + pts[24]) / 2.0
    centro_ombros = (pts[11] + pts[12]) / 2.0

    # Normaliza pelo tamanho do tronco ou largura dos ombros para ser invariante à estatura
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


# ---------- Cadastro de Poses e Treino do MLP ----------

def salvar_amostras_pose(classe, amostras):
    """Adiciona amostras ao arquivo poses.csv (cria cabeçalho se for novo)."""
    arquivo_novo = not os.path.exists(POSES_CSV) or os.path.getsize(POSES_CSV) == 0
    n_features = len(amostras[0])

    with open(POSES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if arquivo_novo:
            writer.writerow(["classe"] + [f"f{i}" for i in range(n_features)])
        for vetor in amostras:
            writer.writerow([classe] + [round(v, 5) for v in vetor])


def fluxo_cadastro_pose(n_amostras=60, espera_inicial=3):
    """Captura amostras de uma posição corporal e salva no poses.csv."""
    if not MEDIAPIPE_DISPONIVEL:
        print("Erro: 'mediapipe' não instalado. Rode: pip install mediapipe")
        return

    print("\nDica: cadastre sempre a classe 'normal' além das poses de alerta (ex: 'rendicao', 'mira').")
    classe = input("Nome da posição: ").strip().lower()
    if not classe:
        print("O nome da posição não pode ser vazio.")
        return

    landmarker = criar_landmarker()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        landmarker.close()
        return

    amostras = []
    ultimo_ts = 0
    inicio = time.monotonic()
    ultima_captura = 0.0

    try:
        while len(amostras) < n_amostras:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao ler frame da webcam.")
                break

            agora = time.monotonic()
            decorrido = agora - inicio

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(int(agora * 1000), ultimo_ts + 1)
            ultimo_ts = ts_ms

            resultado = landmarker.detect_for_video(mp_image, ts_ms)

            if resultado.pose_landmarks:
                desenhar_stickman(frame, resultado.pose_landmarks[0])

            if decorrido < espera_inicial:
                restante = math.ceil(espera_inicial - decorrido)
                cv2.putText(
                    frame, f"Prepare a pose '{classe}' em {restante}s...",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA
                )
            else:
                # Captura ~10 amostras por segundo para gerar leve variação natural
                if resultado.pose_world_landmarks and (agora - ultima_captura) >= 0.1:
                    vetor = extrair_features_pose(resultado.pose_world_landmarks[0])
                    amostras.append(vetor)
                    ultima_captura = agora

                cv2.putText(
                    frame, f"Gravando '{classe}': {len(amostras)}/{n_amostras} (Q para cancelar)",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA
                )

            cv2.imshow("Cadastro de Posicao", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()
        cam.release()
        cv2.destroyAllWindows()

    if not amostras:
        print("Nenhuma amostra de pose capturada.")
        return

    salvar_amostras_pose(classe, amostras)
    print(f"{len(amostras)} amostras da posição '{classe}' salvas em '{POSES_CSV}'.")

    if SKLEARN_DISPONIVEL:
        treinar_mlp()
    else:
        print("Instale 'scikit-learn' (pip install scikit-learn) para treinar o MLP.")


def treinar_mlp():
    """Treina um MLP (StandardScaler + MLPClassifier) com as poses salvas em poses.csv."""
    if not SKLEARN_DISPONIVEL:
        print("Erro: 'scikit-learn' não instalado. Rode: pip install scikit-learn")
        return

    if not os.path.exists(POSES_CSV):
        print(f"Arquivo '{POSES_CSV}' não encontrado. Cadastre posições primeiro.")
        return

    X, y = [], []
    with open(POSES_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # pula cabeçalho
        for linha in reader:
            if len(linha) < 2:
                continue
            y.append(linha[0])
            X.append([float(v) for v in linha[1:]])

    if not X:
        print("Nenhuma amostra encontrada no arquivo de poses.")
        return

    contagem = Counter(y)
    print("\nResumo do dataset de poses:")
    for cls, qtd in sorted(contagem.items()):
        print(f"  - {cls}: {qtd} amostras")

    if len(contagem) < 2:
        print("Cadastre pelo menos 2 posições diferentes (ex: 'normal' e 'rendicao') para treinar o MLP.")
        return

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

    # Avalia em 20% dos dados se cada classe tiver amostras suficientes
    if min(contagem.values()) >= 5:
        X_treino, X_teste, y_treino, y_teste = train_test_split(
            X_np, y_np, test_size=0.2, stratify=y_np, random_state=42
        )
        avaliador = novo_pipeline()
        avaliador.fit(X_treino, y_treino)
        acc = avaliador.score(X_teste, y_teste) * 100
        print(f"Acurácia do MLP no conjunto de teste: {acc:.1f}%")

    # Treina o modelo final com 100% das amostras e salva em disco
    modelo = novo_pipeline()
    modelo.fit(X_np, y_np)
    joblib.dump(modelo, MLP_MODEL_FILE)
    print(f"Modelo MLP salvo em '{MLP_MODEL_FILE}' ({len(X_np)} amostras no total).")


# ---------- Execução em Tempo Real (Facial, Stick Man e MLP) ----------

def executar_rastreamento(usar_rosto=True, usar_stickman=True, usar_mlp=True):
    """Executa reconhecimento facial, stick man e classificação de pose via MLP."""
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
    modelo_mlp = None
    if usar_stickman:
        if not MEDIAPIPE_DISPONIVEL:
            print("Erro: 'mediapipe' não instalado. Rode: pip install mediapipe")
            return
        landmarker = criar_landmarker()

        if usar_mlp:
            if SKLEARN_DISPONIVEL and os.path.exists(MLP_MODEL_FILE):
                modelo_mlp = joblib.load(MLP_MODEL_FILE)
                print(f"MLP carregado. Posições conhecidas: {', '.join(modelo_mlp.classes_)}")
            else:
                print("Aviso: modelo MLP não encontrado. Rodando apenas o Stick Man.")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        if landmarker is not None:
            landmarker.close()
        return

    fundo_preto = False
    ultimo_ts = 0
    historico_probs = deque(maxlen=JANELA_SUAVIZACAO)

    partes = []
    if usar_rosto:
        partes.append("Facial")
    if usar_stickman:
        partes.append("Stick Man")
    if modelo_mlp is not None:
        partes.append("MLP")
    titulo = " + ".join(partes)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao ler frame da webcam.")
                break

            tela = np.zeros_like(frame) if (fundo_preto and usar_stickman) else frame.copy()

            # 1) Rastreamento do corpo (Stick Man) + Classificação MLP
            if usar_stickman and landmarker is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(int(time.monotonic() * 1000), ultimo_ts + 1)
                ultimo_ts = ts_ms

                resultado = landmarker.detect_for_video(mp_image, ts_ms)
                if resultado.pose_landmarks:
                    desenhar_stickman(tela, resultado.pose_landmarks[0])

                    if modelo_mlp is not None and resultado.pose_world_landmarks:
                        vetor = extrair_features_pose(resultado.pose_world_landmarks[0])
                        probs = modelo_mlp.predict_proba([vetor])[0]
                        historico_probs.append(probs)

                        media_probs = np.mean(historico_probs, axis=0)
                        idx_max = int(np.argmax(media_probs))
                        classe_pred = modelo_mlp.classes_[idx_max]
                        conf_pose = float(media_probs[idx_max])

                        if conf_pose >= POSE_CONF_MIN:
                            eh_alerta = classe_pred != "normal"
                            cor_pose = (0, 0, 255) if eh_alerta else (0, 255, 0)
                            prefixo = "ALERTA: " if eh_alerta else "Pose: "
                            texto_pose = f"{prefixo}{classe_pred.upper()} ({conf_pose * 100:.0f}%)"
                        else:
                            cor_pose = (200, 200, 200)
                            texto_pose = f"Pose: indefinida ({conf_pose * 100:.0f}%)"

                        cv2.putText(
                            tela, texto_pose, (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, cor_pose, 2, cv2.LINE_AA
                        )
                else:
                    historico_probs.clear()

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
        print("\n1 - Cadastrar pessoa (rosto)")
        print("2 - Cadastrar posição do corpo (para MLP)")
        print("3 - Retreinar MLP de posições")
        print("4 - Facial + Stick Man + MLP (tudo junto)")
        print("5 - Apenas reconhecimento facial")
        print("6 - Apenas Stick Man + MLP")
        print("7 - Sair")
        escolha = input("Escolha uma opção (1 a 7): ").strip()

        if escolha == "1":
            fluxo_cadastro()
        elif escolha == "2":
            fluxo_cadastro_pose()
        elif escolha == "3":
            treinar_mlp()
        elif escolha == "4":
            executar_rastreamento(usar_rosto=True, usar_stickman=True, usar_mlp=True)
        elif escolha == "5":
            executar_rastreamento(usar_rosto=True, usar_stickman=False, usar_mlp=False)
        elif escolha == "6":
            executar_rastreamento(usar_rosto=False, usar_stickman=True, usar_mlp=True)
        elif escolha == "7":
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    menu()
