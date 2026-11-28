import cv2
import os
import re
import json
import time
import numpy as np

DATA_DIR = "data"                  # pasta com as amostras de rosto
MODEL_FILE = "lbph_classifier.yml" # modelo treinado
NOMES_FILE = "pessoas.json"        # ficheiro com id -> nome
FACE_SIZE = (200, 200)             # tamanho padrão dos recortes
THRESHOLD = 70                     # menor = mais parecido; ajuste testando
PADRAO_ARQUIVO = re.compile(r"^subject(\d+)\..+\.jpg$")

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


# ---------- Ficheiro de pessoas (id -> nome) ----------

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


# ---------- Registo / Cadastro ----------

def capturar_amostras(subject_id, n_amostras=30):
    """Captura amostras do rosto da pessoa pela webcam e devolve o total guardado."""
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

            for (x, y, w, h) in faces[:1]:  # usa apenas o primeiro rosto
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

            # Espera 100 ms entre capturas para gerar variações do rosto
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

    # Pesquisa ignorando maiúsculas/minúsculas para evitar IDs duplicados
    subject_id = next(
        (int(k) for k, v in pessoas.items() if v.casefold() == nome.casefold()),
        None,
    )
    eh_novo = subject_id is None

    if eh_novo:
        subject_id = novo_id(pessoas)
        print(f"A iniciar registo de {nome} (id {subject_id})...")
    else:
        nome_existente = pessoas[str(subject_id)]
        print(
            f"{nome_existente} já estava registado(a) com o id {subject_id}. "
            "Serão adicionadas novas amostras."
        )

    capturadas = capturar_amostras(subject_id, n_amostras=30)
    if capturadas == 0:
        print("Nenhuma amostra capturada. Registo cancelado.")
        return

    if eh_novo:
        pessoas[str(subject_id)] = nome
        salvar_pessoas(pessoas)
        print(f"{nome} foi adicionado(a) com o id {subject_id} ({capturadas} amostras).")
    else:
        print(f"{capturadas} novas amostras adicionadas para {pessoas[str(subject_id)]}.")

    treinar()


# ---------- Treino ----------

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
    recognizer.write(MODEL_FILE)
    print(f"Modelo treinado com {len(faces)} amostras.")


# ---------- Reconhecimento ----------

def reconhecer():
    """Reconhece rostos em tempo real pela webcam."""
    if not os.path.exists(MODEL_FILE):
        print("Modelo não encontrado. Registe uma pessoa primeiro.")
        return

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Erro: não foi possível abrir a webcam.")
        return

    pessoas = carregar_pessoas()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("Erro ao ler frame da webcam.")
                break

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
                cv2.rectangle(frame, (x, y), (x+w, y+h), cor, 2)
                cv2.putText(
                    frame, texto, (x, y_texto),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2
                )

            cv2.imshow("Reconhecimento (Q para voltar)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


# ---------- Menu ----------

def menu():
    while True:
        print("\n1 - Cadastrar pessoa")
        print("2 - Reconhecimento facial")
        print("3 - Sair")
        escolha = input("Escolha uma opção (1, 2 ou 3): ").strip()

        if escolha == "1":
            fluxo_cadastro()
        elif escolha == "2":
            reconhecer()
        elif escolha == "3":
            break
        else:
            print("Opção inválida.")


if __name__ == "__main__":
    menu()
