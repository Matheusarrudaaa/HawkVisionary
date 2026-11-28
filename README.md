# HawkVisionary

# Reconhecimento Facial, Rastreamento Corporal (Stick Man) e Classificação de Posturas com MLP

Aplicação em Python para visão computacional em tempo real via webcam que combina **reconhecimento facial**, **rastreamento de esqueleto corporal em estilo stick man** e **classificação de posturas por rede neural (MLP)** para detecção de situações de alerta.

## Funcionalidades

* **Cadastro e Reconhecimento Facial:** Detecção de rostos com Haar Cascade, normalização de iluminação via CLAHE e classificação com LBPH (`cv2.face`).
* **Rastreamento Corporal (Stick Man):** Detecção de 33 pontos corporais em tempo real com **MediaPipe Pose Landmarker**, desenhando cabeça, tronco, membros e articulações sobre o vídeo ou em fundo preto.
* **Cadastro de Posturas 3D:** Gravação de amostras corporais com contagem regressiva (3 segundos) e extração de **45 características normalizadas** a partir de `pose_world_landmarks`:
  * 39 coordenadas `(x, y, z)` de 13 articulações principais centralizadas no quadril e escaladas pelo tronco (invariante à distância da câmera e estatura).
  * 6 ângulos 3D (cotovelos, ombros e joelhos).
* **Classificação de Posturas com MLP:** Pipeline `StandardScaler` + `MLPClassifier` (camadas ocultas `64 → 32`) com suavização temporal por média móvel (10 frames) para evitar oscilações e alarmes falsos.
* **Execução Unificada:** Menu interativo para rodar todos os módulos simultaneamente ou de forma independente.

## Pré-requisitos

* Python 3.9 ou superior
* Webcam funcional
* Conexão com a internet na primeira execução do Stick Man (para download automático do modelo `pose_landmarker_lite.task`, ~6 MB)

## Instalação

1. Crie e ative um ambiente virtual:

```bash
python -m venv .venv

Windows (PowerShell):

PowerShell
.\.venv\Scripts\Activate.ps1
Linux / macOS:

Bash
source .venv/bin/activate

##Instale as dependências:

pip install opencv-contrib-python numpy mediapipe scikit-learn

Atenção: Utilize opencv-contrib-python em vez de opencv-python. Caso ambos estejam instalados, desinstale o pacote padrão para evitar conflito com o módulo cv2.face:

pip uninstall opencv-python -y
pip install opencv-contrib-python

#Como Usar

Execute o script principal pelo terminal:

python HawkVisionary.py

Opção Descrição
1,"Cadastra uma nova pessoa (captura 30 amostras faciais) e treina o modelo LBPH. Se o nome já existir, adiciona novas amostras ao mesmo ID."
2,"Cadastra uma postura corporal (60 amostras após contagem de 3s), grava em poses.csv e treina automaticamente o MLP."
3,Retreina o modelo MLP manualmente a partir do poses.csv e exibe a acurácia no conjunto de teste.
4,Executa Reconhecimento Facial + Stick Man + Classificação MLP simultaneamente.
5,Executa apenas o reconhecimento facial.
6,Executa apenas o Stick Man com classificação de posturas via MLP.
7,Encerra o programa.

Boas Práticas para Treinar o MLP
Cadastre sempre a classe normal: Inclua movimentos cotidianos (em pé, mexendo os braços, girando levemente o tronco). Qualquer classe com nome diferente de normal é tratada na tela como ALERTA: <CLASSE> em vermelho.

Cadastre pelo menos 2 classes: O treino do MLP exige no mínimo duas posições distintas (por exemplo: normal, rendicao, mira).

Varie ângulos e distâncias: Para melhorar a generalização, repita a opção 2 com o mesmo nome da postura em diferentes posições em relação à câmera; as novas amostras serão acumuladas no poses.csv.

Estrutura de Arquivos
Arquivos gerados automaticamente na pasta do projeto durante o uso:

.
├── Reconhecimento_Facial.py   # Script principal
├── data/                      # Recortes faciais em escala de cinza (.jpg)
├── pessoas.json               # Mapeamento ID -> Nome dos rostos cadastrados
├── lbph_classifier.yml        # Modelo facial LBPH treinado
├── pose_landmarker_lite.task  # Modelo MediaPipe Pose (baixado automaticamente)
├── poses.csv                  # Dataset numérico das posturas (45 features por linha)
└── mlp_poses.joblib           # Pipeline StandardScaler + MLP treinado

Limitações e Solução de Problemas
Detecção de objetos: O módulo de stick man analisa apenas a geometria corporal, sem identificar objetos nas mãos (como armas ou celulares). Para confirmação visual de objetos, recomenda-se combinar a postura com um detector de objetos (ex.: YOLO).

Webcam não abre no Windows: Caso cv2.VideoCapture(0) falhe ou trave, substitua por cv2.VideoCapture(0, cv2.CAP_DSHOW) ou teste o índice 1 para câmeras externas.

Ambiente iluminado: Tanto o Haar Cascade quanto o LBPH apresentam melhor estabilidade em ambientes com iluminação frontal uniforme.
