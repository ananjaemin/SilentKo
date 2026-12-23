# SilentKo

소리 없이 입 모양만으로 한국어 문장을 입력해 보려는 연구용 프로토타입입니다. Mac 카메라로 입 주변을 녹화하고, 인식하고, 내 입 모양에 맞게 다시 학습할 수 있습니다. 녹화와 인식은 모두 내 컴퓨터에서 이루어집니다.

![SilentKo 녹화 화면](docs/studio.png)

> *SilentKo is a Korean lip-reading research prototype for Apple Silicon Macs. It records mouth crops, recognizes them offline and adapts to one speaker. Accuracy is still low: on 20 silent sentences from one speaker, the character error rate was 80% before adaptation and 73% after.*

## 설치

Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), Xcode Command Line Tools가 필요합니다.

```bash
git clone https://github.com/ananjaemin/SilentKo.git
cd SilentKo
./setup.sh
```

기반 모델은 이 저장소에 없습니다. [OLKAVS 저장소](https://github.com/IIP-Sogang/olkavs-avspeech)의 이용 조건을 확인하고 [영상 전용 체크포인트](https://drive.google.com/file/d/1nFLZHVwKgYrds-JJbFDJPlu5DJ1jeubC/view)를 받아 `weights/multiview_lip.pt`에 두세요.

```bash
open SilentKo.app
```

앱은 폴더 안의 파일을 함께 사용하므로 `SilentKo.app`만 따로 옮기면 실행되지 않습니다.

## 사용법

1. **준비 운동**에서 카메라를 켜고 스페이스바로 녹화를 시작하고 끝냅니다. 인식이 틀려도 문장을 제대로 읽었다면 저장하세요.
2. **개인화 학습**에서 80문장을 소리 없이 읽습니다. 중간에 멈췄다가 이어서 할 수 있습니다.
3. 앱을 닫고 `.venv/bin/python personalize.py`를 실행합니다.
4. 앱을 다시 열고 **개인화 · 후보 5개**를 선택합니다.
5. **평가**에서 학습에 쓰지 않은 문장으로 결과를 확인합니다.

입 주변 영상과 인식 기록은 `recordings/`에, 개인화 결과는 `weights/personal/`에 저장됩니다. 얼굴 전체 영상과 소리는 저장하지 않습니다. 두 폴더는 개인정보이므로 공유하지 마세요.

## 성능과 한계

| 평가 | 문장 수 | 기본 모델 | 개인화 후 |
|---|---:|---:|---:|
| 소리 내어 말한 영상, 오디오 제외 (AI Hub 화자 3명) | 150 | 39.25% | - |
| **소리 없이 말한 영상 (제작자 1명)** | 20 | **80.00%** | **72.99%** |

숫자는 후보 5개 중 첫 후보의 문자 오류율이며 낮을수록 좋습니다. 소리 없이 말하면 아직 대부분 틀립니다. 개인화 전후 모두 20문장 중 1문장만 완전히 맞았습니다.

무성 결과는 한 사람이 녹화한 60문장으로 학습하고 나머지 20문장으로 확인한 값입니다. 이 20문장으로 학습 횟수도 골랐기 때문에 새로운 문장에서는 오류율이 더 높을 수 있습니다. 숫자나 부정어도 틀릴 수 있으니 확인 없이 명령으로 실행하지 마세요.

자세한 실험 결과와 직접 준비한 데이터로 학습하는 방법은 [Hugging Face 모델 카드](https://huggingface.co/ananjaemin/SilentKo)에 있습니다.

## 개발

```bash
.venv/bin/python -m unittest discover -s tests
```

테스트에는 기반 모델이 필요합니다. 카메라는 사용하지 않습니다.

| 파일 | 역할 |
|---|---|
| `studio.py`, `tracking.py`, `collection.py` | 앱 화면, 입술 추적, 문장 목록과 녹화 품질 검사 |
| `lipread.py`, `beam_decoder.py` | 인식과 후보 탐색 |
| `personalize.py`, `personal_fit.py` | 개인화 학습 |
| `train.py`, `train_head.py`, `multi_train.py`, `lora_*.py` | 여러 화자 데이터 학습 |

## 라이선스와 출처

이 저장소의 코드는 [MIT 라이선스](LICENSE)입니다. OLKAVS 코드와 가중치, AI Hub 데이터는 포함하지 않으며 각각의 조건을 따릅니다.

- Park et al., [OLKAVS: An Open Large-Scale Korean Audio-Visual Speech Dataset](https://doi.org/10.1109/ICASSP48485.2024.10446901), ICASSP 2024.
- 과학기술정보통신부와 한국지능정보사회진흥원(NIA)의 AI Hub 사업 결과물인 [립리딩(입모양) 음성인식 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=538)를 활용했습니다.
- 입술 추적에는 [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)를 사용합니다.
