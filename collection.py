"""Korean recording plan and model-independent mouth clip quality checks."""
import unicodedata

import numpy as np


_PILOT = """오늘 할 일을 순서대로 적어 줘
아까 읽은 글을 한 줄로 줄여 줘
다음 주에 비가 올지 궁금해
화면에 나온 문구를 번역해 줘
이 함수가 어떤 일을 하는지 알려 줘
어제 바꾼 부분만 보여 줘
사진을 두 장씩 나란히 놓아 줘
파란색 버튼을 오른쪽으로 옮겨 줘
아직 메시지를 보내지 마
내일 오전 아홉 시에 다시 알려 줘"""

_TRAIN = """아침에 일어나서 물을 한 잔 마셨어
퇴근길에 들를 만한 빵집이 있을까
이번 주말에는 어디로 놀러 갈까
저녁에 먹을 간단한 요리를 추천해 줘
냉장고에 남은 채소부터 써 볼래
다음 달 여행에 필요한 물건을 적어 줘
기차역에서 공항까지 얼마나 걸려
조용히 책 읽기 좋은 장소를 찾아 줘
비 오는 날에 어울릴 만한 노래가 있어
커피 대신 따뜻한 차를 마시고 싶어
처음 배우는 사람도 이해하게 설명해 줘
이 두 가지 방법의 차이가 뭐야
앞에서 한 이야기를 이어서 써 줘
가장 중요한 내용을 맨 위에 적어 줘
글의 흐름이 어색한 곳을 찾아 줘
마지막 문단에 짧은 예시를 추가해 줘
이 표현은 어떤 상황에서 쓸 수 있어
낯선 단어의 뜻을 쉽게 풀어 줘
중복되는 문장을 하나로 합쳐 줘
말투를 조금 더 부드럽게 바꿔 줘
받는 사람이 바로 이해할 수 있게 다듬어 줘
회의에서 나온 의견을 주제별로 묶어 줘
아직 결정되지 않은 사항도 표시해 줘
이번 달에 끝낼 수 있는 일부터 골라 줘
꼭 참석해야 하는 회의가 언제야
오후 두 시에 약속이 겹치는지 확인해 줘
여유 시간이 얼마나 남았는지 계산해 줘
쉬는 시간을 십 분 정도 넣어 줘
내가 놓친 부분이 있는지 검토해 줘
제목 아래에 날짜와 이름을 넣어 줘
작은 화면에서도 잘 보이게 만들어 줘
위쪽 여백을 조금만 더 넓혀 줘
검색창이 너무 길어서 글자가 잘려
어두운 배경에 맞는 색을 골라 줘
왼쪽에 있는 메뉴를 접을 수 있게 해 줘
마지막 사진을 첫 화면에 배치해 줘
빈칸을 누르면 달력이 열리게 바꿔 줘
표의 각 열을 같은 너비로 맞춰 줘
오른쪽 아래에 작은 아이콘을 그려 줘
글씨가 겹치는 이유를 확인해 줘
방금 수정한 코드를 다시 읽어 봐
처음부터 문제가 생긴 과정을 정리해 줘
실패한 검사만 따로 실행해 줘
목록이 비었을 때 어떻게 되는지 보여 줘
코드가 멈춘 위치를 구체적으로 알려 줘
변수 이름을 좀 더 정확하게 바꿔 줘
파일을 열기 전에 크기를 검사해 줘
두 작업을 동시에 처리할 수 있을까
이 요청이 오래 걸리는 이유가 뭘까
서버가 꺼져도 기록을 볼 수 있게 해 줘
같은 값을 여러 번 읽는 부분을 찾아 줘
입력한 내용이 사라지지 않게 고쳐 줘
호출 순서를 그림으로 설명해 줘
지금 쓰는 설정을 다른 폴더에 복사해 줘
필요한 권한이 무엇인지 먼저 알려 줘
잘못된 주소를 입력하면 안내를 띄워 줘
예외가 발생한 경우를 따로 기록해 줘
모든 항목을 한꺼번에 선택하고 싶어
지난 버전과 달라진 점을 정리해 줘
실행하기 전에 예상 결과를 말해 줘
이미 끝난 작업은 목록에서 빼 줘
결과가 세 개보다 많으면 접어서 보여 줘
새 파일을 만들지 말고 원본을 열어 줘
여섯 시 이후에는 알림을 끄고 싶어
백 원 단위로 반올림해 줘
열두 달 동안 얼마나 모을 수 있을까
두 번째 줄부터 다섯 번째 줄까지 읽어 줘
한 시간 반 뒤에 다시 확인해 줘
세 번 연속으로 실패하면 멈춰 줘
날짜가 없는 행은 제외해 줘
이름이나 전화번호는 절대 넣지 마
흰 바탕에 검은 글씨로 써 줘
비용이 가장 적게 드는 방법이 뭐야
결론부터 말하고 이유를 덧붙여 줘
빈 페이지는 인쇄하지 않도록 해 줘
전체 길이를 절반 정도로 줄여 줘
파일 이름에 오늘 날짜를 붙여 줘
내가 고른 항목만 따로 모아 줘
틀린 곳이 없으면 그대로 두면 돼
나중에 다시 볼 수 있게 저장해 줘"""

# Held-out requests in three groups of twenty: general, engineering, contrasts.
_TEST = """냉장고에 달걀과 두부가 있는데 뭘 만들까
점심을 먹고 가볍게 걸을 곳을 알려 줘
강아지와 함께 갈 수 있는 숙소를 골라 줘
친구의 생일 카드를 어떻게 쓰면 좋을까
출근 시간에 덜 붐비는 길을 찾아 줘
집에서 허리를 풀어 주는 운동을 알려 줘
바닷가에서 찍은 사진에 제목을 붙여 줘
이번에 읽을 소설의 줄거리가 궁금해
겨울에 실내 습도는 어느 정도가 좋아
지난 여행에서 쓴 돈을 항목별로 나눠 줘
부모님께 드릴 편지를 자연스럽게 고쳐 줘
회사 소개를 처음 듣는 사람에게 설명해 봐
발표할 때 나올 만한 질문을 뽑아 줘
오늘 수업에서 배운 개념으로 퀴즈를 내 줘
반대하는 입장에서도 근거를 찾아 줘
비교할 때 어떤 기준을 쓰면 좋을까
이 문장에서 누가 무엇을 했는지 알려 줘
주인공이 떠난 뒤의 이야기를 상상해 봐
목요일 저녁 약속을 금요일로 바꿔 줘
매일 조금씩 외국어를 공부하는 계획을 세워 줘
앱을 다시 켜면 로그인이 풀리는 이유를 찾아 줘
사진을 올리면 화면이 멈추는 문제를 해결해 줘
새 창을 닫았을 때 이전 위치로 돌아가게 해 줘
목록 맨 아래에서 다음 자료를 읽어 오게 해 줘
오류가 난 시점의 메모리 사용량을 보여 줘
새로운 기능을 기존 설정과 분리해 줘
저장 버튼을 빠르게 누르는 상황을 검사해 줘
검색 결과가 없을 때 나오는 문구를 바꿔 줘
화면을 돌려도 버튼이 가려지지 않게 해 줘
기본값이 실제로 어디에서 정해지는지 찾아 줘
입력값이 바뀔 때마다 기록이 남는지 살펴봐 줘
어떤 파일이 가장 자주 바뀌었는지 알려 줘
수정한 코드가 다른 기능에 미칠 영향을 설명해 줘
시작할 때 필요 없는 모듈을 나중에 불러와 줘
서로 다른 기기에서 같은 문제가 생기는지 확인해 줘
줄바꿈이 들어간 글도 제대로 처리하게 해 줘
날짜순으로 정렬하는 함수를 짜 줘
연결이 끊겼을 때의 동작을 문서로 남겨 줘
내 컴퓨터에서 다시 실행하는 방법을 적어 줘
오래된 설정을 새 형식으로 옮기는 절차가 궁금해
이 파일은 지금 지워 줘
이 파일은 지금 지우지 마
바뀐 내용을 모두 공개해 줘
바뀐 내용을 공개하지 마
첫 번째 후보를 골라 줘
세 번째 후보를 골라 줘
알림을 십오 분 뒤로 미뤄 줘
알림을 오십 분 뒤로 미뤄 줘
한 번에 네 줄씩 보여 줘
한 번에 열네 줄씩 보여 줘
마감일을 하루 앞당겨 줘
마감일을 하루 늦춰 줘
표에 나온 금액을 만 원씩 더해 줘
표에 나온 금액을 만 원씩 빼 줘
파란 펜으로 밑줄을 그어 줘
빨간 펜으로 밑줄을 그어 줘
받은 편지를 보관함에 넣어 줘
보낸 편지를 보관함에 넣어 줘
점심 약속을 열한 시로 잡아 줘
점심 약속을 한 시로 잡아 줘"""


def _prompts(split, script):
    for index, text in enumerate(script.splitlines()):
        modes = ("silent", "voiced") if split != "train" else ("silent",)
        for mode in reversed(modes) if index % 2 else modes:
            yield dict(id=f"{split}-{index + 1:03d}-{mode}", text=text, mode=mode, split=split)


PLAN = [*_prompts("pilot", _PILOT), *_prompts("train", _TRAIN), *_prompts("test", _TEST)]


def cer(reference: str, prediction: str) -> float:
    """Levenshtein distance per NFC reference character, including spaces."""
    a, b = (unicodedata.normalize("NFC", s).strip().rstrip(".") for s in (reference, prediction))
    if not a:
        raise ValueError("비어 있는 정답으로는 문자 오류율을 계산할 수 없어요.")
    prev = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (left != right)))
        prev = row
    return prev[-1] / len(a)


def finalize(frames: list[tuple[float, np.ndarray | None]], end_time: float) -> tuple[np.ndarray, dict]:
    """Validate timestamped RGB mouth crops. Missing detections are represented by None."""
    if not frames:
        raise ValueError("녹화된 화면이 없어요. 카메라를 확인해 주세요.")
    times = np.array([t for t, _ in frames], dtype=float)
    if (not np.isfinite(times).all() or not np.isfinite(end_time)
            or np.any(np.diff(times) <= 0) or end_time < times[-1]):
        raise ValueError("촬영 시간이 올바르지 않아요. 다시 녹화해 주세요.")
    times -= times[0]
    duration = float(end_time - frames[0][0])
    if duration < 1:
        raise ValueError("녹화가 너무 짧아요. 일 초 이상 말해 주세요.")
    if duration > 10:
        raise ValueError("녹화가 너무 길어요. 십 초 안에 마쳐 주세요.")
    valid = np.array([crop is not None for _, crop in frames])
    ratio = float(valid.mean())
    if ratio < 0.85:
        raise ValueError("입술을 자주 놓쳤어요. 정면을 보고 다시 녹화해 주세요.")
    tracked = times[valid]
    gap = float(np.diff(tracked, prepend=0, append=duration).max())
    if gap > 0.2 + 1e-8:
        raise ValueError("촬영이 중간에 끊겼어요. 얼굴 위치와 카메라를 확인해 주세요.")
    if len(tracked) / duration < 12:
        raise ValueError("초당 화면 수가 부족해요. 다른 작업을 줄이고 다시 녹화해 주세요.")

    crops = [crop for _, crop in frames if crop is not None]
    if any(crop.shape != (96, 96, 3) or crop.dtype != np.uint8 for crop in crops):
        raise ValueError("입술 영상의 크기나 색상 형식이 올바르지 않아요.")
    # Use the nearest tracked frame at each 30 Hz instant, including short tracking gaps.
    target = np.arange(round(duration * 30)) / 30
    index = np.searchsorted((tracked[1:] + tracked[:-1]) / 2, target)
    clip = np.stack([crops[i] for i in index])
    # Compare the central mouth every 0.1 s, smoothing noise with 4×4 local means.
    central = clip[::3, 24:72, 16:80]
    coarse = central.reshape(len(central), 12, 4, 16, 4, 3).mean(axis=(2, 4, 5))
    changes = np.abs(np.diff(coarse, axis=0)).mean(axis=(1, 2))
    motion = float(np.percentile(changes, 90))
    if motion < 1.0:
        raise ValueError("입 주변 움직임이 거의 없어요. 문장을 다시 말해 주세요.")
    return clip, dict(duration_s=duration, source_fps=len(frames) / duration,
                      tracking_ratio=ratio, max_gap_s=gap, motion=motion,
                      source_frames=len(frames), frames=len(clip), fps=30)
