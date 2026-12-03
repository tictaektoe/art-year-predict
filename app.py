"""미술 작품 제작 연도 예측 서비스 (응용 SW, CLI).

model.py 로 만든 artwork_model.joblib 을 불러와서 사용한다.
실행: python app.py
"""
import json
import warnings

import joblib
import pandas as pd

warnings.filterwarnings("ignore")

MODEL_PATH = "artwork_model.joblib"
ARTISTS_PATH = "artists.json"
MEDIUM_GROUPS = ["유화", "아크릴", "수채", "구아슈", "드로잉", "판화", "사진", "조각", "영상", "기타"]


def load_resources():
    model = joblib.load(MODEL_PATH)
    with open(ARTISTS_PATH, encoding="utf-8") as f:
        artists = json.load(f)
    return model, artists


def ask_int(prompt, low, high):
    while True:
        try:
            value = int(input(prompt).strip())
        except ValueError:
            print("  정수로 입력해 주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low} ~ {high} 사이의 값을 입력해 주세요.")


def ask_float(prompt, low, high):
    while True:
        try:
            value = float(input(prompt).strip())
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low} ~ {high} 사이의 값을 입력해 주세요.")


def ask_artist(artists):
    """작가 이름 일부(영문)를 검색해서 목록에서 고른다. 목록에 없으면 처음 보는 작가로 처리."""
    while True:
        keyword = input("작가 이름 검색(영문, 예: warhol): ").strip().lower()
        if not keyword:
            continue
        found = [a for a in artists if keyword in a.lower()][:10]
        if not found:
            ans = input("  검색 결과가 없습니다. 입력한 이름 그대로 사용할까요? (y/n): ").strip().lower()
            if ans == "y":
                print("  ※ 학습에 없는 작가라 예측 정확도가 크게 떨어집니다.")
                return keyword
            continue
        for i, name in enumerate(found, 1):
            print(f"  {i}) {name}")
        num = ask_int("  번호 선택(0=다시 검색): ", 0, len(found))
        if num:
            return found[num - 1]


def ask_medium():
    for i, name in enumerate(MEDIUM_GROUPS, 1):
        print(f"  {i}) {name}")
    return MEDIUM_GROUPS[ask_int("매체 번호: ", 1, len(MEDIUM_GROUPS)) - 1]


def ask_artwork(artists, with_medium=True):
    artist = ask_artist(artists)
    medium = ask_medium() if with_medium else None
    width = ask_float("가로(cm, 1 ~ 1000): ", 1, 1000)
    height = ask_float("세로(cm, 1 ~ 1000): ", 1, 1000)
    acq = ask_int("미술관 소장 연도(1800 ~ 2012): ", 1800, 2012)
    return artist, medium, width, height, acq


def predict_year(model, artist, medium, width, height, acq):
    row = pd.DataFrame(
        [{"artist": artist, "medium_group": medium, "width_cm": width, "height_cm": height, "acquisitionYear": acq}]
    )
    year = float(model.predict(row)[0])
    return min(year, acq)  # 작품은 소장되기 전에 만들어졌으므로 소장 연도를 넘을 수 없다


def era_name(year):
    if year < 1800:
        return "18세기 이전 (바로크·로코코)"
    if year < 1860:
        return "19세기 전반 (신고전주의·낭만주의)"
    if year < 1900:
        return "19세기 후반 (사실주의·인상주의·후기인상주의)"
    if year < 1945:
        return "20세기 전반 (모더니즘: 입체주의·초현실주의 등)"
    if year < 1970:
        return "전후 (추상표현주의·팝아트·미니멀리즘)"
    return "동시대 미술 (개념미술·설치·영상 등)"


# ---------------------------------------------------------------- 기능 1
def feature_predict(model, artists):
    """기능 1: 작품 정보를 입력하면 제작 연도를 예측하고 미술사 시기를 알려준다."""
    print("\n[1] 제작 연도 예측")
    artist, medium, width, height, acq = ask_artwork(artists)
    year = predict_year(model, artist, medium, width, height, acq)
    err = 8 if artist in artists else 35  # 평균 오차: 학습에 있는 작가 약 8년, 처음 보는 작가 약 35년
    print(f"\n=> 예측 제작 연도: {year:.0f}년경 (오차 약 ±{err}년)")
    print(f"   시기: {era_name(year)}")


# ---------------------------------------------------------------- 기능 2
def feature_compare_medium(model, artists):
    """기능 2: 작가·크기·소장 연도는 그대로 두고 매체만 바꿨을 때 예측 제작 연도를 비교한다."""
    print("\n[2] 매체별 예측 연도 비교")
    artist, _, width, height, acq = ask_artwork(artists, with_medium=False)
    print(f"\n  {artist} / {width:g}x{height:g}cm / 소장 {acq}년")
    print("  매체     예측 제작 연도")
    for medium in MEDIUM_GROUPS:
        year = predict_year(model, artist, medium, width, height, acq)
        print(f"  {medium:<6} {year:>8.0f}년경")
    print("\n=> 같은 작가라도 매체에 따라 작업 시기가 달라지는 경향을 볼 수 있습니다.")


# ---------------------------------------------------------------- 기능 3
def feature_verify(model, artists):
    """기능 3: 작품에 표기된 제작 연도가 모델의 예측과 얼마나 맞는지 검증한다(연대 감정 보조)."""
    print("\n[3] 표기 연도 검증")
    artist, medium, width, height, acq = ask_artwork(artists)
    claimed = ask_int("작품에 표기된(주장된) 제작 연도: ", 1500, acq)
    year = predict_year(model, artist, medium, width, height, acq)
    diff = claimed - year
    print(f"\n  모델 예측: {year:.0f}년경 / 표기 연도: {claimed}년 (차이 {diff:+.0f}년)")
    if abs(diff) <= 15:
        verdict = "일치 (평균 오차 8년의 약 2배 이내)"
    elif abs(diff) <= 40:
        verdict = "다소 차이 (작가의 초기작·후기작이거나 정보가 달랐을 수 있어 추가 확인 권장)"
    else:
        verdict = "큰 차이 (입력 정보나 표기 연도를 다시 확인해 보세요)"
    print(f"=> 판단: {verdict}")


def main():
    model, artists = load_resources()
    print("=== 미술 작품 제작 연도 예측 서비스 (Tate 소장품 기반) ===")
    while True:
        print("\n1) 제작 연도 예측   2) 매체별 연도 비교   3) 표기 연도 검증   0) 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "1":
            feature_predict(model, artists)
        elif choice == "2":
            feature_compare_medium(model, artists)
        elif choice == "3":
            feature_verify(model, artists)
        elif choice == "0":
            print("종료합니다.")
            break
        else:
            print("  잘못된 입력입니다.")


if __name__ == "__main__":
    main()
