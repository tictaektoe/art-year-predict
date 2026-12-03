# 미술 작품 제작 연도 예측 서비스

영국 Tate 미술관 소장품 데이터로, 작가·매체·크기·소장 연도로부터 작품의 제작 연도를 예측하는 회귀 모델과 CLI 프로그램입니다.

## 구성
- `model.py` : 모델 생성 코드 (전처리, 알고리즘 비교, 튜닝, joblib 저장)
- `app.py` : 모델을 불러와 사용하는 응용 SW (기능 3개)
- `artwork.csv` : Tate 소장품 데이터 (TidyTuesday 2021-01-12, https://github.com/rfordatascience/tidytuesday)

## 실행
```
pip install pandas scikit-learn joblib matplotlib
python model.py   # 모델 학습 및 artwork_model.joblib 저장 (설치한 scikit-learn 버전에 맞게 다시 만들어 줍니다)
python app.py     # 서비스 실행
```

## 기능
1. 제작 연도 예측 (+ 미술사 시기 안내)
2. 매체별 예측 연도 비교
3. 표기 연도 검증

## 성능
테스트셋 R2 약 0.93 (metrics.json 참고). 학습에 없는 작가는 정확도가 크게 낮아집니다.
