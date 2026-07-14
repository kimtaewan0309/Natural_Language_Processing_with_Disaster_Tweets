# Natural Language Processing with Disaster Tweets

Kaggle의 [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) 데이터를 사용해 트윗이 실제 재난을 언급하는지 분류하는 이진 분류 프로젝트입니다. 전통적인 머신러닝 모델과 딥러닝 모델을 비교하고, 가장 좋은 모델로 Kaggle 제출 파일을 생성합니다.

## 프로젝트 개요

- 입력: 트윗 본문(`text`)
- 출력: 실제 재난 관련 트윗이면 `1`, 아니면 `0`
- 평가 지표: F1-score
- 노트북 출력 기준 학습/검증 데이터: 6,090건 / 1,523건

## 모델 및 실험

1. **Logistic Regression**
   - TF-IDF 최대 10,000개 특성
   - unigram + bigram
   - 영어 불용어 제거
2. **Linear SVM**
   - 동일한 TF-IDF 특성 사용
3. **Bidirectional LSTM**
   - 최대 어휘 20,000개, 문장 길이 60
   - 128차원 임베딩과 64-unit 양방향 LSTM
   - Early Stopping 적용
   - 임계값 0.3~0.7을 비교해 최적 F1 임계값 선택

## 결과

| 모델 | Validation F1-score |
|---|---:|
| TF-IDF + Logistic Regression | 0.7664 |
| TF-IDF + Linear SVM | **0.7765** |
| Bidirectional LSTM (threshold 0.5) | 0.7714 |

검증 데이터에서는 Linear SVM이 가장 높은 F1-score를 기록했습니다. 해당 모델로 생성한 제출 파일의 Kaggle Public Score는 **0.78087**입니다.

![Kaggle submission result](./화면%20캡처%202026-06-05%20180716.png)

## 파일 구성

```text
.
├── Natural_Language_Processing_with_Disaster_Tweets.ipynb  # 전체 분석 및 모델링
├── 화면 캡처 2026-06-05 180716.png                           # Kaggle 제출 결과
└── README.md
```

## 실행 방법

1. Kaggle 대회 페이지에서 `train.csv`와 `test.csv`를 내려받습니다.
2. Google Colab의 `/content/` 경로에 두 파일을 업로드합니다.
3. 노트북을 위에서부터 순서대로 실행합니다.

로컬 환경에서 실행하려면 데이터 경로를 실제 CSV 위치에 맞게 변경해야 합니다.

> **재실행 시 참고:** 현재 제출본에는 기존 실행 결과가 저장되어 있지만, 데이터 로드 셀이 중복되어 있고 `X_train`, `X_val`, `y_train`, `y_val`을 만드는 학습/검증 분할 코드가 저장된 셀에서 누락되어 있습니다. 모델 학습 전에 `train_test_split`으로 `train["text"]`와 `train["target"]`을 6,090건/1,523건으로 분할해야 합니다.

### 주요 라이브러리

```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
```

실행이 끝나면 다음 제출 파일이 생성됩니다.

- `submission_disaster_lstm_best_threshold.csv`
- `submission_disaster_svm.csv`

## 분석 내용

- 분류 리포트와 혼동 행렬을 통한 모델 성능 비교
- False Positive / False Negative 사례 확인
- LSTM 분류 임계값별 F1, FP, FN 비교
- 최종 모델 선정 및 Kaggle 제출 파일 생성
