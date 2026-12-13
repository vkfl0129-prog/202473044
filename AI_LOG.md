# AI 사용 기록과 성찰

## 사용 기록

- 도구: GitHub Copilot 기반 AI

- 프롬프트:
기말_학번/
├── raw/따릉이_A.csv        받은 원본(자기 그룹 파일). 고치지 않는다. 제출하지 않는다
├── clean.py                원본을 읽어 고친 데이터를 data/clean.csv로 저장
├── data/clean.csv
├── train.py                기준선과 모델 두 개 이상을 비교, 결과를 results/에 저장
├── results/train_log.txt   train.py가 화면에 낸 내용 전부
├── results/wrong_examples.csv  테스트에서 틀린 사례
├── results/model.joblib    train.py가 저장한 모델. 앱이 읽는다
├── app.py                  Streamlit 화면
├── check.py                제출 전 점검 (표 14.2)
├── README.md               목차는 표 14.3
├── AI_LOG.md               AI 사용 기록과 성찰
├── check_final.txt         python check.py check_final.txt 의 결과
├── app.png                 앱 화면 캡처 (앱이 안 열릴 때 채점용)
└── requirements.txt
“코드는 AI 도구에 시켜 만들어도 된다. 12장의 명세 네 칸(입력·출력·하면 안 되는 일·실패 시 동작)으로 시키고, 받은 코드를 직접 실행해 확인한다.”

- 도와준 부분: B 그룹 CSV의 구조와 이상값을 확인하고, 데이터 정제·모델 비교·Streamlit 앱·제출 전 코드 검사에 도움을 받았다.
- 직접 수정·검증한 부분: AI로 실제 B CSV로 `clean.py`와 `train.py`를 실행했다. 로그에서 입력 618행, 정제 600행, 테스트 122행과 모델 비교 결과를 확인했다. `python check.py check_final.txt`에서 여덟 항목 모두 PASS와 `FAIL 0개`를 확인했다.
- 아직 이해가 부족한 부분: 그룹 단위 훈련·테스트 분할, 전처리 파이프라인이 훈련 데이터에서만 학습되는 이유 등 ai가 없었다면 할 수 없었을 것 같아, 앞으로 성찰과 노력이 필요하다고 생각했다

## 성찰

1. AI가 가장 크게 도와준 곳과 확인 방법: 데이터 정제와 모델 비교 코드를 만드는 것에 도움을 받았다.
2. AI가 틀리거나 위험한 결과를 냈는가: 그러진않았다
3. 다시 한다면: 처음부터 요구사항을 코드·데이터·평가·배포 단계로 나누고, 각 단계에서 실행할 명령과 통과 조건을 함께 요청하겠다.