# HD현대 AI Challenge | 선박 접안 대기시간 예측

선박이 정박지에 도착한 시점(ATA)부터 접안할 때까지의 대기시간 `CI_HOUR`를 예측하는 회귀 실험입니다. 공식 수정본의 학습 데이터 391,939행과 추론 데이터 220,491행을 사용했습니다. [DACON 대회 소개](https://dacon.io/competitions/official/236158/overview/description) · [공식 데이터](https://dacon.io/competitions/official/236158/data)

- [DACON형 모델링 노트북](notebooks/modeling.ipynb)
- [실험 결과와 EDA](reports/README.md)
- [파생변수 정의, 설계 가설과 검증 방법](docs/FEATURE_ENGINEERING.md)
- [EDA 코드](ship_wait/eda.py) · [LightGBM 기준선과 중요도](ship_wait/baseline.py) · [세 AutoML 구현](ship_wait/automl.py)

## 검증 기준

도착 시각(UTC) 순으로 약 70%를 모델 학습, 15%를 튜닝, 마지막 15%를 최종 평가에 사용합니다. ATA가 같은 행은 같은 기간에 배정합니다. 다음 기간이 시작될 때까지 대기시간이 확정되지 않은 행은 앞 기간의 학습 또는 튜닝 레이블에서 제외합니다. 세 AutoML은 동일한 파생변수와 튜닝 기간을 사용합니다. 공통 평가는 예측의 하한을 0시간으로 맞춘 뒤 MAE를 계산합니다. [데이터 분할과 행 수](reports/splits.csv) · [공식 평가 규칙](https://dacon.io/competitions/official/236158/overview/rules)

## 실행

1. [DACON 데이터 탭](https://dacon.io/competitions/official/236158/data)에서 `open(수정).zip`을 받아 `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`를 준비합니다.
2. Python 3.10에서 다음 명령을 실행합니다. 예시는 PowerShell과 `uv`를 사용합니다. `--data-dir`로 다른 데이터 경로를 지정할 수 있습니다.

```powershell
uv venv --python 3.10 .venv-baseline
uv pip install --python .venv-baseline/Scripts/python.exe -r requirements/baseline.txt
& ./.venv-baseline/Scripts/python.exe -m ship_wait eda --output runs/eda
& ./.venv-baseline/Scripts/python.exe -m ship_wait baseline --output runs/baseline --predict-test
```

### 모델별 학습

[Ridge, Random Forest, LightGBM, XGBoost, CatBoost를 순서대로 실행하는 노트북](notebooks/modeling.ipynb)에서 설정과 실제 점수를 볼 수 있습니다. 각 모델에 공통 피처 37개를 제공하고, 튜닝 MAE 상위 두 모델을 앙상블 후보로 추가합니다. 튜닝 MAE가 가장 낮은 후보로 제출 파일을 생성합니다. [모델별 결과](reports/README.md#직접-학습한-모델-비교)

```powershell
uv venv --python 3.10 .venv-modeling
uv pip install --python .venv-modeling/Scripts/python.exe -r requirements/modeling.txt
& ./.venv-modeling/Scripts/python.exe -m ship_wait modeling --output runs/modeling --predict-test
```

`--models lightgbm xgboost catboost`처럼 학습할 모델을 지정할 수 있습니다. 노트북에서는 모델별 셀을 실행한 뒤 점수 비교 셀에서 실행한 후보를 평가합니다.

### AutoML

AutoML은 의존성이 서로 달라 프레임워크별 환경에서 실행합니다.

```powershell
foreach ($engine in @('mljar', 'autogluon', 'pycaret')) {
    $environment = ".venv-$engine"
    $interpreter = "./$environment/Scripts/python.exe"
    uv venv --python 3.10 $environment
    uv pip install --python $interpreter -r "requirements/$engine.txt"
    & $interpreter -m ship_wait $engine --output "runs/$engine" --time-budget 240 --predict-test
}
```

실행마다 새 `--output` 경로를 지정합니다. `--predict-test`를 지정하면 샘플 제출 순서에 맞춘 `submission.csv`도 로컬에서 생성합니다. 공개 결과에는 집계표와 그래프를 사용하며 원본 데이터와 행별 예측은 로컬에 저장합니다.

```powershell
& ./.venv-baseline/Scripts/python.exe -m unittest discover -s tests
```
