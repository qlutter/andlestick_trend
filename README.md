# Candlestick Trend V1

이 버전은 **루트에 `main.py`를 두는 단순 구조**입니다.

## 폴더 구조

```text
.
├─ .github/
│  └─ workflows/
│     └─ daily_candlestick_trend.yml
├─ .gitignore
├─ README.md
├─ main.py
├─ requirements.txt
└─ ticker.txt
```

중요한 점 하나만 있습니다.

- `main.py`, `requirements.txt`, `ticker.txt`는 루트에 두면 됩니다.
- **GitHub Actions의 workflow yml은 반드시 `.github/workflows/` 아래**에 있어야 합니다.

## ticker.txt 형식

```text
MSFT
NVDA
AMZN
META
TSLA
```

- 한 줄에 티커 하나
- 빈 줄 무시
- `#`로 시작하는 줄은 주석 처리

## 로컬 실행

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --ticker-file ticker.txt --output-dir results
```

## GitHub Actions 실행

1. 저장소 루트에 이 구조 그대로 업로드
2. `ticker.txt` 수정
3. GitHub의 **Actions** 탭에서 `Daily Candlestick Trend V1` 실행

## 결과 파일

실행 후 `results/` 폴더가 자동 생성되고 아래 파일들이 저장됩니다.

- `summary_latest.csv`
- `top_uptrend.csv`
- `top_downtrend.csv`
- `reversal_watch.csv`
- `failed_tickers.csv`
- `daily_report.md`
- `run_info.json`

## .gitignore는 왜 있나

`.gitignore`는 실행 결과물(`results/`)이나 가상환경 파일을 Git에 올리지 않게 하려는 용도입니다.
없어도 실행은 되지만, 보통은 넣는 편이 깔끔합니다.
