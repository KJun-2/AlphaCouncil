# AlphaCouncil

**미국 주식 한 종목을 입력해 판단의 근거와 반론, 다시 확인할 신호를 추적하는 로컬 리서치 도구**다. 한국 주식은 미국 버전의 검증이 끝난 뒤 확장한다.

**[기획서 읽기](PRD-AlphaCouncil.md)**　·　**[가상 종목 보고서 보기](examples/report.md)**　·　**[검증 진행 상황](docs/backlog.md)**

| 알고 싶은 것 | 문서와 파일 |
| --- | --- |
| 왜 이 제품을 만들고 어디까지 출시할까 | [제품 기획서](PRD-AlphaCouncil.md) |
| 모델이 근거 없는 수치를 만들거나 응답에 실패하면 어떻게 할까 | [구현 설계와 판정 규칙](docs/system.md) |
| 시세·공시·뉴스를 어떤 기준으로 수집하고 계산할까 | [미국 데이터 명세와 원문 링크](docs/data.md) |
| 오늘 무엇부터 만들고 언제 완료로 볼까 | [개발 이슈 9개와 출시 검사 13개](docs/backlog.md) |
| 입력에서 결과까지 어떤 값이 전달될까 | [합성 입력](examples/input.json) → [최종 상태](examples/state.json) → [보고서](examples/report.md) |
| 어떤 계약과 프롬프트를 쓰게 될까 | [Pydantic 정의](src/alphacouncil/contracts.py) · [JSON Schema](examples/agent-state.schema.json) · [공통 지침](prompts/common.md) · [설정 초안](.env.example) |

## 지금 실행하기

Windows PowerShell에서 이 파일이 있는 폴더를 연다. Python 3.13과 [uv](https://docs.astral.sh/uv/)로 검증했다. WSL에서는 환경 변수 설정을 생략해 기본 `.venv`를 사용한다. 두 환경의 가상환경을 공유하지 않는다. 첫 패키지 설치에는 네트워크가 필요할 수 있다. 설치 후 예제는 API 키와 Ollama 없이 실행된다.

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-win"
uv sync --frozen --python 3.13
uv run --frozen python demo.py
uv run --frozen python -m unittest discover -s tests -v
```

실행하면 고유한 실행 ID와 `COMPLETED HOLD`, 결과 경로가 출력된다. `runs/<실행 ID>/report.md`에서 보고서를 열고 `state.json`에서 같은 값의 출처를 확인한다. 기본 결과는 준비한 가상 응답이다.

### 실패를 직접 확인하기

```powershell
uv run --frozen python demo.py --case invalid
uv run --frozen python demo.py --case missing
uv run --frozen python demo.py --case risk-fail
uv run --frozen python demo.py --rounds 1
uv run --frozen python demo.py --history
```

| 실행 사례 | 기대 출력 | 확인할 차이 |
| --- | --- | --- |
| 기본값 `ok` | `COMPLETED HOLD` | 독립 의견 4개, 찬반 발언 4개, 손실 시나리오 3개 |
| `invalid` | `DEGRADED HOLD` | 기술 분석 응답이 세 번 깨져 해당 의견만 제외 |
| `missing` | `INSUFFICIENT_EVIDENCE NO_VERDICT` | 전년 매출이 없어 분석과 토론을 시작하지 않음 |
| `risk-fail` | `INSUFFICIENT_EVIDENCE NO_VERDICT` | 토론을 마쳐도 위험 평가 실패 시 판정을 내리지 않음 |
| `--rounds 1` | `COMPLETED HOLD` | Bull과 Bear 발언이 각각 한 번으로 종료 |

`uv run --frozen python demo.py --show 실행ID`에서 마지막 인수를 이력에 표시된 실제 ID로 바꾸면 과거 보고서와 저장된 상태를 대조해 출력한다. 이력은 `runs/audit.db`에, 진행 중 체크포인트는 `runs/checkpoints.db`에 기록한다.

## 로컬 모델 시험

Windows에서 Ollama가 실행 중이면 아래 명령으로 가상 종목 DEMO에 실제 모델을 호출한다. 시장 API 키는 필요 없다. `demo.py`와 Vercel 웹 데모는 고정 응답을 사용한다.

```powershell
ollama pull qwen2.5:7b
uv run --frozen python tools/benchmark_local.py --model-profile fast
ollama pull qwen3:8b
ollama pull qwen2.5:14b
uv run --frozen python tools/benchmark_local.py --model-profile balanced
```

| 프로필 | 독립 분석 및 토론 | 최종 검토 | 라운드 | 정상 / 최대 호출 | 요청 제한 |
| --- | --- | --- | --- | --- | --- |
| fast | qwen2.5:7b | 같은 모델 | 1 | 7 / 14 | 120초 |
| balanced | qwen3:8b | qwen2.5:14b | 2 | 9 / 27 | 180초 |
| deep | qwen3:8b | gpt-oss:20b | 2 | 9 / 27 | 300초 |

- [프로필](configs)에서 컨텍스트 기본값을 8192로 정했다. Qwen3는 추론 모드를 끄고 GPT-OSS는 low로 요청한다. deep에는 `ollama pull gpt-oss:20b`가 별도로 필요하다.
- `--single-model qwen3:8b` 등으로 한 모델을 모든 역할에 적용해 비교한다. 동일한 프로필을 지정해야 호출 수와 제한이 같다. 결과는 `runs/benchmarks/`의 JSON과 Markdown에 남는다. 메모리 감소량은 전체 시스템의 가용량 변화다. 개별 모델의 최대 사용량과 다를 수 있다.
- 로컬 프로필은 한 번에 하나씩 실행한다. 처음 적재할 때 모델 파일 크기에 기본 2048MiB 여유를 더해 검사한다. 실제 필요량은 컨텍스트와 실행 환경에 따라 달라진다. 이번 실행에서 적재한 모델만 전환 및 종료 시 해제한다. 다른 모델이 실행 중이면 `OTHER_MODEL_ACTIVE`로 중단한다. `ollama ps`에서 확인한다.
- 모델을 지정하지 않은 기존 분석 명령은 호환 API와 기존 모델 선택 규칙을 유지한다. 역할별 `roles.toml` 설정, 환경 변수 `ALPHACOUNCIL_MODEL`, 기본 모델 `qwen2.5:14b` 순으로 적용한다. `--model-profile`을 지정하면 해당 프로필이 모델과 출력 상한을 결정한다.

## 미국 종목 분석

Alpaca 자격 증명과 SEC 연락처를 현재 프로세스의 환경 변수로 설정한다. [설정 예시](.env.example)를 참고한다. .env 파일을 자동으로 읽지 않는다.

```powershell
$env:ALPHACOUNCIL_OBSERVATIONS = "data/raw/NVDA-observations.json"
uv run --frozen python -m src.alphacouncil.cli analyze NVDA --as-of 2026-11-27 --model-profile fast
uv run --frozen python -m src.alphacouncil.cli history --ticker NVDA
uv run --frozen python -m src.alphacouncil.cli replay 실행ID --verify
```

실제 기록이 있으면 위 경로를 해당 파일로 바꾼다. 기록이 없으면 첫 줄을 생략한다. 기준 시각 이전 공개 여부를 입증할 수 없는 시세와 공시는 제외한다. 일반적인 사후 조회만으로는 필수 근거가 부족해 **판정 보류**가 될 수 있다. [관측 파일과 검증 규칙](docs/data.md#observations)을 먼저 확인한다. 거래 달력은 2025~2029년 미국 주식 정규장 범위다.

재생 검증은 저장된 계산 입력으로 지표를 다시 계산하고 당시 상태와 보고서를 대조한다. 계산 입력이 없는 과거 실데이터 이력은 `VERIFICATION_UNAVAILABLE`을 표시한다. `show`로 기존 결과를 읽을 수 있다. 합성 예제는 저장된 상태와 보고서만 대조한다.

실계정 독립 대조, 다중 역할 비교 시험과 실사용 품질 평가는 [출시 검사표](docs/backlog.md)에 남아 있다. 자동 주문 기능은 없다.
