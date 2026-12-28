# AlphaCouncil · Handoff Guide (WSL → Windows)

이 문서는 WSL에서 진행한 AlphaCouncil 미국 MVP 및 Vercel 웹 데모 구현 상태를 정리해, Windows 환경의 새 세션에서 즉시 작업을 이어갈 수 있도록 만든 인수인계 문서입니다.

- **GitHub 저장소**: https://github.com/KJun-2/AlphaCouncil (`main` 브랜치)
- **검증된 테스트**: **163/163 통과** (100% 오프라인, `unittest`)
- **로컬 시크릿/DB 복사 필요 여부**: 없음 (`.env`, `runs/`, `*.db`, `data/` 등 로컬 전용 파일은 아직 생성되지 않았으며, `.env.example`만 존재)

---

## 1. 현재 구현 완료 범위

### 미국 MVP (`S0` + `AC-01` ~ `AC-09`)
| 이슈 | 구현 파일 | 테스트 |
| --- | --- | --- |
| `S0` 계약·지표·예제 | `src/alphacouncil/contracts.py`, `metrics.py`, `fixture.py`, `demo.py` | `tests/test_contracts.py`, `test_metrics.py`, `test_pipeline.py` (28건) |
| `AC-01` 세션·달력 | `src/alphacouncil/session.py` (`America/New_York` DST·조기 폐장·공개 시각 경계) | `tests/test_session.py` (15건) |
| `AC-02` Ollama 프로브 | `tools/probe_ollama.py` (로컬 전용 가드·3종 스키마 지연/실패율 측정) | `tests/test_probe_ollama.py` (11건) |
| `AC-03` 일봉·분할 | `src/alphacouncil/providers/prices.py`, `actions.py` | `tests/test_prices.py` (18건) |
| `AC-04` SEC 연간 공시 | `src/alphacouncil/providers/sec.py` (10-K/10-K/A 시점·분할 정합성) | `tests/test_sec.py` (13건) |
| `AC-05` 뉴스·스냅샷 | `src/alphacouncil/providers/news.py`, `snapshot.py` (`verify_snapshot_recalculation` 포함) | `tests/test_snapshot.py` (14건) |
| `AC-06` 모델·역할 | `roles.toml`, `src/alphacouncil/roles.py`, `models/provider.py`, `models/ollama.py` | `tests/test_models.py` (15건) |
| `AC-07` 토론·위험 그래프 | `src/alphacouncil/pipeline.py` (`build_mvp_graph` — Bull/Bear 분리 노드·호출 예산·판정 보류) | `tests/test_debate_risk.py` (14건) |
| `AC-08` 보고서·감사·CLI | `src/alphacouncil/report.py`, `audit.py`, `cli.py` (`analyze`/`history`/`show`/`replay`/`resume`/`review`) | `tests/test_report.py`, `test_audit.py`, `test_cli.py` (24건) |
| `AC-09` 인수·평가 | `tests/acceptance/test_acceptance.py` (`T07`, `T08`, `T10`, `T11`, `T12`), `eval/blind_compare.py`, `eval/rubric.md` | `tests/acceptance/test_acceptance.py` (6건) |

### Vercel 웹 데모 (`api/` + `public/`)
- 단일 Python 엔트리포인트: `api/index.py` (`pyproject.toml`의 `[tool.vercel] entrypoint = "api.index:handler"`)
- 라우트: `GET /` (`public/index.html`), `GET /api/health`, `GET/POST /api/analyze`
- 설정: `vercel.json`, `requirements.txt`
- 테스트: `tests/test_web_api.py` (5건)

---

## 2. Windows에서 새 환경 세팅하기 (PowerShell)

1. 저장소 클론 및 이동:
   ```powershell
   git clone https://github.com/KJun-2/AlphaCouncil.git
   cd AlphaCouncil
   ```
2. Python 3.13 + 의존성 설치 (`tzdata`, `httpx` 포함됨):
   ```powershell
   uv sync --frozen --python 3.13
   ```
3. 전체 오프라인 테스트 확인 (163건):
   ```powershell
   uv run --frozen python -m unittest discover -s tests -v
   ```
4. 오프라인 예제 실행:
   ```powershell
   uv run --frozen python demo.py
   uv run --frozen python -m src.alphacouncil.cli --help
   ```

---

## 3. 남은 작업 (다음 세션에서 이어갈 일)

1. **Vercel 배포 최종 확인**
   - `main` 최신 커밋이 Vercel에서 정상 빌드(`api.index:handler`)되고 `https://<프로젝트>.vercel.app`에서 웹 UI 및 `/api/health`, `/api/analyze`가 응답하는지 확인.
2. **`T09` · 로컬 Ollama 실측**
   - Windows에 Ollama 설치 및 모델 pull 후 실행:
     ```powershell
     uv run --frozen python tools/probe_ollama.py --model <설치한_모델명> --json-out runs/probe.json
     ```
3. **`T13` · 실데이터 `NVDA` 최초 실행**
   - `.env.example`을 `.env`로 복사해 `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, `SEC_USER_AGENT`, `MODEL_ANALYST` 입력 후 실행:
     ```powershell
     uv run --frozen python -m src.alphacouncil.cli analyze NVDA --as-of 2026-11-27 --profile us-local
     uv run --frozen python -m src.alphacouncil.cli history --ticker NVDA
     uv run --frozen python -m src.alphacouncil.cli replay <run_id> --verify
     ```
4. **다중 에이전트 가림 비교 (`eval/rubric.md`)**
   - 10개 스냅샷으로 단일 호출 vs 다중 에이전트 비교 후 `eval/blind_compare.py score`로 채점.
5. **(선택) 풀 클라우드 전환 또는 한국 시장 확장**
   - Vercel 실데이터 운영이 필요하면 Ollama → Vercel AI Gateway, SQLite → Neon Postgres로 확장.
   - 미국 MVP(`T01~T13`) 통과 후 `MarketProvider` 분리하여 KRX/OpenDART 한국 시장 확장.
