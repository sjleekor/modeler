# 일일 브리핑 운영 초안

이 디렉터리는 실행 인터페이스와 **비활성** Cronicle 제안입니다. `config.example.json`과 `release.example.json`의 필수 경로·hash는 아직 비어 있으므로 그대로 실행할 수 없습니다. 실제 KR/US 입력과 `stock_reports` 저장소 설정(Private, 협업자 없음)을 확인하기 전에는 production 일정이나 게시를 시작하지 않습니다.

## 고정 release와 경로

검토한 소스 파일만 별도 release 디렉터리에 복사하고 hash를 고정합니다. 가변 `source/` checkout이나 전체 repository를 runtime에 직접 연결하지 않습니다. Release manifest는 세 모델의 entrypoint, bundle manifest, code inventory와 hash를 묶습니다. frozen release에는 `collector` Python package도 포함해야 합니다. `runtime-verified-sj2-20260930.json`은 sj2 **격리 시험 venv**에서 확인한 Python·패키지 버전입니다. 운영 image가 같은 구성이라는 증거는 아닙니다. 운영은 2026-10-06 밤 sj2 OS를 Ubuntu 26.04.1로 올리면서 serving venv를 uv가 관리하는 CPython 3.14.8로 다시 만들었고(패키지 28개 버전은 그대로), runtime manifest를 `runtime-verified-sj2-20261007-py314.json`(sha256 `d37e5022…`)으로 바꿨습니다. production release는 `r20261005-py314`입니다(코드는 `r20261005`와 같고 `runtime.json`만 다릅니다). serving Python은 `ops.json`의 `python_sha256`으로 고정되므로, apt가 시스템 Python을 올려도 바이너리 sha가 바뀌지 않게 venv는 일부러 uv 관리 Python을 씁니다. `model-cards.json`의 최종 SHA-256은 `f45f4326adcdbeb6e2c8799de3c69b3e9c0c37935d1b76a2d90c5f598d09e385`이며, 운영 config의 `model_cards_path`와 `model_cards_sha256`은 이 파일의 고정 release 사본을 가리켜야 합니다. 카드의 `publication.allowed`는 자체 작성 설명문에만 적용됩니다. report의 `publication` 필드는 지우지 않았지만, private 저장소에 본인만 보는 게시는 이 gate와 별개의 경로입니다(아래 `stock_reports` 절).

Serving data root 아래 `prepared/kr`, `prepared/us`에는 읽기 전용 native 산출물, `prepared/selections`에는 D별 불변 selection, `runs/`에는 report·coordinator state, `private-projections/`에는 내부 렌더 결과를 둡니다. `selection_root`는 `prepared_root` 아래에 있어야 합니다. 모델 프로세스는 collector raw 테이블을 바꾸거나 holdout label을 읽지 않습니다. 학습과 일일 추론은 분리합니다.

## Cronicle entrypoint

실제 호출은 운영 config를 고정하고 아래 세 stage를 사용합니다. `--report-date`를 생략하면 KST 현재 날짜가 D입니다. `--fixture-now`는 `synthetic_fixture=true`인 격리 release에서만 허용합니다.

```sh
python -m modeler.serving.daily_wrapper select  --config CONFIG
python -m modeler.serving.daily_wrapper run     --config CONFIG
python -m modeler.serving.daily_wrapper monitor --config CONFIG --attempt 0
```

`select`는 D 09:30에 KR 이전 완료 세션 K와 US U/E/A를 확인하고 native completion·달력·source policy를 고정합니다. 원천 E는 실제 A에서 역으로 추정하지 않습니다. US E/lag 정책이 없으면 US를 unavailable로 닫고 KR은 독립적으로 선택할 수 있습니다. KR 휴장일에는 skip 상태를 남기고 report를 만들지 않습니다. Native 완료 marker, hash, cutoff 증거가 없거나 늦으면 해당 모델을 선택하지 않습니다.

`run`은 D 10:00 이후에 저장된 selection을 확인하고 infer → render → publish 순서로 실행합니다. 세 모델 모두 unavailable이어도 해당 D의 단위를 만들고 입력 실패를 exit code 1로 알립니다. `publisher_enabled=false`이면 내부 report와 비공개 화면(`private_projection_root`)은 만들지만 게시 단계는 `publication_withheld`(이유 `publisher_disabled`)입니다. KIS 개장 관측은 `modeler.serving.opening_prepare`의 별도 불변 artifact를 씁니다. 원천 시각이 확인되지 않은 관측은 장중 확인으로 올리지 않습니다.

`opening_snapshot_root`, `opening_output_root`, `opening_max_age_seconds`가 모두 설정돼 있으면 `run`이 이미 캡처한 `report_date=D/slot-*.json` 중 수신 시각이 D 10:00 이하인 snapshot만 mapper에 전달합니다. subprocess는 인자를 분리해 `shell=False`로 실행하고 timeout은 90초입니다. slot이 없거나 mapper가 실패하면 opening만 `unavailable`로 두고 KR·US 추론은 계속합니다. 예시 config에서는 이 세 값을 비워 둡니다. 실제 캡처·원천 시각·공개 권한 검증이 끝났다는 뜻은 아닙니다.

`monitor --attempt 0`, `1`, `2`, `3`은 각각 10:15, 10:17, 10:22, 10:32 KST 제안입니다. 저장된 D report와 publisher journal을 확인하고, 실패한 게시는 **동기화 단계만** 다시 돕니다. 추론도 렌더도 다시 하지 않습니다. `external_verification_enabled=true`이면 `git ls-remote`로 원격 `main`이 publisher가 push한 커밋을 포함하는지 보고, 포함해야 `verified`입니다. 꺼져 있으면 `remote_pending`으로 남습니다. 자세한 상태는 아래 `stock_reports` 절에 있습니다.

`cronicle-events.disabled.json`의 이벤트는 전부 `enabled=false`이며 `config_path=null`입니다. 실제 Cronicle category·target·plugin·wrapper 경로는 운영 설정에서 별도 확인해야 합니다. 이 파일은 기존 이벤트를 바꾸지 않습니다. `publisher_enabled=false`, `external_verification_enabled=false`인 예시 config도 실제 게시를 허가하지 않습니다. deploy key(쓰기 권한), 저장소 설정(Private, 협업자 없음), checkout이 확인돼야 게시 경로를 열 수 있습니다.

## 격리 검증 범위

최종 모델 설명 카드가 들어간 격리 evidence는 `ops_real_adapter_e2e_20260930_final_cards/evidence.json`입니다. 실제 세 bundle을 **synthetic feature·fixture clock**으로 호출했고 세 모델 결과, 실패 0건, 전체 `partial`을 확인했습니다. `select`, `infer`, `render`가 성공했고 `publish`는 `publication_withheld`였습니다. 당시 공개 projection도 `synthetic_fixture=true`였습니다(그 경로는 지금 없습니다). 이 결과는 실제 최신 거래일 추론, 공개 Pages 게시, Cronicle 활성화 또는 5일 전진 운영의 증거가 아닙니다.

Cronicle API key는 별도 관리자 절차로 교체했습니다. 비밀 없는 독립 검증에서 이전 key 비활성, 새 key 작동·같은 권한, secret 파일 일치와 mode `0600`을 확인했습니다. 검증 때 조회한 일정은 22행이며 변경 요청은 0건입니다. 이전 응답에서 `api_key` 필드가 보였던 21건과 일정 22행은 다른 집계입니다. 이 검증으로 전후 일정 내용 전체가 같다고 주장하지 않습니다.

수정된 US incremental snapshot의 진단용 native feature는 root 독립 검증에서 22개 원천 파일 SHA와 native hash가 맞았습니다. 4,096행 가운데 모델 대상 3,406행을 독립 Pandas 106열 design으로 다시 예측했으며 LightGBM·Ridge 모두 순위가 전부 같았습니다. 최대 예측값 차이는 각각 0과 `1.1102230246251565e-16`입니다. 수정 전 snapshot의 같은 feature key와 53개 값도 같았습니다. 이 검증은 이전 membership 오류가 기존 모델 예측 오류로 이어졌다는 뜻이 아닙니다. 반면 raw와 frozen 입력의 재무 피쳐 11개는 아직 다릅니다. `diagnostic_only=true`, `serving_eligible=false`, 게시 보류를 유지합니다.

## KR prepare 휴장일 CSV

`kr_live_prepare`는 collector 패키지 데이터 `holidays_krx.csv`로 거래일을 계산합니다. frozen release는 `*.py`만 복사하므로 release 트리에서 돌릴 때는 CSV를 `--holidays-csv`로 넘겨야 합니다. CSV를 찾지 못하면 주말만 제외하고 계속하지 않고 멈춥니다. 사용한 달력은 prepare manifest의 `holiday_calendar`에 남습니다. 이 CSV는 2014년부터 2027-12-31까지 있습니다. 2027 행은 KRX 정보데이터시스템의 2027 휴장일 목록(평일 16일)과 같습니다(2026-12-08 확인, 원본은 sj2-server `research_refs/krx_2027_holidays`). 10-07 잠정판은 XKRX와 맞춰 봤다가 05-03(노동절 대체)·07-19(제헌절 대체)를 놓쳤습니다. 2028년 이후 D는 CSV를 갱신하기 전까지 prepare가 멈춥니다. 2027년 안에 갱신하십시오. frozen release의 추론 경로(`adapters`→`kr_serving`·`us_daily`)는 이 CSV를 쓰지 않습니다.

`kr_live_prepare --profile`은 `full`(기본, mart 12개 전부)과 `serving`(모델 피쳐와 품질 컬럼에 필요한 것만)을 고릅니다. `serving`은 vintage mart 둘을 만들지 않고 `feat_fin_scan_daily`를 요청한 컬럼(`fin_log_mcap`)만 담은 projection으로 만들며, 달력도 쓰지 않으므로 CSV 갱신에 막히지 않습니다. 고른 profile은 `_SUCCESS.json`의 `profile`과 `build_profile.json`에 남고, `kr_prepare`가 marker와 디스크의 mart가 맞는지 확인합니다. `full`에서 접수일이 달력 밖인 공시는 `--max-beyond-calendar-rows`(기본 500행)까지는 건수만 `_SUCCESS.json`의 `beyond_calendar`에 남기고 경고합니다. 넘으면 빌드가 멈춥니다.

## report provenance 키

- `bundle_manifest_sha256`, `prepared_manifest_sha256`은 KR·US 모두 pinned **파일**의 SHA-256입니다.
- KR 내부 계산 hash는 별도 키 `bundle_manifest_content_sha256`, `native_prepare_manifest_content_sha256`에 있습니다.

## 최신 격리 검증 증거 (2026-09-30)

synthetic 입력으로 실제 세 bundle을 호출한 `release_nav` E2E입니다. 실제 시장 데이터나 게시 증거가 아닙니다. 전체 `partial`, 실패 0건, `publication_withheld`이며 push는 하지 않았습니다.

- 경로: `/home/whi/tmp/daily_market_briefing_20260929/ops_real_adapter_e2e_20260930_release_nav/` (`opus_independent_verification.json` 101개 항목 통과, 화면 캡처는 `opus_visual_qa/`)
- 종합: `/home/whi/tmp/daily_market_briefing_20260929/root_opus_20260930/opus_final_verification_20260930.json`
- 상세와 남은 일은 `my/milestones/common/20260929_daily_market_briefing/01_implementation/readiness.md`에 있습니다.

## 고정 release 만들기

고정 release는 `python -m modeler.serving.release_build`로 만듭니다. `--source-manifest`(`sha256sum` 형식 검토 목록)에 없거나 hash가 다른 소스는 복사하지 않고 멈춥니다. `--model-cards`, `--runtime-manifest`, `--uv-lock`도 `modeler_root` 아래 파일이어야 하고 같은 목록과 hash가 맞아야 합니다.

출력 경로가 이미 있으면 멈춥니다. 같은 부모의 임시 폴더에서 만든 뒤 rename하고, 끝에 `_release_jobs`로 자체 검증합니다.

`code_sha256`은 release의 절대경로를 포함하므로 만든 뒤에 release를 옮기거나 복사할 수 없습니다.

`--ms-bundle <디렉터리>`를 주면 시장·섹터 bundle(`score_daily build-bundle`의 결과)을 `bundles/market_sector/`로 복사하고 `release.json`의 `market_sector` 블록에 `bundle.json`의 sha256과 채점 코드(`src/modeler/scores/market_sector/score_daily.py`)를 적습니다. bundle은 파일마다 `bundle.json`의 sha256과 맞는지 보고 복사하고, 목록에 없는 파일이 있어도 멈춥니다. 시장마다 계산 달력 파일(`kr/calendar.json`, `us/calendar.json`)이 없거나 형식·지문이 `bundle.json`과 다르면 release 빌드가 멈춥니다. 채점 코드는 release가 어차피 통째로 복사하는 `src/modeler/**`에 들어 있으므로, **검토 목록(`SOURCE_MANIFEST`)에 `modeler/src/modeler/scores/**`의 `.py`가 모두 있어야 합니다**(`bundle.py`·`inputs_pin.py`·`daily_doc.py`·`score_daily.py` 넷이 새 파일입니다). `--ms-bundle`이 없으면 release는 전과 같습니다.

패키지 데이터는 allowlist(`holidays_krx.csv`)만 복사하고 `release.json`의 `data_files`에 경로와 sha를 적습니다. `_release_jobs`는 `data_files`가 있으면 release root 안 상대경로, symlink 아님, 파일 존재, sha256 일치, 경로 중복 없음을 검증합니다. 키가 없는 기존 fixture release는 그대로 통과합니다.

## `stock_reports` 게시 (reports publisher)

Pages 공개 경로는 없앴습니다. `publish` 단계는 private 저장소 `sjleekor/stock_reports`의 `main`에 markdown 단위를 push합니다. 올리는 내용과 범위는 [`02_publish_to_stock_reports.md`](../../../my/milestones/common/20261005_daily_briefing_reports/00_candidate_plan/02_publish_to_stock_reports.md)가 정합니다. 올리는 것은 모델별 상위 N(기본 100)의 순위·코드·이름과 순위용 점수(소수 4자리), KR 품질 사유, 기준일, 신선도, 실패 사유, release·sha256입니다. 전체 순위, 원시 피쳐, 서버 경로, 비밀값은 올리지 않습니다. **이 경로는 저장소를 본인만 본다는 전제입니다.** 협업자를 추가하거나 공개로 바꾸면 올린 내용의 판단이 무효이므로, publisher 설정의 `audience`는 `owner_only`가 아니면 멈춥니다.

### 구성 요소

| 구성 요소 | 위치 | 하는 일 |
|---|---|---|
| 렌더러 | `src/modeler/reporting/markdown.py` (release 안) | report를 단위 폴더(`README.md`·`market-sector.md`·`kr-stocks.md`·`us-stocks.md`·`data-status.md`)로 렌더하고, 인덱스 자동 구간을 다시 쓰고, 트리를 검증합니다. 표준 라이브러리만 쓰고, 템플릿은 `.py` 문자열이라 release `DATA_FILES`를 늘리지 않습니다. **release 검토 목록(`SOURCE_MANIFEST`)에 이 파일을 넣어야 release 빌드가 통과합니다.** |
| 그림 | `src/modeler/reporting/svg.py` (release 안) | 근거 입력(`explain-D.json`)이 있을 때 상위 20 그래프 `assets/*.svg`를 만듭니다(표준 라이브러리만, 같은 입력이면 같은 바이트, 스크립트·이벤트 속성·외부 참조 없음). 렌더러가 근거 입력이 있을 때만 import합니다. **release 검토 목록(`SOURCE_MANIFEST`)에 넣어야 합니다.** |
| 증권 이름 | `src/modeler/reporting/security_names.py` (release 안) | 순위 종목의 이름 입력(`security-names.v1`)을 레이크에서 만듭니다. publisher 로컬 단계가 부릅니다(`publish_reports.py`가 import하므로 **release 검토 목록과 import 따라가기 진입 모듈에 넣어야 합니다**). polars는 함수 안에서 불러(serving venv에 있습니다) 패키지를 가볍게 둡니다. 수동으로는 `python -m modeler.reporting.security_names --envelope … --us-root … --kr-root … --out …` |
| 거시 흐름 | `src/modeler/serving/macro_context_run.py`, `src/modeler/scores/macro_context/*.py`, `src/modeler/reporting/macro.py` (release 안) | 단계의 하위 프로세스, 계산, 렌더입니다. 렌더러는 거시 흐름 입력이 있을 때만 `macro.py`를 import합니다. **release 검토 목록(`SOURCE_MANIFEST`)에 셋 다 넣어야 release 빌드가 통과합니다** |
| 거르기 | `src/modeler/serving/screen.py` (release 안) | `screen` 단계의 하위 프로세스(규칙 `screen-v1`)와 렌더러·explain이 읽는 문서 도우미입니다. **release 검토 목록(`SOURCE_MANIFEST`)에 넣어야 release 빌드가 통과합니다** |
| publisher | `deploy/reports/publish_reports.py` (release 밖, `serving/publisher/`로 복사, sha256 고정) | 로컬 단계와 동기화 단계 |
| 검증기 | `deploy/reports/validate_reports.py` (같은 곳) | 경로 allowlist, front matter, 크기, 상대 링크, 과거 단위 보호, 서버 경로·비밀값, symlink |

coordinator가 publisher를 `PYTHONPATH=<release>/src`로 부르므로 렌더와 검증은 고정된 release 코드가 합니다.

### 두 단계

`publish` 단계는 `publish_reports.py run`을 한 번 부릅니다. 이 안에서 로컬 단계가 먼저 끝나므로 GitHub에 닿지 않는 날에도 단위와 journal이 남습니다.

| 단계 | 하는 일 | 실패하면 |
|---|---|---|
| L1 | `runs/D/report-D.json`의 sha256과 `run-state.json`의 invocation id가 이번 실행의 것인지 확인합니다 | `rejected` |
| L2 | `runs/D/markdown/unit/`에 단위 파일 다섯 개를 렌더합니다. 같은 입력을 다시 돌려 내용이 같으면 파일을 그대로 둡니다(`generated_at` 고정) | `rejected` |
| L3 | 단위 수준 검증(front matter, 1MB, 단위 안 링크, 서버 경로·호스트명·키 모양 문자열) | `rejected`, `markdown/rejected.json` |
| L4 | journal에 "동기화 대기"를 적습니다 | |
| S1 | flock으로 동시 실행을 막습니다 | 바로 종료(`locked`) |
| S2 | checkout을 확인합니다. 깨끗함, branch `main`, remote URL 정확 일치, checkout 자체의 작성자 설정(`user.name`·`user.email`, 전역 설정에 기대지 않음) | 멈춤. journal 그대로 |
| S3 | fetch합니다 | 연결 실패면 `sync_pending`으로 끝. journal 그대로 |
| S4 | 커밋은 했지만 push하지 못한 단위가 있으면 먼저 처리합니다. 원격이 앞서 나갔으면 로컬 커밋을 버리고(`reset --hard origin/main`) 단위를 "동기화 대기"로 되돌려 다시 얹습니다. journal에 없는 로컬 커밋이 있으면 멈춥니다 | `failed` |
| S5 | 밀린 날짜부터 차례로 원격 최신 위에 단위를 얹습니다. 원격에 같은 단위가 있고 `generated_at`·`revision`·정정 줄을 뺀 내용이 같으면 **새 커밋만 만들지 않습니다**(그래도 push 대기 커밋은 계속 처리합니다) | |
| S6 | 인덱스(루트·종류·월 README의 자동 구간)를 다시 만들고, 없는 모델 카드만 만들고, 이번 커밋이 바꾸는 파일을 검증합니다 | `rejected`. 작업 트리를 되돌림 |
| S7 | 파일을 하나씩 지정해 `git add`하고 커밋합니다. 메시지는 `daily-briefing 2026-10-07` | |
| S8 | force 없이 push합니다. non-fast-forward면 S3부터 다시, 최대 3회 | `push_pending`. 로컬 커밋과 journal이 남음 |

monitor의 재시도는 로컬 단계가 이미 끝났다면 `publish_reports.py sync`만 돕니다(끝나지 않았으면 `run`을 다시 돕니다). 그래도 안 되면 밀린 단위는 다음 날 실행이 날짜 순서대로 먼저 올립니다.

### 정정과 과거 단위

- 같은 D를 다시 돌려 내용이 같으면 커밋하지 않습니다(`unchanged`).
- 내용이 다르면 `correction_required`(종료 코드 30)로 멈추고 아무것도 올리지 않습니다. 고치려면 사람이 `sync --correct <단위> --reason <사유>`를 돌립니다. `revision`을 하나 올리고, 요약 맨 위에 정정 줄(사유, 이전 판 커밋)을 넣고, 커밋 메시지는 `daily-briefing 2026-10-07 r2: <사유>`입니다. 이전 판은 git 이력에 남습니다.
- 이미 올린 단위를 바꾸거나 지우는 커밋은 검증기가 거부합니다(`--correct`한 그 단위만 예외). 루트 README의 자동 구간 밖을 고치는 것, `CONVENTIONS.md`·`reference/glossary.md`를 고치는 것, 남의 모델 카드를 만들거나 바꾸는 것도 거부합니다.

```sh
# 이미 올린 2026-10-07 단위를 고칩니다(local 단계로 새 판이 journal에 대기 중이어야 합니다).
python publish_reports.py sync --config runs/2026-10-07/reports-publisher-config.json \
    --correct 2026-10-07 --reason "KR 점수 재계산"
```

### 종료 코드와 상태

| 종료 코드 | 결과 `status` | 뜻 |
|---|---|---|
| 0 | `published` · `unchanged` · `nothing_to_do` · `local_ready` | 원격 `main`에 단위가 있습니다(또는 할 일이 없습니다) |
| 1 | `failed` | checkout·설정·journal 오류. journal은 그대로입니다 |
| 10 | `rejected` | 검증 실패. 단위는 `runs/D/markdown/`에 있고 journal에 사유가 있습니다 |
| 20 | `sync_pending` | fetch가 안 됨(원격에 닿지 않음). 단위와 journal이 남았습니다 |
| 21 | `push_pending` | 커밋은 했지만 push하지 못함. 같은 내용으로 다시 돌리면 같은 커밋을 push합니다 |
| 30 | `correction_required` | 원격에 같은 단위가 다른 내용으로 있음 |
| 75 | `locked` | 다른 publisher 실행이 잠금을 쥐고 있음 |

결과는 stdout에 JSON 한 줄로 나옵니다. coordinator는 종료 코드 0이면 `coordinator-publication.json`의 `status`를 `published`로, 아니면 `publisher_failed`로 적고 `publisher_status`·`publisher_exit_code`·`local_done`을 같이 남깁니다. 성공하면 `reports_commit`(원격 `main`의 커밋)도 적습니다.

### explain 단계

`daily_wrapper run`이 `market_sector` 다음에 `explain_stage`를 부릅니다(단독 실행은 `daily_coordinator explain`). 별도 프로세스 그룹에서 `python -m modeler.serving.explain run`을 돌리고, 이 단계가 어떻게 끝나도 `render`·`publish`는 그대로 이어집니다. 모델·점수·순위·`report-D.json` 바이트는 건드리지 않습니다. 결과는 `run/explain-<D>.json`(`briefing-explain.v1`, 형식은 계획 §5.2.1)이고 `coordinator-explain.json`에 상태(`ok`·`partial`·`failed`·`disabled`·`skipped`)를 적습니다. 파일 안의 `invocation_id`·`report_sha256`이 그날 report와 다르면 표시 쪽이 버립니다. 가격은 시장·섹터 root(`market_sector_*_root`, 없으면 `security_names_*_root`)에서 읽습니다. **release의 검토 목록(`SOURCE_MANIFEST`)에 `modeler/src/modeler/serving/explain.py`가 있어야 release 빌드가 통과합니다.**

### macro_context 단계 (거시 흐름, 표시 전용)

| 일 | 어디서 |
|---|---|
| 거시 흐름 문서를 계산합니다 | `daily_wrapper run`의 `macro_context` 단계(`explain` 다음, `render` 전). 단독 실행은 `daily_coordinator macro-context`. 별도 프로세스 그룹에서 `python -m modeler.serving.macro_context_run run`이 09:30 select가 고정한 시장·섹터 selection 문서(`selection-state.json`의 `market_sector.selection`, `market-sector-selection.v1`, sha256 고정)를 `modeler.scores.macro_context.build_document`에 넘겨 `runs/<D>/macro-<D>.json`(`briefing-macro.v1`)을 씁니다. 모델 report가 없어도(실패 report여도) selection만 있으면 돕니다. `market_sector` 블록이 없거나 상태가 `selected`·`partial`이 아니면 시장·섹터 단계와 같은 사유(`not_in_selection`, 블록의 `reason`, 없으면 `inputs_unavailable`)로, 문서 sha256이 다르면 `selection_changed`로 `failed` 문서를 씁니다. 실패·시간 초과·비정상 종료면 `failure_document`로 `failed` 문서를 쓰고 실행은 계속됩니다. 시작할 때 같은 D의 기존 문서를 `macro-<D>.superseded-<sha12>.json`으로 옮기고, 시작·끝에 run 디렉터리의 이번 D 임시 파일(`.macro-<D>.*`, 시간 초과로 끝낸 하위 프로세스가 남긴 것 포함)을 지웁니다. 지난 보고서 대비로 앞 날짜 d를 다시 계산할 때 미국 행은 `realtime_start < d`만 씁니다(D 자체는 `<= D`). **이 단계는 시장·섹터 selection 블록을 쓰므로, 켜려면 시장·섹터 단계도 켜져 있고(`market_sector_kr_root`·`market_sector_us_root`) release에 그 bundle(`--ms-bundle`)이 있어야 합니다.** 없으면 매일 `not_in_selection` 실패 안내가 실립니다. 상태는 `coordinator-macro-context.json`(`disabled`·`skipped`·`holiday`·`failed`·문서의 `state`) |
| 단위에 싣습니다 | publisher 로컬 단계가 `macro-<D>.json`을 렌더러에 넘기고, 렌더러가 `modeler.reporting.macro.render`로 `macro.md`와 `assets/macro-*.svg`를 더합니다. README 섹션 표(기준일 칸은 문서의 `header.daily_asof_max`, 없으면 —)와 `market-sector.md` 맨 아래에 링크가 붙습니다. 파일 안의 `unit`·`invocation_id`가 이번 실행과 다르거나, 렌더 결과가 단위 규칙(그림 이름·200KB·금지 내용·링크)에 걸리면 실패 안내로 바꿔 싣습니다. 문서가 없거나 꺼져 있으면 단위·manifest·journal은 전과 바이트까지 같습니다 |

### ops 설정 키

Pages용 `base_path`·`projection_root`·`previous_projection_dir`·`publisher_script(_sha256)`·`publisher_config`·`site_checkout`·`actions_repository`·`actions_workflow`·`public_manifest_url`은 없앴습니다. `publisher_enabled`가 `true`일 때 아래 키를 모두 검증합니다. `false`이면 검증하지 않고 `publish`는 `publication_withheld`로 끝납니다.

| 키 | 값 |
|---|---|
| `publisher_enabled` | 게시를 켤지. 명시해야 합니다 |
| `external_verification_enabled` | monitor가 `git ls-remote`로 원격을 볼지 |
| `explain_enabled` | 순위 근거·가격 흐름(`explain-D.json`)을 계산할지. 명시해야 합니다. `false`이면 파일을 만들지 않고 단위는 전과 바이트까지 같습니다. 이미 있던 같은 날 파일은 `explain-D.superseded-<sha>.json`으로 옮깁니다(지우지 않음) |
| `explain_timeout_seconds` | explain 하위 프로세스 제한 시간(초, 10\~1800, 기본 120). 넘으면 프로세스 그룹을 끝내고 `failed` 문서를 남깁니다. 실행은 계속됩니다 |
| `macro_context_enabled` | 거시 흐름(`macro-D.json`, `macro.md`)을 계산·게시할지. **키가 없으면 꺼짐**이고, 있으면 `true`·`false`여야 합니다(다른 값이면 멈춤). 꺼져 있으면 문서를 만들지 않고 단위는 전과 바이트까지 같습니다. 이미 있던 같은 날 문서는 `macro-D.superseded-<sha>.json`으로 옮깁니다(지우지 않음). publisher 날짜별 설정에는 **`true`일 때만** 키를 넣습니다. 그래서 꺼져 있으면 이 섹션 전의 publisher도 설정을 받습니다. publisher도 키가 없으면 꺼짐으로 읽습니다. 켜려면 새 publisher 사본이 먼저 있어야 합니다(옛 publisher는 모르는 키를 거부) |
| `macro_context_timeout_seconds` | 거시 흐름 하위 프로세스 제한 시간(초, 10\~1800, 기본 300). 넘으면 프로세스 그룹을 끝내고 `failed` 문서를 남깁니다. 실행은 계속됩니다 |
| `summary_v2_enabled` | 첫 화면 v2를 쓸지. 켜면 요약(`README.md`)을 시장 → 거시 변화 → 순위 요약 → 상태 순서로 그리고, `kr-stocks.md`·`us-stocks.md`의 모델마다 순위 표 위에 `### 목록 요약` 블록과 같은 기준 세션 문장을 더합니다. 표시 전용이고 새 입력이 없습니다(report·explain·시장·섹터·거시 흐름과 저장소의 직전 단위 front matter만 읽음). 순위 표·`- 모델:` 줄·front matter·파일 집합·`report-D.json`은 그대로입니다. **키가 없으면 꺼짐**이고, 있으면 `true`·`false`여야 합니다(다른 값이면 멈춤). 꺼져 있으면 단위는 전과 바이트까지 같습니다. publisher 날짜별 설정에는 **`true`일 때만** 키를 넣고, 켠 단위는 manifest·journal에 `summary_v2_enabled: true`를 남깁니다. 켜려면 새 publisher 사본과 `reports_publisher_sha256`이 먼저 있어야 합니다(옛 publisher는 모르는 키를 거부). 끄면 다음 단위부터 지금 화면입니다 |
| `rank_screen_enabled` | 거르기(규칙 `screen-v1`, my `20261110_briefing_usefulness/06`)를 계산·게시할지. 켜면 `daily_wrapper run`의 `screen` 단계(시장·섹터 다음, `explain` 전, 단독 실행은 `daily_coordinator screen`)가 별도 프로세스 그룹에서 `python -m modeler.serving.screen run`으로 report의 점수 단면 전체와 09:30 select가 고정한 원천(KR 원본 스냅샷의 `daily_ohlcv`·`daily_market_cap`·`dart_filing_receipt_raw`·`stock_master`, US prepare manifest가 sha256으로 고정한 `prices_daily`·`corp_actions`·`filings_index`·`universe_daily_v2`)을 읽어 `runs/<D>/screen-<D>.json`(`briefing-screen.v1`)을 씁니다. 종목마다 조건 값·걸린 사유·공시 접수번호와 입력 hash·판정에 쓴 날짜가 남습니다. 제한 시간 600초, 실패·시간 초과면 `failed` 문서를 쓰고 실행은 계속됩니다. 상태는 `coordinator-screen.json`. explain은 그 문서가 이번 invocation의 `ok`·`partial`일 때만 모델마다 원순위 상위 N에 선별 상위 30을 더해 근거·가격 경로를 계산합니다(상위 N 행·`top100_mean_delta`는 그대로, 더한 행은 `screen_target: true`). 렌더는 KR·US 순위 섹션의 모델마다 원순위 표 위에 "선별 상위 30" 표(머리 `선별 \| 원순위 \| 코드`)와 조건·공시 기준일·시총 기준일 줄을 더하고, `summary_v2_enabled`도 켜져 있으면 첫 화면의 상위 10 줄을 선별 상위 10으로 바꿉니다. 원순위 표·`- 모델:` 줄·front matter·파일 집합·`report-D.json`은 그대로입니다. **키가 없으면 꺼짐**이고, 있으면 `true`·`false`여야 합니다(다른 값이면 멈춤). 꺼져 있으면 run 디렉터리에 아무것도 쓰지 않고(상태 파일도 없음) 단위는 전과 바이트까지 같습니다. publisher 날짜별 설정에는 **`true`일 때만** 키를 넣고, 켠 단위는 manifest·journal에 `rank_screen_enabled: true`와 `screen_path`·`screen_sha256`·`screen_state`를 남깁니다. 켜려면 새 publisher 사본과 `reports_publisher_sha256`이 먼저 있어야 합니다 |
| `reports_repository` | `sjleekor/stock_reports`(다르면 멈춤) |
| `reports_audience` | `owner_only`(다르면 멈춤) |
| `reports_branch` | `main` |
| `reports_remote_url` | `git@github.com:sjleekor/stock_reports.git`. publisher가 checkout의 remote URL과 정확히 같은지 봅니다 |
| `reports_checkout` | 깨끗한 checkout 경로. 예: `/home/whi/apps/market-briefing/reports-checkout`. 작성자는 이 checkout의 git 설정(`stock-reports-bot`)입니다 |
| `reports_publisher`, `reports_publisher_sha256` | `serving/publisher/publish_reports.py`와 그 sha256 |
| `reports_top_n` | 모델별로 올릴 상위 개수(1\~500, 기본 100) |
| `market_sector_kr_root`, `market_sector_us_root` | 시장·섹터 섹션이 읽는 KR·US 데이터 root(`<stock_data>/kr`, `<stock_data>/us`, 읽기만). **둘 다 설정해야 섹션이 켜집니다.** 둘 다 null이면 섹션은 꺼지고 리포트는 "입력 없음"으로 적습니다. 켜면 release에 `market_sector` 블록이 있어야 합니다. runtime manifest에 `exchange_calendars`는 필요 없습니다. 적지도 마십시오. sj2 venv에 없는 패키지를 적으면 runtime 검사가 멈춥니다 |
| `security_names_us_root`, `security_names_kr_root` | 순위 표 `종류` 열의 이름 원천이 되는 레이크 root(`<stock_data>/us`, `<stock_data>/kr`, 읽기만). 선택이고 시장별로 따로 받습니다. **없으면 `market_sector_us_root`·`market_sector_kr_root`를 대신 씁니다**(같은 레이크). 둘 다 없으면 이름 입력 없이 렌더하고 US `종류` 열이 빠집니다. 경로는 절대 경로여야 하지만 실제로 있는지는 보지 않습니다. US는 `<root>/derived/snapshots/listing_snapshots`의 가장 최근 snapshot, KR은 `<root>/raw/raw_postgres`의 D 이전 가장 최근 snapshot(`source=sj2_remote`, `_SUCCESS.json` 있는 것, 없으면 D 뒤 가장 이른 것)의 `stock_master`를 읽습니다. KR 순위 행에 이름이 있으면(R3 F3 이후 report) 그 이름을 먼저 쓰고 이 입력은 이름이 없는 행만 채웁니다. 못 읽으면 그 시장만 `종류` 열을 빼고 데이터 상태 `증권 종류` 절에 사유를 적습니다(단위는 계속 올라갑니다) |

checkout 옆(같은 부모 디렉터리)에 숨김 파일 둘이 생깁니다. `.reports-checkout.reports-publish.lock`(flock)과 `.reports-checkout.reports-publish-journal.json`(0600, 처리할 단위가 없으면 지움)입니다. journal은 단위별로 `sync_pending`·`push_pending`·`rejected`·`correction_required`와 단위 해시, 커밋 sha를 적습니다. checkout 안에는 아무것도 만들지 않습니다.

날짜별 입력은 coordinator가 `run_root/<D>/reports-publisher-config.json`에 원자적으로 씁니다(저장소·checkout·release id·report sha256·invocation id·모델 카드 경로·top_n, 이름 원천 root가 있으면 `security_names_us_root`·`security_names_kr_root`). publisher 로컬 단계는 이 root에서 `security-names.v1`을 만들어 `run_root/<D>/markdown/security-names.json`에 고정하고(sha256는 journal에 적습니다), 동기화 단계는 그 파일로 다시 렌더합니다. 비공개 화면 경로는 여기 넣지 않습니다. 합성 fixture release에서만 `--allow-synthetic`을 붙입니다.

### monitor 상태

| `status` | 뜻 |
|---|---|
| `verified` | 원격 `main`이 publisher가 push한 커밋을 포함합니다. 그 뒤에 사용자가 직접 커밋을 올려 head가 달라졌어도, 그 커밋이 새 head의 조상이면 포함으로 봅니다 |
| `remote_missing_commit` | 원격 `main`에 그 커밋이 없습니다(되돌려졌거나 push가 사라짐) |
| `remote_pending` | 검증을 끄고 있거나(`external_verification_enabled=false`) 원격에 닿지 않아 확인하지 못했습니다 |
| `publisher_failed` | 게시가 아직 안 됐습니다. 10:15 이후 시도마다 동기화 단계만 다시 돕니다 |

axes는 `input`, `inference`, `rights`(참고용), `publisher`, `remote`입니다. 사용자의 후속 커밋 확인은 개인 ref `refs/monitor/main`으로 받아 publisher가 쓰는 `refs/remotes/origin/main`을 건드리지 않습니다.

## 비공개 리포트 보기

서버에서 본인만 보는 HTML 화면입니다. 설정 키 `private_projection_root`(선택, null이면 만들지 않음)에 만듭니다. `stock_reports`에 올라가는 markdown 단위와 별개이고, **이 디렉터리 자체는 어떤 저장소에도 복사하지 않습니다.**

- `render` 단계가 `private_projection_root/<D>`에 비공개 화면을 씁니다. 이 경로가 `run_root`나 `reports_checkout`과 같거나 서로 안쪽이면 설정 검증에서 멈춥니다.
- 출력은 `index.html`(최근 날짜), `archive/index.html`(날짜별 목록), `reports/<날짜>/index.html`, `assets/private.css`, `private-manifest.json`(`private: true`), `PRIVATE_DO_NOT_PUBLISH.txt`입니다. 링크가 모두 상대 경로라 어느 디렉터리에서 열어도 됩니다.
- 모델별 상위 100개(전체 개수 표시)와 점수가 나옵니다. 점수는 순위용이고 확률이 아닙니다. 모든 페이지 맨 위에 "비공개 — 게시 금지"와 `noindex` 메타가 있습니다.
- `coordinator-render.json`의 `private_projection_dir`, `private_manifest_sha256`에 출력 경로와 manifest hash가 남습니다.
- `publish` 단계는 이 출력을 publisher에 넘기지 않습니다. 검증기는 이 출력(HTML, 마커, 매니페스트)을 허용 경로 밖 파일로 보고 거부합니다. 이 디렉터리를 `reports_checkout`에 복사하지 마십시오. 마커 파일(`PRIVATE_DO_NOT_PUBLISH.txt`)이 이 금지를 적고 있습니다.

보는 방법은 SSH 터널입니다. sj2에서 해당 날짜 디렉터리를 loopback으로만 서빙합니다.

```
ssh -L 8765:127.0.0.1:8765 whi@sj2-server \
  "python3 -m http.server --bind 127.0.0.1 8765 --directory <private_projection_root>/<D>"
```

터널을 연 채로 브라우저에서 `http://127.0.0.1:8765/`를 엽니다. 이전 날짜도 `archive/index.html`에서 볼 수 있습니다.

## US 재무 feature 규칙 A와 점수 동등성 gate

US 서빙은 재무 11개(`bm`, `ep_ttm`, `cfp_ttm`, `sp_ttm`, `roa_ttm`, `roe_ttm`, `gpa`, `opm_ttm`, `asset_growth`, `accruals`, `net_issuance`)와 같은 fact 선택을 타는 `buyback_yield`에 규칙 A(`det_a`)를 씁니다. 기존 규칙(`legacy`)은 같은 `filed` 행과 q\_end 동률을 입력 순서가 정해서, 행 순서만 바꿔도 값이 달라졌습니다. 연구 경로는 인자를 안 넘기므로 `legacy` 그대로입니다. 서빙 상수는 `SERVING_FINANCIAL_RULE = "det_a"`이고 native manifest에 `financial_selection_rule`, `financial_code_hash`로 남습니다.

규칙 A는 같은 `filed`에서 `(accn, 정정본 여부, unit이 USD·shares인지, val)` 오름차순의 마지막 행을 고르고, q\_end 동률은 `start` 내림차순, `q_val` 오름차순으로 정합니다. unit은 거르지 않습니다. frozen 값과 셀 단위로 같지는 않습니다(재무 11개에서 62셀 안팎 차이). 그래서 parity 상태는 `passed`가 아니라 `score_equivalent`입니다.

gate는 `python -m modeler.serving.us_daily parity-check --rule det_a --output <json> --lake-root <us lake> --frozen-root <frozen_inputs> --bundle-root <bundles>`입니다. frozen source map으로 golden 6일을 다시 만들고 label은 읽지 않습니다. 기준은 `modeler.serving.orchestration.US_PARITY_CRITERIA` 상수이고 evidence JSON에도 적힙니다.

| 검사 | 기준 |
|---|---|
| 규칙 대상 12개 결정성 (fact 순서 2회 섞기 x panel 범위 2가지) | 차이 0셀 |
| 나머지 42개 feature | frozen과 셀 단위 동일 |
| 두 모델 각각, 날짜별 최소 Spearman | 0.9999 이상 |
| 상위 50·100 겹침 | 1.0 |
| p99 순위 이동 | 1 이하 |
| frozen 상위 100 안 최대 순위 이동 | 1 이하 |

**v2 유니버스.** `parity-check`에 `--universe-version v2`(기본 v1)를 주면 위 v1 대조는 그대로 돌고 evidence에 `universe_v2` 절이 더해집니다. 절은 `--universe-v2-revision YYYY-MM-DD`로 고른 `universe_daily_v2` snapshot(기본은 최신)을 `verify_universe_v2_completion`으로 검사해 pin하고, golden 6일을 v2 멤버로 다시 만들어 동결본과 비교합니다. 기준은 `US_PARITY_V2_CRITERIA`이고 절 안에 적힙니다.

| 검사 | 기준 |
|---|---|
| G1 | 만든 서빙 멤버 = `universe_daily_v2`의 `in_universe` 심볼에서 ADR을 뺀 것(봉인된 part 파일을 따로 읽음). 날짜별로 뺀 ADR 행 수를 `excluded_security_type_rows`에 적음 |
| G2 | 동결 키와 v2 키의 교집합에서 비재무 42개가 셀 단위로 같음 (v1 비재무 기준과 같은 비교·허용오차) |
| G3 | 교집합에서 `price_ge_5` 동일 |
| G4 | 동결에만 있는 키는 모두 서빙 비멤버, v2에만 있는 키는 모두 동결에 없는 서빙 멤버 |

**서빙 v2는 ADR을 뺍니다(사용자 결정 2026-10-10, 규칙 이름 `v2-minus-adr`).** 서빙 멤버는 `universe_daily_v2`의 `in_universe` 멤버에서 `security_type == "adr"`를 뺀 것입니다. ADR은 재무·MIDAS 주문흐름이 v1의 펀드·채권·우선주처럼 거의 비어 있고, 탐색 모델이 ADR 없는 v1 패널로 학습돼서 측정 A5에서 LightGBM 상위 100의 17개가 ADR이었습니다. 서빙에만 적용하며 연구·forward v2 정의(ADR 포함, `modeler.us.panel.build_panel`)는 그대로입니다. `security_type`이 null인 멤버는 ADR이 아니므로 남깁니다. 규칙은 `us_daily.UNIVERSE_V2_SERVING_RULE`·`SERVING_V2_EXCLUDED_SECURITY_TYPES`이고, v2 prepare의 `prep_hash`와 manifest에 `universe_v2_serving_rule`·`universe_v2_excluded_security_types`로 적힙니다. evidence의 `universe_v2` 절에도 `serving_rule`·`excluded_security_types`가 적히고, 현재 상수와 다르거나 없으면 `us_parity_v2_failures`와 `validate_parity_evidence`가 거부합니다(ADR 제외 이전에 만든 v2 evidence는 쓸 수 없고 다시 돌려야 합니다).

점수·순위 비교는 v2에 적용하지 않습니다(모델 입력이 유니버스 안 순위 변환이라서). 행 수, v1에만 있는 행(`security_type`·`exclusion_reason`별)과 v2에만 있는 행(`security_type`별), 교집합의 재무 11개 차이 셀, 피쳐별 null 비율은 기록만 하고 판정하지 않습니다. v1 절과 v2 절이 모두 통과해야 `status`가 `score_equivalent`입니다. **v2 서빙 prepare(`us_universe_version` = `v2`)에는 통과한 `universe_v2` 절이 있는 evidence가 필요하고, 그 절의 `rule_version`이 prepare가 읽을 `universe_daily_v2` completion의 `rule_version`과 같아야 합니다.** collector의 v2 규칙이 바뀌면 parity를 다시 돌립니다. v1 모드 evidence에는 `universe_v2` 절이 없고 모양도 그대로입니다.

2026-09-30 실행 결과는 `score_equivalent`입니다. evidence는 `/home/whi/tmp/daily_market_briefing_20260929/us_parity_det_a_20260930/parity_det_a_20260930.json`(sha256 `b0c8b41db3978f1569e171d3bf67e901a5ef88644fcfadb7308a920f7952e058`)입니다. 코드가 바뀌면 `financial_code_hash`가 달라져 evidence를 다시 만들어야 합니다.

서빙이 열리는 조건은 모두 맞아야 합니다.

- native manifest의 `raw_feature_parity_status`가 `score_equivalent`이고 `diagnostic_only=false`, `serving_eligible=true`.
- `raw_feature_parity_evidence`의 sha256이 `raw_feature_parity_evidence_sha256`과 같다.
- evidence의 `status`가 `score_equivalent`이고 `rule`이 manifest의 `financial_selection_rule`(`det_a`)과 같다. `financial_code_hash`도 같다.
- evidence 안의 수치가 위 기준을 실제로 넘는다. 저장된 `status` 글자는 믿지 않고 수치에서 다시 계산합니다.

evidence가 없거나 `failed`이거나 규칙이 다르거나 `legacy`면 지금처럼 차단됩니다(`select`, `infer`, `daily_inputs`, `run_daily` 모두 `us_native_block_reason`으로 같은 판정). 만드는 명령은 `prepare --as-of <A> --raw-feature-parity-status score_equivalent --raw-feature-parity-evidence <json>`이고 `--diagnostic-only`와 같이 쓸 수 없습니다. 운영 활성화는 이 절의 범위 밖입니다.

## US E 표와 native prepare 운영 연결 (제안, 활성화 전)

**E 표.** `python -m modeler.serving.us_expected build --start D --end D --output <json>`이 `us-expected-source.v1` 파일을 만듭니다. 정책 초안 1(잠정)을 그대로 구현했습니다. `E(D)`는 D-1 15:00 KST(`sdc_daily_us` 시작)에 이미 닫힌 마지막 XNYS 세션이고, 닫힘 시각은 날짜별 정규장·조기폐장 close를 뉴욕 시간대로 계산합니다. 한국 거래일만 넣고 KR 휴장일은 뺍니다. 달력은 `calendar_sources`의 NYSE(2026\~2027)·KRX(2026\~2027, 2027은 잠정) manifest입니다. KRX manifest는 CSV sha256을 고정해 두므로 CSV를 고치면 `PINNED_KRX_HOLIDAY_SHA256`도 같이 바꿔야 합니다. 범위가 달력 밖이면 멈춥니다. `market_lag_limit_sessions`는 2입니다. 출력 파일에 규칙 이름, 생성 시각, 달력 manifest sha256, 수집 시각 가정(15:00 KST, derive 15:30)을 적습니다.

`daily_inputs.select`는 `reviewed_status`가 `confirmed`인 파일만 읽습니다. 그래서 생성기는 기본값 `unreviewed`로 쓰고, 이 값이면 US는 `unavailable`로 닫힙니다. 정책을 사람이 확인한 뒤에만 `--reviewed-status confirmed --review-note "<누가 언제>"`로 다시 만드십시오. 같은 이름의 파일은 덮어쓰지 않습니다. 새 날짜 이름으로 만들어 겹치는 날짜 값이 이전 파일과 같은지 비교한 뒤 config의 `us_expected_source`를 바꿉니다. `select`는 D별로 이 파일의 sha를 고정하므로, D 09:30\~10:35에는 바꾸지 마십시오. 갱신은 월 1회 08:30 KST 제안(`market_briefing_us_expected_refresh`)입니다. KR 달력은 2026-12-31까지라 2027년 표는 휴장일 CSV를 갱신한 뒤에만 만들 수 있습니다.

`python -m modeler.serving.us_expected session --report-date X`는 X 하나의 E를 찍습니다(KR 필터 없음). prepare가 쓸 A를 이 명령으로 구합니다. 실행일 T 17:30에는 `X = T+1`입니다. 데이터에서 A를 거꾸로 추정하지 않습니다.

2026-10-01\~12-31 표(62일)를 `/home/whi/tmp/daily_market_briefing_20260929/us_expected_20260930/us-expected-source_20261001_20261231.json`에 만들어 두었습니다(`unreviewed`, 어떤 config에도 넣지 않았습니다).

**native prepare 제안.** `cronicle-events.disabled.json`의 `market_briefing_prepare_us`를 매일 17:30 KST로 고쳤습니다. `--diagnostic-only`를 빼고 `--raw-feature-parity-status score_equivalent`와 고정 evidence(sha256 `5d434c4e…`)를 씁니다. 16:30 universe incremental 뒤 시각인 이유는 격리 실측이 2분 6\~9초(최대 RSS 4.4GB, 2코어)라 incremental이 길어져도 여유가 있기 때문입니다. prepare는 collector 컨테이너 밖에서 돌아 `us` flock을 공유할 수 없습니다. 같은 날 derive와 incremental이 code 0으로 끝났는지를 선행조건으로 보십시오. 도중에 snapshot이 바뀌면 prepare가 스스로 멈춥니다. 쓰기 위치는 `SERVING_STOCK_ROOT/us/output/us_scoring_daily_v1/prepared`뿐이고, `SERVING_STOCK_ROOT/us/raw`·`derived`는 운영 lake로 가는 링크입니다. `prepared_root/us`는 그 `prepared` 디렉터리를 가리키게 합니다. 격리 시험에서 이 링크 구조로 prepare가 돌고 `daily_inputs._candidates`가 native를 찾는 것까지 확인했습니다. `select` 전체 경로는 이 구조로 시험하지 않았습니다.

격리 실데이터 결과(score_date 2026-09-25): native가 `serving_eligible=true`, `diagnostic_only=false`, `financial_selection_rule=det_a`이고 `us_native_block_reason`이 `None`을 돌려줍니다. 이전 진단 native(`prep_id=b30587f6f946d626`)와 key 4,096개가 같습니다. 재무 12개는 49,152셀 중 4셀만 다르고, 나머지 feature는 `div_yield` 11셀(차이 7e-18, 부동소수 합산 순서)만 다릅니다. 두 모델 순위는 전부 같습니다. 같은 입력으로 prepare를 두 번 돌리면 `div_yield`의 같은 종류 잡음 때문에 `feature_hash`와 `prep_id`가 달라질 수 있습니다. 점수에는 영향이 없지만 prep_id 재현성이 필요하면 `payout.py`의 합산 순서를 고정해야 합니다.


## div_yield 결정성 수정과 evidence v2 (2026-09-30)

같은 입력으로 prepare를 두 번 돌리면 `div_yield` 합산 순서 잡음(약 7e-18) 때문에 feature hash와 `prep_id`가 달라졌습니다. 원인은 `payout._dividend_ttm`의 `group_by().sum()`이 입력 순서대로 더한 것이고, `selection_rule=det_a`일 때만 합산 전에 `date, symbol, ex_date, amount`로 정렬하도록 고쳤습니다. legacy 연구 경로는 그대로입니다. 두 번 실행한 feature sha256이 같아졌습니다(`e030662b…`).

재무 코드 hash가 `b00bd5ec…`로 바뀌어 gate를 다시 돌렸습니다. **현행 evidence는 `/home/whi/tmp/daily_market_briefing_20260929/us_parity_det_a_20260930/parity_det_a_v2_20260930.json`(sha256 `5d434c4e1f670d2ef88361c90549df912673ee593dcef7f20597b5aa3cb301c8`)**, `status=score_equivalent`입니다. LightGBM 203행·최소 Spearman 0.9999943, Ridge 542행·0.99999987, 두 모델 상위 50·100 겹침 1.0입니다. 이전 v1 evidence(`b0c8b41d…`)는 이전 재무 코드용 기록이고 운영에 쓰지 않습니다. v1에서 Ridge가 548행이던 것은 이 합산 잡음 때문이었고, v2는 주 세션 독립 계산(542행)과 같습니다. 새 evidence로 만든 격리 native `prep_id=9a9f4cd9257bf27d`는 `serving_eligible=true`입니다. 이전 코드로 만든 native는 `code_hash`가 현재 release와 달라 select·infer에서 거부됩니다.

## 운영 serving 설치와 wrapper

운영 serving root는 `provision_serving.py`가 한 번에 만듭니다. 표준 라이브러리만 써서 시스템 `python3`로 돌립니다. release는 자기 절대 경로에 묶이므로 같은 release id나 이미 `config/ops.json`이 있는 root에는 다시 실행되지 않고 멈춥니다. 중간에 실패하면 새 root를 지우고 다시 하거나 새 release id와 새 root를 쓰십시오. 먼저 `--dry-run`으로 입력 검사와 만들 경로만 확인합니다. dry-run은 아무것도 쓰지 않습니다.

```
B=/home/whi/tmp/daily_market_briefing_20260929
python3 $B/source/modeler/deploy/prod/provision_serving.py \
  --serving-root /home/whi/apps/market-briefing/serving --release-id r20261001 \
  --modeler-root $B/source/modeler --collector-root $B/source/collector \
  --source-manifest <고정한 SOURCE_MANIFEST.sha256> \
  --kr-bundle $B/kr_serving/artifacts/kr_daily_h20_v1 \
  --us-lightgbm-bundle $B/us_serving_verified_20260930/bundles_variant_v1/lightgbm \
  --us-ridge-bundle $B/us_serving_verified_20260930/bundles_variant_v1/ridge \
  --venv-source $B/venv \
  --us-expected-source $B/us_expected_20260930/us-expected-source_20261001_20261231.confirmed.json \
  --us-expected-sha256 54450ffd0ea135fd93f58ca420e47425818a198ef90fda276067df29c26ddf91 \
  --parity-evidence $B/us_parity_det_a_20260930/parity_det_a_v2_20260930.json \
  --parity-evidence-sha256 5d434c4e1f670d2ef88361c90549df912673ee593dcef7f20597b5aa3cb301c8 \
  --reports-checkout /home/whi/apps/market-briefing/reports-checkout \
  --us-lake /home/whi/data/stock_data/us
```

시장·섹터를 켜려면 `--ms-bundle <bundle 디렉터리>`를 더합니다. runtime manifest는 운영 것(`runtime-verified-sj2-20261007-py314.json`, uv 관리 CPython 3.14.8 · 2026-10-06 밤 OS 업그레이드 이후 · release `r20261005-py314`)을 그대로 씁니다. 계산 달력은 bundle 파일이라 `exchange_calendars`가 필요 없습니다. KR 데이터 root는 `--ms-kr-root`(기본 `/home/whi/data/stock_data/kr`)입니다. 그러면 `ops.json`에 `market_sector_kr_root`와 `market_sector_us_root`(`<serving root>/stock_data/us`)가 들어갑니다. 이름 원천 `security_names_us_root`는 `--ms-bundle` 없이도 `<serving root>/stock_data/us`로 들어가고, `security_names_kr_root`는 `--ms-bundle`이 있을 때만 `--ms-kr-root`로 들어갑니다.

이 스크립트는 lake를 읽기 전용 링크로만 걸고 `select`·`run`·`monitor`를 실행하지 않습니다. 끝에서 `daily_coordinator._config`, `daily_inputs._release_jobs`, `runtime_contract` 검증과 prepared root 구조 확인을 하고 요약 JSON을 찍습니다.

| 경로 (serving root 아래) | 내용 | 권한 |
|---|---|---|
| `venv/` | 검증된 venv의 `cp -a` 사본 (이미 있으면 python·패키지 버전만 검증) | 복사 그대로 |
| `releases/<id>/` | `release_build`로 만든 non-synthetic release. 만든 뒤 읽기 전용 | 디렉터리 0550, 파일 0440 |
| `config/` | `ops.json`(0640), `pins.json`, E 표, parity evidence, `calendars/`(KR 2026\~2027, US 2026\~2027) | 디렉터리 0750, 나머지 0440 |
| `publisher/` | `publish_reports.py`, `validate_reports.py` 사본 (검토한 manifest의 sha와 같아야 함) | 0750, 파일 0440 |
| `stock_data/us/raw`, `derived` | 운영 lake로 가는 symlink (읽기만) | |
| `stock_data/us/output/` | 실제 디렉터리. prepare가 쓰는 유일한 곳 | 0750 |
| `prepared/kr/` | 빈 디렉터리 (KR 입력이 없으면 selector가 `unavailable`로 닫음) | 0750 |
| `prepared/us` | `stock_data/us/output/us_scoring_daily_v1/prepared`로 가는 symlink | |
| `prepared/selections/` | D 선택 결과. prepared root 안에 있어야 함 | 0750 |
| `runs/`, `locks/` | coordinator 상태 | 0700 |
| `logs/` | 로그 | 0750 |
| `private-projection/` | 비공개 리포트. 게시하지 않음 | 0700 |

권한은 모두 소유자 전용입니다. Cronicle이 같은 사용자로 돌고, 비공개 리포트와 실행 상태를 다른 계정에 열 이유가 없기 때문입니다. release를 읽기 전용으로 둔 것은 frozen 코드를 실수로 고치지 못하게 하려는 것입니다. 지우거나 바꿔야 하면 `chmod -R u+w`를 먼저 하십시오. `ops.json`만 0640이라 나중에 publisher를 켤 때 고칠 수 있습니다.

`ops.json`은 `publisher_enabled=false`, `external_verification_enabled=false`로 만듭니다. `opening_*`는 null, `private_projection_root`는 `private-projection`입니다. `reports_*` 키는 채우되(`reports_repository=sjleekor/stock_reports`, `reports_audience=owner_only`, `reports_branch=main`, `reports_remote_url`은 SSH URL, `reports_checkout`은 `--reports-checkout` 값, `reports_publisher(_sha256)`은 `serving/publisher/publish_reports.py`) 게시는 켜지 않습니다. `--reports-checkout`은 아직 없어도 되지만 serving root 안에 있으면 안 됩니다. `pins.json`에 E 표, evidence, publisher 스크립트의 sha를 남깁니다. KR 달력은 2026-12-31까지라 2027년 전에 휴장일 CSV와 달력을 갱신해야 합니다.

### wrapper 셋

- `bin/briefing-stage.sh <select|run|monitor> [--attempt N]`: `SERVING_ROOT`(기본 `/home/whi/apps/market-briefing/serving`)의 `config/ops.json`에서 release root와 python을 읽습니다. release root에서 `PYTHONPATH=<release>/src`로 `python -m modeler.serving.daily_wrapper <stage> --config <ops.json>`을 실행합니다. `--attempt`는 `monitor`에서만 쓰고 0\~3입니다. 종료 코드는 wrapper의 것을 그대로 돌려주고, 인자 오류는 2, serving root 문제는 10입니다. 로그는 stdout·stderr로 나가 Cronicle이 받습니다.
- `bin/us-prepare.sh [--run-date YYYY-MM-DD]`: 실행일 T(KST)에 `us_expected session --report-date T+1`로 A를 구하고, `pins.json`의 evidence sha를 확인합니다. lake가 A를 아직 덮지 못하면 멈추지 않고 **A′**(`us_daily resolve-session`: A 이하의 가장 최근 XNYS 세션 가운데 `prices_daily`와 `universe_daily`가 둘 다 덮는 세션)로 바꿔 만듭니다. `STOCK_DATA_ROOT=<serving>/stock_data`, `POLARS_MAX_THREADS=2`, `taskset -c 0,1`, `timeout 1800`으로 `us_daily prepare --as-of A′ --raw-feature-parity-status score_equivalent --raw-feature-parity-evidence <config 사본>`을 돌립니다. 같은 A′가 이미 서빙 가능 상태(`score_equivalent`, `serving_eligible`, 현재 코드 hash, evidence sha 일치)로 있으면 성공으로 건너뜁니다. 종료 코드는 10(설정, `flock` 없음 포함), 11(evidence sha 불일치), 12(A 계산 실패), 20(lake가 완결 세션을 하나도 덮지 못하거나 lake를 못 읽음), 21(prepare는 끝났는데 서빙 가능한 native가 없음)이고, 그 밖에는 prepare의 코드입니다(124는 timeout). A′가 A보다 이르면 `WARNING`을 남기고 종료 코드는 0입니다. evidence 경로가 `prep_hash`에 들어가므로 config 사본 경로를 옮기지 마십시오.
- `bin/kr-prepare.sh [--report-date YYYY-MM-DD]`: 기다리지 않고 KR native를 만듭니다. 아래 "기다리지 않는 실행"에 있습니다.

### 첫 실제 실행 순서

1. 10-01 17:30 `us-prepare.sh`: A는 2026-09-30입니다. 16:30 `sdc_daily_us_universe_incremental`이 끝난 뒤여야 합니다. 2026-09-30 실측에서 운영 lake의 `universe_daily`는 2026-09-22 snapshot(최대 날짜 09-18)이고 incremental 완료 marker가 없어, prepare가 `US universe_daily requires a completed incremental membership snapshot`으로 멈춥니다. incremental이 먼저 한 번 돌아야 합니다.
2. 10-02 09:30 `briefing-stage.sh select`: D 선택이 잠깁니다. 이 시각 전에는 실행하지 마십시오.
3. 10-02 10:00 `briefing-stage.sh run`. 이어서 10:15·10:17·10:22·10:32에 `monitor`(`--attempt` 0\~3)입니다. publisher를 켜기 전에는 `publication_withheld`로 끝나는 것이 정상입니다.

## 기다리지 않는 실행 (R3 · 2026-10-06, 서버에는 아직 반영하지 않음)

원칙은 "막지 말고 표시한다"입니다. 정확성 조건(입력 완료 시각 ≤ D 09:30, 해시·marker·schema, US 서빙 허용 수치 판정, 달력 범위 밖, marker 없는 snapshot)은 그대로 막고, 신선도는 막지 않고 리포트에 적습니다. 계획은 `my/milestones/common/20261005_daily_briefing_reports/00_candidate_plan/04_run_without_waiting.md`입니다. 이 절의 변경은 release가 바뀌므로 US native를 다시 prepare해야 합니다(`code_tree_hash`가 `us_daily.py`를 포함합니다).

### KR prepare: 대기 없이 기준일을 고릅니다

`kr-prepare.sh`는 D 07:30까지 기다리지 않습니다. 순서는 다음과 같습니다.

| 단계 | 하는 일 |
|---|---|
| 0. lock | `$SERVING_ROOT/locks/kr-prepare.lock`에 `flock -n`을 잡고 보존 정리 끝까지 쥡니다. chain 실행과 fallback 타이머 실행이 같은 파일을 씁니다. 못 잡으면 `locked`를 남기고 종료 코드 0으로 끝납니다. lock은 프로세스가 끝나면(죽어도) 풀립니다 |
| 1. 게이트 | `kr-export-wait-ready.sh --deadline-seconds 0`을 한 번 부릅니다. 판정(`ready`·`not_yet`·`blocked`, 오류)과 DART run 기록은 증거에만 남기고 막지 않습니다. `KR_PREPARE_GATE=off`면 부르지 않습니다 |
| 2. raw export | 그 시점 DB를 단일 snapshot으로 내보냅니다 |
| 3. 기준일 선택 | `modeler.serving.kr_reference`가 **내보낸 snapshot 자체에** 완결성 검사를 돌립니다. 가격 종목 수가 직전 세션의 97% 이상이고 수급 그룹(해외보유·투자자·공매도)이 그 세션까지 오면 완결입니다. K가 완결이면 `complete_K`, 아니면 K 아래 5세션까지 가장 최근의 완결 세션 K′를 `fallback_K_prime`으로, 없으면 `none`으로 정합니다 |
| 4. mart | 기준일 R(K 또는 K′)로 `kr_live_prepare`를 돌립니다. export에 R 뒤 행이 있으면 `--cut-to-asof`로 R 뒤 행(가격·수급·DART 접수일)을 가립니다. 가린 결과는 R일에 내보냈다면 나왔을 입력과 같습니다(fixture로 확인). R이 K이고 뒤 행이 없으면 가리지 않아 지금까지의 경로와 같습니다 |
| 5. native | `kr_prepare`가 `prepared/kr/score_date=R/prep_id=D`를 만듭니다. `--reference-evidence`로 1\~3단계의 증거를 manifest에 넣고, 표시용 종목명을 같은 snapshot의 raw `stock_master`에서 붙입니다(모델 입력 아님) |
| 6. 보존 정리 | 지금까지와 같습니다 |

증거는 `$SERVING_ROOT/logs/kr-prepare/D=<D>/reference-selection.json`(스키마 `kr-reference-selection.v1`)에 있고 native manifest의 `reference_selection`에도 들어갑니다. `prep_id=D` 아래 어떤 `score_date`든 `completion.json`이 있으면 그날은 끝난 것으로 보고 바로 종료합니다. **한 번 K′로 끝난 날 나중에 K가 완결돼도 같은 날 다시 만들지 않습니다**(snapshot이 D 하나이기 때문입니다).

종료 코드: 0 완료·이미 완료·`locked`·휴장일, 2 사용법, 10 설정 또는 `flock` 없음, 12 달력 범위 밖, **32 `none`**(완결 세션이 없어 prepared를 만들지 않았습니다. selector가 이전 prepared를 stale로 씁니다), 143·130·129 TERM·INT·HUP으로 멈춤, 그 밖에는 단계의 코드입니다(124는 timeout). 예전의 30(게이트 시간 초과)·31(게이트 blocked)은 없어졌습니다.

### 중단 신호와 프로세스 그룹

`kr-prepare.sh`와 `us-prepare.sh`는 단계마다 하위 명령을 별도 프로세스 그룹으로 띄우고(`set -m`) 스크립트는 `wait`합니다. TERM·INT·HUP을 받으면 그 그룹 전체를 TERM, 20초 뒤 KILL로 끝내고 종료 코드 143·130·129로 나옵니다. 2026-10-06 04:29 Cronicle이 메모리 제한으로 job을 중단했을 때 wrapper만 죽고 `nice`·`taskset` 아래 Python이 빌드를 끝낸 문제를 막으려는 것입니다. `us-prepare.sh`도 같은 구조에 `locks/us-prepare.lock`을 더했습니다. `briefing-stage.sh`는 `exec`으로 Python wrapper로 바뀌어 셸 층이 없습니다. 대신 Python 쪽(`daily_wrapper`, `daily_coordinator.run_group`)이 runner·opening·publisher를 별도 프로세스 그룹으로 띄우고, timeout이나 TERM·INT·HUP에 그 그룹 전체를 끝냅니다. 서버에서 쓰는 `flock`은 util-linux 것입니다(맥에는 없어 시험은 `fcntl.flock` shim을 씁니다).

### select·run·envelope

- **KR 이전 prepared를 stale로**: select가 `score_date` ≤ K인 가장 최근 prepared를 고릅니다. K보다 이르면 `stale`이고 지연 세션 수(K와의 KR 세션 차이)를 `lag_sessions`로 적습니다. K보다 늦은 것은 쓰지 않고, 달력이 그 날짜를 몰라 지연을 셀 수 없으면 `unavailable`입니다.
- **US 지연은 표시**: `market_lag_limit_sessions`(ops의 E 표)와 도착 지연 2세션 중단은 더 이상 막지 않고 `stale`로 표시합니다. 지연은 U와의 세션 차이(`market_lag`)입니다.
- **5세션 상한(Q5)**: 지연이 5세션을 넘으면 report의 순위를 비우고 `quality.rankings_withheld`에 사유를 적습니다. 섹션 상태는 `stale`입니다(`freshness.MAX_STALE_SESSIONS`, 렌더러의 `LAG_SUPPRESS`와 같은 값).
- **자동 select**: `daily_wrapper run`이 selection이 없으면 같은 규칙으로 직접 고릅니다(D 10:00 이후일 때만, 아니면 실패). selection에는 `selected_at`, `selection_mode`(`scheduled`·`run_fallback`)를 적고, 입력별 `producer_completed_at`을 따로 둡니다(`completed_at`은 없어졌습니다). infer는 입력 완료 ≤ cutoff를 모든 모드에서 확인하고, `selected_at`이 D 10:00 뒤인 selection은 `run_fallback`일 때만 받습니다. 옛 selection(`completed_at`만 있음)은 `scheduled`로 읽습니다.
- **envelope 상태**: 전 섹션 `ok`면 `ok`, 낸 섹션(`ok`·`partial`·`stale`)이 하나도 없으면 `failed`, 나머지는 `partial`입니다. 공개 게이트와 opening은 상태에 넣지 않습니다. KR adapter가 늘 `partial`을 내므로 KR이 들어간 날은 `ok`가 나오지 않습니다(결정 필요).
- **runner timeout·예외**: infer가 이번 실행의 report를 받지 못하면(timeout, 비정상 종료, selection 실패, report 없음) coordinator가 실패 report를 만들어 render·publish로 넘깁니다. 모든 모델 섹션이 `failed`이고 `failure`에 단계·원인 클래스·timeout 여부가 있습니다. 이번 실행의 `run-state.json`도 같이 씁니다. 같은 D에 이전 실행의 report가 있으면 `report-D.superseded-<sha12>.json`으로 옮겨 두고 쓰지 않습니다. 이 경우 publisher는 내용이 달라 정정을 요구합니다(종료 30).
- **select 사유(E6 · 2026-10-06)**: envelope에 `selection_summary`가 들어갑니다. 09:30 select가 `selection-state.json`의 `markets`에 시장별로 적은 값 중 `status`, `reason`, `feature_asof_date`, `lag_sessions`, `freshness_reason`만 옮긴 것입니다(경로·해시·자유 문장은 옮기지 않습니다). 10-06 US 섹션은 원인 클래스 `MissingInference`만 보였는데, 이제 같은 섹션에 "select 사유: 상태 `unavailable`(고른 입력 없음), 사유 `producer_completion_missing`(D 09:30 전에 끝난 prepare 입력(native)이 없습니다)."가 나옵니다. 실패한 모델과 `stale` 섹션에만 이 줄이 나오고(`kr-stocks.md`·`us-stocks.md`, `data-status.md`의 섹션 표 사유 칸, `README.md` 경고), 정상 섹션은 그대로입니다. 필드가 없는 envelope는 렌더 결과가 전과 바이트까지 같습니다. runner는 `infer --selection-state <selection-state.json> --selection-state-sha256 <sha>`로 이 파일을 받고(coordinator가 줍니다), 이번 실행이 실패 report를 직접 만드는 경로도 selection이 있으면 같은 필드를 넣습니다. selection 단계 자체가 실패한 날은 필드가 없습니다.
- **운영자 메모**: `runs/D/operator-memo-D.json`(`{"schema": "operator-memo.v1", "report_date": "D", "memos": {"US": "한 줄 설명"}}`)이 있으면 publisher 로컬 단계가 읽어 실패·stale 섹션에 "운영자 메모: …" 줄로 붙입니다(키는 `KR`·`US`·`MS`=시장·섹터). 정상·partial 섹션과 순위 표를 내지 않은 stale 모델에는 붙이지 않고 log에만 남깁니다. 메모는 200자 이하 한 줄이고 서버 경로(`/home/` 등)·호스트명·키 모양 문자열·`password=` 모양이 있으면 단위 전체를 `rejected`로 거절합니다. 파일이 없으면 렌더·manifest·journal이 전과 바이트까지 같습니다. 이미 올린 단위에 메모를 더하면 내용이 달라져 `correction_required`(종료 30)가 되고, `publish_reports.py sync --correct D --reason "운영자 메모 추가"`로만 revision이 오릅니다. 파일은 사람이 직접 씁니다(coordinator·render는 만들지 않습니다). 수동 렌더는 `python -m modeler.reporting.markdown --operator-memo <파일>`입니다.
- **근거·그래프**: `runs/D/explain-D.json`(`briefing-explain.v1`, serving의 explain 단계가 씀)이 있으면 publisher 로컬 단계가 읽어 렌더러에 넘깁니다. 파일 안의 `report_sha256`·`invocation_id`가 이번 실행과 같을 때만 순위 표에 60세션 흐름·5·20·60세션 수익률·점수를 올린 요인 칸과 상위 20 상세(`<details>`, 그림 `assets/*.svg`)를 더합니다. 다르거나 읽지 못하면 "근거·그래프: 실패 — 사유" 한 줄을 적고 표는 지금 모양으로 냅니다(단위를 막지 않습니다). publisher 날짜별 설정 `explain_enabled: false`이거나 파일이 없으면 읽지 않고, 렌더·manifest·journal이 전과 바이트까지 같습니다. 경로·sha256·상태는 manifest·journal(`explain_path`·`explain_sha256`·`explain_state`)에 남고, 정정·재시도는 같은 파일인지 확인하고 다시 읽습니다. 단위 파일 집합은 markdown 5개와 `assets/*.svg`이며, 정정판에 없는 옛 그림은 그 정정 커밋에서 지웁니다(검증기는 `--correct`한 단위의 그림 삭제만 받습니다). 수동 렌더는 `python -m modeler.reporting.markdown --explain <파일> --invocation-id <id>`입니다.
- report `quality`의 새 키: `selection_mode`, `selected_at`, `producer_completed_at`, `lag_sessions`, `status_before_stale`, `rankings_withheld`. KR은 `reference_verdict`, `reference_k`, `reference_date`, `reference_lag_sessions`, `k_ticker_count`, `k_ticker_ratio`, `k_previous_session`, `export_gate_verdict`, `dart_chain_ended_at`도 있고 `provenance.reference_selection`에 증거 전체가 있습니다.

### US universe revision 불일치

새 US 세션이 없는 날에도 derive-daily가 `prices_daily`를 새로 쓰고 universe incremental은 건너뛰어, 표별 최신 snapshot과 universe completion이 기록한 입력 revision이 달라졌습니다(2026-10-05 A=10-02 실측). `us_daily.prepare`는 이제 universe 입력 네 표(`prices_daily`, `listing_snapshots`, `filings_sub`, `midas_security_daily`)를 universe completion이 기록한 revision으로 고정하고 나머지 표는 최신을 씁니다. `verify_universe_completion`은 그대로입니다(고정한 snapshot의 해시가 바뀌면 계속 멈춥니다). 데이터가 같아 look-ahead는 없고, universe보다 새 prices는 universe를 다시 만들 때까지 못 씁니다. 그 경우 A′가 두 표가 같이 덮는 세션으로 내려갑니다. 근본 수정(collector derive-daily가 새 행이 없으면 새 snapshot을 쓰지 않음)은 collector 몫입니다.

## 시장·섹터 섹션 (R4 · 2026-10-06, 서버에는 아직 반영하지 않음)

시장·섹터는 종목 순위가 아니므로 네 번째 순위 모델로 넣지 않았습니다. `select`가 입력을 고정하고, `run`이 추론과 렌더 사이에서 별도 단계로 채점해 `runs/<D>/market-sector-<D>.json`을 만듭니다. 이 파일을 렌더러(`--market-sector`)와 publisher가 읽습니다. 계획은 `my/milestones/common/20261005_daily_briefing_reports/00_candidate_plan/03_market_sector_daily.md`입니다.

| 일 | 어디서 |
|---|---|
| 동결 run을 bundle로 묶습니다(맥, `stock_data` 읽기만) | `python -m modeler.scores.market_sector.score_daily build-bundle --stock-data-root ../stock_data --output <새 디렉터리>` |
| 입력을 D 09:30 기준으로 고정합니다 | `select` 단계. `selection/<D>/ms-selection.json` |
| 채점합니다(재학습 없음) | `daily_wrapper run`의 `market_sector` 단계. 별도 프로세스 그룹, timeout 900초. 단독 실행은 `daily_coordinator market-sector` |
| 동결 run과 점수를 맞춰 봅니다 | `score_daily verify-frozen --stock-data-root ../stock_data --bundle <디렉터리>` |

### 별도 단계로 둔 이유

- `schema.validate_report`는 `rankings`를 요구하고 `EXPECTED_MODEL_IDENTITIES`·`release_build.JOBS`는 모델 셋으로 닫혀 있습니다. 시장·섹터를 네 번째 job으로 넣으면 이 계약 셋을 다 열어야 하고, 시장·섹터가 실패해도 순위 단위의 상태가 흔들립니다.
- infer와 한 프로세스에 두면 timeout이나 메모리 문제가 세 모델과 같이 갑니다. 별도 프로세스 그룹이면 시장·섹터가 죽어도 순위 단위는 그대로 나옵니다.
- 시장·섹터는 모델 입력(prepared native)이 아니라 raw snapshot과 US 레이크를 직접 읽습니다. 그래서 select 단계에서 따로 고정합니다.
- 단계는 `ensure_selection`으로 selection이 없는 날도 처리하고, 실패해도 `failed` 문서를 써서 단위를 막지 않습니다. 이번 실행이 못 만든 날 이전 실행의 문서를 쓰지 않으려고, 단계를 시작할 때 같은 D의 기존 문서를 `market-sector-<D>.superseded-<sha12>.json`으로 옮깁니다.

### select: 입력 고정 (`ms-selection.json`)

규칙은 종목 입력과 같습니다. **D 09:30 KST 이전에 끝난 snapshot만 고르고, 그 뒤에 끝난 것은 그 전의 가장 최근 snapshot으로 대신합니다.** 없으면 그 시장은 `unavailable`입니다.

| 입력 | 끝난 시각 | 기록하는 것 |
|---|---|---|
| KR raw snapshot(`krx_index_daily`, `common_feature_observation_raw`) | `_manifests/_SUCCESS.json`의 `finished_at` | snapshot 날짜, `pg_snapshot_id`, export marker sha256, 표마다 table manifest sha256과 parquet 파일 sha256 |
| US 레이크(`prices_daily`, `corp_actions`, `macro_series`, `trading_calendar`) | snapshot 파일의 가장 늦은 mtime(레이크에 완료 marker가 없습니다) | 표마다 snapshot 날짜, 완료 시각, 파일 sha256. KR 피쳐도 US `macro_series`를 씁니다 |
| bundle | | `bundle.json` sha256 |

기준 상한은 KR이 직전 KR 세션 K, US가 직전 완료 US 세션입니다. 계산 달력 세션으로 맞추는 일은 채점이 합니다. `selection-state.json`에는 `market_sector: {status, selection, selection_sha256, markets}`가 들어갑니다. `status`는 `selected`(두 시장), `partial`(한 시장), `unavailable`, `failed`(예외, 사유는 예외 클래스 이름만)입니다. 시장·섹터가 실패해도 select의 상태(`selected`·`partial`)는 바뀌지 않습니다.

### 채점: 새 진입점 `score_daily`

1. bundle의 모든 파일 sha256과 `config_hash`·자산 레지스트리가 현재 코드와 같은지 봅니다.
2. selection이 가리키는 파일만 엽니다. 열기 전에 sha256과 파일 목록을 다시 확인합니다. 고정한 뒤 파일이 바뀌거나 늘거나 줄면 그 시장을 거부합니다(`input_changed`).
3. **계산 달력**: `exchange_calendars`나 레이크 `trading_calendar` 대신 **bundle의 달력 파일**(`kr/calendar.json`, `us/calendar.json`)만 씁니다. 달력 기준 문자열(KR `exchange_calendars==4.13.2`, US `lake_trading_calendar@2026-09-22`)과 동결 구간 세션의 sha256이 동결 때와 같은지 매번 확인합니다(KR 2010-01-04\~2026-09-28 4,121개, US 2011-01-03\~2026-09-25 3,956개). 다르면 `calendar_mismatch`, 관측 가격일 달력이면 마찬가지로 거부하고, 대신 쓸 달력은 없습니다. 결정일(리포트 날짜와 기준 상한 중 늦은 쪽) + 20일이 파일 범위(2027-12-31)를 넘으면 `calendar_range_exhausted`로 거부합니다(아래 "계산 달력 파일"). 운영 달력(리포트를 만들지, K가 무엇인지)은 지금까지와 같고 이 단계와 무관합니다.
4. 가격 경로·라벨은 전체 이력으로 만들고 피쳐는 최근 창(252 + 1 + 64 = 317행)으로 만듭니다. `b_opp_mean`은 전체 라벨 이력의 PIT 평균입니다. 마지막 행의 가격 피쳐가 전체 패널 피쳐와 같은지(1e-9) 매번 확인하고, 다르면 `window_mismatch`로 거부합니다.
5. 고정 fit 모델 셋(`p_opp_ridge`, `p_stab_logit`, `b_stab_logit_rvol`)으로 채점합니다. LightGBM과 섹터 상대 선택(`p_mkt_*`)은 일일 표에 넣지 않았습니다. 섹터 상대 선택은 MS1 판정이 보류·실패라 값을 매일 보이면 신호로 읽히기 때문입니다.

한 시장이 실패하면 그 시장만 문서에서 빠지고(`failures`에 사유 코드와 예외 클래스), 문서 상태는 `partial`입니다. 두 시장이 다 실패하면 문서를 쓰지 않고 종료 코드 1이며, coordinator가 `failure` 블록(단계·원인 클래스·사유·timeout)이 있는 실패 문서를 대신 씁니다. 렌더러는 이 사유를 섹션 실패 이유로 적습니다.

문서의 `status`는 `ok`, `stale`(KR 지수가 기준 세션보다 2세션 이상, 또는 US 가격이 1세션 이상 늦음), `partial`입니다. KR 지수는 T+1 공표라 1세션 늦은 것이 정상입니다. 문서는 입력이 같으면 바이트까지 같습니다(시각을 넣지 않습니다). 지수 종가 수준은 어디에도 넣지 않습니다(Q1). 판정은 렌더러가 읽는 문자열(`verdicts`)과 근거(`verdict_details`)로 나눠 적습니다.

### 계산 달력 파일 (2026-10-06)

sj2 serving venv에는 `exchange_calendars`가 없습니다(2026-10-06 확인: polars 1.44.2, scikit-learn 1.9.1, lightgbm 4.7.0, numpy 2.5.3). 운영 venv에 패키지를 설치하지 않으므로, 계산 달력은 맥에서 미리 계산해 bundle에 파일로 넣습니다. 채점은 이 파일만 읽습니다. `runtime_contract`는 `exchange_calendars`를 요구하지 않습니다.

| | KR | US |
|---|---|---|
| 파일 | `kr/calendar.json` | `us/calendar.json` |
| 기준 | `exchange_calendars==4.13.2` XKRX | `lake_trading_calendar@2026-09-22` |
| 만든 방법 | 맥 modeler venv의 4.13.2가 계산한 세션·개장·폐장(UTC). 버전이 다르면 `build-bundle`이 멈춥니다 | 동결 패널이 쓴 레이크 snapshot의 세션·폐장. snapshot은 2027-09-22에 끝나므로 그 뒤는 4.13.2로 이어 붙입니다. 이어 붙이기 전에 snapshot과 라이브러리가 겹치는 4,204세션에서 세션·개장·폐장이 같은지 확인하고, 다르면 멈춥니다 |
| 범위 | 2010-01-04\~2027-12-31(세션 4,432개, 마지막 세션 2027-12-30) | 2011-01-03\~2027-12-31(세션 4,274개) |

- 파일 머리말에 `calendar_basis`, 생성 방법(`method`, `segments`), 범위(`range_start`·`range_end`), 세션 수, 세션 날짜 목록의 sha256(`sessions_sha256`)을 적습니다. 개장·폐장 시각까지 포함한 파일 전체의 sha256은 `bundle.json`의 `files`가 고정하고, release 빌드와 select가 `bundle.json`을 검증할 때 같이 봅니다.
- 동결 구간 세션의 sha256은 파일을 만들 때와 읽을 때 모두 동결 패널의 세션 목록과 맞춥니다. 2026-06-03·07-17처럼 라이브러리에만 있는 KR 세션도 동결 때처럼 그대로 둡니다.
- **2027-12-31 뒤로 가려면 bundle을 다시 만들어야 합니다.** 채점은 결정일 + 20일이 `range_end`를 넘으면 그 시장을 `calendar_range_exhausted`로 거부합니다(문서에는 사유와 `CalendarRangeExhaustedError`가 남습니다). 그래서 실제로 멈추는 첫 결정일은 2027-12-12입니다. 2027년 11월까지 `build-bundle`을 다시 돌려 `CALENDAR_RANGE_END`를 늘리고(`score_daily.py`), release를 새로 빌드해 배포하십시오. 다시 만든 파일은 동결 구간 세션이 같아야 하므로 같은 검사를 통과해야 합니다.
- select는 아직 US 레이크 `trading_calendar`도 고정합니다. 채점은 이 표를 읽지 않으므로, 이 표가 없어서 US가 `unavailable`이 되는 일은 남아 있습니다(고치지 않았습니다).

### release와 runtime에서 R6가 바꿀 것

- runtime manifest는 `runtime-verified-sj2-20261007-py314.json`을 그대로 씁니다. `exchange_calendars`를 더하지 않습니다. `runtime-market-sector.example.json`은 지웠습니다.
- 검토 목록에 `modeler/src/modeler/scores/**`의 `.py` 전부를 넣습니다.
- bundle(동결 run 산출물과 달력 파일 두 개, 약 4.0MB)은 맥에서 `build-bundle`로 만들어 `--ms-bundle`로 넘깁니다. 같은 동결 run에서 만들면 바이트까지 같습니다(두 번 만들어 `bundle.json` sha256이 `6e274910…`으로 같았습니다. 2026-10-06 맥에서 만든 값은 `6e2749105f172acd01ea485b6efa8cf7dab211e7ad5ff68b10967c4ca12ac88b`입니다).
- 이 변경은 `us_daily.py`를 바꾸지 않아 US native의 code hash에는 영향이 없습니다.


## 다음 한국 종목 모델의 그림자 서빙 (초안 · 서버에는 반영하지 않음, Cronicle 이벤트 없음)

브리핑 서빙과 따로 도는 경로입니다. 브리핑 release(`r20261016`)와 `release_build.JOBS`(모델 셋 고정)는 건드리지 않습니다.
모델 하나를 동결 번들로 매일 채점해 덮어쓰지 않는 기록(`predictions.parquet`, `record.json`, 해시를 잇는 `ledger.jsonl`)만 남깁니다. 형식과 규칙은 `src/modeler/models/_03_kr_next/shadow.py` 머리말에 있습니다.

| 조각 | 위치 |
|---|---|
| 채점·기록·장부 검증 | `modeler.models._03_kr_next.shadow` (`score`, `verify`) |
| release 빌더 | `modeler.models._03_kr_next.shadow_release` (`manifest`, `build`, `verify`) |
| wrapper 초안 | `deploy/prod/bin/kr-next-shadow.sh` |

### release 만들기 (맥, 번들이 동결된 뒤)

1. `python -m modeler.models._03_kr_next.shadow_release manifest --modeler-root <modeler>`가 닫힘 목록(`modeler`의 import 폐쇄)의 sha256 줄을 찍습니다. 사람이 검토해 `--source-manifest` 파일로 저장합니다.
2. `python -m modeler.models._03_kr_next.shadow_release build --modeler-root <modeler> --source-manifest <검토 목록> --bundle <동결 번들> --output <새 디렉터리>`. 출력 경로가 있으면 멈추고, 목록에 없거나 sha256이 다른 파일이 있어도 멈춥니다. `code_sha256`은 상대 경로로 계산해 release를 옮겨도 같습니다(브리핑 release와 다른 점).
3. 서버에서도 `... shadow_release verify --release <디렉터리>`로 같은 검사를 합니다. wrapper가 실행 때마다 부릅니다.

### 제안하는 Cronicle 이벤트 (생성은 사용자 승인 뒤)

| 항목 | 값 |
|---|---|
| 이름 | `market_briefing_kr_next_shadow` (제안) |
| 실행 | 호스트 Python. 스크립트는 `exec <기존 wrapper와 같은 디렉터리>/kr-next-shadow.sh` 한 줄(중단 신호가 wrapper에 닿도록) |
| `memory_limit` | 8GB를 명시합니다. 0이나 비우기는 전역 1GB로 돌아갑니다. 패널 빌드의 서버 메모리는 아직 재지 않았습니다(맥 실측은 아래) |
| 시각 | 평일 07:30 시작. kr-prepare 완료 마커(`prepared/kr/score_date=*/prep_id=<D>/completion.json`, score_date는 아무거나)를 30초마다 파일로만 확인하고 09:20까지 기다립니다. 마커는 "D의 raw 내보내기가 끝났다"는 신호로만 씁니다. t가 쓸 만한지는 `shadow_prepare`가 이 모델의 입력(`daily_ohlcv` 행 수)으로 직접 봅니다. 04:00대 DART chain과 kr-prepare(약 41분), 06:30 fallback(약 07:11까지), 09:30 select, 10:00 run과 겹치지 않습니다 |
| 피할 시간 | 22:50에서 24:00 사이 상태 변경 금지, OpenDART 운영 잡 22:10·23:30·04:00대 |
| 락 | 자기 락 `shadow/locks/kr-next-shadow.lock`만 잡습니다. `kr-prepare.lock`은 기다리거나 잡지 않습니다 |
| 종료 코드 | 0 정상(또는 락 중·휴장), 3 15:00 뒤에 써서 `valid=false`로 남김, 30 마커 없음, 31 패널 없음, 10 설정·release 검증 실패, 12 달력 밖, 33 prepare 단계가 t의 가격 행이 덜 찼다고 본 날(t 가격 종목 수 < 직전 세션의 0.97배, 빠진 날로 두고 `shadow/skips/D=<D>.json`만 남김, 기록 없음. 그 파일이 있는 날은 다시 검사하지 않고 33 — 빠진 날은 확정) |
| 마감 | 쓰기 마감은 D 15:00 KST. 그 전에 쓴 기록만 유효합니다(G-2). 같은 날 재실행은 `D=<D>/attempt-<n>/`에 따로 쌓이고 첫 유효 시도만 셉니다 |

### 아직 없는 것

- **prepare 단계는 만들었습니다** (`shadow_prepare.py`·`views.py`, 브랜치 `kr-next-prepare`). wrapper는 `shadow/panels_in/D=<D>/panel.parquet`이 없고 `SHADOW_PREPARE_CMD`도 없으면 `shadow_prepare run`을 부릅니다. 이 명령은 D날 raw 스냅샷(`SHADOW_RAW_LAKE`, 기본 `$KR_STOCK_DATA_ROOT/kr/raw/raw_postgres`)에서 파생 뷰 넷(`views/D-<D>/`, 쓰기 한 번)을 만들고 신호일 t의 서빙 패널과 `panel_manifest.json`을 씁니다. DuckDB `memory_limit` 기본은 2GB, 스레드 4입니다(`SHADOW_PREPARE_MEMORY_LIMIT`·`SHADOW_PREPARE_THREADS`). 맥 실측(2025-07-30 패널, 4스레드): 한도 6GB는 최대 7.9GB, 4GB는 5.7GB, 2GB는 3.2GB를 쓰고 1GB는 메모리 부족으로 멈춥니다. Cronicle `memory_limit` 8GB 안에 들려고 2GB로 정했고 패널은 6GB와 같습니다. 뷰 빌드는 약 40초, 패널은 약 105초입니다. 뷰 디렉터리는 하루 약 0.3GB씩 늘어나므로 보관 기간은 따로 정해야 합니다.
- 서버 시간·메모리 실측, release 반영, 첫 실행 점검은 사용자와 서버가 필요합니다. 동결(번들 태그) 전에 입력을 쌓지 않습니다.


## P6′의 그림자 서빙 (초안 · 서버에는 반영하지 않음, Cronicle 이벤트 없음)

P6′는 P6에서 재무 입력 마트만 바꾼 모델입니다. 가격·PIT·품질 뷰는 P6와 같은 파일이고, 재무는 PIT 마트 `fin_quarterly_metric_vintage_dlr_v4p`(상폐 종목을 남긴 v3 사실 표 기반)로 바꿨습니다. 위 P6 그림자 경로와 따로 돕니다. release, 루트, 락, 장부, Cronicle 이벤트를 모두 따로 둡니다. P6 쪽 파일은 읽지도 쓰지도 않습니다. 코드는 `src/modeler/models/_04_kr_next_p6prime/`에 있고, 채점과 기록 형식은 P6 코드를 그대로 부릅니다.

| 조각 | 위치 |
|---|---|
| 뷰 폴더 빌드(P6 뷰 복사 + v3 사실 + v4p) | `modeler.models._04_kr_next_p6prime.inputs` (`build_p6prime_views`) |
| prepare(뷰 둘과 서빙 패널) | `modeler.models._04_kr_next_p6prime.shadow_prepare` (`run`, `prepare`) |
| 채점·장부 검증 | `modeler.models._04_kr_next_p6prime.shadow` (`score`, `verify`) |
| release 빌더 | `modeler.models._04_kr_next_p6prime.shadow_release` (`manifest`, `build`, `verify`) |
| 태그 검사 | `modeler.models._04_kr_next_p6prime.tags` |
| wrapper 초안 | `deploy/prod/bin/kr-next-p6prime-shadow.sh` |

### P6와 갈라지는 곳

- **태그가 다릅니다.** 사전등록 태그는 `kr-next-p6prime-frozen`, 번들 태그는 `kr-next-p6prime-bundle-frozen`입니다. 번들 `manifest.json`의 `prereg_tag`가 `kr-next-p6prime-frozen`이 아니면 release 빌드와 `score`가 멈춥니다. P6 번들(`kr-next-frozen`)은 받지 않습니다.
- **release가 서로를 거부합니다.** P6′ release는 스키마가 `kr-next-p6prime-shadow-release.v1`이고 `release.json`에 `"model": "kr-next-p6prime"`이 들어갑니다. P6 `shadow_release verify`는 P6′ release를, P6′ `verify`는 P6 release를 거부합니다.
- **루트가 다릅니다.** `SHADOW_ROOT` 경로에 `p6prime`이 들어 있어야 합니다. 없으면 wrapper가 락을 만들기 전에 종료 코드 10으로 멈춥니다. 기본값은 `/home/whi/apps/market-briefing/shadow_p6prime`입니다. 락은 `locks/kr-next-p6prime-shadow.lock`으로 P6 락과 다른 파일입니다. Python 단계도 `p6prime`이 없는 루트와 장부를 거부합니다.
- **패널은 P6′ 전용입니다.** `panels_in/D=<D>/`에 `panel_manifest.json`과 사이드카 `p6prime_panel.json`이 둘 다 있어야 채점합니다. P6 prepare가 만든 패널은 사이드카가 없어 거부됩니다. 사이드카에는 재무 파일이 v4p라는 사실, 뷰 폴더 manifest 해시, 고정값(pins) 일치 여부가 들어갑니다.
- 기록 형식(`record.json`, `ledger.jsonl`)과 마감(D 15:00 KST), 시도 규칙은 P6와 같습니다. 기록의 `panel_manifest` 안에 `p6prime` 키가 하나 더 들어갑니다. `shadow verify`는 이 키와 P6′ 번들 태그도 확인합니다.

### release 만들기 (맥, P6′ 번들이 동결된 뒤)

P6와 같은 순서입니다. P6′ `manifest`와 `build`는 `--collector-root`도 받습니다.

1. `python -m modeler.models._04_kr_next_p6prime.shadow_release manifest --modeler-root <modeler> --collector-root <collector>`가 닫힘 목록의 sha256 줄을 찍습니다. 사람이 검토해 `--source-manifest` 파일로 저장합니다.
2. `python -m modeler.models._04_kr_next_p6prime.shadow_release build --modeler-root <modeler> --collector-root <collector> --source-manifest <검토 목록> --bundle <P6′ 동결 번들> --output <새 디렉터리>`. 출력 경로가 있으면 멈추고, 번들이 P6′ 번들이 아니어도 멈춥니다. 닫힘 목록의 시작점은 P6′의 `shadow`, `shadow_prepare`, `shadow_release`입니다. 이 셋이 부르는 P6 모듈(`_03_kr_next`의 `shadow`·`shadow_prepare`·`views`·`build_panel`·`shadow_release`)과 v3 사실·v4p 마트 코드가 목록에 같이 들어옵니다.
3. 서버에서도 `PYTHONPATH=<release>/src python -m modeler.models._04_kr_next_p6prime.shadow_release verify --release <디렉터리>`로 같은 검사를 합니다. wrapper가 실행 때마다 부릅니다.

서버의 release 디렉터리는 git 밖에 있습니다. 11-02에 만든 release는 `shadow_release_20261102`이고 `code_sha256`은 `4abd9cfe0e8c85f4a423b56430f579764af2e08956aa55f9ad2e613af029f3fc`입니다.

### 제안하는 Cronicle 이벤트 (생성은 사용자 승인 뒤)

| 항목 | 값 |
|---|---|
| 이름 | `market_briefing_kr_next_p6prime_shadow` (제안) |
| 실행 | 호스트 셸 플러그인. 스크립트는 `exec <기존 wrapper와 같은 디렉터리>/kr-next-p6prime-shadow.sh` 한 줄(중단 신호가 wrapper에 닿도록) |
| `memory_limit` | 10GB를 명시합니다. 0이나 비우기는 전역 1GB로 돌아갑니다. 맥 실측 최대 RSS가 5.41GB라 P6 이벤트(8GB)보다 높게 잡았습니다. 서버 메모리는 아직 재지 않았습니다 |
| 시각 | 평일 07:45 시작. P6 이벤트(07:30, 8GB)와 따로 돕니다. 기다리는 규칙은 P6와 같습니다. kr-prepare 완료 마커(`prepared/kr/score_date=*/prep_id=<D>/completion.json`, score_date는 아무거나)를 30초마다 파일로만 확인하고 `SHADOW_WAIT_UNTIL`(기본 09:20)까지 기다립니다. t가 쓸 만한지는 `shadow_prepare`가 입력(`daily_ohlcv` 행 수)으로 직접 봅니다 |
| 피할 시간 | 22:50에서 24:00 사이 상태 변경 금지, OpenDART 운영 잡 22:10·23:30·04:00대 |
| 락 | 자기 락 `locks/kr-next-p6prime-shadow.lock`만 잡습니다. `kr-prepare.lock`과 P6 락은 기다리거나 잡지 않습니다. 이미 돌고 있으면 "locked"를 남기고 0으로 끝납니다 |
| 종료 코드 | P6 wrapper와 같습니다. 0 정상(또는 락 중·휴장), 2 사용법, 3 15:00 뒤에 써서 `valid=false`로 남김, 10 설정·release 검증 실패(`SHADOW_ROOT`에 `p6prime`이 없을 때 포함), 12 달력 밖, 30 마커 없음, 31 패널·manifest 없음 또는 prepare 실패, 33 t의 가격 행이 덜 찬 날(`skips/D=<D>.json`만 남기고 기록 없음, 빠진 날은 확정) |
| 마감 | 쓰기 마감은 D 15:00 KST. 그 전에 쓴 기록만 유효합니다. 같은 날 재실행은 `D=<D>/attempt-<n>/`에 따로 쌓입니다 |

환경변수는 P6 wrapper와 같습니다(`SHADOW_RELEASE` 필수, `SHADOW_ROOT`, `SERVING_ROOT`, `SHADOW_WAIT_UNTIL`, `SHADOW_POLL_SECONDS`, `SHADOW_PREPARE_CMD`, `SHADOW_RAW_LAKE`, `SHADOW_RAW_SOURCE`, `SHADOW_PREPARE_MEMORY_LIMIT`, `SHADOW_PREPARE_THREADS`, `BOOTSTRAP_PYTHON`). `SHADOW_PREPARE_CMD`가 없으면 `shadow_prepare run`을 부릅니다. 이 명령은 D날 raw 스냅샷에서 P6 뷰(`views_p6/D-<D>/`)와 P6′ 뷰 폴더(`views/D-<D>/`)를 차례로 만들고, t의 서빙 패널과 `p6prime_panel.json`을 씁니다. 완성된 뷰 폴더는 해시가 맞으면 다시 쓰고, manifest 없는 폴더는 죽은 빌드로 보고 다시 만듭니다.

### 맥 리허설과 디스크

- prepare는 212초, 최대 RSS는 5.41GB였습니다(P6는 162.7초, 3.7GB).
- 뷰는 하루 약 0.74GB입니다(P6 뷰와 P6′ 뷰의 합). 보관은 P6 계획을 따라 최근 20세션과 격자일만 남깁니다.

### 아직 없는 것

- 서버 시간·메모리 실측, release 반영, Cronicle 이벤트 생성, 첫 실행 점검은 사용자와 서버가 필요합니다.
- **휴일 CSV를 2027년 12월 중순 전에 늘려야 합니다.** P6′의 뷰 세션 달력은 앵커(스냅샷의 마지막 가격일) 뒤 10세션을 휴일 CSV 안에서 찾아야 합니다(`inputs.py`의 `CALENDAR_SESSIONS_AFTER_ANCHOR = 10`). 묶인 CSV는 2027-12-31까지라서, 그 전에 2028년 휴일을 넣지 않으면 달력을 못 만들어 prepare가 멈춥니다. P6는 1세션만 필요해 더 늦게 걸립니다.
