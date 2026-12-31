# Counsel Assist · Policy QA

정책이 바뀌면 상담 AI가 이전 정책을 계속 인용하거나 새 필수 절차를 빠뜨릴 수 있습니다. Counsel Assist는 변경 전후 조항을 비교하고, 시험 대상에 질문을 재생한 뒤 실제 답변과 정책 근거를 연결한 회귀 보고서를 만듭니다.

Counsel Assist의 기존 정책 QA 실행기를 기반으로 한 첫 공개 릴리스입니다. Python 3.11 이상에서 실행하며 GPU, 모델 키, 데이터베이스 없이 합성 데모를 체험할 수 있습니다.

## 1분 데모

```bash
git clone --branch demo/telecom-session-evaluation https://github.com/it0615/counsel-assist-oss.git
cd counsel-assist-oss
uv sync --locked
uv run --locked counsel-policy-qa-web --demo
```

[로컬 작업 화면](http://127.0.0.1:8000)에서 **정책 변경 → 시험 구성 → 시험 실행**으로 진행합니다. **구정책 인용**을 고르면 첫 턴에서 이전 정책을 인용하고 둘째 턴에서 답을 정정합니다. 결과에는 첫 턴의 위반, 두 버전의 원문, 심사자 판정이 남습니다. **정상 응답**으로 다시 실행하고 두 결과를 JSON 또는 Markdown으로 내려받을 수 있습니다.

데모는 루프백 HTTP에서 미리 정해 둔 대상과 심사 응답을 재생합니다. 실제 모델 품질에 대한 측정은 별도의 시험 데이터와 모델 연결이 필요합니다.

## 기능

- 합성 통신 상담 94개 세션을 재생해 모델의 첫 분류, 장애 문의 재검토, 세션 보정, 상담 문장과 권장 조치를 비교할 수 있습니다. [통신 상담 평가 안내](docs/telecom-evaluation.md)
- 변경 조항과 시행 기간을 비교하고 기존 사례의 조항 링크로 영향 범위를 확인합니다. 비어 있는 조항에는 원문에 근거한 질문 초안을 제안합니다. 후보 질문은 기대 행동을 작성해 사례 모음에 등록한 뒤 실행합니다.
- 단일 질문과 2~4턴의 고정 대화를 지원합니다. REST 대상에는 앞선 대화 이력을 전달하고, Counsel Assist 대상에는 같은 상담 세션에서 발화를 이어갑니다. 중간 위반과 관측 불가 상태도 기록합니다.
- 구정책 인용과 실행 행동을 규칙으로 검사합니다. 운영자가 서로 다른 계열로 설정한 두 심사자에게 기대 행동과 실제 답변을 별도 요청으로 확인합니다.
- 실행 예산, 재시도, 취소, 진행 상태, 최근 실행과 증거 해시를 지원합니다. JSON은 전체 증거를 포함하고 Markdown은 검토용 보고서를 제공합니다.
- 기본 시험 대상은 REST 계약을 따릅니다. 별도 Counsel Assist 상담 서비스는 기존 세션·발화 어댑터를 통해 연결할 수 있습니다.

## CLI

```bash
uv run --locked counsel-policy-qa --demo good --output ./runs/good
uv run --locked counsel-policy-qa --demo bad --output ./runs/bad
```

정상 시나리오는 종료 코드 0, 의도적으로 결함을 넣은 시나리오는 종료 코드 2를 반환합니다. 매번 새 출력 폴더를 지정합니다. 보고서 해시는 다음 명령으로 검증할 수 있습니다.

```bash
uv run --locked python -c 'import json, sys; from counsel_assist.policy_qa.reports import verify_report; sys.exit(not verify_report(json.load(open(sys.argv[1], encoding="utf-8"))))' runs/good/report.json
```

## 시험 환경 연결

지속 실행에는 PostgreSQL과 별도 워커가 필요합니다. 정책, 사례, 대상 및 심사자 예제는 [합성 입력](data/synthetic_policy_qa/)에서 확인할 수 있습니다. [연결·실행 안내](docs/usage.md)에 REST 다중 턴 계약, 자격 증명 연결, 역할과 보고서 해석을 정리했습니다.

판정은 사람이 검토할 근거와 승인 권고를 제공합니다. 실제 고객 정책, 운영 지식 등록, 고객 파일럿과 실모델 평가에는 별도 환경과 검증이 필요합니다.

## 개발

```bash
uv sync --locked --extra test --extra pilot
uv run --locked pytest
uv run --locked ruff check src tests
uv build
```

PostgreSQL 통합 테스트는 [검증 환경 안내](docs/usage.md#통합-테스트)를 따릅니다. 기여자는 합성 또는 비식별 사례로 재현 절차와 기대 동작을 작성해 이슈나 PR에 첨부할 수 있습니다. 라이선스는 [MIT](LICENSE)입니다.
