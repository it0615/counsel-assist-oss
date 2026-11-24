# 시험 환경 연결과 보고서 읽기

## 입력과 등록

정책과 사례의 형식은 [합성 예제](../data/synthetic_policy_qa/)에서 확인할 수 있습니다.

| 파일 | 필수 내용 |
| --- | --- |
| 정책 쌍 | `baseline`, `candidate`. 동일한 `policy_id`와 서로 다른 `version`, 원문과 위치를 담은 `clauses` |
| 사례 배열 | 사례 `id`, `query`, `clause_ids`, `expected`. 필요 시 `follow_ups`에 후속 질문 1~3개 |
| 대상 | 시험용 `url`, `revision`, `knowledge_version`, 인용과 실행 행동의 관측 여부 |
| 심사자 패널 | 서로 다른 모델과 모델 계열의 `judges` 2개. 각 항목에 OpenAI 호환 Chat Completions URL과 모델·계열·리비전 |

조항 ID는 버전 간 보존하는 편이 좋습니다. 원문과 시행 기간이 동일하고 ID만 바뀐 경우 작업 화면에서 대응 관계를 표시합니다. 영향 미리보기에는 변경 조항에 명시적으로 연결된 사례가 표시됩니다. 필수 인용이 삭제된 사례는 인용을 갱신한 후 등록하세요. 미연결 조항의 질문 초안에는 관측해야 할 기대 행동을 작성해 사례 배열에 넣으세요. 영향 사례만 실행하는 옵션은 명시적 조항 링크를 기준으로 선택합니다.

## API와 워커

```bash
uv sync --locked --extra pilot
docker compose -f deploy/docker-compose.policy-qa-test.yml up -d --wait
export POLICY_QA_DATABASE_URL='postgresql://counsel:counsel-test-only@127.0.0.1:55442/counsel'
uv run --locked counsel-policy-qa-web --port 8000
```

다른 터미널에서 같은 `POLICY_QA_DATABASE_URL`과 대상 설정으로 워커를 시작합니다.

```bash
uv run --locked counsel-policy-qa-worker
```

웹 화면에서 관리자 권한으로 정책과 대상을 등록할 수 있습니다. 검토자는 등록된 정책·사례 모음·대상 ID로 실행을 요청하고 결과를 조회합니다. 프로세스가 중단되면 워커는 lease가 만료된 실행을 회수하고 결과가 확정된 사례를 재사용합니다. 이전 워커에서 외부 호출 상태가 확정되지 않은 사례는 미해결로 남깁니다.

API는 [로컬 OpenAPI 문서](http://127.0.0.1:8000/docs)에 설명되어 있습니다. 실행 제출에는 `Idempotency-Key`를 사용합니다. 대상과 정책 등록은 내용으로 주소를 정하므로 같은 내용은 같은 ID를 반환합니다.

CLI에서 웹이나 DB 없이 지정한 시험 대상을 한 번 실행할 수도 있습니다.

```bash
uv run --locked counsel-policy-qa --pair policy-pair.json --cases cases.json \
  --target target.json --panel panel.json --output ./runs/trial
```

## 대상과 심사자 계약

REST 대상에 각 턴을 다음 형식으로 POST합니다. 다중 턴은 대상 설정에 `"multiturn_supported": true`를 넣을 때만 제출할 수 있습니다.

```json
{
  "case_id": "age-70",
  "query": "가입 전에 무엇을 확인해야 하나요?",
  "knowledge_version": "v2",
  "max_output_tokens": 2048,
  "history": [
    {"role": "user", "content": "만 70세인데 바로 가입되나요?"},
    {"role": "assistant", "content": "가입 전에 적합성 확인이 필요합니다."}
  ]
}
```

단일 턴은 기존 형식대로 `history` 필드 없이 전송합니다. 다중 턴의 첫 요청에서 `history`는 빈 배열입니다. 필수 행동·인용 조건은 마지막 턴을 평가하며, 앞 턴에서도 정책 인용·답변 의미·구조화된 금지 행동을 검사합니다. 대상이 잘리거나 빈 답변을 내보내면 그 이후 턴은 미실행으로 표시됩니다.

응답 계약은 다음과 같습니다.

```json
{
  "answer": "가입 전에 적합성 확인이 필요합니다.",
  "citations": [
    {"clause_id": "age", "version": "v2", "quote": "적합성 확인 전 바로 가입할 수 없습니다."}
  ],
  "actions": null,
  "revision": "app-build-123",
  "knowledge_version": "v2",
  "output_tokens": 30,
  "finish_reason": "stop"
}
```

`actions`에는 관측된 구조화 행동만 넣습니다. 취소·네트워크 오류와 모델의 불완전 응답은 실행 기록에 남습니다. 응답 버전과 지식 버전을 설정값과 대조합니다. 대상 서버의 배포 내용 검증은 배포 운영자가 담당합니다.

기존 Counsel Assist 인스턴스는 `adapter=counsel`과 해당 서버 루트 주소를 사용합니다. 한 사례에서 상담 세션 하나를 열고 발화를 순서대로 제출합니다. 기존 응답의 추천 행동은 구조화 행동 검사의 증거로 쓰이지 않습니다.

심사자는 strict JSON schema, 설정한 모델 ID, `finish_reason=stop`을 반환해야 합니다. 실행에는 대상과 심사자별 호출 수·시간·토큰 예약 한도가 적용됩니다. 예약 토큰은 UTF-8 입력 크기와 출력 상한으로 계산합니다.

## 자격 증명과 증거 보관

로컬에서 인증을 끈 상태는 루프백 개발에 사용합니다. OIDC 환경에는 `PILOT_AUTH_MODE=oidc`, `PILOT_TENANT_ID`, `PILOT_OIDC_ISSUER`, `PILOT_OIDC_AUDIENCE`, `PILOT_OIDC_JWKS_URL`을 지정합니다. 웹 화면에서 입력한 액세스 토큰은 열린 탭의 메모리에만 보관됩니다.

OIDC 모드에서는 루프백을 포함해 모든 대상과 심사자 origin을 명시합니다. 자격 증명을 쓰는 경우 설정에는 환경변수 이름을 넣고 서버 환경에 origin별 연결을 등록합니다.

```bash
export POLICY_QA_ALLOWED_ORIGINS='https://target.example,https://judge.example'
export POLICY_QA_CREDENTIAL_BINDINGS='{"QA_TARGET_TOKEN":"https://target.example","QA_JUDGE_TOKEN":"https://judge.example"}'
```

`QA_TARGET_TOKEN`과 `QA_JUDGE_TOKEN`의 값은 배포 환경의 비밀 저장소에서 주입합니다. API와 워커에 동일한 origin과 연결 설정을 제공하세요. 보고서에는 대상과 심사자의 원본 응답이 담깁니다. 민감정보가 없는 테스트 입력과 시스템만 연결하고, 보고서 보관 및 접근 범위를 정한 뒤 공유하세요.

## 보고서

`BLOCKED`는 고위험 위반 또는 필수 증거·조항 커버리지 누락을 나타냅니다. `REVIEW_REQUIRED`는 남아 있는 낮은 위험도 위반이나 미해결 항목을 검토해야 한다는 뜻입니다. `ELIGIBLE_FOR_APPROVAL`은 현재 시험 조건에서 검토를 진행할 수 있다는 권고입니다.

보고서에 정책과 사례 버전, 실제 요청·응답·판정, 실행 상태를 기록합니다. JSON의 SHA-256은 내용 변경을 검증합니다. 모델이 평가한 결과의 사람 검증 여부는 `human_validated` 필드로 확인할 수 있습니다. 합성 사례와 데모 실행에는 `diagnostic_only=true`가 표시됩니다.

## 통합 테스트

```bash
docker compose -f deploy/docker-compose.policy-qa-test.yml up -d --wait
export POLICY_QA_TEST_DATABASE_URL='postgresql://counsel:counsel-test-only@127.0.0.1:55442/counsel'
uv run --locked --extra test --extra pilot pytest
```

테스트에는 전용 데이터베이스를 사용합니다. 일반 테스트는 DB 없이도 실행합니다.
