from __future__ import annotations

from counsel_assist.models import KnowledgeEdge, KnowledgeNode
from counsel_assist.rag.store import KnowledgeStore


TENANT = "demo-telco"
VERSION = "v1"


def sample_knowledge(
    tenant_id: str = TENANT,
    version: str = VERSION,
) -> tuple[list[KnowledgeNode], list[KnowledgeEdge]]:
    nodes = [
        KnowledgeNode(id="billing-policy", tenant_id=TENANT, version=VERSION, kind="policy", title="요금 청구 확인 정책", text="청구 금액 문의 시 고객 본인 확인 후 청구서의 기본료, 사용료, 할인 내역을 순서대로 확인한다.", intent="billing", entities=["모바일 요금제"], authority=1, source_uri="demo://billing-policy", source_location="제2조"),
        KnowledgeNode(id="billing-check", tenant_id=TENANT, version=VERSION, kind="check", title="본인 확인", text="고객명과 생년월일로 본인 확인을 진행한다.", intent="billing", authority=1),
        KnowledgeNode(id="billing-action", tenant_id=TENANT, version=VERSION, kind="action", title="청구서 조회", text="당월 청구서의 기본료, 사용료, 할인 내역을 조회한다.", intent="billing", authority=1),
        KnowledgeNode(id="billing-template", tenant_id=TENANT, version=VERSION, kind="template", title="요금 문의 안내 문장", text="정확한 청구 내역을 확인해 드리겠습니다. 먼저 본인 확인 후 기본료와 사용료, 할인 적용 내역을 차례로 살펴보겠습니다.", intent="billing", authority=1),
        KnowledgeNode(id="cancel-policy", tenant_id=TENANT, version=VERSION, kind="policy", title="약정 해지 정책", text="약정 기간 중 해지 시 남은 약정 기간과 할인 반환금을 조회한 뒤 고객에게 근거와 금액을 안내해야 한다.", intent="cancel", entities=["모바일 요금제"], authority=1, source_uri="demo://cancel-policy", source_location="제4조"),
        KnowledgeNode(id="cancel-check", tenant_id=TENANT, version=VERSION, kind="check", title="약정 조회", text="계약 시작일, 약정 종료일, 할인 반환금과 면제 조건을 확인한다.", intent="cancel", authority=1),
        KnowledgeNode(id="cancel-action", tenant_id=TENANT, version=VERSION, kind="action", title="해지 조건 안내", text="위약금과 면제 조건을 조회하고 고객 동의 후 해지 절차를 진행한다.", intent="cancel", authority=1),
        KnowledgeNode(id="cancel-template", tenant_id=TENANT, version=VERSION, kind="template", title="해지 문의 안내 문장", text="해지 조건을 정확히 확인해 드리겠습니다. 약정 종료일과 할인 반환금, 적용 가능한 면제 조건을 먼저 조회하겠습니다.", intent="cancel", authority=1),
        KnowledgeNode(id="outage-policy", tenant_id=TENANT, version=VERSION, kind="policy", title="통신 장애 진단 정책", text="통신 장애 문의는 장애 지역 여부, 단말 재부팅, 네트워크 설정을 순서대로 확인하고 해결되지 않으면 장애 전담 부서로 이관한다.", intent="outage", entities=["모바일 서비스"], authority=1, source_uri="demo://outage-policy", source_location="제7조"),
        KnowledgeNode(id="outage-check", tenant_id=TENANT, version=VERSION, kind="check", title="장애 지역 조회", text="고객 위치와 현재 공지된 지역 장애 여부를 확인한다.", intent="outage", authority=1),
        KnowledgeNode(id="outage-action", tenant_id=TENANT, version=VERSION, kind="action", title="기본 장애 조치", text="단말 재부팅과 네트워크 설정 초기화를 순서대로 안내한다.", intent="outage", authority=1),
        KnowledgeNode(id="outage-escalation", tenant_id=TENANT, version=VERSION, kind="escalation", title="장애 전담 부서 이관", text="기본 조치 후에도 해결되지 않으면 장애 전담 부서로 이관한다.", intent="outage", authority=1),
        KnowledgeNode(id="outage-template", tenant_id=TENANT, version=VERSION, kind="template", title="장애 문의 안내 문장", text="이용에 불편을 드려 죄송합니다. 먼저 현재 위치의 장애 여부를 확인한 뒤 단말과 네트워크 상태를 순서대로 점검하겠습니다.", intent="outage", authority=1),
    ]
    for node in nodes:
        node.tenant_id = tenant_id
        node.version = version
        node.source_type = "company_policy"
        node.evidence_role = "authoritative"
        node.policy_eligible = True
    edges = [
        KnowledgeEdge(source_id="billing-policy", relation="REQUIRES_CHECK", target_id="billing-check"),
        KnowledgeEdge(source_id="billing-policy", relation="SUGGESTS", target_id="billing-action"),
        KnowledgeEdge(source_id="billing-policy", relation="HAS_TEMPLATE", target_id="billing-template"),
        KnowledgeEdge(source_id="cancel-policy", relation="REQUIRES_CHECK", target_id="cancel-check"),
        KnowledgeEdge(source_id="cancel-policy", relation="SUGGESTS", target_id="cancel-action"),
        KnowledgeEdge(source_id="cancel-policy", relation="HAS_TEMPLATE", target_id="cancel-template"),
        KnowledgeEdge(source_id="outage-policy", relation="HAS_DIAGNOSTIC", target_id="outage-check"),
        KnowledgeEdge(source_id="outage-policy", relation="SUGGESTS", target_id="outage-action"),
        KnowledgeEdge(source_id="outage-action", relation="ESCALATES_TO", target_id="outage-escalation"),
        KnowledgeEdge(source_id="outage-policy", relation="HAS_TEMPLATE", target_id="outage-template"),
    ]
    return nodes, edges


async def seed_sample_knowledge(store: KnowledgeStore) -> None:
    nodes, edges = sample_knowledge()
    await store.stage_version(TENANT, VERSION, nodes, edges)
    await store.publish_version(TENANT, VERSION)
