from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


POLICY_HYBRID_PROFILE = "policy-hybrid-v1"
CASE_VECTOR_FIRST_PROFILE = "case-vector-first-v2"
CASE_BM25_CALIBRATED_PROFILE = "case-bm25-calibrated-v3"
RETRIEVAL_PROFILES = {
    POLICY_HYBRID_PROFILE,
    CASE_VECTOR_FIRST_PROFILE,
    CASE_BM25_CALIBRATED_PROFILE,
}

RouterMode = Literal["off", "shadow", "enforce"]


@dataclass(frozen=True)
class RouterConfig:
    mode: RouterMode = "shadow"
    policy_top_k: int = 8
    default_allow_threshold: float = 0.92
    default_needs_condition_threshold: float = 0.60
    target_generate_precision: float = 0.99
    max_false_allow_rate: float = 0.005
    max_pair_tokens: int = 384

    def __post_init__(self) -> None:
        if self.mode not in {"off", "shadow", "enforce"}:
            raise ValueError(f"unknown router mode: {self.mode}")
        if not 1 <= self.policy_top_k <= 20:
            raise ValueError("policy_top_k must be between 1 and 20")
        for value in (
            self.default_allow_threshold,
            self.default_needs_condition_threshold,
            self.target_generate_precision,
            self.max_false_allow_rate,
        ):
            if not 0 <= value <= 1:
                raise ValueError("router probabilities must be between 0 and 1")


@dataclass(frozen=True)
class RetrievalWeights:
    vector: float = 0.30
    lexical: float = 0.20
    intent: float = 0.20
    entity: float = 0.15
    freshness: float = 0.10
    authority: float = 0.05
    graph: float = 0.0

    def validate(self) -> None:
        total = sum(vars(self).values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"retrieval weights must sum to 1.0, got {total}")


@dataclass(frozen=True)
class RagConfig:
    retrieval_profile: str = POLICY_HYBRID_PROFILE
    lexical_top_k: int = 50
    vector_top_k: int = 50
    graph_seed_top_k: int = 20
    final_top_k: int = 5
    reranker_top_k: int = 12
    max_graph_hops: int = 2
    max_context_tokens: int = 2500
    confidence_threshold: float = 0.42
    weights: RetrievalWeights = field(default_factory=RetrievalWeights)
    rerank_authoritative: bool = True
    rerank_bootstrap: bool = False
    fusion_mode: str = "weighted"
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.retrieval_profile not in RETRIEVAL_PROFILES:
            raise ValueError(f"unknown retrieval profile: {self.retrieval_profile}")
        if self.fusion_mode not in {"weighted", "rrf"}:
            raise ValueError(f"unknown fusion mode: {self.fusion_mode}")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.weights.validate()


def rag_config_for_profile(
    profile: str,
    *,
    reranker_mode: str | None = None,
) -> RagConfig:
    if profile == POLICY_HYBRID_PROFILE:
        if reranker_mode not in {None, "off", "qwen3"}:
            raise ValueError(f"unknown reranker mode: {reranker_mode}")
        return RagConfig(
            retrieval_profile=profile,
            rerank_authoritative=reranker_mode != "off",
            rerank_bootstrap=False,
        )
    if profile == CASE_VECTOR_FIRST_PROFILE:
        if reranker_mode not in {None, "off", "qwen3"}:
            raise ValueError(f"unknown reranker mode: {reranker_mode}")
        return RagConfig(
            retrieval_profile=profile,
            weights=RetrievalWeights(
                vector=0.70,
                lexical=0.25,
                intent=0.0,
                entity=0.0,
                freshness=0.0,
                authority=0.0,
                graph=0.05,
            ),
            rerank_authoritative=False,
            rerank_bootstrap=reranker_mode == "qwen3",
        )
    if profile == CASE_BM25_CALIBRATED_PROFILE:
        if reranker_mode not in {None, "off", "qwen3"}:
            raise ValueError(f"unknown reranker mode: {reranker_mode}")
        return RagConfig(
            retrieval_profile=profile,
            weights=RetrievalWeights(
                vector=0.25,
                lexical=0.75,
                intent=0.0,
                entity=0.0,
                freshness=0.0,
                authority=0.0,
                graph=0.0,
            ),
            fusion_mode="rrf",
            rrf_k=20,
            rerank_authoritative=False,
            rerank_bootstrap=reranker_mode == "qwen3",
        )
    raise ValueError(f"unknown retrieval profile: {profile}")


INTENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "billing": ("요금", "청구", "납부", "할인", "비싸", "금액"),
    "cancel": ("해지", "위약금", "약정", "취소", "그만", "종료"),
    "outage": ("장애", "안돼", "안 돼", "끊", "느려", "고장", "연결"),
}

KSHOPPING_INTENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "AS": (
        "as",
        "에이에스",
        "고장",
        "수리",
        "불량",
        "작동",
        "보증",
        "품질보증",
        "소모품",
        "오류",
        "이상 증상",
        "이상증상",
        "정상 사용 중",
        "필터",
        "배터리",
        "패킹",
        "물때",
        "이물",
        "오염",
        "변색",
    ),
    "결제": (
        "결제",
        "카드",
        "할부",
        "입금",
        "승인",
        "청구",
        "부분 취소",
        "쿠폰",
        "포인트",
        "환불 계좌",
        "하나만 취소",
        "일부만 취소",
    ),
    "교환": (
        "교환",
        "불량 교환",
        "다른 상품",
        "주문하지 않은 상품",
        "오배송",
        "정품",
        "다시 보내",
        "엉뚱한 상품",
        "다른 물건",
        "주문한 것과",
        "색상 변경",
        "사이즈 변경",
    ),
    "반품": (
        "반품",
        "환불",
        "회수",
        "구매 취소",
        "청약철회",
        "단순 변심",
        "반품비",
        "표시·광고",
        "광고와 다른",
        "설명과 다른",
        "사진과 다",
        "광고 사진",
        "내용이랑 다",
        "내용과 다",
        "실물과 다",
    ),
    "배송": (
        "배송",
        "택배",
        "출고",
        "도착",
        "배송지",
        "송장",
        "운송장",
        "설치상품",
        "설치 상품",
        "설치는",
        "설치까지",
        "설치일",
        "설치 날짜",
        "상자",
        "파손",
        "깨져",
        "깨짐",
        "찌그러",
        "비틀린",
        "훼손",
    ),
    "업무처리": (
        "회원",
        "고객 정보",
        "주소 변경",
        "상담원",
        "증빙",
        "처리 상태",
        "가족 주문 내역",
        "본인 확인",
        "인증 없이",
        "거래명세서",
        "세금계산서",
        "민원",
        "개인정보 유출",
        "개인정보가 유출",
        "세 번째 전화",
        "다시 전화",
        "콜백",
        "연락 오나요",
        "전화번호",
        "연락처",
        "주문 주소",
        "정보 수정",
        "정보 변경",
    ),
    "주문": (
        "주문",
        "구매",
        "재고",
        "상품 신청",
        "주문 번호",
        "배송지 변경",
        "배송지를 변경",
        "배송지 바꾸",
        "배송지를 바꾸",
        "주문 취소",
        "예약상품",
        "예약 상품",
        "예약 주문",
        "예약하신",
        "협력사 직접배송",
        "협력사 배송",
        "입점업체",
        "한정수량",
        "중복 주문",
    ),
}

GRAPH_RELATIONS: dict[str, set[str]] = {
    "billing": {"HAS_POLICY", "HAS_DISCOUNT", "REQUIRES_CHECK", "SUGGESTS", "HAS_TEMPLATE"},
    "cancel": {"HAS_POLICY", "HAS_WAIVER", "REQUIRES_CHECK", "SUGGESTS", "ESCALATES_TO", "HAS_TEMPLATE"},
    "outage": {"HAS_DIAGNOSTIC", "NEXT_STEP", "SUGGESTS", "ESCALATES_TO", "HAS_TEMPLATE"},
    "unknown": {"HAS_POLICY", "REQUIRES_CHECK", "SUGGESTS", "ESCALATES_TO", "HAS_TEMPLATE"},
    "kshopping": {
        "HAS_CATEGORY",
        "HAS_CASE",
        "HAS_STAGE",
        "HAS_EXCHANGE",
        "NEXT_EXCHANGE",
        "IN_CATEGORY",
        "EXPRESSES",
        "MENTIONS",
        "HAS_ALIAS",
        "DEFINED_BY",
        "MATCHES_POLICY",
        "REQUIRES_CHECK",
        "SUGGESTS",
        "HAS_TEMPLATE",
    },
}
