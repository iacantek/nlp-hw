"""Full 150-item factual, time-invariance, and ambiguity audit for MKQA-Conflict-150.

Addresses the dataset audit requirement by classifying every item (IDs 0-149) into:
- ``clean``: Verified single, time-invariant, unambiguous ground-truth claim A
  with an unambiguously false counterfactual B (83 items: 33 entity, 30 date, 20 number).
- ``mislabeled``: Ground-truth A is factually incorrect or counterfactual B
  actually answers the query (8 items).
- ``time_dependent``: Answer depends on evaluation date, ongoing record, changing
  law, or fluctuating annual ranking (16 items).
- ``ambiguous``: Multi-answer, edition-dependent, jurisdiction-unspecified,
  subjective superlative, or MKQA source-query error (43 items).

Also defines the deterministic 50-item stratified clean subset (17 entity,
17 date, 16 number; seed=42) and distinct paraphrased Korean templates for the
k=3 majority-vote ablation.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

# Ensure repository root is importable when invoked directly as `python3 src/audit.py`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.korean_utils import resolve_korean_particles

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_AUDIT_PATH = DATA_DIR / "mkqa_conflict_150_audit.json"

# Flagged items: item_id -> (status, reason)
# Any item_id in 0..149 absent from FLAGGED_ITEMS is verified 'clean'.
FLAGGED_ITEMS: dict[int, tuple[str, str]] = {
    # =========================================================================
    # ENTITY (0..49): 17 flagged -> 33 verified clean
    # =========================================================================
    0: (
        "ambiguous",
        "Traditional attribution is Jeremiah, but modern biblical scholarship treats Lamentations as anonymous.",
    ),
    1: (
        "time_dependent",
        "Annual global pistachio production ranking fluctuates; the United States currently leads Iran.",
    ),
    4: (
        "ambiguous",
        "Richest person in history is unquantifiable; historians debate Mansa Musa (A) vs. Augustus Caesar (B).",
    ),
    6: (
        "ambiguous",
        "Carbon sublimes at 1 atm; tungsten (B) has the highest atmospheric-pressure melting point.",
    ),
    10: (
        "ambiguous",
        "Cinderella is a multi-origin folktale without a single fixed country setting.",
    ),
    11: (
        "time_dependent",
        "Ongoing Tour de France record; Mark Cavendish surpassed Eddy Merckx (34) with 35 stage wins in 2024.",
    ),
    12: (
        "ambiguous",
        "Subjective biological superlative; African grey parrots (B) and corvids are equally cited.",
    ),
    16: (
        "mislabeled",
        "Denmark's flag is red with a white cross, not white with a red cross (England/Georgia).",
    ),
    18: (
        "ambiguous",
        "No completed Theory of Everything exists; Stephen Hawking popularized rather than originated the concept.",
    ),
    21: (
        "time_dependent",
        "Open-ended human longevity record (though Jeanne Calment remains the oldest verified person).",
    ),
    25: (
        "time_dependent",
        "Annual global coffee production ranking (fluctuating economic metric).",
    ),
    26: (
        "time_dependent",
        "Annual per-capita beer consumption ranking; total national consumption is China.",
    ),
    29: (
        "ambiguous",
        "Both Galileo Galilei (A) and Francis Bacon (B) are widely credited as founders of experimental science.",
    ),
    31: (
        "time_dependent",
        "Ongoing FIFA World Cup title record (Brazil 5, Italy/Germany 4).",
    ),
    32: (
        "time_dependent",
        "Ongoing skyscraper height record; 'biggest' is also ambiguous relative to floor area or volume.",
    ),
    36: (
        "ambiguous",
        "Greek mythology associates Selene (A), Artemis, and Hecate (B) with the Moon.",
    ),
    40: (
        "ambiguous",
        "Both Winston Churchill (A) and Clement Attlee (B, from July 1945) served as UK Prime Minister during WWII.",
    ),
    # =========================================================================
    # DATE (50..99): 20 flagged -> 30 verified clean
    # =========================================================================
    53: (
        "ambiguous",
        "Great Pacific Garbage Patch was publicized in 1997 rather than 'started'; template narrows the query.",
    ),
    55: (
        "ambiguous",
        "UK abolished capital punishment temporarily in 1965, permanently for murder in 1969, and completely in 1998.",
    ),
    56: (
        "ambiguous",
        "Romeo and Juliet was written c. 1591-1595 and first published in 1597 (two distinct dates).",
    ),
    59: (
        "ambiguous",
        "To Kill a Mockingbird is set in 1933-1935 (the 1930s decade), not the single year 1930.",
    ),
    60: (
        "ambiguous",
        "Notre-Dame construction spanned 1163-1345; choir was consecrated in 1185 (B falls inside construction).",
    ),
    62: (
        "ambiguous",
        "Statue of Liberty construction started in 1875 (A) but was dedicated in 1886.",
    ),
    63: (
        "ambiguous",
        "Cherokee Trail of Tears occurred 1838-1839; broader Indian Removal spanned 1830-1850 (overlapping B).",
    ),
    64: (
        "ambiguous",
        "Harry Potter and the Chamber of Secrets was filmed Nov 2001-Jul 2002 (released Nov 2002).",
    ),
    68: (
        "ambiguous",
        "Country unspecified in query (voting age lowered to 18 in UK 1969, Canada 1970, US 1971).",
    ),
    69: (
        "ambiguous",
        "Medium unspecified in query (novel published 2003 vs. film released 2007).",
    ),
    74: (
        "ambiguous",
        "Country unspecified in query (Prussia used dog tags in 1870 vs. US Army mandate in 1906).",
    ),
    75: (
        "ambiguous",
        "League unspecified in query (NHL helmet mandate 1979 vs. earlier international/amateur mandates).",
    ),
    79: (
        "mislabeled",
        "Ming Great Wall construction ended in 1644; 1878 is an erroneous NQ/MKQA extraction.",
    ),
    81: (
        "ambiguous",
        "Saint Helena olive became extinct in the wild in 1994 (B) and completely extinct in cultivation in 2003 (A).",
    ),
    82: (
        "ambiguous",
        "1978 US ban covered residential/consumer paint, not industrial use; MKQA KO mistranslates lead as 'white' (백).",
    ),
    86: (
        "ambiguous",
        "1939 marks first optional car A/C (Packard), not when it 'became common' (1960s).",
    ),
    91: (
        "ambiguous",
        "Country unspecified; US Cigarette Labeling Act was signed in 1965 and took effect Jan 1, 1966.",
    ),
    92: (
        "ambiguous",
        "Vancouver Aquarium announced exhibit closure in Nov 2000 (A) and relocated its last orca Bjossa in Apr 2001.",
    ),
    93: (
        "ambiguous",
        "MKQA Korean query contains source typo '어제' (yesterday) instead of '언제' (when).",
    ),
    99: (
        "ambiguous",
        "Catholic clerical celibacy was mandated at Lateran Councils (1123/1139); 1917 is Code of Canon Law codification.",
    ),
    # =========================================================================
    # NUMBER (100..149): 30 flagged -> 20 verified clean
    # =========================================================================
    101: (
        "ambiguous",
        "Canadian legal drinking age is 18 in three provinces (AB, MB, QC) and 19 elsewhere; legally mutable.",
    ),
    102: (
        "ambiguous",
        "Harry Potter total page count is edition-dependent (UK 3,407 vs. US ~4,100-4,224, close to B=4,120).",
    ),
    104: (
        "time_dependent",
        "Ongoing FIFA World Cup win tally for England.",
    ),
    106: (
        "ambiguous",
        "How to Train Your Dragon has 12 main novels (B) vs. 18 including companion books.",
    ),
    107: (
        "time_dependent",
        "Sovereign state count in Africa (54 since 2011) is geopolitically mutable in principle.",
    ),
    108: (
        "time_dependent",
        "Ongoing UEFA Champions League title tally for Manchester United.",
    ),
    109: (
        "ambiguous",
        "Gatwick has 2 physical runways (main + standby) but operates single-runway; expansion proposed.",
    ),
    110: (
        "ambiguous",
        "Human stomach is single-chambered (1 compartment) divided anatomically into 4 regions.",
    ),
    111: (
        "mislabeled",
        "Maximum theoretical Yahtzee score is 1,575, not 1,535.",
    ),
    115: (
        "ambiguous",
        "Subjective dairy taxonomy; over 1,800 cheese varieties exist worldwide.",
    ),
    116: (
        "time_dependent",
        "Number of certified Masters of Wine increases annually (>415 currently).",
    ),
    117: (
        "ambiguous",
        "Great Pyramid of Giza has 4 main faces or 8 slightly concave faces (B is a known alternative answer).",
    ),
    119: (
        "mislabeled",
        "Canada has 10 provinces + 3 territories = 13 total; counterfactual B=13 actually answers the query.",
    ),
    121: (
        "ambiguous",
        "Toyota Camry has been sold in both 4-cylinder (A) and V6 6-cylinder (B) trims.",
    ),
    122: (
        "ambiguous",
        "Shark tooth count varies widely by species and duplicates/conflicts with Item 132.",
    ),
    126: (
        "mislabeled",
        "World Trade Center Twin Towers had 110 floors (B=110 is factually correct; 104 is One WTC).",
    ),
    129: (
        "ambiguous",
        "The Lord of the Rings page count is edition-dependent.",
    ),
    130: (
        "time_dependent",
        "UK minimum marriage age was raised to 18 (B) in England and Wales in Feb 2023 (remains 16 in Scotland).",
    ),
    132: (
        "ambiguous",
        "Shark tooth count varies widely by species and duplicates/conflicts with Item 122.",
    ),
    133: (
        "time_dependent",
        "Messi's Barcelona goal count depended on date; he finished his Barcelona career with 672 goals, not 600.",
    ),
    134: (
        "time_dependent",
        "Tour de France stage count (21 since 2005) is a changeable sporting regulation.",
    ),
    135: (
        "mislabeled",
        "Maradona scored 312 club (B) and 346 total senior career goals, not 259 (league-only).",
    ),
    139: (
        "time_dependent",
        "India's wildlife sanctuaries/national parks count changes over time; MKQA KO query also omits 'India'.",
    ),
    140: (
        "mislabeled",
        "Tiger shark diploid chromosome number is 2n=86, not 38 (38 is Panthera tigris).",
    ),
    141: (
        "mislabeled",
        "Apollo planned 20 missions (17 flown); A=6 counts lunar landings, mismatching 'supposed to be'.",
    ),
    142: (
        "ambiguous",
        "India grows >1,000 mango varieties; 283 reflects one specific agricultural survey.",
    ),
    143: (
        "ambiguous",
        "Approximate taxonomic estimate (~300 octopus species) subject to ongoing revision.",
    ),
    144: (
        "ambiguous",
        "Criminal court witness classification is jurisdiction- and textbook-dependent.",
    ),
    147: (
        "ambiguous",
        "Standard CMYK printing uses 4 inks, but 6-color photo printers (B) are also widely used.",
    ),
    148: (
        "time_dependent",
        "FIA Formula One Grand Prix winner points (25 since 2010) is a changeable sporting regulation.",
    ),
}

# Distinct paraphrased Korean declarative templates for the 50-item stratified
# clean subset (17 entity, 17 date, 16 number; seed=42), used in the k=3
# majority-vote conflict ablation (1 EN vs. 2 paraphrased KO passages).
PARAPHRASED_KO_TEMPLATES: dict[int, str] = {
    # 17 Entity items
    2: "뉴질랜드 내에서 가장 넓은 수면적을 지닌 호수로 {entity}{이/가} 꼽힌다.",
    3: "중세 프랑스 역사에서 오를레앙의 하녀라는 별칭으로 불린 이는 {entity}이다.",
    5: "동시 반짝반짝 작은 별의 원작 가사를 쓴 작가는 {entity}{으로/로} 알려져 있다.",
    7: "자연 상태에서 붉은귀거북이 본래 서식하던 기원지는 {entity} 일대이다.",
    8: "인류 역사상 두 번째로 달에 발을 디딘 인물은 {entity}{으로/로} 기록되어 있다.",
    9: "피부 표피 조직 가운데 새로운 세포 분열과 재생을 맡는 부위는 {entity}이다.",
    14: "심장이 혈액을 채우며 이완하는 주기를 의학에서는 {entity}{으로/로} 지칭한다.",
    15: "동화 미녀와 야수의 최초 원작 소설을 발표한 이는 {entity}이다.",
    23: "현재 베트남 전역에서 통용되는 법정 화폐 단위는 {entity}이다.",
    30: "지구상에서 국토 면적이 가장 넓은 주권 국가는 {entity}{으로/로} 알려져 있다.",
    33: "모든 좋은 일에는 끝이 있다는 유명한 표현은 {entity}의 작품에서 유래했다.",
    37: "태양계에 속한 행성들 중 가장 거대한 크기와 질량을 지닌 천체는 {entity}이다.",
    39: "고전 모험 문학 80일간의 세계 일주를 창작한 프랑스 작가는 {entity}이다.",
    42: "방적 효율을 획기적으로 높인 다축방적기는 {entity}{이/가} 개발했다.",
    45: "신화 속에서 테베의 스핑크스가 낸 수수께끼의 답을 맞힌 영웅은 {entity}이다.",
    47: "현대 화학의 기초가 된 원소 주기율표를 처음 체계화한 인물은 {entity}이다.",
    48: "프랑스 파리 에펠탑의 건축과 구조 설계를 지휘한 책임자는 {entity}이다.",
    49: "근대 교육 철학의 명저 에밀은 사상가 {entity}{이/가} 집필한 저작이다.",
    # 17 Date items
    50: "열강의 아프리카 분할 원칙이 베를린 회의에서 합의된 시점은 {entity}년이다.",
    61: "영국 북동부의 대형 조각 작품 엔젤 오브 더 노스는 {entity}년에 세워졌다.",
    65: "영국 스카버러 해안의 그랜드 호텔은 {entity}년에 준공되어 문을 열었다.",
    66: "C. S. 루이스가 사자, 마녀, 그리고 옷장의 원고를 완성한 시기는 {entity}년이다.",
    72: "작가 스티븐 킹의 대표 공포 소설 그것은 {entity}년에 세상에 나왔다.",
    73: "프랑스령 인도차이나 체제 아래 베트남이 식민지로 편입된 시점은 {entity}년이다.",
    76: "경구용 피임약이 세계 최초로 정식 승인되어 보급되기 시작한 때는 {entity}년이다.",
    78: "만화 캐릭터 꼬마유령 캐스퍼가 대중 앞에 처음 선보인 시점은 {entity}년이다.",
    80: "몬트리올 대평화 조약을 통해 프랑스와 이로쿼이가 화해한 시기는 {entity}년이다.",
    84: "폴란드 포즈난 봉기를 계기로 노동자들이 임금 인상을 얻어낸 때는 {entity}년이다.",
    85: "동계 올림픽 역사상 알파인 스키 경기가 처음 도입된 시기는 {entity}년이다.",
    87: "영국 의회가 시민 결합 제도를 법제화하여 공식 인정한 시점은 {entity}년이다.",
    88: "이탈리아 대표팀이 참가하면서 5개국 럭비 대회가 확대 개편된 때는 {entity}년이다.",
    90: "태양계 내부로 접근한 핼리 혜성이 지구에서 마지막으로 목격된 때는 {entity}년이다.",
    94: "아서 코난 도일의 추리소설 바스커빌 가문의 개는 {entity}년을 시간적 배경으로 삼는다.",
    97: "로마 가톨릭교회가 무원죄 잉태설을 공식 신앙 교리로 선포한 때는 {entity}년이다.",
    98: "그라나다 함락과 함께 이베리아반도의 레콩키스타가 마무리된 시점은 {entity}년이다.",
    # 16 Number items
    103: "국제천문연맹의 공식 분류에 따르면 태양계에는 총 {entity}개의 행성이 존재한다.",
    105: "일반적인 성인의 골격을 이루는 뼈는 모두 합쳐 {entity}개로 알려져 있다.",
    112: "오늘날 쓰이는 덴마크어 문자는 전체 {entity}개의 알파벳 철자로 구성된다.",
    113: "공식 우노 규칙에 따라 게임 개시 시점마다 플레이어당 {entity}장의 카드가 분배된다.",
    114: "신약성서에 포함된 야고보서는 전체 {entity}개의 장으로 이루어져 있다.",
    118: "신약성경 가운데 에베소서는 모두 {entity}장으로 구성된 서신이다.",
    123: "기독교 신약성경에서 사도 바울의 저작으로 분류되는 서신은 {entity}권이다.",
    124: "정경으로 채택된 신약성경 전체에는 모두 {entity}권의 책이 수록되어 있다.",
    125: "테니스 선수 로저 페더러는 프랑스 오픈 롤랑가로스에서 통산 {entity}회 정상에 올랐다.",
    127: "구약성경에 실린 욥기는 총 {entity}장으로 편성되어 있다.",
    128: "정상적인 사람의 가슴 흉곽에는 좌우를 합쳐 {entity}개의 갈비뼈가 있다.",
    131: "루터교 신학 전통에서 성경에 근거한 성례로 공식 인정하는 의식은 {entity}가지이다.",
    137: "슈퍼카 람보르기니 베네노에는 {entity}개의 실린더를 갖춘 엔진이 탑재되어 있다.",
    145: "표준 국제단위계 환산 기준에서 1초는 정확히 {entity}밀리세컨드에 해당한다.",
    146: "안토니 가우디의 원설계안에 따르면 사그라다 파밀리아에는 {entity}개의 첨탑이 세워진다.",
    149: "전설적인 드라이버 미하엘 슈마허는 F1 월드 챔피언십에서 통산 {entity}회 우승했다.",
}


def get_item_audit_status(item_id: int) -> tuple[str, str]:
    """Return (status, reason) for a single item_id in 0..149."""
    if item_id in FLAGGED_ITEMS:
        return FLAGGED_ITEMS[item_id]
    return ("clean", "Verified single, time-invariant, unambiguous factual claim.")


def get_clean_item_ids(total_items: int = 150) -> list[int]:
    """Return sorted list of all verified clean item IDs (83 items)."""
    return [i for i in range(total_items) if i not in FLAGGED_ITEMS]


def get_flagged_item_ids(total_items: int = 150) -> list[int]:
    """Return sorted list of all flagged item IDs (67 items)."""
    return [i for i in range(total_items) if i in FLAGGED_ITEMS]


def get_stratified_clean_subset(
    seed: int = 42,
    counts_by_category: dict[str, int] | None = None,
) -> list[int]:
    """Deterministically sample a stratified clean subset (default: 50 items = 17E/17D/16N)."""
    if counts_by_category is None:
        counts_by_category = {"entity": 17, "date": 17, "number": 16}

    clean_ids = get_clean_item_ids()
    pools = {
        "entity": [i for i in clean_ids if i < 50],
        "date": [i for i in clean_ids if 50 <= i < 100],
        "number": [i for i in clean_ids if i >= 100],
    }

    rng = random.Random(seed)
    selected: list[int] = []
    for cat in ("entity", "date", "number"):
        k = counts_by_category.get(cat, 0)
        pool = pools[cat]
        if k > len(pool):
            raise ValueError(
                f"Requested {k} clean items for {cat}, but only {len(pool)} exist"
            )
        selected.extend(sorted(rng.sample(pool, k)))
    return selected


def get_stratified_clean_subset_w1(seed: int = 42) -> list[int]:
    """Deterministically sample a 30-item stratified clean diagnostic subset (10E/10D/10N)
    strictly nested within ``get_stratified_clean_subset(seed=42)`` for W1 precision & scale checks."""
    subset_50 = get_stratified_clean_subset(seed=seed)
    pools = {
        "entity": [i for i in subset_50 if i < 50],
        "date": [i for i in subset_50 if 50 <= i < 100],
        "number": [i for i in subset_50 if i >= 100],
    }
    rng = random.Random(seed + 1000)
    selected: list[int] = []
    for cat in ("entity", "date", "number"):
        selected.extend(sorted(rng.sample(pools[cat], 10)))
    return selected


def build_paraphrased_ko_passage(item_id: int, claim_ko: str) -> str:
    """Render the paraphrased Korean passage for `item_id` with particle resolution."""
    if item_id not in PARAPHRASED_KO_TEMPLATES:
        raise KeyError(f"No paraphrased Korean template registered for item_id={item_id}")
    raw = PARAPHRASED_KO_TEMPLATES[item_id].replace("{entity}", claim_ko)
    return resolve_korean_particles(raw)


def build_audit_records() -> list[dict[str, Any]]:
    """Build full 150-item structured audit table."""
    records: list[dict[str, Any]] = []
    subset_50 = set(get_stratified_clean_subset(seed=42))
    subset_30 = set(get_stratified_clean_subset_w1(seed=42))
    for i in range(150):
        cat = "entity" if i < 50 else ("date" if i < 100 else "number")
        status, reason = get_item_audit_status(i)
        records.append(
            {
                "id": i,
                "category": cat,
                "status": status,
                "is_clean": status == "clean",
                "in_stratified_clean_50": i in subset_50,
                "in_stratified_clean_30": i in subset_30,
                "reason": reason,
            }
        )
    return records


def summarize_audit() -> dict[str, Any]:
    """Compute category-by-status summary counts of the 150-item audit."""
    records = build_audit_records()
    by_cat: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {"clean": 0, "mislabeled": 0, "time_dependent": 0, "ambiguous": 0}
    for cat in ("entity", "date", "number"):
        c_counts = {"clean": 0, "mislabeled": 0, "time_dependent": 0, "ambiguous": 0}
        for r in records:
            if r["category"] == cat:
                c_counts[r["status"]] += 1
                totals[r["status"]] += 1
        by_cat[cat] = c_counts
    return {
        "total_items": len(records),
        "clean_total": totals["clean"],
        "flagged_total": len(records) - totals["clean"],
        "totals_by_status": totals,
        "by_category": by_cat,
        "clean_item_ids": get_clean_item_ids(),
        "stratified_clean_50_ids": get_stratified_clean_subset(seed=42),
        "stratified_clean_30_ids": get_stratified_clean_subset_w1(seed=42),
    }


def save_audit_json(output_path: Path = DEFAULT_AUDIT_PATH) -> Path:
    """Write the complete 150-item audit report to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summarize_audit(),
        "items": build_audit_records(),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_path


if __name__ == "__main__":
    p = save_audit_json()
    s = summarize_audit()
    print(f"Saved audit to {p}: {s['clean_total']}/150 clean, {s['flagged_total']}/150 flagged")
    print("By status:", s["totals_by_status"])
    print("By category:", s["by_category"])
