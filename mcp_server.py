
"""학생 수정 ④: 반려동물 기본 정보 및 건강 기록 조회 서버.
직접 실행하지 않음. project.py 또는 test_server.py가 실제 MCP 연결로 띄움.
모든 반려동물 정보는 가상 데이터이며 실제 진료·예약 처리는 하지 않음.
"""
from fastmcp import FastMCP

mcp = FastMCP("pet-care-project")

# 가상의 반려동물 건강 기록
PETS = {
    "P001": {
        "owner_id": "owner_001",
        "name": "꼬미",
        "species": "고양이",
        "age": "8개월",
        "vaccination_status": "미완료",
        "last_vaccination_date": "2026-09-15",
        "health_record": "특이사항 없음",
    },
    "P002": {
        "owner_id": "owner_001",
        "name": "모카",
        "species": "강아지",
        "age": "3세",
        "vaccination_status": "완료",
        "last_vaccination_date": "2026-10-10",
        "health_record": "특이사항 없음",
    },
    "P003": {
        "owner_id": "owner_002",
        "name": "나비",
        "species": "고양이",
        "age": "5세",
        "vaccination_status": "완료",
        "last_vaccination_date": "2026-08-20",
        "health_record": "피부 질환 진료 이력",
    },
}

# 서버가 정한 가상 로그인 보호자
SESSION_OWNER = "owner_001"


def lookup(pet_id):
    key = pet_id.strip().upper()
    pet = PETS.get(key)

    if pet is None:
        return {"error": "없는 반려동물 ID", "pet_id": key}

    if pet["owner_id"] != SESSION_OWNER:
        return {"error": "조회할 수 없는 반려동물", "pet_id": key}

    return {"pet_id": key, **pet}


@mcp.tool
def get_pet(pet_id: str) -> dict:
    """반려동물 ID로 이름·종류·나이·예방접종 상태·마지막 접종일·건강 기록을 조회한다."""
    return lookup(pet_id)


@mcp.tool
def list_pets(owner_id: str) -> list[dict]:
    """보호자 ID로 등록된 반려동물의 ID·이름·종류 목록을 조회한다."""
    if owner_id != SESSION_OWNER:
        return []

    return [
        {
            "pet_id": k,
            "name": v["name"],
            "species": v["species"],
        }
        for k, v in PETS.items()
        if v["owner_id"] == owner_id
    ]


if __name__ == "__main__":
    mcp.run(show_banner=False)

