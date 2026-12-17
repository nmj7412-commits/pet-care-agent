
"""실제 별도 MCP 서버에 연결. 모델·키·임베딩은 사용하지 않음."""
import asyncio
import json
from pathlib import Path
from langchain.mcp import MCPAdapter


def unpack(result):
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        return json.loads(result)
    for block in result:
        if isinstance(block, dict) and block.get("type") == "text":
            return json.loads(block["text"])
    raise ValueError(f"도구 결과 형식 확인 필요: {type(result).__name__}")


async def main():
    async with MCPAdapter(Path(__file__).parent / "mcp_server.py") as adapter:
        tools = {t.name: t for t in await adapter.list_tools()}

        # 1. MCP 도구 목록 확인
        assert set(tools) == {"get_pet", "list_pets"}

        # 2. 정상 반려동물 정보 조회
        out = unpack(await tools["get_pet"].ainvoke({"pet_id": "P001"}))
        assert out["species"] == "고양이"
        assert out["age"] == "8개월"
        assert out["vaccination_status"] == "미완료"
        print("PASS: 정상 반려동물 건강 기록 조회")

        # 3. 존재하지 않는 반려동물 ID
        out = unpack(await tools["get_pet"].ainvoke({"pet_id": "P9999"}))
        assert "error" in out
        print("PASS: 존재하지 않는 반려동물 ID 처리")

        # 4. 다른 보호자의 반려동물 조회 제한
        out = unpack(await tools["get_pet"].ainvoke({"pet_id": "P003"}))
        assert "error" in out
        print("PASS: 다른 보호자의 반려동물 조회 제한")

        # 5. 등록된 반려동물 목록 조회
        listed = await tools["list_pets"].ainvoke({"owner_id": "owner_001"})
        assert "P001" in str(listed)
        assert "P002" in str(listed)
        assert "P003" not in str(listed)
        print("PASS: 보호자별 반려동물 목록 조회")

        # 6. 조회 권한이 없는 보호자 처리
        empty = await tools["list_pets"].ainvoke({"owner_id": "owner_002"})
        assert "P003" not in str(empty)
        print("PASS: 조회 권한이 없는 보호자 처리")

    print("PASS: 실제 MCP 서버 연결 및 도구 테스트 완료")


if __name__ == "__main__":
    asyncio.run(main())
