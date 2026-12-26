"""一键端到端演示脚本：清洗去重 → 建本地索引 → 混合检索 + 回源校验 → 推理答复 → 日志回放。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.daily_rebalance import run_rebalance
from src.dbskill.mcp_server import DBSkillRouter
from src.orchestrator.engine import JarvisOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="运行贾维斯 AI 个人助理端到端 Demo")
    parser.add_argument("--mock-models", action="store_true", help="无需 GPU/API Key 的离线快速验证模式")
    parser.add_argument("--query", default="上周三在群里提到的构音评估方案是什么？", help="测试查询语句")
    args = parser.parse_args()

    print("=== 1. 数据清洗、去重、冷热分层与本地索引构建 ===")
    stats = run_rebalance(mock_models=args.mock_models)
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("\n=== 2. 启动只读 dbskill 路由与推理中枢 ===")
    router = DBSkillRouter(mock_models=args.mock_models)
    orchestrator = JarvisOrchestrator(router)
    result = orchestrator.answer(query=args.query, mock_llm=args.mock_models)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 3. 按 request_id 反向回放全链路可观测日志 ===")
    replayed = router.logger.replay(result["request_id"])
    print(json.dumps(replayed, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
