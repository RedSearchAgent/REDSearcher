#!/usr/bin/env bash
# --mode full（默认）从种子实体构建 DAG、获取 Wikipedia 内容并生成问答。
# --mode dag 只构建 DAG。full 和 dag 模式可用 --input（-i）指定种子实体 JSONL 文件。
# --mode qa 从已有 DAG 获取 Wikipedia 内容并生成问答。可用 --dag-dir 指定 DAG 目录，
# 省略时使用配置中的 DAG 存储目录。
# 所有模式均可用 -c（--config_path）指定 YAML 配置文件。相对路径以仓库根目录为准。
#
# 示例（先将 config/config.example.yaml 复制为 config.yaml 并完成配置）：
# ./scripts/run.sh --mode full --input data/seed_test_rare.jsonl -c config.yaml
# ./scripts/run.sh --mode dag --input data/seed_test_rare.jsonl -c config.yaml
# ./scripts/run.sh --mode qa --dag-dir data/dag -c config.yaml

set -euo pipefail

cd -- "$(dirname -- "$0")/.."
exec python src/engine_mp.py "$@"
