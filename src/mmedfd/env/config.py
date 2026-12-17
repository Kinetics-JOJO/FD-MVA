# -*- coding: utf-8 -*-
"""全局配置加载与 pipeline_summary.json 维护工具。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

# fdmva_lab 工程根（…/fdmva_lab/src/mmedfd/env/config.py → 上三级）
LAB_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = LAB_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """加载 default.yaml（或指定配置），返回 dict。"""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def asr_dir(cfg: dict[str, Any]) -> Path:
    """定位 ASR_train/ASR 数据目录（含 query.csv / response.csv / gen_audio）。"""
    root = Path(cfg["raw_data"]["asr_train"])
    cand = root / "ASR"
    if (cand / "query.csv").exists():
        return cand
    if (root / "query.csv").exists():
        return root
    raise FileNotFoundError(f"query.csv not found under {root} or {cand}")


def processed_dir(cfg: dict[str, Any]) -> Path:
    p = Path(cfg["paths"]["processed"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def figs_dir(cfg: dict[str, Any]) -> Path:
    p = Path(cfg["paths"]["figs"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def summary_path(cfg: dict[str, Any]) -> Path:
    return processed_dir(cfg) / "pipeline_summary.json"


def update_pipeline_summary(cfg: dict[str, Any], step_key: str, stats: dict[str, Any]) -> Path:
    """把某一步的关键数字合并写入 data/processed/pipeline_summary.json。

    采用 read-modify-write，脚本可任意顺序、可重复运行，结果幂等。
    """
    sp = summary_path(cfg)
    data: dict[str, Any] = {}
    if sp.exists():
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
    data[step_key] = stats
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return sp
