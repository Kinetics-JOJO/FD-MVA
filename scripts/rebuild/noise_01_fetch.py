# -*- coding: utf-8 -*-
"""noise_01_fetch.py — DEMAND 真实环境噪声下载、解包、许可与哈希清单。

许可（configs/noise_sources_v1.yaml 已审）：DEMAND（CC BY-SA 3.0，
真实办公楼走廊 OHALLWAY / 食堂 PCAFETER 录音，非医院）。HAN 禁用。
要求：保留署名与相同方式共享（ShareAlike）；混合音频仅用于评估，
不在报告/附件中再分发；只能称"真实环境噪声"，禁止医院/临床声学表述。

输出：
  data/noise/demand/{OHALLWAY_16k.zip,PCAFETER_16k.zip}（原始包，保留署名依据）
  data/noise/demand/extracted/<env>/*.wav
  data/processed/rebuild/guard/noise_manifest.json（来源/许可/SHA256 清单）

用法： .venv\\Scripts\\python.exe scripts\\rebuild\\noise_01_fetch.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
NOISE_DIR = LAB / "data" / "noise" / "demand"
OUT = LAB / "data" / "processed" / "rebuild" / "guard"

SOURCES = {
    "demand_ohallway_16k": {
        "canonical_name": "demand_office_hallway_real_noise_nonhospital",
        "url": "https://zenodo.org/records/1227121/files/OHALLWAY_16k.zip?download=1",
        "zip": "OHALLWAY_16k.zip",
        "scene_zh": "真实办公楼走廊环境录音（非医院）",
    },
    "demand_pcafeter_16k": {
        "canonical_name": "demand_office_cafeteria_real_noise_nonhospital",
        "url": "https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1",
        "zip": "PCAFETER_16k.zip",
        "scene_zh": "真实办公楼食堂环境录音（非医院）",
    },
}

LICENSE = {
    "spdx": "CC-BY-SA-3.0",
    "url": "https://creativecommons.org/licenses/by-sa/3.0/",
    "attribution": "DEMAND: Diverse Environments Multichannel Acoustic Noise "
                    "Database, Joachim Thiemann, Nobutaka Ito, Emmanuel Vincent, "
                    "zenodo.org/records/1227121",
    "obligations": ["署名（Attribution）", "相同方式共享（ShareAlike）",
                    "混合音频仅用于评估，不在报告附件中再分发"],
    "claim_boundary": "只能称『真实环境噪声（非医院）』；禁止医院/临床声学表述",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    (NOISE_DIR / "extracted").mkdir(exist_ok=True)
    manifest = {
        "script": "scripts/rebuild/noise_01_fetch.py",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_review": "configs/noise_sources_v1.yaml",
        "license": LICENSE,
        "sources": {},
    }
    for fid, src in SOURCES.items():
        zpath = NOISE_DIR / src["zip"]
        if not zpath.exists():
            print(f"[fetch] {src['url']} ...", flush=True)
            urllib.request.urlretrieve(src["url"], zpath)
        zsha = sha256(zpath)
        # 解包（幂等）
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist()
                     if n.lower().endswith((".wav", ".flac", ".ogg"))]
            z.extractall(NOISE_DIR / "extracted")
        wavs = sorted((NOISE_DIR / "extracted").rglob("*.wav"))
        wavs = [w for w in wavs
                if src["zip"].split("_16k")[0].lower() in str(w).lower()] or wavs
        entries = []
        import soundfile as sf
        for w in wavs:
            info = sf.info(str(w))
            entries.append({"file": str(w.relative_to(LAB)),
                            "sha256": sha256(w),
                            "sample_rate": info.samplerate,
                            "channels": info.channels,
                            "duration_s": round(info.duration, 3)})
        manifest["sources"][fid] = {
            **src, "zip_sha256": zsha, "zip_bytes": zpath.stat().st_size,
            "wavs": entries,
        }
        print(f"[{fid}] zip={zpath.stat().st_size}B sha256={zsha[:16]}… "
          f"wavs={len(entries)} "
          f"dur={sum(e['duration_s'] for e in entries):.1f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "noise_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[manifest] -> {OUT / 'noise_manifest.json'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
