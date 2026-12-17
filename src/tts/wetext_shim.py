# -*- coding: utf-8 -*-
"""轻量中文文本规范化(TN) shim。

以 `wetext` 同接口(Normalizer.normalize)注入 sys.modules, 顶替原生 wetext
(其 Windows 轮 _kaldifst DLL 加载失败)。面向医疗语料: 数字/小数/百分号/℃/
年月日/血压/范围/常用单位读法中文化。
"""
import re

_DIGITS = "零一二三四五六七八九"
_UNITS = ["", "十", "百", "千"]
_BIG_UNITS = ["", "万", "亿"]


def _four_digits_to_zh(num: int) -> str:
    """0-9999 转中文读法(带零处理)。"""
    if num == 0:
        return "零"
    s = ""
    zero_pending = False
    digits = [int(d) for d in str(num)]
    n = len(digits)
    for i, d in enumerate(digits):
        unit = _UNITS[n - 1 - i]
        if d == 0:
            zero_pending = bool(s)
        else:
            if zero_pending:
                s += "零"
                zero_pending = False
            s += _DIGITS[d] + unit
    # 口语: 1x 开头 "十X" -> "十X"(如 15 -> 十五)
    if s.startswith("一十"):
        s = s[1:]
    return s


def int_to_zh(num: int) -> str:
    if num < 0:
        return "负" + int_to_zh(-num)
    if num == 0:
        return "零"
    parts = []
    big = 0
    while num > 0:
        seg = num % 10000
        if seg:
            seg_s = _four_digits_to_zh(seg)
            if parts and seg < 1000:
                seg_s = "零" + seg_s
            parts.insert(0, seg_s + _BIG_UNITS[big])
        elif parts:
            parts.insert(0, "零")
        num //= 10000
        big += 1
    s = "".join(parts)
    s = re.sub("零+", "零", s).strip("零")
    return s


def digits_to_zh_serial(s: str) -> str:
    """逐位读法(年份/编号/电话号码)。"""
    return "".join(_DIGITS[int(d)] for d in s)


def num_str_to_zh(s: str) -> str:
    """数字字符串(可含小数/负号)转中文读法。"""
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    if "." in s:
        ip, fp = s.split(".", 1)
        out = int_to_zh(int(ip)) + "点" + digits_to_zh_serial(fp)
    else:
        out = int_to_zh(int(s))
    return ("负" + out) if neg else out


# 常用医疗单位读法(长的优先匹配)
_UNIT_MAP = [
    ("μmol/L", "微摩尔每升"), ("umol/L", "微摩尔每升"), ("mmol/L", "毫摩尔每升"),
    ("mmHg", "毫米汞柱"), ("mg/kg", "毫克每千克"),
    ("mg", "毫克"), ("μg", "微克"), ("ug", "微克"),
    ("kg", "千克"), ("ml", "毫升"), ("mL", "毫升"),
    ("cm", "厘米"), ("mm", "毫米"), ("g/L", "克每升"),
    ("g", "克"), ("L", "升"), ("h", "小时"),
]


def _normalize_zh(text: str) -> str:
    t = text
    # 血压 130/80 -> 一百三十比八十
    t = re.sub(r"(\d{2,3})\s*/\s*(\d{2,3})(?=\s*(?:mmHg|毫米汞柱|,|，|。|、|$))",
               lambda m: num_str_to_zh(m.group(1)) + "比" + num_str_to_zh(m.group(2)), t)
    # 电话/热线: 长号逐位读 (0571-56089977 / 12393)
    t = re.sub(r"(\d{3,4})-(\d{6,8})",
               lambda m: digits_to_zh_serial(m.group(1)) + "转" + digits_to_zh_serial(m.group(2)), t)
    t = re.sub(r"(?<![\d.])\d{5,}(?![\d.])",
               lambda m: digits_to_zh_serial(m.group(0)), t)
    # 日期 2024年1月2日 / 2024-01-02
    t = re.sub(r"(\d{4})[-年\.](\d{1,2})[-月\.](\d{1,2})日?",
               lambda m: digits_to_zh_serial(m.group(1)) + "年" + num_str_to_zh(m.group(2)) + "月" + num_str_to_zh(m.group(3)) + "日", t)
    # 温度 37.5℃ / 37.5°C
    t = re.sub(r"(\d+(?:\.\d+)?)\s*°?[Cc℃]",
               lambda m: num_str_to_zh(m.group(1)) + "摄氏度", t)
    # 百分比 60% / 10-15%
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:-|~|～)\s*(\d+(?:\.\d+)?)\s*%",
               lambda m: "百分之" + num_str_to_zh(m.group(1)) + "到百分之" + num_str_to_zh(m.group(2)), t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%",
               lambda m: "百分之" + num_str_to_zh(m.group(1)), t)
    # 范围 1-2天 / 3~5次 -> 一到两天
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:-|–|—|~|～)\s*(\d+(?:\.\d+)?)",
               lambda m: num_str_to_zh(m.group(1)) + "到" + num_str_to_zh(m.group(2)), t)
    # 单位(数字紧邻)
    for unit, zh in _UNIT_MAP:
        t = re.sub(r"(\d+(?:\.\d+)?)\s*" + re.escape(unit),
                   lambda m, zh=zh: num_str_to_zh(m.group(1)) + zh, t)
    # 残留裸单位(数字已被上游规则读掉的场景, 如 血压130/80mmHg)
    for unit, zh in _UNIT_MAP:
        t = t.replace(unit, zh)
    # 剩余数字(含小数)
    t = re.sub(r"\d+(?:\.\d+)?", lambda m: num_str_to_zh(m.group(0)), t)
    # 波浪号等
    t = t.replace("~", "到").replace("～", "到")
    return t


class Normalizer:
    """wetext.Normalizer 兼容接口。"""

    def __init__(self, lang: str = "zh", operator: str = "tn", remove_erhua: bool = False, **kw):
        self.lang = lang

    def normalize(self, text: str) -> str:
        if self.lang == "en":
            return text
        return _normalize_zh(text)


def install_shim():
    """把本模块作为 `wetext` 注入 sys.modules。需在 import cosyvoice 之前调用。"""
    import sys
    sys.modules["wetext"] = sys.modules[__name__]
