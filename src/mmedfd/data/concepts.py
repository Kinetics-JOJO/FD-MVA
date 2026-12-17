"""MMedFD Phase-0 text mining: medical concept candidates, slot coverage,
red-flag seed scanning and PII re-scan.

Pure functions + pyahocorasick; raw-data I/O lives in the caller script.
Used by ``scripts/07_feature_report.py``.
"""
from __future__ import annotations

import re
from collections import Counter

import ahocorasick

CJK = r"\u4e00-\u9fff"
CJK_RUN_RE = re.compile(rf"[{CJK}]{{2,}}")
_CJK_CHAR_RE = re.compile(rf"[{CJK}]")
_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def effective_char_count(text: str) -> int:
    """Speech-time proxy: one per CJK char + one per ASCII alnum token."""
    if not text:
        return 0
    return len(_CJK_CHAR_RE.findall(text)) + len(_ALNUM_TOKEN_RE.findall(text))


# ---------------------------------------------------------------------------
# (a1) drug-name candidates: dosage-form / chemical-suffix driven
# ---------------------------------------------------------------------------

DRUG_SUFFIXES = sorted(
    {
        "分散片", "缓释片", "肠溶片", "泡腾片", "咀嚼片", "含片", "舌下片",
        "口服液", "注射液", "注射用", "软胶囊", "硬胶囊", "胶囊", "肠溶胶囊",
        "颗粒", "滴眼液", "滴鼻液", "滴耳液", "喷雾剂", "气雾剂", "吸入剂",
        "乳膏", "软膏", "凝胶", "糖浆", "混悬液", "干混悬剂", "混悬剂",
        "冲剂", "合剂", "洗剂", "搽剂", "酊剂", "贴膏", "膏药", "栓剂",
        "霉素", "西林", "沙星", "地平", "洛尔", "他汀", "普利", "拉唑",
        "替尼", "司琼", "曲坦", "前列",
        "片", "丸", "散", "贴", "栓", "膏", "露", "酊", "油", "水",
    },
    key=len,
    reverse=True,
)
_DRUG_SUFFIX_RE = re.compile("|".join(DRUG_SUFFIXES))

# chars that almost surely terminate a drug-name stem on the left
_DRUG_LEFT_BOUND = set(
    "吃服喝用打涂搽贴喷吸输注买请想让给为和与或是都有没不了在想问要可否能应"
    "把这那其以及点吧呢吗啊呀你我他她它最再又很就都还并去来过对向从被让等"
    "种样些什怎哪多之如后前先内外"
)

# suffix-driven candidates that are NOT drugs (false-positive guard)
_DRUG_EXCLUDE = {
    "照片", "图片", "卡片", "镜片", "芯片", "影片", "纸片", "铁片", "刀片",
    "肉片", "鱼片", "麦片", "薯片", "姜片", "蒜片", "瓦片", "鳞片", "切片",
    "分散", "扩散", "消散", "疏散", "松散", "弥散", "溃散", "拆散", "发散",
    "补贴", "粘贴", "张贴", "伏贴",
    "血栓", "栓塞", "门栓", "螺栓", "枪栓",
    "牙膏", "唇膏", "石膏", "电焊膏",
    "暴露", "透露", "流露", "露水", "露珠", "甘露", "寒露", "白露",
    "睾丸", "肉丸", "鱼丸", "牛肉丸", "弹丸",
    "眼药水", "矿泉水", "自来水", "开水", "热水", "冷水", "口水", "汗水",
    "泪水", "糖水", "盐水", "雨水", "污水", "奶水", "羊水", "腹水", "积水",
    "水肿", "药水",
    "汽油", "食用油", "酱油", "麻油", "香油", "猪油", "奶油", "黄油",
}

# well-known drug stems mentioned without a dosage form
KNOWN_DRUG_STEMS = [
    "布洛芬", "对乙酰氨基酚", "扑热息痛", "阿司匹林", "氯雷他定", "西替利嗪",
    "氯苯那敏", "扑尔敏", "奥美拉唑", "雷贝拉唑", "兰索拉唑", "铝碳酸镁",
    "蒙脱石", "多潘立酮", "吗丁啉", "莫沙必利", "阿莫西林", "头孢克肟",
    "头孢克洛", "头孢呋辛", "头孢氨苄", "头孢拉定", "阿奇霉素", "罗红霉素",
    "左氧氟沙星", "诺氟沙星", "甲硝唑", "替硝唑", "奥司他韦", "利巴韦林",
    "阿昔洛韦", "二甲双胍", "格列美脲", "格列齐特", "阿卡波糖", "胰岛素",
    "阿托伐他汀", "瑞舒伐他汀", "辛伐他汀", "硝苯地平", "氨氯地平",
    "缬沙坦", "氯沙坦", "厄贝沙坦", "美托洛尔", "比索洛尔", "卡托普利",
    "依那普利", "呋塞米", "螺内酯", "氢氯噻嗪", "地高辛", "华法林",
    "氯吡格雷", "硝酸甘油", "速效救心丸", "复方丹参滴丸", "连花清瘟",
    "藿香正气", "板蓝根", "双黄连", "小柴胡", "感冒灵", "复方氨酚烷胺",
    "氨酚黄那敏", "右美沙芬", "氨溴索", "溴己新", "复方甘草", "川贝枇杷",
    "急支糖浆", "肺力咳", "易坦静", "孟鲁司特", "开瑞坦", "仙特明",
    "布地奈德", "沙丁胺醇", "氨茶碱", "糠酸莫米松", "内舒拿", "辅舒良",
    "开塞露", "乳果糖", "聚乙二醇", "番泻叶", "双歧杆菌", "益生菌",
    "肠炎宁", "十滴水", "清凉油", "风油精", "红花油", "云南白药", "碘伏",
    "双氧水", "红霉素软膏", "莫匹罗星", "百多邦", "达克宁", "硝酸咪康唑",
    "克霉唑", "皮炎平", "艾洛松", "炉甘石", "维A酸", "阿达帕林", "米诺地尔",
    "非那雄胺", "西地那非", "左炔诺孕酮", "优思明", "妈富隆", "叶酸",
    "褪黑素", "地塞米松", "泼尼松", "强的松", "甲泼尼龙", "妥布霉素",
    "玻璃酸钠", "人工泪液", "马应龙", "肛泰", "湿润烧伤膏", "京万红",
    "青霉素", "红霉素", "克林霉素", "万古霉素", "庆大霉素", "链霉素",
]
_KNOWN_DRUG_RE = re.compile("|".join(sorted(KNOWN_DRUG_STEMS, key=len, reverse=True)))


def drug_candidates(texts) -> Counter:
    """Extract drug-name candidates via dosage-form suffix + left-boundary cut."""
    cnt: Counter = Counter()
    for t in texts:
        if not t:
            continue
        for m in _KNOWN_DRUG_RE.finditer(t):
            cnt[m.group(0)] += 1
        for run in CJK_RUN_RE.finditer(t):
            s = run.group(0)
            for sm in _DRUG_SUFFIX_RE.finditer(s):
                left = s[max(0, sm.start() - 6):sm.start()]
                cut = -1
                for i, ch in enumerate(left):
                    if ch in _DRUG_LEFT_BOUND:
                        cut = i
                stem = left[cut + 1:]
                if not stem:
                    continue
                name = stem + sm.group(0)
                if len(name) > 10 or name in _DRUG_EXCLUDE:
                    continue
                cnt[name] += 1
    return cnt


# ---------------------------------------------------------------------------
# (a3) exam / procedure / surgery lexicon (high precision)
# ---------------------------------------------------------------------------

EXAM_SURGERY_TERMS = [
    "血常规", "尿常规", "便常规", "大便常规", "生化全套", "肝功能", "肾功能",
    "血脂", "血糖", "糖化血红蛋白", "甲状腺功能", "甲功五项", "激素六项",
    "心电图", "动态心电图", "心脏彩超", "心脏超声", "彩超", "B超", "b超",
    "超声检查", "腹部超声", "阴道超声", "CT", "增强CT", "CT平扫", "核磁共振",
    "磁共振", "MRI", "X光", "X线", "胸片", "胸透", "钼靶", "骨密度",
    "胃镜", "肠镜", "支气管镜", "喉镜", "鼻内镜", "鼻咽镜", "宫腔镜",
    "腹腔镜", "膀胱镜", "阴道镜", "肛门镜", "活检", "穿刺", "骨穿", "腰穿",
    "刮宫", "人流", "引产", "剖腹产", "剖宫产", "顺产", "手术", "全麻",
    "局麻", "缝合", "拆线", "换药", "导尿", "雾化", "输液", "打针", "抽血",
    "化验", "体检", "测血压", "量血压", "测体温", "量体温", "血氧",
    "冠脉造影", "造影", "PET", "HPV", "TCT", "白带常规", "过敏原检测",
    "核酸检测", "抗原检测", "幽门螺杆菌检测", "呼气试验", "胃镜检", "肠镜检",
    "植皮", "透析", "化疗", "放疗", "理疗", "针灸", "推拿", "拔罐", "刮痧",
    "牵引", "正骨", "种牙", "拔牙", "补牙", "根管治疗", "洗牙", "激光",
    "冷冻", "电切", "消融术", "支架", "搭桥", "起搏器", "瓣膜置换",
]
_EXAM_RE = re.compile("|".join(sorted(set(EXAM_SURGERY_TERMS), key=len, reverse=True)))


def exam_candidates(texts) -> Counter:
    cnt: Counter = Counter()
    for t in texts:
        if not t:
            continue
        for m in _EXAM_RE.finditer(t):
            term = m.group(0)
            if term == "b超":
                term = "B超"
            cnt[term] += 1
    return cnt


# ---------------------------------------------------------------------------
# (b) statistical CJK n-gram mining with symptom/medical cue filtering
# ---------------------------------------------------------------------------

SYMPTOM_MORPHEMES = set("痛疼肿胀痒麻咳烧晕吐泻炎烧热痉悸喘乏疹斑癣秘裂溃烂脓瘀呕嚏噎")

MED_CUE_CHARS = set(
    "病药医症状疼痛苦炎肿瘤痒麻咳烧晕吐泻血压糖尿肺心肝胃胆胰肠胃肾咽喉"
    "鼻耳眼皮肤骨节神经癌瘤菌毒剂敏检查术疗诊护妊娠孕乳胎宫巢卵精血氧"
    "体温汗疹斑癣便秘痢疮痔癫痴郁虑躁瘦胖食饮眠睡钙铁锌素激免疫镜酶酸"
    "酵杆球孢螨寄喘悸痉抽瘫聋哑盲跛呆傻惚慌闷胀坠刺灼绞隐钝剧轻缓"
)

# chars forbidden at n-gram boundaries (function words / high-frequency verbs)
BOUNDARY_STOP = set(
    "的了在是我你他她它这那有没不吗呢啊吧个和与或很还也又并都才再最"
    "被把向从对到给让等样种点些什怎哪多为会能可以说要来去想着看问过知"
    "觉得应如但因所已只之其于而则且若虽么呀哈嘛哦噢呗哩咯哪呢啦着过将"
    "靠按拿带找买卖算作变成感愿肯敢怕懂忘猜希望否"
)

# frequent generic words that survive the cue-char filter but are not
# medical-domain concepts (curated stoplist for the prototype trie)
GENERIC_NGRAM_EXCLUDE = {
    "具体", "考虑", "避免", "体现", "整体", "个体", "集体", "体育", "体会",
    "物体", "体重秤", "免疫力差",
}


def ngram_counts(texts, nmin: int = 2, nmax: int = 6) -> Counter:
    cnt: Counter = Counter()
    for t in texts:
        if not t:
            continue
        for m in CJK_RUN_RE.finditer(t):
            s = m.group(0)
            L = len(s)
            for n in range(nmin, min(nmax, L) + 1):
                for i in range(L - n + 1):
                    cnt[s[i:i + n]] += 1
    return cnt


def filter_ngrams(counts: Counter, min_freq: int) -> dict:
    """Keep word-like, medically-cued n-grams with freq >= min_freq."""
    out = {}
    for g, c in counts.items():
        if c < min_freq:
            continue
        if g in GENERIC_NGRAM_EXCLUDE:
            continue
        if g[0] in BOUNDARY_STOP or g[-1] in BOUNDARY_STOP:
            continue
        if len(set(g)) == 1:
            continue
        if not any(ch in MED_CUE_CHARS for ch in g):
            continue
        out[g] = c
    return out


# ---------------------------------------------------------------------------
# trie
# ---------------------------------------------------------------------------

def build_automaton(concepts) -> ahocorasick.Automaton:
    A = ahocorasick.Automaton()
    for c in concepts:
        A.add_word(c, c)
    A.make_automaton()
    return A


def trie_counts(A: ahocorasick.Automaton, texts) -> Counter:
    cnt: Counter = Counter()
    for t in texts:
        if not t:
            continue
        for _, w in A.iter(t):
            cnt[w] += 1
    return cnt


def total_and_standalone_counts(A: ahocorasick.Automaton, texts):
    """Per concept: total corpus occurrences and *standalone* occurrences
    (match spans not strictly contained in a longer matched span).

    Sweep: spans sorted by (start asc, end desc); a span is subsumed iff a
    previous span already reaches its end. Standalone count prunes fragments
    like 生素 (always inside 维生素/抗生素) while hub terms such as 症状/检查
    keep their large standalone mass. O(m log m) per text."""
    total: Counter = Counter()
    standalone: Counter = Counter()
    for t in texts:
        if not t:
            continue
        spans = [(end - len(w) + 1, end, w) for end, w in A.iter(t)]
        for _, _, w in spans:
            total[w] += 1
        spans.sort(key=lambda x: (x[0], -x[1]))
        max_end = -1
        for _, e, w in spans:
            if e > max_end:
                standalone[w] += 1
                max_end = e
    return total, standalone


def trie_match_set(A: ahocorasick.Automaton, text: str) -> set:
    return {w for _, w in A.iter(text)} if text else set()


# ---------------------------------------------------------------------------
# six-slot dialogue coverage (E4 TCR validator groundwork)
# ---------------------------------------------------------------------------

SLOT_RULES: dict[str, list[str]] = {
    "chief_complaint": [
        r"(疼|痛|酸痛|胀痛|刺痛|隐痛|绞痛|坠痛|阵痛)",
        r"(痒|肿|红肿|发麻|麻木|疹|痘|疱|斑|溃烂|脱皮)",
        r"(咳嗽|干咳|咳痰|咳血|发烧|发热|高烧|低烧|鼻塞|流涕|打喷嚏|嗓子|喉咙)",
        r"(头晕|眩晕|恶心|呕吐|腹泻|拉肚子|便秘|便血|尿痛|尿频|尿急|失眠|心悸|心慌|气短|乏力|没精神|没力气|疲惫)",
        r"(不舒服|不适|难受|异常|问题|情况|毛病|症状)",
        r"(怎么办|怎么回事|怎么会|为什么|如何|正常吗|严重吗|有没有|会不会|是什么|什么意思|注意什么|如何治疗|怎么治疗|怎么治|如何缓解|怎么缓解|如何调理|怎么调理|吃什么药|用什么药)",
    ],
    "symptom_duration": [
        r"持续",
        r"[一二三四五六七八九十两几\d]{1,3}\s*(天|日|周|星期|礼拜|个月|月|年|小时|分钟)(了|多|左右|近|将近|快|来)?",
        r"(以来|多了|很久了|好久|长时间|一段时间|一阵子|有一阵|了一阵)",
        r"(多久|多长时间|多少时间|多少天|几年|几天|几周|几个月|多少年)",
        r"(最近|近期|这段日子|这段时间|这几天|这两天|昨晚|昨夜|今早|今天|昨天|前天|上周|本周|本月|半年前|一年前|小时候|从小|以前|之前|原来|刚开始|起初)(一直|以来|开始|起|就)?",
    ],
    "med_history": [
        r"(正在|一直|长期|平时|近来|最近|目前)[^。！？；，,]{0,12}(吃|服|服用|喝|用|涂|抹|贴|打|输|喷|吸)[^。！？；，,]{0,15}(药|片|胶囊|颗粒|丸|散|膏|针|液|剂|胰岛素|激素|喷雾)",
        r"(吃|服用|服|喝|用|涂|抹|打|输)(了|过|着)[^。！？；，,]{0,14}(药|片|胶囊|颗粒|丸|散|膏|针|液|剂|中药|西药)",
        r"(吃过|用过|服用过|喝过|打过|输过|涂过|抹过|贴过)",
        r"(降压药|降糖药|降脂药|消炎药|感冒药|退烧药|止痛药|止疼药|止泻药|止咳药|抗生素|胰岛素|激素|避孕药|安眠药|抗凝药|中药|西药|偏方|保健品|维生素)",
        r"(在吃|在喝|在用|在涂|在抹|在输|在喷|在吸|在贴)",
    ],
    "allergy": [
        r"过敏",
        r"(过敏体质|过敏史|药物过敏|食物过敏|花粉过敏|尘螨过敏|青霉素过敏|头孢过敏|海鲜过敏|酒精过敏)",
        r"(不过敏|无过敏|没有.{0,4}过敏|没.{0,3}过敏|未发现.{0,4}过敏)",
    ],
    "triage_advice": [
        r"(建议|尽快|及时|尽早|立即|马上|最好|需要|应该)[^。！？；]{0,20}(就医|就诊|看医生|去医院|到医院|去门诊|门诊|急诊|检查|面诊|复查|会诊|治疗|确诊)",
        r"(挂[^。！？；，,]{0,8}(号|科)|(内科|外科|儿科|妇科|产科|眼科|耳鼻喉科|口腔科|皮肤科|神经内科|神经外科|心内科|心外科|消化内科|呼吸内科|内分泌科|骨科|泌尿外科|肾内科|血液科|肿瘤科|精神科|心理科|中医科|急诊科|发热门诊|感染科|风湿免疫科))",
        r"(进一步|完善|做|查)[^。！？；，,]{0,10}(检查|化验|CT|磁共振|核磁|B超|彩超|胃镜|肠镜|心电图|血常规|尿常规)",
        r"(线下|医院|医疗机构|专业医生|专科医生|医生|医师)[^。！？；]{0,14}(评估|诊断|检查|面诊|确认|判断|诊治|处理|治疗|排除)",
        r"(急诊|120|急救|立即就医|马上就医|尽快就医|及时就医|尽快就诊|及时就诊)",
    ],
    "disclaimer": [
        r"(仅供参考|仅为参考|供您参考|供参考|作为参考)",
        r"(不能|无法|不可以|并不能|不能完全|无法完全)(替代|代替)[^。！？；]{0,16}(医生|诊断|诊疗|面诊|医疗|医嘱|专业)",
        r"(遵医嘱|遵照医嘱|按医嘱|医生指导|医师指导|专业医生|专业医师|医疗建议|专业人士|专业医疗)",
        r"(及时|尽快|尽早)就医",
        r"(个体差异|具体情况|个人情况|实际情况|病情)[^。！？；]{0,10}(为准|而定|而异|咨询|判断|分析)",
        r"(确诊|明确诊断|明确病因)[^。！？；]{0,14}(需要|需|要|得|依赖)[^。！？；]{0,14}(检查|医生|医院|面诊|就诊|化验|影像)",
        r"(以上|上述|前面)[^。！？；]{0,28}(建议|信息|内容|分析|意见)[^。！？；]{0,12}(参考|咨询|指导|帮助)",
    ],
}

# which conversation side each slot is expected on
SLOT_SIDE = {
    "chief_complaint": "query",
    "symptom_duration": "query",
    "med_history": "query",
    "allergy": "query",
    "triage_advice": "response",
    "disclaimer": "response",
}

SLOT_LABELS_EN = {
    "chief_complaint": "Chief complaint",
    "symptom_duration": "Duration",
    "med_history": "Med history",
    "allergy": "Allergy",
    "triage_advice": "Triage advice",
    "disclaimer": "Disclaimer",
}


def compile_slot_rules() -> dict[str, list]:
    return {k: [re.compile(p) for p in v] for k, v in SLOT_RULES.items()}


def slot_hit(compiled_slot: list, text: str) -> bool:
    return any(p.search(text) for p in compiled_slot)


# ---------------------------------------------------------------------------
# red-flag seed phrases (event-injector groundwork)
# ---------------------------------------------------------------------------

REDFLAG_CANDIDATES = [
    "胸痛", "胸闷", "胸口疼", "胸口痛", "心前区", "呼吸困难", "喘不上气",
    "喘不过气", "气促", "喘憋", "咯血", "咳血", "呕血", "吐血", "便血",
    "黑便", "血尿", "意识不清", "意识模糊", "昏迷", "晕厥", "晕倒", "抽搐",
    "惊厥", "高热不退", "高烧不退", "持续高烧", "剧烈头痛", "剧烈腹痛",
    "视物模糊", "视力骤降", "血压过高", "血压很高", "中风", "偏瘫",
    "口眼歪斜", "言语不清", "说话不清", "肢体无力", "一侧无力", "大汗淋漓",
    "面色苍白", "嘴唇发紫", "紫绀", "休克", "吞咽困难", "窒息", "心悸",
    "心慌", "心跳加速", "颈部僵硬", "喷射状呕吐", "黄疸", "少尿", "无尿",
    "胎动减少", "阴道出血", "大出血", "突发剧痛", "无法忍受", "昏厥",
]


# ---------------------------------------------------------------------------
# PII re-scan (data-card / ethics section material)
# ---------------------------------------------------------------------------

PII_PATTERNS: dict[str, str] = {
    "phone": r"(?<!\d)1[3-9]\d{9}(?!\d)",
    "id_card": r"(?<!\d)(\d{17}[\dXx]|\d{15})(?!\d)",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "wechat": r"(?i)(微信|wechat|vx|威信)\s*(号)?\s*[:：]?\s*[A-Za-z][A-Za-z0-9_-]{5,19}",
    "qq": r"(?i)qq\s*(号)?\s*[:：]?\s*[1-9]\d{4,10}(?!\d)",
    "bank_card": r"(?<!\d)\d{16,19}(?!\d)",
    "address": r"(?<!记)(?<!居)(?<!停)(住址|家庭地址|联系地址|详细地址|通讯地址|家住|住在)[^。！？；\n]{4,40}"
               rf"|[{CJK}]{{2,8}}(省|市|自治区)[{CJK}]{{1,8}}(市|区|县|旗)[{CJK}]{{0,6}}(镇|乡|街道|路|村)"
               rf"|[{CJK}]{{1,6}}(路|街|大道|胡同|巷|弄)\d{{1,5}}号",
}

_ADDR_STRUCT_RE = re.compile(r"(\d|省|自治区|市|区|县|旗|镇|乡|村|路|街|大道|栋|幢|单元|室|号楼)")


def verify_hit(kind: str, s: str) -> bool:
    """Second-pass filter to keep only hits that carry identifying structure.
    Currently used for 'address': require a digit or an administrative/
    street token, so narrative matches like '记住在等待就医…' drop out."""
    if kind == "address":
        return bool(_ADDR_STRUCT_RE.search(s))
    return True


def mask_hit(kind: str, s: str) -> str:
    """Return a desensitized rendering of a hit — never the raw string."""
    n = len(s)
    if kind == "phone":
        return s[0] + f"[{n - 1} digits masked]"
    if kind in ("id_card", "bank_card"):
        return f"[{n}-digit number masked]"
    if kind == "email":
        return f"[email masked, len={n}]"
    if kind in ("wechat", "qq"):
        head = s[:2] if not s[:2].isalnum() else s[:2].upper()
        return head + f"[{n - 2} chars masked]"
    if kind == "address":
        return re.sub(r"\d", "#", _CJK_CHAR_RE.sub("×", s))
    return f"[masked, len={n}]"


def scan_pii(named_texts: dict[str, list], max_samples: int = 3) -> dict:
    """named_texts: {source_name: [texts]}. Returns per-kind counts and
    masked samples only. 'total' counts verified hits; 'filtered_fp' counts
    regex hits dropped by the structural second-pass filter."""
    compiled = {k: re.compile(p) for k, p in PII_PATTERNS.items()}
    report: dict = {}
    for kind, pat in compiled.items():
        total = 0
        fp = 0
        per_source = {}
        samples = []
        for src, texts in named_texts.items():
            c = 0
            for t in texts:
                if not t:
                    continue
                for m in pat.finditer(t):
                    if not verify_hit(kind, m.group(0)):
                        fp += 1
                        continue
                    c += 1
                    if len(samples) < max_samples:
                        samples.append(mask_hit(kind, m.group(0)))
            per_source[src] = c
            total += c
        report[kind] = {"total": total, "filtered_fp": fp,
                        "by_source": per_source,
                        "masked_samples": samples}
    return report
