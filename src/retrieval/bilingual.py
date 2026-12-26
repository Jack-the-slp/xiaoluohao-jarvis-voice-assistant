"""SLP（言语-听觉-语言康复）中英跨语言检索词扩展模块。

用于在快速关键词/混合检索模式下，支持用户纯中文提问自动命中英文经典原著（books 数据源）：
1. 优先命中内置临床高频中英术语词典（零延迟、零 API 消耗、离线可用）。
2. 若查询含中文且词典未覆盖（仅针对 books 源），可选调用一次极轻量 Gemini 翻译为英文检索关键词。
"""

from __future__ import annotations

import os
import re
from typing import Callable

# 覆盖桌面已导入的 6 本英文经典原著核心主题：
# AVT 听觉口语 / 儿童听力学 / 语言发展 / 语言障碍评估 / SLP 评估手册 / 嗓音治疗
_SLP_ZH_EN_MAP: list[tuple[tuple[str, ...], str]] = [
    # --- 听觉口语与儿童听力学 (AVT / Hearing in Children) ---
    (("听觉口语", "听觉言语", "avt"), "auditory verbal therapy principles AVT"),
    (("十大原则", "十项原则", "核心原则", "原则"), "principles guidelines"),
    (("人工耳蜗", "耳蜗植入", "ci"), "cochlear implant"),
    (("助听器",), "hearing aid amplification"),
    (("听力损失", "听障", "耳聋", "失聪"), "hearing loss deafness hard of hearing"),
    (("感音神经性",), "sensorineural hearing loss"),
    (("传导性听力", "中耳炎", "积液"), "conductive hearing loss otitis media"),
    (("听力筛查", "新生儿听力"), "hearing screening newborn universal"),
    (("纯音测听", "测听"), "pure tone audiometry threshold"),
    (("声导抗", "鼓室图"), "tympanometry immittance acoustic reflex"),
    (("耳声发射", "oae"), "otoacoustic emissions OAE"),
    (("听性脑干", "abr", "诱发电位"), "auditory brainstem response ABR"),
    (("林氏六音", "六音"), "Ling six sound test"),
    (("听觉训练", "听觉发育", "听觉阶梯"), "auditory training listening skills development"),
    (("听觉记忆", "听觉处理"), "auditory memory processing"),
    (("残余听力",), "residual hearing"),
    (("听觉反馈",), "auditory feedback"),
    (("调频系统", "fm系统", "辅听"), "FM system remote microphone assistive listening"),
    (("视觉提示", "读唇", "唇读"), "speechreading lipreading visual cues"),
    (("声学突出", "声学强调", "耳语"), "acoustic highlighting"),
    (("等待时间", "停顿等待"), "wait time pause"),
    (("三明治法", "听觉三明治"), "auditory sandwich"),
    (("家长指导", "家庭指导", "父母参与", "家长培训"), "parent coaching family guidance caregiver"),
    (("听力学", "儿童听力"), "pediatric audiology hearing in children"),
    (("听阈", "分贝", "频率"), "threshold decibel frequency audiogram"),

    # --- 嗓音与嗓音治疗 (The Voice and Voice Therapy) ---
    (("嗓音治疗", "发声治疗", "嗓音康复"), "voice therapy vocal rehabilitation"),
    (("嗓音评估", "发声评估"), "voice evaluation assessment"),
    (("声音嘶哑", "嘶哑", "沙哑"), "hoarseness dysphonia"),
    (("嗓音障碍", "发声障碍"), "voice disorder dysphonia"),
    (("声带小结", "小结"), "vocal fold nodules"),
    (("声带息肉", "息肉"), "vocal fold polyps"),
    (("声带麻痹", "声带瘫痪"), "vocal fold paralysis"),
    (("声带闭合", "声门闭合", "漏气"), "glottal closure breathy breathiness"),
    (("嗓音卫生", "护嗓", "用声习惯"), "vocal hygiene abuse misuse"),
    (("共鸣嗓音", "共鸣治疗", "共鸣"), "resonant voice therapy resonance"),
    (("鼻音过重", "高鼻音", "鼻音"), "hypernasality velopharyngeal resonance"),
    (("哈欠叹气", "哈欠-叹气"), "yawn sigh approach"),
    (("半阻塞声道", "吸管发声", "吹泡泡", "sovt"), "semi occluded vocal tract SOVT straw"),
    (("起音", "硬起音", "软起音"), "glottal attack hard easy onset"),
    (("音调", "基频", "pitch"), "pitch fundamental frequency"),
    (("响度", "音量"), "loudness intensity"),
    (("音质", "嗓音质量"), "vocal quality jitter shimmer"),
    (("呼吸支持", "言语呼吸", "腹式呼吸", "呼吸模式"), "respiratory support breathing phonation"),
    (("发声", "声带", "喉部", "喉镜"), "phonation vocal fold larynx laryngoscopy"),
    (("失声", "心因性嗓音", "功能性嗓音"), "aphonia psychogenic functional voice"),
    (("嗓音疲劳", "用声疲劳"), "vocal fatigue"),
    (("最大发声时间", "mpt"), "maximum phonation time MPT"),
    (("发声效率", "s/z比"), "S/Z ratio phonatory efficiency"),

    # --- 儿童语言评估与发展 (Assessment of Language Disorders / Language Development) ---
    (("语言样本", "自然语言样本"), "language sample analysis LSA"),
    (("平均句子长度", "平均语句长度", "mlu"), "mean length of utterance MLU"),
    (("语言发育", "语言发展"), "language development acquisition"),
    (("语言障碍", "语言迟缓", "发育迟缓"), "language disorder delay impairment DLD"),
    (("语言评估", "语言测试"), "language assessment evaluation"),
    (("标准化测试", "标准化评估", "常模"), "standardized test norm referenced normative"),
    (("标准分", "百分位", "z分数"), "standard score percentile z-score"),
    (("信度", "效度", "敏感度", "特异度"), "reliability validity sensitivity specificity"),
    (("鉴别诊断",), "differential diagnosis"),
    (("早期沟通", "前语言", "共同注意"), "prelinguistic joint attention early communication"),
    (("社会交往", "社会语境", "环境因素"), "social context interaction socioeconomic"),
    (("个体差异",), "individual differences"),
    (("词汇", "表达性词汇", "理解性词汇"), "vocabulary expressive receptive lexicon"),
    (("语法", "句法", "形态"), "syntax grammar morphology morphosyntax"),
    (("语用", "会话", "社交沟通"), "pragmatics discourse social communication"),
    (("叙事", "讲故事"), "narrative storytelling"),
    (("读写能力", "阅读", "语音意识"), "literacy reading phonological awareness"),
    (("双语", "多语", "跨文化"), "bilingual multilingual culturally diverse"),
    (("自闭症", "孤独症", "谱系"), "autism spectrum disorder ASD"),
    (("动态评估",), "dynamic assessment"),
    (("病史采集", "访谈", "问诊"), "case history interview parent report"),

    # --- SLP 通用评估手册 (Shipley & McAfee) ---
    (("口腔机制", "口部机制", "口肌检查", "口颜面"), "oral mechanism examination orofacial"),
    (("构音评估", "构音", "音系", "发音障碍"), "articulation phonology speech sound disorder"),
    (("音系历程", "音系过程", "语音历程"), "phonological process processes"),
    (("前置化", "齿槽化"), "fronting velar alveolar"),
    (("后置化",), "backing"),
    (("塞音化", "爆破化"), "stopping fricative affricate"),
    (("滑音化", "流音滑音化"), "gliding liquid"),
    (("元音化",), "vocalization"),
    (("擦音",), "fricative fricatives"),
    (("塞擦音",), "affricate affricates"),
    (("塞音", "爆破音"), "stop plosive stops"),
    (("送气", "不送气", "清浊"), "aspiration voicing devoicing"),
    (("省略", "脱落", "弱化"), "omission deletion cluster reduction"),
    (("替代", "代换"), "substitution"),
    (("歪曲", "扭曲"), "distortion"),
    (("添加", "增音"), "addition epenthesis"),
    (("最小对立词", "最小对立"), "minimal pairs contrast"),
    (("核心词汇法", "核心词"), "core vocabulary approach"),
    (("周期法", "循环法"), "cycles approach"),
    (("语音清晰度", "构音清晰度", "可懂度"), "intelligibility speech clarity"),
    (("辅音", "声母"), "consonant consonants initial"),
    (("元音", "韵母"), "vowel vowels"),
    (("声调", "四声"), "tone lexical tone"),
    (("腭裂", "唇腭裂"), "cleft palate lip"),
    (("舌系带",), "ankyloglossia tongue tie"),
    (("口腔运动", "口肌训练", "口肌"), "oral motor therapy exercise"),
    (("早期干预", "早期介入"), "early intervention"),
    (("言语失用", "cas"), "apraxia of speech CAS"),
    (("构音障碍", "神经性构音"), "dysarthria motor speech"),
    (("口吃", "流畅性障碍", "不流畅"), "stuttering fluency cluttering"),
    (("吞咽", "喂养", "呛咳"), "dysphagia swallowing feeding"),
    (("失语症", "失语"), "aphasia"),
    (("转诊", "报告撰写", "评估报告", "记录"), "referral diagnostic report documentation"),
    (("筛查",), "screening"),
    (("治疗计划", "干预目标", "目标设定", "目标"), "treatment plan intervention goals"),
    (("评估",), "assessment evaluation"),
    (("治疗", "干预", "训练"), "therapy intervention treatment"),
    (("儿童", "幼儿", "婴儿"), "children pediatric infant toddler"),
]

_HAS_ZH = re.compile(r"[\u4e00-\u9fff]")


def has_chinese(text: str) -> bool:
    return bool(_HAS_ZH.search(text or ""))


def expand_slp_query_dict(query: str) -> list[str]:
    """基于内置 SLP 专业词典提取匹配的英文检索词列表（去重保序）。"""
    q_low = (query or "").lower()
    terms: list[str] = []
    seen: set[str] = set()
    for zh_keys, en_phrase in _SLP_ZH_EN_MAP:
        if any(k.lower() in q_low for k in zh_keys):
            for tok in en_phrase.split():
                t_low = tok.lower()
                if t_low not in seen:
                    seen.add(t_low)
                    terms.append(tok)
    return terms


_GENERIC_EN_TERMS = frozenset(
    {
        "speech", "sound", "disorder", "therapy", "treatment", "assessment",
        "evaluation", "children", "language", "voice", "hearing", "process",
        "processes", "approach", "skills", "development", "guidelines",
        "principles", "intervention", "pediatric", "infant", "toddler",
        "initial", "support", "plan", "goals",
    }
)


def expand_query_for_books(
    query: str,
    llm_translator: Callable[[str], str] | None = None,
    max_terms: int = 8,
) -> tuple[str, list[str]]:
    """为英文原著 books 源生成高特异度增强检索词（优先专业窄词，压低高频泛词噪声）。

    返回: (expanded_query, added_english_terms)
    """
    q = (query or "").strip()
    if not q or not has_chinese(q):
        return q, []

    dict_terms = expand_slp_query_dict(q)
    # 若词典命中少于 2 个词且允许调用轻量翻译，则补一次英文关键词提取
    if len(dict_terms) < 2 and llm_translator is not None:
        try:
            extra = (llm_translator(q) or "").strip()
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}", extra):
                if tok.lower() not in {t.lower() for t in dict_terms}:
                    dict_terms.append(tok)
        except Exception:
            pass

    specific = [t for t in dict_terms if t.lower() not in _GENERIC_EN_TERMS]
    generic = [t for t in dict_terms if t.lower() in _GENERIC_EN_TERMS]
    # 有具体临床术语时优先使用窄词，避免 "speech"/"sound"/"disorder" 拖慢 FTS5
    prioritized = specific if len(specific) >= 2 else (specific + generic)
    selected = prioritized[:max_terms]
    if not selected:
        return q, []
    return f"{q} {' '.join(selected)}", selected
