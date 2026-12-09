"""Level 3 guided questions as choices (torch-free).

Every question in app/i18n.py ("icon_q_<group>_<n>") gets a short list of answers suited to it, then "Not sure" and
"Other…" (which opens a free-text field). A question is single choice (radio buttons) or multiple choice (chips).
Answer ids are stable English slugs: they stay selected when the language changes and are what the download names.
The question texts stay in i18n; the answer labels live here, in both languages.
"""
from __future__ import annotations

GROUPS = ("bible", "saint", "myth", "landscape", "daily", "history", "portrait", "still_life", "general")
UNSURE, OTHER = "unsure", "other"

# question id -> (multiple choice?, [(answer id, English, Traditional Chinese)])
QUESTIONS: dict[str, tuple[bool, list[tuple[str, str, str]]]] = {
    "bible_1": (True, [("old_testament", "Old Testament", "舊約"), ("gospels", "Gospels", "福音書"),
                       ("legend", "Apocrypha or legend (e.g. the Golden Legend)", "次經或傳說（如《黃金傳說》）"),
                       ("devotional", "A devotional or liturgical text", "靈修或禮儀文本")]),
    "bible_2": (False, [("own_time", "The artist's own time and place", "藝術家自己的時代與地方"),
                        ("ancient", "The ancient Near East", "古代近東"),
                        ("timeless", "A timeless, idealised setting", "超越時間的理想化場景"),
                        ("mixed", "A mixture of these", "以上的混合")]),
    "bible_3": (True, [("church", "A church or altar", "教堂或祭壇"),
                       ("chapel", "A chapel or confraternity", "禮拜堂或善會"),
                       ("private", "Private devotion at home", "家中的私人敬拜"),
                       ("collector", "A collector or the art market", "收藏家或藝術市場")]),
    "saint_1": (True, [("martyrdom", "An instrument of martyrdom", "殉道的刑具"), ("book", "A book or scroll", "書本或卷軸"),
                       ("animal", "An animal", "動物"), ("habit", "Dress or a religious habit", "服裝或修會會服"),
                       ("halo", "A halo or light", "光環或光芒")]),
    "saint_2": (True, [("namesake", "The patron's name saint", "委託人的主保聖人"),
                       ("place", "Patron of the town or church", "城鎮或教堂的主保聖人"),
                       ("protection", "Protection (illness, plague, travel)", "庇佑（疾病、瘟疫、旅行）"),
                       ("order", "A religious order", "修會")]),
    "saint_3": (False, [("devotion", "Devotion", "敬拜"), ("teaching", "Teaching", "教導"), ("display", "Display", "展示"),
                        ("several", "More than one of these", "不只一種")]),
    "myth_1": (False, [("ovid", "Ovid's Metamorphoses", "奧維德《變形記》"), ("homer_virgil", "Homer or Virgil", "荷馬或維吉爾"),
                       ("other_ancient", "Another ancient author", "其他古代作者"),
                       ("later", "A later retelling", "後世的改寫")]),
    "myth_2": (True, [("moral", "A moral lesson", "道德教訓"), ("allegory", "An allegory", "寓意"),
                      ("nude", "A reason to paint the nude", "描繪裸體的理由"),
                      ("learning", "Learning and prestige", "學識與聲望")]),
    "myth_3": (True, [("love", "Love and desire", "愛情與慾望"), ("power", "Power and rulers", "權力與統治者"),
                      ("virtue", "Virtue and vice", "美德與惡行"), ("none", "None of these", "都不是")]),
    "landscape_1": (False, [("real", "A real, recognisable place", "真實、可辨認的地方"),
                            ("imagined", "An imagined or composed view", "想像或組合而成的景色"),
                            ("idealised", "A real place, idealised", "經理想化的真實地方")]),
    "landscape_2": (False, [("harmony", "In harmony with nature", "與自然和諧"),
                            ("working", "Working or taming the land", "耕作或馴服土地"),
                            ("small", "Small before nature's power", "在自然力量前顯得渺小"),
                            ("no_people", "No people are shown", "畫中沒有人物")]),
    "landscape_3": (True, [("pride", "Pride in a place or country", "對地方或國家的自豪"),
                           ("travel", "Travel or memory", "旅行或回憶"), ("sublime", "The sublime", "崇高感"),
                           ("religious", "A religious meaning", "宗教意涵"), ("decoration", "Decoration", "裝飾")]),
    "daily_1": (False, [("sympathy", "With sympathy", "同情"), ("humour", "With humour", "幽默"),
                        ("moral", "As a moral lesson", "道德勸誡"), ("neutral", "As a neutral record", "中性的記錄")]),
    "daily_2": (False, [("clearly", "Yes, clearly", "是，很明顯"), ("possibly", "Possibly", "可能有"), ("no", "No", "沒有")]),
    "daily_3": (True, [("middle_class", "Middle-class buyers", "中產階級買家"),
                       ("aristocrats", "Aristocratic collectors", "貴族收藏家"),
                       ("exhibition", "A public exhibition (a Salon)", "公開展覽（沙龍）"),
                       ("prints", "Readers of prints or magazines", "版畫或雜誌的讀者")]),
    "history_1": (False, [("victors", "The victors or rulers", "勝利者或統治者"),
                          ("defeated", "The defeated or the victims", "戰敗者或受害者"),
                          ("witnesses", "Ordinary people or witnesses", "平民或目擊者"),
                          ("no_side", "No clear side", "沒有明確立場")]),
    "history_2": (False, [("glorifies", "Glorifies", "頌揚"), ("mourns", "Mourns", "哀悼"), ("criticises", "Criticises", "批評"),
                          ("records", "Records neutrally", "中性記錄")]),
    "history_3": (True, [("commemoration", "Commemoration", "紀念"), ("propaganda", "Propaganda", "宣傳"),
                         ("protest", "Protest or criticism", "抗議或批評"),
                         ("illustration", "A record or illustration", "記錄或插圖")]),
    "portrait_1": (True, [("clothing", "Clothing", "服裝"), ("pose", "Pose and gesture", "姿勢與手勢"),
                          ("setting", "Setting or background", "場景或背景"), ("objects", "Objects or attributes", "物件或持物"),
                          ("inscription", "An inscription or coat of arms", "題字或紋章")]),
    "portrait_2": (False, [("sitter", "Sitter", "像主"), ("family", "Family", "家族"), ("institution", "Institution", "機構"),
                           ("artist", "Artist", "藝術家")]),
    "portrait_3": (True, [("idealised", "Idealised", "理想化"), ("realistic", "Realistic or unflattering", "寫實或不加修飾"),
                          ("psychological", "Psychological insight", "心理刻畫"),
                          ("formal", "Status and formality", "身分與正式感")]),
    "still_life_1": (True, [("vanitas", "Vanitas (death, transience)", "虛空（死亡、短暫）"),
                            ("abundance", "Abundance or wealth", "豐饒或財富"),
                            ("religious", "Religious symbols", "宗教象徵"),
                            ("senses", "The senses or the seasons", "感官或四季"),
                            ("none", "No symbolic meaning", "沒有象徵意義")]),
    "still_life_2": (True, [("trade", "Global trade", "全球貿易"), ("wealth", "Wealth and luxury", "財富與奢華"),
                            ("daily", "Daily life and food", "日常生活與飲食"),
                            ("collecting", "Science or collecting", "科學或收藏")]),
    "still_life_3": (False, [("skill", "A display of skill", "展示技巧"), ("moral", "A moral reminder", "道德提醒"),
                             ("both", "Both", "兩者皆是")]),
    "general_1": (False, [("religious", "Religious", "宗教"), ("myth", "Mythological", "神話"), ("history", "Historical", "歷史"),
                          ("portrait", "A portrait", "肖像"), ("landscape", "A landscape", "風景"),
                          ("daily", "Everyday life", "日常生活"), ("still_life", "A still life", "靜物")]),
    "general_2": (True, [("when", "When it was made", "創作時間"), ("where", "Where", "創作地點"),
                         ("for_whom", "For whom", "為誰而作"), ("nothing", "Nothing yet", "目前還不知道")]),
    "general_3": (True, [("beliefs", "Religious beliefs", "宗教信仰"), ("politics", "Political power", "政治權力"),
                         ("society", "Social life and class", "社會生活與階級"), ("beauty", "Ideas of beauty", "美的觀念"),
                         ("nature", "Nature and science", "自然與科學")]),
}

COMMON = {UNSURE: ("Not sure", "不確定"), OTHER: ("Other…", "其他…")}


def question_ids(group: str) -> list[str]:
    return [f"{group}_{i}" for i in (1, 2, 3)]


def multiple(qid: str) -> bool:
    return QUESTIONS[qid][0]


def options(qid: str) -> list[str]:
    """Answer ids for one question: its own answers, then "Not sure" and "Other…"."""
    return [a for a, _, _ in QUESTIONS[qid][1]] + [UNSURE, OTHER]


def label(qid: str, answer: str, lang: str) -> str:
    zh = lang == "zh"
    if answer in COMMON:
        return COMMON[answer][zh]
    for a, en, zh_label in QUESTIONS[qid][1]:
        if a == answer:
            return zh_label if zh else en
    raise KeyError(f"{qid}: {answer}")


def chosen(qid: str, value, other_text: str, lang: str) -> list[str]:
    """The labels of the chosen answers (value: an answer id, a list of ids or None); "Other…" becomes the text the
    person typed ("Other…" itself when they typed nothing)."""
    ids = [] if value is None else [value] if isinstance(value, str) else list(value)
    out = []
    for a in ids:
        if a == OTHER and other_text.strip():
            sep = "：" if lang == "zh" else ": "
            out.append(f"{label(qid, OTHER, lang).rstrip('…')}{sep}{other_text.strip()}")
        else:
            out.append(label(qid, a, lang))
    return out
