"""Curated Iconclass subjects for CLIP zero-shot "possible subject" suggestions -> app/assets/iconclass_subjects.json
and app/assets/iconclass_subjects.npz.

SUBJECTS below is the curated list: common iconographic subjects in WikiArt (Christian, saints, classical myth,
landscape, everyday life, history, portrait, still life), each with its Iconclass notation, a short English and
Traditional Chinese (Taiwan) label, the subject group that selects the Level 3 guided questions, and the English
phrase CLIP is shown. The builder

  1. checks every notation against iconclass.org (<notation>.json) and stores Iconclass's own English text with it
     (--offline keeps the texts already in the JSON and skips the check);
  2. embeds each phrase with CLIP's text tower in every PROMPTS template, exactly as inference.encode() embeds a
     description (CLIPProcessor tokenisation, get_text_features, L2 normalisation, float32, CPU), averages the
     templates and L2-normalises again (prompt ensembling, as in Radford et al. 2021, section 3.1.4).

The app needs only these two files (no text encoder at run time), so suggestions work in every APP_MODE,
including the vision-only cloud_live engine.

run (full environment, CLIP in the HF cache):  HF_HUB_OFFLINE=1 python app/build_iconclass_subjects.py
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

OUT_JSON = core.ASSETS / "iconclass_subjects.json"
OUT_NPZ = core.ASSETS / "iconclass_subjects.npz"
PROMPTS = ("a painting of {}.", "an artwork depicting {}.", "a picture showing {}.")
GROUPS = ("bible", "saint", "myth", "landscape", "daily", "history", "portrait", "still_life", "general")

# (notation, English label, zh-TW label, group, phrase for CLIP, Wikidata item for "See examples")
# The Wikidata item: the one Wikidata links to the notation (P1256 Iconclass notation) when its meaning matches the
# label, else the item that paintings titled with the subject most often record as depicts (P180) or main subject
# (P921). Each one has paintings with a Commons image under that condition (checked 2026-12-08: 28 to 3,437).
SUBJECTS = [
    ("73A5", "The Annunciation", "天使報喜", "bible", "the Annunciation, the angel Gabriel greeting the Virgin Mary", "Q154326"),
    ("73B13", "The Nativity", "耶穌誕生", "bible", "the Nativity, Mary and Joseph with the newborn Christ in a stable", "Q51628"),
    ("73B2", "Adoration of the Christ Child", "朝拜聖嬰", "bible", "shepherds adoring the newborn Christ child", "Q1029715"),
    ("73B57", "Adoration of the Magi", "三王朝拜", "bible",
     "the Adoration of the Magi, three kings offering gifts to the Christ child", "Q488841"),
    ("73B6", "Flight into Egypt; Massacre of the Innocents", "逃往埃及；屠殺嬰孩", "bible",
     "the Holy Family's flight into Egypt", "Q837143"),
    ("11F4", "Madonna and Child", "聖母子", "bible", "the Virgin Mary holding the infant Christ", "Q9309699"),
    ("73C12", "Baptism of Christ", "基督受洗", "bible", "John the Baptist baptising Christ in the river Jordan", "Q217048"),
    ("73D24", "The Last Supper", "最後的晚餐", "bible", "the Last Supper, Christ and the twelve apostles at a long table", "Q51633"),
    ("73D31", "Gethsemane and the arrest of Christ", "客西馬尼園與基督被捕", "bible",
     "Christ in the garden of Gethsemane, betrayed by Judas and arrested by soldiers", "Q2467856"),
    ("73D41", "Christ carrying the cross", "背負十字架", "bible", "Christ carrying the cross to Calvary", "Q3399226"),
    ("73D6", "The Crucifixion", "釘十字架", "bible", "the Crucifixion, Christ dying on the cross", "Q51636"),
    ("73D71", "Descent from the Cross", "卸下聖體", "bible", "the Descent from the Cross, Christ's body taken down", "Q13365963"),
    ("73D72", "Lamentation over the dead Christ", "哀悼基督", "bible", "mourners lamenting over the dead body of Christ", "Q3155356"),
    ("73E1", "Resurrection of Christ", "基督復活", "bible", "the Resurrection, Christ rising from the tomb", "Q51624"),
    ("73E7", "Death, Assumption and Coronation of Mary", "聖母安息、升天與加冕", "bible",
     "the Assumption, the Virgin Mary rising to heaven among angels", "Q162691"),
    ("71A42", "Adam and Eve: the Fall", "亞當與夏娃的墮落", "bible",
     "Adam and Eve with the serpent and the forbidden fruit in the Garden of Eden", "Q1135949"),
    ("11H(JEROME)", "Saint Jerome", "聖熱羅尼莫（耶柔米）", "saint", "Saint Jerome, an old hermit with a lion, a book and a skull", "Q44248"),
    ("11HH(MARY MAGDALENE)", "Mary Magdalene", "抹大拉的馬利亞", "saint",
     "the penitent Mary Magdalene with long hair and an ointment jar", "Q63070"),
    ("11H(SEBASTIAN)", "Saint Sebastian", "聖塞巴斯蒂安", "saint", "Saint Sebastian tied to a tree and pierced by arrows", "Q183332"),
    ("11H(GEORGE)", "Saint George", "聖喬治", "saint", "Saint George on horseback slaying the dragon", "Q48438"),
    ("11H(FRANCIS)", "Saint Francis of Assisi", "亞西西的聖方濟各", "saint",
     "Saint Francis of Assisi in a brown habit receiving the stigmata", "Q676555"),
    ("11H(JOHN THE BAPTIST)", "John the Baptist", "施洗約翰", "saint", "John the Baptist in camel skin with a reed cross", "Q40662"),
    ("11G", "Angels", "天使", "saint", "winged angels", "Q235113"),
    ("11K", "Devils and demons", "魔鬼與惡魔", "saint", "devils and demons", "Q177413"),
    ("92C4", "Venus", "維納斯（阿芙蘿黛蒂）", "myth", "Venus, the goddess of love", "Q47652"),
    ("92D1", "Cupid", "邱比特（愛洛斯）", "myth", "Cupid, a winged boy with bow and arrows", "Q5011"),
    ("92B3", "Apollo", "阿波羅", "myth", "Apollo, the sun god, with a lyre and a laurel wreath", "Q37340"),
    ("92B1", "Jupiter", "朱比特（宙斯）", "myth", "Jupiter, king of the gods, with an eagle and thunderbolts", "Q4649"),
    ("94L", "Hercules", "海克力士", "myth", "Hercules with a club and a lion skin", "Q240679"),
    ("95A(PARIS)", "Paris", "帕里斯", "myth",
     "the Judgement of Paris, a shepherd giving a golden apple to one of three goddesses", "Q1784308"),
    ("92L", "Nymphs, satyrs and woodland gods", "寧芙、薩堤爾與山林之神", "myth", "nymphs and satyrs in a wood", "Q373916"),
    ("25H", "Landscape", "風景", "landscape", "a landscape with fields, trees and hills", "Q107425"),
    ("25H2", "Seascape and waterscape", "海景與水景", "landscape", "the sea or a river with waves and a shore", "Q165"),
    ("25I1", "City view", "城市景觀", "landscape", "a view of a city with streets and buildings", "Q515"),
    ("46C21", "Ships", "船隻", "landscape", "sailing ships on the water", "Q11446"),
    ("25G41", "Flowers", "花卉", "still_life", "flowers", "Q506"),
    ("41C", "Food and drink", "食物與飲品", "still_life", "food and drink on a table: fruit, bread, fish, game and vessels", "Q2095"),
    ("41C5", "Feast, banquet", "宴會", "daily", "a feast or banquet with many people eating and drinking", "Q626066"),
    ("43C11", "Hunting", "狩獵", "daily", "a hunt with hunters, dogs and game", "Q36963"),
    ("43C9", "Dancing", "舞蹈", "daily", "people dancing", "Q11639"),
    ("48C7", "Music", "音樂", "daily", "people making music with instruments", "Q638"),
    ("42B", "Parents with their children", "父母與子女", "daily", "a mother or parents with their children at home", "Q8436"),
    ("47I", "Agriculture and rural work", "農業與田園勞動", "daily", "peasants working in the fields, harvest and livestock", "Q11451"),
    ("45H3", "Battle", "戰役", "history", "a battle with soldiers, horses and weapons", "Q178561"),
    ("61B", "Historical persons (portraits)", "歷史人物（肖像）", "portrait", "a portrait of a person", "Q134307"),
    ("31A", "The nude human figure", "裸體人像", "general", "a nude human figure", "Q10791"),
]


def iconclass_text(notation: str) -> str:
    import requests
    r = requests.get(f"https://iconclass.org/{quote(notation)}.json", timeout=15,
                     headers={"User-Agent": "ArtFAE-Net-demo/1.4 (research prototype; subject list build)"})
    r.raise_for_status()
    d = r.json()
    assert d.get("n") == notation, f"{notation}: iconclass.org returned {d.get('n')!r}"
    return d["txt"]["en"]


def main(offline: bool = False):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    import inference as inf
    assert len({s[0] for s in SUBJECTS}) == len(SUBJECTS) and all(s[3] in GROUPS for s in SUBJECTS)
    assert all(len(s) == 6 and s[5].startswith("Q") for s in SUBJECTS)
    old = {s["notation"]: s.get("iconclass", "") for s in json.loads(OUT_JSON.read_text())["subjects"]} \
        if offline and OUT_JSON.exists() else {}
    rows = [{"notation": n, "en": en, "zh": zh, "group": g, "prompt": p, "wikidata": q,
             "iconclass": old.get(n, "") if offline else iconclass_text(n)} for n, en, zh, g, p, q in SUBJECTS]
    m = CLIPModel.from_pretrained(inf.CLIP_MODEL, revision=inf.CLIP_REVISION, use_safetensors=False).eval()
    proc = CLIPProcessor.from_pretrained(inf.CLIP_MODEL, revision=inf.CLIP_REVISION, use_fast=False)
    emb = []
    with torch.no_grad():
        for s in rows:
            per = []
            for tpl in PROMPTS:
                tk = proc(text=[tpl.format(s["prompt"])], padding=True, truncation=True, return_tensors="pt")
                t = m.get_text_features(**tk); t = t / t.norm(dim=-1, keepdim=True)
                per.append(t.float()[0].numpy())
            e = np.mean(per, axis=0)
            emb.append(e / np.linalg.norm(e))
    clip = f"{inf.CLIP_MODEL}@{inf.CLIP_REVISION}"
    OUT_JSON.write_text(json.dumps({"clip": clip, "prompts": list(PROMPTS), "subjects": rows}, ensure_ascii=False,
                                   indent=1) + "\n", encoding="utf-8")
    np.savez(OUT_NPZ, notations=np.array([s["notation"] for s in rows]), embeddings=np.stack(emb).astype(np.float32),
             logit_scale=np.float32(m.logit_scale.exp().item()), clip=np.array(clip))
    print(f"{len(rows)} subjects; {OUT_NPZ.relative_to(core.ROOT)} {OUT_NPZ.stat().st_size:,} bytes; "
          f"logit scale {m.logit_scale.exp().item():.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="do not query iconclass.org (keep the stored texts)")
    main(ap.parse_args().offline)
