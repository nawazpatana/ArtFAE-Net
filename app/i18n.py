"""All user-visible strings, one dict per language. No machine translation at runtime.

DESCRIPTIONS_ZH covers every sentence artfae.features.aesthetic.describe() can produce:
3 brightness x 3 contrast x 3 colour levels = 27 (enumerated and checked in tests/test_inference.py).
"""
LANGS = {"en": "English", "zh": "繁體中文"}
LANG_SHORT = {"en": "EN", "zh": "繁中"}  # header pill

EMOTION_NAMES = {
    "en": {"amusement": "Amusement", "awe": "Awe", "contentment": "Contentment", "excitement": "Excitement",
           "anger": "Anger", "disgust": "Disgust", "fear": "Fear", "sadness": "Sadness",
           "something_else": "Something else"},
    "zh": {"amusement": "趣味", "awe": "敬畏", "contentment": "滿足", "excitement": "興奮",
           "anger": "憤怒", "disgust": "厭惡", "fear": "恐懼", "sadness": "悲傷", "something_else": "其他"},
}

SENTIMENT_NAMES = {
    "en": {"positive": "Positive", "negative": "Negative", "other": "Other"},
    "zh": {"positive": "正面", "negative": "負面", "other": "其他"},
}

ATTRIBUTE_NAMES = {
    "en": {
        "red": "Mean red", "green": "Mean green", "blue": "Mean blue",
        "hue_sin": "Hue (sine component)", "hue_cos": "Hue (cosine component)",
        "saturation": "Mean saturation", "saturation_var": "Saturation variance", "value": "Mean value (HSV)",
        "warm": "Warm-colour share", "cool": "Cool-colour share", "luminance": "Mean luminance",
        "luminance_std": "Luminance std. dev.", "dark": "Dark-pixel share", "bright": "Bright-pixel share",
        "contrast_p95_p05": "Luminance range (P95 − P5)", "edge_density": "Edge density",
        "edge_tl": "Edges, top left", "edge_tr": "Edges, top right",
        "edge_bl": "Edges, bottom left", "edge_br": "Edges, bottom right",
        **{f"hue_bin_{i}": f"Hue {i * 45}–{i * 45 + 45}°" for i in range(8)},
    },
    "zh": {
        "red": "紅色平均值", "green": "綠色平均值", "blue": "藍色平均值",
        "hue_sin": "色相（正弦分量）", "hue_cos": "色相（餘弦分量）",
        "saturation": "平均飽和度", "saturation_var": "飽和度變異數", "value": "平均明度（HSV）",
        "warm": "暖色比例", "cool": "冷色比例", "luminance": "平均亮度",
        "luminance_std": "亮度標準差", "dark": "暗部比例", "bright": "亮部比例",
        "contrast_p95_p05": "亮度範圍（P95 − P5）", "edge_density": "邊緣密度",
        "edge_tl": "左上邊緣密度", "edge_tr": "右上邊緣密度",
        "edge_bl": "左下邊緣密度", "edge_br": "右下邊緣密度",
        **{f"hue_bin_{i}": f"色相 {i * 45}–{i * 45 + 45}°" for i in range(8)},
    },
}

# every output of describe(), hand-checked
DESCRIPTIONS_ZH = {
    "Low overall brightness, low luminance contrast, and predominantly warm colors.": "整體亮度偏低，明暗對比偏低，色彩以暖色調為主。",
    "Low overall brightness, low luminance contrast, and predominantly cool colors.": "整體亮度偏低，明暗對比偏低，色彩以冷色調為主。",
    "Low overall brightness, low luminance contrast, and mixed or neutral colors.": "整體亮度偏低，明暗對比偏低，色彩冷暖交融或偏中性。",
    "Low overall brightness, moderate luminance contrast, and predominantly warm colors.": "整體亮度偏低，明暗對比適中，色彩以暖色調為主。",
    "Low overall brightness, moderate luminance contrast, and predominantly cool colors.": "整體亮度偏低，明暗對比適中，色彩以冷色調為主。",
    "Low overall brightness, moderate luminance contrast, and mixed or neutral colors.": "整體亮度偏低，明暗對比適中，色彩冷暖交融或偏中性。",
    "Low overall brightness, high luminance contrast, and predominantly warm colors.": "整體亮度偏低，明暗對比強烈，色彩以暖色調為主。",
    "Low overall brightness, high luminance contrast, and predominantly cool colors.": "整體亮度偏低，明暗對比強烈，色彩以冷色調為主。",
    "Low overall brightness, high luminance contrast, and mixed or neutral colors.": "整體亮度偏低，明暗對比強烈，色彩冷暖交融或偏中性。",
    "Moderate overall brightness, low luminance contrast, and predominantly warm colors.": "整體亮度適中，明暗對比偏低，色彩以暖色調為主。",
    "Moderate overall brightness, low luminance contrast, and predominantly cool colors.": "整體亮度適中，明暗對比偏低，色彩以冷色調為主。",
    "Moderate overall brightness, low luminance contrast, and mixed or neutral colors.": "整體亮度適中，明暗對比偏低，色彩冷暖交融或偏中性。",
    "Moderate overall brightness, moderate luminance contrast, and predominantly warm colors.": "整體亮度適中，明暗對比適中，色彩以暖色調為主。",
    "Moderate overall brightness, moderate luminance contrast, and predominantly cool colors.": "整體亮度適中，明暗對比適中，色彩以冷色調為主。",
    "Moderate overall brightness, moderate luminance contrast, and mixed or neutral colors.": "整體亮度適中，明暗對比適中，色彩冷暖交融或偏中性。",
    "Moderate overall brightness, high luminance contrast, and predominantly warm colors.": "整體亮度適中，明暗對比強烈，色彩以暖色調為主。",
    "Moderate overall brightness, high luminance contrast, and predominantly cool colors.": "整體亮度適中，明暗對比強烈，色彩以冷色調為主。",
    "Moderate overall brightness, high luminance contrast, and mixed or neutral colors.": "整體亮度適中，明暗對比強烈，色彩冷暖交融或偏中性。",
    "High overall brightness, low luminance contrast, and predominantly warm colors.": "整體亮度偏高，明暗對比偏低，色彩以暖色調為主。",
    "High overall brightness, low luminance contrast, and predominantly cool colors.": "整體亮度偏高，明暗對比偏低，色彩以冷色調為主。",
    "High overall brightness, low luminance contrast, and mixed or neutral colors.": "整體亮度偏高，明暗對比偏低，色彩冷暖交融或偏中性。",
    "High overall brightness, moderate luminance contrast, and predominantly warm colors.": "整體亮度偏高，明暗對比適中，色彩以暖色調為主。",
    "High overall brightness, moderate luminance contrast, and predominantly cool colors.": "整體亮度偏高，明暗對比適中，色彩以冷色調為主。",
    "High overall brightness, moderate luminance contrast, and mixed or neutral colors.": "整體亮度偏高，明暗對比適中，色彩冷暖交融或偏中性。",
    "High overall brightness, high luminance contrast, and predominantly warm colors.": "整體亮度偏高，明暗對比強烈，色彩以暖色調為主。",
    "High overall brightness, high luminance contrast, and predominantly cool colors.": "整體亮度偏高，明暗對比強烈，色彩以冷色調為主。",
    "High overall brightness, high luminance contrast, and mixed or neutral colors.": "整體亮度偏高，明暗對比強烈，色彩冷暖交融或偏中性。",
}

STRINGS = {
    "en": {
        "dispersed_eyebrow": "Predicted emotion distribution",
        "dispersed_msg": "The predicted emotion distribution is dispersed, with similar proportions for {a} and {b}.",
        "dispersed_note": "These values represent the model's predicted emotion distribution, not the feelings of every viewer.",
        "top_category": "Category of the top emotion: {cat}",
        "total_predicted": "Total predicted proportion",
        "zero_people": "Rounded to 0 of 10 people: {items}",
        "attrs_key_h": "Brightness, saturation and colour temperature",
        "attrs_more": "View detailed measurements",
        "pct_luminance": "Brighter than {p}% of the {n:,} training paintings (WikiArt, ArtEmis)",
        "pct_saturation": "More saturated than {p}% of the {n:,} training paintings (WikiArt, ArtEmis)",
        "pct_warm": "A larger share of warm colours than {p}% of the {n:,} training paintings (WikiArt, ArtEmis)",
        "pct_cool": "A larger share of cool colours than {p}% of the {n:,} training paintings (WikiArt, ArtEmis)",
        "attention_note": "Highlighted regions received higher model attention weights; they do not show what causes human emotional responses.",
        "attention_original": "Show the original image",
        "attention_map_label": "Attention map: {emotion}",
        "attention_original_label": "Original image (centre square)",
        "attention_compare_h": "Compare two emotions side by side",
        "attention_compare_a": "First emotion",
        "attention_compare_b": "Second emotion",
        "upload_change": "Upload or change artwork",
        "scope_note": "The model knows 9 emotion categories from ArtEmis ({emotions}) and learned from WikiArt paintings. Photos, illustrations, fashion designs or AI-generated images may be predicted less reliably, and feelings outside these 9 categories cannot be shown.",
        "settings_line": "Settings: {model} · prior correction {prior} · app version {version}",
        "on": "on",
        "off": "off",
        "download_json": "Download result (JSON)",
        "download_help": "Contains the image's SHA-256 (or the artwork ID for gallery examples), the model and version, mode, calibration setting, the full 9-emotion output and a timestamp. The image itself is never included.",
        "colon": ": ",
        "vs_n": "Based on {n} ArtEmis annotators",
        "vs_few": "With few annotators, a share can look very certain (e.g. 100% = all {n} chose it).",
        "vs_axis": "Proportion",
        "showing_example": "Showing: {caption}",
        "showing_upload": "Showing: your uploaded image ({name})",
        "app_title": "ArtFAE-Net",
        "app_tagline": "How might viewers feel about this artwork?",
        "language": "Language",
        "model": "Model",
        "model_r1": "Emotion distribution (L/14 R1, recommended)",
        "model_r3": "Rare-emotion sensitivity (L/14 R3)",
        "model_r1_help": "Predicts how ArtEmis annotators' votes were distributed; lowest prediction error (soft cross-entropy) on a fresh set of 30,280 ArtEmis paintings.",
        "model_r3_help": "Trained to notice rarer emotions such as anger and fear; it overstates them and is less faithful to the overall distribution.",
        "prior_label": "Match validation class frequencies",
        "prior_help": "Optional prior correction: adds log(validation prior) − log(training prior) to the logits before the softmax. Off by default; available for the R1 model only.",
        "model_used": "Model: {name}",
        "model_used_prior": "Model: {name}, with prior correction",
        "also_feel_r3": "Estimated chance that at least one annotator names this emotion (a separate output; not part of the distribution above).",
        "page": "Page",
        "page_analyse": "Analyse",
        "page_compare": "Compare",
        "page_about": "About",
        "sidebar_note": "A research demo. Predictions describe how ArtEmis annotators tended to respond, not how you should feel.",
        "device": "Running on: {device}",
        "upload": "Upload an artwork",
        "upload_help": "{formats}, up to 10 MB",
        "upload_privacy": "Your image is analysed in memory and is not stored.",
        "error_too_large": "This image is too large. Please upload an image of at most 10 MB and 50 megapixels.",
        "gallery_note": "Examples are validation artworks chosen by annotator agreement only; no test images are used.",
        "spinner": "Looking closely at the artwork…",
        "spinner_cloud": "Analysing… this can take up to 15 seconds on the free server",
        "loading_models": "Loading the model (the first run downloads CLIP, about 1.6 GB)…",
        "inference_time": "Inference: {seconds:.2f} s on {device}",
        "gallery_mode_note": "Live analysis of your own images runs on our research server. This online version shows the example gallery.",
        "precomputed_time": "Precomputed with the full pipeline: {seconds:.2f} s on {device}",
        "top_emotion": "Highest predicted proportion",
        "probability": "probability",
        "sentiment": "Sentiment",
        "distribution": "Predicted emotion distribution (all 9 emotions)",
        "prob_axis": "Predicted proportion",
        "also_feel": "Other emotions annotators may name",
        "also_feel_help": "Shown for emotions above 50%.",
        "also_feel_none": "No other emotion passes 50%.",
        "sentiment_summary": "Sentiment summary",
        "tab_attention": "Attention",
        "tab_aesthetics": "Visual Attributes",
        "tab_details": "Details",
        "attention_emotion": "Emotion",
        "attention_opacity": "Overlay opacity",
        "attention_caption": "Model attention, not a validated explanation.",
        "attention_crop": "Shown on the centre square, the region the CLIP encoder sees.",
        "aesthetics_intro": "Measured directly from the image pixels (not aesthetic judgements). Comparisons use the {n:,} training paintings (WikiArt, ArtEmis).",
        "group_luminance": "Luminance",
        "group_colour": "Colour & saturation",
        "group_contrast": "Contrast",
        "group_edges": "Edges & composition",
        "group_hue": "Hue histogram",
        "hue_help": "Saturation-weighted share of each 45° hue band.",
        "percentile": "higher than {p}% of training paintings",
        "description": "Description fed to the model",
        "per_seed": "Per-seed top emotions: {items}",
        "artwork_meta": "{painting} · {artist} · {style}",
        "compare_title": "Compare artworks",
        "compare_intro": "Upload 2–4 images, or pick examples, to compare their emotion distributions side by side.",
        "compare_upload": "Upload 2–4 artworks",
        "compare_examples": "Or choose examples",
        "compare_need": "Choose at least two images.",
        "compare_max": "Only the first four images are shown.",
        "compare_chart": "Distributions side by side",
        "about_title": "About this demo",
        "about_method_h": "The method in plain language",
        "about_method": (
            "The model looks at an artwork in three ways at once. A large pre-trained vision model (CLIP ViT-L/14 at "
            "336 px) gives an overall impression and a 7 × 7 grid of regional features. Twenty-eight simple, "
            "deterministic measurements describe colour, brightness, contrast and edges, and a short sentence "
            "summarising them is also read by CLIP's text encoder. ArtFAE-Net fuses these views with a learned gate, "
            "and an attention module lets each emotion look at the image regions that support it.\n\n"
            "The model predicts a distribution over nine emotions, like the spread of answers from a group of "
            "viewers, not a single label. The rare-emotion-sensitivity option adds a presence head that estimates whether "
            "at least one viewer would name each emotion. For the default model, an optional prior correction (no "
            "tuning) shifts the logits from the training class frequencies to the validation ones."),
        "about_models": (
            "This demo offers two models. Each is a **seed ensemble**: all five trained seeds (42–46) run on every "
            "image and their probabilities are averaged. Both use checkpoints selected by validation soft "
            "cross-entropy.\n\n"
            "- **Emotion distribution (L/14 R1), the default:** the paper's recommended model, "
            "`runs/revision_B/step1/R1_s42–46`. The prior correction is optional (off by default).\n"
            "- **Rare-emotion sensitivity (L/14 R3):** balanced sampler + presence head (λ = 0.3), "
            "`runs/revision_B/step1/R3_s42–46`. Raw outputs, no prior correction."),
        "about_holdout_h": "Fresh holdout results (pre-registered, evaluated once)",
        "about_holdout_note": "{n:,} ArtEmis artworks never used for training or selection; mean ± SD over 5 seeds, raw outputs. Soft CE measures how well the whole vote distribution is predicted (lower is better).",
        "col_softce": "Soft CE",
        "row_h_r1": "Emotion distribution (L/14 R1, this demo's default)",
        "row_h_r3": "Rare-emotion sensitivity (L/14 R3, this demo)",
        "about_changelog_h": "Changelog",
        "about_changelog": (
            "2026-11-20 · Second feedback round (recommendations of Assoc. Prof. Shih-Yun Lu): an explanation of the "
            "emotion categories; the dominant colour palette (also in the JSON record); descriptive aesthetic "
            "properties, which are not a quality score; a fuller attention explanation with an optional 7 × 7 grid; "
            "the similarity and a difference map when comparing two emotions; an iconological reading after "
            "Panofsky. Models and predictions are unchanged.\n\n"
            "2026-11-16 · Wording and layout (recommendations of Assoc. Prof. Shih-Yun Lu): the models are now called "
            "“Emotion distribution” (R1) and “Rare-emotion sensitivity” (R3); the card reports the highest predicted proportion, "
            "or a dispersed distribution when the top two are within 5 percentage points; the ten-person graphic is "
            "marked as illustrative; settings and a JSON record accompany every result. Models and predictions are "
            "unchanged.\n\n"
            "2026-11-06 · Added the model choice. The default is now L/14 R1 (softCE-selected); the minority-sensitive "
            "option uses the softCE-selected L/14 R3 without prior correction (previously: macro-F1-selected R3 with "
            "prior correction).\n\n"
            "2026-11-06 · Fixed the “Emotions viewers may also feel” values. The presence head was trained with a "
            "positive-class weight (pos_weight) that the app did not undo, which inflated them (on validation, anger "
            "averaged 42% against 9% observed). They are now calibrated: sigmoid(logit − log pos_weight)."),
        "about_results_h": "Earlier test-split results (pre-registered v2, evaluated once)",
        "about_results_note": "ArtEmis test split, {n:,} artworks; mean ± SD over 5 seeds. Macro-F1 and accuracy use artworks with a unique top emotion; AP measures whether anyone named anger or fear.",
        "about_boot": "Previous demo model vs baseline, paired bootstrap: Δ macro-F1 {d:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}).",
        "col_model": "Model",
        "col_macro_f1": "Macro-F1",
        "col_acc": "Accuracy",
        "col_ap": "Anger + fear AP",
        "col_neg": "Negative-sentiment F1",
        "row_baseline": "Paper baseline (B/32, paper 14K split)",
        "row_b32": "B/32, R1 (new 43K train)",
        "row_l14_r1": "L/14, R1 (macro-F1-selected)",
        "row_primary": "L/14, R3 (macro-F1-selected) + prior correction (previous demo model)",
        "about_anger_h": "Known limitation: anger",
        "about_anger": (
            "Anger is the hardest emotion. It is rare as the majority answer (only {n} test artworks) and usually "
            "co-occurs with fear, disgust or sadness. On the earlier test split the previous demo model reached an "
            "anger F1 of only {f1:.2f} ± {sd:.2f}. Every model gives plain, near-uniform or very dark images more anger "
            "than viewers do, the rare-emotion-sensitivity model most of all. Treat an 'anger' result as weak evidence, and "
            "look at the negative-sentiment total instead."),
        "about_subjective_h": "Emotions are subjective",
        "about_subjective": (
            "There is no single correct emotion for a painting. The labels come from ArtEmis, where several "
            "annotators each chose the emotion an artwork evoked in them and explained why. The model learns the "
            "distribution of those answers, including the cultural and demographic leanings of that annotator "
            "pool. It cannot know how a particular person will feel."),
        "about_context_h": "Research context",
        "about_context": "ArtFAE-Net is part of a research project in the NTCU TEEP programme (National Taichung University of Education). Author: Nawazish Hussain.",
        "about_privacy": "Images you upload are processed locally on this computer and are not stored.",
        "error_image": "This file could not be read as an image.",
        "error_model": "The model could not be loaded. The online version only shows the example gallery.",
        "model_r1_plain": "Emotion distribution (recommended)",
        "model_r3_plain": "Rare-emotion sensitivity",
        "advanced": "Advanced",
        "prior_plain": "The model learned from training paintings with their own mix of emotions. Turn this on to nudge its answer towards how often each emotion appears among validation paintings. Off by default; only for the emotion-distribution model.",
        "drop_title": "Drop an artwork here",
        "drop_sub": "{formats}, up to 10 MB",
        "drop_again": "Drop another artwork here",
        "browse": "Browse files",
        "gallery_title": "Or explore the collection",
        "gallery_filter": "What most real viewers felt",
        "filter_all": "All",
        "untitled": "Untitled",
        "card_label": "Analyse {caption}",
        "card_viewers": "Viewers' top choice: {emotion} · {pct}",
        "card_selected": "Showing",
        "ten_people": "Ten-person illustration",
        "ten_people_note": "Illustrative ten-person representation of the predicted distribution; not actual participant responses.",
        "people_item": "{n} {emotion}",
        "vs_title": "Model vs. real ArtEmis viewers",
        "vs_model": "Model",
        "vs_people": "ArtEmis viewers",
        "vs_note": "A validation artwork: the model never trained on it. The hatched bars show the share of real annotators who chose each emotion.",
        "analyse_another": "Analyse another artwork",
        "alt_upload": "The artwork you uploaded",
        "alt_attention": "Attention heatmap for {emotion} over the centre square of the artwork",

        # ---- second feedback round (Assoc. Prof. Shih-Yun Lu), 2026-11-20
        "emo_cat_h": "About the emotion categories",
        "emo_cat_intro": (
            "The nine categories come from ArtEmis (Achlioptas et al., CVPR 2021): eight emotions plus “something "
            "else”. The four negative emotions (anger, disgust, fear, sadness) are among Ekman's basic emotions; the "
            "four positive ones (amusement, awe, contentment, excitement) are finer-grained forms of happiness. Each "
            "ArtEmis annotator chose the one dominant emotion an artwork evoked in them and explained the choice in "
            "words; every artwork has at least 5 annotators. The model predicts the share of annotators who would "
            "choose each emotion."),
        "emo_cat_cite": "Achlioptas, P., Ovsjanikov, M., Haydarov, K., Elhoseiny, M. & Guibas, L. (2021). ArtEmis: Affective Language for Visual Art. CVPR 2021.",
        "palette_h": "Colour palette",
        "palette_note": "Six dominant colours, largest share first: k-means clustering in CIELAB colour space on a downscaled copy of the image (fixed seed, so the result is always the same). Percentages are shares of the image's pixels.",
        "palette_copy": "Each hex code has a copy button (hover over it, or tap it on a phone).",
        "palette_share": "{pct} of the image",
        "alt_swatch": "Colour {hex}, {pct} of the image",
        "aes_h": "Aesthetic properties (descriptive)",
        "aes_not_score": "These describe aesthetic properties; they are not a quality score.",
        "aes_intro": "Measured from the pixels. Each value is compared with the {n:,} training paintings (WikiArt, ArtEmis).",
        "aes_g_harmony": "Colour harmony",
        "aes_g_balance": "Visual balance",
        "aes_g_complexity": "Visual complexity",
        "aes_g_contrast": "Contrast",
        "aes_x_harmony": "How widely the colours spread around the colour wheel (0 = one hue family, 1 = hues all around the wheel), and how much of the colour comes in complementary pairs, opposite hues such as blue and orange (0 = none, 1 = all paired).",
        "aes_x_balance": "How evenly brightness and detail (edges) are shared between the left and right halves and between the top and bottom halves (1.00 = equal; lower = one half dominates).",
        "aes_x_complexity": "How much detail and colour variety there is: the share of edge pixels, and colour entropy (0 = a single colour, 1 = many colours used equally).",
        "aes_x_contrast": "How strongly light and dark differ: the spread of brightness (RMS contrast) and the range from the darkest 5% to the brightest 5% of the image.",
        "attention_explain": "Bright regions received higher attention weights from this emotion's query: the model compares one learned query per emotion with 49 regions (a 7 × 7 grid over the central square CLIP sees), and the weights sum to 100%. The maps are coarse, were not validated as explanations, and the attention module contributed little to the final predictions in our experiments.",
        "attention_grid": "Show the 7 × 7 grid",
        "cmp_similarity": "Similarity of the two maps: {label} (Pearson r = {r})",
        "sim_very_similar": "very similar",
        "sim_similar": "similar",
        "sim_different": "different",
        "cmp_sim_scale": "Pearson correlation of the 49 region weights. Very similar: r ≥ 0.9; similar: r ≥ 0.7; different: below 0.7.",
        "cmp_same_emotion": "Both sides show the same emotion. Choose two different emotions to compare them.",
        "cmp_diff_label": "Difference map: {a} − {b}",
        "cmp_diff_a": "more attention for {a}",
        "cmp_diff_b": "more attention for {b}",
        "cmp_diff_max": "Colour scale: ±{pp:.1f} percentage points of attention weight (the largest difference).",
        "cmp_same_region": "Emotion queries often attend to the same visually dominant region; differences between emotions are usually small.",
        "alt_diff": "Difference between the attention maps for {a} and {b} over a grey copy of the centre square",
        "icon_h": "Iconological reading (after Panofsky)",
        "icon_intro": "Erwin Panofsky (Studies in Iconology, 1939) distinguished three levels of interpreting an artwork. The emotion model produces only the first. For the second and third you can, if you choose, look up published sources about the artwork and, where an AI model is configured, ask it for a draft that cites them.",
        "icon_l1_h": "Level 1 · Pre-iconographic description (automatic)",
        "icon_l1_x": "What can be seen without knowing the subject: forms, colours and the expressional qualities of the image.",
        "icon_l1_palette": "Palette",
        "icon_l1_attrs": "Visual attributes",
        "icon_l1_expr": "Expressional qualities (the model's estimate of how ArtEmis annotators would respond)",
        "icon_l2_h": "Level 2 · Iconographic analysis",
        "icon_l2_x": "Identifying the subject, themes and symbols, from knowledge of art history and texts.",
        "icon_l2_note": "Themes and symbols are identified by art-historical knowledge; the model does not recognise them.",
                "icon_title": "Title",
        "icon_artist": "Artist",
        "icon_date": "Date",
        "icon_style": "Style",
        "icon_genre": "Genre",
        "icon_source": "Metadata: WikiArt",
        "icon_l3_h": "Level 3 · Iconological interpretation",
        "icon_l3_x": "The deeper meaning: what the work reveals about its time, its culture and its makers. This needs your own knowledge and judgement.",
        "icon_l3_box": "Your interpretation: what deeper meaning or context do you see?",
        "icon_l3_private": "Not saved. Only you can see it.",
        "icon_match": "Identified as: {who} (similarity {score})",
        "icon_match_x": "The closest of about 49,000 ArtEmis (WikiArt) artworks by CLIP image similarity: at or above {t}, and at least {m} ahead of the nearest different artwork. A match can be wrong; check the image against the sources.",
        "icon_match_next": "Next closest different artwork: {who} (similarity {score})",
        "icon_not_recognised": "Artwork not recognised",
        "icon_not_recognised_x": "No ArtEmis (WikiArt) artwork is similar enough (threshold {t}). Without an identified work there are no sources; an AI analysis can offer only unconfirmed hypotheses.",
        "icon_not_recognised_margin": "The closest artwork reaches similarity {score}, but another artwork is almost as close (less than {m} apart), so the match is not trusted.",
        "icon_no_index": "Artwork identification is not available in this version (the artwork index is not installed).",
        "icon_not_recognised_tip": "Tip: try a straight-on, uncropped image of the whole artwork, without frame, glare or background; cropped, tilted or photographed copies are often not recognised.",
        "icon_ai_opt_in": "Send this image to an AI model ({provider}) for Level 2/3 analysis",
        "icon_ai_l2": "AI iconographic analysis ({provider}; each claim should cite a source)",
        "icon_ai_unconfirmed": "Unconfirmed hypotheses (AI, from the visual attributes only; the artwork was not recognised)",
        "icon_ai_l3": "Draft interpretation (AI)",
        "icon_ai_l3_x": "A draft from the cited sources only: check it, then write your own reading below.",
        "icon_ai_l3_none": "No draft: without an identified artwork and its sources, an interpretation would be speculation.",
        "icon_ai_uncited": "No source is cited for this passage.",
        "icon_seen": "AI description of the image (not verified)",
        "icon_seen_x": "Written by the AI model from the image itself; no source states this and it has not been verified.",
        "icon_named_x": "Names a figure, saint, story, subject or symbol without citing a source, so it is not verified.",
        "icon_flag_emotion": "Note: the emotion figures are the model's estimate of how ArtEmis annotators would respond, not what viewers feel.",
        "icon_prog_sources": "Looking up sources (Wikidata, Wikipedia, museum collections)…",
        "icon_prog_model": "Asking the AI model ({provider}); this can take a minute…",
        "icon_prog_done": "Done.",
        "icon_sources_h": "Sources",
        "icon_sources_failed": "Some sources were unavailable ({names}). The analysis used the rest and is not kept for reuse, so it is asked again with all sources next time.",
        "icon_ai_refused": "The AI model declined this request; showing the facts from the sources instead.",
        "icon_ai_truncated": "The AI answer was cut off; it may be incomplete.",
        "icon_ai_opt_in_template": "Look up published sources for Level 2 (no AI model is configured; the image is not sent)",
        "icon_ai_x_gemini": "Optional, off by default. If you tick the box, the image, its Level 1 description and the sources found for the identified artwork are sent to Google's Gemini API (model {model}), and the artwork's title and artist are looked up on Wikidata, Wikipedia and open museum collections. On Gemini's free tier, Google uses what you send to improve its products, and human reviewers may read it: do not tick the box for personal or confidential images. Nothing is sent while the box is unticked; the answer is kept only for this session.",
        "icon_ai_x_ollama": "Optional, off by default. If you tick the box, the image, its Level 1 description and the sources found for the identified artwork are sent to the Ollama server at {url} (model {model}); at the default address that server runs on this computer. The artwork's title and artist are looked up on Wikidata, Wikipedia and open museum collections. Nothing is sent while the box is unticked; the answer is kept only for this session.",
        "icon_ai_x_template": "Optional, off by default. No AI model is configured, so the image is never sent anywhere. If you tick the box, the identified artwork's title and artist are looked up on Wikidata, Wikipedia and open museum collections, and Level 2 lists the facts they give, each with its source; there is no Level 3 draft. Nothing is looked up while the box is unticked.",
        "icon_ai_auth": "The AI service rejected the API key; showing the facts from the sources instead.",
        "icon_ai_rate": "The AI service's usage limit was reached (on the free tier this happens quickly); try again later. Showing the facts from the sources instead.",
        "icon_ai_busy": "The AI model is busy right now (high demand); try again in a minute. Showing the facts from the sources instead.",
        "icon_tpl_h": "Facts from the sources (no AI model)",
        "icon_tpl_empty": "The sources give no iconographic facts (subjects, Iconclass terms, patron or place) for this artwork; see the sources below.",
        "icon_tpl_unmatched": "The artwork was not recognised, so there are no sources to list, and no AI model is configured to offer hypotheses.",
        "icon_tpl_l3_none": "No Level 3 draft: drafting an interpretation needs an AI model (Gemini or Ollama).",
        "icon_f_depicts": "Depicts",
        "icon_f_main_subject": "Main subject",
        "icon_f_iconclass": "Iconclass",
        "icon_f_commissioned_by": "Commissioned by",
        "icon_f_inception": "Date",
        "icon_f_location": "Location",
        "icon_f_collection": "Collection",
        "icon_f_summary": "Wikipedia",
        "icon_f_museum_subjects": "Museum subject terms",
        "privacy_ai_gemini": "It leaves this computer only if you tick the AI analysis box in the iconological reading: then it is sent to Google's Gemini API, where on the free tier Google uses it to improve its products and human reviewers may read it.",
        "privacy_ai_ollama": "It leaves this app only if you tick the AI analysis box in the iconological reading: then it is sent to the Ollama server at {url}.",
        "privacy_ai_template": "No AI model is configured: the image is never sent anywhere. Ticking the box in the iconological reading only looks up the identified artwork's title and artist online.",
        "icon_ai_error": "The AI model could not be reached (network or service error); showing the facts from the sources instead.",
        "icon_ai_detail": "details: {detail}",
        "about_panofsky_h": "Iconological reading",
        "about_panofsky": "The three levels of the iconological reading follow Erwin Panofsky, Studies in Iconology: Humanistic Themes in the Art of the Renaissance (New York: Oxford University Press, 1939): pre-iconographic description, iconographic analysis and iconological interpretation. Only the first level is produced automatically; the emotion model does not recognise subjects, themes or symbols. Uploaded images are compared with about 49,000 ArtEmis (WikiArt) artworks by CLIP similarity; a close match identifies the artwork. If you tick the box in the iconological reading, published sources about the identified artwork are looked up (WikiArt, Wikidata, Wikipedia, open museum collections). Where an AI model is configured (Google Gemini by default, or a local Ollama model), it drafts levels 2 and 3 from the image, the Level 1 description and these sources, citing a source for each claim; for an unrecognised image it offers only unconfirmed hypotheses. Without a model, Level 2 lists the facts the sources give. The drafts are a starting point, not an art-historical judgement. Nothing you write in the interpretation box is saved.",
    },
    "zh": {
        "dispersed_eyebrow": "預測的情緒分布",
        "dispersed_msg": "預測的情緒分布較為分散，{a}與{b}的比例相近。",
        "dispersed_note": "這些數值代表模型預測的情緒分布，並非每一位觀者的感受。",
        "top_category": "最高情緒所屬類別：{cat}",
        "total_predicted": "預測比例總和",
        "zero_people": "四捨五入後為 0 人（共 10 人）：{items}",
        "attrs_key_h": "亮度、飽和度與冷暖色",
        "attrs_more": "查看詳細量測",
        "pct_luminance": "比 {n:,} 件訓練畫作（WikiArt、ArtEmis）中的 {p}% 更亮",
        "pct_saturation": "比 {n:,} 件訓練畫作（WikiArt、ArtEmis）中的 {p}% 更飽和",
        "pct_warm": "暖色比例高於 {n:,} 件訓練畫作（WikiArt、ArtEmis）中的 {p}%",
        "pct_cool": "冷色比例高於 {n:,} 件訓練畫作（WikiArt、ArtEmis）中的 {p}%",
        "attention_note": "標示的區域獲得較高的模型注意力權重；它們並不代表引發人類情緒反應的原因。",
        "attention_original": "顯示原始圖像",
        "attention_map_label": "注意力圖：{emotion}",
        "attention_original_label": "原始圖像（中央正方形）",
        "attention_compare_h": "並排比較兩種情緒",
        "attention_compare_a": "第一種情緒",
        "attention_compare_b": "第二種情緒",
        "upload_change": "上傳或更換作品",
        "scope_note": "模型只認識 ArtEmis 的 9 種情緒類別（{emotions}），並以 WikiArt 畫作學習。照片、插畫、服裝設計或 AI 生成圖像的預測可能較不可靠，也無法呈現這 9 類以外的感受。",
        "settings_line": "設定：{model}・先驗校正{prior}・程式版本 {version}",
        "on": "開啟",
        "off": "關閉",
        "download_json": "下載結果（JSON）",
        "download_help": "內容包括圖像的 SHA-256（範例作品則為作品 ID）、模型與版本、模式、校正設定、完整的 9 種情緒輸出與時間戳記；絕不包含圖像本身。",
        "colon": "：",
        "vs_n": "依據 {n} 位 ArtEmis 標註者",
        "vs_few": "標註者人數少時，比例可能看起來非常確定（例如 100% 代表 {n} 位全都選擇了它）。",
        "vs_axis": "比例",
        "showing_example": "目前顯示：{caption}",
        "showing_upload": "目前顯示：您上傳的圖像（{name}）",
        "app_title": "ArtFAE-Net",
        "app_tagline": "觀者面對這件作品，可能會有什麼感受？",
        "language": "語言",
        "model": "模型",
        "model_r1": "情緒分布（L/14 R1，建議）",
        "model_r3": "少見情緒敏感度（L/14 R3）",
        "model_r1_help": "預測 ArtEmis 標註者的投票如何分布；在一組全新的 30,280 件 ArtEmis 畫作上，預測誤差（軟交叉熵）最低。",
        "model_r3_help": "經訓練以察覺憤怒、恐懼等較少見的情緒；但會高估它們，也較不貼近整體分布。",
        "prior_label": "校正為驗證集的類別頻率",
        "prior_help": "選用的先驗校正：在 softmax 之前將 log(驗證集先驗) − log(訓練集先驗) 加到對數機率上。預設關閉，僅適用於 R1 模型。",
        "model_used": "模型：{name}",
        "model_used_prior": "模型：{name}（含先驗校正）",
        "also_feel_r3": "至少一位標註者會提到此情緒的估計機率（獨立輸出，不屬於上方的情緒分布）。",
        "page": "頁面",
        "page_analyse": "分析",
        "page_compare": "比較",
        "page_about": "關於",
        "sidebar_note": "研究展示。預測結果反映 ArtEmis 標註者的整體反應傾向，並非您應有的感受。",
        "device": "運算裝置：{device}",
        "upload": "上傳藝術作品",
        "upload_help": "支援 {formats}，最大 10 MB",
        "upload_privacy": "您的圖像僅在記憶體中分析，不會被儲存。",
        "error_too_large": "此圖像過大。請上傳不超過 10 MB 且不超過 5,000 萬像素的圖像。",
        "gallery_note": "範例僅依標註者一致度從驗證集中挑選，未使用任何測試集圖像。",
        "spinner": "正在細看這件作品……",
        "spinner_cloud": "分析中……在免費伺服器上最多可能需要 15 秒",
        "loading_models": "正在載入模型（首次執行需下載約 1.6 GB 的 CLIP）……",
        "inference_time": "推論時間：{seconds:.2f} 秒（{device}）",
        "gallery_mode_note": "分析您自己的圖像需在我們的研究伺服器上即時執行。此線上版本展示範例作品集。",
        "precomputed_time": "以完整流程預先計算：{seconds:.2f} 秒（{device}）",
        "top_emotion": "預測比例最高的情緒",
        "probability": "機率",
        "sentiment": "情感傾向",
        "distribution": "預測的情緒分布（全部 9 種情緒）",
        "prob_axis": "預測比例",
        "also_feel": "標註者也可能提到的其他情緒",
        "also_feel_help": "僅顯示高於 50% 的情緒。",
        "also_feel_none": "沒有其他情緒超過 50%。",
        "sentiment_summary": "情感傾向總覽",
        "tab_attention": "注意力",
        "tab_aesthetics": "視覺屬性",
        "tab_details": "詳細資訊",
        "attention_emotion": "情緒",
        "attention_opacity": "疊圖透明度",
        "attention_caption": "此為模型注意力，並非經驗證的解釋。",
        "attention_crop": "顯示於中央正方形區域，即 CLIP 編碼器實際看到的範圍。",
        "aesthetics_intro": "直接由圖像像素量測（並非美感評價）。比較基準為 {n:,} 件訓練畫作（WikiArt、ArtEmis）。",
        "group_luminance": "亮度",
        "group_colour": "色彩與飽和度",
        "group_contrast": "對比",
        "group_edges": "邊緣與構圖",
        "group_hue": "色相分布",
        "hue_help": "各 45° 色相區間的比例（以飽和度加權）。",
        "percentile": "高於 {p}% 的訓練畫作",
        "description": "輸入模型的描述文字",
        "per_seed": "各種子模型的首選情緒：{items}",
        "artwork_meta": "{painting} · {artist} · {style}",
        "compare_title": "比較作品",
        "compare_intro": "上傳 2–4 張圖像或選擇範例，並排比較它們的情緒分布。",
        "compare_upload": "上傳 2–4 件作品",
        "compare_examples": "或選擇範例",
        "compare_need": "請至少選擇兩張圖像。",
        "compare_max": "僅顯示前四張圖像。",
        "compare_chart": "情緒分布並排比較",
        "about_title": "關於本展示",
        "about_method_h": "方法簡介",
        "about_method": (
            "模型同時從三個角度觀看作品。大型預訓練視覺模型（CLIP ViT-L/14，336 像素）提供整體印象，以及 7 × 7 的"
            "區域特徵網格。二十八項簡單且可重現的量測描述色彩、亮度、對比與邊緣，並由這些量測產生一句摘要，交由 CLIP 的"
            "文字編碼器讀取。ArtFAE-Net 以可學習的閘控機制融合這些資訊，注意力模組則讓每種情緒聚焦於支持它的圖像區域。\n\n"
            "模型預測的是九種情緒的機率分布，如同一群觀者答案的分散情形，而非單一標籤。少見情緒敏感度選項另有存在判斷頭，"
            "估計是否至少有一位觀者會選擇某種情緒。預設模型可選用固定的先驗校正（未經調參），將對數機率從訓練集的類別頻率"
            "轉換為驗證集的類別頻率。"),
        "about_models": (
            "本展示提供兩種模型，皆以**種子集成**方式運行：五個訓練種子（42–46）的模型都會處理每張圖像，再平均其機率。"
            "兩者的檢查點皆依驗證集軟交叉熵挑選。\n\n"
            "- **情緒分布（L/14 R1，預設）：**論文建議的模型，`runs/revision_B/step1/R1_s42–46`。先驗校正為選用"
            "（預設關閉）。\n"
            "- **少見情緒敏感度（L/14 R3）：**平衡取樣＋存在判斷頭（λ = 0.3），`runs/revision_B/step1/R3_s42–46`。"
            "直接輸出，不使用先驗校正。"),
        "about_holdout_h": "新保留集結果（預先登錄，僅評估一次）",
        "about_holdout_note": "{n:,} 件從未用於訓練或挑選的 ArtEmis 作品；數值為 5 個種子的平均 ± 標準差（未校正輸出）。軟交叉熵衡量整體投票分布的預測準確度（越低越好）。",
        "col_softce": "軟交叉熵",
        "row_h_r1": "情緒分布（L/14 R1，本展示預設）",
        "row_h_r3": "少見情緒敏感度（L/14 R3，本展示）",
        "about_changelog_h": "更新紀錄",
        "about_changelog": (
            "2026-11-20 · 第二輪回饋（依指導教授 Shih-Yun Lu 副教授的建議）：新增情緒類別說明；主要色彩（亦寫入 JSON "
            "紀錄）；描述性的美感屬性（並非品質評分）；更完整的注意力說明與可選的 7 × 7 網格；比較兩種情緒時顯示相似度與"
            "差異圖；依 Panofsky 的圖像學解讀。模型與預測結果皆未改變。\n\n"
            "2026-11-16 · 介面用語與版面調整（依指導教授 Shih-Yun Lu 副教授的建議）：模型改稱「情緒分布」（R1）與「少見情緒敏感度」（R3）；"
            "結果卡片顯示預測比例最高的情緒，若前兩名相差不到 5 個百分點則改為說明分布分散；十人示意圖標明僅為示意；"
            "每個結果都附上設定與 JSON 紀錄。模型與預測結果皆未改變。\n\n"
            "2026-11-06 · 新增模型選項。預設改為 L/14 R1（依軟交叉熵挑選）；少數情緒敏感選項使用依軟交叉熵挑選的 "
            "L/14 R3，且不使用先驗校正（先前為依 macro-F1 挑選、含先驗校正的 R3）。\n\n"
            "2026-11-06 · 修正「觀者也可能感受到的情緒」的數值。存在判斷頭以正類權重（pos_weight）訓練，但程式先前未將其"
            "還原，導致數值偏高（在驗證集上，憤怒平均 42%，實際僅 9%）。現已校正為 sigmoid(logit − log pos_weight)。"),
        "about_results_h": "先前測試集結果（第二版預先登錄，僅評估一次）",
        "about_results_note": "ArtEmis 測試集，共 {n:,} 件作品；數值為 5 個種子的平均 ± 標準差。Macro-F1 與準確率以具唯一首選情緒的作品計算；AP 衡量是否有人選擇憤怒或恐懼。",
        "about_boot": "先前展示模型對基準模型（成對自助法）：Δ macro-F1 {d:+.3f}（95% 信賴區間 {lo:+.3f} 至 {hi:+.3f}）。",
        "col_model": "模型",
        "col_macro_f1": "Macro-F1",
        "col_acc": "準確率",
        "col_ap": "憤怒＋恐懼 AP",
        "col_neg": "負面情感 F1",
        "row_baseline": "論文基準模型（B/32，論文 14K 分割）",
        "row_b32": "B/32，R1（新 43K 訓練集）",
        "row_l14_r1": "L/14，R1（依 macro-F1 挑選）",
        "row_primary": "L/14，R3（依 macro-F1 挑選）＋先驗校正（先前展示模型）",
        "about_anger_h": "已知限制：憤怒",
        "about_anger": (
            "憤怒是最難辨識的情緒。它很少成為多數人的答案（測試集中僅 {n} 件作品），且常與恐懼、厭惡或悲傷同時出現。"
            "在先前的測試集上，先前展示模型的憤怒 F1 僅為 {f1:.2f} ± {sd:.2f}。對於單色、近乎均勻或極暗的畫面，所有模型"
            "給出的憤怒機率都高於觀者實際的選擇，少見情緒敏感度模型尤甚。若結果顯示「憤怒」，請視為微弱證據，並參考負面情感總和。"),
        "about_subjective_h": "情緒是主觀的",
        "about_subjective": (
            "一幅畫沒有唯一正確的情緒。標籤來自 ArtEmis 資料集：多位標註者各自選擇作品帶給他們的情緒並說明原因。模型學到的是"
            "這些答案的分布，也包含該標註者群體的文化與人口背景傾向，因此無法得知某個人實際會有什麼感受。"),
        "about_context_h": "研究背景",
        "about_context": "ArtFAE-Net 為國立臺中教育大學 NTCU TEEP 計畫的研究項目。作者：Nawazish Hussain。",
        "about_privacy": "您上傳的圖像僅在本機處理，不會被儲存。",
        "error_image": "無法將此檔案讀取為圖像。",
        "error_model": "無法載入模型。線上版本僅展示範例作品集。",
        "model_r1_plain": "情緒分布（建議）",
        "model_r3_plain": "少見情緒敏感度",
        "advanced": "進階設定",
        "prior_plain": "模型是從訓練集作品學習的，而訓練集有它自己的情緒比例。開啟後，答案會稍微調整為各情緒在驗證集作品中出現的頻率。預設關閉，僅適用於情緒分布模型。",
        "drop_title": "將藝術作品拖放到這裡",
        "drop_sub": "支援 {formats}，最大 10 MB",
        "drop_again": "拖放另一件作品到這裡",
        "browse": "選擇檔案",
        "gallery_title": "或探索館藏範例",
        "gallery_filter": "多數真實觀者的感受",
        "filter_all": "全部",
        "untitled": "無題",
        "card_label": "分析 {caption}",
        "card_viewers": "觀者最多選擇：{emotion}・{pct}",
        "card_selected": "目前顯示",
        "ten_people": "十人示意圖",
        "ten_people_note": "以十個人示意預測的分布，並非實際參與者的回應。",
        "people_item": "{emotion} {n} 人",
        "vs_title": "模型與真實 ArtEmis 觀者對照",
        "vs_model": "模型",
        "vs_people": "ArtEmis 觀者",
        "vs_note": "這是驗證集作品，模型從未以它訓練。斜線長條為真實標註者選擇各情緒的比例。",
        "analyse_another": "分析其他作品",
        "alt_upload": "您上傳的作品",
        "alt_attention": "「{emotion}」的注意力熱圖，疊於作品的中央正方形區域",

        # ---- 第二輪回饋（Shih-Yun Lu 副教授），2026-11-20
        "emo_cat_h": "關於情緒類別",
        "emo_cat_intro": (
            "這九個類別來自 ArtEmis（Achlioptas 等人，CVPR 2021）：八種情緒加上「其他」。四種負面情緒（憤怒、厭惡、"
            "恐懼、悲傷）屬於 Ekman 的基本情緒；四種正面情緒（趣味、敬畏、滿足、興奮）則是較細緻的快樂形式。每位 "
            "ArtEmis 標註者為一件作品選擇一種最主要的情緒，並以文字說明理由；每件作品至少有 5 位標註者。本模型預測的是"
            "選擇各情緒的標註者比例。"),
        "emo_cat_cite": "Achlioptas, P., Ovsjanikov, M., Haydarov, K., Elhoseiny, M. & Guibas, L. (2021). ArtEmis: Affective Language for Visual Art. CVPR 2021.",
        "palette_h": "主要色彩",
        "palette_note": "六種主要色彩，依比例由大到小排列：在縮小的圖像副本上，於 CIELAB 色彩空間進行 k-means 分群（固定亂數種子，因此結果每次相同）。百分比為該色彩在圖像像素中所占的比例。",
        "palette_copy": "每個色碼旁都有複製按鈕（將游標移到色碼上，手機上則點一下）。",
        "palette_share": "占圖像 {pct}",
        "alt_swatch": "色彩 {hex}，占圖像 {pct}",
        "aes_h": "美感屬性（描述性）",
        "aes_not_score": "這些數值描述作品的美感屬性，並非品質評分。",
        "aes_intro": "直接由像素量測。每個數值都與 {n:,} 件訓練畫作（WikiArt、ArtEmis）比較。",
        "aes_g_harmony": "色彩和諧",
        "aes_g_balance": "視覺平衡",
        "aes_g_complexity": "視覺複雜度",
        "aes_g_contrast": "對比",
        "aes_x_harmony": "色彩在色相環上分布得多廣（0 = 單一色系，1 = 色相遍布整個色相環），以及有多少色彩以互補色成對出現，例如藍與橙等相對的色相（0 = 沒有，1 = 全部成對）。",
        "aes_x_balance": "亮度與細節（邊緣）在左右兩半、上下兩半之間分布得多平均（1.00 = 相等；數值越低，表示其中一半越占優勢）。",
        "aes_x_complexity": "細節與色彩變化有多豐富：邊緣像素的比例，以及色彩熵（0 = 只有單一色彩，1 = 多種色彩平均使用）。",
        "aes_x_contrast": "明暗差異有多強：亮度的分散程度（均方根對比），以及從圖像最暗的 5% 到最亮的 5% 之間的範圍。",
        "attention_explain": "明亮區域代表此情緒的查詢給予較高的注意力權重：模型以每種情緒各一個學習而得的查詢，與 49 個區域（CLIP 所看到的中央正方形上的 7 × 7 網格）比較，權重總和為 100%。這些圖較為粗略，未經驗證可作為解釋，而且在我們的實驗中，注意力模組對最終預測的貢獻很小。",
        "attention_grid": "顯示 7 × 7 網格",
        "cmp_similarity": "兩張圖的相似度：{label}（皮爾森相關係數 r = {r}）",
        "sim_very_similar": "非常相似",
        "sim_similar": "相似",
        "sim_different": "不同",
        "cmp_sim_scale": "以 49 個區域權重計算的皮爾森相關係數。非常相似：r ≥ 0.9；相似：r ≥ 0.7；不同：低於 0.7。",
        "cmp_same_emotion": "兩側顯示的是同一種情緒。請選擇兩種不同的情緒進行比較。",
        "cmp_diff_label": "差異圖：{a} − {b}",
        "cmp_diff_a": "{a}的注意力較高",
        "cmp_diff_b": "{b}的注意力較高",
        "cmp_diff_max": "色階範圍：注意力權重 ±{pp:.1f} 個百分點（最大差異）。",
        "cmp_same_region": "各情緒的查詢常常注意到同一個視覺上最顯著的區域；不同情緒之間的差異通常很小。",
        "alt_diff": "「{a}」與「{b}」注意力圖的差異，疊於中央正方形的灰階圖上",
        "icon_h": "圖像學解讀（依 Panofsky）",
        "icon_intro": "Erwin Panofsky（《圖像學研究》，1939）將藝術作品的詮釋分為三個層次。情緒模型只產生第一層；第二與第三層可由您自行選擇，查詢關於該作品的已出版來源，並在已設定 AI 模型時，請它寫出註明這些來源的草稿。",
        "icon_l1_h": "第一層・前圖像誌描述（自動產生）",
        "icon_l1_x": "不需了解主題即可看到的內容：形式、色彩，以及圖像的表現性質。",
        "icon_l1_palette": "色彩",
        "icon_l1_attrs": "視覺屬性",
        "icon_l1_expr": "表現性質（模型對 ArtEmis 標註者反應的估計）",
        "icon_l2_h": "第二層・圖像誌分析",
        "icon_l2_x": "根據藝術史與文獻知識，辨識主題、題材與象徵。",
        "icon_l2_note": "主題與象徵須靠藝術史知識辨識；本模型無法辨識它們。",
                "icon_title": "作品名稱",
        "icon_artist": "藝術家",
        "icon_date": "年代",
        "icon_style": "風格",
        "icon_genre": "類型",
        "icon_source": "資料來源：WikiArt",
        "icon_l3_h": "第三層・圖像學詮釋",
        "icon_l3_x": "更深層的意義：作品揭示了其時代、文化與創作者的哪些面向。這需要您自己的知識與判斷。",
        "icon_l3_box": "您的詮釋：您看到了什麼更深層的意義或脈絡？",
        "icon_l3_private": "不會儲存，只有您看得到。",
        "icon_match": "辨識為：{who}（相似度 {score}）",
        "icon_match_x": "依 CLIP 圖像相似度，約 49,000 件 ArtEmis（WikiArt）作品中最接近者：相似度達 {t} 以上，且比最接近的另一件作品至少高出 {m}。比對可能有誤，請對照來源確認圖像。",
        "icon_match_next": "次接近的另一件作品：{who}（相似度 {score}）",
        "icon_not_recognised": "無法辨識此作品",
        "icon_not_recognised_x": "沒有足夠相似的 ArtEmis（WikiArt）作品（門檻 {t}）。未辨識出作品就沒有來源；AI 分析只能提供未經證實的假設。",
        "icon_not_recognised_margin": "最接近的作品相似度為 {score}，但另一件作品幾乎一樣接近（差距小於 {m}），因此不採信此比對。",
        "icon_no_index": "此版本無法辨識作品（未安裝作品索引）。",
        "icon_not_recognised_tip": "提示：請改用正面拍攝、未裁切的完整作品圖像，不含畫框、反光或背景；經裁切、歪斜或翻拍的圖像常無法辨識。",
        "icon_ai_opt_in": "將此圖像傳送給 AI 模型（{provider}）進行第二／三層分析",
        "icon_ai_l2": "AI 圖像誌分析（{provider}；每項陳述應註明來源）",
        "icon_ai_unconfirmed": "未經證實的假設（AI 僅依視覺屬性推測；未辨識出作品）",
        "icon_ai_l3": "詮釋草稿（AI）",
        "icon_ai_l3_x": "僅依所引來源寫成的草稿：請先核對，再於下方寫下您自己的解讀。",
        "icon_ai_l3_none": "沒有草稿：未辨識出作品及其來源時，詮釋只會是臆測。",
        "icon_ai_uncited": "此段文字未註明來源。",
        "icon_seen": "AI 對圖像的描述（未經核實）",
        "icon_seen_x": "由 AI 模型依圖像本身寫成；沒有任何來源記載，也未經核實。",
        "icon_named_x": "未註明來源即指稱人物、聖人、故事、主題或象徵，因此未經核實。",
        "icon_flag_emotion": "注意：情緒數值是模型對 ArtEmis 標註者反應的估計，並非觀者的感受。",
        "icon_prog_sources": "正在查詢來源（Wikidata、Wikipedia、博物館典藏）…",
        "icon_prog_model": "正在詢問 AI 模型（{provider}），可能需要約一分鐘…",
        "icon_prog_done": "完成。",
        "icon_sources_h": "來源",
        "icon_sources_failed": "部分來源無法取得（{names}）。分析使用其餘來源，且不會保留重複使用，下次會以完整來源重新詢問。",
        "icon_ai_refused": "AI 模型拒絕了此請求，改為列出來源中的資料。",
        "icon_ai_truncated": "AI 回覆被截斷，內容可能不完整。",
        "icon_ai_opt_in_template": "查詢第二層的已出版來源（未設定 AI 模型；不會傳送圖像）",
        "icon_ai_x_gemini": "選用功能，預設關閉。勾選後，圖像、其第一層描述以及為辨識出的作品找到的來源會傳送至 Google 的 Gemini API（模型 {model}），並會在 Wikidata、Wikipedia 與開放的博物館典藏中查詢作品名稱與藝術家。在 Gemini 的免費方案中，Google 會使用您傳送的內容改善其產品，且可能由人工審查人員閱讀：請勿為個人或機密圖像勾選此方塊。未勾選時不會傳送任何資料，分析結果只保留於本次使用期間。",
        "icon_ai_x_ollama": "選用功能，預設關閉。勾選後，圖像、其第一層描述以及為辨識出的作品找到的來源會傳送至位於 {url} 的 Ollama 伺服器（模型 {model}）；使用預設位址時，該伺服器在本機執行。系統會在 Wikidata、Wikipedia 與開放的博物館典藏中查詢作品名稱與藝術家。未勾選時不會傳送任何資料，分析結果只保留於本次使用期間。",
        "icon_ai_x_template": "選用功能，預設關閉。未設定 AI 模型，因此圖像不會傳送至任何地方。勾選後，系統會在 Wikidata、Wikipedia 與開放的博物館典藏中查詢辨識出之作品的名稱與藝術家，第二層會列出這些來源提供的資料並註明出處；不會產生第三層草稿。未勾選時不會進行任何查詢。",
        "icon_ai_auth": "AI 服務拒絕了 API 金鑰，改為列出來源中的資料。",
        "icon_ai_rate": "已達 AI 服務的使用上限（免費方案很快就會達到），請稍後再試。改為列出來源中的資料。",
        "icon_ai_busy": "AI 模型目前忙碌中（需求量高），請稍候一分鐘再試。改為列出來源中的資料。",
        "icon_tpl_h": "來源中的資料（未使用 AI 模型）",
        "icon_tpl_empty": "來源未提供此作品的圖像誌資料（主題、Iconclass 詞彙、委託人或地點）；請參閱下方來源。",
        "icon_tpl_unmatched": "未辨識出作品，因此沒有可列出的來源，也未設定可提供假設的 AI 模型。",
        "icon_tpl_l3_none": "沒有第三層草稿：撰寫詮釋草稿需要 AI 模型（Gemini 或 Ollama）。",
        "icon_f_depicts": "描繪",
        "icon_f_main_subject": "主要主題",
        "icon_f_iconclass": "Iconclass",
        "icon_f_commissioned_by": "委託人",
        "icon_f_inception": "年代",
        "icon_f_location": "所在地",
        "icon_f_collection": "典藏",
        "icon_f_summary": "Wikipedia",
        "icon_f_museum_subjects": "博物館主題詞",
        "privacy_ai_gemini": "只有在您於圖像學解讀中勾選 AI 分析時，圖像才會離開本機：屆時會傳送至 Google 的 Gemini API；在免費方案中，Google 會使用這些內容改善其產品，且可能由人工審查人員閱讀。",
        "privacy_ai_ollama": "只有在您於圖像學解讀中勾選 AI 分析時，圖像才會離開本應用程式：屆時會傳送至位於 {url} 的 Ollama 伺服器。",
        "privacy_ai_template": "未設定 AI 模型：圖像不會傳送至任何地方。在圖像學解讀中勾選方塊，只會在網路上查詢辨識出之作品的名稱與藝術家。",
        "icon_ai_error": "無法連線至 AI 模型（網路或服務錯誤），改為列出來源中的資料。",
        "icon_ai_detail": "詳細資訊：{detail}",
        "about_panofsky_h": "圖像學解讀",
        "about_panofsky": "圖像學解讀的三個層次依據 Erwin Panofsky 的《Studies in Iconology: Humanistic Themes in the Art of the Renaissance》（New York: Oxford University Press，1939）：前圖像誌描述、圖像誌分析與圖像學詮釋。只有第一層是自動產生的；情緒模型無法辨識主題、題材或象徵。上傳的圖像會依 CLIP 相似度與約 49,000 件 ArtEmis（WikiArt）作品比對，足夠接近時即辨識出作品。若您在圖像學解讀中勾選方塊，系統會查詢關於辨識出之作品的已出版來源（WikiArt、Wikidata、Wikipedia、開放的博物館典藏）。在已設定 AI 模型時（預設為 Google Gemini，或本機的 Ollama 模型），模型會依圖像、第一層描述與這些來源寫出第二與第三層的草稿，每項陳述均註明來源；無法辨識的圖像只會得到未經證實的假設。未設定模型時，第二層會列出來源提供的資料。草稿僅供參考，並非藝術史的定論。您在詮釋欄中輸入的內容不會被儲存。",
    },
}


# ---------------------------------------------------------------- second feedback round: lookup tables
EMOTION_DEFS = {  # one plain line per emotion ("About the emotion categories")
    "en": {"amusement": "Finding something funny, playful or light-hearted.",
           "awe": "Wonder at something vast, powerful or sublime.",
           "contentment": "Feeling calm, peaceful and satisfied.",
           "excitement": "Feeling energised, thrilled or eager.",
           "anger": "Feeling irritated, offended or outraged.",
           "disgust": "Feeling repelled or revolted.",
           "fear": "Feeling threatened, anxious or scared.",
           "sadness": "Feeling sorrow, loss or melancholy.",
           "something_else": "Another emotion, or none of the eight; ArtEmis annotators then described it in words."},
    "zh": {"amusement": "覺得有趣、俏皮或輕鬆。",
           "awe": "對宏大、強大或崇高的事物感到驚嘆。",
           "contentment": "感到平靜、安詳與滿意。",
           "excitement": "感到充滿活力、激動或期待。",
           "anger": "感到惱怒、被冒犯或憤慨。",
           "disgust": "感到排斥或噁心。",
           "fear": "感到受威脅、焦慮或害怕。",
           "sadness": "感到哀傷、失落或憂鬱。",
           "something_else": "其他情緒，或不屬於以上八種；ArtEmis 標註者會以文字加以描述。"},
}

AESTHETIC_NAMES = {  # app/visual.py MEASURES
    "en": {"hue_spread": "Hue spread", "complementary": "Complementary colour pairs",
           "balance_lum_lr": "Brightness, left–right", "balance_lum_tb": "Brightness, top–bottom",
           "balance_edge_lr": "Detail, left–right", "balance_edge_tb": "Detail, top–bottom",
           "edge_density": "Edge density", "colour_entropy": "Colour entropy",
           "rms_contrast": "RMS contrast", "luminance_range": "Brightness range (P95 − P5)"},
    "zh": {"hue_spread": "色相分散度", "complementary": "互補色配對",
           "balance_lum_lr": "亮度（左右）", "balance_lum_tb": "亮度（上下）",
           "balance_edge_lr": "細節（左右）", "balance_edge_tb": "細節（上下）",
           "edge_density": "邊緣密度", "colour_entropy": "色彩熵",
           "rms_contrast": "均方根對比", "luminance_range": "亮度範圍（P95 − P5）"},
}

SIDE_NAMES = {  # (kind, side) -> the heavier half, for the balance rows
    "en": {("lum", "left"): "left brighter", ("lum", "right"): "right brighter", ("lum", "top"): "top brighter",
           ("lum", "bottom"): "bottom brighter", ("edge", "left"): "more detail left",
           ("edge", "right"): "more detail right", ("edge", "top"): "more detail at the top",
           ("edge", "bottom"): "more detail at the bottom"},
    "zh": {("lum", "left"): "左側較亮", ("lum", "right"): "右側較亮", ("lum", "top"): "上方較亮",
           ("lum", "bottom"): "下方較亮", ("edge", "left"): "左側細節較多", ("edge", "right"): "右側細節較多",
           ("edge", "top"): "上方細節較多", ("edge", "bottom"): "下方細節較多"},
}

GENRE_NAMES_ZH = {"illustration": "插畫", "religious painting": "宗教畫", "genre painting": "風俗畫",
                  "sketch and study": "素描與習作", "portrait": "肖像畫", "still life": "靜物畫"}
STYLE_NAMES_ZH = {"Art Nouveau (Modern)": "新藝術運動", "Early Renaissance": "早期文藝復興", "Baroque": "巴洛克",
                  "Post-Impressionism": "後印象派", "High Renaissance": "盛期文藝復興", "Expressionism": "表現主義",
                  "Impressionism": "印象派", "Rococo": "洛可可", "Northern Renaissance": "北方文藝復興"}


def t(lang: str, key: str, **kw) -> str:
    s = STRINGS[lang][key]
    return s.format(**kw) if kw else s


def emotion(lang: str, e: str) -> str:
    return EMOTION_NAMES[lang][e]


def sentiment(lang: str, s: str) -> str:
    return SENTIMENT_NAMES[lang][s]


def attribute(lang: str, name: str) -> str:
    return ATTRIBUTE_NAMES[lang][name]


def description(lang: str, text: str) -> str:
    return DESCRIPTIONS_ZH[text] if lang == "zh" else text


def emotion_def(lang: str, e: str) -> str:
    return EMOTION_DEFS[lang][e]


def aesthetic(lang: str, name: str) -> str:
    return AESTHETIC_NAMES[lang][name]


def side(lang: str, kind: str, which: str) -> str:
    return SIDE_NAMES[lang][(kind, which)]


def genre(lang: str, g: str) -> str:
    """WikiArt genre: 'genre painting' -> 'Genre painting' / 風俗畫 (unknown genres stay as WikiArt writes them)."""
    return GENRE_NAMES_ZH.get(g, g) if lang == "zh" else g[:1].upper() + g[1:]


def style(lang: str, s: str) -> str:
    return STYLE_NAMES_ZH.get(s, s) if lang == "zh" else s


def date(lang: str, d: str) -> str:
    """'c. 1657' -> '約 1657' in zh-TW."""
    return d.replace("c. ", "約 ") if lang == "zh" else d
