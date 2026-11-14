"""Language metadata + the single prompt format shared by prompting, LoRA training and inference.

Keys are the lowercase column names from the xlsx files.
  code   : FLORES-200 code (used for IndicTrans2 and file naming)
  name   : English name used in prompts
  script : script name used in prompts
  xlit   : IndicXlit language code (Dogri and Devanagari-Sindhi are not supported -> Hindi model, same script)
  uroman : uroman language code
"""

LANGS = {
    "assamese":  dict(code="asm_Beng", name="Assamese",  script="Bengali-Assamese", xlit="as",  uroman="asm"),
    "bodo":      dict(code="brx_Deva", name="Bodo",      script="Devanagari",       xlit="brx", uroman="brx"),
    "bengali":   dict(code="ben_Beng", name="Bengali",   script="Bengali",          xlit="bn",  uroman="ben"),
    "odia":      dict(code="ory_Orya", name="Odia",      script="Odia",             xlit="or",  uroman="ori"),
    "dogri":     dict(code="doi_Deva", name="Dogri",     script="Devanagari",       xlit="hi",  uroman="doi"),
    "punjabi":   dict(code="pan_Guru", name="Punjabi",   script="Gurmukhi",         xlit="pa",  uroman="pan"),
    "gujarati":  dict(code="guj_Gujr", name="Gujarati",  script="Gujarati",         xlit="gu",  uroman="guj"),
    "marathi":   dict(code="mar_Deva", name="Marathi",   script="Devanagari",       xlit="mr",  uroman="mar"),
    "kannada":   dict(code="kan_Knda", name="Kannada",   script="Kannada",          xlit="kn",  uroman="kan"),
    "malayalam": dict(code="mal_Mlym", name="Malayalam", script="Malayalam",        xlit="ml",  uroman="mal"),
    "urdu":      dict(code="urd_Arab", name="Urdu",      script="Perso-Arabic",     xlit="ur",  uroman="urd"),
    # NOTE: the ICON 2026 data has Sindhi in Devanagari (not Perso-Arabic as the task page says)
    "sindhi":    dict(code="snd_Deva", name="Sindhi",    script="Devanagari",       xlit="hi",  uroman="snd"),
}

# spellings that appear in the organizers' files -> our keys
ALIASES = {"maliyalam": "malayalam", "gujarathi": "gujarati", "oriya": "odia", "bangla": "bengali"}


def norm(lang):
    l = str(lang).strip().lower()
    return ALIASES.get(l, l)


SYSTEM = ("You are a professional translator between Indian languages. "
          "Translate directly from the source language to the target language, without going through "
          "English or Hindi. Reply with the translation only, written in the {tgt_script} script. "
          "No explanations, no transliteration, no notes.")


def build_messages(src_lang, tgt_lang, src_text, shots=(), romanized=False, tgt_romanized=False):
    """Chat messages for one translation request.

    shots: list of (src_text, tgt_text) examples for the same direction (already romanized if needed).
    romanized: whether the source text is in Latin script (changes the wording only).
    """
    s, t = LANGS[norm(src_lang)], LANGS[norm(tgt_lang)]
    src_desc = f"{s['name']} (romanized in Latin script)" if romanized else f"{s['name']} ({s['script']} script)"
    tgt_desc = f"{t['name']} (romanized in Latin script)" if tgt_romanized else f"{t['name']} ({t['script']} script)"
    parts = [f"Translate from {src_desc} to {tgt_desc}."]
    if shots:
        parts.append("Examples:")
        for ex_src, ex_tgt in shots:
            parts.append(f"{s['name']}: {ex_src}\n{t['name']}: {ex_tgt}")
        parts.append("Now translate this sentence:")
    parts.append(f"{s['name']}: {src_text}\n{t['name']}:")
    system = SYSTEM.format(tgt_script=t["script"])
    if tgt_romanized:
        system = SYSTEM.format(tgt_script="Latin").replace("written in the Latin script", "written in romanized form (Latin script)").replace(" no transliteration,", "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)}]


import re as _re
_THINK = _re.compile(r"<think>.*?</think>", _re.DOTALL)


def render_prompt(tok, messages, model_name=""):
    """Chat-template a message list for generation, with thinking disabled.
    Sarvam models: append the <|nothink|> tag to the user turn and pre-fill an empty think block."""
    sarvam = "sarvam" in model_name.lower()
    if sarvam and not messages[-1]["content"].endswith("<|nothink|>"):
        messages = messages[:-1] + [dict(messages[-1], content=messages[-1]["content"] + "<|nothink|>")]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if sarvam:
        prompt += "<think></think>\n"
    return prompt


def clean_output(text):
    """First non-empty line of the model output, stripped of think blocks, quotes and labels."""
    text = _THINK.sub("", text)
    if "<think>" in text:            # unclosed reasoning: nothing usable before it
        text = text.split("<think>")[0]
    text = text.replace("</think>", "")
    for line in text.strip().splitlines():
        line = line.strip().strip('"\u201c\u201d\u2018\u2019\'')
        if line:
            if ":" in line[:25]:  # strip a leading "Punjabi:" style label
                head, _, rest = line.partition(":")
                if head.strip().istitle() and rest.strip():
                    line = rest.strip().strip('"\u201c\u201d\u2018\u2019\'')
            return line
    return ""


# ---- script detection (safety net: romanize by the script a sentence is actually written in) ----
_SCRIPT_BLOCKS = [  # (lo, hi, IndicXlit code for that script)
    (0x0900, 0x097F, "hi"), (0x0980, 0x09FF, "bn"), (0x0A00, 0x0A7F, "pa"), (0x0A80, 0x0AFF, "gu"),
    (0x0B00, 0x0B7F, "or"), (0x0C80, 0x0CFF, "kn"), (0x0D00, 0x0D7F, "ml"), (0x0600, 0x06FF, "ur"),
]


def detect_xlit_code(text, default):
    """IndicXlit code for the dominant script in `text`; `default` if nothing matches (e.g. digits only).
    Keeps language-specific models (as, brx, ...) when their script matches; otherwise falls back by script."""
    counts = {}
    for ch in text:
        o = ord(ch)
        for lo, hi, code in _SCRIPT_BLOCKS:
            if lo <= o <= hi:
                counts[code] = counts.get(code, 0) + 1
                break
    if not counts:
        return default
    best = max(counts, key=counts.get)
    same_script = {"as": "bn", "brx": "hi", "mr": "hi", "sd": "ur"}
    return default if same_script.get(default, default) == best else best
