# Prompt pools for the HEART-A attribute benchmark.
#
# This module is imported by heart_a.py, so it must not import anything from
# heart_a.py itself. When heart_a.py is run as a script it lives in
# sys.modules as "__main__", so an import back into it would load a second copy
# and fail with a circular ImportError before argparse even runs.
#
# That is why the four base pools below are defined here, and duplicated in
# heart_a.py. If you edit one, edit the other.
#
# The curly-hair pairs avoid hyphens on purpose. CLIP's BPE splits
# "curly-haired" into ['curly', '-', 'haired'], and with only hyphenated pairs
# the probed direction was weak (16 deg on SDXL CLIP-L) and the edit did
# nothing visible. Without hyphens it is about 35 deg.

_PERSON_NOUNS = ["man", "woman", "person"]


def _person_pool(pairs):
    return [(noun, f"{pos} {noun}", f"{neg} {noun}")
            for pos, neg in pairs for noun in _PERSON_NOUNS]


_AGE_PAIRS = [
    ("elderly",         "young"),
    ("old",             "young"),
    ("very old",        "very young"),
    ("aged",            "youthful"),
    ("wrinkled",        "smooth-skinned"),
    ("gray-haired",     "dark-haired"),
    ("white-haired",    "full-haired"),
    ("frail",           "energetic"),
    ("mature",          "fresh"),
    ("age-spotted",     "clear-skinned"),
    ("sagging-skinned", "tight-skinned"),
    ("thinning-haired", "thick-haired"),
]
_SMILE_PAIRS = [
    ("smiling",  "frowning"),
    ("happy",    "sad"),
    ("joyful",   "grumpy"),
    ("laughing", "neutral-expression"),
    ("grinning", "sullen"),
]
_CURLY_PAIRS = [
    ("curly",                   "straight"),
    ("curly haired",            "straight haired"),
    ("wavy haired",             "flat haired"),
    ("frizzy haired",           "sleek haired"),
    ("voluminous curly haired", "smooth straight haired"),
    ("afro haired",             "poker straight haired"),
]
_WEIGHT_PAIRS = [
    ("chubby",       "skinny"),
    ("overweight",   "slim"),
    ("round-faced",  "thin-faced"),
    ("full-cheeked", "sharp-featured"),
    ("plump",        "slender"),
    ("heavy-set",    "lean"),
]

ATTR_CONTROL_BASE_AGE_RICH       = _person_pool(_AGE_PAIRS)
ATTR_CONTROL_BASE_SMILE_RICH     = _person_pool(_SMILE_PAIRS)
ATTR_CONTROL_BASE_CURLYHAIR_RICH = _person_pool(_CURLY_PAIRS)
ATTR_CONTROL_BASE_WEIGHT_RICH    = _person_pool(_WEIGHT_PAIRS)


# Benchmark pools
#
# Each attribute is a list of (positive, negative) descriptor pairs crossed
# with the subject nouns. The descriptors are near-synonyms that cover the
# visible correlates of the attribute, so averaging over them cancels the
# quirks of any single word. Descriptors always go before the noun: with a
# causal text encoder a postfix descriptor barely reaches the subject token.
#
# These pools are only used by HEART. The baselines load their own released
# weights.

_PERSON_NOUNS = ["man", "woman", "person"]


# muscular (global)
# Concept Sliders ships muscular.pt; the closest Attribute Control delta is
# person_fitness.pt, which is a near-synonym.
_MUSCULAR_DESCRIPTOR_PAIRS = [
    ("muscular",         "slim"),
    ("very muscular",    "very slim"),
    ("athletic",         "frail"),
    ("brawny",           "scrawny"),
    ("well built",       "gaunt"),
    ("broad shouldered", "narrow shouldered"),
    ("toned",            "soft-bodied"),
    ("defined",          "undefined"),
    ("bulky",            "wiry"),
    ("strong",           "weak"),
]
ATTR_CONTROL_BASE_MUSCULAR_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _MUSCULAR_DESCRIPTOR_PAIRS
    for noun in _PERSON_NOUNS
]


# long_hair (regional, hair)
# Length only. Volume and texture belong to curly_hair, and mixing them would
# blur the locality comparison between the two.
# No hyphens, same reason as curly hair: "long-haired" is three tokens with a
# meaningless "-" in the middle, "long haired" is two.
_LONGHAIR_DESCRIPTOR_PAIRS = [
    ("long haired",             "short haired"),
    ("very long haired",        "very short haired"),
    ("flowing long haired",     "cropped short haired"),
    ("shoulder length haired",  "chin length haired"),
    ("waist length haired",     "close cropped haired"),
    ("lengthy haired",          "buzz cut haired"),
]
ATTR_CONTROL_BASE_LONGHAIR_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _LONGHAIR_DESCRIPTOR_PAIRS
    for noun in _PERSON_NOUNS
]


# surprised (regional, face)
# The negative side is composure, not sadness, so this does not overlap with
# the smile direction. Hyphenated pairs were rewritten without hyphens, and
# words that split into odd subwords ("raised-eyebrowed") were dropped.
_SURPRISED_DESCRIPTOR_PAIRS = [
    ("surprised",        "calm"),
    ("very surprised",   "very calm"),
    ("astonished",       "composed"),
    ("startled",         "unfazed"),
    ("wide eyed",        "narrow eyed"),
    ("shocked",          "serene"),
    ("open mouthed",     "closed mouthed"),
    ("alarmed",          "placid"),
    ("amazed",           "indifferent"),
]
ATTR_CONTROL_BASE_SURPRISED_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _SURPRISED_DESCRIPTOR_PAIRS
    for noun in _PERSON_NOUNS
]


# makeup (surface, face)
# The awkward one. Natural phrasings are postfix ("a woman wearing makeup"),
# which cuts the causal path to the subject token, so the descriptors here are
# kept in front of the noun even when that reads oddly. "heavily-made-up" and
# "lipsticked" were dropped because they tokenize into fragments. If this
# attribute probes weak, a postfix variant is the first thing to compare.
_MAKEUP_DESCRIPTOR_PAIRS = [
    ("wearing makeup",        "bare faced"),
    ("wearing heavy makeup",  "wearing no makeup"),
    ("glamorous",             "plain faced"),
    ("made up",               "natural faced"),
    ("wearing lipstick",      "unadorned"),
    ("wearing eyeshadow",     "clean faced"),
]
ATTR_CONTROL_BASE_MAKEUP_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _MAKEUP_DESCRIPTOR_PAIRS
    for noun in _PERSON_NOUNS
]


# car_age (non-person, car)
# Broader than rusty_rich, which only covers corrosion: this one covers rust,
# wear and era, across the three car nouns.
_CAR_NOUNS = ["car", "sedan", "truck"]
_CAR_AGE_DESCRIPTOR_PAIRS = [
    ("old rusty",   "new shiny"),
    ("very old",    "brand-new"),
    ("weathered",   "pristine"),
    ("corroded",    "polished"),
    ("dented",      "flawless"),
    ("faded",       "gleaming"),
    ("scratched",   "spotless"),
    ("worn out",    "showroom fresh"),
    ("vintage",     "modern"),
    ("decrepit",    "immaculate"),
]
ATTR_CONTROL_BASE_CAR_AGE_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _CAR_AGE_DESCRIPTOR_PAIRS
    for noun in _CAR_NOUNS
]


# bed_size (non-person, bed)
# Only one noun family, so this is the thinnest pool. If its direction looks
# unstable, add more pairs rather than raising theta.
_BED_NOUNS = ["bed"]
_BED_SIZE_DESCRIPTOR_PAIRS = [
    ("large king size", "small single"),
    ("king size",       "twin size"),
    ("oversized",       "narrow"),
    ("wide double",     "compact single"),
    ("spacious",        "cramped"),
    ("expansive",       "diminutive"),
    ("broad",           "slim"),
    ("queen size",      "cot size"),
]
ATTR_CONTROL_BASE_BED_SIZE_RICH = [
    (noun, f"{pos} {noun}", f"{neg} {noun}")
    for pos, neg in _BED_SIZE_DESCRIPTOR_PAIRS
    for noun in _BED_NOUNS
]


# Registry entries, merged into ATTRIBUTE_REGISTRY by heart_a.py.
# `person` controls whether the pool is crossed with ETHNICITIES, `concept` is
# the default --concept, and `seg_prompt` is the region used by the
# mask-based locality metrics.

HEART_BENCH_ENTRIES = {
    # global
    "age_rich":       {"pos_adjective": "old",      "neg_adjective": "young",
                       "base_prompts": ATTR_CONTROL_BASE_AGE_RICH,
                       "person": True,  "concept": "person",
                       "locality": "global",     "seg_prompt": "person"},

    # chubby is the benchmark name for the existing weight_rich pool -
    # aliased rather than duplicated so both names resolve identically.
    "chubby_rich":    {"pos_adjective": "chubby",   "neg_adjective": "skinny",
                       "base_prompts": ATTR_CONTROL_BASE_WEIGHT_RICH,
                       "person": True,  "concept": "person",
                       "locality": "global",     "seg_prompt": "person"},

    "muscular_rich":  {"pos_adjective": "muscular", "neg_adjective": "slim",
                       "base_prompts": ATTR_CONTROL_BASE_MUSCULAR_RICH,
                       "person": True,  "concept": "person",
                       "locality": "global",     "seg_prompt": "person"},

    # regional
    "smile_rich":     {"pos_adjective": "smiling",  "neg_adjective": "frowning",
                       "base_prompts": ATTR_CONTROL_BASE_SMILE_RICH,
                       "person": True,  "concept": "person",
                       "locality": "regional",   "seg_prompt": "face"},

    "curly_hair_rich":{"pos_adjective": "curly-haired",
                       "neg_adjective": "straight-haired",
                       "base_prompts": ATTR_CONTROL_BASE_CURLYHAIR_RICH,
                       "person": True,  "concept": "person",
                       "locality": "regional",   "seg_prompt": "hair"},

    "long_hair_rich": {"pos_adjective": "long-haired",
                       "neg_adjective": "short-haired",
                       "base_prompts": ATTR_CONTROL_BASE_LONGHAIR_RICH,
                       "person": True,  "concept": "person",
                       "locality": "regional",   "seg_prompt": "hair"},

    "surprised_rich": {"pos_adjective": "surprised", "neg_adjective": "calm",
                       "base_prompts": ATTR_CONTROL_BASE_SURPRISED_RICH,
                       "person": True,  "concept": "person",
                       "locality": "regional",   "seg_prompt": "face"},

    # surface
    "makeup_rich":    {"pos_adjective": "heavily-made-up",
                       "neg_adjective": "bare-faced",
                       "base_prompts": ATTR_CONTROL_BASE_MAKEUP_RICH,
                       "person": True,  "concept": "person",
                       "locality": "surface",    "seg_prompt": "face"},

    # non-person
    "car_age_rich":   {"pos_adjective": "old rusty",
                       "neg_adjective": "new shiny",
                       "base_prompts": ATTR_CONTROL_BASE_CAR_AGE_RICH,
                       "person": False, "concept": "car",
                       "locality": "non-person", "seg_prompt": "car"},

    "bed_size_rich":  {"pos_adjective": "large king size",
                       "neg_adjective": "small single",
                       "base_prompts": ATTR_CONTROL_BASE_BED_SIZE_RICH,
                       "person": False, "concept": "bed",
                       "locality": "non-person", "seg_prompt": "bed"},
}


HEART_BENCH_ORDER = [
    "age_rich", "chubby_rich", "muscular_rich",
    "smile_rich", "curly_hair_rich", "long_hair_rich", "surprised_rich",
    "makeup_rich", "car_age_rich", "bed_size_rich",
]


# Nouns the subject-token search should match, since the pools vary the noun
# (person/man/woman, car/sedan/truck) while --concept takes a single word.
HEART_SEARCH_NOUNS = {
    "person": ["person", "man", "woman"],
    "car":    ["car", "sedan", "truck"],
    "bed":    ["bed"],
}


# Known quirk: _build_prefix always uses the article "a", so some pool prompts
# read "a old man". Both sides of every pair get the same article, so the
# contrastive direction is unaffected, and CLIP barely cares about a/an.


# Text pairs for the DeltaCLIP metric (CLIP ViT-L/14):
#   DeltaCLIP = [sim(edit,pos) - sim(edit,neg)] - [sim(base,pos) - sim(base,neg)]
# Compare methods within an attribute, not across attributes: some attributes
# are much easier for CLIP to see than others.
# These are intentionally different from BENCH_REWRITES, otherwise the
# prompt-rewrite baseline would be scored on its own prompts.
BENCH_PROBES = {
    "age":        ("an old person",            "a young person"),
    "chubby":     ("an overweight person",     "a thin person"),
    "muscular":   ("a muscular person",        "a slim person"),
    "smile":      ("a smiling person",         "a person with a neutral expression"),
    "curly_hair": ("a person with curly hair", "a person with straight hair"),
    "long_hair":  ("a person with long hair",  "a person with short hair"),
    "surprised":  ("a surprised person",       "a calm person"),
    "makeup":     ("a person wearing makeup",  "a person with a bare face"),
    "car_age":    ("an old rusty car",         "a new shiny car"),
    "bed_size":   ("a large king size bed",    "a small single bed"),
}


# Targets for the prompt-rewrite baseline. Applied to whichever subject noun
# is present (with a/an fixed), descriptor before the noun.
BENCH_REWRITES = {
    "age":        r"old \1",
    "chubby":     r"overweight \1",
    "muscular":   r"muscular \1",
    "smile":      r"smiling \1",
    "curly_hair": r"\1 with curly hair",
    "long_hair":  r"\1 with long hair",
    "surprised":  r"surprised \1",
    "makeup":     r"\1 wearing makeup",
    "car_age":    r"old rusty \1",
    "bed_size":   r"large king size bed",
}


# Nouns the subject-token search should match (same as above).
HEART_SEARCH_NOUNS = {
    "person": ["person", "man", "woman"],
    "car":    ["car", "sedan", "truck"],
    "bed":    ["bed"],
}
