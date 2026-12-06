"""Word categories for the things-vs-operations test.

Fixed BEFORE the Qwen run (Dec 5 2026). The contrasts are built so that the
obvious boring explanations are held equal:

  mental_verb   vs physical_verb   both verbs              -> grammar held equal
  mental_noun   vs concrete_noun   both nouns              -> grammar held equal
  mental_noun   vs abstract_noun   both abstract nouns     -> concreteness held equal
  question/logic, modal vs plain_function  all function words -> 'function word' held equal

Frequency and unembedding norm are handled as covariates in operations.py.
Only words that are a single Qwen token (with a leading space) are used.
"""

CATEGORIES = {
    "mental_verb": """think know believe understand decide consider remember forget imagine wonder
        guess suppose assume realize notice expect doubt trust learn calculate compute solve explain
        compare evaluate judge plan predict infer reason analyze choose recognize intend figure prove
        estimate interpret conclude determine verify agree mean""".split(),
    "physical_verb": """run walk eat drink throw cut push pull jump swim sit stand climb carry hit kick
        sleep cook wash build break open close drive fly fall lift dig burn catch hold grab drop pour
        shake wear ride dance sing paint""".split(),
    "mental_noun": """idea thought reason belief knowledge memory decision theory opinion concept logic
        question answer problem solution guess doubt attention intention meaning mind sense judgment
        proof argument choice purpose""".split(),
    "concrete_noun": """bird dog cat tree house car water stone table chair door window river mountain
        apple bread butter milk horse fish king earth sun moon star book phone device hand head eye
        flower garden road ship train glass paper box bed shoe coat egg salt gold iron rock sand snow
        rain fire wood""".split(),
    "abstract_noun": """time money price law government history power freedom peace war culture economy
        value quality energy health rule policy rights market industry population""".split(),
    "question_logic": """how why what which when where who whom whether because therefore thus hence
        although unless since""".split(),
    "modal": """can could should would might must may will shall""".split(),
    "plain_function": """the and with from into under over about after before between through for but
        not all some this that these those very also just only onto upon""".split(),
    "concrete_adj": """red blue green yellow black white hot cold wet dry heavy soft hard round tall
        small big""".split(),
}

# the pre-registered contrasts: (operation-side, thing-side, what is held equal)
CONTRASTS = [
    ("mental_verb", "physical_verb", "both verbs"),
    ("mental_noun", "concrete_noun", "both nouns"),
    ("mental_noun", "abstract_noun", "both abstract nouns"),
    ("question_logic", "plain_function", "all function words"),
    ("modal", "plain_function", "all function words"),
]


def category_of():
    out = {}
    for c, ws in CATEGORIES.items():
        for w in ws:
            out.setdefault(w, c)
    return out


def single_token_ids(tok, words):
    """Map word -> token id for words that are one token with a leading space."""
    out = {}
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            out[w] = ids[0]
    return out
