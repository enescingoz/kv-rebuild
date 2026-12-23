"""Blind test of responsibility matching, keeping the original role grammar.

Each subject has a close competitor with its own complete set of records.
Both are queried. Shuffle question roles independently of the tape and never
pass this module, the question labels or the paired descriptions to the reader.
"""

from check_seek import SEED, N
from paired_aliases import entries_for, paired_fixture

# Original descriptions. Pairing is for challenge design and validation only.
_PAIRS = [
    (
        ("film subtitling", "adding written dialogue to movies"),
        (
            "film dubbing",
            "replacing spoken dialogue in movies with newly recorded voices",
        ),
    ),
    (
        ("theater costumes", "outfits worn by actors during stage performances"),
        ("theater props", "objects handled by actors during stage performances"),
    ),
    (
        ("wedding photography", "taking still pictures at marriage ceremonies"),
        ("wedding videography", "recording moving images at marriage ceremonies"),
    ),
    (
        ("choir rehearsals", "practice sessions where vocal ensembles sing together"),
        (
            "orchestra rehearsals",
            "practice sessions where instrumental ensembles play together",
        ),
    ),
    (
        ("piano tuning", "adjusting pitch on instruments with ivory keys"),
        ("piano transport", "moving instruments with ivory keys between venues"),
    ),
    (
        ("portrait painting", "creating oil pictures of individual faces"),
        ("landscape painting", "creating oil pictures of countryside scenes"),
    ),
    (
        ("book binding", "sewing printed pages into hard covers"),
        (
            "book proofreading",
            "spotting typographical errors in manuscripts before printing",
        ),
    ),
    (
        (
            "newsroom reporting",
            "journalists gathering firsthand accounts of breaking stories",
        ),
        ("newsroom fact checking", "verifying claims in articles before publication"),
    ),
    (
        ("bread baking", "turning yeast dough into loaves in hot ovens"),
        ("bread slicing", "cutting loaves into thin pieces"),
    ),
    (
        ("coffee roasting", "heating green beans until aromatic and brown"),
        ("coffee grinding", "crushing roasted beans into powder before brewing"),
    ),
    (
        ("vineyard harvesting", "picking ripe grapes to make wine"),
        ("vineyard planting", "putting young grapevines into soil in rows"),
    ),
    (
        ("milk pasteurization", "heating dairy liquids to destroy harmful bacteria"),
        (
            "milk homogenization",
            "breaking up fat droplets so cream stays mixed in dairy liquids",
        ),
    ),
    (
        ("cheese aging", "letting dairy wheels mature in cellars"),
        ("cheese packaging", "wrapping dairy wedges before shipment"),
    ),
    (
        ("fish farming", "raising trout in ponds"),
        ("fish smoking", "curing salmon over smoldering wood"),
    ),
    (
        ("seed banking", "preserving dormant plant embryos in vaults"),
        ("seed germination", "sprouting plants from dormant embryos"),
    ),
    (
        ("poultry feeding", "supplying grain to chickens"),
        ("poultry vaccination", "immunizing chickens against disease"),
    ),
    (
        ("passport renewal", "extending expired international identity documents"),
        (
            "passport replacement",
            "issuing substitutes when international identity documents go missing",
        ),
    ),
    (
        ("election registration", "enrolling voters before ballot day"),
        ("election counting", "adding up ballots after polls close"),
    ),
    (
        ("birth certificates", "issuing official records when babies are born"),
        ("death certificates", "issuing official records when people pass away"),
    ),
    (
        ("marriage registration", "recording legal unions between spouses"),
        ("divorce registration", "recording court orders dissolving marital unions"),
    ),
    (
        ("street naming", "choosing titles to identify roads"),
        ("street numbering", "assigning address digits to houses along roads"),
    ),
    (
        ("map digitization", "converting paper atlases into electronic files"),
        ("map printing", "reproducing digital street plans on paper"),
    ),
    (
        ("bridge design", "engineering road crossings over rivers"),
        ("bridge demolition", "dismantling old road crossings over rivers"),
    ),
    (
        ("tunnel excavation", "digging underground passages through hills"),
        ("tunnel ventilation", "circulating fresh air along underground passages"),
    ),
    (
        ("elevator maintenance", "servicing vertical lifts between floors"),
        ("escalator maintenance", "servicing moving stairways between floors"),
    ),
    (
        ("shoe repair", "mending torn footwear"),
        ("shoe polishing", "buffing leather footwear until it shines"),
    ),
    (
        ("pottery glazing", "coating clay bowls with a glossy finish"),
        ("pottery firing", "hardening clay bowls in kilns"),
    ),
    (
        ("diamond cutting", "faceting precious carbon gemstones"),
        (
            "diamond grading",
            "evaluating clarity and color of precious carbon gemstones",
        ),
    ),
    (
        ("eye surgery", "operations to replace cloudy lenses"),
        ("heart surgery", "operations to repair damaged cardiac valves"),
    ),
    (
        ("speech therapy", "helping patients pronounce words after a stroke"),
        ("physical therapy", "helping patients regain mobility after injury"),
    ),
    (
        ("sleep studies", "monitoring breathing and brain activity during slumber"),
        (
            "sleep coaching",
            "teaching bedtime habits to people struggling with insomnia",
        ),
    ),
    (
        (
            "lunar observation",
            "watching craters on Earth's natural satellite through telescopes",
        ),
        ("solar observation", "tracking sunspots through filtered telescopes"),
    ),
]


def _entries():
    return entries_for(_PAIRS, SEED + 708)


def make_aliases(tok, n=N):
    return paired_fixture(tok, n, pairs=_PAIRS, seed=SEED + 708)
