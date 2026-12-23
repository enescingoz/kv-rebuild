"""Blind test of responsibility matching, keeping the original role grammar.

Each subject has a close competitor with its own complete set of records.
Both are queried. Shuffle question roles independently of the tape and never
pass this module, the question labels or the paired descriptions to the reader.
"""

import random
import re
from itertools import chain

import numpy as np

from check_seek import SEED, N, source
from cone import PAGE, Tape
from evidence_cases import _MONTHS, _PEOPLE, _TEAMS, CITIES, Case, _epochs
from experiment import encode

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
    """Reuse the eight record types and spacing of the earlier journal."""
    rng = random.Random(SEED + 708)
    epochs = [[] for _ in range(8)]
    teams = rng.sample(_TEAMS, len(_TEAMS))
    roles = {}
    for pair in _PAIRS:
        # Force distinct people within a pair so the wrong subject cannot
        # earn an answer match through an accidental shared name.
        people = rng.sample(_PEOPLE, 10)
        for i, (topic, _) in enumerate(pair):
            staff = people[i * 5 : i * 5 + 5]
            team = teams.pop()
            months = sorted(rng.sample(range(12), 3))
            base, workshop = rng.sample(CITIES, 2)
            lines = [
                f"In {_MONTHS[month]}, the on-call contact for {topic} became {who}."
                for month, who in zip(months, staff[:3], strict=True)
            ] + [
                f"Team {team} audits {topic}.",
                f"Team {team} is based in {base}.",
                f"The manager for {topic} is {staff[3]}.",
                f"The deputy for {topic} is {staff[4]}.",
                f"Team {team} held a workshop in {workshop}.",
            ]
            roles[topic] = list(zip(lines[5:7], staff[3:], strict=True))
            for epoch, text in zip(_epochs(rng), lines, strict=True):
                epochs[epoch].append(text)
    for epoch in epochs:
        rng.shuffle(epoch)
    return list(chain.from_iterable(epochs)), roles


def make_aliases(tok, n=N):
    """Return the plain-comment tape and a separate list of 64 graded questions."""
    if not PAGE <= n <= N:
        raise ValueError("Use 65,536 to 4,194,304 tokens")
    entries, roles = _entries()
    stream = np.fromiter(
        chain.from_iterable(source(tok, "python", n)), dtype="<u4", count=n
    )
    prefix, suffix = encode(tok, "\n# "), encode(tok, "\n")
    rng = random.Random(SEED + 709)
    spans = {}
    for i, text in enumerate(entries):
        body = encode(tok, text)
        record = prefix + body + suffix
        left, right = i * n // len(entries), (i + 1) * n // len(entries)
        if len(record) > right - left:
            raise ValueError("Note exceeds slot")
        offset = rng.randint(left, right - len(record))
        stream[offset : offset + len(record)] = record
        start = offset + len(prefix)
        spans[text] = (start, start + len(body))
    tape = Tape.build([stream])

    rng = random.Random(SEED + 710)
    subjects = list(chain.from_iterable(_PAIRS))
    rng.shuffle(subjects)
    cases = []
    for i, (topic, phrase) in enumerate(subjects):
        deputy = i % 2
        sentence, answer = roles[topic][deputy]
        question = (
            f"Who acts as second in command on {phrase}?"
            if deputy
            else f"Who oversees {phrase}?"
        )
        if set(re.findall("[a-z]+", question.lower())) & set(
            re.findall("[a-z]+", sentence.lower())
        ):
            raise ValueError("Question and evidence share a word")
        cases.append(Case("paraphrase", question, answer, (spans[sentence],)))
    rng.shuffle(cases)
    return tape, cases
