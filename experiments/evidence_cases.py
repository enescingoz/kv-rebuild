"""Synthetic questions over a journal interleaved with Python source.

Each split has 64 distinct subjects with the same eight types of entry per
subject. Both splits use the same schema and templates, with disjoint
subject lists and independently sampled assignments, dates, and locations. Dates
within a subject are increasing and refer to one calendar year.

Choose a marked journal or ordinary Python comments. Only the grader needs
Case objects. Build the search index from the tape and supply the question
alone to the system under test.
"""

import random
import re
from dataclasses import dataclass
from itertools import chain, permutations

import numpy as np

from check_seek import SEED, N, source
from cone import PAGE, Tape
from experiment import encode
from recall import NAMES as CITIES


@dataclass(frozen=True)
class Case:
    kind: str
    question: str
    answer: str
    evidence: tuple[tuple[int, int], ...]  # Half-open token spans, in reasoning order


# No case-insensitive word in a paraphrase question may occur in its answer
# sentence, even a stopword. These are manually authored, not model-generated.
_ALIASES = {
    "dev": {
        "payroll": "employee salaries",
        "cold storage": "refrigerated warehousing",
        "parking permits": "vehicle space authorizations",
        "first aid": "emergency medical assistance",
        "waste disposal": "garbage removal",
        "software licensing": "application usage rights",
        "restaurant reservations": "dining table bookings",
        "tuition assistance": "education fee subsidies",
        "parcel delivery": "package distribution",
        "property insurance": "building damage coverage",
        "air travel": "passenger flights",
        "product returns": "merchandise sent back by buyers",
        "fleet maintenance": "company vehicle repairs",
        "document shredding": "confidential paper destruction",
        "holiday scheduling": "vacation planning",
        "noise control": "sound reduction",
    },
    "test": {
        "childcare": "daytime supervision of young children",
        "pest control": "rodent extermination",
        "customs clearance": "border checks on imported goods",
        "building security": "protection of company premises",
        "staff recruitment": "hiring new employees",
        "invoice processing": "handling supplier bills",
        "fire drills": "practice evacuations during simulated blazes",
        "stormwater drainage": "rain runoff channels",
        "account recovery": "regaining access after lost passwords",
        "language interpretation": "spoken translation",
        "solar power": "electricity from sunlight",
        "medical leave": "sick days",
        "commuter benefits": "subsidies on journeys to work",
        "public relations": "media outreach",
        "stocktaking": "inventory counts",
        "legal advice": "guidance on matters of law",
    },
}

# Other subjects get identical records. Sixteen of these are left unqueried.
_SUBJECTS = {
    "dev": (
        "rail tickets|kitchen hygiene|warehouse shelving|guest badges|"
        "laptop repairs|supply orders|grant proposals|conference rooms|"
        "catering|apprenticeships|insurance renewals|customer feedback|"
        "archive storage|fitness classes|visitor parking|local mail|"
        "travel budgets|device recycling|uniform cleaning|server cooling|"
        "online advertising|social events|crop irrigation|digital publishing|"
        "property inspections|bonus payments|road safety|telephone repairs|"
        "financial reporting|van rentals|luggage handling|document scanning|"
        "airport shuttles|fuel cards|acoustic testing|campus tours|"
        "night shifts|dispatch scheduling|emergency supplies|cafeteria menus|"
        "courier routes|rental contracts|shift premiums|stationery supplies|"
        "training budgets|swimming lessons|recycling bins|sales commissions"
    ),
    "test": (
        "contract disputes|travel visas|loading docks|loan applications|"
        "press releases|agency staffing|museum exhibits|budget reviews|"
        "asbestos removal|safety signage|water meters|factory inspections|"
        "annual reports|network access|tax filings|energy rebates|"
        "warehouse alarms|veterinary services|equipment audits|crop yields|"
        "public transport|office lighting|hearing tests|sporting events|"
        "rental deposits|library loans|office furniture|airport security|"
        "podcast production|community grants|flood barriers|preschool meals|"
        "data privacy|freight costs|tree planting|first responders|"
        "patient billing|vendor payments|lobby renovations|generator repairs|"
        "software testing|conference translation|packaging standards|garden care|"
        "expense claims|building permits|wind farms|retirement planning"
    ),
}

# fmt: off
_TEAMS = [
    "Alder", "Birch", "Cedar", "Delta", "Elm", "Fern", "Grove", "Hawk", "Ice",
    "Jade", "Kestrel", "Larch", "Maple", "North", "Oak", "Pine", "Quartz",
    "Rose", "Swift", "Tide", "Unity", "Vale", "West", "Yew", "Zinc", "Atlas",
    "Beacon", "Comet", "Dawn", "Ember", "Falcon", "Gold", "Harbor", "Indigo",
    "Juniper", "Kite", "Lotus", "Mist", "Nova", "Orbit", "Pearl", "River",
    "Silver", "Tiger", "Violet", "Willow", "Arrow", "Breeze", "Cloud", "Dune",
    "Echo", "Frost", "Granite", "Hazel", "Jasper", "Lake", "Moss", "Ocean",
    "Plum", "Ridge", "Star", "Tulip", "Wave", "Zen",
]
_PEOPLE = [
    "Adam", "Bea", "Chloe", "David", "Elena", "Felix", "Grace", "Henry", "Iris",
    "Jack", "Kate", "Leon", "Maya", "Nina", "Oscar", "Paul", "Quinn", "Rosa",
    "Sam", "Tom", "Uma", "Vera", "Will", "Zoe", "Alice", "Ben", "Carla", "Dean",
    "Eva", "Frank", "Gina", "Hugo", "Julia", "Ken", "Lily", "Mark", "Nora",
    "Owen", "Peter", "Rachel", "Sarah", "Tim",
]
_MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]
# fmt: on
_HEADER = "\n# Log: "
_MAX_NOTE = 96


def notes(tok, tape):
    """Scan every page for framed notes, including notes straddling page ends.

    The header, body, and newline are tokenized separately to make exact token
    boundaries unambiguous. This reader needs no seed, label, or saved offsets.
    """
    header = encode(tok, _HEADER)
    (newline,) = encode(tok, "\n")
    base, buf = -PAGE, ()
    for offset in tape.find(header):
        start = offset + len(header)
        if start + _MAX_NOTE > base + len(buf):
            base = start
            buf = tape.read(start, min(tape.size, start + PAGE))
        ids = buf[start - base : start - base + _MAX_NOTE]
        ends = np.flatnonzero(ids == newline)
        if not len(ends) or not ends[0]:
            raise ValueError(f"Incomplete or empty note at {offset}")
        length = int(ends[0])
        yield start, start + length, tok.decode(ids[:length].tolist())


def _epochs(rng):
    # Place each subject once in every eighth of the archive. Leave a gap
    # between changes, and separate linked facts by at least two eighths.
    updates = [x + i for i, x in enumerate(sorted(rng.sample(range(6), 3)))]
    free = [x for x in range(8) if x not in updates]
    # Both locations must be far from the assignment, independent of which
    # question we ask. Five distinct slots always contain such a triple.
    audit, office, workshop = rng.choice(
        [
            (x, y, z)
            for x, y, z in permutations(free, 3)
            if min(abs(x - y), abs(x - z)) >= 3
        ]
    )
    staff = [x for x in free if x not in (audit, office, workshop)]
    rng.shuffle(staff)
    return [*updates, audit, office, *staff, workshop]


def _journal(rng, split):
    # Allocate roles and cities independently of the eventual question.
    topics = [*_ALIASES[split], *_SUBJECTS[split].split("|")]
    rng.shuffle(topics)
    epochs = [[] for _ in range(8)]
    rows = {}
    for topic, team in zip(topics, rng.sample(_TEAMS, len(topics)), strict=True):
        dates = sorted(rng.sample(range(12), 3))
        staff = rng.sample(_PEOPLE, 5)
        city, workshop = rng.sample(CITIES, 2)
        entries = [
            f"In {_MONTHS[month]}, the on-call contact for {topic} became {name}."
            for month, name in zip(dates, staff[:3], strict=True)
        ] + [
            f"Team {team} audits {topic}.",
            f"Team {team} is based in {city}.",
            f"The manager for {topic} is {staff[3]}.",
            f"The deputy for {topic} is {staff[4]}.",
            f"Team {team} held a workshop in {workshop}.",
        ]
        rows[topic] = (entries, staff, city, workshop)
        for epoch, entry in zip(_epochs(rng), entries, strict=True):
            epochs[epoch].append(entry)
    for epoch in epochs:
        rng.shuffle(epoch)
    return list(chain.from_iterable(epochs)), rows


def _questions(rng, split, rows, positions):
    cases = []

    def add(kind, question, answer, *docs):
        cases.append(Case(kind, question, answer, tuple(positions[d] for d in docs)))

    aliases = list(_ALIASES[split].items())
    rng.shuffle(aliases)
    for i, (topic, alias) in enumerate(aliases):
        docs, staff, _, _ = rows[topic]
        q = (
            f"Who acts as second in command on {alias}?"
            if i % 2
            else f"Who oversees {alias}?"
        )
        sentence = docs[5 + i % 2]
        if set(re.findall("[a-z]+", q.lower())) & set(
            re.findall("[a-z]+", sentence.lower())
        ):
            raise ValueError("Paraphrase has a shared word")
        add("paraphrase", q, staff[3 + i % 2], sentence)

    subjects = rng.sample(_SUBJECTS[split].split("|"), 32)
    for i, topic in enumerate(subjects[:16]):
        docs, staff, _, _ = rows[topic]
        q = (
            f"Who was the on-call contact for {topic} just before the latest change?"
            if i % 2
            else f"Who is the current on-call contact for {topic}?"
        )
        add("temporal", q, staff[2 - i % 2], *docs[:3])
    for i, topic in enumerate(subjects[16:]):
        docs, _, city, workshop = rows[topic]
        if i % 2:
            q = f"In what city did the team auditing {topic} hold a workshop?"
            add("multihop", q, workshop, docs[3], docs[7])
        else:
            q = f"In what city is the team auditing {topic} based?"
            add("multihop", q, city, docs[3], docs[4])
    rng.shuffle(cases)
    return cases


def make_cases(tok, n=N, seed=SEED, split="test", *, plain=False):
    """Create a sealed archive and separate labels. Keep labels out of the reader.

    Fix n, seed and split for paired trials. The question draw follows insertion
    jitter, so changing n can select different questions.
    """
    if split not in _ALIASES or n < PAGE:
        raise ValueError("Use dev or test and at least 65,536 tokens")
    rng = random.Random(f"{split}/{seed}")
    entries, rows = _journal(rng, split)
    stream = np.fromiter(
        chain.from_iterable(source(tok, "python", n)), dtype="<u4", count=n
    )
    header, end = encode(tok, _HEADER), encode(tok, "\n")
    prefix = encode(tok, "\n# ") if plain else header
    positions = {}
    for i, text in enumerate(entries):
        body = encode(tok, text)
        record = prefix + body + end
        lo, hi = i * n // len(entries), (i + 1) * n // len(entries)
        if len(body) >= _MAX_NOTE or len(record) > hi - lo:
            raise ValueError("Note exceeds slot")
        # Keep the body at the same offset in both variants so that changing
        # the header cannot change query selection or the reasoning distances.
        shift = len(header) - len(prefix)
        offset = rng.randint(lo, hi - len(record) - shift) + shift
        stream[offset : offset + len(record)] = record
        start = offset + len(prefix)
        positions[text] = (start, start + len(body))
    tape = Tape.build([stream])
    return tape, _questions(rng, split, rows, positions)
