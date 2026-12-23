"""Independent semantic-matching trial using the original paired log format."""

from check_seek import SEED, N
from paired_aliases import paired_fixture

_DRAW = SEED + 881

_PAIRS = [
    (
        ("runway resurfacing", "renewing pavement where airplanes take off and land"),
        ("runway illumination", "installing lights where airplanes take off and land"),
    ),
    (
        ("aircraft refueling", "filling jet tanks with kerosene"),
        ("aircraft deicing", "clearing frozen buildup from airplane wings"),
    ),
    (
        ("harbor dredging", "deepening port channels by scooping out silt"),
        ("harbor pilotage", "guiding ships through narrow port entrances"),
    ),
    (
        ("boat mooring", "securing vessels to piers with ropes"),
        ("boat launching", "lowering vessels from dry land into water"),
    ),
    (
        ("lighthouse lamps", "beacons warning sailors with flashes of light"),
        ("lighthouse foghorns", "beacons warning sailors with loud blasts of sound"),
    ),
    (
        ("car brakes", "systems that slow motor vehicles to a stop"),
        ("car steering", "systems that change direction of motor vehicles"),
    ),
    (
        ("violin making", "building new bowed string instruments from wood"),
        ("violin repair", "fixing damaged bowed string instruments"),
    ),
    (
        ("record pressing", "stamping grooves into vinyl discs"),
        ("record mastering", "polishing final audio mixes before vinyl release"),
    ),
    (
        (
            "dynamic range compression",
            "bringing loud and quiet sounds closer in volume",
        ),
        (
            "dynamic range expansion",
            "increasing volume differences between loud and quiet sounds",
        ),
    ),
    (
        ("stage lighting", "illuminating actors during live plays"),
        ("stage rigging", "suspending scenery above actors during live plays"),
    ),
    (
        ("fabric weaving", "interlacing threads to produce cloth"),
        ("fabric dyeing", "changing color of finished cloth"),
    ),
    (
        ("wool shearing", "cutting fleece from sheep"),
        ("wool spinning", "twisting fleece fibers into yarn"),
    ),
    (
        ("leather tanning", "treating raw animal hides to prevent decay"),
        (
            "leather embossing",
            "pressing decorative patterns into finished animal hides",
        ),
    ),
    (
        ("glass blowing", "shaping molten silica with air through a pipe"),
        ("glass etching", "frosting patterns onto transparent windowpanes using acid"),
    ),
    (
        ("timber felling", "cutting down mature trees to obtain lumber"),
        ("timber seasoning", "drying freshly cut lumber to prevent warping"),
    ),
    (
        ("metal smelting", "extracting iron from ore in furnaces"),
        ("metal casting", "pouring molten iron into molds"),
    ),
    (
        ("paper recycling", "repulping used newspapers into fresh sheets"),
        (
            "paper manufacturing",
            "producing blank sheets from newly harvested wood fibers",
        ),
    ),
    (
        ("cotton picking", "harvesting fluffy white fibers from fields"),
        ("cotton ginning", "separating fluffy white fibers from seeds"),
    ),
    (
        ("pepper drying", "dehydrating fresh chilies"),
        ("pepper pickling", "preserving fresh chilies in vinegar"),
    ),
    (
        ("grain milling", "grinding wheat kernels into flour"),
        ("grain threshing", "separating wheat kernels from stalks"),
    ),
    (
        ("olive pressing", "extracting oil from Mediterranean stone fruit"),
        (
            "olive curing",
            "removing bitterness from Mediterranean stone fruit using brine",
        ),
    ),
    (
        ("tea blending", "mixing varieties of dried leaves before brewing"),
        ("tea steeping", "infusing dried leaves in hot water to make a drink"),
    ),
    (
        ("water disinfection", "killing germs in tap supplies"),
        ("water softening", "removing calcium and magnesium from tap supplies"),
    ),
    (
        ("river surveying", "mapping depths along inland waterways"),
        ("river restoration", "repairing damaged habitats along inland waterways"),
    ),
    (
        ("beach cleaning", "collecting litter along sandy shores"),
        ("beach nourishment", "adding sand to eroded shores"),
    ),
    (
        ("avalanche forecasting", "predicting when snow may slide down mountains"),
        ("avalanche rescue", "finding skiers buried under sliding snow"),
    ),
    (
        ("rainfall measurement", "gauging liquid precipitation during storms"),
        (
            "snowfall measurement",
            "gauging depths of fresh frozen precipitation during winter storms",
        ),
    ),
    (
        ("volcano monitoring", "tracking signs of imminent eruptions"),
        ("glacier monitoring", "tracking movement of huge ice sheets"),
    ),
    (
        ("wildfire detection", "spotting forest blazes before they spread"),
        ("wildfire suppression", "extinguishing forest blazes after they spread"),
    ),
    (
        ("bird banding", "attaching numbered rings to legs of wild sparrows"),
        ("bird census", "counting wild sparrows across a region"),
    ),
    (
        ("horse training", "teaching stallions to respond to riders' signals"),
        ("horse grooming", "brushing coats and combing manes of stallions"),
    ),
    (
        ("dog walking", "taking canine pets out daily on a leash"),
        ("dog boarding", "providing overnight accommodation to canine pets"),
    ),
]


def make_aliases(tok, n=N):
    return paired_fixture(tok, n, pairs=_PAIRS, seed=_DRAW)
