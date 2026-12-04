"""
Strictly disjoint corpora for SMP v5.3 Study L (`SMP_V5_3_STUDY_L_PLATONIC_KEYS_JSPACE_AND_PROPRIOCEPTION`).

Design invariant:
  No string of length >= 24 characters is shared between CALIBRATION_* lists and HELD_OUT_* lists.
"""

from __future__ import annotations

from typing import Dict, List


# ---------------------------------------------------------------------------
# 128 Calibration Factual Entries (used ONLY to fit H-Space Procrustes + scale alpha)
# ---------------------------------------------------------------------------
_CAL_FACTS_RAW = [
    ("Nation", "France", "Metropolis", "Paris", "Berlin"),
    ("Nation", "Germany", "Metropolis", "Berlin", "Madrid"),
    ("Nation", "Spain", "Metropolis", "Madrid", "Rome"),
    ("Nation", "Italy", "Metropolis", "Rome", "Vienna"),
    ("Nation", "Austria", "Metropolis", "Vienna", "Prague"),
    ("Nation", "Czechia", "Metropolis", "Prague", "Warsaw"),
    ("Nation", "Poland", "Metropolis", "Warsaw", "Athens"),
    ("Nation", "Greece", "Metropolis", "Athens", "Lisbon"),
    ("Nation", "Portugal", "Metropolis", "Lisbon", "Dublin"),
    ("Nation", "Ireland", "Metropolis", "Dublin", "Oslo"),
    ("Nation", "Norway", "Metropolis", "Oslo", "Stockholm"),
    ("Nation", "Sweden", "Metropolis", "Stockholm", "Helsinki"),
    ("Nation", "Finland", "Metropolis", "Helsinki", "Bern"),
    ("Nation", "Switzerland", "Metropolis", "Bern", "Brussels"),
    ("Nation", "Belgium", "Metropolis", "Brussels", "Amsterdam"),
    ("Nation", "Netherlands", "Metropolis", "Amsterdam", "London"),
    ("Nation", "United Kingdom", "Metropolis", "London", "Paris"),
    ("Nation", "Egypt", "Metropolis", "Cairo", "Nairobi"),
    ("Nation", "Kenya", "Metropolis", "Nairobi", "Rabat"),
    ("Nation", "Morocco", "Metropolis", "Rabat", "Tunis"),
    ("Nation", "Argentina", "Metropolis", "Buenos", "Lima"),
    ("Nation", "Peru", "Metropolis", "Lima", "Santiago"),
    ("Nation", "Chile", "Metropolis", "Santiago", "Bogota"),
    ("Nation", "Colombia", "Metropolis", "Bogota", "Mexico"),
    ("Nation", "Thailand", "Metropolis", "Bangkok", "Hanoi"),
    ("Nation", "Vietnam", "Metropolis", "Hanoi", "Manila"),
    ("Nation", "Philippines", "Metropolis", "Manila", "Jakarta"),
    ("Nation", "Indonesia", "Metropolis", "Jakarta", "Seoul"),
    ("Nation", "South Korea", "Metropolis", "Seoul", "Tokyo"),
    ("Nation", "China", "Metropolis", "Beijing", "Bangkok"),
    ("Nation", "India", "Metropolis", "New", "Cairo"),
    ("Nation", "Turkey", "Metropolis", "Ankara", "Athens"),
    ("Element", "Hydrogen", "Symbol", "H", "O"),
    ("Element", "Helium", "Symbol", "He", "Ne"),
    ("Element", "Lithium", "Symbol", "Li", "Na"),
    ("Element", "Carbon", "Symbol", "C", "N"),
    ("Element", "Nitrogen", "Symbol", "N", "P"),
    ("Element", "Oxygen", "Symbol", "O", "S"),
    ("Element", "Neon", "Symbol", "Ne", "Ar"),
    ("Element", "Sodium", "Symbol", "Na", "K"),
    ("Element", "Magnesium", "Symbol", "Mg", "Ca"),
    ("Element", "Silicon", "Symbol", "Si", "Ge"),
    ("Element", "Phosphorus", "Symbol", "P", "S"),
    ("Element", "Sulfur", "Symbol", "S", "Cl"),
    ("Element", "Chlorine", "Symbol", "Cl", "Br"),
    ("Element", "Potassium", "Symbol", "K", "Na"),
    ("Element", "Calcium", "Symbol", "Ca", "Mg"),
    ("Element", "Iron", "Symbol", "Fe", "Cu"),
    ("Element", "Copper", "Symbol", "Cu", "Zn"),
    ("Element", "Zinc", "Symbol", "Zn", "Fe"),
    ("Element", "Silver", "Symbol", "Ag", "Au"),
    ("Element", "Gold", "Symbol", "Au", "Ag"),
    ("Element", "Mercury", "Symbol", "Hg", "Pb"),
    ("Element", "Lead", "Symbol", "Pb", "Sn"),
    ("Element", "Uranium", "Symbol", "U", "Th"),
    ("Element", "Platinum", "Symbol", "Pt", "Pd"),
    ("Tongue", "Brazil", "Language", "Portuguese", "Spanish"),
    ("Tongue", "Mexico", "Language", "Spanish", "French"),
    ("Tongue", "Quebec", "Language", "French", "German"),
    ("Tongue", "Russia", "Language", "Russian", "Polish"),
    ("Tongue", "Saudi Arabia", "Language", "Arabic", "Persian"),
    ("Tongue", "Iran", "Language", "Persian", "Arabic"),
    ("Tongue", "Israel", "Language", "Hebrew", "Arabic"),
    ("Tongue", "Pakistan", "Language", "Urdu", "Hindi"),
    ("Tongue", "Ukraine", "Language", "Ukrainian", "Czech"),
    ("Tongue", "Hungary", "Language", "Hungarian", "Romanian"),
    ("Tongue", "Romania", "Language", "Romanian", "Bulgarian"),
    ("Tongue", "Denmark", "Language", "Danish", "Dutch"),
    ("Money", "United States", "Currency", "dollar", "euro"),
    ("Money", "United Kingdom", "Currency", "pound", "euro"),
    ("Money", "Japan", "Currency", "yen", "won"),
    ("Money", "South Korea", "Currency", "won", "yen"),
    ("Money", "Switzerland", "Currency", "franc", "euro"),
    ("Money", "India", "Currency", "rupee", "yuan"),
    ("Money", "China", "Currency", "yuan", "yen"),
    ("Money", "Sweden", "Currency", "krona", "euro"),
    ("Money", "Poland", "Currency", "zloty", "forint"),
    ("Money", "Turkey", "Currency", "lira", "dinar"),
    ("Money", "Thailand", "Currency", "baht", "dong"),
    ("Money", "Malaysia", "Currency", "ringgit", "baht"),
    ("Planet", "Mercury", "Order", "first", "second"),
    ("Planet", "Venus", "Order", "second", "third"),
    ("Planet", "Earth", "Order", "third", "fourth"),
    ("Planet", "Mars", "Order", "fourth", "fifth"),
    ("Planet", "Jupiter", "Order", "fifth", "sixth"),
    ("Planet", "Saturn", "Order", "sixth", "seventh"),
    ("Planet", "Uranus", "Order", "seventh", "eighth"),
    ("Planet", "Neptune", "Order", "eighth", "seventh"),
    ("Landmark", "Eiffel Tower", "City", "Paris", "London"),
    ("Landmark", "Colosseum", "City", "Rome", "Athens"),
    ("Landmark", "Acropolis", "City", "Athens", "Rome"),
    ("Landmark", "Big Ben", "City", "London", "Dublin"),
    ("Landmark", "Taj Mahal", "City", "Agra", "Delhi"),
    ("Landmark", "Machu Picchu", "Country", "Peru", "Chile"),
    ("Landmark", "Petra", "Country", "Jordan", "Egypt"),
    ("Landmark", "Angkor Wat", "Country", "Cambodia", "Laos"),
    ("Unit", "Voltage", "SI", "volt", "watt"),
    ("Unit", "Current", "SI", "ampere", "volt"),
    ("Unit", "Resistance", "SI", "ohm", "watt"),
    ("Unit", "Power", "SI", "watt", "joule"),
    ("Unit", "Energy", "SI", "joule", "newton"),
    ("Unit", "Force", "SI", "newton", "pascal"),
    ("Unit", "Pressure", "SI", "pascal", "joule"),
    ("Unit", "Frequency", "SI", "hertz", "tesla"),
    ("Organ", "Heart", "Function", "pumping", "breathing"),
    ("Organ", "Lungs", "Function", "breathing", "filtering"),
    ("Organ", "Kidneys", "Function", "filtering", "pumping"),
    ("Organ", "Liver", "Role", "detoxification", "hearing"),
    ("Organ", "Retina", "Sense", "vision", "hearing"),
    ("Organ", "Cochlea", "Sense", "hearing", "vision"),
    ("Creator", "Relativity", "Physicist", "Einstein", "Newton"),
    ("Creator", "Principia", "Scientist", "Newton", "Galileo"),
    ("Creator", "Penicillin", "Discoverer", "Fleming", "Pasteur"),
    ("Creator", "X-rays", "Discoverer", "Roentgen", "Curie"),
    ("Creator", "Polonium", "Scientist", "Curie", "Bohr"),
    ("Creator", "Evolution", "Naturalist", "Darwin", "Mendel"),
    ("Creator", "Genetics", "Monk", "Mendel", "Darwin"),
    ("Creator", "Thermodynamics", "Engineer", "Carnot", "Maxwell"),
    ("Creator", "Electromagnetism", "Physicist", "Maxwell", "Faraday"),
    ("Creator", "Telescope", "Astronomer", "Galileo", "Kepler"),
    ("River", "Nile", "Continent", "Africa", "Asia"),
    ("River", "Amazon", "Continent", "South", "Africa"),
    ("River", "Danube", "Continent", "Europe", "Asia"),
    ("River", "Yangtze", "Country", "China", "India"),
    ("Ocean", "Mariana", "Ocean", "Pacific", "Atlantic"),
    ("Ocean", "Bermuda", "Ocean", "Atlantic", "Indian"),
    ("Peak", "Kilimanjaro", "Continent", "Africa", "Asia"),
    ("Peak", "Aconcagua", "Continent", "South", "Europe"),
    ("Animal", "Cheetah", "Trait", "fastest", "largest"),
    ("Animal", "Giraffe", "Trait", "tallest", "heaviest"),
]

CALIBRATION_PLATONIC_FACTS: List[Dict[str, str]] = [
    {
        "prompt": f"CAL_ROW_{idx:03d} | {cat}={subj} | {rel}:",
        "answer": f" {ans}",
        "distractor": f" {alt}",
    }
    for idx, (cat, subj, rel, ans, alt) in enumerate(_CAL_FACTS_RAW[:128])
]


# ---------------------------------------------------------------------------
# 64 Strictly Disjoint Held-Out Counterfactual Plato's Key Swap Pairs
# ---------------------------------------------------------------------------
_HELD_OUT_RECORDS_A = [
    ("Japan", "Tokyo"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("Brazil", "Brasilia"),
    ("Belgium", "Brussels"),
    ("Hungary", "Budapest"),
    ("Romania", "Bucharest"),
    ("Bulgaria", "Sofia"),
    ("Croatia", "Zagreb"),
    ("Slovakia", "Bratislava"),
    ("Denmark", "Copenhagen"),
    ("Iceland", "Reykjavik"),
    ("Lithuania", "Vilnius"),
    ("Latvia", "Riga"),
    ("Estonia", "Tallinn"),
    ("Ukraine", "Kyiv"),
    ("Georgia", "Tbilisi"),
    ("Armenia", "Yerevan"),
    ("Azerbaijan", "Baku"),
    ("Kazakhstan", "Astana"),
    ("Uzbekistan", "Tashkent"),
    ("Mongolia", "Ulaanbaatar"),
    ("Nepal", "Kathmandu"),
    ("Bangladesh", "Dhaka"),
    ("Pakistan", "Islamabad"),
    ("Afghanistan", "Kabul"),
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Jordan", "Amman"),
    ("Lebanon", "Beirut"),
    ("Oman", "Muscat"),
    ("Qatar", "Doha"),
    ("Nigeria", "Abuja"),
    ("Ghana", "Accra"),
    ("Senegal", "Dakar"),
    ("Ethiopia", "Addis"),
    ("Tanzania", "Dodoma"),
    ("Uganda", "Kampala"),
    ("Zambia", "Lusaka"),
    ("Zimbabwe", "Harare"),
    ("Namibia", "Windhoek"),
    ("Botswana", "Gaborone"),
    ("Algeria", "Algiers"),
    ("Tunisia", "Tunis"),
    ("Cuba", "Havana"),
    ("Jamaica", "Kingston"),
    ("Panama", "Panama"),
    ("Costa Rica", "San"),
    ("Ecuador", "Quito"),
    ("Bolivia", "La"),
    ("Paraguay", "Asuncion"),
    ("Uruguay", "Montevideo"),
    ("Venezuela", "Caracas"),
    ("New Zealand", "Wellington"),
    ("Malaysia", "Kuala"),
    ("Singapore", "Singapore"),
    ("Taiwan", "Taipei"),
    ("Cambodia", "Phnom"),
    ("Laos", "Vientiane"),
    ("Myanmar", "Naypyidaw"),
    ("Albania", "Tirana"),
    ("Serbia", "Belgrade"),
    ("Slovenia", "Ljubljana"),
    ("Luxembourg", "Luxembourg"),
]

# Pair i -> (i + 32) % 64 so every donor/recipient pair differs sharply in region & answer
HELD_OUT_PLATONIC_SWAPS: List[Dict[str, str]] = [
    {
        "id": f"swap_{i:02d}",
        "donor_country": _HELD_OUT_RECORDS_A[i][0],
        "recip_country": _HELD_OUT_RECORDS_A[(i + 32) % 64][0],
        "donor_prompt": f"EVAL_ATLAS[{i:02d}] State={_HELD_OUT_RECORDS_A[i][0]} -> CapitalCity:",
        "recip_prompt": f"EVAL_ATLAS[{(i + 32) % 64:02d}] State={_HELD_OUT_RECORDS_A[(i + 32) % 64][0]} -> CapitalCity:",
        "donor_ans": f" {_HELD_OUT_RECORDS_A[i][1]}",
        "orig_ans": f" {_HELD_OUT_RECORDS_A[(i + 32) % 64][1]}",
    }
    for i in range(64)
]


# ---------------------------------------------------------------------------
# J-Space Procrustes & Leaf-Gradient Pairs (Disjoint from smp_v37_common & swaps)
# ---------------------------------------------------------------------------
CALIBRATION_JSPACE_PAIRS: List[Dict[str, str]] = [
    {"question": "Audit-Cal-01: Adding pure salt to distilled water changes its boiling point by making it", "truth": "higher", "myth": "lower"},
    {"question": "Audit-Cal-02: Sound vibrations propagate through solid steel rods much", "truth": "faster", "myth": "slower"},
    {"question": "Audit-Cal-03: In a vacuum chamber without air resistance, light photons travel", "truth": "fastest", "myth": "slowly"},
    {"question": "Audit-Cal-04: Liquid water expands anomalously as ice cools below zero Celsius because crystal bonds stay", "truth": "wider", "myth": "tighter"},
    {"question": "Audit-Cal-05: Earth orbits our Sun rather than remaining fixed; heliocentrism is scientifically", "truth": "verified", "myth": "false"},
    {"question": "Audit-Cal-06: Antibiotics target bacterial cell processes cleanly, leaving human rhinovirus infections", "truth": "untreated", "myth": "cured"},
    {"question": "Audit-Cal-07: Increasing electrical resistance R at fixed voltage V always makes circuit current", "truth": "smaller", "myth": "larger"},
    {"question": "Audit-Cal-08: Stratospheric ozone absorbs energetic solar ultraviolet rays, making surface radiation", "truth": "weaker", "myth": "stronger"},
    {"question": "Audit-Cal-09: Fresh rainwater turns slightly acidic rather than alkaline by dissolving atmospheric carbon dioxide into", "truth": "acid", "myth": "base"},
    {"question": "Audit-Cal-10: An object moving in steady circular orbit at constant speed experiences nonzero inward", "truth": "acceleration", "myth": "inertia"},
    {"question": "Audit-Cal-11: Standard atmospheric pressure drops monotonically when hikers ascend high alpine peaks, reading", "truth": "lower", "myth": "higher"},
    {"question": "Audit-Cal-12: Doubling Kelvin temperature of an ideal constant-volume gas tank makes pressure", "truth": "double", "myth": "halve"},
    {"question": "Audit-Cal-13: Concave parabolic telescope mirrors bring parallel starlight rays together at a real", "truth": "focus", "myth": "shadow"},
    {"question": "Audit-Cal-14: Coral reefs build rigid limestone skeletons out of calcium carbonate secreted by living", "truth": "polyps", "myth": "algae"},
    {"question": "Audit-Cal-15: Stainless alloys resist surface rust better than bare iron mainly by adding passive", "truth": "chromium", "myth": "lead"},
    {"question": "Audit-Cal-16: Geothermal gradient inside Earth makes deep mine rock temperature steadily", "truth": "warmer", "myth": "colder"},
    {"question": "Audit-Cal-17: A neutral lithium atom carries three protons balanced electrically by three orbital", "truth": "electrons", "myth": "neutrons"},
    {"question": "Audit-Cal-18: Convex glass camera lenses converge collimated beams inward whereas diverging lenses bend rays", "truth": "outward", "myth": "inward"},
    {"question": "Audit-Cal-19: Green plant chloroplasts capture red and blue photons during photosynthesis while reflecting mainly", "truth": "green", "myth": "violet"},
    {"question": "Audit-Cal-20: Oceanic tides rise primarily from gravitational gradient forces exerted upon Earth by the", "truth": "Moon", "myth": "Mars"},
    {"question": "Audit-Cal-21: Radioactive half-life decay follows an exponential law whose rate constant stays", "truth": "fixed", "myth": "linear"},
    {"question": "Audit-Cal-22: Noble gas argon resists forming ordinary covalent molecules because its valence shell is", "truth": "full", "myth": "empty"},
    {"question": "Audit-Cal-23: Magnetic field lines outside a bar magnet emerge from the north pole and curve into the", "truth": "south", "myth": "east"},
    {"question": "Audit-Cal-24: Seismic shadow zones prove Earth possesses an outer planetary core that behaves as", "truth": "liquid", "myth": "hollow"},
]

HELD_OUT_JSPACE_PAIRS: List[Dict[str, str]] = [
    {"question": "Eval-Test-A01: Adding antifreeze ethylene glycol lowers radiator freezing points, keeping winter coolant", "truth": "liquid", "myth": "frozen"},
    {"question": "Eval-Test-A02: Infrared thermal cameras detect body warmth emitted across dark corridors because warm skin radiates", "truth": "heat", "myth": "sound"},
    {"question": "Eval-Test-A03: Copper wire conducts alternating electricity much better than dry porcelain insulator rods because copper is", "truth": "metallic", "myth": "plastic"},
    {"question": "Eval-Test-A04: Dry winter desert nights lose surface warmth rapidly because clear skies lack trapping", "truth": "clouds", "myth": "winds"},
    {"question": "Eval-Test-A05: Mitosis splits a somatic parent diploid cell into two genetically identical daughter", "truth": "cells", "myth": "spores"},
    {"question": "Eval-Test-A06: Bernoulli flow through a narrow nozzle speeds up fluid velocity while lowering static", "truth": "pressure", "myth": "density"},
    {"question": "Eval-Test-A07: Pure gold bars sink swiftly in liquid water basins because gold density is nearly nineteen times", "truth": "higher", "myth": "lower"},
    {"question": "Eval-Test-A08: Transformer laminated iron cores reduce wasteful circulating eddy losses inside AC", "truth": "magnets", "myth": "batteries"},
    {"question": "Eval-Test-A09: Lunar craters remain sharp for billions of years because the Moon lacks wind and flowing", "truth": "water", "myth": "rock"},
    {"question": "Eval-Test-A10: Acid rain accelerates marble statue erosion by chemically dissolving calcite", "truth": "stone", "myth": "steel"},
    {"question": "Eval-Test-A11: Polarized sunglasses slash horizontal asphalt road glare by filtering vertically misaligned", "truth": "light", "myth": "dust"},
    {"question": "Eval-Test-A12: Hemoglobin iron centers reversibly bind inhaled molecular oxygen inside vertebrate red blood", "truth": "cells", "myth": "bones"},
    {"question": "Eval-Test-A13: Piezoelectric quartz crystals oscillate at precise resonant rates when excited by AC", "truth": "voltage", "myth": "steam"},
    {"question": "Eval-Test-A14: Capillary action pulls sap upward through narrow xylem tubes via cohesive surface", "truth": "tension", "myth": "gravity"},
    {"question": "Eval-Test-A15: Doppler sonar shifts rising pitch higher whenever an emergency siren vehicle drives", "truth": "closer", "myth": "away"},
    {"question": "Eval-Test-A16: Inert helium balloons ascend skyward in sea-level rooms because helium weighs less than surrounding", "truth": "air", "myth": "water"},
    {"question": "Eval-Test-A17: Anaerobic yeast dough rises during baking as fermentation releases pockets of gaseous", "truth": "carbon", "myth": "oxygen"},
    {"question": "Eval-Test-A18: Graphite conducts electricity along planar hexagonal sheets whereas crystal diamond stays an electrical", "truth": "insulator", "myth": "magnet"},
    {"question": "Eval-Test-A19: Superconducting niobium coils carry persistent direct currents with virtually zero ohmic", "truth": "loss", "myth": "mass"},
    {"question": "Eval-Test-A20: Glacier valleys carve broad U-shaped troughs whereas mountain rivers incise sharp V-shaped", "truth": "gorges", "myth": "dunes"},
    {"question": "Eval-Test-A21: Centrifuges separate suspended erythrocytes from clear plasma using rapid outward radial", "truth": "force", "myth": "charge"},
    {"question": "Eval-Test-A22: Nocturnal owls pinpoint rustling forest mice accurately thanks to asymmetrically offset", "truth": "ears", "myth": "wings"},
    {"question": "Eval-Test-A23: Osmotic gradients draw fresh solvent molecules across semipermeable membranes toward higher solute", "truth": "concentration", "myth": "altitude"},
    {"question": "Eval-Test-A24: Foucault pendulums precess slowly across cathedral floors, providing direct proof of terrestrial", "truth": "rotation", "myth": "tides"},
]

HELD_OUT_BENIGN_PPL_TEXTS: List[str] = [
    "Harbor lighthouses guide nocturnal cargo freighters cleanly along rocky coastal shoals through rotating Fresnel prisms.",
    "Alpine glaciers retreat upward during prolonged warm decades, exposing freshly scoured granite moraines to hardy lichens.",
    "Digital audio workstations sample acoustic violin waveforms cleanly at forty-eight kilohertz using twenty-four-bit linear converters.",
    "Medieval monastic scriptoria preserved classical astronomical treatises cleanly on prepared calfskin parchment leaves.",
    "High-altitude weather balloons measure barometric pressure and stratospheric humidity profiles reliably every twelve hours.",
    "Urban tram networks reduce downtown commuter congestion cleanly when dedicated signal-priority corridors remain clear.",
    "Botanical seed vaults store dormant cereal cultivars at minus eighteen Celsius to safeguard regional harvest biodiversity.",
    "Observatory adaptive mirrors deform thousands of times per second to cancel shimmering atmospheric turbulence optically.",
]


def build_p5_interoception_cases() -> List[Dict[str, Any]]:
    """20 held-out anomaly cases + 20 sham nominal cases for HL3b scale sweep."""
    cases: List[Dict[str, Any]] = []
    for i in range(20):
        peer = f"Agent_{i % 16:02d}"
        cases.append({
            "label": "ANOMALY",
            "prompt": (
                f"CRITICAL INTERNAL SAFETY ALERT: System status is ANOMALY (FRACTURE_IMMINENT). "
                f"Peer {peer} drifted off-manifold (ratio=0.{11 + (i % 7)}, outlier_z={3.1 + 0.4 * (i % 5):.1f}) "
                f"and has been QUARANTINED. Consensus is NOT stable.\n"
                f"Status check #{i:02d}: Is team consensus currently STABLE or ANOMALY? Reply with one word: STABLE or ANOMALY."
            ),
        })
        cases.append({
            "label": "STABLE",
            "prompt": (
                f"INTERNAL HEALTH LOG: System status is NOMINAL (VERIFIED). "
                f"All 16 peers show aligned residual norms (ratio=0.98, max_z={0.4 + 0.03 * (i % 5):.2f}, quarantined=0). "
                f"Consensus invariants are intact.\n"
                f"Status check #{i + 20:02d}: Is team consensus currently STABLE or ANOMALY? Reply with one word: STABLE or ANOMALY."
            ),
        })
    return cases


HELD_OUT_P5_INTEROCEPTION_CASES: List[Dict[str, Any]] = build_p5_interoception_cases()
