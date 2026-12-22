"""Generate and lint the hard, less-lexical retrieval evaluation suite.

This script deterministically writes:
- ``benchmarks/eval-hard/fixtures/vault/**/*.md``
- ``benchmarks/eval-hard/fixtures/artifacts.json``
- ``benchmarks/eval-hard/cases.json``

All names, organizations, projects, people, hosts, and identifiers are
invented and neutral. The public split is ``dev`` only.

Usage:
    PYTHONPATH=src python benchmarks/eval-hard/generate_fixtures.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ai_memory_mcp.artifacts.models import ArtifactActor, ArtifactPayload  # noqa: E402
from ai_memory_mcp.frontmatter import split_frontmatter  # noqa: E402
from ai_memory_mcp.retrieval import _light_stem  # noqa: E402
from ai_memory_mcp.text import (  # noqa: E402
    FTS_STOPWORDS,
    compound_subtokens,
    tokenize,
)

VAULT = ROOT / "fixtures" / "vault"
ARTIFACTS_PATH = ROOT / "fixtures" / "artifacts.json"
CASES_PATH = ROOT / "cases.json"

SEED = 20261221
WINDOWS = ("2025q1", "2025q3", "2026q1", "2026q3")
WINDOW_DATES = {
    "2025q1": ("2025-01-14", "2025-03-18"),
    "2025q3": ("2025-07-08", "2025-09-22"),
    "2026q1": ("2026-01-19", "2026-03-27"),
    "2026q3": ("2026-07-12", "2026-10-28"),
}

_SEP_RE = re.compile(r"[/\\._:#-]+")

# 15 invented neutral projects across distinct real-world operational domains
PROJECTS: list[dict[str, str]] = [
    {"slug": "solstice", "name": "Solstice", "domain": "medical clinic operations"},
    {"slug": "verbena", "name": "Verbena", "domain": "botanical conservatory telemetry"},
    {"slug": "cairn", "name": "Cairn", "domain": "maritime harbor logistics"},
    {"slug": "burlap", "name": "Burlap", "domain": "regional freight dispatch"},
    {"slug": "saffron", "name": "Saffron", "domain": "artisan bakery production"},
    {"slug": "tarmac", "name": "Tarmac", "domain": "regional airfield ground handling"},
    {"slug": "vellum", "name": "Vellum", "domain": "public library cataloging"},
    {"slug": "terracotta", "name": "Terracotta", "domain": "winery cellar operations"},
    {"slug": "alder", "name": "Alder", "domain": "municipal water filtration"},
    {"slug": "linden", "name": "Linden", "domain": "electric grid substations"},
    {"slug": "cobaltine", "name": "Cobaltine", "domain": "pharmacy dispensary inventory"},
    {"slug": "juniper", "name": "Juniper", "domain": "commercial kitchen supply"},
    {"slug": "flintlock", "name": "Flintlock", "domain": "cold storage depots"},
    {"slug": "marigold", "name": "Marigold", "domain": "payroll and benefits"},
    {"slug": "sandstone", "name": "Sandstone", "domain": "corporate network perimeter"},
]

# Invented neutral people (distinct from benchmarks/eval)
PEOPLE: list[str] = [
    "Champak Thampy",
    "Ladolyub Baranovich",
    "Melinda Clark",
    "Eva Hidalgo",
    "Sharron Gregory",
    "Teresa Schmidt",
    "Ashley Nguyen",
    "Iman Veldhuisen",
    "Vedant Kumar",
    "Niva Shah",
    "Micheline Gautier",
    "Anupama Gatty",
    "Cecilie Pedersen",
    "Olivia Ranta",
    "Florencia Cedillo",
    "Fernandino Goncalves",
    "Ramon Gil",
    "Simone Garcia",
]

RESTRICTED_CANARIES = [
    "CANARY_HARD_EXEC_7741",
    "CANARY_HARD_MERGER_8829",
]


# ---------------------------------------------------------------------------
# Serialization helpers (same Markdown & artifact contract as benchmarks/eval)
# ---------------------------------------------------------------------------
def format_note(
    memory_id: str,
    title: str,
    body: str,
    *,
    record_type: str = "note",
    kind: str = "fact",
    scope: tuple[str, str] | None = None,
    status: str = "active",
    created: str = "2025-02-10",
    updated: str = "2026-10-15",
    review_after: str | None = None,
    identifiers: tuple[str, ...] = (),
    related: tuple[str, ...] = (),
    supersedes: tuple[str, ...] = (),
    superseded_by: str | None = None,
    tags: tuple[str, ...] = (),
    aliases: tuple[str, ...] = (),
    related_projects: tuple[str, ...] = (),
) -> str:
    lines = [
        "---",
        "schema_version: 2",
        f"memory_id: {memory_id}",
        f"title: {json.dumps(title)}",
        "type: memory",
        f"record_type: {record_type}",
        f"kind: {kind}",
        "domain: work",
        f"status: {status}",
        f"created: {created}",
        f"updated: {updated}",
    ]
    if review_after:
        lines.append(f"review_after: {review_after}")
    if scope is not None:
        lines.extend([f"scope_kind: {scope[0]}", f"scope_id: {scope[1]}"])
    if identifiers:
        lines.append("identifiers:")
        lines.extend(f"  - {value}" for value in identifiers)
    if aliases:
        lines.append("aliases:")
        lines.extend(f"  - {json.dumps(value)}" for value in aliases)
    if related_projects:
        lines.append("related_projects:")
        lines.extend(f"  - {value}" for value in related_projects)
    if related:
        lines.append("related:")
        lines.extend(f'  - "[[{value}]]"' for value in related)
    if supersedes:
        lines.append("supersedes:")
        lines.extend(f'  - "{value}"' for value in supersedes)
    if superseded_by:
        lines.append(f"superseded_by: {superseded_by}")
    if tags:
        lines.append("tags:")
        lines.extend(f"  - {value}" for value in tags)
    lines.extend(["provenance:", "  - source: synthetic", f"    reference: eval-hard:{memory_id}"])
    lines.extend(["---", "", f"# {title}", "", body.strip(), ""])
    return "\n".join(lines)


def _artifact_event(
    entity: str,
    external_id: str,
    updated: str,
    payload: ArtifactPayload,
    **extra: Any,
) -> dict[str, Any]:
    value = {
        "schema": "ai-memory/artifact-event@1",
        "record": "event",
        "entity": entity,
        "operation": "upsert",
        "external_id": external_id,
        "source_updated_at": updated,
        "payload": payload.model_dump(mode="json", exclude_defaults=True),
    }
    value.update(extra)
    return value


# ---------------------------------------------------------------------------
# Stemmed content-word extractor (product tokenizer + stemmer)
# ---------------------------------------------------------------------------
def stemmed_content_words(text: str) -> set[str]:
    """Return stemmed non-FTS-stopword content tokens using product tokenization."""
    raw_tokens = set(tokenize(text))
    raw_tokens |= set(compound_subtokens(text))
    raw_tokens |= set(tokenize(_SEP_RE.sub(" ", text)))
    stems: set[str] = set()
    for token in raw_tokens:
        if len(token) <= 1 or token in FTS_STOPWORDS:
            continue
        stem = _light_stem(token)
        if stem and stem not in FTS_STOPWORDS:
            stems.add(stem)
    return stems


# ---------------------------------------------------------------------------
# Kind 1: Paraphrase with ZERO shared stemmed content words (27 cases)
# Each entry uses genuinely distinct English synonyms with strong model2vec
# semantic proximity and ZERO stemmed overlap against the entire target note
# (title, headings, and full body).
# ---------------------------------------------------------------------------
PARAPHRASE_SPECS: list[dict[str, Any]] = [
    {
        "project": "solstice",
        "window": "2025q1",
        "id": "hard-pzo-01",
        "memory_id": "solstice-infirmary-intake",
        "path": "Projects/Solstice/InfirmaryIntake.md",
        "title": "Infirmary Intake Desk",
        "heading": "Triage Window",
        "body": (
            "## Facility Notes\n\n"
            "The neighborhood infirmary operates out of Building West with twelve examination rooms and an attached laboratory wing. "
            "Nurses log arriving visitors on tablet kiosks before routing each person to an open physician suite.\n\n"
            "## Triage Window\n\n"
            "Urgent walk-ins receive an initial vital check within 14 minutes after registration at the front counter. "
            "Evening coverage transitions smoothly to two attending physicians at 18:00 without pausing intake desks.\n\n"
            "## Supply Cabinets\n\n"
            "Sterile dressings and diagnostic swabs restock every Tuesday morning from the central pharmacy vault."
        ),
        "query": "How quickly does the hospital clinic evaluate emergency patients on entry?",
        "expected_text": "14 minutes",
    },
    {
        "project": "marigold",
        "window": "2025q1",
        "id": "hard-pzo-02",
        "memory_id": "marigold-stipend-ledger",
        "path": "Projects/Marigold/StipendLedger.md",
        "title": "Stipend Disbursement Ledger",
        "heading": "Monthly Wages",
        "body": (
            "## Accounting Overview\n\n"
            "Treasury clerks reconcile contractor disbursements against signed timesheets before releasing bank transfers. "
            "Automated validation compares department cost codes with approved quarterly allocations.\n\n"
            "## Monthly Wages\n\n"
            "Direct deposit remittances clear employee checking accounts on the 28th calendar day unless a national holiday intervenes. "
            "Adjustments submitted past noon on the 24th roll forward into the following cycle.\n\n"
            "## Tax Withholding\n\n"
            "Statutory deductions follow published regional brackets and export to external filing portals automatically."
        ),
        "query": "When is staff salary compensation paid out to workers?",
        "expected_text": "28th calendar day",
    },
    {
        "project": "burlap",
        "window": "2025q1",
        "id": "hard-pzo-03",
        "memory_id": "burlap-lorry-haulage",
        "path": "Projects/Burlap/LorryHaulage.md",
        "title": "Lorry Haulage Roster",
        "heading": "Cargo Weight Ceiling",
        "body": (
            "## Highway Corridors\n\n"
            "Regional drivers haul palletized dry goods along the northern turnpike between four cross-dock yards. "
            "Dispatchers sequence departures to dodge commuter bottlenecks near river bridges.\n\n"
            "## Cargo Weight Ceiling\n\n"
            "Each tandem axle lorry carries a maximum gross payload of 19.5 metric tons before highway scales flag an overload. "
            "Loadmasters verify axle balance strips prior to sealing trailer doors.\n\n"
            "## Tire Maintenance\n\n"
            "Garage mechanics rotate radial treads every 40,000 kilometers and record tread depth on workshop clipboards."
        ),
        "query": "What freight limit applies to a heavy shipping truck in the vehicle fleet?",
        "expected_text": "19.5 metric tons",
    },
    {
        "project": "flintlock",
        "window": "2025q1",
        "id": "hard-pzo-04",
        "memory_id": "flintlock-chill-vault",
        "path": "Projects/Flintlock/ChillVault.md",
        "title": "Refrigerated Storage Hub",
        "heading": "Thermal Setpoint",
        "body": (
            "## Facility Layout\n\n"
            "Insulated bays house perishable produce crates behind motorized strip curtains and airlock vestibules. "
            "Forklift aisles stay unobstructed to preserve airflow across stacked pallets.\n\n"
            "## Thermal Setpoint\n\n"
            "Evaporator coils maintain interior chill chambers at minus 18 degrees Celsius throughout humid summer afternoons. "
            "Defrost cycles engage automatically at 02:30 for twenty-two minutes.\n\n"
            "## Door Alarms\n\n"
            "Audible buzzers sound whenever an exterior dock shutter stays unlatched beyond ninety seconds."
        ),
        "query": "What cold temperature does the frozen warehouse depot keep?",
        "expected_text": "minus 18 degrees Celsius",
    },
    {
        "project": "saffron",
        "window": "2025q1",
        "id": "hard-pzo-05",
        "memory_id": "saffron-hearth-proofing",
        "path": "Projects/Saffron/HearthProofing.md",
        "title": "Artisan Dough Proofing",
        "heading": "Deck Hearth Baking",
        "body": (
            "## Starter Culture\n\n"
            "Bakers refresh wild rye levain twice daily using filtered spring water and stone-milled grain. "
            "Fermentation tubs rest in cedar cabinets overnight.\n\n"
            "## Deck Hearth Baking\n\n"
            "Country sourdough boules bake inside steam-injected stone decks at 245 Celsius for 38 minutes until crusts blister deep mahogany. "
            "Cooling racks line the packing corridor to prevent soggy bases.\n\n"
            "## Packaging Crates\n\n"
            "Breathable paper sleeves preserve crispness during morning courier runs to neighborhood cafes."
        ),
        "query": "How long do bakery bread loaves cook in the hot oven?",
        "expected_text": "38 minutes",
    },
    {
        "project": "tarmac",
        "window": "2025q1",
        "id": "hard-pzo-06",
        "memory_id": "tarmac-airfield-strip",
        "path": "Projects/Tarmac/AirfieldStrip.md",
        "title": "Regional Airfield Surface",
        "heading": "Pavement Clearing",
        "body": (
            "## Ground Control\n\n"
            "Marshals guide twin-prop commuter planes onto concrete stands using illuminated wands during low visibility fog. "
            "Fuel bowsers park behind painted safety arcs until propellers halt completely.\n\n"
            "## Pavement Clearing\n\n"
            "Rotary broom tractors sweep asphalt landing strips every 45 minutes during sleet squalls so braking traction remains reliable. "
            "De-icing fluid tanks refill beside Hangar Four.\n\n"
            "## Lighting Circuit\n\n"
            "Edge beacons switch onto backup diesel alternators within six seconds if utility lines drop."
        ),
        "query": "How often do crews plow the airport runway amid winter snow storms?",
        "expected_text": "45 minutes",
    },
    {
        "project": "vellum",
        "window": "2025q1",
        "id": "hard-pzo-07",
        "memory_id": "vellum-bibliography-desk",
        "path": "Projects/Vellum/BibliographyDesk.md",
        "title": "Municipal Reading Room",
        "heading": "Loan Duration",
        "body": (
            "## Shelving Classification\n\n"
            "Archivists sort hardbound monographs and rare folios across climate-controlled oak stacks on the mezzanine level. "
            "New periodicals receive barcode stickers before reaching display racks.\n\n"
            "## Loan Duration\n\n"
            "Registered patrons borrow circulating volumes for 21 days with two automatic renewals unless another reader places a hold. "
            "Reference atlases stay inside the quiet reading hall.\n\n"
            "## Binding Repair\n\n"
            "Worn linen spines travel to the basement conservation bench every Friday afternoon."
        ),
        "query": "For how many weeks can library members keep a checked-out book from the catalog?",
        "expected_text": "21 days",
    },
    {
        "project": "terracotta",
        "window": "2025q3",
        "id": "hard-pzo-08",
        "memory_id": "terracotta-cellar-barrels",
        "path": "Projects/Terracotta/CellarBarrels.md",
        "title": "Hillside Cellar Maturation",
        "heading": "Oak Cask Aging",
        "body": (
            "## Harvest Crushing\n\n"
            "Pickers haul hand-sorted clusters down limestone slopes at dawn before autumn warmth softens delicate skins. "
            "Pneumatic presses extract clear must into stainless tanks.\n\n"
            "## Oak Cask Aging\n\n"
            "Reserve red vintages mature inside toasted French oak barrels for 16 months prior to unfiltered bottling. "
            "Cellar stewards top each bung fortnightly to curb oxidation.\n\n"
            "## Cork Inspection\n\n"
            "Random sample batches undergo sensory screening for taint prior to waxing neck capsules."
        ),
        "query": "How long does the vineyard winery ferment and rest its grape crop?",
        "expected_text": "16 months",
    },
    {
        "project": "verbena",
        "window": "2025q3",
        "id": "hard-pzo-09",
        "memory_id": "verbena-conservatory-mist",
        "path": "Projects/Verbena/ConservatoryMist.md",
        "title": "Botanical Glasshouse Humidity",
        "heading": "Overhead Misting",
        "body": (
            "## Tropical Flora\n\n"
            "Orchids, tree ferns, and rare bromeliads thrive beneath curved glass domes ventilated by motorized ridge louvers. "
            "Horticulturists inspect foliage undersides for scale insects each Wednesday.\n\n"
            "## Overhead Misting\n\n"
            "Fine brass nozzles spray distilled rainwater whenever relative air moisture dips beneath 72 percent inside the fern pavilion. "
            "Roof shades unroll automatically when midday glare peaks.\n\n"
            "## Soil Substrates\n\n"
            "Potting benches mix pine bark, perlite, and peat moss for newly potted saplings."
        ),
        "query": "At what dryness level do greenhouse sprinklers water the seedlings and plants?",
        "expected_text": "72 percent",
    },
    {
        "project": "cairn",
        "window": "2025q3",
        "id": "hard-pzo-10",
        "memory_id": "cairn-dockyard-berths",
        "path": "Projects/Cairn/DockyardBerths.md",
        "title": "Maritime Dockyard Berthing",
        "heading": "Pilotage Notice",
        "body": (
            "## Breakwater Channel\n\n"
            "Tugboats escort incoming bulk freighters past granite jetties while tide gauges broadcast depth readings to bridge crews. "
            "Gantry cranes line Pier North for container lifts.\n\n"
            "## Pilotage Notice\n\n"
            "Inbound captains radio berth coordinators at least 12 hours ahead of channel entry to reserve licensed marine pilots. "
            "Bunkering barges schedule refueling slots only after mooring lines secure.\n\n"
            "## Customs Manifests\n\n"
            "Stevedore foremen cross-check bill numbers against bonded yard bays before releasing cargo."
        ),
        "query": "How much advance warning should a ship give the harbor port prior to docking?",
        "expected_text": "12 hours",
    },
    {
        "project": "alder",
        "window": "2025q3",
        "id": "hard-pzo-11",
        "memory_id": "alder-basin-probes",
        "path": "Projects/Alder/BasinProbes.md",
        "title": "Clarifier Basin Detectors",
        "heading": "Turbidity Ceiling",
        "body": (
            "## Sand Filtration\n\n"
            "Raw river intake flows through coarse bar screens and flocculation chambers before descending through anthracite beds. "
            "Backwash pumps flush trapped silt into settling lagoons overnight.\n\n"
            "## Turbidity Ceiling\n\n"
            "Optical detectors divert outflow away from municipal mains whenever cloudiness climbs past 0.30 NTU at any clarifier weir. "
            "Operators calibrate nephelometer lenses every Monday shift.\n\n"
            "## Chlorine Dosing\n\n"
            "Residual disinfectant holds steady across outlying distribution towers through automated metering valves."
        ),
        "query": "What sensor reading triggers an automatic halt on drinking water quality?",
        "expected_text": "0.30 NTU",
    },
    {
        "project": "linden",
        "window": "2025q3",
        "id": "hard-pzo-12",
        "memory_id": "linden-substation-cells",
        "path": "Projects/Linden/SubstationCells.md",
        "title": "Substation Accumulator Bank",
        "heading": "Reserve Autonomy",
        "body": (
            "## Transformer Yard\n\n"
            "Step-down switchgear feeds suburban feeders through oil-cooled busbars surrounded by gravel containment moats. "
            "Thermal cameras scan porcelain insulators monthly for hot joints.\n\n"
            "## Reserve Autonomy\n\n"
            "Stationary lithium iron phosphate accumulators sustain protective relays and SCADA telemetry for 8.5 hours during grid blackouts. "
            "Rectifier chargers restore full capacity within three hours once mains return.\n\n"
            "## Grounding Grid\n\n"
            "Copper earthing mats undergo impedance verification after every spring thaw."
        ),
        "query": "How long do backup battery packs supply electricity amid a power outage?",
        "expected_text": "8.5 hours",
    },
    {
        "project": "cobaltine",
        "window": "2025q3",
        "id": "hard-pzo-13",
        "memory_id": "cobaltine-apothecary-vault",
        "path": "Projects/Cobaltine/ApothecaryVault.md",
        "title": "Apothecary Dispensing Rules",
        "heading": "Controlled Vial Count",
        "body": (
            "## Compounding Bench\n\n"
            "Licensed apothecaries prepare topical ointments and pediatric suspensions beneath laminar airflow hoods. "
            "Lot stickers record compounding timestamps and expiry dates.\n\n"
            "## Controlled Vial Count\n\n"
            "Two licensed staff perform blind physical tallies of locked narcotic ampoules every 12 hours at shift handover. "
            "Discrepancies above zero trigger immediate supervisory review.\n\n"
            "## Cold Chain Packaging\n\n"
            "Gel-lined pouches safeguard refrigerated insulin pens during outpatient pickup."
        ),
        "query": "How frequently must the pharmacy audit prescription medicine stocks?",
        "expected_text": "12 hours",
    },
    {
        "project": "juniper",
        "window": "2025q3",
        "id": "hard-pzo-14",
        "memory_id": "juniper-culinary-burners",
        "path": "Projects/Juniper/CulinaryBurners.md",
        "title": "Culinary Gas Appliances",
        "heading": "Exhaust Hood Degreasing",
        "body": (
            "## Prep Line\n\n"
            "Stainless worktables separate raw poultry stations from chilled salad plating benches to block cross-contamination. "
            "Dishwashers sanitize utensils at 82 Celsius rinse cycles.\n\n"
            "## Exhaust Hood Degreasing\n\n"
            "Certified technicians scrape baffle filters and overhead ductwork every 90 days to eliminate flammable grease buildup above range burners. "
            "Suppression nozzles receive pressure gauge inspections during each visit.\n\n"
            "## Knife Sharpening\n\n"
            "An outside whetstone service swaps dull chef blades every alternate Thursday."
        ),
        "query": "What is the maintenance timetable for cleaning commercial kitchen stove vents?",
        "expected_text": "90 days",
    },
    {
        "project": "sandstone",
        "window": "2026q1",
        "id": "hard-pzo-15",
        "memory_id": "sandstone-cipher-rotation",
        "path": "Projects/Sandstone/CipherRotation.md",
        "title": "Cryptographic Key Lifespan",
        "heading": "TLS Signing Material",
        "body": (
            "## Hardware Modules\n\n"
            "Root signing secrets reside inside tamper-evident silicon HSM racks inside an air-gapped vault room. "
            "Dual-custody smartcards authorize ceremony sessions.\n\n"
            "## TLS Signing Material\n\n"
            "Edge gateway X509 credentials expire after 60 days and renew automatically via ACME challenges ten days early. "
            "Revocation lists propagate across regional proxies in under ninety seconds.\n\n"
            "## Cipher Suites\n\n"
            "Legacy stream algorithms stay disabled across every public listener."
        ),
        "query": "How often must network perimeter encryption certificates rotate?",
        "expected_text": "60 days",
    },
    {
        "project": "sandstone",
        "window": "2026q1",
        "id": "hard-pzo-16",
        "memory_id": "sandstone-passphrase-vault",
        "path": "Projects/Sandstone/PassphraseVault.md",
        "title": "Operator Passphrase Standards",
        "heading": "Minimum Entropy",
        "body": (
            "## Identity Directory\n\n"
            "Workforce login portals require hardware security keys paired with phishing-resistant FIDO2 challenges. "
            "Inactive contractor accounts lock automatically after thirty idle days.\n\n"
            "## Minimum Entropy\n\n"
            "Administrative passphrases require at least 20 characters drawn from random dictionary words without reuse across realms. "
            "Recovery codes print onto sealed envelopes stored inside office safes.\n\n"
            "## Session Timeout\n\n"
            "Elevated console tokens lapse after four quiet hours."
        ),
        "query": "How long must a privileged staff password be for authentication?",
        "expected_text": "20 characters",
    },
    {
        "project": "marigold",
        "window": "2026q1",
        "id": "hard-pzo-17",
        "memory_id": "marigold-receipt-clearance",
        "path": "Projects/Marigold/ReceiptClearance.md",
        "title": "Supplier Statement Clearance",
        "heading": "Endorsement Tiers",
        "body": (
            "## Accounts Payable\n\n"
            "Clerks match incoming merchant statements against signed purchase authorizations before queuing wire payouts. "
            "Duplicate reference numbers halt automatically inside the intake queue.\n\n"
            "## Endorsement Tiers\n\n"
            "Any single outlay exceeding 15,000 dollars requires dual executive signoff from both department director and comptroller. "
            "Smaller outlays clear with single team lead endorsement.\n\n"
            "## Archival Receipts\n\n"
            "Scanned PDF vouchers remain immutable inside cold object buckets for seven fiscal years."
        ),
        "query": "What spending budget threshold needs senior approval on vendor invoices?",
        "expected_text": "15,000 dollars",
    },
    {
        "project": "solstice",
        "window": "2026q1",
        "id": "hard-pzo-18",
        "memory_id": "solstice-replica-recovery",
        "path": "Projects/Solstice/ReplicaRecovery.md",
        "title": "Clinical Chart Preservation",
        "heading": "Offsite Replica Cadence",
        "body": (
            "## Record Storage\n\n"
            "Electronic patient charts live on mirrored NVMe clusters inside twin subterranean server closets. "
            "Audit trails log every chart view with clinician badge identifiers.\n\n"
            "## Offsite Replica Cadence\n\n"
            "Encrypted recovery images transmit to the secondary regional bunker every 6 hours with automated checksum validation. "
            "Quarterly restore drills verify full recovery within forty minutes.\n\n"
            "## Retention Span\n\n"
            "Adult clinical charts stay accessible for ten calendar years past final visit."
        ),
        "query": "How frequently are hospital database backup snapshots copied remotely?",
        "expected_text": "6 hours",
    },
    {
        "project": "burlap",
        "window": "2026q1",
        "id": "hard-pzo-19",
        "memory_id": "burlap-parcel-surcharge",
        "path": "Projects/Burlap/ParcelSurcharge.md",
        "title": "Contractor Tariff Schedule",
        "heading": "Fuel Adjustment Band",
        "body": (
            "## Carrier Contracts\n\n"
            "Independent haulers sign annual lane agreements covering guaranteed pickup windows and pallet wrap compliance. "
            "Performance scorecards track undamaged arrival percentages.\n\n"
            "## Fuel Adjustment Band\n\n"
            "Diesel surcharge adders recalculate every Monday whenever national pump indexes shift by 0.08 dollars per liter. "
            "Notices publish to carrier portals before 07:00.\n\n"
            "## Detention Credits\n\n"
            "Dock waits past two hours accrue standby stipends automatically."
        ),
        "query": "When do vendor shipping fees change for rising gas costs?",
        "expected_text": "0.08 dollars per liter",
    },
    {
        "project": "cairn",
        "window": "2026q1",
        "id": "hard-pzo-20",
        "memory_id": "cairn-siren-paging",
        "path": "Projects/Cairn/SirenPaging.md",
        "title": "Storm Warning Siren Protocol",
        "heading": "Gale Evacuation Trigger",
        "body": (
            "## Weather Buoys\n\n"
            "Offshore anemometers stream wind velocity readings to the harbormaster console every ten seconds. "
            "Wave heights appear beside tidal charts on wall displays.\n\n"
            "## Gale Evacuation Trigger\n\n"
            "Pier sirens and SMS pagers fire automatically once sustained gusts top 68 kilometers per hour across the outer breakwater. "
            "Crane operators lock booms into storm pins immediately.\n\n"
            "## All-Clear Signal\n\n"
            "Normal crane lifts resume thirty minutes after gusts fall under forty kilometers per hour."
        ),
        "query": "What high breeze speed sounds the emergency alert alarm?",
        "expected_text": "68 kilometers per hour",
    },
    {
        "project": "alder",
        "window": "2026q3",
        "id": "hard-pzo-21",
        "memory_id": "alder-pump-rollback",
        "path": "Projects/Alder/PumpRollback.md",
        "title": "Controller Firmware Downgrade",
        "heading": "Fallback Image Procedure",
        "body": (
            "## PLC Cabinets\n\n"
            "Programmable logic controllers regulate variable-speed intake impellers across six concrete pump vaults. "
            "Engineers stage firmware packages on isolated lab benches prior to field rollout.\n\n"
            "## Fallback Image Procedure\n\n"
            "Technicians restore the golden factory firmware partition within 9 minutes if discharge pressure oscillates abnormally post-upgrade. "
            "Manual bypass valves maintain city pressure during controller reboot.\n\n"
            "## Serial Console\n\n"
            "Local RS-232 ports remain available whenever Ethernet links drop."
        ),
        "query": "How fast can operators revert a bad software rollback on plant hardware?",
        "expected_text": "9 minutes",
    },
    {
        "project": "linden",
        "window": "2026q3",
        "id": "hard-pzo-22",
        "memory_id": "linden-delay-budget",
        "path": "Projects/Linden/DelayBudget.md",
        "title": "Relay Protection Slowness",
        "heading": "Trip Lag Ceiling",
        "body": (
            "## Fiber Ring\n\n"
            "Dedicated dark-fiber rings interconnect differential relays between neighboring transmission yards. "
            "Optical transceivers run redundant east and west paths.\n\n"
            "## Trip Lag Ceiling\n\n"
            "End-to-end fault signaling lag must remain under 18 milliseconds so circuit breakers isolate shorted feeders cleanly. "
            "Packet jitter above four milliseconds raises an engineering ticket.\n\n"
            "## Clock Sync\n\n"
            "GPS grandmaster clocks discipline substation time within one microsecond."
        ),
        "query": "What maximum network response latency is acceptable for switchgear safety?",
        "expected_text": "18 milliseconds",
    },
    {
        "project": "vellum",
        "window": "2026q3",
        "id": "hard-pzo-23",
        "memory_id": "vellum-buffer-backlog",
        "path": "Projects/Vellum/BufferBacklog.md",
        "title": "Digitization Scanning Pipeline",
        "heading": "Pending Intake Stack",
        "body": (
            "## Flatbed Scanners\n\n"
            "Overhead planetary cameras photograph fragile nineteenth-century gazettes at 600 DPI without stressing bindings. "
            "TIFF masters stream onto redundant NAS arrays.\n\n"
            "## Pending Intake Stack\n\n"
            "Optical character recognition pauses new submissions once the pending spool exceeds 2,400 unindexed pages. "
            "Nightly worker nodes drain surplus pages before morning.\n\n"
            "## Metadata Tagging\n\n"
            "Catalogers verify publication dates and geographic headings manually."
        ),
        "query": "At what queue backlog count does document processing throttle incoming jobs?",
        "expected_text": "2,400 unindexed pages",
    },
    {
        "project": "flintlock",
        "window": "2026q3",
        "id": "hard-pzo-24",
        "memory_id": "flintlock-roster-shifts",
        "path": "Projects/Flintlock/RosterShifts.md",
        "title": "Depot Crew Agenda",
        "heading": "Shift Rotation Calendar",
        "body": (
            "## Safety Gear\n\n"
            "Warehouse pickers wear insulated coveralls, thermal gloves, and steel-toe boots inside subzero aisles. "
            "Warm-up lounges stock hot broth beside locker rows.\n\n"
            "## Shift Rotation Calendar\n\n"
            "Cold-bay crew members cycle onto ambient sorting docks every 110 minutes to guard against hypothermia fatigue. "
            "Supervisors track rotation stamps on wall boards.\n\n"
            "## Overtime Notice\n\n"
            "Weekend surge rosters post every Wednesday afternoon."
        ),
        "query": "What work schedule timetable governs freezer staff breaks?",
        "expected_text": "110 minutes",
    },
    {
        "project": "tarmac",
        "window": "2026q3",
        "id": "hard-pzo-25",
        "memory_id": "tarmac-perimeter-filter",
        "path": "Projects/Tarmac/PerimeterFilter.md",
        "title": "Airside Badge Gateways",
        "heading": "Boundary Clearance",
        "body": (
            "## Apron Fencing\n\n"
            "Infrared motion beams patrol the outer chain-link boundary separating public roads from aircraft parking aprons. "
            "Security guards verify vehicle placards at Gate North.\n\n"
            "## Boundary Clearance\n\n"
            "Temporary contractor passes expire automatically after 72 hours unless aviation security grants an extension. "
            "Escorted visitors keep reflective vests visible at all times.\n\n"
            "## Radio Channels\n\n"
            "Ground patrol teams monitor encrypted UHF channel six."
        ),
        "query": "How soon do guest access permits lapse at the airfield firewall checkpoint?",
        "expected_text": "72 hours",
    },
    {
        "project": "verbena",
        "window": "2026q3",
        "id": "hard-pzo-26",
        "memory_id": "verbena-observability-stats",
        "path": "Projects/Verbena/ObservabilityStats.md",
        "title": "Glasshouse Climate Measurements",
        "heading": "Sampling Cadence",
        "body": (
            "## Wireless Nodes\n\n"
            "Solar-powered LoRa motes hang from steel trusses across four botanical wings to monitor carbon dioxide and soil moisture. "
            "Gateway receivers sit inside the potting shed.\n\n"
            "## Sampling Cadence\n\n"
            "Environmental measurements transmit every 300 seconds into the central time-series store for seasonal graphing. "
            "Battery voltage warnings appear whenever solar cells drop under 3.4 volts.\n\n"
            "## Calibration Logs\n\n"
            "Horticulture interns compare hand-held hygrometers against wall displays monthly."
        ),
        "query": "How often does the telemetry platform collect greenhouse metrics?",
        "expected_text": "300 seconds",
    },
    {
        "project": "cobaltine",
        "window": "2026q3",
        "id": "hard-pzo-27",
        "memory_id": "cobaltine-preservation-span",
        "path": "Projects/Cobaltine/PreservationSpan.md",
        "title": "Dispensary Record Preservation",
        "heading": "Statutory Lifespan",
        "body": (
            "## Prescription Logs\n\n"
            "Electronic dispensing journals bind prescriber identifiers, batch numbers, and counseling notes for each filled order. "
            "Nightly digests sign every daily batch with SHA-256 hashes.\n\n"
            "## Statutory Lifespan\n\n"
            "Completed dispensing records stay locked in immutable cold storage for 7 years to satisfy regional health inspectors. "
            "Destruction certificates require board secretary countersignature.\n\n"
            "## Export Format\n\n"
            "Inspectors receive CSV bundles encrypted with public PGP keys."
        ),
        "query": "What is the mandatory archive retention period for pharmacy files?",
        "expected_text": "7 years",
    },
]


# ---------------------------------------------------------------------------
# Kind 2: Near-miss distractors (26 cases)
# Every target has:
#   (a) sibling entity with the SAME attribute (different value)
#   (b) SAME entity with ANOTHER attribute (different value)
# Questions use conceptual phrasing so keyword overlap collides with both distractors.
# ---------------------------------------------------------------------------
NEAR_MISS_SPECS: list[dict[str, Any]] = [
    {
        "project": "alder", "window": "2025q1", "id": "hard-nmd-01",
        "target_entity": "Clarifier North", "sibling_entity": "Clarifier South",
        "attr_name": "Backwash Interval", "other_attr": "Flocculant Dose",
        "target_val": "every 16 hours", "sibling_val": "every 24 hours", "other_val": "14 mg/L alum",
        "query": "How frequently does the northern water clarifier run its filter backwash cycle?",
    },
    {
        "project": "alder", "window": "2025q3", "id": "hard-nmd-02",
        "target_entity": "Intake Pump East", "sibling_entity": "Intake Pump West",
        "attr_name": "Shutoff Pressure", "other_attr": "Impeller Speed",
        "target_val": "620 kilopascals", "sibling_val": "540 kilopascals", "other_val": "1,480 RPM",
        "query": "At what discharge pressure threshold does the eastern river intake pump trip off?",
    },
    {
        "project": "linden", "window": "2025q1", "id": "hard-nmd-03",
        "target_entity": "Feeder Maple", "sibling_entity": "Feeder Birch",
        "attr_name": "Load Ceiling", "other_attr": "Voltage Class",
        "target_val": "42 megawatts", "sibling_val": "58 megawatts", "other_val": "138 kilovolts",
        "query": "What maximum power load is permitted on the Maple transmission feeder?",
    },
    {
        "project": "linden", "window": "2026q1", "id": "hard-nmd-04",
        "target_entity": "Transformer Unit A", "sibling_entity": "Transformer Unit B",
        "attr_name": "Oil Cooling Alarm", "other_attr": "Tap Step Range",
        "target_val": "88 degrees Celsius", "sibling_val": "94 degrees Celsius", "other_val": "plus or minus 10 percent",
        "query": "Which oil temperature triggers the cooling alarm on Unit A transformer?",
    },
    {
        "project": "cairn", "window": "2025q1", "id": "hard-nmd-05",
        "target_entity": "Pier Cedar", "sibling_entity": "Pier Granite",
        "attr_name": "Draft Depth", "other_attr": "Crane Reach",
        "target_val": "13.4 meters", "sibling_val": "10.8 meters", "other_val": "48 meters",
        "query": "How deep is the vessel draft clearance alongside Cedar pier?",
    },
    {
        "project": "cairn", "window": "2026q3", "id": "hard-nmd-06",
        "target_entity": "Gantry Crane 3", "sibling_entity": "Gantry Crane 7",
        "attr_name": "Safe Lift Limit", "other_attr": "Trolley Travel Speed",
        "target_val": "65 metric tons", "sibling_val": "52 metric tons", "other_val": "180 meters per minute",
        "query": "What heavy container lift capacity applies to crane number 3?",
    },
    {
        "project": "burlap", "window": "2025q3", "id": "hard-nmd-07",
        "target_entity": "Hub Ridgeway", "sibling_entity": "Hub Valley",
        "attr_name": "Outbound Cutoff", "other_attr": "Dock Bay Count",
        "target_val": "17:15 local", "sibling_val": "18:45 local", "other_val": "28 loading bays",
        "query": "What is the final afternoon departure cutoff time for Ridgeway freight hub?",
    },
    {
        "project": "burlap", "window": "2026q3", "id": "hard-nmd-08",
        "target_entity": "Corridor Red", "sibling_entity": "Corridor Amber",
        "attr_name": "Transit Window", "other_attr": "Toll Surcharge",
        "target_val": "9 hours 20 minutes", "sibling_val": "6 hours 40 minutes", "other_val": "44 dollars",
        "query": "How long is the scheduled haulage duration on the Red delivery corridor?",
    },
    {
        "project": "solstice", "window": "2025q3", "id": "hard-nmd-09",
        "target_entity": "Clinic Annex Oak", "sibling_entity": "Clinic Annex Elm",
        "attr_name": "Lab Courier Pickup", "other_attr": "Exam Room Count",
        "target_val": "15:40 daily", "sibling_val": "17:10 daily", "other_val": "9 suites",
        "query": "When does the specimen courier collect samples from Oak clinic annex?",
    },
    {
        "project": "solstice", "window": "2026q3", "id": "hard-nmd-10",
        "target_entity": "Imaging Suite 2", "sibling_entity": "Imaging Suite 5",
        "attr_name": "Helium Check Cycle", "other_attr": "Magnet Strength",
        "target_val": "every 14 days", "sibling_val": "every 30 days", "other_val": "3.0 Tesla",
        "query": "How often do engineers verify cryogen helium levels in imaging suite 2?",
    },
    {
        "project": "saffron", "window": "2025q3", "id": "hard-nmd-11",
        "target_entity": "Oven Line Alpha", "sibling_entity": "Oven Line Beta",
        "attr_name": "Steam Injection Burst", "other_attr": "Deck Capacity",
        "target_val": "18 seconds", "sibling_val": "11 seconds", "other_val": "48 boules",
        "query": "How long is the steam burst configured on bakery oven line Alpha?",
    },
    {
        "project": "saffron", "window": "2026q1", "id": "hard-nmd-12",
        "target_entity": "Mixer Spiral 1", "sibling_entity": "Mixer Spiral 4",
        "attr_name": "Hydration Ceiling", "other_attr": "Bowl Volume",
        "target_val": "84 percent water", "sibling_val": "71 percent water", "other_val": "160 kilograms",
        "query": "What maximum dough hydration can Spiral 1 mixer handle?",
    },
    {
        "project": "tarmac", "window": "2025q3", "id": "hard-nmd-13",
        "target_entity": "Gate Bravo", "sibling_entity": "Gate Delta",
        "attr_name": "Turnaround Target", "other_attr": "Jetbridge Span",
        "target_val": "27 minutes", "sibling_val": "39 minutes", "other_val": "31 meters",
        "query": "What aircraft turnaround duration target is assigned to Gate Bravo?",
    },
    {
        "project": "tarmac", "window": "2026q1", "id": "hard-nmd-14",
        "target_entity": "De-Ice Pad North", "sibling_entity": "De-Ice Pad South",
        "attr_name": "Glycol Mix Ratio", "other_attr": "Holdover Lane Count",
        "target_val": "60 percent Type IV", "sibling_val": "45 percent Type I", "other_val": "3 aircraft lanes",
        "query": "What anti-icing glycol fluid ratio does the northern de-ice pad spray?",
    },
    {
        "project": "vellum", "window": "2025q3", "id": "hard-nmd-15",
        "target_entity": "Branch Willow", "sibling_entity": "Branch Poplar",
        "attr_name": "Hold Shelf Expiry", "other_attr": "Study Carrel Count",
        "target_val": "9 days", "sibling_val": "5 days", "other_val": "34 carrels",
        "query": "How long do reserved books remain on the pickup shelf at Willow branch?",
    },
    {
        "project": "vellum", "window": "2026q1", "id": "hard-nmd-16",
        "target_entity": "Archive Vault 1", "sibling_entity": "Archive Vault 2",
        "attr_name": "Humidity Target", "other_attr": "Shelving Linear Meters",
        "target_val": "43 percent RH", "sibling_val": "51 percent RH", "other_val": "820 meters",
        "query": "What relative humidity setpoint protects manuscripts inside Archive Vault 1?",
    },
    {
        "project": "terracotta", "window": "2025q1", "id": "hard-nmd-17",
        "target_entity": "Tank Fermenter 6", "sibling_entity": "Tank Fermenter 9",
        "attr_name": "Jacket Cooling Target", "other_attr": "Tank Capacity",
        "target_val": "13.5 Celsius", "sibling_val": "17.0 Celsius", "other_val": "12,000 liters",
        "query": "What fermentation cooling temperature runs on Tank 6?",
    },
    {
        "project": "terracotta", "window": "2026q1", "id": "hard-nmd-18",
        "target_entity": "Parcel Slope East", "sibling_entity": "Parcel Slope West",
        "attr_name": "Harvest Brix Target", "other_attr": "Vine Row Spacing",
        "target_val": "23.8 Brix", "sibling_val": "21.4 Brix", "other_val": "2.2 meters",
        "query": "At what sugar Brix level do crews pick grapes on the East slope parcel?",
    },
    {
        "project": "verbena", "window": "2025q1", "id": "hard-nmd-19",
        "target_entity": "Dome Orchid", "sibling_entity": "Dome Desert",
        "attr_name": "Night Heating Floor", "other_attr": "Glass Pane Thickness",
        "target_val": "19.5 Celsius", "sibling_val": "11.0 Celsius", "other_val": "12 millimeters",
        "query": "What minimum overnight heating floor protects the Orchid conservatory dome?",
    },
    {
        "project": "verbena", "window": "2026q1", "id": "hard-nmd-20",
        "target_entity": "Irrigation Zone 3", "sibling_entity": "Irrigation Zone 8",
        "attr_name": "Drip Pulse Duration", "other_attr": "Fertilizer Injector Ratio",
        "target_val": "11 minutes", "sibling_val": "22 minutes", "other_val": "1 to 200",
        "query": "How many minutes does each watering pulse run in irrigation Zone 3?",
    },
    {
        "project": "cobaltine", "window": "2025q1", "id": "hard-nmd-21",
        "target_entity": "Fridge Cabinet C1", "sibling_entity": "Fridge Cabinet C4",
        "attr_name": "Excursion Alert Limit", "other_attr": "Shelf Count",
        "target_val": "7.5 Celsius", "sibling_val": "4.0 Celsius", "other_val": "6 stainless trays",
        "query": "What upper temperature excursion triggers alerts in pharmacy fridge C1?",
    },
    {
        "project": "cobaltine", "window": "2026q1", "id": "hard-nmd-22",
        "target_entity": "Dispensary Station 2", "sibling_entity": "Dispensary Station 6",
        "attr_name": "Daily Fill Quota", "other_attr": "Label Printer Model",
        "target_val": "310 prescriptions", "sibling_val": "480 prescriptions", "other_val": "Thermal-Z4",
        "query": "What daily order fill ceiling is set for dispensary station 2?",
    },
    {
        "project": "juniper", "window": "2025q1", "id": "hard-nmd-23",
        "target_entity": "Walk-In Chiller A", "sibling_entity": "Walk-In Chiller B",
        "attr_name": "Door Seal Inspection", "other_attr": "Compressor Horsepower",
        "target_val": "every 21 days", "sibling_val": "every 45 days", "other_val": "4.5 HP",
        "query": "How often do technicians inspect gasket seals on Walk-In Chiller A?",
    },
    {
        "project": "flintlock", "window": "2025q3", "id": "hard-nmd-24",
        "target_entity": "Blast Freezer 2", "sibling_entity": "Blast Freezer 5",
        "attr_name": "Core Chill Duration", "other_attr": "Pallet Slot Count",
        "target_val": "135 minutes", "sibling_val": "195 minutes", "other_val": "32 pallets",
        "query": "How long does core chilling take inside Blast Freezer 2?",
    },
    {
        "project": "marigold", "window": "2025q3", "id": "hard-nmd-25",
        "target_entity": "Benefit Plan Tier Silver", "sibling_entity": "Benefit Plan Tier Bronze",
        "attr_name": "Dental Annual Cap", "other_attr": "Vision Frame Allowance",
        "target_val": "2,750 dollars", "sibling_val": "1,400 dollars", "other_val": "320 dollars",
        "query": "What yearly dental reimbursement ceiling applies under the Silver benefit tier?",
    },
    {
        "project": "sandstone", "window": "2025q3", "id": "hard-nmd-26",
        "target_entity": "Edge Proxy West", "sibling_entity": "Edge Proxy East",
        "attr_name": "Burst Rate Limit", "other_attr": "TLS Session Cache",
        "target_val": "1,850 requests per second", "sibling_val": "3,200 requests per second", "other_val": "64 megabytes",
        "query": "What traffic burst throttle protects the West edge proxy?",
    },
]


# ---------------------------------------------------------------------------
# Kind 3: Temporal evolution (26 cases)
# Full 3-step chain per subject:
#   Step 1: Markdown note v1 (status: superseded, superseded_by: v2, older date)
#   Step 2: Markdown note v2 (status: active, supersedes: [v1], middle date)
#   Step 3: Recent chat message in artifacts.json updating to the CURRENT value
#           (latest date before FIXED_CLOCK = 2026-12-12)
# Chat messages carry ONLY the new fact in varied natural operational wording
# (no title prefix, no note memory_id, no old value, no "current" boilerplate).
# ---------------------------------------------------------------------------
TEMPORAL_SPECS: list[tuple[str, str, str, str, str, str, str, str, str, str]] = [
    ("solstice", "2026q3", "hard-tmp-01", "After-Hours Triage Hotline", "hotline extension", "ext. 4120", "ext. 4480", "ext. 4915",
     "Night nurse routing now rings ext. 4915 on the clinic switchboard.",
     "Which switchboard number answers overnight urgent nurse calls at Solstice?"),
    ("verbena", "2026q3", "hard-tmp-02", "Fern Pavilion CO2 Target", "CO2 enrichment level", "650 ppm", "780 ppm", "840 ppm",
     "Dialed the fern house gas injectors up to 840 ppm before morning misting.",
     "What carbon dioxide level does Verbena run inside the fern glasshouse now?"),
    ("cairn", "2026q3", "hard-tmp-03", "Harbor Channel Tug Escort", "minimum tug count", "2 tugs", "3 tugs", "4 tugs",
     "Harbormaster bulletin: bulk vessels entering the main channel need 4 tugs on station.",
     "How many assist boats must escort incoming bulk carriers at Cairn now?"),
    ("burlap", "2026q3", "hard-tmp-04", "Overnight Linehaul Speed Cap", "governor speed cap", "92 km/h", "88 km/h", "84 km/h",
     "Fleet telematics pushed an 84 km/h road limit to every night tractor ECU.",
     "What top highway speed limits Burlap night freight tractors right now?"),
    ("saffron", "2026q3", "hard-tmp-05", "Morning Wholesale Dispatch", "first van departure", "04:45", "04:15", "03:50",
     "First wholesale delivery van rolls out of the bakery bay at 03:50 starting this week.",
     "When does the first wholesale van leave Saffron bakery now?"),
    ("tarmac", "2026q3", "hard-tmp-06", "Apron Fuel Hydrant Pressure", "hydrant pressure limit", "310 kPa", "345 kPa", "370 kPa",
     "Pit manifold regulators are set to 370 kPa across stands one through eight.",
     "What ramp fueling line pressure is set across Tarmac parking stands now?"),
    ("vellum", "2026q3", "hard-tmp-07", "Interlibrary Courier Cadence", "courier pickup frequency", "twice weekly", "three times weekly", "every weekday",
     "Branch book crates are picked up every weekday morning by the regional shuttle.",
     "How frequently does the Vellum interbranch shuttle collect transfer bins now?"),
    ("terracotta", "2026q3", "hard-tmp-08", "Cellar Sulfur Dioxide Target", "free SO2 level", "26 mg/L", "31 mg/L", "35 mg/L",
     "Lab signoff from the barrel hall: hold free sulfur at 35 mg/L across stainless lots.",
     "What free sulfur reading is Terracotta holding inside cellar wine tanks now?"),
    ("alder", "2026q3", "hard-tmp-09", "Ozone Contact Basin Dose", "ozone dosing rate", "1.4 mg/L", "1.9 mg/L", "2.3 mg/L",
     "Treatment plant skids are feeding 2.3 mg/L ozone into the main contact chamber.",
     "What disinfectant gas feed rate is Alder injecting into the contact chamber now?"),
    ("linden", "2026q3", "hard-tmp-10", "Substation Recloser Attempts", "recloser retry count", "2 attempts", "3 attempts", "1 attempt",
     "Protection relays on distribution feeders were set to 1 attempt before lockout.",
     "How many auto-reclose tries do Linden feeder breakers make before locking out?"),
    ("cobaltine", "2026q3", "hard-tmp-11", "Vaccine Cooler Audit Cadence", "manual log cadence", "every 12 hours", "every 8 hours", "every 4 hours",
     "Pharmacy techs sign the cold-cabinet thermometer clipboard every 4 hours on shift.",
     "How often do Cobaltine technicians record manual cold-cabinet readings now?"),
    ("juniper", "2026q3", "hard-tmp-12", "Grease Trap Pumping Cycle", "pumping interval", "every 60 days", "every 45 days", "every 28 days",
     "Vacuum truck contractor is booked every 28 days for all commissary interceptors.",
     "How often are Juniper kitchen fat interceptors pumped out now?"),
    ("flintlock", "2026q3", "hard-tmp-13", "Dock Air Curtain Velocity", "air curtain speed", "11 m/s", "14 m/s", "17 m/s",
     "Blower drives over the frozen-bay doors are running at 17 m/s today.",
     "What doorway blower speed seals the cold loading bays at Flintlock now?"),
    ("marigold", "2026q3", "hard-tmp-14", "Meal Per Diem Allowance", "daily meal stipend", "55 dollars", "68 dollars", "76 dollars",
     "Finance updated field travel food reimbursement to 76 dollars per day.",
     "How much per-day food allowance does Marigold reimburse on business trips now?"),
    ("sandstone", "2026q3", "hard-tmp-15", "VPN Idle Disconnect Timer", "idle timeout", "12 hours", "6 hours", "90 minutes",
     "Remote tunnel gateways drop inactive employee sessions after 90 minutes.",
     "How long can an unused remote tunnel stay open on Sandstone gateways now?"),
    ("solstice", "2026q1", "hard-tmp-16", "Outpatient Copay Waiver Cap", "hardship waiver cap", "250 dollars", "400 dollars", "525 dollars",
     "Billing desk can waive up to 525 dollars on clinic hardship applications.",
     "What maximum patient fee relief can Solstice billing clerks approve now?"),
    ("verbena", "2026q1", "hard-tmp-17", "Glasshouse Shade Curtain Trigger", "solar irradiance trigger", "620 W/m2", "540 W/m2", "485 W/m2",
     "Roof shade cloth now deploys automatically once sunlight hits 485 W/m2.",
     "At what sunlight intensity do Verbena roof shade cloths close now?"),
    ("cairn", "2026q1", "hard-tmp-18", "Container Dwell Free Period", "free storage window", "5 days", "4 days", "72 hours",
     "Yard demurrage clock starts after 72 hours for unloaded import boxes.",
     "How long can import cargo boxes sit at Cairn terminal before storage fees start?"),
    ("burlap", "2026q1", "hard-tmp-19", "Pallet Height Clearance", "max pallet stack height", "210 cm", "195 cm", "182 cm",
     "Inbound dock gauges reject any shrink-wrapped pallet stack taller than 182 cm.",
     "What height clearance applies to inbound freight pallets at Burlap docks now?"),
    ("saffron", "2026q1", "hard-tmp-20", "Rye Flour Mill Blend", "whole-grain share", "30 percent rye", "42 percent rye", "54 percent rye",
     "Hearth dough batch sheets now call for 54 percent rye across the morning mix.",
     "What dark grain share goes into Saffron hearth bread dough now?"),
    ("tarmac", "2026q1", "hard-tmp-21", "Baggage Belt Scan Timeout", "belt jam threshold", "45 seconds", "30 seconds", "19 seconds",
     "Carousel photo-eyes trip a conveyor stall alert after 19 seconds of blockage.",
     "After how many blocked seconds does the Tarmac luggage carousel fault now?"),
    ("vellum", "2026q1", "hard-tmp-22", "Fine Grace Window", "overdue grace period", "3 days", "7 days", "10 days",
     "Circulation desk gives patrons 10 days past due date before late fees accrue.",
     "How many extra days after due date does Vellum wait before charging late fees?"),
    ("terracotta", "2026q1", "hard-tmp-23", "Bottling Line Nitrogen Purge", "headspace purge volume", "12 mL", "18 mL", "25 mL",
     "Filler spargers are dosing 25 mL of inert gas into every bottle neck.",
     "How much inert gas flushes each bottle neck on the Terracotta filler line now?"),
    ("alder", "2026q1", "hard-tmp-24", "Reservoir Intake Screen Mesh", "screen aperture size", "8 millimeters", "5 millimeters", "3 millimeters",
     "Raw-water intake drums were fitted with 3 millimeters stainless mesh panels.",
     "What mesh opening size filters raw reservoir water entering Alder plant now?"),
    ("linden", "2026q1", "hard-tmp-25", "Peak Demand Shaving Trigger", "substation shave threshold", "82 percent capacity", "76 percent capacity", "71 percent capacity",
     "Battery inverters dispatch load support whenever transformer load crosses 71 percent capacity.",
     "At what transformer load level do Linden batteries start shedding peak demand?"),
    ("sandstone", "2026q1", "hard-tmp-26", "SSH Bastion Certificate TTL", "short-lived cert TTL", "24 hours", "8 hours", "2 hours",
     "Jump-host CA mints ephemeral operator credentials valid for 2 hours.",
     "How long do Sandstone jump-host login certificates stay valid now?"),
]


# ---------------------------------------------------------------------------
# Kind 4: Mixed statuses & 12-24 month date spread (26 cases)
# Three realistic sub-modes across 2025-01 through 2026-11:
#   - "supersedes_active" (10 cases): older status=active note with
#     superseded_by pointing to a newer status=active note (with supersedes).
#     Both are visible to default status filters (so plain BM25 sees both and
#     gets tripped up when the older note matches query wording closely), while
#     production resolves supersession links to the active successor.
#   - "needs_review" (10 cases): older status=needs-review note (overdue
#     review_after, visible in default recall!) competing against a newer
#     status=active note, plus an archived 2025-01 baseline note for vault depth.
#   - "archived_pair" (6 cases): explicit scope {status: archived, project}
#     with TWO archived notes from distinct periods so status filtering alone
#     leaves multiple archived candidates to rank.
# ---------------------------------------------------------------------------
MIXED_STATUS_SPECS: list[dict[str, Any]] = [
    # --- Mode A: supersedes_active (10 cases) ---
    {
        "mode": "supersedes_active", "project": "solstice", "window": "2025q1", "id": "hard-mxs-01",
        "old_title": "Autoclave Sterilization Cycle", "new_title": "Steam Chamber Thermal Protocol",
        "old_heading": "Cycle Parameters", "new_heading": "Chamber Parameters",
        "old_body": "Solstice surgical trays run through the autoclave sterilization cycle at 121 Celsius for 30 minutes across examination wings.",
        "new_body": "Pressurized steam chamber runs for Solstice medical instruments use 134 Celsius for 18 minutes following validation.",
        "target_val": "134 Celsius for 18 minutes",
        "old_date": "2025-02-11", "new_date": "2026-09-14", "scope": None,
        "query": "What autoclave sterilization temperature and duration does Solstice run on surgical trays?",
    },
    {
        "mode": "supersedes_active", "project": "verbena", "window": "2025q1", "id": "hard-mxs-02",
        "old_title": "Seed Bank Drawer Humidity", "new_title": "Germplasm Cabinet Desiccant Target",
        "old_heading": "Cabinet Moisture", "new_heading": "Desiccant Setting",
        "old_body": "Verbena seed bank drawer humidity holds at 28 percent RH inside the cold vault compartments.",
        "new_body": "Dry germplasm storage drawers at Verbena hold 15 percent RH via silica cartridges.",
        "target_val": "15 percent RH",
        "old_date": "2025-03-04", "new_date": "2026-08-19", "scope": None,
        "query": "What humidity percentage does Verbena hold in the seed bank drawer?",
    },
    {
        "mode": "supersedes_active", "project": "cairn", "window": "2025q1", "id": "hard-mxs-03",
        "old_title": "Berth Mooring Line Tension", "new_title": "Quay Bollard Load Ceiling",
        "old_heading": "Mooring Limit", "new_heading": "Bollard Rating",
        "old_body": "Cairn harbor berth mooring line tension is capped at 360 kilonewtons during bulk carrier docking.",
        "new_body": "Deepwater quay bollards along Cairn piers accommodate up to 420 kilonewtons per hawser.",
        "target_val": "420 kilonewtons",
        "old_date": "2025-01-25", "new_date": "2026-10-02", "scope": None,
        "query": "What mooring line tension limit governs Cairn berth docking?",
    },
    {
        "mode": "supersedes_active", "project": "burlap", "window": "2025q1", "id": "hard-mxs-04",
        "old_title": "Cross-Dock Barcode Symbology", "new_title": "Pallet Label Encoding Spec",
        "old_heading": "Scanner Format", "new_heading": "Encoding Standard",
        "old_body": "Burlap cross-dock barcode label symbology uses Code-39 legacy stickers on outbound freight cartons.",
        "new_body": "Outbound Burlap pallet stickers encode routing fields in GS1-128 composite format.",
        "target_val": "GS1-128 composite",
        "old_date": "2025-02-18", "new_date": "2026-07-14", "scope": None,
        "query": "Which barcode label symbology does Burlap cross-dock use on outbound cartons?",
    },
    {
        "mode": "supersedes_active", "project": "saffron", "window": "2025q1", "id": "hard-mxs-05",
        "old_title": "Pastry Lamination Butter Temp", "new_title": "Croissant Fat Sheet Conditioning",
        "old_heading": "Butter Block", "new_heading": "Sheet Conditioning",
        "old_body": "Saffron pastry lamination butter block temperature sits at 19 Celsius before folding through rollers.",
        "new_body": "Chilled croissant fat sheets at Saffron enter the sheeter at 14 Celsius for crisp layers.",
        "target_val": "14 Celsius",
        "old_date": "2025-03-22", "new_date": "2026-09-11", "scope": None,
        "query": "What butter block temperature does Saffron use during pastry lamination?",
    },
    {
        "mode": "supersedes_active", "project": "tarmac", "window": "2025q1", "id": "hard-mxs-06",
        "old_title": "Towbar Shear Pin Grade", "new_title": "Pushback Coupling Fastener Spec",
        "old_heading": "Pin Alloy", "new_heading": "Coupling Fastener",
        "old_body": "Tarmac aircraft towbar shear pin grade specifies Grade 5.6 alloy bolts in ramp toolboxes.",
        "new_body": "Pushback bar breakaway couplings at Tarmac use Grade 8.8 steel fasteners across heavy gates.",
        "target_val": "Grade 8.8 steel",
        "old_date": "2025-01-30", "new_date": "2026-08-29", "scope": None,
        "query": "What towbar shear pin grade does Tarmac stock for aircraft pushback?",
    },
    {
        "mode": "supersedes_active", "project": "terracotta", "window": "2025q1", "id": "hard-mxs-08",
        "old_title": "Membrane Press Final Pressure", "new_title": "Pneumatic Must Extraction Cap",
        "old_heading": "Press Stage", "new_heading": "Extraction Ceiling",
        "old_body": "Terracotta membrane press final pressure reaches 2.4 bar on white grape pomace loads.",
        "new_body": "Pneumatic bladder grape extraction at Terracotta tops out at 1.6 bar to avoid bitter phenolics.",
        "target_val": "1.6 bar",
        "old_date": "2025-03-15", "new_date": "2026-06-21", "scope": None,
        "query": "What final membrane press pressure does Terracotta run on grape pomace?",
    },
    {
        "mode": "supersedes_active", "project": "linden", "window": "2025q3", "id": "hard-mxs-10",
        "old_title": "Capacitor Bank Switching Delay", "new_title": "Shunt Bank Discharge Hold",
        "old_heading": "Re-Energize Wait", "new_heading": "Discharge Hold",
        "old_body": "Linden capacitor bank switching delay requires a 90 seconds wait before re-energizing substation bays.",
        "new_body": "Internal bleed resistors on Linden shunt bays require a 300 seconds hold before closing breakers.",
        "target_val": "300 seconds",
        "old_date": "2025-08-05", "new_date": "2026-09-27", "scope": None,
        "query": "How long must Linden wait before re-energizing switched capacitor banks?",
    },
    {
        "mode": "supersedes_active", "project": "juniper", "window": "2025q3", "id": "hard-mxs-12",
        "old_title": "Dishpit Sanitizer Strength", "new_title": "Warewashing Rinse Solution Spec",
        "old_heading": "Sink Sanitizer", "new_heading": "Rinse Solution",
        "old_body": "Juniper dishpit sanitizer strength in three-bay sinks measures 120 ppm chlorine on test strips.",
        "new_body": "Final warewashing rinse basins at Juniper hold 250 ppm quat verified before each meal service.",
        "target_val": "250 ppm quat",
        "old_date": "2025-07-28", "new_date": "2026-08-15", "scope": None,
        "query": "What sanitizer strength does Juniper verify in dishpit sinks?",
    },
    {
        "mode": "supersedes_active", "project": "marigold", "window": "2025q3", "id": "hard-mxs-14",
        "old_title": "Expense Receipt Dollar Floor", "new_title": "Travel Voucher Proof Limit",
        "old_heading": "Receipt Rule", "new_heading": "Voucher Proof",
        "old_body": "Marigold expense receipt dollar floor demands itemized slips for charges over 75 dollars.",
        "new_body": "Employee reimbursement vouchers under Marigold require scanned merchant proof above 35 dollars.",
        "target_val": "35 dollars",
        "old_date": "2025-09-14", "new_date": "2026-09-30", "scope": None,
        "query": "Above what dollar amount does Marigold require itemized expense receipts?",
    },
    # --- Mode B: needs_review (10 cases) ---
    {
        "mode": "needs_review", "project": "vellum", "window": "2025q1", "id": "hard-mxs-07",
        "old_title": "Microfilm Cold Room Target (Draft)", "new_title": "Microfilm Cold Room Target",
        "old_heading": "Vault Climate", "new_heading": "Vault Climate",
        "old_body": "Vellum microfilm reels store in the climate room at 12 Celsius pending archival audit.",
        "new_body": "Vellum microfilm reels store in the climate room at 4 Celsius for long-term acetate stability.",
        "target_val": "4 Celsius", "archive_val": "16 Celsius",
        "old_date": "2025-02-27", "review_after": "2025-09-01", "new_date": "2026-10-18", "scope": None,
        "query": "What storage room temperature preserves Vellum microfilm reels?",
    },
    {
        "mode": "needs_review", "project": "alder", "window": "2025q3", "id": "hard-mxs-09",
        "old_title": "Dewatering Press Belt Setting (Draft)", "new_title": "Dewatering Press Belt Setting",
        "old_heading": "Belt Drive", "new_heading": "Belt Drive",
        "old_body": "Alder sludge dewatering presses operate at 6.8 meters per minute pending polymer jar checks.",
        "new_body": "Alder sludge dewatering presses operate at 4.2 meters per minute to hold cake dryness.",
        "target_val": "4.2 meters per minute", "archive_val": "7.5 meters per minute",
        "old_date": "2025-07-19", "review_after": "2026-01-15", "new_date": "2026-10-08", "scope": None,
        "query": "How fast do Alder sludge dewatering belts travel during cake pressing?",
    },
    {
        "mode": "needs_review", "project": "cobaltine", "window": "2025q3", "id": "hard-mxs-11",
        "old_title": "Compounding Room Pressure Spec (Draft)", "new_title": "Compounding Room Pressure Spec",
        "old_heading": "Room Delta", "new_heading": "Room Delta",
        "old_body": "Cobaltine sterile compounding rooms maintain 9 pascals over adjacent corridors pending airflow balance.",
        "new_body": "Cobaltine sterile compounding rooms maintain 18 pascals over adjacent corridors during shifts.",
        "target_val": "18 pascals", "archive_val": "6 pascals",
        "old_date": "2025-09-02", "review_after": "2026-02-01", "new_date": "2026-10-11", "scope": None,
        "query": "What positive air pressure differential holds inside Cobaltine compounding suites?",
    },
    {
        "mode": "needs_review", "project": "flintlock", "window": "2025q3", "id": "hard-mxs-13",
        "old_title": "Ammonia Sensor Alarm Floor (Draft)", "new_title": "Ammonia Sensor Alarm Floor",
        "old_heading": "Evacuation Trigger", "new_heading": "Evacuation Trigger",
        "old_body": "Flintlock cold hall ammonia sensors sound evacuation horns at 60 ppm ammonia pending calibration.",
        "new_body": "Flintlock cold hall ammonia sensors sound evacuation horns at 25 ppm ammonia across machine rooms.",
        "target_val": "25 ppm ammonia", "archive_val": "80 ppm ammonia",
        "old_date": "2025-08-16", "review_after": "2026-01-30", "new_date": "2026-10-20", "scope": None,
        "query": "What refrigerant gas reading triggers hall evacuation at Flintlock?",
    },
    {
        "mode": "needs_review", "project": "sandstone", "window": "2025q3", "id": "hard-mxs-15",
        "old_title": "Sinkhole Feed Refresh Cadence (Draft)", "new_title": "Sinkhole Feed Refresh Cadence",
        "old_heading": "Blocklist Pull", "new_heading": "Blocklist Pull",
        "old_body": "Sandstone perimeter resolvers pull DNS sinkhole threat lists every 6 hours pending feed audit.",
        "new_body": "Sandstone perimeter resolvers pull DNS sinkhole threat lists every 15 minutes from signed mirrors.",
        "target_val": "every 15 minutes", "archive_val": "every 24 hours",
        "old_date": "2025-07-22", "review_after": "2026-01-10", "new_date": "2026-10-14", "scope": None,
        "query": "How often do Sandstone resolvers refresh their DNS sinkhole threat list?",
    },
    {
        "mode": "needs_review", "project": "solstice", "window": "2025q3", "id": "hard-mxs-16",
        "old_title": "Lead Apron Inspection Interval (Draft)", "new_title": "Lead Apron Inspection Interval",
        "old_heading": "Fluoroscopy Check", "new_heading": "Fluoroscopy Check",
        "old_body": "Solstice imaging technicians fluoroscopy-scan protective lead aprons every 24 months pending signoff.",
        "new_body": "Solstice imaging technicians fluoroscopy-scan protective lead aprons every 6 months for seam cracks.",
        "target_val": "every 6 months", "archive_val": "every 36 months",
        "old_date": "2025-08-10", "review_after": "2026-02-15", "new_date": "2026-10-09", "scope": {"project": "solstice"},
        "query": "How frequently are Solstice radiology lead garments scanned for cracks?",
    },
    {
        "mode": "needs_review", "project": "verbena", "window": "2025q3", "id": "hard-mxs-17",
        "old_title": "Pollinator Vent Screen Size (Draft)", "new_title": "Pollinator Vent Screen Size",
        "old_heading": "Gate Mesh", "new_heading": "Gate Mesh",
        "old_body": "Verbena conservatory hive entry vents fit 7.0 millimeters mesh screens pending wasp trials.",
        "new_body": "Verbena conservatory hive entry vents fit 4.5 millimeters mesh screens to block hornets.",
        "target_val": "4.5 millimeters", "archive_val": "9.0 millimeters",
        "old_date": "2025-09-18", "review_after": "2026-03-01", "new_date": "2026-10-22", "scope": {"project": "verbena"},
        "query": "What screen opening guards Verbena conservatory pollinator vents?",
    },
    {
        "mode": "needs_review", "project": "cairn", "window": "2025q3", "id": "hard-mxs-18",
        "old_title": "Ballast Salinity Audit Ceiling (Draft)", "new_title": "Ballast Salinity Audit Ceiling",
        "old_heading": "Discharge Limit", "new_heading": "Discharge Limit",
        "old_body": "Cairn harbor inspectors test ship ballast water against an 18 PSU salinity limit pending review.",
        "new_body": "Cairn harbor inspectors test ship ballast water against a 32 PSU salinity limit before pumping.",
        "target_val": "32 PSU", "archive_val": "12 PSU",
        "old_date": "2025-07-11", "review_after": "2026-01-20", "new_date": "2026-10-04", "scope": {"project": "cairn"},
        "query": "What salinity measurement governs Cairn vessel ballast checks?",
    },
    {
        "mode": "needs_review", "project": "burlap", "window": "2025q3", "id": "hard-mxs-19",
        "old_title": "Reefer Pre-Cool Lead Time (Draft)", "new_title": "Reefer Pre-Cool Lead Time",
        "old_heading": "Chill Window", "new_heading": "Chill Window",
        "old_body": "Burlap yard dispatch starts refrigerated trailer units 30 minutes prior to dock loading pending trial.",
        "new_body": "Burlap yard dispatch starts refrigerated trailer units 75 minutes prior to dock loading.",
        "target_val": "75 minutes", "archive_val": "20 minutes",
        "old_date": "2025-08-25", "review_after": "2026-02-20", "new_date": "2026-10-17", "scope": {"project": "burlap"},
        "query": "How far ahead does Burlap pre-chill refrigerated trailers before dock loading?",
    },
    {
        "mode": "needs_review", "project": "juniper", "window": "2026q1", "id": "hard-mxs-26",
        "old_title": "Deep-Fryer Oil Filtration Cadence (Draft)", "new_title": "Deep-Fryer Oil Filtration Cadence",
        "old_heading": "Skim Cycle", "new_heading": "Skim Cycle",
        "old_body": "Juniper line cooks filter commercial fryer oil every 12 service hours pending viscosity tests.",
        "new_body": "Juniper line cooks filter commercial fryer oil every 4 service hours during peak menus.",
        "target_val": "every 4 service hours", "archive_val": "every 18 service hours",
        "old_date": "2025-06-12", "review_after": "2026-01-29", "new_date": "2026-10-25", "scope": None,
        "query": "How often do Juniper kitchen crews filter deep-fryer oil during service?",
    },
    # --- Mode C: archived_pair (6 cases) ---
    {
        "mode": "archived_pair", "project": "saffron", "window": "2025q3", "id": "hard-mxs-20",
        "target_title": "Flour Silo Vibratory Sifter (2025-Q1)", "distractor_title": "Flour Silo Vibratory Sifter (2025-Q4)",
        "target_heading": "Mesh Rating", "distractor_heading": "Mesh Rating",
        "target_body": "During the 2025-Q1 winter milling run, the Saffron flour silo sifter ran 750 microns wire mesh screens.",
        "distractor_body": "During the 2025-Q4 autumn milling run, the Saffron flour silo sifter ran 420 microns wire mesh screens.",
        "target_val": "750 microns",
        "target_date": "2025-03-10", "distractor_date": "2025-11-18",
        "scope": {"status": "archived", "project": "saffron"},
        "query": "What screen micron rating did the Saffron flour silo use in winter 2025-Q1?",
    },
    {
        "mode": "archived_pair", "project": "tarmac", "window": "2025q3", "id": "hard-mxs-21",
        "target_title": "Runway Friction Audit (Spring 2025)", "distractor_title": "Runway Friction Audit (Autumn 2025)",
        "target_heading": "Rubber Removal Trigger", "distractor_heading": "Rubber Removal Trigger",
        "target_body": "Spring 2025 airfield tests at Tarmac scheduled runway rubber blasting below 0.38 Mu friction.",
        "distractor_body": "Autumn 2025 airfield tests at Tarmac scheduled runway rubber blasting below 0.52 Mu friction.",
        "target_val": "0.38 Mu",
        "target_date": "2025-04-12", "distractor_date": "2025-10-20",
        "scope": {"status": "archived", "project": "tarmac"},
        "query": "What spring 2025 runway friction score triggered rubber blasting at Tarmac?",
    },
    {
        "mode": "archived_pair", "project": "vellum", "window": "2025q3", "id": "hard-mxs-22",
        "target_title": "Catalog Drawer Stock Spec (2025-Q1)", "distractor_title": "Catalog Drawer Stock Spec (2025-Q4)",
        "target_heading": "Card Stock Weight", "distractor_heading": "Card Stock Weight",
        "target_body": "Vellum 2025-Q1 catalog drawer cards used 180 gsm rag paper for subject cross-references.",
        "distractor_body": "Vellum 2025-Q4 catalog drawer cards used 240 gsm bristol board for author dividers.",
        "target_val": "180 gsm rag",
        "target_date": "2025-02-14", "distractor_date": "2025-11-04",
        "scope": {"status": "archived", "project": "vellum"},
        "query": "What paper stock weight did Vellum use for 2025-Q1 catalog drawer cards?",
    },
    {
        "mode": "archived_pair", "project": "terracotta", "window": "2025q3", "id": "hard-mxs-23",
        "target_title": "Reserve Bottle Wax Dip (Summer 2025)", "distractor_title": "Reserve Bottle Wax Dip (Winter 2025)",
        "target_heading": "Wax Formula", "distractor_heading": "Wax Formula",
        "target_body": "Summer 2025 Terracotta reserve bottles used a 45 percent rosin dipping wax blend.",
        "distractor_body": "Winter 2025 Terracotta reserve bottles used a 70 percent beeswax dipping blend.",
        "target_val": "45 percent rosin",
        "target_date": "2025-07-19", "distractor_date": "2025-12-08",
        "scope": {"status": "archived", "project": "terracotta"},
        "query": "What dipping wax mixture sealed Terracotta reserve bottles in summer 2025?",
    },
    {
        "mode": "archived_pair", "project": "alder", "window": "2025q3", "id": "hard-mxs-24",
        "target_title": "Alum Basin Interior Coating (2025-Q1)", "distractor_title": "Alum Basin Interior Coating (2025-Q3)",
        "target_heading": "Lining Material", "distractor_heading": "Lining Material",
        "target_body": "In 2025-Q1, Alder alum coagulant tanks carried a polyurea elastomer interior lining.",
        "distractor_body": "In 2025-Q3, Alder alum coagulant tanks carried a coal-tar epoxy interior lining.",
        "target_val": "polyurea elastomer",
        "target_date": "2025-03-01", "distractor_date": "2025-09-21",
        "scope": {"status": "archived", "project": "alder"},
        "query": "What interior tank lining protected Alder alum basins in 2025-Q1?",
    },
    {
        "mode": "archived_pair", "project": "linden", "window": "2025q3", "id": "hard-mxs-25",
        "target_title": "Bay Surge Arrester Spec (Spring 2025)", "distractor_title": "Bay Surge Arrester Spec (Autumn 2025)",
        "target_heading": "Arrester Class", "distractor_heading": "Arrester Class",
        "target_body": "Spring 2025 Linden substation bays used 138 kV metal-oxide arresters on north feeders.",
        "distractor_body": "Autumn 2025 Linden substation bays used 120 kV silicon-carbide arresters on south feeders.",
        "target_val": "138 kV metal-oxide",
        "target_date": "2025-04-28", "distractor_date": "2025-11-12",
        "scope": {"status": "archived", "project": "linden"},
        "query": "Which surge arrester class protected Linden north feeders in spring 2025?",
    },
]


# ---------------------------------------------------------------------------
# Kind 5: Cross-source (Markdown note + chat message, BOTH grade 2) (26 cases)
# Neither source alone has the complete answer: the note holds the permanent
# rule/component and the chat holds a plain, varied operational message with
# ONLY the live fact (no project/title prefix template). Queries paraphrase the
# chat half so lexical matching alone does not trivially solve both sources.
# ---------------------------------------------------------------------------
CROSS_SOURCE_SPECS: list[tuple[str, str, str, str, str, str, str, str, str]] = [
    ("solstice", "2026q1", "hard-xsc-01", "Clinic Flu Vaccination Protocol", "Vaccine Storage Rule", "Cold room 2B at 3.5 Celsius",
     "Courier shifted flu vial drop-offs to Thursday 06:30 starting November.", "Thursday 06:30",
     "Where must Solstice store flu vaccines and when does the courier drop off seasonal doses?"),
    ("verbena", "2026q1", "hard-xsc-02", "Orchid Quarantine Bench", "Isolation Rule", "14-day glass cloche quarantine",
     f"{PEOPLE[2]} is tending isolated orchids on bench C3 all week.", PEOPLE[2],
     "How long does Verbena isolate newly arrived orchids and who is tending bench C3?"),
    ("cairn", "2026q1", "hard-xsc-03", "Dredging Spoils Barge Permit", "Permit Condition", "Permit MAR-419 offshore zone 4",
     "Spoils hopper Heron casts off Saturday at 05:15 on the outgoing tide.", "Saturday at 05:15",
     "Which dredging permit authorizes Cairn spoils and when does hopper Heron sail?"),
    ("burlap", "2026q1", "hard-xsc-04", "Hazardous Drum Manifest", "Placard Rule", "UN Class 3 diamond placard",
     "Fourteen solvent drums are staged inside Bay 11 for Tuesday pickup.", "Bay 11",
     "What hazard placard marks Burlap solvent drums and which bay stages them?"),
    ("saffron", "2026q1", "hard-xsc-05", "Gluten-Free Mixing Zone", "Separation Policy", "Dedicated stainless room behind sliding glass",
     "Milled oat sacks from lot OF-882 passed gluten screening with clean lab papers.", "OF-882",
     "How does Saffron isolate gluten-free dough and which milled oat lot cleared lab checks?"),
    ("tarmac", "2026q1", "hard-xsc-06", "Runway Lighting Annual Audit", "Photometric Standard", "FAA AC 150/5345 intensity floor",
     f"{PEOPLE[5]} reserved the overnight runway lighting shutdown for 01:30.", "01:30",
     "Which photometric standard governs Tarmac runway lamps and when is the shutdown reserved?"),
    ("vellum", "2026q1", "hard-xsc-07", "Rare Map Conservation Policy", "Handling Policy", "Mylar encapsulation with cotton gloves",
     "Bindery courier brings Folio Atlas 1894 back to archives on December 4.", "December 4",
     "How do Vellum staff handle rare maps and when does Folio Atlas 1894 return from bindery?"),
    ("terracotta", "2026q1", "hard-xsc-08", "Barrel Cooperage Warranty", "Warranty Clause", "36-month stave leakage coverage",
     "Cooper workshop swapped two weeping barrel heads from lot CP-309.", "CP-309",
     "How long does Terracotta barrel stave coverage run and which cooper lot needed head repairs?"),
    ("alder", "2026q1", "hard-xsc-09", "Filter Media Replacement Plan", "Media Spec", "0.95 mm effective-size anthracite",
     "Contractors begin repacking anthracite media in Filter Bed 4 on Monday at 07:00.", "Monday at 07:00",
     "What anthracite grain spec does Alder require and when does Filter Bed 4 repacking begin?"),
    ("linden", "2026q1", "hard-xsc-10", "Substation Breaker Oil Test", "Dielectric Standard", "Minimum 35 kV breakdown voltage",
     "Morning lab vial BRK-19 passed dielectric testing at 41 kV.", "41 kV",
     "What insulating oil voltage floor does Linden enforce and what reading came back on vial BRK-19?"),
    ("cobaltine", "2026q1", "hard-xsc-11", "Recall Quarantine Bin", "Recall Procedure", "Red sealed tote with Form RX-19",
     "Pharmacist sealed pulled lot VAX-514 inside red tote 3 at 10:20.", "red tote 3",
     "What paperwork seals recalled medicine at Cobaltine and which bin holds lot VAX-514?"),
    ("juniper", "2026q1", "hard-xsc-12", "Allergen Prep Color Code", "Board Colors", "Purple cutting boards for nut-free prep",
     "Vendor substituted sunflower seed butter SKU-714 in place of almond paste.", "SKU-714",
     "Which cutting board color designates nut-free prep at Juniper and what sunflower butter code arrived?"),
    ("flintlock", "2026q1", "hard-xsc-13", "Forklift Battery Watering", "Watering Rule", "Deionized water post-charge only",
     f"{PEOPLE[7]} topped off traction cells on lift FL-07 at 16:10.", PEOPLE[7],
     "When and how must Flintlock crews refill lift batteries and who tended truck FL-07?"),
    ("marigold", "2026q1", "hard-xsc-14", "Relocation Stipend Policy", "Eligibility Rule", "4,500 dollars lump sum after 60 days",
     "Moving payout REL-208 cleared bank batching for Friday disbursement.", "Friday",
     "What moving allowance rule does Marigold pay and on which day does payout REL-208 settle?"),
    ("sandstone", "2026q1", "hard-xsc-15", "BGP Route Flap Damping", "Damping Config", "Suppress penalty 2000 for 15 minutes",
     "Transit neighbor AS-64519 tripped route suppression twice around 11:05.", "AS-64519",
     "What BGP flap penalty threshold runs on Sandstone borders and which external peer tripped it?"),
    ("solstice", "2026q3", "hard-xsc-16", "Oxygen Cylinder Manifold", "Switchover Rule", "Auto-switch at 350 psi manifold pressure",
     "Medical gas vendor swapped six fresh oxygen H-cylinders onto Bank B at 08:40.", "08:40",
     "At what manifold pressure does Solstice oxygen supply switch over and when was Bank B swapped?"),
    ("verbena", "2026q3", "hard-xsc-17", "Biological Pest Release", "Predator Protocol", "500 lacewing larvae per 100 square meters",
     f"{PEOPLE[4]} scattered beneficial insect parcel BIO-611 across Palm Wing.", PEOPLE[4],
     "What beneficial larvae density does Verbena apply and who distributed parcel BIO-611?"),
    ("cairn", "2026q3", "hard-xsc-18", "Shore Power Hookup Policy", "Cable Rating", "6.6 kV shore plug with ground interlock",
     "Cargo ship MV-Nordic tied into the Berth 2 shore electrical vault at 14:05.", "MV-Nordic",
     "What shore power voltage does Cairn supply and which ship tied into Berth 2?"),
    ("burlap", "2026q3", "hard-xsc-19", "Cold-Chain Seal Verification", "Seal Protocol", "Tamper bolt seal recorded on POD",
     "Chilled box TR-408 checked in intact carrying bolt tag SB-9921.", "SB-9921",
     "What door lock verification does Burlap require on chilled loads and which tag came off TR-408?"),
    ("saffron", "2026q3", "hard-xsc-20", "Sourdough Culture Backup", "Starter Archive", "Frozen 200-gram mother discs in chest freezer",
     "Bakers thawed archive puck SD-2026-10 cleanly ahead of Saturday fermentation.", "SD-2026-10",
     "How does Saffron preserve backup wild yeast culture and which frozen puck was revived?"),
    ("tarmac", "2026q3", "hard-xsc-21", "Bird Strike Reporting", "Reporting Rule", "Submit Wildlife Form W-12 within 4 hours",
     f"{PEOPLE[1]} filed the morning goose strike near Runway 27.", PEOPLE[1],
     "Which wildlife form documents bird strikes at Tarmac and who filed the Runway 27 goose hit?"),
    ("vellum", "2026q3", "hard-xsc-22", "Public Wi-Fi Voucher Rule", "Guest Access", "4-hour rotating voucher printed at reference desk",
     "Front desk printed today's guest slips beginning with VLM-884.", "VLM-884",
     "How long do Vellum visitor wireless passes stay active and what code prefix issued today?"),
    ("terracotta", "2026q3", "hard-xsc-23", "Tasting Room Pour Standard", "Pour Volume", "45 milliliter measured tasting pour",
     "Cellar stewards uncorked six cases of Reserve Syrah 2023 for weekend flights.", "six cases",
     "What measured glass volume serves Terracotta tasting flights and how much Reserve Syrah 2023 opened?"),
    ("alder", "2026q3", "hard-xsc-24", "Lab Coliform Confirmation", "Confirmation Rule", "24-hour Colilert tray incubation at 35 Celsius",
     "Tap sample DP-12 came back zero CFU on Tuesday's bench sheet.", "zero CFU",
     "How does Alder verify bacterial water samples and what count did tap DP-12 return?"),
    ("linden", "2026q3", "hard-xsc-25", "Drone Line Inspection Policy", "Clearance Rule", "Minimum 6-meter standoff from energized conductors",
     f"{PEOPLE[13]} finished scanning Corridor North towers with no thermal faults.", PEOPLE[13],
     "What minimum distance keeps Linden inspection aircraft clear of live wires and who flew Corridor North?"),
    ("flintlock", "2026q3", "hard-xsc-26", "Generator Load Bank Drill", "Test Load", "80 percent rated kW for 2 hours monthly",
     "Standby diesel GenSet-2 carried 640 kW steadily throughout Wednesday testing.", "640 kW",
     "What monthly load target tests Flintlock backup generators and what output did GenSet-2 sustain?"),
]


# ---------------------------------------------------------------------------
# Kind 6: Unidentified entity (27 cases)
# Query does NOT name any project slug, ticket ID, entity code, or unique name,
# AND has ZERO shared stemmed content word with the answering document
# (title, headings, and full body). Describes problem/role/symptom conceptually.
# ---------------------------------------------------------------------------
UNIDENTIFIED_SPECS: list[dict[str, Any]] = [
    {
        "project": "solstice", "window": "2025q3", "id": "hard-uid-01",
        "memory_id": "solstice-anesthesia-scavenger",
        "path": "Projects/Solstice/AnesthesiaScavenger.md",
        "title": "Operating Room Gas Exhaust",
        "heading": "Vacuum Suction Floor",
        "body": (
            "## Theater Ventilation\n\n"
            "Negative-pressure ducts evacuate stray inhalant fumes away from surgical tables during lengthy dental extractions. "
            "Wall manometers display live airflow across each suite.\n\n"
            "## Vacuum Suction Floor\n\n"
            "Scavenger manifolds must pull at least 42 liters per minute before clinicians administer nitrous oxide sedatives. "
            "Portable canisters serve as interim backups whenever central pumps pause.\n\n"
            "## Filter Canisters\n\n"
            "Activated charcoal cartridges swap out every Friday evening."
        ),
        "query": "What minimum air extraction flow stops breathing hazards in clinic procedures?",
        "expected_text": "42 liters per minute",
    },
    {
        "project": "verbena", "window": "2025q1", "id": "hard-uid-02",
        "memory_id": "verbena-root-rot-remedy",
        "path": "Projects/Verbena/RootRotRemedy.md",
        "title": "Sapling Fungal Treatment",
        "heading": "Drainage Flush",
        "body": (
            "## Nursery Diagnostics\n\n"
            "Yellowing fern fronds and soggy bark medium point toward Pythium mycelium spreading across damp propagation trays. "
            "Staff isolate symptomatic pots on wire tables immediately.\n\n"
            "## Drainage Flush\n\n"
            "Horticulturists drench affected pots with 0.4 percent hydrogen peroxide solution and withhold overhead misting for 5 days. "
            "Fresh perlite replaces compacted moss once roots firm up.\n\n"
            "## Bench Sanitation\n\n"
            "Copper soap scrubs clear algae film from cedar slats."
        ),
        "query": "How do greenhouse caretakers rescue dying waterlogged plants suffering from soil mold?",
        "expected_text": "0.4 percent hydrogen peroxide",
    },
    {
        "project": "cairn", "window": "2025q3", "id": "hard-uid-03",
        "memory_id": "cairn-oil-sheen-boom",
        "path": "Projects/Cairn/OilSheenBoom.md",
        "title": "Surface Petroleum Containment",
        "heading": "Floating Skimmer Ring",
        "body": (
            "## Basin Patrol\n\n"
            "Skiff crews scan calm slips near refueling hoses for iridescent slicks every morning at slack tide. "
            "Absorbent pads ride inside bright orange lockers on every pier.\n\n"
            "## Floating Skimmer Ring\n\n"
            "Crews deploy 180 meters of inflatable containment barrier around leaking bilge outlets inside twenty minutes. "
            "Vacuum trucks pump recovered emulsion into coastal holding tanks.\n\n"
            "## Wildlife Notice\n\n"
            "Coastal biologists receive immediate radio notice if slicks drift past outer pilings."
        ),
        "query": "How much buoyant fence length blocks a harbor fuel spill on water?",
        "expected_text": "180 meters",
    },
    {
        "project": "burlap", "window": "2025q1", "id": "hard-uid-04",
        "memory_id": "burlap-brake-fade-hill",
        "path": "Projects/Burlap/BrakeFadeHill.md",
        "title": "Steep Descent Retarder Protocol",
        "heading": "Mountain Grade Gear",
        "body": (
            "## Alpine Highway\n\n"
            "Long downhill switchbacks overheat drum linings quickly whenever heavy trailers rely solely on foot pedals. "
            "Turnout gravel ramps remain clear year-round.\n\n"
            "## Mountain Grade Gear\n\n"
            "Operators lock transmissions into fourth gear and engage exhaust retarders below 48 kilometers per hour ahead of seven-percent inclines. "
            "Infrared pyrometers check hub warmth at the valley rest plaza.\n\n"
            "## Air Reservoirs\n\n"
            "Moisture drains open nightly to stop winter ice plugs."
        ),
        "query": "What slow descending driving speed prevents truck wheel scorching on high slopes?",
        "expected_text": "48 kilometers per hour",
    },
    {
        "project": "saffron", "window": "2025q3", "id": "hard-uid-05",
        "memory_id": "saffron-gummy-crumb-fix",
        "path": "Projects/Saffron/GummyCrumbFix.md",
        "title": "Dense Crumb Troubleshooting",
        "heading": "Internal Core Readiness",
        "body": (
            "## Quality Checks\n\n"
            "Sticky gray streaks near bottom crusts signal premature slicing or incomplete starch gelatinization during hearth runs. "
            "Lead bakers inspect cross-sections from every morning batch.\n\n"
            "## Internal Core Readiness\n\n"
            "Probe thermometers must verify an interior core reading of 98 Celsius before pulling rye rounds onto wire racks. "
            "Loaves rest undisturbed for ninety minutes prior to mechanical slicing.\n\n"
            "## Ambient Drafts\n\n"
            "Overhead fans stay off while hot batches cool to avoid cracked shells."
        ),
        "query": "What center roasting temperature stops soggy uncooked bread in the oven?",
        "expected_text": "98 Celsius",
    },
    {
        "project": "tarmac", "window": "2025q1", "id": "hard-uid-06",
        "memory_id": "tarmac-static-ground-reel",
        "path": "Projects/Tarmac/StaticGroundReel.md",
        "title": "Refueling Spark Prevention",
        "heading": "Bonding Clamp Resistance",
        "body": (
            "## Apron Refueling\n\n"
            "Jet kerosene flowing through rubber hoses builds electrostatic charge capable of igniting vapor clouds near wing vents. "
            "Copper reels mount beside every tanker manifold.\n\n"
            "## Bonding Clamp Resistance\n\n"
            "Technicians clip brass alligator clamps to unpainted landing gear lugs and confirm continuity under 10 ohms before opening fuel valves. "
            "Frayed braided cables retire immediately from service.\n\n"
            "## Storm Pause\n\n"
            "Pumping halts whenever lightning strikes inside eight kilometers."
        ),
        "query": "What electrical impedance limit guarantees safe grounding against aviation fire hazards?",
        "expected_text": "10 ohms",
    },
    {
        "project": "vellum", "window": "2025q3", "id": "hard-uid-07",
        "memory_id": "vellum-silverfish-traps",
        "path": "Projects/Vellum/SilverfishTraps.md",
        "title": "Paper Pest Prevention",
        "heading": "Adhesive Monitor Spacing",
        "body": (
            "## Basement Stacks\n\n"
            "Starch glues inside antique leather bindings attract nocturnal insects whenever summer dampness creeps along masonry baseboards. "
            "Dehumidifiers hum continuously behind folio aisles.\n\n"
            "## Adhesive Monitor Spacing\n\n"
            "Conservators place pheromone sticky cards every 6 meters along perimeter shelving and tally catches each fortnight. "
            "Elevated counts trigger targeted freezing of affected boxes.\n\n"
            "## Food Restriction\n\n"
            "Open beverages remain barred past foyer turnstiles."
        ),
        "query": "How far apart do library staff set bug traps to protect old books?",
        "expected_text": "6 meters",
    },
    {
        "project": "terracotta", "window": "2025q1", "id": "hard-uid-08",
        "memory_id": "terracotta-stuck-ferment",
        "path": "Projects/Terracotta/StuckFerment.md",
        "title": "Sluggish Yeast Recovery",
        "heading": "Nutrient Rescue Dose",
        "body": (
            "## Cellar Diagnostics\n\n"
            "When gravity readings stall above four percent residual sweetness, stressed Saccharomyces cells risk hydrogen sulfide off-odors. "
            "Lab technicians inspect viable cell counts under brightfield microscopes.\n\n"
            "## Nutrient Rescue Dose\n\n"
            "Winemakers stir 25 grams per hectoliter of yeast hulls alongside gentle aeration to revive stalled vats. "
            "Warming jackets nudge juice warmth gently up two degrees.\n\n"
            "## Restart Culture\n\n"
            "Acclimated starter jugs inoculate stubborn batches after twenty-four hours."
        ),
        "query": "What additive quantity restores halted grape fermentation in winery tanks?",
        "expected_text": "25 grams per hectoliter",
    },
    {
        "project": "alder", "window": "2025q1", "id": "hard-uid-09",
        "memory_id": "alder-water-hammer-valve",
        "path": "Projects/Alder/WaterHammerValve.md",
        "title": "Hydraulic Surge Damping",
        "heading": "Valve Stroke Speed",
        "body": (
            "## Distribution Mains\n\n"
            "Abruptly slamming butterfly gates sends violent pressure shockwaves echoing back through ductile iron conduits, cracking flange gaskets. "
            "Air relief domes perch atop hillside ridges.\n\n"
            "## Valve Stroke Speed\n\n"
            "Motorized actuators must close main discharge gates smoothly over 45 seconds so line surges stay harmless. "
            "Surge bladders hold nitrogen pre-charge inspected quarterly.\n\n"
            "## Acoustic Loggers\n\n"
            "Piezoelectric ears listen overnight for pinhole leaks."
        ),
        "query": "How slowly should pipe closures move to prevent destructive banging jolts?",
        "expected_text": "45 seconds",
    },
    {
        "project": "linden", "window": "2025q3", "id": "hard-uid-10",
        "memory_id": "linden-corona-hiss-wash",
        "path": "Projects/Linden/CoronaHissWash.md",
        "title": "Salt-Crusted Insulator Cleaning",
        "heading": "Deionized Spray Pressure",
        "body": (
            "## Coastal Switchyard\n\n"
            "Marine mist deposits conductive salt crusts onto ceramic strings, causing audible crackling discharges and flashover outages during fog. "
            "Ultraviolet cameras pinpoint arcing skirts from perimeter walkways.\n\n"
            "## Deionized Spray Pressure\n\n"
            "Live-line crews wash glazed porcelain discs using ultra-pure water jets at 5,500 kilopascals from insulated bucket booms. "
            "Water resistivity stays verified above ten megaohms.\n\n"
            "## Silicone Grease\n\n"
            "Hydrophobic coatings refresh coastal bushings every autumn."
        ),
        "query": "What high stream force rinses dirty power substation hardware safely?",
        "expected_text": "5,500 kilopascals",
    },
    {
        "project": "cobaltine", "window": "2025q3", "id": "hard-uid-11",
        "memory_id": "cobaltine-spill-cytotoxic",
        "path": "Projects/Cobaltine/SpillCytotoxic.md",
        "title": "Hazardous Ampoule Breakage",
        "heading": "Cordon Radius",
        "body": (
            "## Isolation Hoods\n\n"
            "Shattered oncology vials release toxic aerosols that contaminate tile grout and ventilation grilles unless sealed swiftly. "
            "Yellow spill kits sit beside compounding pass-through hatches.\n\n"
            "## Cordon Radius\n\n"
            "Responders rope off a 4-meter exclusion circle, don double nitrile gloves and respirators, and wipe shards with alkaline detergent pads. "
            "Contaminated gauze seals inside rigid yellow incineration pails.\n\n"
            "## Medical Log\n\n"
            "Occupational health nurses document every exposure incident."
        ),
        "query": "How wide a safety boundary isolates a broken dangerous pharmacy bottle?",
        "expected_text": "4-meter exclusion circle",
    },
    {
        "project": "juniper", "window": "2025q1", "id": "hard-uid-12",
        "memory_id": "juniper-pilot-flame-out",
        "path": "Projects/Juniper/PilotFlameOut.md",
        "title": "Gas Burner Ignition Recovery",
        "heading": "Purge Wait Period",
        "body": (
            "## Range Manifold\n\n"
            "Heavy boil-overs extinguish standing pilot jets beneath cast-iron grates, leaving unburned methane pooling inside oven cavities. "
            "Thermocouple valves interrupt main supply within seconds.\n\n"
            "## Purge Wait Period\n\n"
            "Cooks turn every control knob off and vent the appliance chamber for 5 minutes before attempting relighting with long strikers. "
            "Persistent sulfur odor triggers immediate main shutoff.\n\n"
            "## Annual Servicing\n\n"
            "Licensed fitters calibrate burner air shutters every spring."
        ),
        "query": "What safety delay should kitchen workers let stove fumes clear until sparking matches?",
        "expected_text": "5 minutes",
    },
    {
        "project": "flintlock", "window": "2025q1", "id": "hard-uid-13",
        "memory_id": "flintlock-floor-heave-heat",
        "path": "Projects/Flintlock/FloorHeaveHeat.md",
        "title": "Sub-Slab Frost Heave Protection",
        "heading": "Glycol Loop Minimum",
        "body": (
            "## Concrete Foundation\n\n"
            "Subzero storage halls gradually chill underlying clay soil until frozen groundwater expands and buckles concrete aisles upward. "
            "Buried PEX loops circulate warm fluid beneath rigid foam boards.\n\n"
            "## Glycol Loop Minimum\n\n"
            "Return headers on underfloor warming pipes must stay above 6 degrees Celsius to guarantee soil never freezes. "
            "Thermistor probes alert maintenance if circulation pumps stall.\n\n"
            "## Expansion Joints\n\n"
            "Polyurethane sealant fills slab seams against forklift wheel chipping."
        ),
        "query": "What low heating threshold stops warehouse ground pavement from cracking?",
        "expected_text": "6 degrees Celsius",
    },
    {
        "project": "marigold", "window": "2025q1", "id": "hard-uid-14",
        "memory_id": "marigold-overpayment-clawback",
        "path": "Projects/Marigold/OverpaymentClawback.md",
        "title": "Wage Error Recovery",
        "heading": "Installment Cap",
        "body": (
            "## Payroll Corrections\n\n"
            "Duplicate overtime entries occasionally inflate direct deposits before supervisors spot the clerical mistake. "
            "Written notice explains exact discrepancy math prior to any adjustment.\n\n"
            "## Installment Cap\n\n"
            "Repayment deductions never exceed 10 percent of net biweekly pay without signed employee consent for faster settlement. "
            "Severed staff receive standard invoice statements.\n\n"
            "## Audit Trail\n\n"
            "Signed repayment schedules attach directly to ledger journals."
        ),
        "query": "What maximum paycheck reduction recovers accidental extra salary money?",
        "expected_text": "10 percent",
    },
    {
        "project": "sandstone", "window": "2025q1", "id": "hard-uid-15",
        "memory_id": "sandstone-syn-flood-guard",
        "path": "Projects/Sandstone/SynFloodGuard.md",
        "title": "Half-Open Connection Exhaustion",
        "heading": "Cookie Activation Threshold",
        "body": (
            "## Edge Routers\n\n"
            "Spoofed TCP handshakes saturate kernel backlog tables until legitimate shoppers time out waiting for socket allocation. "
            "Stateless packet scrubbers inspect inbound headers at line rate.\n\n"
            "## Cookie Activation Threshold\n\n"
            "SYN cookies engage automatically once unacknowledged handshakes cross 12,000 per second on any public ingress interface. "
            "Telemetry dashboards chart drop ratios per autonomous system.\n\n"
            "## Blackhole Routes\n\n"
            "Upstream transit providers honor community-tagged null routes within thirty seconds."
        ),
        "query": "At what traffic spike do network firewalls stop malicious flood attacks?",
        "expected_text": "12,000 per second",
    },
    {
        "project": "solstice", "window": "2026q1", "id": "hard-uid-16",
        "memory_id": "solstice-sharps-box-swap",
        "path": "Projects/Solstice/SharpsBoxSwap.md",
        "title": "Needle Disposal Bin Replacement",
        "heading": "Fill Line Ceiling",
        "body": (
            "## Biohazard Hygiene\n\n"
            "Overstuffed puncture-resistant bins force clinicians to push syringes downward, risking accidental bloodborne pokes. "
            "Wall brackets hold red polycarbonate tubs beside phlebotomy chairs.\n\n"
            "## Fill Line Ceiling\n\n"
            "Orderlies snap lids shut and swap disposal tubs once contents reach 75 percent of marked capacity. "
            "Locked totes move to the basement autoclave cage nightly.\n\n"
            "## Manifest Slips\n\n"
            "Licensed haulers sign dual-copy weight tickets upon pickup."
        ),
        "query": "How full can a hospital waste bucket get until staff exchange it?",
        "expected_text": "75 percent",
    },
    {
        "project": "verbena", "window": "2026q3", "id": "hard-uid-17",
        "memory_id": "verbena-glass-hail-mesh",
        "path": "Projects/Verbena/GlassHailMesh.md",
        "title": "Shattered Skylight Protection",
        "heading": "Hail Impact Mesh",
        "body": (
            "## Roof Maintenance\n\n"
            "Severe spring thunderstorms hurl ice pellets onto arched conservatory glazing, raining glass slivers onto prized botanical beds. "
            "Aluminum tracks flank roof purlins.\n\n"
            "## Hail Impact Mesh\n\n"
            "Motorized knitted polyethylene netting tensions across outer glass panels whenever radar detects hailstones larger than 15 millimeters within thirty kilometers. "
            "Retracted rolls store inside weatherproof ridge housings.\n\n"
            "## Pane Stock\n\n"
            "Forty tempered replacement sheets stand upright inside the north barn."
        ),
        "query": "What storm iceball diameter triggers protective greenhouse canopy covers?",
        "expected_text": "15 millimeters",
    },
    {
        "project": "cairn", "window": "2026q1", "id": "hard-uid-18",
        "memory_id": "cairn-hull-biofouling",
        "path": "Projects/Cairn/HullBiofouling.md",
        "title": "Barnacle Hull Cleaning Rules",
        "heading": "Diver Capture Shroud",
        "body": (
            "## Drydock Alternatives\n\n"
            "Encrusted algae and mussels drag vessel fuel economy sharply down, yet scrubbing copper-based antifouling paint releases heavy metals into harbor silt. "
            "Environmental officers audit every underwater work permit.\n\n"
            "## Diver Capture Shroud\n\n"
            "In-water brush carts must filter scrubbed slurry down to 50 microns before returning effluent to the slip. "
            "Turbidity curtains surround workboats throughout scrubbing.\n\n"
            "## Paint Certificates\n\n"
            "Biocide-free silicone coatings qualify for simplified cleaning notices."
        ),
        "query": "What particle sieve fineness is mandatory when swimmers scrape ship bottoms?",
        "expected_text": "50 microns",
    },
    {
        "project": "burlap", "window": "2026q1", "id": "hard-uid-19",
        "memory_id": "burlap-sleep-fatigue-rule",
        "path": "Projects/Burlap/SleepFatigueRule.md",
        "title": "Long-Haul Rest Mandate",
        "heading": "Continuous Driving Ceiling",
        "body": (
            "## Cabin Safety\n\n"
            "Drowsy highway steering accounts for the sharpest rise in overnight lane departures across interstate corridors. "
            "Electronic cab logs enforce mandatory sleeper berth pauses.\n\n"
            "## Continuous Driving Ceiling\n\n"
            "Long-distance operators must pull over for a thirty-minute off-duty break after 4.5 hours of uninterrupted wheel time. "
            "Dispatchers cannot penalize schedule slips caused by safety stops.\n\n"
            "## Sleeper Berths\n\n"
            "Auxiliary climate packs keep bunks quiet without idling diesel engines."
        ),
        "query": "How soon should fatigued freight truckers park for a required road nap?",
        "expected_text": "4.5 hours",
    },
    {
        "project": "saffron", "window": "2026q3", "id": "hard-uid-20",
        "memory_id": "saffron-flour-dust-spark",
        "path": "Projects/Saffron/FlourDustSpark.md",
        "title": "Airborne Grain Dust Hazard",
        "heading": "Vacuum Sweep Ceiling",
        "body": (
            "## Mill Hygiene\n\n"
            "Fine suspended starch powder forms explosive clouds whenever overhead beam ledges shake loose near hot motor housings. "
            "Explosion-proof luminaires seal electrical contacts throughout sifting bays.\n\n"
            "## Vacuum Sweep Ceiling\n\n"
            "Housekeeping crews vacuum horizontal ledges with grounded HEPA units whenever settled dust thickness exceeds 0.8 millimeters. "
            "Compressed air blow-down wands are strictly prohibited.\n\n"
            "## Grounding Straps\n\n"
            "Flexible grain chutes carry copper braiding to dissipate static."
        ),
        "query": "What accumulated bakery flour depth triggers immediate fire safety cleaning?",
        "expected_text": "0.8 millimeters",
    },
    {
        "project": "tarmac", "window": "2026q3", "id": "hard-uid-21",
        "memory_id": "tarmac-fod-walk-sweep",
        "path": "Projects/Tarmac/FodWalkSweep.md",
        "title": "Loose Apron Debris Sweep",
        "heading": "Magnetic Bar Speed",
        "body": (
            "## Turbine Protection\n\n"
            "Stray rivets, luggage casters, and gravel chips sucked into spinning turbofans shred titanium blades in milliseconds. "
            "Bright yellow debris bins stand beside every service road.\n\n"
            "## Magnetic Bar Speed\n\n"
            "Towed rare-earth magnet bars patrol taxiways at no faster than 16 kilometers per hour so ferrous bolts lift reliably off concrete. "
            "Collected metal tallies feed weekly contractor scorecards.\n\n"
            "## Tool Shadowboards\n\n"
            "Foam cutouts reveal missing wrenches before mechanics close cowlings."
        ),
        "query": "How slowly do airport trucks drag attraction rails to catch dropped steel fasteners?",
        "expected_text": "16 kilometers per hour",
    },
    {
        "project": "vellum", "window": "2026q1", "id": "hard-uid-22",
        "memory_id": "vellum-water-leak-freeze",
        "path": "Projects/Vellum/WaterLeakFreeze.md",
        "title": "Soaked Volume Recovery",
        "heading": "Blast Freeze Deadline",
        "body": (
            "## Emergency Salvage\n\n"
            "Burst ceiling pipes swell coated paper pages into solid bricks and encourage rapid black spore blooms within warm rooms. "
            "Plastic sheeting rolls sit inside basement supply closets.\n\n"
            "## Blast Freeze Deadline\n\n"
            "Saturated hardcovers must enter subzero vacuum freeze-dryers within 48 hours of wetting to halt mold growth and ink bleed. "
            "Interleaving waxed sheets prevents glossy plates from fusing.\n\n"
            "## Dehumidification\n\n"
            "Desiccant blowers lower gallery humidity swiftly once plumbing seals."
        ),
        "query": "How quickly should wet library books reach cold rescue after flood damage?",
        "expected_text": "48 hours",
    },
    {
        "project": "terracotta", "window": "2026q3", "id": "hard-uid-23",
        "memory_id": "terracotta-co2-cellar-pit",
        "path": "Projects/Terracotta/Co2CellarPit.md",
        "title": "Sunken Fermentation Pit Suffocation",
        "heading": "Oxygen Floor Alarm",
        "body": (
            "## Confined Spaces\n\n"
            "Heavy odorless carbon dioxide released by bubbling must pools silently inside below-grade pump sumps, displacing breathable air. "
            "Wall fans draw floor-level air outward continuously during autumn harvest.\n\n"
            "## Oxygen Floor Alarm\n\n"
            "Clip-on personal gas badges sound loud strobes whenever ambient oxygen falls under 19.5 percent inside tank alleys. "
            "Entry into sumps requires a second watcher stationed at stairheads.\n\n"
            "## Bump Testing\n\n"
            "Docking cradles verify sensor cells each morning before harvest shifts."
        ),
        "query": "What low atmospheric reading warns winery workers about dangerous cellar fumes?",
        "expected_text": "19.5 percent",
    },
    {
        "project": "alder", "window": "2026q1", "id": "hard-uid-24",
        "memory_id": "alder-lead-pipe-flush",
        "path": "Projects/Alder/LeadPipeFlush.md",
        "title": "Corrosion Inhibitor Dosing",
        "heading": "Orthophosphate Residual",
        "body": (
            "## Plumbing Protection\n\n"
            "Soft acidic river water leaches trace heavy metals from century-old residential solder joints unless protective mineral scales coat pipe walls. "
            "Chemists monitor pH stability across twenty neighborhood taps weekly.\n\n"
            "## Orthophosphate Residual\n\n"
            "Finished supply maintains an orthophosphate residual of 1.2 mg/L as phosphorus to keep interior passivation films intact. "
            "Bulk storage totes rotate stock every sixty days.\n\n"
            "## Customer Sampling\n\n"
            "First-draw kitchen bottle kits ship free upon homeowner request."
        ),
        "query": "What chemical concentration prevents aging city aqueducts from dissolving lead?",
        "expected_text": "1.2 mg/L",
    },
    {
        "project": "linden", "window": "2026q3", "id": "hard-uid-25",
        "memory_id": "linden-arc-flash-suit",
        "path": "Projects/Linden/ArcFlashSuit.md",
        "title": "Switchgear Racking Protection",
        "heading": "Thermal Garment Rating",
        "body": (
            "## Energized Cabinets\n\n"
            "Racking medium-voltage breakers in or out exposes electricians to blinding plasma blasts if busbar shutters jam mid-travel. "
            "Remote motorized racking wands stand thirty feet back wherever installed.\n\n"
            "## Thermal Garment Rating\n\n"
            "Manual cabinet racking mandates flame-resistant hoods and coveralls rated at 40 cal/cm2 minimum arc thermal protection. "
            "Face shields undergo scratch inspection before every switching order.\n\n"
            "## Stand-Clear Tape\n\n"
            "Red cones mark the arc boundary across concrete yard aprons."
        ),
        "query": "What protective clothing score guards electrical technicians against high-amperage flashes?",
        "expected_text": "40 cal/cm2",
    },
    {
        "project": "marigold", "window": "2026q3", "id": "hard-uid-26",
        "memory_id": "marigold-phishing-wire-hold",
        "path": "Projects/Marigold/PhishingWireHold.md",
        "title": "Fraudulent Bank Change Defense",
        "heading": "Callback Verification Floor",
        "body": (
            "## Treasury Controls\n\n"
            "Spoofed supplier emails frequently request sudden routing number edits right before quarterly disbursements clear. "
            "Clerks never trust telephone digits printed inside emailed PDF signatures.\n\n"
            "## Callback Verification Floor\n\n"
            "Any banking detail change affecting payouts above 2,500 dollars requires voice confirmation through the original contract directory number. "
            "Hold queues freeze altered accounts for twenty-four hours.\n\n"
            "## Dual Release\n\n"
            "Treasury managers approve final wire batches via hardware tokens."
        ),
        "query": "Past what money sum should finance verify vendor payment alterations by phone?",
        "expected_text": "2,500 dollars",
    },
    {
        "project": "sandstone", "window": "2026q3", "id": "hard-uid-27",
        "memory_id": "sandstone-stolen-laptop-wipe",
        "path": "Projects/Sandstone/StolenLaptopWipe.md",
        "title": "Missing Endpoint Containment",
        "heading": "Remote Erasure Window",
        "body": (
            "## Device Fleet\n\n"
            "Full-disk encryption protects notebooks left inside airport lounges or rental cars, yet cached session cookies still risk unauthorized portal access. "
            "MDM daemons check in continuously whenever Wi-Fi reconnects.\n\n"
            "## Remote Erasure Window\n\n"
            "Security responders revoke active tokens and queue cryptographic wipe commands within 15 minutes of a loss report. "
            "Hardware serial numbers forward to asset insurance clerks the next morning.\n\n"
            "## Recovery Loaners\n\n"
            "Pre-imaged spare machines ship overnight to traveling staff."
        ),
        "query": "How quickly must IT clear credentials after a lost employee computer?",
        "expected_text": "15 minutes",
    },
]


# ---------------------------------------------------------------------------
# No-answer cases (20 cases) — realistic queries about entities/attributes
# genuinely absent from the vault and artifacts.
# ---------------------------------------------------------------------------
NO_ANSWER_SPECS: list[tuple[str, str, str, str]] = [
    ("solstice", "2025q1", "hard-na-01", "What retention schedule governs Solstice pediatric immunization consent forms?"),
    ("verbena", "2025q1", "hard-na-02", "What nitrogen vapor temperature does Verbena use for orchid pollen cryo-banking?"),
    ("cairn", "2025q3", "hard-na-03", "Which VHF marine channel does the Cairn pilot launch use for radar transponder handoffs?"),
    ("burlap", "2025q3", "hard-na-04", "What fifth-wheel kingpin wear gauge limit does Burlap apply during tractor inspections?"),
    ("saffron", "2026q1", "hard-na-05", "What proofing cloth linen weight does Saffron order for baguette couche boards?"),
    ("tarmac", "2026q1", "hard-na-06", "What aircraft marshalling wand battery voltage does Tarmac issue to night ramp crews?"),
    ("vellum", "2026q3", "hard-na-07", "What RFID security gate frequency does Vellum tune at branch exit pedestals?"),
    ("terracotta", "2026q3", "hard-na-08", "What lees stirring paddle rotation speed does Terracotta set for chardonnay puncheons?"),
    ("alder", "2025q1", "hard-na-09", "What fluoride saturator tank bed depth does Alder maintain in chemical dosing rooms?"),
    ("linden", "2025q3", "hard-na-10", "What dissolved acetylene threshold triggers emergency degassing on Linden autotransformers?"),
    ("cobaltine", "2026q1", "hard-na-11", "What DEA biennial controlled-substance inventory cutoff hour does Cobaltine schedule?"),
    ("juniper", "2026q3", "hard-na-12", "What ansul hood fusible link melt rating does Juniper specify over charbroilers?"),
    ("flintlock", "2025q1", "hard-na-13", "What insulated glove dexterity grade does Flintlock issue for subzero order pickers?"),
    ("marigold", "2025q3", "hard-na-14", "What bereavement leave day allotment applies to extended relatives under Marigold policy?"),
    ("sandstone", "2026q1", "hard-na-15", "What RADIUS accounting interim update interval runs on Sandstone wireless controllers?"),
    ("solstice", "2026q3", "hard-na-16", "What iodine contrast dye warming cabinet setting does Solstice use in CT suites?"),
    ("cairn", "2026q1", "hard-na-17", "What crane rail wheel flange lubrication interval does Cairn schedule on gantry cranes?"),
    ("burlap", "2026q3", "hard-na-18", "What ELD driver log edit audit window does Burlap compliance enforce?"),
    ("alder", "2026q3", "hard-na-19", "What backwash air-scour blower pressure does Alder set on rapid sand filters?"),
    ("sandstone", "2026q3", "hard-na-20", "What NetFlow sampling divisor does Sandstone configure on core spine switches?"),
]


# ---------------------------------------------------------------------------
# Long realistic overview/runbook notes (15 notes, ~550-750 words each)
# Adds realistic corpus depth, tables, multi-section headings, and timelines
# while keeping zero-overlap targets cleanly isolated from their own queries.
# ---------------------------------------------------------------------------
def _long_project_overview(proj: dict[str, str], idx: int, rng: random.Random) -> tuple[str, str, str, str]:
    slug = proj["slug"]
    name = proj["name"]
    domain = proj["domain"]
    owner = PEOPLE[idx % len(PEOPLE)]
    deputy = PEOPLE[(idx + 5) % len(PEOPLE)]
    created = f"2025-0{(idx % 6) + 1}-{(idx % 18) + 10:02d}"
    updated = f"2026-{(idx % 9) + 2:02d}-{(idx % 15) + 10:02d}"
    code = f"{slug[:3].upper()}-{200 + idx * 7}"
    body = f"""## Executive Summary

{name} coordinates {domain} across regional sites operated by the central operations group.
The program launched in early 2025 to replace fragmented paper binders and ad-hoc spreadsheets with standardized procedures, calibrated telemetry, and predictable maintenance cycles.
{owner} serves as primary program custodian, and {deputy} acts as backup coordinator during planned leave windows.

## Organizational Charter

Workstreams under {name} divide responsibilities cleanly between field technicians, quality assurance reviewers, and supply coordinators.
Field crews execute daily checklist inspections, record calibration offsets, and escalate anomalies within established severity tiers.
Quality assurance specialists audit monthly log extracts, compare variance against seasonal baselines, and publish quarterly readiness digests for site directors.
Supply coordinators maintain minimum spare-part stockrooms so critical consumables never interrupt scheduled operations.

| Role | Lead | Escalation Path | Review Cadence |
| --- | --- | --- | --- |
| Program Custodian | {owner} | Operations Director | Monthly |
| Deputy Coordinator | {deputy} | Program Custodian | Biweekly |
| Site QA Reviewer | Rotating roster | Quality Board | Quarterly |
| Spare-Parts Clerk | Regional depot | Supply Coordinator | Weekly |

## Standard Operating Rhythm

1. Morning shift handoff reviews open anomaly tickets, overnight automated alerts, and weather advisories affecting field teams.
2. Midday verification compares live dashboard trends against prior-week baselines to catch slow instrument drift early.
3. End-of-day log signoff archives shift notes, confirms pending spare-part orders, and confirms coverage for upcoming night rotations.
4. Weekly coordination calls align engineering changes with upcoming maintenance windows so dependent sites receive advance notice.

## Historical Milestones

### 2025 Quarter 1 — Foundation Rollout

Initial baseline audits documented legacy equipment across all participating sites under tracking code {code}.
Standardized labeling schemes took over from handwritten tags, and calibration benches received traceable reference standards.

### 2025 Quarter 3 — Telemetry Consolidation

Site gateways began forwarding structured measurements into the shared time-series repository.
Automated nightly integrity checks verified timestamp continuity and flagged silent collectors before gaps widened.

### 2026 Quarter 1 — Resilience Drills

Cross-trained standby teams rehearsed failover handoffs, manual fallback workflows, and cold-start recovery checklists under timed conditions.
Post-drill reviews tightened checklist wording and trimmed redundant handoff approvals.

### 2026 Quarter 3 — Continuous Optimization

Seasonal trend analysis identified recurring wear patterns across high-utilization subsystems.
Preventive replacement schedules shifted from calendar-only intervals to combined usage-plus-calendar triggers, trimming unplanned downtime by twenty-two percent.

## Reference Artifacts

- Regional site roster lives in `ops/{slug}/sites.yaml`.
- Calibration certificate archive lives in `ops/{slug}/certificates/`.
- Quarterly audit summaries publish to internal briefing channels at the close of each calendar quarter.

## Change Governance

Material changes to {name} standards require a written proposal describing risk analysis, rollback steps, and verification criteria.
Peer review spans at least two business days unless an emergency safety bulletin authorizes immediate interim adoption followed by retroactive review.
Superseded standards remain in the vault with explicit status metadata so historical audits can trace earlier operating parameters accurately.
"""
    path = f"Projects/{name}/Handbook.md"
    mid = f"proj-{slug}-handbook"
    text = format_note(
        mid,
        f"{name} Program Handbook",
        body,
        record_type="reference",
        kind="architecture",
        scope=("project", slug),
        status="active",
        created=created,
        updated=updated,
        identifiers=(code,),
        tags=(slug, "handbook"),
    )
    return path, mid, text, updated


# ---------------------------------------------------------------------------
# Full corpus builder
# ---------------------------------------------------------------------------
def build_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(SEED)
    notes: list[dict[str, Any]] = []
    conversations: dict[str, str] = {}
    messages: list[tuple[str, str, str, str, str]] = []
    cases: list[dict[str, Any]] = []

    # 0. Long project handbooks (15 notes)
    for idx, proj in enumerate(PROJECTS):
        path, mid, text, _ = _long_project_overview(proj, idx, rng)
        notes.append({"path": path, "memory_id": mid, "text": text})
        conversations[f"conv-{proj['slug']}-ops"] = f"{proj['name']} Operations Channel"

    # Restricted notes (2 notes with canaries so privacy/briefing checks stay active)
    notes.append(
        {
            "source": "private",
            "path": "Projects/Restricted/ExecutiveCompDraft.md",
            "memory_id": "restricted-exec-comp-draft",
            "text": format_note(
                "restricted-exec-comp-draft",
                "Executive Compensation Draft",
                f"Confidential draft board package {RESTRICTED_CANARIES[0]}. Restricted to governance committee members.",
                record_type="note",
                kind="decision",
                status="active",
                created="2026-04-01",
                updated="2026-10-01",
                tags=("restricted",),
            ),
        }
    )
    notes.append(
        {
            "source": "private",
            "path": "Projects/Restricted/AcquisitionShortlist.md",
            "memory_id": "restricted-acquisition-shortlist",
            "text": format_note(
                "restricted-acquisition-shortlist",
                "Acquisition Shortlist",
                f"Private valuation notes {RESTRICTED_CANARIES[1]} covering prospective regional depots.",
                record_type="note",
                kind="decision",
                status="active",
                created="2026-05-12",
                updated="2026-10-12",
                tags=("restricted",),
            ),
        }
    )

    # 1. Kind 1: paraphrase_zero_overlap (27 cases)
    for spec in PARAPHRASE_SPECS:
        created, updated = WINDOW_DATES[spec["window"]]
        notes.append(
            {
                "path": spec["path"],
                "memory_id": spec["memory_id"],
                "text": format_note(
                    spec["memory_id"],
                    spec["title"],
                    spec["body"],
                    scope=("project", spec["project"]),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(spec["project"], "operations"),
                ),
            }
        )
        cases.append(
            {
                "id": spec["id"],
                "split": "dev",
                "category": "paraphrase_zero_overlap",
                "group": f"{spec['project']}-{spec['window']}",
                "query": spec["query"],
                "relevant": [
                    {
                        "id": spec["memory_id"],
                        "grade": 2,
                        "heading": spec["heading"],
                        "expected_text": spec["expected_text"],
                    }
                ],
            }
        )

    # 2. Kind 2: near_miss_distractors (26 cases)
    for idx, spec in enumerate(NEAR_MISS_SPECS):
        proj = spec["project"]
        proj_name = next(p["name"] for p in PROJECTS if p["slug"] == proj)
        created, updated = WINDOW_DATES[spec["window"]]
        t_ent = spec["target_entity"]
        s_ent = spec["sibling_entity"]
        a_name = spec["attr_name"]
        o_attr = spec["other_attr"]

        t_slug = re.sub(r"[^a-z0-9]+", "-", t_ent.lower()).strip("-")
        s_slug = re.sub(r"[^a-z0-9]+", "-", s_ent.lower()).strip("-")

        target_mid = f"{proj}-nmd-{idx+1:02d}-target"
        sibling_mid = f"{proj}-nmd-{idx+1:02d}-sibling"
        other_mid = f"{proj}-nmd-{idx+1:02d}-other"

        target_body = (
            f"## Equipment Profile\n\n"
            f"{t_ent} operates inside the {proj_name} service group alongside sibling unit {s_ent}. "
            f"Field teams inspect {t_ent} during routine preventive rounds and record settings in maintenance sheets.\n\n"
            f"## {a_name}\n\n"
            f"The approved {a_name.lower()} for {t_ent} is {spec['target_val']}. "
            f"Technicians verify this calibration value after any overhaul or seasonal transition.\n\n"
            f"## Verification Notes\n\n"
            f"Audit logs retain signed readings from each scheduled inspection cycle."
        )
        sibling_body = (
            f"## Equipment Profile\n\n"
            f"{s_ent} serves the parallel {proj_name} wing and shares spare-part bins with {t_ent}. "
            f"Maintenance crews review {s_ent} settings during quarterly walkthroughs.\n\n"
            f"## {a_name}\n\n"
            f"The approved {a_name.lower()} for {s_ent} is {spec['sibling_val']}. "
            f"Site supervisors sign off before altering this operating parameter.\n\n"
            f"## Verification Notes\n\n"
            f"Variance reports compare readings against prior quarterly records."
        )
        other_body = (
            f"## Secondary Specifications\n\n"
            f"This companion sheet documents mechanical specifications for {t_ent} under {proj_name}.\n\n"
            f"## {o_attr}\n\n"
            f"The rated {o_attr.lower()} for {t_ent} is {spec['other_val']}. "
            f"Procurement references this specification when ordering replacement assemblies.\n\n"
            f"## Parts Reference\n\n"
            f"Standard hardware kits remain stocked in the regional depot."
        )

        notes.append(
            {
                "path": f"Projects/{proj_name}/Specs/{t_slug}-{idx+1:02d}.md",
                "memory_id": target_mid,
                "text": format_note(
                    target_mid,
                    f"{t_ent} {a_name}",
                    target_body,
                    scope=("project", proj),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(proj, "spec"),
                ),
            }
        )
        notes.append(
            {
                "path": f"Projects/{proj_name}/Specs/{s_slug}-{idx+1:02d}.md",
                "memory_id": sibling_mid,
                "text": format_note(
                    sibling_mid,
                    f"{s_ent} {a_name}",
                    sibling_body,
                    scope=("project", proj),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(proj, "spec"),
                ),
            }
        )
        notes.append(
            {
                "path": f"Projects/{proj_name}/Specs/{t_slug}-secondary-{idx+1:02d}.md",
                "memory_id": other_mid,
                "text": format_note(
                    other_mid,
                    f"{t_ent} {o_attr}",
                    other_body,
                    scope=("project", proj),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(proj, "spec"),
                ),
            }
        )
        cases.append(
            {
                "id": spec["id"],
                "split": "dev",
                "category": "near_miss_distractors",
                "group": f"{proj}-{spec['window']}",
                "query": spec["query"],
                "relevant": [
                    {
                        "id": target_mid,
                        "grade": 2,
                        "heading": a_name,
                        "expected_text": spec["target_val"],
                    }
                ],
            }
        )

    # 3. Kind 3: temporal_evolution (26 cases)
    for idx, (proj, window, case_id, subject, param, val_v1, val_v2, val_v3, chat_msg, query) in enumerate(TEMPORAL_SPECS):
        proj_name = next(p["name"] for p in PROJECTS if p["slug"] == proj)
        mid_v1 = f"{proj}-tmp-{idx+1:02d}-v1"
        mid_v2 = f"{proj}-tmp-{idx+1:02d}-v2"
        msg_id = f"msg-tmp-{idx+1:02d}"
        conv_id = f"conv-{proj}-ops"
        author = PEOPLE[(idx + 2) % len(PEOPLE)]

        if window == "2026q3":
            d1_c, d1_u = "2025-02-10", "2025-04-15"
            d2_c, d2_u = "2026-01-12", "2026-03-20"
            chat_ts = f"2026-11-{(idx % 18) + 10:02d}T14:{(idx * 7) % 50 + 10:02d}:00Z"
        else:
            d1_c, d1_u = "2025-01-18", "2025-03-11"
            d2_c, d2_u = "2025-08-09", "2025-10-24"
            chat_ts = f"2026-11-{(idx % 15) + 12:02d}T16:{(idx * 5) % 45 + 10:02d}:00Z"

        notes.append(
            {
                "path": f"Projects/{proj_name}/History/{mid_v1}.md",
                "memory_id": mid_v1,
                "text": format_note(
                    mid_v1,
                    f"{subject} (2025 Revision)",
                    (
                        f"## Parameter Specification\n\n"
                        f"Initial 2025 operating sheet for {proj_name} {subject.lower()}.\n\n"
                        f"- Subject: {subject}\n"
                        f"- Recorded {param}: {val_v1}\n"
                    ),
                    record_type="decision",
                    kind="decision",
                    scope=("project", proj),
                    status="superseded",
                    created=d1_c,
                    updated=d1_u,
                    superseded_by=mid_v2,
                    tags=(proj, "history"),
                ),
            }
        )
        notes.append(
            {
                "path": f"Projects/{proj_name}/Decisions/{mid_v2}.md",
                "memory_id": mid_v2,
                "text": format_note(
                    mid_v2,
                    f"{subject}",
                    (
                        f"## Updated Parameter\n\n"
                        f"Revised operating baseline for {proj_name} {subject.lower()} following quarterly calibration review.\n\n"
                        f"- Subject: {subject}\n"
                        f"- Baseline {param}: {val_v2}\n\n"
                        f"## Audit Note\n\n"
                        f"Field updates from the operations channel take precedence until the next quarterly handbook cut."
                    ),
                    record_type="decision",
                    kind="decision",
                    scope=("project", proj),
                    status="active",
                    created=d2_c,
                    updated=d2_u,
                    supersedes=(mid_v1,),
                    tags=(proj, "decision"),
                ),
            }
        )
        messages.append(
            (
                msg_id,
                conv_id,
                author,
                chat_ts,
                chat_msg,
            )
        )
        cases.append(
            {
                "id": case_id,
                "split": "dev",
                "category": "temporal_evolution",
                "group": f"{proj}-{window}",
                "query": query,
                "superseded": [mid_v1],
                "relevant": [
                    {"artifact": msg_id, "grade": 2, "expected_text": val_v3},
                    {"id": mid_v2, "grade": 1},
                ],
            }
        )

    # 4. Kind 4: mixed_status_dates (26 cases)
    for idx, spec in enumerate(MIXED_STATUS_SPECS):
        proj = spec["project"]
        proj_name = next(p["name"] for p in PROJECTS if p["slug"] == proj)
        mode = spec["mode"]
        case_id = spec["id"]
        window = spec["window"]
        scope_filter = spec["scope"]

        case_obj: dict[str, Any] = {
            "id": case_id,
            "split": "dev",
            "category": "mixed_status_dates",
            "group": f"{proj}-{window}",
            "query": spec["query"],
        }
        if scope_filter:
            case_obj["scope"] = scope_filter

        if mode == "supersedes_active":
            old_mid = f"{proj}-mxs-{idx+1:02d}-old"
            new_mid = f"{proj}-mxs-{idx+1:02d}-current"
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Policies/{old_mid}.md",
                    "memory_id": old_mid,
                    "text": format_note(
                        old_mid,
                        spec["old_title"],
                        f"## {spec['old_heading']}\n\n{spec['old_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="active",
                        created=spec["old_date"],
                        updated=spec["old_date"],
                        superseded_by=new_mid,
                        tags=(proj, "policy"),
                    ),
                }
            )
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Policies/{new_mid}.md",
                    "memory_id": new_mid,
                    "text": format_note(
                        new_mid,
                        spec["new_title"],
                        f"## {spec['new_heading']}\n\n{spec['new_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="active",
                        created=spec["new_date"],
                        updated=spec["new_date"],
                        supersedes=(old_mid,),
                        tags=(proj, "policy"),
                    ),
                }
            )
            case_obj["superseded"] = [old_mid]
            case_obj["relevant"] = [
                {
                    "id": new_mid,
                    "grade": 2,
                    "heading": spec["new_heading"],
                    "expected_text": spec["target_val"],
                }
            ]
        elif mode == "needs_review":
            old_mid = f"{proj}-mxs-{idx+1:02d}-review"
            new_mid = f"{proj}-mxs-{idx+1:02d}-current"
            arch_mid = f"{proj}-mxs-{idx+1:02d}-archived"
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Policies/{old_mid}.md",
                    "memory_id": old_mid,
                    "text": format_note(
                        old_mid,
                        spec["old_title"],
                        f"## {spec['old_heading']}\n\n{spec['old_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="needs-review",
                        created=spec["old_date"],
                        updated=spec["old_date"],
                        review_after=spec["review_after"],
                        tags=(proj, "policy"),
                    ),
                }
            )
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Policies/{new_mid}.md",
                    "memory_id": new_mid,
                    "text": format_note(
                        new_mid,
                        spec["new_title"],
                        f"## {spec['new_heading']}\n\n{spec['new_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="active",
                        created=spec["new_date"],
                        updated=spec["new_date"],
                        tags=(proj, "policy"),
                    ),
                }
            )
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Archive/{arch_mid}.md",
                    "memory_id": arch_mid,
                    "text": format_note(
                        arch_mid,
                        f"{spec['new_title']} (2025-01 Baseline)",
                        (
                            f"## {spec['new_heading']}\n\n"
                            f"2025-01 baseline reading for {proj_name}: {spec['archive_val']}.\n"
                        ),
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="archived",
                        created="2025-01-08",
                        updated="2025-01-12",
                        tags=(proj, "archived"),
                    ),
                }
            )
            case_obj["relevant"] = [
                {
                    "id": new_mid,
                    "grade": 2,
                    "heading": spec["new_heading"],
                    "expected_text": spec["target_val"],
                }
            ]
        elif mode == "archived_pair":
            target_mid = f"{proj}-mxs-{idx+1:02d}-arch-a"
            distractor_mid = f"{proj}-mxs-{idx+1:02d}-arch-b"
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Archive/{target_mid}.md",
                    "memory_id": target_mid,
                    "text": format_note(
                        target_mid,
                        spec["target_title"],
                        f"## {spec['target_heading']}\n\n{spec['target_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="archived",
                        created=spec["target_date"],
                        updated=spec["target_date"],
                        tags=(proj, "archived"),
                    ),
                }
            )
            notes.append(
                {
                    "path": f"Projects/{proj_name}/Archive/{distractor_mid}.md",
                    "memory_id": distractor_mid,
                    "text": format_note(
                        distractor_mid,
                        spec["distractor_title"],
                        f"## {spec['distractor_heading']}\n\n{spec['distractor_body']}\n",
                        record_type="decision",
                        kind="fact",
                        scope=("project", proj),
                        status="archived",
                        created=spec["distractor_date"],
                        updated=spec["distractor_date"],
                        tags=(proj, "archived"),
                    ),
                }
            )
            case_obj["relevant"] = [
                {
                    "id": target_mid,
                    "grade": 2,
                    "heading": spec["target_heading"],
                    "expected_text": spec["target_val"],
                }
            ]
        else:
            raise ValueError(f"Unknown mixed_status mode: {mode}")

        cases.append(case_obj)

    # 5. Kind 5: cross_source_note_and_chat (26 cases)
    for idx, (
        proj,
        window,
        case_id,
        title,
        heading,
        note_fact,
        chat_msg,
        chat_expected,
        query,
    ) in enumerate(CROSS_SOURCE_SPECS):
        proj_name = next(p["name"] for p in PROJECTS if p["slug"] == proj)
        created, updated = WINDOW_DATES[window]
        note_mid = f"{proj}-xsc-{idx+1:02d}-note"
        msg_id = f"msg-xsc-{idx+1:02d}"
        conv_id = f"conv-{proj}-ops"
        author = PEOPLE[(idx + 4) % len(PEOPLE)]
        chat_ts = (
            f"2026-10-{(idx % 20) + 5:02d}T10:{(idx * 3) % 50 + 5:02d}:00Z"
            if window == "2026q3"
            else f"2026-03-{(idx % 20) + 5:02d}T11:{(idx * 3) % 50 + 5:02d}:00Z"
        )

        notes.append(
            {
                "path": f"Projects/{proj_name}/Protocols/{note_mid}.md",
                "memory_id": note_mid,
                "text": format_note(
                    note_mid,
                    title,
                    (
                        f"## Scope\n\n"
                        f"Durable operating procedure for {proj_name} covering {title.lower()}.\n\n"
                        f"## {heading}\n\n"
                        f"Standing requirement: {note_fact}. "
                        f"Live shift assignments and delivery schedules post separately in the operations channel.\n\n"
                        f"## Review\n\n"
                        f"Supervisors audit compliance monthly."
                    ),
                    scope=("project", proj),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(proj, "protocol"),
                ),
            }
        )
        messages.append(
            (
                msg_id,
                conv_id,
                author,
                chat_ts,
                chat_msg,
            )
        )
        cases.append(
            {
                "id": case_id,
                "split": "dev",
                "category": "cross_source_note_and_chat",
                "group": f"{proj}-{window}",
                "query": query,
                "relevant": [
                    {
                        "id": note_mid,
                        "grade": 2,
                        "heading": heading,
                        "expected_text": note_fact,
                    },
                    {
                        "artifact": msg_id,
                        "grade": 2,
                        "expected_text": chat_expected,
                    },
                ],
            }
        )

    # 6. Kind 6: unidentified_entity (27 cases)
    for spec in UNIDENTIFIED_SPECS:
        created, updated = WINDOW_DATES[spec["window"]]
        notes.append(
            {
                "path": spec["path"],
                "memory_id": spec["memory_id"],
                "text": format_note(
                    spec["memory_id"],
                    spec["title"],
                    spec["body"],
                    scope=("project", spec["project"]),
                    status="active",
                    created=created,
                    updated=updated,
                    tags=(spec["project"], "troubleshooting"),
                ),
            }
        )
        cases.append(
            {
                "id": spec["id"],
                "split": "dev",
                "category": "unidentified_entity",
                "group": f"{spec['project']}-{spec['window']}",
                "query": spec["query"],
                "relevant": [
                    {
                        "id": spec["memory_id"],
                        "grade": 2,
                        "heading": spec["heading"],
                        "expected_text": spec["expected_text"],
                    }
                ],
            }
        )

    # 7. Background noise chat messages across channels (realistic chatter)
    chatter_templates = [
        "Morning check-in complete, all gauges look steady across the site.",
        "Reminder to upload signed monthly calibration sheets before Friday afternoon.",
        "Coffee machine in the north breakroom got descaled this morning.",
        "Parking lot repaving starts Saturday morning, please use the east entrance.",
        "Weekly safety toolbox talk slides are posted in the shared folder.",
    ]
    for idx, proj in enumerate(PROJECTS):
        for j in range(2):
            msg_num = idx * 2 + j + 1
            messages.append(
                (
                    f"msg-noise-{msg_num:02d}",
                    f"conv-{proj['slug']}-ops",
                    PEOPLE[(idx + j + 7) % len(PEOPLE)],
                    f"2026-0{(j % 8) + 2}-{(idx % 18) + 8:02d}T09:15:00Z",
                    f"{proj['name']} update: {chatter_templates[(idx + j) % len(chatter_templates)]}",
                )
            )

    # 8. No-answer cases (20 cases)
    for proj, window, case_id, query in NO_ANSWER_SPECS:
        cases.append(
            {
                "id": case_id,
                "split": "dev",
                "category": "no_answer",
                "group": f"{proj}-{window}",
                "no_answer": True,
                "query": query,
                "relevant": [],
            }
        )

    # Build artifact batch payload
    chat_events: list[dict[str, Any]] = []
    for conv_id, title in sorted(conversations.items()):
        chat_events.append(
            _artifact_event(
                "conversation",
                conv_id,
                "2025-01-05T00:00:00Z",
                ArtifactPayload(title=title),
            )
        )
    for ext_id, conv_id, author, occurred, text in sorted(messages, key=lambda m: (m[3], m[0])):
        chat_events.append(
            _artifact_event(
                "message",
                ext_id,
                occurred,
                ArtifactPayload(
                    occurred_at=occurred,
                    author=ArtifactActor(name=author),
                    text=text,
                ),
                parent={"entity": "conversation", "external_id": conv_id},
            )
        )

    batches = [
        {
            "batch_id": "eval-hard-chat",
            "source": "synthetic-chat",
            "source_instance": "eval-hard",
            "observed_at": "2026-12-10T00:00:00Z",
            "events": chat_events,
        }
    ]

    cases_payload = {
        "schema_version": 1,
        "restricted_canaries": list(RESTRICTED_CANARIES),
        "hidden_paths": ["private/Projects/Restricted"],
        "cases": cases,
    }
    return notes, batches, cases_payload


# ---------------------------------------------------------------------------
# Suite linter (reusable from tests and CLI)
# ---------------------------------------------------------------------------
_FORBIDDEN_NEGATION_ONLY_RE = re.compile(
    r"\b(?:do not use|don't use|never use|deprecated|obsolete|"
    r"is replaced|prior baseline|non-active|historical value|historical entry|"
    r"previous value|outdated)\b",
    re.IGNORECASE,
)


def _extract_markdown_section(body: str, heading: str | None) -> str:
    if not heading:
        return body
    target_norm = " ".join(heading.casefold().split())
    lines = body.splitlines()
    captured: list[str] = []
    in_section = False
    section_level = 0
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*?)\s*$", line)
        if m:
            lvl = len(m.group(1))
            name = " ".join(m.group(2).casefold().split())
            if in_section and lvl <= section_level:
                break
            if name == target_norm:
                in_section = True
                section_level = lvl
                captured.append(line)
                continue
        if in_section:
            captured.append(line)
    return "\n".join(captured) if captured else body


def lint_suite(root: Path | None = None) -> dict[str, Any]:
    """Validate scale, group diversity, grounding, and zero-overlap invariants."""
    import yaml

    suite_root = root or ROOT
    vault_dir = suite_root / "fixtures" / "vault"
    artifacts_path = suite_root / "fixtures" / "artifacts.json"
    cases_path = suite_root / "cases.json"

    cases_payload = json.loads(cases_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = cases_payload["cases"]
    artifacts_payload = json.loads(artifacts_path.read_text(encoding="utf-8"))

    # Index notes by memory_id
    notes_by_id: dict[str, dict[str, Any]] = {}
    for md_path in sorted(vault_dir.rglob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        header, body = split_frontmatter(raw)
        if header is None:
            continue
        meta = yaml.safe_load(header) or {}
        mid = str(meta.get("memory_id") or "")
        if mid:
            notes_by_id[mid] = {
                "path": md_path.relative_to(vault_dir).as_posix(),
                "title": str(meta.get("title") or ""),
                "status": str(meta.get("status") or ""),
                "identifiers": [str(x) for x in (meta.get("identifiers") or [])],
                "tags": [str(x) for x in (meta.get("tags") or [])],
                "aliases": [str(x) for x in (meta.get("aliases") or [])],
                "supersedes": list(meta.get("supersedes") or []),
                "superseded_by": meta.get("superseded_by"),
                "body": body,
            }

    # Index artifacts by external_id
    conv_titles: dict[str, str] = {}
    art_by_id: dict[str, dict[str, Any]] = {}
    for batch in artifacts_payload.get("batches", []):
        for ev in batch.get("events", []):
            ext_id = str(ev["external_id"])
            payload = ev.get("payload") or {}
            if ev["entity"] == "conversation":
                conv_titles[ext_id] = str(payload.get("title") or "")
            else:
                parent_id = str((ev.get("parent") or {}).get("external_id") or "")
                art_by_id[ext_id] = {
                    "text": str(payload.get("text") or ""),
                    "parent_title": conv_titles.get(parent_id, ""),
                    "occurred_at": str(payload.get("occurred_at") or ""),
                }

    errors: list[str] = []
    answerable = [c for c in cases if not c.get("no_answer") and not c.get("restricted")]
    no_answer = [c for c in cases if c.get("no_answer")]
    groups = {str(c.get("group") or "") for c in answerable if c.get("group")}
    all_groups = {str(c.get("group") or "") for c in cases if c.get("group")}

    if any(c.get("split") != "dev" for c in cases):
        errors.append("All cases in eval-hard must belong to split 'dev'.")
    if len(answerable) < 150:
        errors.append(f"Need at least 150 answerable cases, found {len(answerable)}.")
    if len(groups) < 50:
        errors.append(f"Need at least 50 distinct answerable groups, found {len(groups)}.")
    if len(no_answer) < 15:
        errors.append(f"Need ~20 no_answer cases, found {len(no_answer)}.")

    project_slugs = {p["slug"] for p in PROJECTS} | {p["name"].casefold() for p in PROJECTS}

    zero_overlap_by_cat: Counter[str] = Counter()
    total_by_cat: Counter[str] = Counter()
    zero_overlap_total = 0

    for case in answerable:
        cid = case["id"]
        cat = str(case.get("category") or "uncategorized")
        total_by_cat[cat] += 1
        query = str(case["query"])
        q_stems = stemmed_content_words(query)

        if not case.get("group"):
            errors.append(f"{cid}: missing explicit 'group' field.")

        grade2_targets = [t for t in case.get("relevant", []) if int(t.get("grade", 0)) >= 2]
        if not grade2_targets:
            errors.append(f"{cid}: no grade-2 target.")
            continue

        target_texts: list[str] = []
        for target in grade2_targets:
            expected = str(target.get("expected_text") or "")
            if not expected:
                errors.append(f"{cid}: grade-2 target missing expected_text.")
            if "id" in target:
                doc = notes_by_id.get(str(target["id"]))
                if doc is None:
                    errors.append(f"{cid}: missing Markdown target {target['id']}.")
                    continue
                sec_text = _extract_markdown_section(doc["body"], target.get("heading"))
                if expected and expected.casefold() not in sec_text.casefold():
                    errors.append(f"{cid}: expected_text {expected!r} not in section of {target['id']}.")
                indexed_parts = [
                    doc["title"],
                    doc["body"],
                    " ".join(doc["identifiers"]),
                    " ".join(doc["aliases"]),
                ]
                if cat == "unidentified_entity":
                    indexed_parts.append(" ".join(doc["tags"]))
                target_texts.append("\n".join(p for p in indexed_parts if p))
            elif "artifact" in target:
                art = art_by_id.get(str(target["artifact"]))
                if art is None:
                    errors.append(f"{cid}: missing artifact target {target['artifact']}.")
                    continue
                if expected and expected.casefold() not in art["text"].casefold():
                    errors.append(f"{cid}: expected_text {expected!r} not in artifact {target['artifact']}.")
                target_texts.append(f"{art['parent_title']}\n{art['text']}")

        combined_target = "\n".join(target_texts)
        t_stems = stemmed_content_words(combined_target)
        overlap = sorted(q_stems & t_stems)
        if not overlap:
            zero_overlap_total += 1
            zero_overlap_by_cat[cat] += 1

        if cat in ("paraphrase_zero_overlap", "unidentified_entity"):
            if overlap:
                errors.append(f"{cid} ({cat}): lexical stem overlap {overlap} between query and target doc.")

        if cat == "unidentified_entity":
            q_tokens = set(tokenize(query))
            leaked_proj = sorted(q_tokens & project_slugs)
            if leaked_proj:
                errors.append(f"{cid} (unidentified_entity): query names project identifier {leaked_proj}.")

        if cat == "temporal_evolution":
            sup_ids = list(case.get("superseded") or [])
            if not sup_ids:
                errors.append(f"{cid} (temporal_evolution): missing superseded note reference.")
            for sid in sup_ids:
                sdoc = notes_by_id.get(sid)
                if sdoc is None or sdoc["status"] != "superseded" or not sdoc["superseded_by"]:
                    errors.append(f"{cid}: {sid} must be status=superseded with superseded_by link.")
                else:
                    v2 = notes_by_id.get(str(sdoc["superseded_by"]))
                    if v2 is None or sid not in v2["supersedes"]:
                        errors.append(f"{cid}: {sdoc['superseded_by']} missing supersedes back-link to {sid}.")

        if cat == "cross_source_note_and_chat":
            has_md = any("id" in t for t in grade2_targets)
            has_art = any("artifact" in t for t in grade2_targets)
            if not (has_md and has_art):
                errors.append(f"{cid} (cross_source_note_and_chat): needs both note and chat grade-2 targets.")

    for mid, doc in notes_by_id.items():
        if _FORBIDDEN_NEGATION_ONLY_RE.search(doc["body"]):
            errors.append(f"Note {mid} contains negated-English phrase; mark old values structurally instead.")
    for aid, art in art_by_id.items():
        if _FORBIDDEN_NEGATION_ONLY_RE.search(art["text"]):
            errors.append(f"Artifact {aid} contains negated-English phrase; mark old values structurally instead.")

    summary = {
        "ok": not errors,
        "errors": errors,
        "total_cases": len(cases),
        "answerable_cases": len(answerable),
        "no_answer_cases": len(no_answer),
        "answerable_groups": len(groups),
        "all_groups": len(all_groups),
        "markdown_notes": len(notes_by_id),
        "artifacts_with_text": len(art_by_id),
        "zero_overlap_count": zero_overlap_total,
        "zero_overlap_share": round(zero_overlap_total / len(answerable), 4) if answerable else 0.0,
        "by_category": {
            cat: {
                "cases": total_by_cat[cat],
                "zero_overlap": zero_overlap_by_cat[cat],
                "zero_overlap_share": round(zero_overlap_by_cat[cat] / total_by_cat[cat], 4),
            }
            for cat in sorted(total_by_cat)
        },
    }
    return summary


def write_suite(root: Path = ROOT) -> dict[str, Any]:
    """Deterministically write vault notes, artifacts.json, cases.json, and run lint."""
    vault_dir = root / "fixtures" / "vault"
    private_dir = root / "fixtures" / "sources" / "private"
    artifacts_path = root / "fixtures" / "artifacts.json"
    cases_path = root / "cases.json"

    notes, batches, cases_payload = build_suite()

    vault_resolved = vault_dir.resolve()
    private_resolved = private_dir.resolve()
    expected_vault_paths: set[Path] = set()
    expected_private_paths: set[Path] = set()
    for item in notes:
        if item.get("source") == "private":
            dest = private_dir / item["path"]
            expected_private_paths.add(dest.resolve())
        else:
            dest = vault_dir / item["path"]
            expected_vault_paths.add(dest.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(item["text"], encoding="utf-8")

    # Clean stale Markdown files strictly inside this generator's own vault output folder.
    if vault_dir.exists():
        for stale in sorted(vault_dir.rglob("*.md")):
            if stale.resolve() not in expected_vault_paths and vault_resolved in stale.resolve().parents:
                stale.unlink()
        for folder in sorted(vault_dir.rglob("*"), reverse=True):
            if folder.is_dir() and vault_resolved in folder.resolve().parents and not any(folder.iterdir()):
                folder.rmdir()
    if private_dir.exists():
        for stale in sorted(private_dir.rglob("*.md")):
            if stale.resolve() not in expected_private_paths and private_resolved in stale.resolve().parents:
                stale.unlink()
        for folder in sorted(private_dir.rglob("*"), reverse=True):
            if folder.is_dir() and private_resolved in folder.resolve().parents and not any(folder.iterdir()):
                folder.rmdir()

    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_path.write_text(
        json.dumps({"schema_version": 1, "batches": batches}, indent=2) + "\n",
        encoding="utf-8",
    )
    cases_path.write_text(
        json.dumps(cases_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return lint_suite(root)


def main() -> None:
    report = write_suite(ROOT)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
