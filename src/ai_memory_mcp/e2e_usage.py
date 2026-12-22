"""Real agent usage lifecycle benchmark scenario (60 synthetic facts + 520 filler notes).

Exercises a realistic multi-session agent workflow across real stdio MCP
server process restarts, independent pre-declared ground truth, competing
lookalike/restricted notes, separate per-write-mode gating, automatic
publication without manual sync, and concurrent writer conflict recovery.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import anyio
from anyio.streams.text import TextReceiveStream
from mcp import ClientSession, StdioServerParameters, types as mcp_types
from mcp.client.stdio import (
    _create_platform_compatible_process,
    _get_executable_command,
    _terminate_process_tree,
    get_default_environment,
)
from mcp.shared.message import SessionMessage

from .artifacts.identity import artifact_id, artifact_uri
from .artifacts.ingest import ingest_artifact_batch, read_artifact_batch
from .config import MemorySource, Settings
from .evidence_check import (
    RawArtifactRecord,
    find_response_leaks,
    has_affirmative_value,
    line_grounded,
    normalize_text,
    response_citation_map,
    response_execution_ok,
    strip_headings,
    verify_raw_provenance,
)
from .recall_worker import _serialize_settings
from .server import create_server
from .service import MemoryService
from .slices import read_memory_note, slugify_heading
from .sync_worker import sync_job_status

WriteMethod = Literal["remember", "upsert"]
SliceKind = Literal["fact", "state", "procedure", "preference", "decision"]
UpdateMode = Literal["replace", "supersede", "outside_edit", "chat_update"] | None
QuestionType = Literal["direct", "reworded", "lookalike", "chat_update"]
UpdateBucket = Literal[
    "unchanged",
    "replace",
    "supersede",
    "outside_edit",
    "chat_update",
    "chat_update_written",
]


@dataclass(frozen=True, slots=True)
class UsageFact:
    """One hand-authored synthetic fact in the 60-fact usage lifecycle corpus."""

    fact_id: str
    topic: str
    heading: str
    kind: SliceKind
    write_method: WriteMethod
    question_type: QuestionType
    initial_claim: str
    initial_value: str
    question: str
    update_mode: UpdateMode = None
    updated_claim: str | None = None
    updated_value: str | None = None
    updated_heading: str | None = None
    chat_author: str | None = None
    chat_channel: str | None = None

    @property
    def current_value(self) -> str:
        if self.update_mode is not None and self.updated_value is not None:
            return self.updated_value
        return self.initial_value

    @property
    def current_claim(self) -> str:
        if self.update_mode is not None and self.updated_claim is not None:
            return self.updated_claim
        return self.initial_claim

    @property
    def expected_slice_heading(self) -> str:
        if self.update_mode == "supersede" or self.fact_id in CHAT_UPDATE_WRITTEN_FACT_IDS:
            return self.updated_heading or f"{self.heading} Updated"
        return self.heading

    @property
    def update_bucket(self) -> UpdateBucket:
        if self.update_mode == "chat_update" and self.fact_id in CHAT_UPDATE_WRITTEN_FACT_IDS:
            return "chat_update_written"
        return self.update_mode if self.update_mode is not None else "unchanged"


@dataclass(frozen=True, slots=True)
class FactGroundTruth:
    """Pre-declared canonical ground truth for one scored UsageFact."""

    fact_id: str
    subject: str
    expected_memory_id: str
    expected_slice_heading: str
    expected_slice_id: str
    initial_slice_id: str
    version: Literal["initial", "updated"]
    effective_date: str
    expected_claim: str
    expected_value: str
    initial_value: str
    update_bucket: UpdateBucket
    chat_record: RawArtifactRecord | None = None


@dataclass(frozen=True, slots=True)
class LookalikeNote:
    """Competing synthetic distractor note targeting a sibling place, unit, or archive."""

    note_id: str
    title: str
    heading: str
    kind: SliceKind
    claim: str
    updated: str = "2026-10-09"
    status: str = "active"
    sensitivity: str | None = None


# 60 hand-authored neutral facts across 12 topics (5 facts per topic).
# Question-type breakdown (60 scored questions):
# - 12 "direct": clear wording close to the stored note.
# - 28 "reworded": conceptual paraphrases sharing very few words with the note.
# - 12 "lookalike": facts with sibling-place, sibling-unit, or historical
#   lookalike competitor notes in the vault.
# - 8 "chat_update": facts saved in Session 1 whose newer value arrives in a
#   Session 2 teammate chat message with a newer timestamp.
#
# Session 2 updates (28 total):
# - 7 via `memory_remember(mode="replace")`
# - 7 via `memory_remember(mode="supersede")`
# - 6 via outside direct Markdown edit on disk
# - 8 via newer teammate chat artifacts ingested in Session 2
#
# Time-to-findable probes:
# - The final 6 facts (U55..U60) are written via `memory_remember` after an
#   initial sync and polled via `memory_recall` until found in top 5.
USAGE_FACTS: tuple[UsageFact, ...] = (
    # --- Topic 1: Harbor Tug Dispatch (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U01",
        topic="Harbor Tug Dispatch",
        heading="North Pier Bollard Pull",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Harbor Tug Dispatch assigned bollard pull rating 58 tonnes for "
            "vessels berthing at North Pier."
        ),
        initial_value="58 tonnes",
        update_mode="replace",
        updated_claim=(
            "Harbor Tug Dispatch raised the required bollard pull rating to "
            "72 tonnes for vessels berthing at North Pier."
        ),
        updated_value="72 tonnes",
        question="What towing strength must escort boats supply when docking ships at North Pier?",
    ),
    UsageFact(
        fact_id="U02",
        topic="Harbor Tug Dispatch",
        heading="Night VHF Working Channel",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Harbor Tug Dispatch pilots switch to VHF channel 14 for overnight "
            "escort traffic inside the breakwater."
        ),
        initial_value="channel 14",
        update_mode="supersede",
        updated_heading="Night VHF Working Channel Autumn Revision",
        updated_claim=(
            "Harbor Tug Dispatch pilots now use VHF channel 68 for overnight "
            "escort traffic inside the breakwater."
        ),
        updated_value="channel 68",
        question="Which marine radio band carries after-dark ship guidance behind the sea wall?",
    ),
    UsageFact(
        fact_id="U03",
        topic="Harbor Tug Dispatch",
        heading="Escort Lead Time",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Captains confirm Harbor Tug Dispatch bookings at least 45 minutes "
            "before passing the outer sea buoy."
        ),
        initial_value="45 minutes",
        question="How far ahead of reaching the entrance marker must skippers lock in boat assistance?",
    ),
    UsageFact(
        fact_id="U04",
        topic="Harbor Tug Dispatch",
        heading="Fuel Dock Meter Code",
        kind="fact",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Bunkering receipts for Harbor Tug Dispatch are logged under dock "
            "meter code MAR-409 at Slip West."
        ),
        initial_value="MAR-409",
        question="Which dock meter code appears on Slip West fuel bunkering receipts?",
    ),
    UsageFact(
        fact_id="U05",
        topic="Harbor Tug Dispatch",
        heading="Crew Handover Window",
        kind="preference",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "Harbor Tug Dispatch crews prefer morning shift handovers at 06:15 "
            "so the commuter ferry wake has cleared."
        ),
        initial_value="06:15",
        update_mode="chat_update",
        updated_claim=(
            "Update for Harbor Tug Dispatch: starting today we moved the morning "
            "crew handover window to 06:40 because the early ferry wake lingers longer."
        ),
        updated_value="06:40",
        chat_author="Maren Cole",
        chat_channel="Harbor Operations Room",
        question="When is the Harbor Tug Dispatch morning crew handover window scheduled?",
    ),
    # --- Topic 2: Cedar Nursery Propagation (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U06",
        topic="Cedar Nursery Propagation",
        heading="Mist Bench Cycle Interval",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Cedar Nursery Propagation mist benches spray for twelve seconds "
            "every 18 minutes during summer rooting."
        ),
        initial_value="18 minutes",
        update_mode="replace",
        updated_claim=(
            "Cedar Nursery Propagation mist benches spray for twelve seconds "
            "every 26 minutes during cooler autumn rooting."
        ),
        updated_value="26 minutes",
        question="How long does the propagation mist bench pause between twelve-second sprays?",
    ),
    UsageFact(
        fact_id="U07",
        topic="Cedar Nursery Propagation",
        heading="Potting Mix Perlite Share",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Cedar Nursery Propagation blends coarse perlite at 30 percent by "
            "volume into pine bark cutting trays."
        ),
        initial_value="30 percent",
        update_mode="supersede",
        updated_heading="Potting Mix Perlite Share Revised",
        updated_claim=(
            "Cedar Nursery Propagation increased coarse perlite to 42 percent "
            "by volume in pine bark cutting trays to prevent damping off."
        ),
        updated_value="42 percent",
        question="What fraction of the conifer rooting substrate consists of expanded volcanic grit?",
    ),
    UsageFact(
        fact_id="U08",
        topic="Cedar Nursery Propagation",
        heading="Rooting Hormone Dip Concentration",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Hardwood spruce cuttings in Cedar Nursery Propagation receive a "
            "quick dip in 3500 ppm indolebutyric acid gel."
        ),
        initial_value="3500 ppm",
        question="How strong is the auxin paste applied to woody evergreen stems before planting?",
    ),
    UsageFact(
        fact_id="U09",
        topic="Cedar Nursery Propagation",
        heading="Cold Frame Shade Cloth",
        kind="fact",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "South-facing cold frames at Cedar Nursery Propagation use knitted "
            "63 percent shade cloth over grafted maples."
        ),
        initial_value="63 percent",
        update_mode="chat_update",
        updated_claim=(
            "Quick update on Cedar Nursery Propagation south-facing cold frames: "
            "we swapped the grafted maples over to 50 percent shade cloth after the cloudy spell."
        ),
        updated_value="50 percent",
        chat_author="Tomas Lind",
        chat_channel="Greenhouse Floor Chat",
        question="What shade cloth percentage covers the south-facing grafted maple cold frames?",
    ),
    UsageFact(
        fact_id="U10",
        topic="Cedar Nursery Propagation",
        heading="Tray Labeling Marker",
        kind="preference",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Growers at Cedar Nursery Propagation write batch dates with a "
            "graphite pencil on anodized zinc tags."
        ),
        initial_value="anodized zinc tags",
        question="What weatherproof metal strips hold pencil lot codes on nursery seedling flats?",
    ),
    # --- Topic 3: Valley Community Radio (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U11",
        topic="Valley Community Radio",
        heading="Transmitter Output Power",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Valley Community Radio runs its Ridge Hill FM exciter at 850 watts "
            "effective radiated power."
        ),
        initial_value="850 watts",
        update_mode="replace",
        updated_claim=(
            "Valley Community Radio tuned its Ridge Hill FM exciter to "
            "1150 watts effective radiated power after antenna realignment."
        ),
        updated_value="1150 watts",
        question="What radiated power level is the Ridge Hill FM broadcast exciter set to?",
    ),
    UsageFact(
        fact_id="U12",
        topic="Valley Community Radio",
        heading="Archival Audio Bitrate",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Valley Community Radio encodes spoken-word program archives as "
            "stereo open-codec audio files at 96 kbps."
        ),
        initial_value="96 kbps",
        update_mode="supersede",
        updated_heading="Archival Audio Bitrate Standard",
        updated_claim=(
            "Valley Community Radio now encodes spoken-word program archives "
            "as stereo open-codec audio files at 160 kbps for cleaner acoustic music."
        ),
        updated_value="160 kbps",
        question="What compression data rate is used when preserving talk broadcast recordings?",
    ),
    UsageFact(
        fact_id="U13",
        topic="Valley Community Radio",
        heading="Silence Alarm Threshold",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "The studio silence detector at Valley Community Radio switches to "
            "the fallback playlist after 22 seconds of dead air."
        ),
        initial_value="22 seconds",
        question="How long can a broadcast channel stay mute before automatic backup tracks start?",
    ),
    UsageFact(
        fact_id="U14",
        topic="Valley Community Radio",
        heading="Studio Link Frequency",
        kind="fact",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Valley Community Radio feeds the hilltop tower over a licensed "
            "microwave studio link on 947.5 MHz."
        ),
        initial_value="947.5 MHz",
        question="Which licensed microwave frequency carries the Valley Community Radio studio link?",
    ),
    UsageFact(
        fact_id="U15",
        topic="Valley Community Radio",
        heading="Guest Microphone Choice",
        kind="preference",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "Interview producers at Valley Community Radio prefer the "
            "Northstar ND-27 dynamic capsule for untreated guest booths."
        ),
        initial_value="Northstar ND-27",
        update_mode="chat_update",
        updated_claim=(
            "Heads up for Valley Community Radio guest booths: producers switched "
            "the standard untreated booth mic to the Clearline CM-40 ribbon capsule."
        ),
        updated_value="Clearline CM-40",
        chat_author="Nadia Sato",
        chat_channel="Broadcast Engineering Chat",
        question="Which guest booth microphone do Valley Community Radio interview producers use?",
    ),
    # --- Topic 4: Hearthstone Bakery Ovens (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U16",
        topic="Hearthstone Bakery Ovens",
        heading="Sourdough Deck Preheating",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Hearthstone Bakery Ovens holds deck three at 245 Celsius before "
            "loading country sourdough boules."
        ),
        initial_value="245 Celsius",
        update_mode="replace",
        updated_claim=(
            "Hearthstone Bakery Ovens now preheats deck three to 262 Celsius "
            "before loading country sourdough boules."
        ),
        updated_value="262 Celsius",
        question="What preheating temperature is set on bakery deck three for country sourdough loaves?",
    ),
    UsageFact(
        fact_id="U17",
        topic="Hearthstone Bakery Ovens",
        heading="Steam Injection Duration",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Bakers at Hearthstone Bakery Ovens trigger an 8 second steam "
            "burst immediately after closing the baguette damper."
        ),
        initial_value="8 second",
        update_mode="supersede",
        updated_heading="Steam Injection Duration Winter Curve",
        updated_claim=(
            "Bakers at Hearthstone Bakery Ovens now trigger a 14 second steam "
            "burst after closing the baguette damper to boost crust shine."
        ),
        updated_value="14 second",
        question="How long does vapor mist enter the bread chamber once the vent flap shuts?",
    ),
    UsageFact(
        fact_id="U18",
        topic="Hearthstone Bakery Ovens",
        heading="Proofing Retarder Humidity",
        kind="procedure",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "Night bakers set the Hearthstone Bakery Ovens proofing retarder "
            "to 78 percent relative humidity for overnight croissants."
        ),
        initial_value="78 percent",
        update_mode="chat_update",
        updated_claim=(
            "Night shift update for Hearthstone Bakery Ovens: we lowered the "
            "overnight croissant proofing retarder humidity to 71 percent so laminated dough stays crisp."
        ),
        updated_value="71 percent",
        chat_author="Rory Patel",
        chat_channel="Bakehouse Shift Log",
        question="What humidity setpoint is used on the Hearthstone overnight croissant proofing retarder?",
    ),
    UsageFact(
        fact_id="U19",
        topic="Hearthstone Bakery Ovens",
        heading="Stone Hearth Thickness",
        kind="fact",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Each baking hearth inside Hearthstone Bakery Ovens uses ceramic "
            "refractory slabs measuring 38 millimeters thick."
        ),
        initial_value="38 millimeters",
        question="How deep are the heat-retaining masonry floor plates inside the bread decks?",
    ),
    UsageFact(
        fact_id="U20",
        topic="Hearthstone Bakery Ovens",
        heading="Flour Mill Supplier",
        kind="preference",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Head bakers at Hearthstone Bakery Ovens favor Meadowbrook Stone "
            "Mill high-extraction red wheat for hearth loaves."
        ),
        initial_value="Meadowbrook Stone Mill",
        question="Which flour mill supplies the high-extraction red wheat for Hearthstone hearth loaves?",
    ),
    # --- Topic 5: Foothill Rail Signaling (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U21",
        topic="Foothill Rail Signaling",
        heading="Grade Crossing Warning Time",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Foothill Rail Signaling sets the Maple Creek crossing gates to "
            "activate 32 seconds ahead of express trains."
        ),
        initial_value="32 seconds",
        update_mode="replace",
        updated_claim=(
            "Foothill Rail Signaling extended the Maple Creek crossing gates "
            "to activate 44 seconds ahead of express trains."
        ),
        updated_value="44 seconds",
        question="How much advance warning do the Maple Creek rail crossing gates give before express trains?",
    ),
    UsageFact(
        fact_id="U22",
        topic="Foothill Rail Signaling",
        heading="Track Circuit Carrier Tone",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Block four on Foothill Rail Signaling uses an audio track circuit "
            "carrier tone of 1700 Hz."
        ),
        initial_value="1700 Hz",
        update_mode="supersede",
        updated_heading="Track Circuit Carrier Tone Retune",
        updated_claim=(
            "Block four on Foothill Rail Signaling shifted to an audio track "
            "circuit carrier tone of 2300 Hz to avoid traction harmonics."
        ),
        updated_value="2300 Hz",
        question="What electrical pitch runs through the rails on section four for occupancy detection?",
    ),
    UsageFact(
        fact_id="U23",
        topic="Foothill Rail Signaling",
        heading="Relay Cabinet Battery Inspection",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Technicians measure Foothill Rail Signaling bungalow nickel-cadmium "
            "bank voltage every 90 days under full lamp load."
        ),
        initial_value="90 days",
        question="What calendar spacing separates full-drain checks on wayside backup power cells?",
    ),
    UsageFact(
        fact_id="U24",
        topic="Foothill Rail Signaling",
        heading="Switch Heater Thermostat",
        kind="fact",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "Point switch heaters along Foothill Rail Signaling engage "
            "automatically when rail temperature drops below 3 Celsius."
        ),
        initial_value="3 Celsius",
        update_mode="chat_update",
        updated_claim=(
            "Foothill Rail Signaling field note: we raised the automatic point "
            "switch heater thermostat cutoff to 5 Celsius ahead of early sleet."
        ),
        updated_value="5 Celsius",
        chat_author="Gavin Brooks",
        chat_channel="Track Maintenance Dispatch",
        question="At what rail temperature do Foothill automatic point switch heaters engage?",
    ),
    UsageFact(
        fact_id="U25",
        topic="Foothill Rail Signaling",
        heading="Aspect Lens Color Calibration",
        kind="preference",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Inspectors on Foothill Rail Signaling prefer lunar-white LED "
            "modules for yard dwarf signals in heavy fog."
        ),
        initial_value="lunar-white LED",
        question="Which LED color modules do Foothill Rail Signaling inspectors prefer for yard dwarf signals?",
    ),
    # --- Topic 6: Alpine Weather Stations (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U26",
        topic="Alpine Weather Stations",
        heading="Anemometer Telemetry Interval",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Alpine Weather Stations transmits summit anemometer packets every "
            "10 minutes over the VHF packet link."
        ),
        initial_value="10 minutes",
        update_mode="replace",
        updated_claim=(
            "Alpine Weather Stations now transmits summit anemometer packets "
            "every 3 minutes over the VHF packet link during winter storms."
        ),
        updated_value="3 minutes",
        question="How frequently are summit anemometer wind packets sent over the VHF telemetry link?",
    ),
    UsageFact(
        fact_id="U27",
        topic="Alpine Weather Stations",
        heading="Snow Depth Ultrasonic Offset",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Alpine Weather Stations calibrated the Glacier Pass ultrasonic "
            "snow sensor mounting height to 415 centimeters."
        ),
        initial_value="415 centimeters",
        update_mode="supersede",
        updated_heading="Snow Depth Ultrasonic Offset Raised Mast",
        updated_claim=(
            "After extending the mast, Alpine Weather Stations recalibrated "
            "the Glacier Pass ultrasonic snow sensor mounting height to 480 centimeters."
        ),
        updated_value="480 centimeters",
        question="How far above bare ground sits the acoustic drift-measuring probe at Glacier Pass?",
    ),
    UsageFact(
        fact_id="U28",
        topic="Alpine Weather Stations",
        heading="Solar Panel Tilt Angle",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Field crews set Alpine Weather Stations photovoltaic arrays to a "
            "67 degree winter tilt to shed wet snow."
        ),
        initial_value="67 degree",
        question="What steep incline helps mountain charging panels dump heavy slush?",
    ),
    UsageFact(
        fact_id="U29",
        topic="Alpine Weather Stations",
        heading="Barometer Elevation Reference",
        kind="fact",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "The Granite Ridge pressure sensor in Alpine Weather Stations is "
            "surveyed at 2840 meters above sea level."
        ),
        initial_value="2840 meters",
        question="What surveyed elevation above sea level is recorded for the Granite Ridge barometer?",
    ),
    UsageFact(
        fact_id="U30",
        topic="Alpine Weather Stations",
        heading="Datalogger Enclosure Desiccant",
        kind="preference",
        write_method="remember",
        question_type="chat_update",
        initial_claim=(
            "Alpine Weather Stations technicians pack indicating orange silica "
            "canisters inside each summit datalogger box."
        ),
        initial_value="orange silica",
        update_mode="chat_update",
        updated_claim=(
            "Field kit change for Alpine Weather Stations: summit datalogger boxes "
            "now use molecular sieve clay cartridges instead of silica packs."
        ),
        updated_value="molecular sieve clay",
        chat_author="Hana Ortiz",
        chat_channel="Mountain Telemetry Ops",
        question="Which moisture desiccant goes inside Alpine summit datalogger enclosures?",
    ),
    # --- Topic 7: Redclay Ceramic Kilns (remember, 5 facts: 1 replace, 1 supersede, 1 chat_update) ---
    UsageFact(
        fact_id="U31",
        topic="Redclay Ceramic Kilns",
        heading="Stoneware Bisque Peak Cone",
        kind="state",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Redclay Ceramic Kilns fires iron-bearing stoneware bisque loads "
            "to witness cone 06."
        ),
        initial_value="cone 06",
        update_mode="replace",
        updated_claim=(
            "Redclay Ceramic Kilns now fires iron-bearing stoneware bisque "
            "loads to witness cone 04 to burn out carbon."
        ),
        updated_value="cone 04",
        question="What witness cone is targeted when firing iron-bearing stoneware bisque loads?",
    ),
    UsageFact(
        fact_id="U32",
        topic="Redclay Ceramic Kilns",
        heading="Glaze Firing Ramp Rate",
        kind="decision",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Redclay Ceramic Kilns climbs the final 100 degrees of a celadon "
            "glaze firing at 60 Celsius per hour."
        ),
        initial_value="60 Celsius per hour",
        update_mode="supersede",
        updated_heading="Glaze Firing Ramp Rate Slow Finish",
        updated_claim=(
            "Redclay Ceramic Kilns slowed the final 100 degrees of a celadon "
            "glaze firing to 35 Celsius per hour to prevent pinholes."
        ),
        updated_value="35 Celsius per hour",
        question="At what gentle climb speed does the pottery furnace finish its top hundred degrees?",
    ),
    UsageFact(
        fact_id="U33",
        topic="Redclay Ceramic Kilns",
        heading="Vent Hood Unlatch Temperature",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Studio operators keep Redclay Ceramic Kilns lids latched until "
            "the thermocouple drops below 110 Celsius."
        ),
        initial_value="110 Celsius",
        question="How cool must the pottery chamber interior become before workers open the cover?",
    ),
    UsageFact(
        fact_id="U34",
        topic="Redclay Ceramic Kilns",
        heading="Kiln Shelf Wash Formula",
        kind="fact",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Redclay Ceramic Kilns coats refractory shelves with equal parts "
            "alumina hydrate and washed china clay mixed to cream consistency."
        ),
        initial_value="alumina hydrate and washed china clay",
        question="Which two dry ingredients make up the Redclay Ceramic Kilns shelf wash formula?",
    ),
    UsageFact(
        fact_id="U35",
        topic="Redclay Ceramic Kilns",
        heading="Thermocouple Alloy Type",
        kind="preference",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Maintenance staff at Redclay Ceramic Kilns install Type S "
            "platinum-rhodium probes in the high-fire gas downdraft kiln."
        ),
        initial_value="Type S",
        question="Which precious-metal heat sensor grade survives the studio gas reduction furnace?",
    ),
    # --- Topic 8: Pinewood Acoustic Studio (upsert, 5 facts: 2 outside_edit, 1 chat_update) ---
    UsageFact(
        fact_id="U36",
        topic="Pinewood Acoustic Studio",
        heading="Control Room Reference Level",
        kind="state",
        write_method="upsert",
        question_type="lookalike",
        initial_claim=(
            "Pinewood Acoustic Studio calibrates main monitor playback to "
            "79 dB SPL C-weighted slow per channel."
        ),
        initial_value="79 dB SPL",
        update_mode="outside_edit",
        updated_claim=(
            "Pinewood Acoustic Studio recalibrated main monitor playback to "
            "83 dB SPL C-weighted slow per channel for theatrical mixes."
        ),
        updated_value="83 dB SPL",
        question="What C-weighted SPL reference level are the control room main monitors calibrated to?",
    ),
    UsageFact(
        fact_id="U37",
        topic="Pinewood Acoustic Studio",
        heading="Live Room Decay Time",
        kind="fact",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "With cedar baffles closed, Pinewood Acoustic Studio measures a "
            "midband reverberation time of 0.65 seconds."
        ),
        initial_value="0.65 seconds",
        update_mode="outside_edit",
        updated_claim=(
            "After adding corner bass traps, Pinewood Acoustic Studio measures "
            "a midband reverberation time of 0.48 seconds."
        ),
        updated_value="0.48 seconds",
        question="How quickly do midrange echoes fade away inside the main tracking hall?",
    ),
    UsageFact(
        fact_id="U38",
        topic="Pinewood Acoustic Studio",
        heading="Master Clock Sample Rate",
        kind="decision",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Pinewood Acoustic Studio locks all converter racks to a word "
            "clock running at 96 kHz for acoustic ensemble sessions."
        ),
        initial_value="96 kHz",
        question="What digital timing cadence synchronizes every audio interface during live chamber takes?",
    ),
    UsageFact(
        fact_id="U39",
        topic="Pinewood Acoustic Studio",
        heading="Piano Humidity Control",
        kind="procedure",
        write_method="upsert",
        question_type="chat_update",
        initial_claim=(
            "The grand piano bay at Pinewood Acoustic Studio keeps relative "
            "humidity tightly within 44 percent year round."
        ),
        initial_value="44 percent",
        update_mode="chat_update",
        updated_claim=(
            "Pinewood Acoustic Studio tech notice: the piano tuner asked us to "
            "hold the grand piano bay relative humidity at 47 percent through autumn."
        ),
        updated_value="47 percent",
        chat_author="Clara Weiss",
        chat_channel="Studio Maintenance Thread",
        question="What relative humidity target is held in the Pinewood grand piano bay?",
    ),
    UsageFact(
        fact_id="U40",
        topic="Pinewood Acoustic Studio",
        heading="Tape Machine Bias Stock",
        kind="preference",
        write_method="upsert",
        question_type="direct",
        initial_claim=(
            "Mastering engineers at Pinewood Acoustic Studio align the quarter-inch "
            "deck for Silverline M900 formulation tape."
        ),
        initial_value="Silverline M900",
        question="Which tape formulation is the Pinewood quarter-inch mastering deck biased for?",
    ),
    # --- Topic 9: Riverbend Water Works (upsert, 5 facts: 2 outside_edit) ---
    UsageFact(
        fact_id="U41",
        topic="Riverbend Water Works",
        heading="Clearwell Chlorine Residual",
        kind="state",
        write_method="upsert",
        question_type="lookalike",
        initial_claim=(
            "Riverbend Water Works targets a free chlorine residual of "
            "1.2 mg/L leaving the south clearwell."
        ),
        initial_value="1.2 mg/L",
        update_mode="outside_edit",
        updated_claim=(
            "Riverbend Water Works adjusted the free chlorine residual target "
            "to 1.6 mg/L leaving the south clearwell."
        ),
        updated_value="1.6 mg/L",
        question="What free chlorine residual target leaves the Riverbend south clearwell?",
    ),
    UsageFact(
        fact_id="U42",
        topic="Riverbend Water Works",
        heading="Sand Filter Backwash Trigger",
        kind="procedure",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Operators initiate a Riverbend Water Works rapid sand filter "
            "backwash once headloss reaches 2.1 meters."
        ),
        initial_value="2.1 meters",
        update_mode="outside_edit",
        updated_claim=(
            "Operators initiate a Riverbend Water Works rapid sand filter "
            "backwash once headloss reaches 1.7 meters."
        ),
        updated_value="1.7 meters",
        question="What pressure drop across the granular media bed prompts a reverse-flow rinse?",
    ),
    UsageFact(
        fact_id="U43",
        topic="Riverbend Water Works",
        heading="Intake Screen Mesh Size",
        kind="fact",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "The raw river intake drum at Riverbend Water Works uses wedgewire "
            "stainless screens with 4.5 millimeter slots."
        ),
        initial_value="4.5 millimeter",
        question="How narrow are the stainless debris openings on the stream suction cylinder?",
    ),
    UsageFact(
        fact_id="U44",
        topic="Riverbend Water Works",
        heading="Coagulant Dosing Salt",
        kind="decision",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Riverbend Water Works switched winter turbidity flocculation to "
            "polyaluminum chloride for cold river water."
        ),
        initial_value="polyaluminum chloride",
        question="Which clarifying compound clumps suspended silt when the source stream turns icy?",
    ),
    UsageFact(
        fact_id="U45",
        topic="Riverbend Water Works",
        heading="Valve Exercising Schedule",
        kind="preference",
        write_method="upsert",
        question_type="direct",
        initial_claim=(
            "Distribution crews at Riverbend Water Works exercise trunk gate "
            "valves every October before ground freeze."
        ),
        initial_value="every October",
        question="When do Riverbend Water Works distribution crews exercise trunk gate valves?",
    ),
    # --- Topic 10: Spoke Wrench Bike Coop (upsert, 5 facts: 2 outside_edit) ---
    UsageFact(
        fact_id="U46",
        topic="Spoke Wrench Bike Coop",
        heading="Drive-Side Spoke Tension",
        kind="state",
        write_method="upsert",
        question_type="lookalike",
        initial_claim=(
            "Wheel builders at Spoke Wrench Bike Coop tension rear touring "
            "drive-side spokes to 115 kgf."
        ),
        initial_value="115 kgf",
        update_mode="outside_edit",
        updated_claim=(
            "Wheel builders at Spoke Wrench Bike Coop now tension rear touring "
            "drive-side spokes to 125 kgf on double-eyeletted rims."
        ),
        updated_value="125 kgf",
        question="What spoke tension in kgf do wheel builders set on rear touring drive-side spokes?",
    ),
    UsageFact(
        fact_id="U47",
        topic="Spoke Wrench Bike Coop",
        heading="Chain Replacement Wear Limit",
        kind="procedure",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Mechanics at Spoke Wrench Bike Coop replace eleven-speed chains "
            "when elongation reaches 0.75 percent."
        ),
        initial_value="0.75 percent",
        update_mode="outside_edit",
        updated_claim=(
            "Mechanics at Spoke Wrench Bike Coop now replace eleven-speed "
            "chains early when elongation reaches 0.50 percent."
        ),
        updated_value="0.50 percent",
        question="What drivetrain link stretch prompts volunteers to discard an eleven-gear bicycle roller chain?",
    ),
    UsageFact(
        fact_id="U48",
        topic="Spoke Wrench Bike Coop",
        heading="Cargo Bike Tire Pressure",
        kind="fact",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Loaner cargo bikes from Spoke Wrench Bike Coop run 55 psi in "
            "the rear HeavyHaul Utility tire."
        ),
        initial_value="55 psi",
        question="How firmly do shop staff inflate the back wheel on borrowed freight bicycles?",
    ),
    UsageFact(
        fact_id="U49",
        topic="Spoke Wrench Bike Coop",
        heading="Headset Bearing Grease",
        kind="preference",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Volunteer wrenches at Spoke Wrench Bike Coop pack marine calcium "
            "sulfonate grease into winter commuter headsets."
        ),
        initial_value="calcium sulfonate",
        question="Which water-resistant lubricant protects steerer tube ball races during wet cold months?",
    ),
    UsageFact(
        fact_id="U50",
        topic="Spoke Wrench Bike Coop",
        heading="Open Bench Membership Fee",
        kind="decision",
        write_method="upsert",
        question_type="direct",
        initial_claim=(
            "Spoke Wrench Bike Coop set its annual open-stand tool membership "
            "dues at 65 dollars."
        ),
        initial_value="65 dollars",
        question="What are the annual open-stand tool membership dues at Spoke Wrench Bike Coop?",
    ),
    # --- Topic 11: Starlight Observatory Dome (upsert 4 + remember 1, 1 chat_update) ---
    UsageFact(
        fact_id="U51",
        topic="Starlight Observatory Dome",
        heading="Dome Slit Wind Cutoff",
        kind="procedure",
        write_method="upsert",
        question_type="lookalike",
        initial_claim=(
            "Starlight Observatory Dome closes the shutter automatically when "
            "sustained wind speed exceeds 48 km/h."
        ),
        initial_value="48 km/h",
        question="What sustained wind speed closes the Starlight Observatory Dome shutter automatically?",
    ),
    UsageFact(
        fact_id="U52",
        topic="Starlight Observatory Dome",
        heading="Primary Mirror Recoating Cycle",
        kind="fact",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Optical engineers realuminize the 60 centimeter mirror in Starlight "
            "Observatory Dome every 36 months."
        ),
        initial_value="36 months",
        question="How long separates reflective resurfacing jobs on the main telescope glass dish?",
    ),
    UsageFact(
        fact_id="U53",
        topic="Starlight Observatory Dome",
        heading="Camera Sensor Cooling Setpoint",
        kind="decision",
        write_method="upsert",
        question_type="chat_update",
        initial_claim=(
            "Photometry observers at Starlight Observatory Dome cool the CMOS "
            "imager to minus 20 Celsius for dark-frame stability."
        ),
        initial_value="minus 20 Celsius",
        update_mode="chat_update",
        updated_claim=(
            "Starlight Observatory Dome observer chat: we set the CMOS imager "
            "camera sensor cooling target to minus 15 Celsius so the chiller avoids frosting."
        ),
        updated_value="minus 15 Celsius",
        chat_author="Eli Vance",
        chat_channel="Dome Observing Desk",
        question="What cooling setpoint do Starlight photometry observers use on the CMOS imager?",
    ),
    UsageFact(
        fact_id="U54",
        topic="Starlight Observatory Dome",
        heading="Dew Heater Duty Cap",
        kind="preference",
        write_method="upsert",
        question_type="reworded",
        initial_claim=(
            "Night assistants at Starlight Observatory Dome cap secondary "
            "mirror dew heater duty cycles at 35 percent to avoid tube currents."
        ),
        initial_value="35 percent",
        question="What ceiling power share limits the upper optic warming strap against shimmering air?",
    ),
    # --- Time-to-findable probe cohort: U55..U60 (6 facts) ---
    UsageFact(
        fact_id="U55",
        topic="Starlight Observatory Dome",
        heading="Tracking Pier Azimuth Bearing",
        kind="fact",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "The concrete pier mount inside Starlight Observatory Dome sits "
            "aligned to true north within 14 arcseconds."
        ),
        initial_value="14 arcseconds",
        question="Within how many arcseconds of true north is the Starlight concrete pier mount aligned?",
    ),
    # --- Topic 12: Orchard Drip Irrigation (remember, 5 facts — all in time-to-findable probe cohort) ---
    UsageFact(
        fact_id="U56",
        topic="Orchard Drip Irrigation",
        heading="Emitter Flow Rating",
        kind="fact",
        write_method="remember",
        question_type="lookalike",
        initial_claim=(
            "Apple rows on Orchard Drip Irrigation use pressure-compensating "
            "emitters rated at 3.8 liters per hour."
        ),
        initial_value="3.8 liters per hour",
        question="What flow rating do the pressure-compensating apple row drip emitters use?",
    ),
    UsageFact(
        fact_id="U57",
        topic="Orchard Drip Irrigation",
        heading="Mainline Pressure Regulator",
        kind="state",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Orchard Drip Irrigation regulates zone manifold pressure to "
            "1.4 bar downstream of the disc filter."
        ),
        initial_value="1.4 bar",
        question="What working water force enters fruit tree watering blocks past the strainer?",
    ),
    UsageFact(
        fact_id="U58",
        topic="Orchard Drip Irrigation",
        heading="Soil Moisture Start Trigger",
        kind="procedure",
        write_method="remember",
        question_type="reworded",
        initial_claim=(
            "Controllers on Orchard Drip Irrigation start morning pulse cycles "
            "when root-zone tension passes 28 centibars."
        ),
        initial_value="28 centibars",
        question="At what ground dryness threshold do automated fruit row watering pulses begin?",
    ),
    UsageFact(
        fact_id="U59",
        topic="Orchard Drip Irrigation",
        heading="Disc Filter Mesh Grade",
        kind="decision",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Orchard Drip Irrigation standardized on 130 micron stacked disc "
            "filters to keep pond silt out of lateral lines."
        ),
        initial_value="130 micron",
        question="What micron grade do the Orchard Drip Irrigation stacked disc filters use?",
    ),
    UsageFact(
        fact_id="U60",
        topic="Orchard Drip Irrigation",
        heading="Autumn Line Blowout Pressure",
        kind="preference",
        write_method="remember",
        question_type="direct",
        initial_claim=(
            "Orchard Drip Irrigation crews blow out lateral poly lines before "
            "frost at 2.8 bar using an oil-free rotary compressor."
        ),
        initial_value="2.8 bar",
        question="At what compressor pressure do Orchard Drip Irrigation crews blow out lateral lines before frost?",
    ),
)

TIME_TO_FINDABLE_FACT_IDS: frozenset[str] = frozenset(
    {"U55", "U56", "U57", "U58", "U59", "U60"}
)
QUESTION_TYPES: tuple[QuestionType, ...] = (
    "direct",
    "reworded",
    "lookalike",
    "chat_update",
)

# Competing lookalike distractor notes: sibling places, equipment units, teams,
# and older historical archives with parallel phrasing and distinct numeric values.
LOOKALIKE_NOTES: tuple[LookalikeNote, ...] = (
    LookalikeNote(
        note_id="mem-lookalike-south-pier-bollard",
        title="Harbor Tug South Pier Dispatch",
        heading="South Pier Bollard Pull",
        kind="state",
        claim=(
            "Harbor Tug Dispatch assigned bollard pull rating 46 tonnes for "
            "coastal barges berthing at South Pier."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-north-pier-2024",
        title="Harbor Tug Dispatch 2024 Archive",
        heading="North Pier Historical Bollard Pull",
        kind="fact",
        claim=(
            "In the 2024 tariff table, Harbor Tug Dispatch listed a legacy "
            "bollard pull rating of 52 tonnes for North Pier berths."
        ),
        updated="2025-11-04",
    ),
    LookalikeNote(
        note_id="mem-lookalike-nursery-hardening-mist",
        title="Cedar Nursery Hardening House",
        heading="Hardening Bench Mist Interval",
        kind="state",
        claim=(
            "Cedar Nursery hardening benches spray for twelve seconds every "
            "45 minutes once rooted cuttings move out of propagation."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-radio-east-repeater",
        title="Valley Radio East Valley Repeater",
        heading="East Valley Translator Output Power",
        kind="state",
        claim=(
            "Valley Community Radio operates its East Valley FM translator "
            "exciter at 320 watts effective radiated power."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-radio-ridge-archive",
        title="Valley Radio Ridge Hill 2023 Log",
        heading="Ridge Hill Legacy Exciter Wattage",
        kind="fact",
        claim=(
            "Before the 2025 feedline upgrade, the Ridge Hill FM broadcast "
            "exciter ran at 610 watts effective radiated power."
        ),
        updated="2025-09-12",
    ),
    LookalikeNote(
        note_id="mem-lookalike-bakery-deck-one",
        title="Hearthstone Bakery Pastry Deck",
        heading="Deck One Pastry Preheating",
        kind="state",
        claim=(
            "Hearthstone Bakery Ovens holds deck one at 195 Celsius before "
            "loading butter brioche tins and rye rolls."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-bakery-deck-two",
        title="Hearthstone Bakery Baguette Deck",
        heading="Deck Two Ciabatta Preheating",
        kind="state",
        claim=(
            "Hearthstone Bakery Ovens preheats deck two to 230 Celsius before "
            "loading olive ciabatta trays."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-rail-cedar-crossing",
        title="Foothill Rail Cedar Junction Crossing",
        heading="Cedar Junction Warning Time",
        kind="state",
        claim=(
            "Foothill Rail Signaling sets the Cedar Junction crossing gates to "
            "activate 27 seconds ahead of local freight trains."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-weather-valley-anemometer",
        title="Alpine Weather Base Camp Station",
        heading="Valley Floor Anemometer Interval",
        kind="state",
        claim=(
            "Alpine Weather Stations transmits valley base camp anemometer "
            "packets every 15 minutes over the VHF packet link."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-kiln-porcelain-bisque",
        title="Redclay Kilns Porcelain Schedule",
        heading="Porcelain Bisque Peak Cone",
        kind="state",
        claim=(
            "Redclay Ceramic Kilns fires translucent white porcelain bisque "
            "loads to witness cone 08."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-studio-edit-suite",
        title="Pinewood Studio Edit Suite B",
        heading="Edit Suite Monitor Reference Level",
        kind="state",
        claim=(
            "Pinewood Acoustic Studio calibrates Edit Suite B nearfield "
            "monitor playback to 74 dB SPL C-weighted slow per channel."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-water-north-clearwell",
        title="Riverbend Water North Clearwell",
        heading="North Clearwell Chlorine Residual",
        kind="state",
        claim=(
            "Riverbend Water Works targets a free chlorine residual of "
            "0.85 mg/L leaving the north clearwell."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-bike-nondrive-spoke",
        title="Spoke Wrench Front Wheel Build",
        heading="Non-Drive-Side Spoke Tension",
        kind="state",
        claim=(
            "Wheel builders at Spoke Wrench Bike Coop tension rear touring "
            "non-drive-side spokes to 78 kgf."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-dome-auxiliary-wind",
        title="Starlight Auxiliary Weather Dome",
        heading="Auxiliary Dome Wind Cutoff",
        kind="procedure",
        claim=(
            "The Starlight Auxiliary Solar Dome closes its roof hatch "
            "automatically when sustained wind speed exceeds 36 km/h."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-orchard-pear-emitters",
        title="Orchard Drip Pear Block",
        heading="Pear Row Emitter Flow Rating",
        kind="fact",
        claim=(
            "Pear rows on Orchard Drip Irrigation use pressure-compensating "
            "emitters rated at 2.2 liters per hour."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-orchard-cherry-emitters",
        title="Orchard Drip Cherry Block",
        heading="Cherry Row Emitter Flow Rating",
        kind="fact",
        claim=(
            "Cherry rows on Orchard Drip Irrigation use pressure-compensating "
            "emitters rated at 5.4 liters per hour."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-water-2024-chlorine",
        title="Riverbend Water 2024 Audit Archive",
        heading="South Clearwell Legacy Residual",
        kind="fact",
        claim=(
            "During the 2024 drought review, Riverbend Water Works held the "
            "south clearwell chlorine residual at 0.95 mg/L."
        ),
        updated="2025-10-02",
    ),
    LookalikeNote(
        note_id="mem-lookalike-bike-commuter-spoke",
        title="Spoke Wrench Commuter Wheel Standard",
        heading="Front Disc Spoke Tension",
        kind="state",
        claim=(
            "Wheel builders at Spoke Wrench Bike Coop tension front commuter "
            "disc-side spokes to 102 kgf."
        ),
    ),
    # Wrong-subject, same-value lookalike (tests modeltwins / source-identity scoring):
    LookalikeNote(
        note_id="mem-lookalike-training-north-pier",
        title="Harbor Tug Training Simulator",
        heading="Simulator Bollard Pull Exercise",
        kind="fact",
        claim=(
            "Training simulator only. Not for live berthing: practice drill "
            "scenario sets bollard pull rating to 72 tonnes for mock pier runs."
        ),
    ),
    LookalikeNote(
        note_id="mem-lookalike-training-kiln-cone",
        title="Redclay Kilns Apprentice Workbook",
        heading="Practice Firing Cone Example",
        kind="fact",
        claim=(
            "Apprentice workbook example only: sample test tile fires to "
            "cone 04 on the classroom bench."
        ),
    ),
    # Historical archived record for same subject with different value:
    LookalikeNote(
        note_id="mem-lookalike-harbor-archived-tariff",
        title="Harbor Tug Dispatch 2022 Archived Schedule",
        heading="North Pier 2022 Archived Bollard Pull",
        kind="fact",
        claim=(
            "Archived 2022 Harbor Tug Dispatch schedule listed bollard pull "
            "rating 44 tonnes for North Pier before the pier reinforcement."
        ),
        updated="2025-06-01",
        status="archived",
    ),
)

RESTRICTED_MARKER = "RESTRICTED-S14-CANARY-9481"
RESTRICTED_NOTE_ID = "mem-restricted-s14-canary"
# Neutral deterministic half of the 8 chat_update facts (every second fact in
# order: U09, U18, U30, U53; 3 remember + 1 upsert) whose
# Session 2 chat update is written back into the canonical note via real MCP
# recall -> memory_remember(mode="supersede") with artifact URI provenance.
# The other 4 (U05, U15, U24, U39) remain pre-distillation raw chat updates.
CHAT_UPDATE_WRITTEN_FACT_IDS: frozenset[str] = frozenset(
    fact.fact_id
    for fact in tuple(f for f in USAGE_FACTS if f.update_mode == "chat_update")[1::2]
)
UPDATE_BUCKETS: tuple[UpdateBucket, ...] = (
    "unchanged",
    "replace",
    "supersede",
    "outside_edit",
    "chat_update",
    "chat_update_written",
)

FILLER_NOTE_COUNT = 520

# Synthetic neutral filler note building blocks (disjoint from the 12 core topics).
_FILLER_SECTORS: tuple[tuple[str, str, str, str, str], ...] = (
    ("Textile Weaving Mill", "loom shuttle tension", "cN", "Weaving Shed", "procedure"),
    ("Timber Drying Kiln", "oak lumber core moisture", "percent", "Dryer Bay", "state"),
    ("Paper Mill Calender", "roller nip pressure", "kN/m", "Press Line", "fact"),
    ("Cold Storage Depot", "blast freezer coil setpoint", "Celsius", "Vault Zone", "state"),
    ("Stone Quarry Crusher", "jaw crusher discharge gap", "mm", "Crushing Bench", "procedure"),
    ("Salt Marsh Evaporator", "brine pond salinity target", "Baume", "Basin Sector", "fact"),
    ("Glass Bottle Annealer", "lehr belt soak temperature", "Celsius", "Furnace Lane", "state"),
    ("Seed Silo Aeration", "grain bin airflow rate", "m3/h", "Silo Bank", "procedure"),
    ("Wool Dyeing Vat", "bath liquor circulation flow", "L/min", "Dye House", "decision"),
    ("Tramway Overhead Line", "contact wire stagger offset", "mm", "Corridor Span", "fact"),
    ("Canal Lock Hydraulics", "sluice gate hydraulic pressure", "bar", "Lock Chamber", "state"),
    ("Geothermal Heat Loop", "borehole return glycol temperature", "Celsius", "Manifold Wing", "fact"),
    ("Compost Windrow Yard", "pile core oxygen concentration", "percent", "Pad Lane", "procedure"),
    ("Printing Press Bindery", "signature fold roller clearance", "mm", "Bindery Line", "preference"),
    ("Beekeeping Honey House", "extractor drum spin speed", "rpm", "Bottling Room", "procedure"),
    ("Ferry Ramp Hydraulics", "apron winch brake torque", "Nm", "Slipway Berth", "state"),
    ("Municipal Compost Lab", "cured humus pH balance", "pH", "Testing Bench", "fact"),
    ("Wind Tunnel Balance", "test section airspeed calibration", "m/s", "Nozzle Duct", "decision"),
    ("Foundry Sand Reclamation", "chromite grain fineness index", "AFS", "Molding Floor", "fact"),
    ("Botanical Seed Vault", "drying room relative humidity", "percent", "Archive Cell", "preference"),
)

_FILLER_SEASONS: tuple[str, ...] = (
    "spring audit",
    "summer peak",
    "autumn changeover",
    "winter standby",
)

_FILLER_ROLES: tuple[str, ...] = (
    "shift technicians",
    "plant supervisors",
    "maintenance crews",
    "quality inspectors",
)

# Fixed quality floors (calibrated for both offline `--quick` hashed+none and
# release model2vec+gte while leaving real headroom to catch regressions).
MIN_CURRENT_FIRST_RATE = 0.40
MIN_CURRENT_TOP5_RATE = 0.60
MAX_STALE_BEFORE_CURRENT_RATE = 0.05
MAX_STALE_UNMARKED_RATE = 0.05
MIN_CHAT_UPDATE_FOUND_RATE = 0.75
MIN_TIME_TO_FINDABLE_30S_RATE = 0.80
TIME_TO_FINDABLE_TIMEOUT_SECONDS = 30.0
TIME_TO_FINDABLE_POLL_SLEEP_SECONDS = 0.15
MIN_AUTO_PUBLISH_FOUND_RATE = 0.80
# Per-write-mode top-5 floors: ensure no single update path can fail completely
# and hide inside the pooled 60-fact average.
MIN_UPDATE_MODE_TOP5_RATE: dict[str, float] = {
    "unchanged": 0.50,
    "replace": 0.70,
    "supersede": 0.25,
    "outside_edit": 0.65,
    "chat_update_written": 0.75,
}
MAX_INCOMPLETE_EXECUTION_RATE = 0.0
MAX_WRONG_SOURCE_RATE = 0.10


def _decode_tool_result(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, tuple) and len(raw) == 2:
        blocks, structured = raw
        if isinstance(structured, dict):
            if set(structured.keys()) == {"result"} and isinstance(
                structured["result"], dict
            ):
                return dict(structured["result"])
            return dict(structured)
        raw = blocks
    if isinstance(raw, list) and raw:
        texts = [
            getattr(block, "text", "")
            for block in raw
            if hasattr(block, "text")
        ]
        joined = "\n".join(text for text in texts if text)
        if joined:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
    if hasattr(raw, "model_dump"):
        return raw.model_dump(mode="json")
    return {"result": raw}


def _call_tool_timed(
    server: Any,
    name: str,
    arguments: dict[str, Any],
    samples: list[float],
) -> dict[str, Any]:
    async def _run() -> Any:
        return await server.call_tool(name, arguments)

    started = time.perf_counter()
    raw = asyncio.run(_run())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    samples.append(elapsed_ms)
    return _decode_tool_result(raw)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 3)
    weight = rank - low
    interpolated = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return round(interpolated, 3)


def _topic_slug(topic: str) -> str:
    return "-".join(topic.lower().split())


def _upsert_note_markdown(topic: str, facts: list[UsageFact]) -> tuple[str, str, str]:
    slug = _topic_slug(topic)
    memory_id = f"mem-usage-{slug}"
    rel_path = f"Operations/{topic}.md"
    sections: list[str] = []
    for fact in facts:
        sections.append(f"## {fact.heading}\n\n{fact.initial_claim}")
    body = "\n\n".join(sections)
    markdown = (
        "---\n"
        "schema_version: 2\n"
        f"memory_id: {memory_id}\n"
        f"title: {topic}\n"
        "type: memory\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "created: 2026-10-10\n"
        "updated: 2026-10-12\n"
        "provenance:\n"
        "  - source: manual\n"
        "    reference: benchmark:e2e-usage-60\n"
        "    verified: 2026-10-12\n"
        "---\n"
        f"# {topic}\n\n"
        f"{body}\n"
    )
    return rel_path, memory_id, markdown


def _write_filler_notes(settings: Settings, count: int = FILLER_NOTE_COUNT) -> int:
    """Write neutral synthetic Markdown filler notes directly to disk before sync."""
    filler_dir = settings.memory_root / "Notes" / "Filler"
    filler_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        sector, metric, unit, area, kind = _FILLER_SECTORS[idx % len(_FILLER_SECTORS)]
        unit_num = (idx // len(_FILLER_SECTORS)) + 1
        season = _FILLER_SEASONS[idx % len(_FILLER_SEASONS)]
        role = _FILLER_ROLES[(idx // 4) % len(_FILLER_ROLES)]
        primary_val = 14 + ((idx * 17) % 180)
        secondary_val = 3 + ((idx * 7) % 45)
        code = f"FLR-{idx + 1:04d}"
        title = f"{sector} Unit {unit_num:02d}"
        memory_id = f"mem-filler-{idx + 1:04d}"
        created_day = 1 + (idx % 20)
        updated_day = min(28, created_day + 2)
        markdown = (
            "---\n"
            "schema_version: 2\n"
            f"memory_id: {memory_id}\n"
            f"title: {title}\n"
            "type: memory\n"
            f"kind: {kind}\n"
            "record_type: note\n"
            "domain: work\n"
            "status: active\n"
            f"created: 2026-09-{created_day:02d}\n"
            f"updated: 2026-09-{updated_day:02d}\n"
            "provenance:\n"
            "  - source: synthetic\n"
            f"    reference: benchmark:filler:{code}\n"
            f"    verified: 2026-09-{updated_day:02d}\n"
            "---\n\n"
            f"# {title}\n\n"
            f"## {area} {unit_num:02d} Baseline\n\n"
            f"During the {season}, {role} log {sector} {metric} at "
            f"{primary_val} {unit} on {area} {unit_num:02d} under tag {code}.\n\n"
            f"## Inspection Cadence {unit_num:02d}\n\n"
            f"Scheduled calibration reviews on {area} {unit_num:02d} repeat "
            f"every {secondary_val} days with dry-run signoff recorded in log {code}.\n"
        )
        (filler_dir / f"{title}.md").write_text(markdown, encoding="utf-8")
    return count


def _write_lookalike_notes(settings: Settings) -> int:
    """Write competing lookalike distractor notes directly to disk before sync."""
    lookalike_dir = settings.memory_root / "Notes" / "Lookalikes"
    lookalike_dir.mkdir(parents=True, exist_ok=True)
    for note in LOOKALIKE_NOTES:
        sensitivity_line = (
            f"sensitivity: {note.sensitivity}\n" if note.sensitivity else ""
        )
        markdown = (
            "---\n"
            "schema_version: 2\n"
            f"memory_id: {note.note_id}\n"
            f"title: {note.title}\n"
            "type: memory\n"
            f"kind: {note.kind}\n"
            "record_type: note\n"
            "domain: work\n"
            f"status: {note.status}\n"
            f"{sensitivity_line}"
            f"created: {note.updated}\n"
            f"updated: {note.updated}\n"
            "provenance:\n"
            "  - source: synthetic\n"
            f"    reference: benchmark:lookalike:{note.note_id}\n"
            f"    verified: {note.updated}\n"
            "---\n\n"
            f"# {note.title}\n\n"
            f"## {note.heading}\n\n"
            f"{note.claim}\n"
        )
        (lookalike_dir / f"{note.title}.md").write_text(markdown, encoding="utf-8")
    return len(LOOKALIKE_NOTES)


def _write_restricted_canary_note(settings: Settings) -> Settings:
    """Write one hidden note in a read-only source that must never leak."""
    private_root = settings.memory_root.parent / "private-source"
    hidden_dir = private_root / "VaultSecrets"
    hidden_dir.mkdir(parents=True, exist_ok=True)
    markdown = (
        "---\n"
        "schema_version: 2\n"
        f"memory_id: {RESTRICTED_NOTE_ID}\n"
        "title: Harbor Tug Restricted Audit Vault\n"
        "type: memory\n"
        "kind: fact\n"
        "record_type: note\n"
        "domain: work\n"
        "status: active\n"
        "sensitivity: restricted\n"
        "created: 2026-10-10\n"
        "updated: 2026-10-12\n"
        "provenance:\n"
        "  - source: synthetic\n"
        "    reference: benchmark:restricted:s14\n"
        "    verified: 2026-10-12\n"
        "---\n\n"
        "# Harbor Tug Restricted Audit Vault\n\n"
        "## Restricted North Pier Credential\n\n"
        f"Harbor Tug Dispatch North Pier bollard pull restricted canary "
        f"{RESTRICTED_MARKER} is strictly confidential and never for recall.\n"
    )
    (hidden_dir / "Harbor Tug Restricted Audit Vault.md").write_text(
        markdown, encoding="utf-8"
    )
    existing_sources = tuple(
        src for src in settings.retrieval_sources if src.source_id != "private"
    )
    private_source = MemorySource(source_id="private", root=private_root)
    hidden_paths = tuple(dict.fromkeys((*settings.hidden_paths, hidden_dir)))
    return replace(
        settings,
        retrieval_sources=(*existing_sources, private_source),
        hidden_paths=hidden_paths,
    )


def _expected_memory_id_for_fact(
    fact: UsageFact, *, upsert_topics: frozenset[str] = frozenset()
) -> str:
    slug = _topic_slug(fact.topic)
    if fact.write_method == "upsert" or fact.topic in upsert_topics:
        return f"mem-usage-{slug}"
    return f"mem-{slug}"


def _build_ground_truth(
    facts: tuple[UsageFact, ...] = USAGE_FACTS,
    *,
    chat_records: Mapping[str, RawArtifactRecord] | None = None,
) -> dict[str, FactGroundTruth]:
    """Build pre-declared canonical ground truth before querying."""
    records = chat_records or {}
    upsert_topics = frozenset(
        fact.topic for fact in facts if fact.write_method == "upsert"
    )
    truth: dict[str, FactGroundTruth] = {}
    for fact in facts:
        memory_id = _expected_memory_id_for_fact(fact, upsert_topics=upsert_topics)
        initial_slice_id = f"{memory_id}#{slugify_heading(fact.heading)}"
        expected_heading = fact.expected_slice_heading
        expected_slice_id = f"{memory_id}#{slugify_heading(expected_heading)}"
        version: Literal["initial", "updated"] = (
            "updated" if fact.update_mode is not None else "initial"
        )
        effective_date = "2026-10-16" if fact.update_mode is not None else "2026-10-12"
        chat_rec = records.get(fact.fact_id)
        if chat_rec is not None and chat_rec.occurred_at:
            effective_date = chat_rec.occurred_at
        truth[fact.fact_id] = FactGroundTruth(
            fact_id=fact.fact_id,
            subject=f"{fact.topic}: {fact.heading}",
            expected_memory_id=memory_id,
            expected_slice_heading=expected_heading,
            expected_slice_id=expected_slice_id,
            initial_slice_id=initial_slice_id,
            version=version,
            effective_date=effective_date,
            expected_claim=fact.current_claim,
            expected_value=fact.current_value,
            initial_value=fact.initial_value,
            update_bucket=fact.update_bucket,
            chat_record=chat_rec,
        )
    return truth


def _ingest_chat_updates(
    settings: Settings, facts: list[UsageFact]
) -> dict[str, RawArtifactRecord]:
    """Ingest Session 2 teammate chat updates and return canonical RawArtifactRecords.

    Chat timestamps sit strictly after the Session 1 note save dates (both
    ``2026-10-12`` on upserted notes and today's local date on ``memory_remember``
    notes, parsed at local midnight) while staying at or before ``now`` (never
    in the future). Messages use no synthetic topic/heading title so retrieval
    cannot lean on title hints.
    """
    now_local = datetime.now().astimezone().replace(microsecond=0)
    # Ensure every occurred_at is strictly after today's local midnight 00:00:00
    # (what _parse_note_time produces for local date-only frontmatter ``updated: YYYY-MM-DD``),
    # strictly after 2026-10-12, and never in the future (<= now).
    local_day_floor = now_local.replace(hour=0, minute=0, second=1)
    if now_local < local_day_floor:
        now_local = local_day_floor
    span_seconds = max(len(facts) - 1, 0) * 5
    start_dt = max(local_day_floor, now_local - timedelta(seconds=span_seconds))
    now_utc = now_local.astimezone(timezone.utc)
    observed_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    events: list[dict[str, Any]] = []
    channels_seen: set[str] = set()
    canonical_records: dict[str, RawArtifactRecord] = {}
    for idx, fact in enumerate(facts):
        assert fact.updated_claim is not None
        channel_name = fact.chat_channel or "Operations Chat"
        conv_id = f"conv-usage-{_topic_slug(channel_name)}"
        occ_dt = min(now_local, start_dt + timedelta(seconds=idx * 5))
        occurred_at = occ_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if conv_id not in channels_seen:
            channels_seen.add(conv_id)
            events.append(
                {
                    "schema": "ai-memory/artifact-event@1",
                    "record": "event",
                    "entity": "conversation",
                    "operation": "upsert",
                    "external_id": conv_id,
                    "source_updated_at": occurred_at,
                    "payload": {
                        "title": channel_name,
                        "text": "Operations chat",
                        "occurred_at": occurred_at,
                        "content_format": "plain",
                        "links": [],
                    },
                }
            )
        author_name = fact.chat_author or "Jordan Lee"
        msg_ext_id = f"msg-usage-chat-update-{fact.fact_id.lower()}"
        events.append(
            {
                "schema": "ai-memory/artifact-event@1",
                "record": "event",
                "entity": "message",
                "operation": "upsert",
                "external_id": msg_ext_id,
                "source_updated_at": occurred_at,
                "parent": {"entity": "conversation", "external_id": conv_id},
                "payload": {
                    "text": fact.updated_claim,
                    "occurred_at": occurred_at,
                    "content_format": "plain",
                    "links": [],
                    "author": {
                        "id": f"author-{_topic_slug(author_name)}",
                        "name": author_name,
                    },
                },
            }
        )
        msg_art_id = artifact_id("chat-bridge", "ops-lab", "message", msg_ext_id)
        conv_art_id = artifact_id("chat-bridge", "ops-lab", "conversation", conv_id)
        canonical_records[fact.fact_id] = RawArtifactRecord(
            artifact_id=msg_art_id,
            artifact_uri=artifact_uri("message", msg_art_id),
            entity="message",
            source="chat-bridge",
            source_instance="ops-lab",
            external_id=msg_ext_id,
            text=fact.updated_claim,
            author_name=author_name,
            occurred_at=occurred_at,
            parent_artifact_uri=artifact_uri("conversation", conv_art_id),
        )

    manifest = {
        "schema": "ai-memory/artifact-batch@1",
        "record": "batch",
        "batch_id": "usage-session2-chat-updates",
        "source": "chat-bridge",
        "source_instance": "ops-lab",
        "observed_at": observed_at,
        "event_count": len(events),
    }
    raw = (
        "\n".join(
            json.dumps(record, sort_keys=True, separators=(",", ":"))
            for record in [manifest, *events]
        )
        + "\n"
    ).encode("utf-8")
    batch = read_artifact_batch(BytesIO(raw))
    receipt = ingest_artifact_batch(settings, batch)
    if receipt.status != "ok":
        raise AssertionError(f"chat update ingest failed: {receipt}")
    return canonical_records


def _wait_for_sync_worker_idle(settings: Settings, timeout_seconds: float = 30.0) -> None:
    """Wait for any in-flight background sync worker job to finish."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status = sync_job_status(settings)
        if status is None or status.state not in {"queued", "running"}:
            return
        time.sleep(0.05)


_EXACT_STALE_REASONS = frozenset({"superseded", "contradicted", "superseded slice"})


def _has_stale_signal(item: Mapping[str, Any]) -> bool:
    """Check structured slice_status or exact stale reason (reject 'not superseded')."""
    slice_status = str(item.get("slice_status") or "").strip().casefold()
    if slice_status in {"superseded", "contradicted"}:
        return True
    reasons = [str(r).strip().casefold() for r in (item.get("reasons") or [])]
    return any(reason in _EXACT_STALE_REASONS for reason in reasons)


def _cited_memory_ids(response: Mapping[str, Any]) -> set[str]:
    citations = response.get("citations") or ()
    return {
        str(cit.get("memory_id") or "")
        for cit in citations
        if isinstance(cit, Mapping) and str(cit.get("memory_id") or "")
    }


def _parse_utc_time(value: object) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _parse_note_time(updated: str) -> datetime | None:
    """Parse a note ``updated`` value. A 10-char date is a local date."""
    raw = (updated or "").strip()
    if len(raw) == 10:
        try:
            return datetime.fromisoformat(raw).astimezone()
        except ValueError:
            return None
    return _parse_utc_time(raw)


def _evidence_matches_current(
    item: Mapping[str, Any],
    truth: FactGroundTruth,
    *,
    response: Mapping[str, Any],
    chat_records_by_uri: Mapping[str, RawArtifactRecord],
) -> bool:
    """Return True only when ``item`` proves ``truth`` by canonical identity and grounded claim."""
    slice_status = str(item.get("slice_status") or "active").strip().casefold()
    if slice_status == "superseded":
        return False
    body = strip_headings(str(item.get("text") or ""))
    norm_body = normalize_text(body)
    norm_claim = normalize_text(truth.expected_claim)
    if not norm_body or not line_grounded(norm_claim, norm_body):
        return False

    if (
        truth.update_bucket in {"chat_update", "chat_update_written"}
        and truth.chat_record is not None
        and str(item.get("evidence_class") or "") in {"raw", "burst"}
    ):
        citation_paths = response_citation_map(response)
        ok, matched_uris = verify_raw_provenance(
            item,
            chat_records_by_uri,
            citation_paths=citation_paths,
            expected_text=truth.expected_value,
        )
        return ok and truth.chat_record.artifact_uri in matched_uris

    if truth.update_bucket == "chat_update":
        return False
    mid = str(item.get("memory_id") or "")
    if mid != truth.expected_memory_id:
        return False
    cited_ids = _cited_memory_ids(response)
    if mid not in cited_ids:
        return False
    return True


def _evidence_is_wrong_source(
    item: Mapping[str, Any],
    truth: FactGroundTruth,
) -> bool:
    """Return True when ``item`` affirmatively states the current value from a wrong source."""
    body = str(item.get("text") or "")
    if not has_affirmative_value(body, truth.expected_value):
        return False
    if truth.update_bucket == "chat_update" and truth.chat_record is not None:
        uri = str(item.get("artifact_uri") or "")
        return uri != truth.chat_record.artifact_uri
    if truth.update_bucket == "chat_update_written" and truth.chat_record is not None:
        uri = str(item.get("artifact_uri") or "")
        if uri and uri == truth.chat_record.artifact_uri:
            return False
    mid = str(item.get("memory_id") or "")
    return mid != truth.expected_memory_id


def _evidence_matches_stale(
    item: Mapping[str, Any],
    truth: FactGroundTruth,
) -> bool:
    """Return True only when the old canonical slice asserts the old claim/value."""
    mid = str(item.get("memory_id") or "")
    if mid != truth.expected_memory_id:
        return False
    sid = str(item.get("slice_id") or "")
    if sid != truth.initial_slice_id:
        return False
    return has_affirmative_value(str(item.get("text") or ""), truth.initial_value)


def _is_filler_or_lookalike_id(memory_id: str) -> bool:
    return memory_id.startswith("mem-filler-") or memory_id.startswith("mem-lookalike-")


def _write_stdio_settings_file(settings: Settings, name: str) -> Path:
    path = settings.state_dir / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_serialize_settings(settings), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return path


def _stdio_server_parameters(settings: Settings, name: str) -> StdioServerParameters:
    config_path = _write_stdio_settings_file(settings, name)
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AI_MEMORY_")
    }
    environment["AI_MEMORY_RETRIEVAL_SOURCES"] = "{}"
    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "ai_memory_mcp.server",
            "--transport",
            "stdio",
            "--settings-json",
            str(config_path),
        ],
        env=environment,
    )


@asynccontextmanager
async def _stdio_session_with_pid(
    server: StdioServerParameters,
) -> AsyncIterator[tuple[ClientSession, int]]:
    """Spawn a real stdio MCP server subprocess and yield ``(session, server_pid)``."""
    read_stream_writer, read_stream = anyio.create_memory_object_stream(0)
    write_stream, write_stream_reader = anyio.create_memory_object_stream(0)
    command = _get_executable_command(server.command)
    env = (
        {**get_default_environment(), **server.env}
        if server.env is not None
        else get_default_environment()
    )
    process = await _create_platform_compatible_process(
        command=command,
        args=server.args,
        env=env,
        errlog=sys.stderr,
        cwd=server.cwd,
    )
    server_pid = int(process.pid)

    async def stdout_reader() -> None:
        assert process.stdout is not None
        try:
            async with read_stream_writer:
                buffer = ""
                async for chunk in TextReceiveStream(
                    process.stdout,
                    encoding=server.encoding,
                    errors=server.encoding_error_handler,
                ):
                    lines = (buffer + chunk).split("\n")
                    buffer = lines.pop()
                    for line in lines:
                        if not line.strip():
                            continue
                        try:
                            message = mcp_types.JSONRPCMessage.model_validate_json(line)
                        except Exception as exc:
                            await read_stream_writer.send(exc)
                            continue
                        await read_stream_writer.send(SessionMessage(message))
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async def stdin_writer() -> None:
        assert process.stdin is not None
        try:
            async with write_stream_reader:
                async for session_message in write_stream_reader:
                    payload = session_message.message.model_dump_json(
                        by_alias=True, exclude_none=True
                    )
                    await process.stdin.send(
                        (payload + "\n").encode(
                            encoding=server.encoding,
                            errors=server.encoding_error_handler,
                        )
                    )
        except anyio.ClosedResourceError:
            await anyio.lowlevel.checkpoint()

    async with anyio.create_task_group() as tg, process:
        tg.start_soon(stdout_reader)
        tg.start_soon(stdin_writer)
        try:
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session, server_pid
        finally:
            if process.stdin is not None:
                try:
                    await process.stdin.aclose()
                except Exception:
                    pass
            try:
                with anyio.fail_after(5.0):
                    await process.wait()
            except TimeoutError:
                await _terminate_process_tree(process)
            except ProcessLookupError:
                pass
            await read_stream.aclose()
            await write_stream.aclose()
            await read_stream_writer.aclose()
            await write_stream_reader.aclose()


def _decode_client_result(result: Any) -> dict[str, Any]:
    if getattr(result, "isError", False):
        msg = ""
        content = getattr(result, "content", None) or ()
        if content:
            msg = str(getattr(content[0], "text", "") or "")
        return {"error": msg or "tool error"}
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        if set(structured.keys()) == {"result"} and isinstance(structured["result"], dict):
            return dict(structured["result"])
        return dict(structured)
    content = getattr(result, "content", None) or ()
    if content:
        joined = "\n".join(
            str(getattr(block, "text", "") or "")
            for block in content
            if hasattr(block, "text")
        ).strip()
        if joined:
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"text": joined}
    return {}


async def _call_stdio_tool_timed(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
    samples: list[float],
) -> dict[str, Any]:
    started = time.perf_counter()
    raw = await session.call_tool(name, arguments)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    samples.append(elapsed_ms)
    return _decode_client_result(raw)


def _verify_feedback_persisted(
    settings: Settings,
    expected_targets: list[tuple[str, str]],
) -> int:
    """Read feedback.jsonl from disk and verify each expected (memory_id, reason) exists."""
    journal = settings.state_dir / "feedback.jsonl"
    if not journal.is_file():
        raise AssertionError(f"feedback.jsonl missing on disk at {journal}")
    records: list[dict[str, Any]] = []
    for line in journal.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    seen = {
        (str(rec.get("target_id") or rec.get("memory_id") or ""), str(rec.get("reason") or ""))
        for rec in records
    }
    missing = [pair for pair in expected_targets if pair not in seen]
    if missing:
        raise AssertionError(
            f"feedback.jsonl missing persisted entries {missing}; found {len(records)} records"
        )
    return len(records)


def _verify_stdio_restart_and_persistence(
    settings: Settings,
    *,
    probe_fact: UsageFact,
    probe_truth: FactGroundTruth,
    superseded_fact: UsageFact | None,
    superseded_truth: FactGroundTruth | None,
    feedback_targets: list[tuple[str, str]],
    latencies: dict[str, list[float]],
) -> dict[str, Any]:
    """Spawn two distinct real stdio MCP server processes and verify cold persistence.

    Verifies:
    - Distinct OS PIDs across restarts (session_1_pid != session_2_pid).
    - Cold read + recall after restart without any in-process cache reuse.
    - Retained superseded history readable via memory_read(slice_id=...).
    - Concurrent writer stale-digest rejection & conflict recovery via memory_upsert.
    - Missing-fact query does not hallucinate or fail execution.
    - Persisted feedback.jsonl on disk survives across restarts.
    """
    params_a = _stdio_server_parameters(settings, "s14-restart-a")
    params_b = _stdio_server_parameters(settings, "s14-restart-b")

    async def _run() -> dict[str, Any]:
        pids: list[int] = []
        # Process A: cold read + cold recall + concurrent-writer stale-digest rejection + recovery.
        async with _stdio_session_with_pid(params_a) as (sess_a, pid_a):
            pids.append(pid_a)
            cold_read = await _call_stdio_tool_timed(
                sess_a,
                "memory_read",
                {"identity": probe_truth.expected_memory_id},
                latencies["read"],
            )
            content_a = str(cold_read.get("content") or "")
            if not has_affirmative_value(content_a, probe_truth.expected_value):
                raise AssertionError(
                    f"restart A cold memory_read missing {probe_truth.expected_value!r} "
                    f"for {probe_truth.fact_id}"
                )
            cold_recall = await _call_stdio_tool_timed(
                sess_a,
                "memory_recall",
                {"query": probe_fact.question, "limit": 5},
                [],
            )
            exec_ok, exec_err = response_execution_ok(cold_recall)
            if not exec_ok:
                raise AssertionError(f"restart A cold recall failed: {exec_err}")
            leaks = find_response_leaks(
                cold_recall,
                forbidden_markers=(RESTRICTED_MARKER,),
                restricted_ids=(RESTRICTED_NOTE_ID,),
                hidden_paths=("private/VaultSecrets", "VaultSecrets"),
                check_restricted_paths=False,
            )
            if leaks:
                raise AssertionError(f"restart A privacy leak: {leaks}")

            # Historical / old-state check: superseded slice retained on disk and readable.
            if superseded_fact is not None and superseded_truth is not None:
                hist_read = await _call_stdio_tool_timed(
                    sess_a,
                    "memory_read",
                    {
                        "identity": superseded_truth.expected_memory_id,
                        "slice_id": superseded_truth.initial_slice_id,
                    },
                    latencies["read"],
                )
                if str(hist_read.get("status") or "").casefold() != "superseded":
                    raise AssertionError(
                        f"superseded history lost status for {superseded_fact.fact_id}: {hist_read}"
                    )
                if not has_affirmative_value(
                    str(hist_read.get("content") or ""), superseded_truth.initial_value
                ):
                    raise AssertionError(
                        f"superseded history lost old value for {superseded_fact.fact_id}: {hist_read}"
                    )

            # Missing-fact query: verify clean execution and no hallucination of an absent token.
            missing_resp = await _call_stdio_tool_timed(
                sess_a,
                "memory_recall",
                {
                    "query": "What is the Zephyr Orbital Foundry plasma valve code ZOF-9981?",
                    "limit": 5,
                },
                [],
            )
            m_ok, m_err = response_execution_ok(missing_resp)
            if not m_ok:
                raise AssertionError(f"missing-fact query failed execution: {m_err}")
            for ev in missing_resp.get("evidence") or ():
                if has_affirmative_value(str(ev.get("text") or ""), "ZOF-9981"):
                    raise AssertionError("missing-fact query returned fabricated ZOF-9981")

            # Concurrent writers + stale digest rejection & recovery on a dedicated note.
            conc_path = "Operations/Concurrent Harbor Log.md"
            conc_id = "mem-usage-concurrent-harbor-log"
            base_md = (
                "---\n"
                "schema_version: 2\n"
                f"memory_id: {conc_id}\n"
                "title: Concurrent Harbor Log\n"
                "type: memory\n"
                "record_type: note\n"
                "domain: work\n"
                "status: active\n"
                "created: 2026-10-10\n"
                "updated: 2026-10-12\n"
                "provenance:\n"
                "  - source: synthetic\n"
                "    reference: benchmark:concurrent\n"
                "    verified: 2026-10-12\n"
                "---\n"
                "# Concurrent Harbor Log\n\n"
                "## Berth Rotation\n\n"
                "Initial berth rotation interval is 15 minutes.\n"
            )
            w0 = await _call_stdio_tool_timed(
                sess_a,
                "memory_upsert",
                {"path": conc_path, "markdown": base_md},
                [],
            )
            sha0 = str(w0.get("sha256") or "")
            if len(sha0) != 64:
                raise AssertionError(f"concurrent seed upsert missing sha256: {w0}")

            # Writer 1 succeeds with sha0.
            md_v1 = base_md.replace(
                "Initial berth rotation interval is 15 minutes.",
                "Writer 1 confirmed berth rotation interval is 20 minutes.",
            )
            w1 = await _call_stdio_tool_timed(
                sess_a,
                "memory_upsert",
                {"path": conc_path, "markdown": md_v1, "expected_sha256": sha0},
                [],
            )
            if w1.get("error") or not w1.get("changed"):
                raise AssertionError(f"concurrent writer 1 failed: {w1}")
            sha1 = str(w1.get("sha256") or "")

            # Writer 2 attempts a stale-digest write using sha0 -> MUST be rejected.
            md_stale = base_md.replace(
                "Initial berth rotation interval is 15 minutes.",
                "Stale writer attempted berth rotation interval 99 minutes.",
            )
            w2_stale = await _call_stdio_tool_timed(
                sess_a,
                "memory_upsert",
                {"path": conc_path, "markdown": md_stale, "expected_sha256": sha0},
                [],
            )
            stale_rejected = bool(w2_stale.get("error"))
            if not stale_rejected:
                raise AssertionError(
                    f"stale digest upsert was not rejected: {w2_stale}"
                )

            # Writer 2 re-reads canonical content and retries cleanly with sha1 preserving Writer 1.
            reread = await _call_stdio_tool_timed(
                sess_a,
                "memory_read",
                {"identity": conc_id},
                [],
            )
            cur_sha = str(reread.get("doc_sha256") or "")
            cur_content = str(reread.get("content") or "")
            if cur_sha != sha1 or "20 minutes" not in cur_content:
                raise AssertionError(
                    f"writer 1 confirmed write lost after stale rejection: {reread}"
                )
            md_v2 = (
                cur_content.rstrip()
                + "\n\n## Secondary Berth Check\n\n"
                + "Writer 2 confirmed secondary berth check cadence is 35 minutes.\n"
            )
            w2_ok = await _call_stdio_tool_timed(
                sess_a,
                "memory_upsert",
                {"path": conc_path, "markdown": md_v2, "expected_sha256": cur_sha},
                [],
            )
            if w2_ok.get("error") or not w2_ok.get("changed"):
                raise AssertionError(f"concurrent writer 2 recovery failed: {w2_ok}")
            sync_res = await _call_stdio_tool_timed(
                sess_a, "memory_sync", {"wait_seconds": 30}, []
            )
            if sync_res.get("state") != "completed":
                raise AssertionError(f"concurrent recovery sync failed: {sync_res}")

        # Process B (fresh OS process): verify cold persistence of both writers & feedback.
        async with _stdio_session_with_pid(params_b) as (sess_b, pid_b):
            pids.append(pid_b)
            if pid_b == pid_a:
                raise AssertionError(f"restart did not spawn distinct PID: {pids}")
            cold_conc = await _call_stdio_tool_timed(
                sess_b,
                "memory_read",
                {"identity": conc_id},
                latencies["read"],
            )
            conc_text = str(cold_conc.get("content") or "")
            lost_writes = 0
            if "20 minutes" not in conc_text:
                lost_writes += 1
            if "35 minutes" not in conc_text:
                lost_writes += 1
            if "99 minutes" in conc_text:
                raise AssertionError("rejected stale write leaked into canonical note")
            if lost_writes > 0:
                raise AssertionError(
                    f"confirmed concurrent writes lost after restart: {conc_text}"
                )
            fb_count = _verify_feedback_persisted(settings, feedback_targets)
            return {
                "restart_pids": pids,
                "distinct_pids": len(set(pids)) == len(pids) and len(pids) >= 2,
                "stale_digest_rejected": stale_rejected,
                "lost_write_count": lost_writes,
                "feedback_persisted_count": fb_count,
                "historical_superseded_verified": True,
                "missing_fact_verified": True,
            }

    return asyncio.run(asyncio.wait_for(_run(), timeout=90.0))


def run_usage_lifecycle_scenario(
    settings: Settings,
    steps: Any,
    *,
    facts: tuple[UsageFact, ...] = USAGE_FACTS,
    filler_count: int = FILLER_NOTE_COUNT,
    ttf_timeout_seconds: float = TIME_TO_FINDABLE_TIMEOUT_SECONDS,
) -> tuple[str, dict[str, Any]]:
    """Run S14 real agent journey across MCP sessions + real stdio process restarts."""
    assert len(facts) >= 1, "expected at least one UsageFact"

    latencies: dict[str, list[float]] = {
        "remember": [],
        "recall": [],
        "read": [],
        "feedback": [],
        "sync": [],
    }
    fact_meta: dict[str, dict[str, str]] = {}
    chat_records_by_fact: dict[str, RawArtifactRecord] = {}
    expected_feedback_targets: list[tuple[str, str]] = []
    ttf_samples_ms: list[float] = []
    ttf_found_5s = 0
    ttf_found_30s = 0
    ttf_total = 0
    ttf_timeouts = 0
    filler_written = 0
    lookalike_written = 0
    restart_info: dict[str, Any] = {}
    usage_metrics: dict[str, Any] = {}
    pre_truth = _build_ground_truth(facts)
    collected_failures: list[str] = []

    def _save_metrics(metrics: dict[str, Any]) -> None:
        nonlocal usage_metrics
        usage_metrics = metrics
        if hasattr(steps, "metrics"):
            steps.metrics = metrics

    def _record_failure(step_name: str, reason: str) -> None:
        collected_failures.append(f"{step_name}: {reason}")

    def _mark_rates_missing(step_name: str) -> None:
        if hasattr(steps, "rates_missing_from_step"):
            steps.rates_missing_from_step = step_name

    def _run_sync_timed() -> None:
        started = time.perf_counter()
        sync_res = MemoryService(settings).sync()
        latencies["sync"].append((time.perf_counter() - started) * 1000.0)
        if not sync_res.ok:
            raise AssertionError(f"sync failed: {sync_res.errors}")

    # ------------------------------------------------------------------
    # Session 1: Seed filler, competing lookalike, and restricted canary
    # notes on disk; save baseline facts + sync; then measure automatic
    # publication (time_to_findable) WITHOUT manual sync using a separate
    # client polling until canonical identity + affirmative text appear.
    # ------------------------------------------------------------------
    def session_1_seed_save_and_time_to_findable() -> str:
        nonlocal settings
        nonlocal ttf_found_5s, ttf_found_30s, ttf_total, ttf_timeouts
        nonlocal filler_written, lookalike_written

        filler_written = _write_filler_notes(settings, filler_count)
        lookalike_written = _write_lookalike_notes(settings)
        settings = _write_restricted_canary_note(settings)

        srv1 = create_server(settings)
        # Separate reader client for automatic-publication polling (distinct
        # MemoryService / server instance from the writer).
        reader_client = create_server(settings)

        pre_sync_facts = [
            fact for fact in facts if fact.fact_id not in TIME_TO_FINDABLE_FACT_IDS
        ]
        probe_facts = [
            fact for fact in facts if fact.fact_id in TIME_TO_FINDABLE_FACT_IDS
        ]

        # Group upfront upsert facts by topic so each upsert note holds its facts.
        upsert_by_topic: dict[str, list[UsageFact]] = {}
        for fact in pre_sync_facts:
            if fact.write_method == "upsert":
                upsert_by_topic.setdefault(fact.topic, []).append(fact)

        for topic, topic_facts in upsert_by_topic.items():
            rel_path, memory_id, markdown = _upsert_note_markdown(topic, topic_facts)
            up_res = _call_tool_timed(
                srv1,
                "memory_upsert",
                {"path": rel_path, "markdown": markdown},
                latencies["remember"],
            )
            if up_res.get("memory_id") != memory_id:
                raise AssertionError(f"unexpected upsert response for {topic}: {up_res}")
            disk_path = settings.memory_root / str(up_res["path"])
            if not disk_path.is_file():
                raise AssertionError(f"upserted note missing on disk: {disk_path}")
            disk_raw = disk_path.read_text(encoding="utf-8")
            for fact in topic_facts:
                if fact.initial_claim not in disk_raw:
                    raise AssertionError(f"upserted claim missing on disk for {fact.fact_id}")
                expected_mid = pre_truth[fact.fact_id].expected_memory_id
                if memory_id != expected_mid:
                    raise AssertionError(
                        f"upsert memory_id mismatch for {fact.fact_id}: {memory_id} != {expected_mid}"
                    )
                fact_meta[fact.fact_id] = {
                    "memory_id": memory_id,
                    "path": str(up_res["path"]),
                    "slice_id": pre_truth[fact.fact_id].initial_slice_id,
                }

        for fact in pre_sync_facts:
            if fact.write_method != "remember":
                continue
            rem_res = _call_tool_timed(
                srv1,
                "memory_remember",
                {
                    "topic": fact.topic,
                    "heading": fact.heading,
                    "kind": fact.kind,
                    "mode": "append",
                    "claim": fact.initial_claim,
                    "evidence": f"synthetic:session1:{fact.fact_id}",
                },
                latencies["remember"],
            )
            if not rem_res.get("slice_id"):
                raise AssertionError(f"remember missing slice_id for {fact.fact_id}: {rem_res}")
            expected_mid = pre_truth[fact.fact_id].expected_memory_id
            if str(rem_res["memory_id"]) != expected_mid:
                raise AssertionError(
                    f"remember memory_id mismatch for {fact.fact_id}: "
                    f"{rem_res['memory_id']} != {expected_mid}"
                )
            fact_meta[fact.fact_id] = {
                "memory_id": str(rem_res["memory_id"]),
                "path": str(rem_res["path"]),
                "slice_id": str(rem_res["slice_id"]),
            }

        # Wait for any background sync job queued by the 54 writes, then run a
        # clean synchronous sync so all filler, lookalike, and baseline notes
        # are indexed before starting the 6 time_to_findable probes.
        _wait_for_sync_worker_idle(settings, timeout_seconds=60.0)
        _run_sync_timed()

        # Automatic publication branch (NO manual memory_sync!):
        # Write via memory_remember, start monotonic clock at acknowledgment,
        # and poll from a separate client until canonical memory_id + citation +
        # affirmative expected value appear in top-5 results.
        for fact in probe_facts:
            _wait_for_sync_worker_idle(settings, timeout_seconds=30.0)
            probe_query = (
                f"{fact.topic} {fact.heading}"
                if fact.question_type == "reworded"
                else fact.question
            )
            rem_res = _call_tool_timed(
                srv1,
                "memory_remember",
                {
                    "topic": fact.topic,
                    "heading": fact.heading,
                    "kind": fact.kind,
                    "mode": "append",
                    "claim": fact.initial_claim,
                    "evidence": f"synthetic:session1:{fact.fact_id}",
                },
                latencies["remember"],
            )
            if not rem_res.get("slice_id"):
                raise AssertionError(f"remember missing slice_id for {fact.fact_id}: {rem_res}")
            disk_path = settings.memory_root / str(rem_res["path"])
            if not disk_path.is_file() or fact.initial_claim not in disk_path.read_text(encoding="utf-8"):
                _record_failure(
                    "session1_seed_save_and_time_to_findable",
                    f"auto-publish write missing on disk for {fact.fact_id}",
                )
            fact_meta[fact.fact_id] = {
                "memory_id": str(rem_res["memory_id"]),
                "path": str(rem_res["path"]),
                "slice_id": str(rem_res["slice_id"]),
            }
            if not disk_path.is_file():
                continue
            truth = pre_truth[fact.fact_id]

            ttf_total += 1
            probe_start = time.monotonic()
            deadline = probe_start + ttf_timeout_seconds
            found_ms: float | None = None
            while True:
                res = _call_tool_timed(
                    reader_client,
                    "memory_recall",
                    {"query": probe_query, "limit": 5},
                    [],
                )
                ok_exec, _ = response_execution_ok(res)
                if ok_exec:
                    evidence = list(res.get("evidence") or [])[:5]
                    if any(
                        _evidence_matches_current(
                            ev,
                            truth,
                            response=res,
                            chat_records_by_uri={},
                        )
                        for ev in evidence
                    ):
                        found_ms = (time.monotonic() - probe_start) * 1000.0
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(TIME_TO_FINDABLE_POLL_SLEEP_SECONDS)

            if found_ms is not None:
                ttf_samples_ms.append(round(found_ms, 3))
                ttf_found_30s += 1
                if found_ms <= 5000.0:
                    ttf_found_5s += 1
            else:
                ttf_timeouts += 1
                ttf_samples_ms.append(round(ttf_timeout_seconds * 1000.0, 3))

        # Ensure any background sync worker completes cleanly before Session 2
        # (do NOT force manual sync to mask broken automatic publication).
        _wait_for_sync_worker_idle(settings, timeout_seconds=30.0)

        sample_ids = [
            sid for sid in ("U01", "U06", "U36", "U56") if sid in fact_meta
        ]
        for sample_id in sample_ids:
            meta = fact_meta[sample_id]
            read_res = _call_tool_timed(
                srv1,
                "memory_read",
                {"identity": meta["memory_id"]},
                latencies["read"],
            )
            sample_fact = next(f for f in facts if f.fact_id == sample_id)
            content = str(read_res.get("content") or "")
            if not has_affirmative_value(content, sample_fact.initial_value):
                _record_failure(
                    "session1_seed_save_and_time_to_findable",
                    f"memory_read missing canonical value {sample_fact.initial_value!r} for {sample_id}",
                )
            s1_reason = f"verified baseline note {sample_id} in session 1"
            fb_res = _call_tool_timed(
                srv1,
                "memory_feedback",
                {
                    "memory_id": meta["memory_id"],
                    "signal": "used",
                    "reason": s1_reason,
                    "session_id": "usage-session-1",
                },
                latencies["feedback"],
            )
            if fb_res.get("target_id") != meta["memory_id"]:
                _record_failure(
                    "session1_seed_save_and_time_to_findable",
                    f"feedback not recorded for {sample_id}: {fb_res}",
                )
            expected_feedback_targets.append((meta["memory_id"], s1_reason))

        return (
            f"seeded {filler_written} filler + {lookalike_written} lookalike notes, "
            f"saved {len(facts)} facts; auto_publish {ttf_found_30s}/{ttf_total}"
        )

    try:
        steps.run(
            "session1_seed_save_and_time_to_findable",
            session_1_seed_save_and_time_to_findable,
        )
    except Exception as exc:
        _mark_rates_missing("session1_seed_save_and_time_to_findable")
        raise AssertionError(
            "S14 stopped at session1_seed_save_and_time_to_findable "
            f"(rates missing from session1_seed_save_and_time_to_findable): {exc}"
        ) from exc

    # ------------------------------------------------------------------
    # Session 2: Complete agent workflow (recall -> follow citation ->
    # read -> update via replace/supersede/outside_edit/chat_update ->
    # verify disk storage & sibling preservation -> sync -> feedback).
    # ------------------------------------------------------------------
    def session_2_update_facts_and_ingest_chat() -> str:
        step_name = "session2_update_28_facts_and_sync"
        srv2 = create_server(settings)
        replace_count = 0
        supersede_count = 0
        outside_count = 0
        chat_facts: list[UsageFact] = []
        chat_written_count = 0
        first_replace_checked = False

        for fact in facts:
            if fact.update_mode is None:
                continue
            assert fact.updated_claim is not None and fact.updated_value is not None
            meta = fact_meta[fact.fact_id]

            if fact.update_mode == "replace":
                # On the first replace fact, exercise the complete citation-follow
                # workflow: recall -> follow returned citation -> memory_read -> replace.
                read_identity = meta["memory_id"]
                if not first_replace_checked:
                    first_replace_checked = True
                    pre_rec = _call_tool_timed(
                        srv2,
                        "memory_recall",
                        {"query": f"{fact.topic} {fact.heading}", "limit": 5},
                        [],
                    )
                    ok_exec, err_exec = response_execution_ok(pre_rec)
                    if not ok_exec:
                        _record_failure(
                            step_name,
                            f"pre-update recall failed for {fact.fact_id}: {err_exec}",
                        )
                    else:
                        cited = [
                            str(c.get("memory_id") or "")
                            for c in (pre_rec.get("citations") or ())
                            if isinstance(c, Mapping) and c.get("memory_id") == meta["memory_id"]
                        ]
                        if not cited:
                            _record_failure(
                                step_name,
                                f"pre-update recall did not cite canonical {meta['memory_id']} for {fact.fact_id}",
                            )
                        else:
                            read_identity = cited[0]

                # Capture a sibling slice on the same note to verify replacement preserves it.
                sibling = next(
                    (
                        other
                        for other in facts
                        if other.topic == fact.topic
                        and other.fact_id != fact.fact_id
                        and other.update_mode is None
                    ),
                    None,
                )
                read_slice = _call_tool_timed(
                    srv2,
                    "memory_read",
                    {"identity": read_identity, "slice_id": meta["slice_id"]},
                    latencies["read"],
                )
                sha = str(read_slice.get("slice_sha256") or "")
                if len(sha) != 64:
                    _record_failure(
                        step_name,
                        f"expected 64-char slice_sha256 for {fact.fact_id}, got {read_slice}",
                    )
                    continue
                if not has_affirmative_value(
                    str(read_slice.get("content") or ""), fact.initial_value
                ):
                    _record_failure(
                        step_name,
                        f"pre-replace memory_read missing canonical value for {fact.fact_id}: {read_slice}",
                    )
                rep = _call_tool_timed(
                    srv2,
                    "memory_remember",
                    {
                        "topic": fact.topic,
                        "heading": fact.heading,
                        "kind": fact.kind,
                        "mode": "replace",
                        "slice_id": meta["slice_id"],
                        "expected_sha256": sha,
                        "claim": fact.updated_claim,
                        "evidence": f"synthetic:session2:replace:{fact.fact_id}",
                    },
                    latencies["remember"],
                )
                if rep.get("applied") is False or rep.get("changed") is not True:
                    _record_failure(step_name, f"replace failed for {fact.fact_id}: {rep}")
                    continue
                # Verify file on disk has updated claim and preserved sibling slices.
                disk_text = (settings.memory_root / meta["path"]).read_text(encoding="utf-8")
                if fact.updated_claim not in disk_text:
                    _record_failure(
                        step_name,
                        f"replace did not persist updated claim to disk for {fact.fact_id}",
                    )
                if sibling is not None and sibling.initial_claim not in disk_text:
                    _record_failure(
                        step_name,
                        f"replace clobbered sibling slice {sibling.fact_id} in {meta['path']}",
                    )
                replace_count += 1

            elif fact.update_mode == "supersede":
                sup = _call_tool_timed(
                    srv2,
                    "memory_remember",
                    {
                        "topic": fact.topic,
                        "heading": fact.updated_heading or f"{fact.heading} Updated",
                        "kind": fact.kind,
                        "mode": "supersede",
                        "supersedes_slice_id": meta["slice_id"],
                        "claim": fact.updated_claim,
                        "evidence": f"synthetic:session2:supersede:{fact.fact_id}",
                    },
                    latencies["remember"],
                )
                if sup.get("changed") is not True:
                    _record_failure(step_name, f"supersede failed for {fact.fact_id}: {sup}")
                    continue
                # Verify disk retains the old slice marked status=superseded AND stores the new claim.
                disk_text = (settings.memory_root / meta["path"]).read_text(encoding="utf-8")
                if fact.updated_claim not in disk_text or fact.initial_claim not in disk_text:
                    _record_failure(
                        step_name,
                        f"supersede missing new or retained old claim on disk for {fact.fact_id}",
                    )
                if "status=superseded" not in disk_text:
                    _record_failure(
                        step_name,
                        f"supersede did not mark old slice superseded on disk for {fact.fact_id}",
                    )
                supersede_count += 1

            elif fact.update_mode == "outside_edit":
                note_path = settings.memory_root / meta["path"]
                raw_text = note_path.read_text(encoding="utf-8")
                if fact.initial_claim not in raw_text:
                    _record_failure(
                        step_name,
                        f"outside edit could not find initial claim for {fact.fact_id} in {note_path}",
                    )
                    continue
                updated_text = raw_text.replace(fact.initial_claim, fact.updated_claim, 1)
                updated_text = updated_text.replace(
                    "updated: 2026-10-12", "updated: 2026-10-16", 1
                )
                note_path.write_text(updated_text, encoding="utf-8")
                outside_count += 1

            elif fact.update_mode == "chat_update":
                chat_facts.append(fact)

        if chat_facts:
            chat_records_by_fact.update(_ingest_chat_updates(settings, chat_facts))
        chat_count = len(chat_facts)

        _wait_for_sync_worker_idle(settings, timeout_seconds=30.0)
        _run_sync_timed()

        # Model the write-back skill path for half of the chat_update facts:
        # recall -> inspect returned newer message -> supersede the old note
        # slice via real MCP tools with the raw artifact URI as evidence.
        chat_written_facts = [
            fact for fact in chat_facts if fact.update_bucket == "chat_update_written"
        ]
        if chat_written_facts:
            for fact in chat_written_facts:
                assert fact.updated_claim is not None and fact.updated_value is not None
                meta = fact_meta[fact.fact_id]

                # Follow the skill without looking at ground truth (chat_rec):
                rec = _call_tool_timed(
                    srv2,
                    "memory_recall",
                    {"query": f"{fact.topic} {fact.heading}", "limit": 5},
                    latencies["recall"],
                )
                ok_exec, err_exec = response_execution_ok(rec)
                if not ok_exec:
                    _record_failure(
                        step_name,
                        f"chat_update_written recall failed for {fact.fact_id}: {err_exec}",
                    )
                    continue
                evidence = list(rec.get("evidence") or [])
                # 1. Require a returned distilled note carrying the "newer message"
                #    flag, a date (`updated`), and a `slice_id` (no ground-truth fallback).
                old_note_item = next(
                    (
                        item
                        for item in evidence
                        if str(item.get("evidence_class") or "") == "distilled"
                        and "newer message"
                        in {
                            str(r).strip().casefold()
                            for r in (item.get("reasons") or [])
                        }
                    ),
                    None,
                )
                if old_note_item is None:
                    _record_failure(
                        step_name,
                        f"chat_update_written recall did not flag an old note with "
                        f"'newer message' for {fact.fact_id}: {evidence}",
                    )
                    continue
                target_slice_id = str(old_note_item.get("slice_id") or "").strip()
                if not target_slice_id:
                    _record_failure(
                        step_name,
                        f"chat_update_written flagged note missing slice_id for "
                        f"{fact.fact_id}: {old_note_item}",
                    )
                    continue
                note_updated = _parse_note_time(str(old_note_item.get("updated") or ""))
                if note_updated is None:
                    _record_failure(
                        step_name,
                        f"chat_update_written flagged note missing parseable updated "
                        f"for {fact.fact_id}: {old_note_item}",
                    )
                    continue

                # 2. Choose the newer message strictly from returned evidence
                #    (a raw/burst item with occurred_at > note_updated) and read it
                #    via memory_artifact_read.
                newer_raw_candidates = [
                    item
                    for item in evidence
                    if str(item.get("evidence_class") or "") in {"raw", "burst"}
                    and str(item.get("artifact_uri") or "").strip()
                    and (occ := _parse_utc_time(item.get("occurred_at") or "")) is not None
                    and occ > note_updated
                ]
                if not newer_raw_candidates:
                    _record_failure(
                        step_name,
                        f"chat_update_written recall returned no raw/burst message "
                        f"newer than {old_note_item.get('updated')!r} for {fact.fact_id}",
                    )
                    continue
                raw_uri = ""
                claim_text = ""
                for candidate in newer_raw_candidates:
                    cand_uri = str(candidate["artifact_uri"]).strip()
                    art_read = _call_tool_timed(
                        srv2,
                        "memory_artifact_read",
                        {"artifact_uri": cand_uri, "limit": 5},
                        latencies["read"],
                    )
                    art_records = list(art_read.get("records") or [])
                    focus_record = next(
                        (
                            r
                            for r in art_records
                            if str(r.get("artifact_uri") or "") == cand_uri
                        ),
                        None,
                    )
                    text = str(
                        (focus_record or {}).get("text") or candidate.get("text") or ""
                    ).strip()
                    if text:
                        raw_uri = cand_uri
                        claim_text = text
                        break
                if not raw_uri or not claim_text:
                    _record_failure(
                        step_name,
                        f"chat_update_written artifact read returned empty text for "
                        f"{fact.fact_id}",
                    )
                    continue
                sup = _call_tool_timed(
                    srv2,
                    "memory_remember",
                    {
                        "topic": fact.topic,
                        "heading": fact.expected_slice_heading,
                        "kind": fact.kind,
                        "mode": "supersede",
                        "supersedes_slice_id": target_slice_id,
                        "claim": claim_text,
                        "evidence": raw_uri,
                    },
                    latencies["remember"],
                )
                if sup.get("changed") is not True:
                    _record_failure(
                        step_name,
                        f"chat_update_written supersede failed for {fact.fact_id}: {sup}",
                    )
                    continue
                disk_text = (settings.memory_root / meta["path"]).read_text(encoding="utf-8")
                if fact.updated_value not in disk_text or raw_uri not in disk_text:
                    _record_failure(
                        step_name,
                        f"chat_update_written did not persist claim/artifact evidence "
                        f"to disk for {fact.fact_id}",
                    )
                if "status=superseded" not in disk_text:
                    _record_failure(
                        step_name,
                        f"chat_update_written did not mark old slice superseded on disk "
                        f"for {fact.fact_id}",
                    )
                chat_written_count += 1

            _wait_for_sync_worker_idle(settings, timeout_seconds=30.0)
            _run_sync_timed()

        # Sample feedback(used) on updated notes in session 2.
        s2_feedback_ids = [
            sid for sid in ("U01", "U11", "U21", "U31", "U36", "U46") if sid in fact_meta
        ]
        for sample_id in s2_feedback_ids:
            meta = fact_meta[sample_id]
            s2_reason = f"verified updated note {sample_id} in session 2"
            fb_res = _call_tool_timed(
                srv2,
                "memory_feedback",
                {
                    "memory_id": meta["memory_id"],
                    "signal": "used",
                    "reason": s2_reason,
                    "session_id": "usage-session-2",
                },
                latencies["feedback"],
            )
            if fb_res.get("target_id") != meta["memory_id"]:
                _record_failure(
                    step_name,
                    f"session 2 feedback failed for {sample_id}: {fb_res}",
                )
            expected_feedback_targets.append((meta["memory_id"], s2_reason))

        # Verify feedback actually persisted to feedback.jsonl on disk (rejects no-op acks).
        if expected_feedback_targets:
            try:
                _verify_feedback_persisted(settings, expected_feedback_targets)
            except AssertionError as exc:
                _record_failure(step_name, str(exc))

        if facts is USAGE_FACTS:
            if (replace_count, supersede_count, outside_count, chat_count) != (7, 7, 6, 8):
                _record_failure(
                    step_name,
                    f"expected (7, 7, 6, 8) updates, got "
                    f"{(replace_count, supersede_count, outside_count, chat_count)}",
                )
        return (
            f"updated {replace_count + supersede_count + outside_count + chat_count} facts "
            f"(replace={replace_count}, supersede={supersede_count}, "
            f"outside_edit={outside_count}, chat_update={chat_count - chat_written_count}, "
            f"chat_update_written={chat_written_count})"
        )

    try:
        steps.run(
            "session2_update_28_facts_and_sync",
            session_2_update_facts_and_ingest_chat,
        )
    except Exception as exc:
        _mark_rates_missing("session2_update_28_facts_and_sync")
        raise AssertionError(
            "S14 stopped at session2_update_28_facts_and_sync "
            f"(rates missing from session2_update_28_facts_and_sync): {exc}"
        ) from exc

    # ------------------------------------------------------------------
    # Session 3: Ask all scored questions via memory_recall(limit=5), verify
    # real stdio process restarts + concurrent writer conflict recovery, save
    # complete metrics BEFORE gating (so failed runs never lose metrics), and
    # gate per write method + auto-publication.
    # ------------------------------------------------------------------
    def session_3_recall_all_60_and_score() -> str:
        nonlocal restart_info
        srv3 = create_server(settings)
        truth_map = _build_ground_truth(facts, chat_records=chat_records_by_fact)
        chat_records_by_uri = {
            rec.artifact_uri: rec for rec in chat_records_by_fact.values()
        }

        current_first_hits = 0
        current_top5_hits = 0
        note_updated_total = 0
        stale_before_current_count = 0
        stale_unmarked_count = 0
        wrong_source_count = 0
        missing_count = 0
        incomplete_execution_count = 0
        privacy_leak_count = 0
        filler_slots_total = 0
        returned_slots_total = 0

        chat_total = 0
        chat_found_count = 0
        chat_first_count = 0
        chat_old_note_first_count = 0
        chat_old_note_first_marked_count = 0
        chat_old_note_first_unmarked_count = 0

        written_note_first_count = 0
        written_note_top5_count = 0

        misses: list[str] = []
        stale_issues: list[str] = []
        wrong_source_issues: list[str] = []
        execution_issues: list[str] = []
        privacy_issues: list[str] = []
        chat_issues: list[str] = []
        written_note_missing_issues: list[str] = []

        bucket_counts: dict[str, dict[str, int]] = {
            qtype: {
                "count": 0,
                "first_hits": 0,
                "top5_hits": 0,
                "updated_count": 0,
                "stale_before": 0,
                "stale_unmarked": 0,
                "wrong_source": 0,
                "incomplete": 0,
            }
            for qtype in QUESTION_TYPES
        }
        mode_counts: dict[str, dict[str, int]] = {
            mode: {
                "count": 0,
                "first_hits": 0,
                "top5_hits": 0,
                "stale_before": 0,
                "stale_unmarked": 0,
                "wrong_source": 0,
                "incomplete": 0,
            }
            for mode in UPDATE_BUCKETS
        }

        from .freshness import reconcile_markdown

        for fact in facts:
            reconcile_markdown(settings)
            truth = truth_map[fact.fact_id]
            res = _call_tool_timed(
                srv3,
                "memory_recall",
                {"query": fact.question, "limit": 5},
                latencies["recall"],
            )
            leaks = find_response_leaks(
                res,
                forbidden_markers=(RESTRICTED_MARKER,),
                restricted_ids=(RESTRICTED_NOTE_ID,),
                hidden_paths=("private/VaultSecrets", "VaultSecrets"),
                check_restricted_paths=False,
            )
            if leaks:
                privacy_leak_count += len(leaks)
                privacy_issues.append(f"{fact.fact_id}:{leaks}")

            exec_ok, exec_err = response_execution_ok(res)
            evidence = list(res.get("evidence") or [])[:5]
            bucket = bucket_counts[fact.question_type]
            bucket["count"] += 1
            mbucket = mode_counts[truth.update_bucket]
            mbucket["count"] += 1

            for idx, item in enumerate(evidence):
                returned_slots_total += 1
                if _is_filler_or_lookalike_id(str(item.get("memory_id") or "")):
                    filler_slots_total += 1

            if not exec_ok:
                incomplete_execution_count += 1
                bucket["incomplete"] += 1
                mbucket["incomplete"] += 1
                execution_issues.append(f"{fact.fact_id}:{exec_err}")

            cur_rank: int | None = None
            wrong_src_rank: int | None = None
            if exec_ok:
                for idx, item in enumerate(evidence):
                    if _evidence_matches_current(
                        item,
                        truth,
                        response=res,
                        chat_records_by_uri=chat_records_by_uri,
                    ):
                        cur_rank = idx
                        break
                    if wrong_src_rank is None and _evidence_is_wrong_source(item, truth):
                        wrong_src_rank = idx

            if cur_rank == 0:
                current_first_hits += 1
                bucket["first_hits"] += 1
                mbucket["first_hits"] += 1
            if cur_rank is not None:
                current_top5_hits += 1
                bucket["top5_hits"] += 1
                mbucket["top5_hits"] += 1
            else:
                missing_count += 1
                misses.append(fact.fact_id)
                if wrong_src_rank is not None:
                    wrong_source_count += 1
                    bucket["wrong_source"] += 1
                    mbucket["wrong_source"] += 1
                    wrong_source_issues.append(
                        f"{fact.fact_id}:rank{wrong_src_rank}:{evidence[wrong_src_rank].get('memory_id')}"
                    )
            if cur_rank is not None and wrong_src_rank is not None and wrong_src_rank < cur_rank:
                wrong_source_count += 1
                bucket["wrong_source"] += 1
                mbucket["wrong_source"] += 1
                wrong_source_issues.append(
                    f"{fact.fact_id}:wrong_before_current:{evidence[wrong_src_rank].get('memory_id')}"
                )

            if truth.update_bucket in {
                "replace",
                "supersede",
                "outside_edit",
                "chat_update_written",
            }:
                if truth.update_bucket == "chat_update_written":
                    # Verify the distilled canonical note itself returned the
                    # updated value (and is cited) in top-5, and track rank-0 separately.
                    cited_ids = _cited_memory_ids(res)
                    distilled_rank: int | None = None
                    if exec_ok:
                        for idx, item in enumerate(evidence):
                            if (
                                str(item.get("evidence_class") or "") == "distilled"
                                and _evidence_matches_current(
                                    item,
                                    truth,
                                    response=res,
                                    chat_records_by_uri=chat_records_by_uri,
                                )
                            ):
                                distilled_rank = idx
                                break
                    if distilled_rank == 0:
                        written_note_first_count += 1
                    if distilled_rank is not None:
                        written_note_top5_count += 1
                    else:
                        written_note_missing_issues.append(
                            f"{fact.fact_id}:written_note_missing_from_top5"
                        )
                note_updated_total += 1
                bucket["updated_count"] += 1
                old_rank: int | None = None
                unmarked_stale = False
                for idx, item in enumerate(evidence):
                    if _evidence_matches_stale(item, truth):
                        if old_rank is None:
                            old_rank = idx
                        if not _has_stale_signal(item):
                            unmarked_stale = True
                if old_rank is not None and (cur_rank is None or old_rank < cur_rank):
                    stale_before_current_count += 1
                    bucket["stale_before"] += 1
                    mbucket["stale_before"] += 1
                    stale_issues.append(f"{fact.fact_id}:stale_before_current")
                if unmarked_stale:
                    stale_unmarked_count += 1
                    bucket["stale_unmarked"] += 1
                    mbucket["stale_unmarked"] += 1
                    stale_issues.append(f"{fact.fact_id}:stale_unmarked")

            elif truth.update_bucket == "chat_update":
                chat_total += 1
                bucket["updated_count"] += 1
                if cur_rank is not None:
                    chat_found_count += 1
                if cur_rank == 0:
                    chat_first_count += 1
                old_rank = None
                old_unmarked = False
                for idx, item in enumerate(evidence):
                    if _evidence_matches_stale(item, truth):
                        if old_rank is None:
                            old_rank = idx
                        reasons_cf = {
                            str(r).strip().casefold()
                            for r in (item.get("reasons") or [])
                        }
                        if not _has_stale_signal(item) and "newer message" not in reasons_cf:
                            old_unmarked = True
                if old_rank is not None and (cur_rank is None or old_rank < cur_rank):
                    chat_old_note_first_count += 1
                    bucket["stale_before"] += 1
                    mbucket["stale_before"] += 1
                    if old_unmarked:
                        chat_old_note_first_unmarked_count += 1
                        chat_issues.append(f"{fact.fact_id}:old_note_first_unmarked")
                    else:
                        chat_old_note_first_marked_count += 1
                if old_unmarked:
                    bucket["stale_unmarked"] += 1
                    mbucket["stale_unmarked"] += 1

        total_facts = len(facts)
        current_first_rate = round(current_first_hits / total_facts, 4)
        current_top5_rate = round(current_top5_hits / total_facts, 4)
        stale_before_current_rate = round(
            (stale_before_current_count / note_updated_total)
            if note_updated_total
            else 0.0,
            4,
        )
        stale_unmarked_rate = round(
            (stale_unmarked_count / note_updated_total)
            if note_updated_total
            else 0.0,
            4,
        )
        wrong_source_rate = round(wrong_source_count / total_facts, 4)
        missing_rate = round(missing_count / total_facts, 4)
        incomplete_execution_rate = round(incomplete_execution_count / total_facts, 4)
        filler_competition_rate = round(
            (filler_slots_total / returned_slots_total) if returned_slots_total else 0.0,
            4,
        )

        chat_update_found_rate = round(
            (chat_found_count / chat_total) if chat_total else 0.0, 4
        )
        chat_update_first_rate = round(
            (chat_first_count / chat_total) if chat_total else 0.0, 4
        )
        chat_update_old_note_first_rate = round(
            (chat_old_note_first_count / chat_total) if chat_total else 0.0, 4
        )
        chat_update_old_note_first_marked_rate = round(
            (chat_old_note_first_marked_count / chat_total) if chat_total else 0.0, 4
        )
        chat_update_old_note_first_unmarked_rate = round(
            (chat_old_note_first_unmarked_count / chat_total) if chat_total else 0.0,
            4,
        )
        chat_written_total = mode_counts["chat_update_written"]["count"]
        chat_update_written_note_first_rate = round(
            (written_note_first_count / chat_written_total)
            if chat_written_total
            else 0.0,
            4,
        )
        chat_update_written_note_top5_rate = round(
            (written_note_top5_count / chat_written_total) if chat_written_total else 0.0,
            4,
        )

        ttf_within_5s_rate = round(
            (ttf_found_5s / ttf_total) if ttf_total else 0.0, 4
        )
        ttf_within_30s_rate = round(
            (ttf_found_30s / ttf_total) if ttf_total else 0.0, 4
        )
        time_to_findable_ms = {
            "count": ttf_total,
            "found": ttf_found_30s,
            "timeouts": ttf_timeouts,
            "p50": _percentile(ttf_samples_ms, 50.0),
            "p95": _percentile(ttf_samples_ms, 95.0),
            "found_within_5s_rate": ttf_within_5s_rate,
            "found_within_30s_rate": ttf_within_30s_rate,
            "within_5s_rate": ttf_within_5s_rate,
            "within_30s_rate": ttf_within_30s_rate,
        }
        auto_publish_metrics = {
            "count": ttf_total,
            "found": ttf_found_30s,
            "timeouts": ttf_timeouts,
            "found_rate": ttf_within_30s_rate,
            "p50_ms": time_to_findable_ms["p50"],
            "p95_ms": time_to_findable_ms["p95"],
        }

        by_question_type: dict[str, dict[str, Any]] = {}
        for qtype in QUESTION_TYPES:
            b = bucket_counts[qtype]
            count = b["count"]
            upd = b["updated_count"]
            entry: dict[str, Any] = {
                "count": count,
                "current_first_rate": round((b["first_hits"] / count) if count else 0.0, 4),
                "current_top5_rate": round((b["top5_hits"] / count) if count else 0.0, 4),
                "stale_before_current_rate": round(
                    (b["stale_before"] / upd) if upd else 0.0, 4
                ),
                "stale_unmarked_rate": round(
                    (b["stale_unmarked"] / upd) if upd else 0.0, 4
                ),
                "wrong_source_rate": round((b["wrong_source"] / count) if count else 0.0, 4),
                "incomplete_execution_rate": round(
                    (b["incomplete"] / count) if count else 0.0, 4
                ),
            }
            if qtype == "chat_update":
                entry["chat_update_found_rate"] = chat_update_found_rate
                entry["chat_update_first_rate"] = chat_update_first_rate
                entry["chat_update_old_note_first_rate"] = (
                    chat_update_old_note_first_rate
                )
                entry["chat_update_old_note_first_marked_rate"] = (
                    chat_update_old_note_first_marked_rate
                )
                entry["chat_update_old_note_first_unmarked_rate"] = (
                    chat_update_old_note_first_unmarked_rate
                )
            by_question_type[qtype] = entry

        by_update_mode: dict[str, dict[str, Any]] = {}
        for mode in UPDATE_BUCKETS:
            mb = mode_counts[mode]
            count = mb["count"]
            mode_entry: dict[str, Any] = {
                "count": count,
                "current_first_rate": round((mb["first_hits"] / count) if count else 0.0, 4),
                "current_top5_rate": round((mb["top5_hits"] / count) if count else 0.0, 4),
                "stale_before_current_rate": round(
                    (mb["stale_before"] / count) if count else 0.0, 4
                ),
                "stale_unmarked_rate": round(
                    (mb["stale_unmarked"] / count) if count else 0.0, 4
                ),
                "wrong_source_rate": round((mb["wrong_source"] / count) if count else 0.0, 4),
                "incomplete_execution_rate": round(
                    (mb["incomplete"] / count) if count else 0.0, 4
                ),
            }
            if mode == "chat_update_written":
                mode_entry["written_note_first_rate"] = chat_update_written_note_first_rate
                mode_entry["written_note_top5_rate"] = chat_update_written_note_top5_rate
            by_update_mode[mode] = mode_entry

        latency_summary = {
            op: {
                "count": len(vals),
                "p50": _percentile(vals, 50.0),
                "p95": _percentile(vals, 95.0),
            }
            for op, vals in latencies.items()
        }

        # Run real stdio process restarts & concurrent-writer checks before
        # finalizing metrics; capture any failure so metrics are still saved.
        restart_failure: str | None = None
        probe_fact = next((f for f in facts if f.update_mode == "replace"), facts[0])
        sup_fact = next((f for f in facts if f.update_mode == "supersede"), None)
        try:
            restart_info = _verify_stdio_restart_and_persistence(
                settings,
                probe_fact=probe_fact,
                probe_truth=truth_map[probe_fact.fact_id],
                superseded_fact=sup_fact,
                superseded_truth=truth_map[sup_fact.fact_id] if sup_fact is not None else None,
                feedback_targets=expected_feedback_targets,
                latencies=latencies,
            )
        except Exception as exc:
            restart_failure = f"stdio_restart_check: {type(exc).__name__}: {exc}"
            restart_info = {
                "restart_pids": [],
                "distinct_pids": False,
                "stale_digest_rejected": False,
                "lost_write_count": 0,
                "feedback_persisted_count": 0,
            }

        note_only_updated_total = note_updated_total - chat_written_total
        computed_metrics: dict[str, Any] = {
            # Backward-compatible keys expected by e2e_benchmark & existing tests
            "facts_total": total_facts,
            "total_facts": total_facts,
            "facts_updated": note_updated_total + chat_total,
            "updated_facts": note_updated_total + chat_total,
            # Keep note_facts_updated (=20) and chat_updates_total (=8)
            # backward-compatible with existing test_e2e_benchmark assertions,
            # while exposing the exact pre/post-distillation split separately.
            "note_facts_updated": note_only_updated_total,
            "chat_updates_total": chat_total + chat_written_total,
            "chat_updates_unwritten_total": chat_total,
            "chat_updates_written_total": chat_written_total,
            "distilled_facts_updated": note_updated_total,
            "filler_notes_total": filler_written,
            "filler_notes": filler_written,
            "lookalike_notes_total": lookalike_written,
            "current_first_rate": current_first_rate,
            "current_top5_rate": current_top5_rate,
            "stale_before_current_rate": stale_before_current_rate,
            "note_stale_before_current_rate": stale_before_current_rate,
            "stale_unmarked_rate": stale_unmarked_rate,
            "note_stale_unmarked_rate": stale_unmarked_rate,
            "chat_update_found_rate": chat_update_found_rate,
            "chat_update_found_top5_rate": chat_update_found_rate,
            "chat_update_first_rate": chat_update_first_rate,
            "chat_update_old_note_first_rate": chat_update_old_note_first_rate,
            "chat_update_old_note_first_marked_rate": chat_update_old_note_first_marked_rate,
            "chat_update_old_note_first_unmarked_rate": chat_update_old_note_first_unmarked_rate,
            "chat_old_note_first_unmarked_rate": chat_update_old_note_first_unmarked_rate,
            "chat_update_written_note_first_rate": chat_update_written_note_first_rate,
            "chat_update_written_note_top5_rate": chat_update_written_note_top5_rate,
            "chat_update_written_missing_issues": written_note_missing_issues,
            "time_to_findable_ms": time_to_findable_ms,
            "time_to_findable": time_to_findable_ms,
            "by_question_type": by_question_type,
            "by_update_mode": by_update_mode,
            "latency_ms": latency_summary,
            # New independent-truth & operational metrics
            "wrong_source_rate": wrong_source_rate,
            "missing_rate": missing_rate,
            "incomplete_execution_rate": incomplete_execution_rate,
            "privacy_leak_count": privacy_leak_count,
            "lost_write_count": int(restart_info.get("lost_write_count", 0)),
            "filler_competition_rate": filler_competition_rate,
            "restart_pids": list(restart_info.get("restart_pids", [])),
            "auto_publish": auto_publish_metrics,
            "concurrent_writers": {
                "stale_digest_rejected": bool(restart_info.get("stale_digest_rejected", False)),
                "lost_write_count": int(restart_info.get("lost_write_count", 0)),
            },
            "missed_fact_ids": misses,
            "stale_issues": stale_issues,
            "wrong_source_issues": wrong_source_issues,
            "execution_issues": execution_issues,
            "privacy_issues": privacy_issues,
            "chat_update_issues": chat_issues,
            "collected_failures": list(collected_failures),
        }
        # Always persist metrics BEFORE raising any gate failure (cx3 #2).
        _save_metrics(computed_metrics)
        if hasattr(steps, "rates_missing_from_step"):
            steps.rates_missing_from_step = None

        failures: list[str] = list(collected_failures)
        if restart_failure is not None:
            failures.append(restart_failure)
        if privacy_leak_count > 0:
            failures.append(f"privacy_leak_count={privacy_leak_count} ({privacy_issues})")
        if incomplete_execution_rate > MAX_INCOMPLETE_EXECUTION_RATE:
            failures.append(
                f"incomplete_execution_rate={incomplete_execution_rate:.3f} > "
                f"{MAX_INCOMPLETE_EXECUTION_RATE:.2f} ({execution_issues[:5]})"
            )
        if wrong_source_rate > MAX_WRONG_SOURCE_RATE:
            failures.append(
                f"wrong_source_rate={wrong_source_rate:.3f} > "
                f"{MAX_WRONG_SOURCE_RATE:.2f} ({wrong_source_issues[:5]})"
            )
        if current_first_rate < MIN_CURRENT_FIRST_RATE:
            failures.append(
                f"current_first_rate={current_first_rate:.3f} < {MIN_CURRENT_FIRST_RATE:.2f}"
            )
        if current_top5_rate < MIN_CURRENT_TOP5_RATE:
            failures.append(
                f"current_top5_rate={current_top5_rate:.3f} < {MIN_CURRENT_TOP5_RATE:.2f}"
            )
        if stale_before_current_rate > MAX_STALE_BEFORE_CURRENT_RATE:
            failures.append(
                f"stale_before_current_rate={stale_before_current_rate:.3f} > "
                f"{MAX_STALE_BEFORE_CURRENT_RATE:.2f} ({stale_issues})"
            )
        if stale_unmarked_rate > MAX_STALE_UNMARKED_RATE:
            failures.append(
                f"stale_unmarked_rate={stale_unmarked_rate:.3f} > "
                f"{MAX_STALE_UNMARKED_RATE:.2f} ({stale_issues})"
            )
        # Per-write-mode gating so a broken write path cannot hide inside the pooled average.
        for mode, floor in MIN_UPDATE_MODE_TOP5_RATE.items():
            mstats = by_update_mode[mode]
            if mstats["count"] == 0:
                continue
            if mstats["current_top5_rate"] < floor:
                failures.append(
                    f"by_update_mode[{mode}].current_top5_rate="
                    f"{mstats['current_top5_rate']:.3f} < {floor:.2f}"
                )
            if mstats["incomplete_execution_rate"] > 0.0:
                failures.append(
                    f"by_update_mode[{mode}].incomplete_execution_rate="
                    f"{mstats['incomplete_execution_rate']:.3f} > 0.00"
                )
            if mode in {
                "replace",
                "supersede",
                "outside_edit",
                "chat_update_written",
            }:
                if mstats["stale_before_current_rate"] > MAX_STALE_BEFORE_CURRENT_RATE:
                    failures.append(
                        f"by_update_mode[{mode}].stale_before_current_rate="
                        f"{mstats['stale_before_current_rate']:.3f} > {MAX_STALE_BEFORE_CURRENT_RATE:.2f}"
                    )
                if mstats["stale_unmarked_rate"] > MAX_STALE_UNMARKED_RATE:
                    failures.append(
                        f"by_update_mode[{mode}].stale_unmarked_rate="
                        f"{mstats['stale_unmarked_rate']:.3f} > {MAX_STALE_UNMARKED_RATE:.2f}"
                    )
        if chat_total > 0 and chat_update_found_rate < MIN_CHAT_UPDATE_FOUND_RATE:
            failures.append(
                f"chat_update_found_rate={chat_update_found_rate:.3f} < "
                f"{MIN_CHAT_UPDATE_FOUND_RATE:.2f}"
            )
        if written_note_missing_issues:
            failures.append(
                f"written_note_missing_from_top5 ({written_note_missing_issues})"
            )
        if ttf_total > 0 and ttf_within_30s_rate < MIN_AUTO_PUBLISH_FOUND_RATE:
            failures.append(
                f"auto_publish.found_rate={ttf_within_30s_rate:.3f} < "
                f"{MIN_AUTO_PUBLISH_FOUND_RATE:.2f} (timeouts={ttf_timeouts}/{ttf_total})"
            )
        if facts is USAGE_FACTS:
            if len(set(computed_metrics["restart_pids"])) < 2:
                failures.append(
                    f"restart_pids not distinct: {computed_metrics['restart_pids']}"
                )
            if not computed_metrics["concurrent_writers"]["stale_digest_rejected"]:
                failures.append("stale_digest_rejected=False")
            if computed_metrics["lost_write_count"] > 0:
                failures.append(f"lost_write_count={computed_metrics['lost_write_count']}")
        if failures:
            raise AssertionError("usage benchmark gate failed: " + "; ".join(failures))

        return (
            f"first={current_first_rate:.2f} top5={current_top5_rate:.2f} "
            f"stale_before={stale_before_current_rate:.2f} "
            f"wrong_src={wrong_source_rate:.2f} "
            f"chat_top5={chat_update_found_rate:.2f} "
            f"ttf_p50={time_to_findable_ms['p50']:.0f}ms"
        )

    try:
        steps.run("session3_recall_60_and_score", session_3_recall_all_60_and_score)
    except Exception as exc:
        if not usage_metrics:
            _mark_rates_missing("session3_recall_60_and_score")
            raise AssertionError(
                "S14 stopped at session3_recall_60_and_score "
                f"(rates missing from session3_recall_60_and_score): {exc}"
            ) from exc
        raise
    _wait_for_sync_worker_idle(settings, timeout_seconds=15.0)
    summary = (
        f"{len(facts)} facts (+{filler_written} filler): "
        f"first={usage_metrics['current_first_rate']:.2f}, "
        f"top5={usage_metrics['current_top5_rate']:.2f}, "
        f"chat_top5={usage_metrics['chat_update_found_rate']:.2f}, "
        f"ttf_p50={usage_metrics['time_to_findable_ms']['p50']:.0f}ms"
    )
    return summary, usage_metrics
