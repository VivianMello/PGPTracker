"""
PLaBAse Lv3 -> Lv2 hierarchy normalization (punctuation-safe join against
pathways_plabase.txt), concise display naming (zero ellipses), and GTDB/GG2
family code cleaning.
"""

from __future__ import annotations

import csv
import importlib.resources
import pathlib
import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

from pgptracker.stage3_visualization.tokens import (
    COL_AMBER,
    COL_CERULEAN,
    COL_INDIGO,
    COL_MAGENTA,
    COL_MUTED_GREY,
    COL_ORCHID,
    COL_SLATE,
    COL_TURQUOISE,
)

# Canonical PLaBAse Lv2 display metadata and short circular arc labels
LV2_META: Dict[str, Dict[str, str]] = {
    "PHYTOHORMONE|PLANT_SIGNAL_PRODUCTION": {
        "arc": "Phytohormones & Signals",
        "arc_short": "Phyto.",
        "label": "Phytohormones & Signals",
        "color": COL_TURQUOISE,
    },
    "COLONIZING_PLANT_SYSTEM": {
        "arc": "Plant Colonization",
        "arc_short": "Colon.",
        "label": "Plant Colonization",
        "color": COL_AMBER,
    },
    "BIO-FERTILIZATION": {
        "arc": "Bio-fertilization",
        "arc_short": "Bio-f.",
        "label": "Bio-fertilization",
        "color": COL_INDIGO,
    },
    "COMPETITIVE_EXCLUSION|CE": {
        "arc": "Competitive Excl.",
        "arc_short": "Comp.",
        "label": "Competitive Exclusion",
        "color": COL_MAGENTA,
    },
    "BIO-REMEDIATION": {
        "arc": "Bio-remed.",
        "arc_short": "Bio-rem.",
        "label": "Bio-remediation",
        "color": COL_ORCHID,
    },
    "PLANT_IMMUNE_RESPONSE_STIMULATION": {
        "arc": "Immune",
        "arc_short": "Immune",
        "label": "Immune Stimulation",
        "color": COL_CERULEAN,
    },
    "STRESS_CONTROL|BIOCONTROL": {
        "arc": "Stress",
        "arc_short": "Stress",
        "label": "Stress & Biocontrol",
        "color": COL_SLATE,
    },
    "PUTATIVE_FUNCTIONS": {
        "arc": "Put.",
        "arc_short": "Put.",
        "label": "Putative Functions",
        "color": COL_MUTED_GREY,
    },
    "OTHER": {
        "arc": "Other",
        "arc_short": "Other",
        "label": "Other PGPT",
        "color": COL_MUTED_GREY,
    },
}

# Explicit concise display names for standard PLaBAse Lv3 PGPT traits (zero ellipses)
PGPT_DISPLAY: Dict[str, str] = {
    "CARBON_DIOXID_FIXATION": "CO₂ fixation",
    "IRON_ACQUISITION": "Fe acquisition",
    "NITROGEN_ACQUISITION": "N acquisition",
    "PHOSPHATE_SOLUBILIZATION": "P solubilization",
    "POTASSIUM_SOLUBILIZATION": "K solubilization",
    "SULFUR_ASSIMILATION_MINERALIZATION": "Sulfur assimilation",
    "FLUORIDE_DETOXIFICATION": "Fluoride detox.",
    "HEAVY_METAL_DETOXIFICATION": "Heavy metal detox.",
    "XENOBIOTICS_BIODEGRADATION": "Xenobiotics degrad.",
    "COLONIZATION-ADAPTION_TO_PLANT_IMMUNE_SYSTEM": "Plant immune adapt.",
    "COLONIZATION-MOTILITY_CHEMOTAXIS": "Motility & chemotaxis",
    "COLONIZATION-PLANT_CELL_WALL_MEMBRANE_DEGRADATION": "Cell wall degrad.",
    "COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE": "Plant substrate usage",
    "COLONIZATION-SURFACE_ATTACHMENT": "Surface attachment",
    "OTHER_COLONIZATION_RELATED_PROTEINS": "Other colonization",
    "ROOT_COLONIZATION": "Root colonization",
    "CE-BACTERIAL_FITNESS": "Bacterial fitness",
    "CE-BACTERIAL_SECRETION": "Bacterial secretion",
    "CE-CELL_ENVELOPE_REMODELLING": "Cell envelope remod.",
    "CE-EXOPOLYSACCHARIDE_PRODUCTION_EPS": "EPS production",
    "CE-QUORUM_SENSING_RESPONSE_BIOFILM_FORMATION": "Quorum sensing",
    "CE-SPORE_PRODUCTION": "Spore production",
    "PHYTOHORMONE-ABSCISIC_ACID_DEGRADATION": "Abscisic acid degrad.",
    "PHYTOHORMONE-CYTOKININS_DERIVATE_PRODUCTION": "Cytokinin derivates",
    "PHYTOHORMONE-ETHYLENE_DEGRADATION": "Ethylene degradation",
    "PHYTOHORMONE-GAMMA-AMINOBUTYRIC_ACID_GABA_PRODUCTION": "GABA production",
    "PHYTOHORMONE-GIBBERELLINS_PRODUCTION": "Gibberellin synth.",
    "PLANT_SIGNAL-BRANCHING_INHIBITION": "Branching inhibition",
    "PLANT_SIGNAL-CARNITINE_PRODUCTION": "Carnitine production",
    "PLANT_SIGNAL-GERMINATION_STIMULATION": "Germination stim.",
    "PLANT_SIGNAL-LINOLENIC_ACID_PRODUCTION": "Linolenic acid synth.",
    "PLANT_SIGNAL-OTHER_TERPENOID_DERIVATE_PRODUCTION": "Terpenoid derivates",
    "PLANT_SIGNAL-PHOSPHOLIPID_PRODUCTION": "Phospholipid synth.",
    "PLANT_SIGNAL-UBIQUINONE_COENZYME_Q_PRODUCTION": "Ubiquinone / CoQ",
    "PLANT_SIGNALLING_VOLATILES": "Signalling volatiles",
    "PLANT_VITAMIN_PRODUCTION": "Plant vitamin synth.",
    "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE_SAR": "SAR induction",
    "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR": "ISR induction",
    "TRIGGERED_IMMUNITY": "Triggered immunity",
    "NEUTRALIZING_ABIOTIC_STRESS": "Abiotic stress neutr.",
    "NEUTRALIZING_BIOTIC_STRESS": "Biotic stress neutr.",
    "UNIVERSAL_STRESS_RESPONSE": "Universal stress resp.",
    "PUTATIVE_FUNCTIONS-1": "Putative functions",
}

_NORMALIZED_DISPLAY: Dict[str, str] = {}


def normalize_lv3_key(raw: str) -> str:
    """Normalize punctuation and casing so Lv3 strings join cleanly against PLaBAse."""
    cleaned = re.sub(r"[^A-Z0-9]+", "_", str(raw).upper().strip())
    return cleaned.strip("_")


for _k, _v in PGPT_DISPLAY.items():
    _NORMALIZED_DISPLAY[normalize_lv3_key(_k)] = _v


def _default_plabase_path() -> Optional[pathlib.Path]:
    try:
        res = importlib.resources.files("pgptracker") / "databases" / "pathways_plabase.txt"
        candidate = pathlib.Path(str(res))
        if candidate.exists():
            return candidate
    except Exception:
        pass
    local = pathlib.Path(__file__).resolve().parents[1] / "databases" / "pathways_plabase.txt"
    return local if local.exists() else None


@lru_cache(maxsize=4)
def load_plabase_lv3_to_lv2(plabase_path: Optional[str] = None) -> Dict[str, str]:
    """
    Load pathways_plabase.txt and return a normalized Lv3 -> canonical Lv2 map.
    Normalizing punctuation fixes exact-join misses caused by '|' vs '_' differences.
    """
    path = pathlib.Path(plabase_path) if plabase_path else _default_plabase_path()
    mapping: Dict[str, str] = {}
    if path is None or not path.exists():
        return mapping

    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            lv2 = (row.get("Lv2") or "").strip()
            lv3 = (row.get("Lv3") or "").strip()
            if not lv2 or not lv3:
                continue
            mapping[normalize_lv3_key(lv3)] = lv2
    return mapping


def get_lv2_category(feature: str, lv3_map: Optional[Dict[str, str]] = None) -> str:
    """Resolve canonical PLaBAse Lv2 category for a normalized or raw Lv3 trait name."""
    table = lv3_map if lv3_map is not None else load_plabase_lv3_to_lv2()
    norm = normalize_lv3_key(feature)
    if norm in table:
        return table[norm]
    return "OTHER"


def get_arc_label(lv2_key: str, n_items: int) -> str:
    """Return accurate PLaBAse Lv2 arc label sized to the sector's trait count."""
    meta = LV2_META.get(lv2_key, LV2_META["OTHER"])
    if n_items <= 1:
        return meta["arc_short"]
    return meta["arc"]


def format_pgpt_name(raw: str) -> str:
    """Format a PGPT feature name cleanly with zero '...' truncation."""
    text = str(raw).strip()
    if text in PGPT_DISPLAY:
        return PGPT_DISPLAY[text]
    norm = normalize_lv3_key(text)
    if norm in _NORMALIZED_DISPLAY:
        return _NORMALIZED_DISPLAY[norm]
    # Deterministic readable fallback for unseen traits
    out = re.sub(r"^[A-Z]+-", "", text)
    out = out.replace("|", " / ").replace("_", " ").strip()
    words = out.split()
    formatted = " ".join(
        w if w.isupper() and len(w) <= 4 else w.capitalize()
        for w in words
    )
    return formatted


_UNCULTURED_CODE_RE = re.compile(
    r"^(?:UBA\d+|HRBIN\d+|GCA_\d+|JAA[A-Z0-9]+|CAG-\d+|SCGC[A-Z0-9-]*|SZUA-\d+|BSL\d+|P\d+-\d+|RBG-\d+|DTU\d+|WCHB\d+|[A-Z]{2,6}\d{2,})$"
)


def clean_family_name(raw: str) -> str:
    """
    Clean GTDB/GG2-style family strings and prefix uncultured alphanumeric codes
    with 'Uncl.' (e.g., 'HRBIN30' -> 'Uncl. HRBIN30', 'Limisphaerales-UBA11358' -> 'Uncl. Limisphaerales').
    """
    name = str(raw).strip()
    if not name:
        return "Unclassified"
    if name.startswith("Limisphaerales-UBA"):
        return "Uncl. Limisphaerales"
    prefix = ""
    if "-" in name:
        left, right = name.split("-", 1)
        if right.startswith("UBA") or _UNCULTURED_CODE_RE.match(re.sub(r"_[A-Z]_\d+$|_\d+$", "", right)):
            prefix = left
        name = right
    name = re.sub(r"_[A-Z]_\d+$", "", name)
    name = re.sub(r"_\d+$", "", name)
    if name.startswith("Uncl."):
        return name
    if _UNCULTURED_CODE_RE.match(name):
        if prefix and not prefix.startswith("Uncl"):
            return f"Uncl. {name}"
        return f"Uncl. {name}"
    return name


def clean_habitat_label(raw: str) -> str:
    """Concise display label for common environmental habitat strings."""
    s = str(raw).strip()
    aliases = {
        "dry lake": "Dry Lake",
        "agricultural soil": "Agric. Soil",
        "plant-associated habitat": "Plant-Assoc.",
        "biofilter": "Biofilter",
        "extreme high temperature habitat": "High-Temp.",
    }
    low = s.lower()
    if low in aliases:
        return aliases[low]
    return s.replace("_", " ").title() if s.islower() else s


METADATA_VAR_DISPLAY: Dict[str, str] = {
    "ph": "pH",
    "temperature_deg_c": "Temperature (°C)",
    "temp_c": "Temperature (°C)",
    "elevation_m": "Elevation (m)",
    "salinity_psu": "Salinity (PSU)",
    "ammonium_umol_per_l": "Ammonium (µmol/L)",
    "nitrate_umol_per_l": "Nitrate (µmol/L)",
    "phosphate_umol_per_l": "Phosphate (µmol/L)",
}


def format_metadata_var(raw: str, n: Optional[int] = None) -> str:
    """Format raw snake_case metadata variable names cleanly, optionally appending (n=X)."""
    s = str(raw).strip()
    key = s.lower()
    if key in METADATA_VAR_DISPLAY:
        label = METADATA_VAR_DISPLAY[key]
    else:
        label = s.replace("_", " ").strip()
        if label.islower():
            label = label.capitalize()
    if n is not None:
        return f"{label} (n={int(n)})"
    return label


_GROUP_COL_ALIASES: Dict[str, str] = {
    "env_feature": "Habitat",
    "habitat": "Habitat",
    "habitats": "Habitat",
}

_PRESERVE_TOKENS: Dict[str, str] = {
    "ph": "pH",
    "id": "ID",
    "dna": "DNA",
    "rna": "RNA",
    "gps": "GPS",
    "co2": "CO2",
    "npk": "NPK",
    "tr4": "TR4",
}


def sanitize_group_slug(group_col: Optional[str], default: str = "group") -> str:
    """Return a filesystem-safe lowercase slug for a metadata grouping column."""
    if group_col is None:
        return default
    raw = str(group_col).strip().lower()
    if not raw:
        return default
    slug = re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
    return slug or default


def format_group_col_label(group_col: Optional[str], default: str = "Group") -> str:
    """Return a clean human-readable display label for a metadata grouping column."""
    if group_col is None:
        return default
    raw = str(group_col).strip()
    if not raw:
        return default
    alias = _GROUP_COL_ALIASES.get(raw.lower())
    if alias:
        return alias
    cleaned = re.sub(r"[_\-\s]+", " ", raw).strip()
    if not cleaned:
        return default
    words = cleaned.split()
    out_words = []
    for w in words:
        lw = w.lower()
        if lw in _PRESERVE_TOKENS:
            out_words.append(_PRESERVE_TOKENS[lw])
        elif w.islower() or (len(w) > 1 and w.isupper()):
            out_words.append(w.capitalize())
        else:
            out_words.append(w)
    return " ".join(out_words)


_DANGLING_CONNECTORS = {"and", "or", "of", "on", "in", "at", "by", "to", "for", "with", "the", "a", "an", "&"}


def shorten_group_label(raw: str, max_chars: int = 24) -> str:
    """Return a concise group value label truncated cleanly to max_chars without ellipses."""
    label = clean_habitat_label(raw)
    if len(label) <= max_chars:
        return label
    words = label.split()
    if len(words) >= 2:
        acc_words: List[str] = []
        cur_len = 0
        for w in words:
            add_len = len(w) if not acc_words else len(w) + 1
            if cur_len + add_len <= max_chars:
                acc_words.append(w)
                cur_len += add_len
            else:
                break
        while len(acc_words) > 1 and acc_words[-1].lower() in _DANGLING_CONNECTORS:
            acc_words.pop()
        if acc_words:
            return " ".join(acc_words)
    return label[:max_chars].rstrip()


def wrap_group_label(raw: str, width: int = 18, max_lines: int = 2) -> str:
    """Wrap a group label to at most max_lines lines of ~width characters."""
    import textwrap

    label = clean_habitat_label(raw)
    if len(label) <= width:
        return label
    lines = textwrap.wrap(label, width=width, break_long_words=True, break_on_hyphens=True)
    if len(lines) <= max_lines:
        return "\n".join(lines)
    kept = lines[:max_lines]
    if len(kept[-1]) > width:
        kept[-1] = kept[-1][:width].rstrip()
    return "\n".join(kept)


def format_unique_group_labels(groups: Sequence[str], max_chars: int = 24) -> Dict[str, str]:
    """
    Shorten a sequence of group names to <= max_chars while preserving uniqueness
    and distinguishing tokens when distinct groups share words (e.g., 'Spray on root ...'
    vs 'Spray on leaves ...', or 'Root application Serenade and Inoculation FocTR4').
    """
    from collections import Counter, defaultdict

    raw_list = [str(g) for g in groups]
    out: Dict[str, str] = {g: shorten_group_label(g, max_chars=max_chars) for g in raw_list}

    # Group by identical shortened labels OR any pair where a truncated label shares
    # >= 2 leading tokens with another group whose shortened label differs only by suffix.
    buckets: Dict[str, List[str]] = defaultdict(list)
    for g in raw_list:
        buckets[out[g]].append(g)

    # Expand buckets for prefix-truncation collisions (e.g., "Isotianil spray on" vs "Isotianil spray on root")
    merged_groups: List[List[str]] = []
    seen: set[str] = set()
    for g in raw_list:
        if g in seen:
            continue
        lbl = out[g]
        was_truncated = len(clean_habitat_label(g)) > max_chars
        if len(buckets[lbl]) > 1:
            cluster = list(buckets[lbl])
            seen.update(cluster)
            merged_groups.append(cluster)
        elif was_truncated:
            prefix_toks = clean_habitat_label(g).split()[:2]
            if len(prefix_toks) >= 2:
                peers = [
                    h for h in raw_list
                    if h not in seen
                    and len(clean_habitat_label(h)) > max_chars
                    and clean_habitat_label(h).split()[:2] == prefix_toks
                ]
                if len(peers) > 1:
                    seen.update(peers)
                    merged_groups.append(peers)

    for members in merged_groups:
        cleaned_tokens = [clean_habitat_label(m).split() for m in members]
        token_sets = [set(toks) for toks in cleaned_tokens]
        common_tokens = set.intersection(*token_sets) if token_sets else set()
        used: set[str] = set(out[g] for g in raw_list if g not in members)

        for idx, (orig, toks) in enumerate(zip(members, cleaned_tokens)):
            diff = [t for t in toks if t not in common_tokens]
            if diff:
                tag = " ".join(diff)
                prefix_raw = toks[0] if toks else ""
                if len(prefix_raw) + len(tag) + 3 <= max_chars:
                    cand = f"{prefix_raw} ({tag})"
                elif len(prefix_raw) + len(diff[0]) + 3 <= max_chars:
                    cand = f"{prefix_raw} ({diff[0]})"
                elif len(diff[0]) + 4 > max_chars:
                    cand = shorten_group_label(tag, max_chars=max_chars)
                else:
                    base_budget = max(5, max_chars - len(diff[0]) - 3)
                    cand = f"{prefix_raw[:base_budget]} ({diff[0]})"
            else:
                base = out[orig]
                suffix = f" #{idx + 1}"
                cand = base[: max(1, max_chars - len(suffix))].rstrip() + suffix
            if cand in used:
                suffix = f" #{idx + 1}"
                cand = cand[: max(1, max_chars - len(suffix))].rstrip() + suffix
            used.add(cand)
            out[orig] = cand

    # For truncated labels not in a collision cluster, preserve a unique non-connector token
    # dropped during shortening (e.g., 'Root application Serenade and Inoculation FocTR4' -> 'Root app. Serenade' / 'Root (Serenade)').
    if len(raw_list) >= 2:
        token_doc_freq: Counter[str] = Counter()
        parsed_by_group: Dict[str, List[str]] = {}
        for g in raw_list:
            toks = clean_habitat_label(g).split()
            parsed_by_group[g] = toks
            for t in set(toks):
                token_doc_freq[t.lower()] += 1
        used_all = set(out.values())
        for g in raw_list:
            if g in seen:
                continue
            full_clean = clean_habitat_label(g)
            if len(full_clean) <= max_chars:
                continue
            cur = out[g]
            cur_low = cur.lower()
            dropped_unique = [
                t for t in parsed_by_group[g]
                if t.lower() not in _DANGLING_CONNECTORS
                and token_doc_freq[t.lower()] == 1
                and t.lower() not in cur_low.split()
            ]
            if dropped_unique:
                key_tok = dropped_unique[0]
                prefix_raw = parsed_by_group[g][0]
                if len(prefix_raw) + len(key_tok) + 3 <= max_chars:
                    cand = f"{prefix_raw} ({key_tok})"
                else:
                    cand = shorten_group_label(key_tok, max_chars=max_chars)
                if cand not in used_all:
                    used_all.discard(cur)
                    used_all.add(cand)
                    out[g] = cand

    return out

