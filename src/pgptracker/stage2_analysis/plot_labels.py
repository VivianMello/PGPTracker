"""
Concise display-label formatting helpers for Stage 2 visualizations.

Converts verbose PLaBAse PGPT keys (e.g., ``COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE``)
and stratified ``Taxon|PGPT`` pairs into readable title-case labels for plot axes and
annotations while leaving raw keys untouched in all TSV outputs.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

SPLIT_CHAR = "|"

# Curated concise display overrides for verbose PLaBAse Lv3 keys (both raw with '|'
# and normalized keys where clr_normalize replaced inner '|' with '_').
_PLABASE_EXACT_MAP: Dict[str, str] = {
    "CARBON_DIOXID_FIXATION": "Carbon Dioxide Fixation",
    "CE-BACTERIAL_FITNESS": "CE: Bacterial Fitness",
    "CE-BACTERIAL_SECRETION": "CE: Bacterial Secretion",
    "CE-CELL_ENVELOPE_REMODELLING": "CE: Cell Envelope Remodeling",
    "CE-EXOPOLYSACCHARIDE_PRODUCTION_EPS": "CE: Exopolysaccharide (EPS)",
    "CE-EXOPOLYSACCHARIDE_PRODUCTION|EPS": "CE: Exopolysaccharide (EPS)",
    "CE-QUORUM_SENSING_RESPONSE_BIOFILM_FORMATION": "CE: Quorum Sensing & Biofilm",
    "CE-QUORUM_SENSING_RESPONSE|BIOFILM_FORMATION": "CE: Quorum Sensing & Biofilm",
    "CE-SPORE_PRODUCTION": "CE: Spore Production",
    "COLONIZATION-ADAPTION_TO_PLANT_IMMUNE_SYSTEM": "Colonization: Plant Immune Adaptation",
    "COLONIZATION-MOTILITY_CHEMOTAXIS": "Colonization: Motility & Chemotaxis",
    "COLONIZATION-MOTILITY|CHEMOTAXIS": "Colonization: Motility & Chemotaxis",
    "COLONIZATION-PLANT_CELL_WALL_MEMBRANE_DEGRADATION": "Colonization: Cell Wall/Membrane Degrad.",
    "COLONIZATION-PLANT_CELL_WALL|MEMBRANE_DEGRADATION": "Colonization: Cell Wall/Membrane Degrad.",
    "COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE": "Colonization: Plant Substrate Usage",
    "COLONIZATION-SURFACE_ATTACHMENT": "Colonization: Surface Attachment",
    "FLUORIDE_DETOXIFICATION": "Fluoride Detoxification",
    "HEAVY_METAL_DETOXIFICATION": "Heavy Metal Detoxification",
    "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE_SAR": "Systemic Acquired Resistance (SAR)",
    "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE|SAR": "Systemic Acquired Resistance (SAR)",
    "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR": "Induced Systemic Resistance (ISR)",
    "INDUCTION_OF_SYSTEMIC_RESISTANCE|ISR": "Induced Systemic Resistance (ISR)",
    "IRON_ACQUISITION": "Iron Acquisition",
    "NEUTRALIZING_ABIOTIC_STRESS": "Abiotic Stress Neutralization",
    "NEUTRALIZING_BIOTIC_STRESS": "Biotic Stress Neutralization",
    "NITROGEN_ACQUISITION": "Nitrogen Acquisition",
    "OTHER_COLONIZATION_RELATED_PROTEINS": "Other Colonization Proteins",
    "PHOSPHATE_SOLUBILIZATION": "Phosphate Solubilization",
    "PHYTOHORMONE-ABSCISIC_ACID_DEGRADATION": "Phytohormone: ABA Degradation",
    "PHYTOHORMONE-CYTOKININS_DERIVATE_PRODUCTION": "Phytohormone: Cytokinin Production",
    "PHYTOHORMONE-CYTOKININS|DERIVATE_PRODUCTION": "Phytohormone: Cytokinin Production",
    "PHYTOHORMONE-ETHYLENE_DEGRADATION": "Phytohormone: Ethylene Degradation",
    "PHYTOHORMONE-GAMMA-AMINOBUTYRIC_ACID_GABA_PRODUCTION": "Phytohormone: GABA Production",
    "PHYTOHORMONE-GAMMA-AMINOBUTYRIC_ACID|GABA_PRODUCTION": "Phytohormone: GABA Production",
    "PHYTOHORMONE-GIBBERELLINS_PRODUCTION": "Phytohormone: Gibberellin Production",
    "PLANT_SIGNAL-BRANCHING_INHIBITION": "Plant Signal: Branching Inhibition",
    "PLANT_SIGNAL-CARNITINE_PRODUCTION": "Plant Signal: Carnitine Production",
    "PLANT_SIGNAL-GERMINATION_STIMULATION": "Plant Signal: Germination Stimulation",
    "PLANT_SIGNAL-LINOLENIC_ACID_PRODUCTION": "Plant Signal: Linolenic Acid",
    "PLANT_SIGNAL-OTHER_TERPENOID_DERIVATE_PRODUCTION": "Plant Signal: Terpenoid Production",
    "PLANT_SIGNAL-OTHER_TERPENOID|DERIVATE_PRODUCTION": "Plant Signal: Terpenoid Production",
    "PLANT_SIGNAL-PHOSPHOLIPID_PRODUCTION": "Plant Signal: Phospholipid Production",
    "PLANT_SIGNAL-UBIQUINONE_COENZYME_Q_PRODUCTION": "Plant Signal: Ubiquinone (CoQ)",
    "PLANT_SIGNAL-UBIQUINONE|COENZYME_Q_PRODUCTION": "Plant Signal: Ubiquinone (CoQ)",
    "PLANT_SIGNALLING_VOLATILES": "Plant Signaling Volatiles",
    "PLANT_VITAMIN_PRODUCTION": "Plant Vitamin Production",
    "POTASSIUM_SOLUBILIZATION": "Potassium Solubilization",
    "PUTATIVE_FUNCTIONS-1": "Putative Functions (1)",
    "ROOT_COLONIZATION": "Root Colonization",
    "SULFUR_ASSIMILATION_MINERALIZATION": "Sulfur Assimilation & Mineralization",
    "SULFUR_ASSIMILATION|MINERALIZATION": "Sulfur Assimilation & Mineralization",
    "TRIGGERED_IMMUNITY": "Triggered Immunity",
    "UNIVERSAL_STRESS_RESPONSE": "Universal Stress Response",
    "XENOBIOTICS_BIODEGRADATION": "Xenobiotics Biodegradation",
}

_PREFIX_LABELS: Dict[str, str] = {
    "CE": "CE",
    "COLONIZATION": "Colonization",
    "PHYTOHORMONE": "Phytohormone",
    "PLANT_SIGNAL": "Plant Signal",
    "STRESS_CONTROL": "Stress Control",
    "BIO_FERTILIZATION": "Bio-Fertilization",
    "BIOREMEDIATION": "Bioremediation",
}

_PRESERVE_ACRONYMS = frozenset({
    "ABC", "ACC", "ABA", "ATP", "CE", "CO2", "COQ", "DNA", "EPS", "GABA",
    "IAA", "ISR", "KO", "N2", "NAD", "NADP", "NO", "PGP", "PGPT", "Q",
    "RNA", "ROS", "SAR", "TCA", "VOC",
})

_MINOR_WORDS = frozenset({
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on",
    "or", "the", "to", "via", "with",
})

_SPELLING_FIXES: Dict[str, str] = {
    "DIOXID": "Dioxide",
    "AQUIRED": "Acquired",
    "ADAPTION": "Adaptation",
    "DERIVATE": "Derivative",
    "REMODELLING": "Remodeling",
    "SIGNALLING": "Signaling",
}

_METRIC_LABELS: Dict[str, str] = {
    "observed_features": "Observed Features",
    "shannon": "Shannon Diversity (H')",
    "pielou_e": "Pielou's Evenness (J')",
    "simpson": "Simpson Diversity (1 - D)",
    "faith_pd": "Faith's PD",
}

_TAX_RANK_PREFIX_RE = re.compile(r"^[dpcofgs]__")


def _truncate(text: str, max_len: Optional[int]) -> str:
    """Truncate text cleanly with '...' if it exceeds max_len."""
    if max_len is None or max_len <= 3 or len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip(" ,;:-/") + "..."


def _smart_title_tokens(raw_text: str) -> str:
    """Convert an underscore/slash delimited token string into clean title case."""
    cleaned = raw_text.replace("_", " ").replace("|", " / ")
    words = [w for w in re.split(r"\s+", cleaned.strip()) if w]
    out: List[str] = []
    for idx, word in enumerate(words):
        if word in {"/", "&", "-"}:
            out.append(word)
            continue
        upper = word.upper()
        if upper in _SPELLING_FIXES:
            out.append(_SPELLING_FIXES[upper])
        elif upper in _PRESERVE_ACRONYMS:
            out.append("CoQ" if upper == "COQ" else upper)
        elif word.isdigit():
            out.append(word)
        elif idx > 0 and word.lower() in _MINOR_WORDS:
            out.append(word.lower())
        elif "-" in word:
            subparts = word.split("-")
            out.append("-".join(
                p.upper() if p.upper() in _PRESERVE_ACRONYMS
                else _SPELLING_FIXES.get(p.upper(), p.capitalize())
                for p in subparts
            ))
        else:
            out.append(word.capitalize())
    return " ".join(out)


def _looks_like_unstratified_plabase_key(key: str) -> bool:
    """Return True if a string with '|' is an unstratified PLaBAse key rather than Taxon|PGPT."""
    norm = key.strip().upper()
    if norm in _PLABASE_EXACT_MAP:
        return True
    left = key.split(SPLIT_CHAR, 1)[0].strip()
    if not left:
        return False
    # Unstratified PLaBAse keys are ALL CAPS (with underscores/hyphens/digits).
    # Taxonomic names are mixed case (e.g. Pseudomonadaceae, Unclassified_Family, f__Bacillaceae).
    return left == left.upper() and any(ch.isalpha() for ch in left)


def split_stratified_feature(
    raw_feature: str,
    split_char: str = SPLIT_CHAR,
) -> Tuple[Optional[str], str]:
    """
    Split a feature key into ``(taxon, pgpt)`` if stratified, else ``(None, raw_feature)``.

    Handles raw unstratified PLaBAse Lv3 keys that contain an internal ``|``
    (e.g., ``SULFUR_ASSIMILATION|MINERALIZATION``) without misclassifying them as
    stratified ``Taxon|PGPT`` pairs.
    """
    text = str(raw_feature).strip()
    if split_char not in text:
        return None, text
    if split_char == "|" and _looks_like_unstratified_plabase_key(text):
        return None, text
    taxon, pgpt = text.split(split_char, 1)
    return taxon.strip(), pgpt.strip()


def format_taxon_name(raw_taxon: str, max_len: Optional[int] = None) -> str:
    """Format a taxonomy label (stripping rank prefixes and cleaning underscores)."""
    text = _TAX_RANK_PREFIX_RE.sub("", str(raw_taxon).strip())
    if not text:
        return "Unclassified"
    if text.lower().startswith("unclassified"):
        rest = text[len("unclassified"):].strip(" _-:")
        formatted = f"Unclassified ({rest.replace('_', ' ').title()})" if rest else "Unclassified"
        return _truncate(formatted, max_len)
    formatted = text.replace("_", " ")
    return _truncate(formatted, max_len)


def format_pgpt_name(raw_key: str, max_len: Optional[int] = None) -> str:
    """Format a PLaBAse PGPT key into a concise, publication-ready display label."""
    key = str(raw_key).strip()
    if not key:
        return ""

    upper_key = key.upper()
    if upper_key in _PLABASE_EXACT_MAP:
        return _truncate(_PLABASE_EXACT_MAP[upper_key], max_len)

    # Check known PLaBAse category prefix separated by '-'
    if "-" in key:
        prefix, remainder = key.split("-", 1)
        prefix_upper = prefix.strip().upper()
        if prefix_upper in _PREFIX_LABELS and remainder.strip():
            formatted = f"{_PREFIX_LABELS[prefix_upper]}: {_smart_title_tokens(remainder)}"
            return _truncate(formatted, max_len)

    # Preserve already mixed-case custom identifiers nicely while cleaning underscores
    if key != key.upper() and key != key.lower() and "_" not in key:
        return _truncate(key, max_len)

    return _truncate(_smart_title_tokens(key), max_len)


def format_feature_label(
    raw_feature: str,
    max_len: Optional[int] = 48,
    split_char: str = SPLIT_CHAR,
) -> str:
    """
    Format either an unstratified PGPT key or a stratified ``Taxon|PGPT`` pair.

    Args:
        raw_feature: Original feature identifier from a Stage 1/2 table.
        max_len: Maximum character length before ellipsis truncation (None disables).
        split_char: Separator between taxon and PGPT in stratified tables.
    """
    taxon, pgpt = split_stratified_feature(raw_feature, split_char=split_char)
    if taxon is None:
        return format_pgpt_name(pgpt, max_len=max_len)

    taxon_budget = max(14, int(max_len * 0.42)) if max_len else None
    taxon_str = format_taxon_name(taxon, max_len=taxon_budget)
    pgpt_budget = (
        max(16, max_len - len(taxon_str) - 2) if max_len is not None else None
    )
    pgpt_str = format_pgpt_name(pgpt, max_len=pgpt_budget)
    return _truncate(f"{taxon_str}: {pgpt_str}", max_len)


def format_metric_label(metric: str) -> str:
    """Format an alpha-diversity metric key for plot titles and axes."""
    key = str(metric).strip().lower()
    if key in _METRIC_LABELS:
        return _METRIC_LABELS[key]
    return _smart_title_tokens(str(metric))


def deduplicate_labels(labels: Sequence[str]) -> List[str]:
    """Ensure formatted display labels remain unique by appending (2), (3), etc. on collisions."""
    counts: Dict[str, int] = {}
    unique: List[str] = []
    for label in labels:
        seen = counts.get(label, 0) + 1
        counts[label] = seen
        unique.append(label if seen == 1 else f"{label} ({seen})")
    return unique
