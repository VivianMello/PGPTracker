"""
NCBI Entrez E-utilities client for PGPTracker fetch.

Queries esearch, esummary, and efetch XML for bioproject, sra, and biosample
databases with rate limiting (~3 req/s default, ~9-10 req/s with NCBI_API_KEY),
exponential backoff on HTTP 429/5xx, and JSON caching (never persisting keys).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import requests

NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

ENA_BROWSER_XML_URL = "https://www.ebi.ac.uk/ena/browser/api/xml"

REGION_16S_LABELS = frozenset({"16S", "V4", "V3-V4", "V1-V3", "V4-V5", "V5-V6", "V5-V7"})

# Patterns for region / marker / primer hints in BioProject, SRA, and BioSample text
REGION_HINT_PATTERNS: Dict[str, re.Pattern[str]] = {
    "16S": re.compile(
        r"16S(?:\s*r(?:RNA|DNA))?"
        r"|(?i:(?<![a-z0-9])16s(?:\s*r(?:rna|dna))?(?![0-9])|(?<![0-9])(?:799f|1175r|1193r|338f|907r|1492r)(?![0-9]))"
    ),
    "ITS": re.compile(
        r"(?<![A-Za-z])ITS(?![A-Za-z])"
        r"|(?:[fg]ITS7|ITS(?:[1-5]F?|1[\-_ ]?F|86F))(?![0-9])"
        r"|(?i:(?<![a-z])(?:its[1-5]f?|its1[\-_ ]?f|its86f|[fg]its7|internal\s+transcribed\s+spacer)(?![0-9]))"
    ),
    "18S": re.compile(r"(?<![A-Za-z0-9])18s(?:\s*r(?:rna|dna))?(?![A-Za-z0-9])", re.IGNORECASE),
    "V3-V4": re.compile(
        r"(?<![A-Za-z0-9])(?:v3[\s_\-–/]*v?4|341f|805r|785r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "V4": re.compile(
        r"(?<!v3-)(?<!v3_)(?<![A-Za-z0-9])v4(?![A-Za-z0-9])(?!-v5)|(?<![A-Za-z0-9])(?:515f|806r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "V4-V5": re.compile(
        r"(?<![A-Za-z0-9])(?:v4[\s_\-–/]*v?5|515f[\s_\-–/]*926r|926r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "V5-V7": re.compile(
        r"(?<![A-Za-z0-9])(?:v5[\s_\-–/]*v?7|799f|1193r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "V5-V6": re.compile(
        r"(?<![A-Za-z0-9])(?:v5[\s_\-–/]*v?6|1175r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
    "V1-V3": re.compile(
        r"(?<![A-Za-z0-9])(?:v1[\s_\-–/]*v?3|27f|534r)(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
}

# Used when V3-V4 is already detected so 806R in 341F/806R does not trigger a false V4 hint
_V4_WITHOUT_806R_RE = re.compile(
    r"(?<!v3-)(?<!v3_)(?<![A-Za-z0-9])v4(?![A-Za-z0-9])(?!-v5)|(?<![A-Za-z0-9])515f(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def extract_region_hints(text: str) -> List[str]:
    """Extract standardized marker/region hints (16S, ITS, 18S, V3-V4, V4, V4-V5, V5-V6, V5-V7, V1-V3)."""
    if not text:
        return []
    found: List[str] = []
    for label, pattern in REGION_HINT_PATTERNS.items():
        if pattern.search(text):
            found.append(label)
    # When V3-V4 is detected (including 341F/806R), keep V4 only if 515F or a standalone V4 token remains
    if "V3-V4" in found and "V4" in found:
        cleaned = REGION_HINT_PATTERNS["V3-V4"].sub(" ", text)
        if not _V4_WITHOUT_806R_RE.search(cleaned):
            found.remove("V4")
    # Also ensure 16S is excluded from V4 if V4-V5 is explicit without standalone V4
    if "V4-V5" in found and "V4" in found:
        cleaned = REGION_HINT_PATTERNS["V4-V5"].sub(" ", text)
        if not _V4_WITHOUT_806R_RE.search(cleaned):
            found.remove("V4")
    return found


def resolve_ncbi_api_key(api_key: Optional[str] = None) -> Optional[str]:
    """Resolve NCBI API key from explicit argument or NCBI_API_KEY env var."""
    key = (api_key or os.environ.get("NCBI_API_KEY") or "").strip()
    return key or None


class NCBIClient:
    """Rate-limited, cached NCBI Entrez E-utilities client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        no_cache: bool = False,
        session: Optional[requests.Session] = None,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        timeout: float = 30.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = resolve_ncbi_api_key(api_key)
        self.cache_dir = cache_dir
        self.no_cache = no_cache
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.timeout = timeout
        self._sleep = sleep_fn
        self._clock = clock_fn
        # ~3 req/s without key, ~9-10 req/s with key
        self.min_interval = 0.11 if self._api_key else 0.34
        self._last_request_ts: Optional[float] = None

    @property
    def has_api_key(self) -> bool:
        """Boolean indicator without exposing the secret key value."""
        return bool(self._api_key)

    def _throttle(self) -> None:
        now = self._clock()
        if self._last_request_ts is not None:
            elapsed = now - self._last_request_ts
            if elapsed < self.min_interval:
                self._sleep(self.min_interval - elapsed)
        self._last_request_ts = self._clock()

    def _request(self, endpoint: str, params: Dict[str, Any]) -> str:
        """Execute an E-utilities GET request with rate limiting and exponential backoff."""
        url = f"{NCBI_EUTILS_BASE}/{endpoint}"
        req_params = dict(params)
        if self._api_key:
            req_params["api_key"] = self._api_key

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=req_params, timeout=self.timeout)
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    if attempt < self.max_retries:
                        self._sleep(self.base_backoff * (2 ** attempt))
                        continue
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._sleep(self.base_backoff * (2 ** attempt))
                    continue
                raise RuntimeError(
                    f"NCBI E-utilities request failed for {endpoint} after {self.max_retries + 1} attempts"
                ) from exc

        raise RuntimeError(f"NCBI E-utilities request failed for {endpoint}") from last_exc

    def esearch(
        self,
        db: str,
        term: str,
        retmax: int = 500,
        max_total: int = 5000,
    ) -> List[str]:
        """Run esearch with retstart pagination until all reported count IDs (up to max_total) are fetched."""
        all_ids: List[str] = []
        retstart = 0
        page_size = max(1, retmax)

        while len(all_ids) < max_total:
            batch_size = min(page_size, max_total - len(all_ids))
            text = self._request(
                "esearch.fcgi",
                {
                    "db": db,
                    "term": term,
                    "retmode": "json",
                    "retstart": retstart,
                    "retmax": batch_size,
                },
            )
            result = json.loads(text).get("esearchresult", {})
            batch_ids = list(result.get("idlist", []))
            try:
                total_count = int(result.get("count", len(batch_ids)))
            except (TypeError, ValueError):
                total_count = len(batch_ids)

            if not batch_ids:
                break

            all_ids.extend(batch_ids)
            retstart += len(batch_ids)

            if retstart >= total_count:
                break

            if len(all_ids) >= max_total and total_count > max_total:
                msg = (
                    f"NCBI esearch({db!r}) returned count={total_count}, exceeding max_total={max_total}; "
                    f"truncating to first {max_total} IDs."
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                print(f"  [WARNING] {msg}", file=sys.stderr)
                break

        return all_ids

    def esummary(self, db: str, ids: Sequence[str]) -> Dict[str, Any]:
        """Run esummary and return the parsed JSON result dictionary."""
        if not ids:
            return {}
        text = self._request(
            "esummary.fcgi",
            {"db": db, "id": ",".join(ids), "retmode": "json"},
        )
        return json.loads(text).get("result", {})

    def efetch_xml(self, db: str, ids: Sequence[str]) -> str:
        """Run efetch and return raw XML text."""
        if not ids:
            return ""
        return self._request(
            "efetch.fcgi",
            {"db": db, "id": ",".join(ids), "retmode": "xml"},
        )

    def fetch_project_metadata(
        self,
        accession: str,
        sample_accessions: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Fetch and parse BioProject summary, SRA experiment hints, and BioSample
        attributes for an accession. Cached as JSON under ``cache_dir`` unless
        ``no_cache=True``.
        """
        acc = accession.strip().upper()
        cache_file = self.cache_dir / f"ncbi_{acc}.json" if self.cache_dir else None
        if cache_file and not self.no_cache and cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        bioproject_info: Dict[str, Any] = {"accession": acc, "title": "", "description": ""}
        sra_runs: Dict[str, Dict[str, Any]] = {}
        biosamples: Dict[str, Dict[str, Any]] = {}

        # 1. BioProject summary/XML
        bp_ids = self.esearch("bioproject", f"{acc}[BioProject] OR {acc}[Accession]")
        if bp_ids:
            bp_sum = self.esummary("bioproject", bp_ids[:1])
            doc = bp_sum.get(bp_ids[0], {})
            if isinstance(doc, dict):
                bioproject_info["title"] = str(doc.get("project_title") or doc.get("project_name") or "")
                bioproject_info["description"] = str(doc.get("project_description") or "")
            bp_xml = self.efetch_xml("bioproject", bp_ids[:1])
            if bp_xml:
                parsed_bp = parse_bioproject_xml(bp_xml)
                if parsed_bp.get("title") and not bioproject_info["title"]:
                    bioproject_info["title"] = parsed_bp["title"]
                if parsed_bp.get("description") and not bioproject_info["description"]:
                    bioproject_info["description"] = parsed_bp["description"]

        # 2. SRA XML for run-level titles / library descriptors / hints
        sra_ids = self.esearch("sra", f"{acc}[BioProject] OR {acc}[Accession]", retmax=500)
        for i in range(0, len(sra_ids), 100):
            batch = sra_ids[i : i + 100]
            sra_xml = self.efetch_xml("sra", batch)
            if sra_xml:
                sra_runs.update(parse_sra_xml(sra_xml))

        # 3. BioSample XML for all sample attributes
        bs_ids = self.esearch("biosample", f"{acc}[BioProject]", retmax=500)
        for i in range(0, len(bs_ids), 100):
            batch = bs_ids[i : i + 100]
            bs_xml = self.efetch_xml("biosample", batch)
            if bs_xml:
                biosamples.update(parse_biosample_xml(bs_xml))

        # Query any sample_accessions missing from partial BioProject BioSample results
        if sample_accessions:
            unique_samples = sorted({s.strip() for s in sample_accessions if s and s.strip()})
            missing_samples = [s for s in unique_samples if s not in biosamples]
            if missing_samples:
                missing_bs_ids: List[str] = []
                for i in range(0, len(missing_samples), 50):
                    term = " OR ".join(f"{s}[Accession]" for s in missing_samples[i : i + 50])
                    missing_bs_ids.extend(self.esearch("biosample", term, retmax=100))
                new_bs_ids = [bid for bid in dict.fromkeys(missing_bs_ids) if bid not in bs_ids]
                for i in range(0, len(new_bs_ids), 100):
                    batch = new_bs_ids[i : i + 100]
                    bs_xml = self.efetch_xml("biosample", batch)
                    if bs_xml:
                        biosamples.update(parse_biosample_xml(bs_xml))

            # ENA Browser Sample XML fallback for remaining missing accessions (e.g. SAMEA*, ERS*)
            still_missing = [s for s in unique_samples if s not in biosamples]
            if still_missing:
                biosamples.update(self.fetch_ena_sample_xml(still_missing))

        project_text = " ".join(
            [bioproject_info.get("title", ""), bioproject_info.get("description", "")]
        )
        project_hints = extract_region_hints(project_text)

        result: Dict[str, Any] = {
            "bioproject": bioproject_info,
            "project_region_hints": project_hints,
            "sra_runs": sra_runs,
            "biosamples": biosamples,
        }

        if cache_file and not self.no_cache:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")

        return result

    def fetch_ena_sample_xml(self, sample_accessions: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """
        Fetch sample metadata XML from ENA Browser API in batches of 50.

        Non-fatal on request failures so BioSample gaps never abort the audit.
        """
        samples: Dict[str, Dict[str, Any]] = {}
        unique_accs = sorted({s.strip() for s in sample_accessions if s and s.strip()})
        for i in range(0, len(unique_accs), 50):
            batch = unique_accs[i : i + 50]
            url = f"{ENA_BROWSER_XML_URL}/{','.join(batch)}"
            xml_text = ""
            for attempt in range(self.max_retries + 1):
                self._throttle()
                try:
                    resp = self.session.get(url, timeout=self.timeout)
                    if resp.status_code == 429 or 500 <= resp.status_code < 600:
                        if attempt < self.max_retries:
                            self._sleep(self.base_backoff * (2 ** attempt))
                            continue
                    if resp.status_code == 404:
                        break
                    resp.raise_for_status()
                    xml_text = resp.text
                    break
                except requests.RequestException as exc:
                    if attempt < self.max_retries:
                        self._sleep(self.base_backoff * (2 ** attempt))
                        continue
                    warnings.warn(
                        f"ENA Browser Sample XML fallback failed for batch starting with {batch[0]}: {exc}",
                        UserWarning,
                        stacklevel=2,
                    )
            if xml_text:
                samples.update(parse_ena_sample_xml(xml_text))
        return samples


def parse_bioproject_xml(xml_text: str) -> Dict[str, str]:
    """Extract title and description from BioProject efetch XML."""
    info = {"title": "", "description": ""}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return info

    title_el = root.find(".//ProjectDescr/Title")
    if title_el is None:
        title_el = root.find(".//Title")
    desc_el = root.find(".//ProjectDescr/Description")
    if desc_el is None:
        desc_el = root.find(".//Description")
    if title_el is not None and title_el.text:
        info["title"] = title_el.text.strip()
    if desc_el is not None and desc_el.text:
        info["description"] = desc_el.text.strip()
    return info


def parse_sra_xml(xml_text: str) -> Dict[str, Dict[str, Any]]:
    """Parse SRA efetch XML to extract per-run titles, library info, and region hints."""
    runs: Dict[str, Dict[str, Any]] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return runs

    for pkg in root.findall(".//EXPERIMENT_PACKAGE"):
        exp_title = (pkg.findtext(".//EXPERIMENT/TITLE") or "").strip()
        design_desc = (pkg.findtext(".//DESIGN/DESIGN_DESCRIPTION") or "").strip()
        lib_name = (pkg.findtext(".//LIBRARY_DESCRIPTOR/LIBRARY_NAME") or "").strip()
        lib_strategy = (pkg.findtext(".//LIBRARY_DESCRIPTOR/LIBRARY_STRATEGY") or "").strip().upper()
        lib_source = (pkg.findtext(".//LIBRARY_DESCRIPTOR/LIBRARY_SOURCE") or "").strip().upper()
        lib_selection = (pkg.findtext(".//LIBRARY_DESCRIPTOR/LIBRARY_SELECTION") or "").strip().upper()
        sample_title = (pkg.findtext(".//SAMPLE/TITLE") or "").strip()
        study_title = (pkg.findtext(".//STUDY/DESCRIPTOR/STUDY_TITLE") or "").strip()
        study_abstract = (pkg.findtext(".//STUDY/DESCRIPTOR/STUDY_ABSTRACT") or "").strip()

        combined_text = " ".join(
            part for part in (exp_title, design_desc, lib_name, sample_title) if part
        )
        hints = extract_region_hints(combined_text)

        for run_el in pkg.findall(".//RUN_SET/RUN"):
            run_acc = (run_el.attrib.get("accession") or "").strip()
            if not run_acc:
                continue
            runs[run_acc] = {
                "run_accession": run_acc,
                "experiment_title": exp_title,
                "design_description": design_desc,
                "library_name": lib_name,
                "library_strategy": lib_strategy,
                "library_source": lib_source,
                "library_selection": lib_selection,
                "sample_title": sample_title,
                "study_title": study_title,
                "study_abstract": study_abstract,
                "region_hints": hints,
            }
    return runs


def parse_biosample_xml(xml_text: str) -> Dict[str, Dict[str, Any]]:
    """
    Parse BioSample efetch XML into a mapping of sample accession -> raw attributes.

    Preserves all raw attribute names (e.g. ``pH``, ``treatment``, ``timepoint``,
    ``host``, ``env_biome``, ``env_feature``, ``geo_loc_name``, ``isolation_source``,
    ``collection_date``) and indexes each BioSample by all of its IDs (BioSample
    accession and SRA sample accession) so ENA sample_accession joins cleanly.
    """
    samples: Dict[str, Dict[str, Any]] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return samples

    for bs in root.findall(".//BioSample"):
        primary_acc = (bs.attrib.get("accession") or "").strip()
        ids: List[str] = [primary_acc] if primary_acc else []
        for id_el in bs.findall("./Ids/Id"):
            val = (id_el.text or "").strip()
            if val and val not in ids:
                ids.append(val)

        attrs: Dict[str, Any] = {}
        if primary_acc:
            attrs["biosample_accession"] = primary_acc

        title = (bs.findtext("./Description/Title") or "").strip()
        if title:
            attrs["sample_title"] = title

        org_el = bs.find("./Description/Organism")
        if org_el is not None:
            org_name = (org_el.attrib.get("organism_name") or "").strip()
            if org_name:
                attrs["organism"] = org_name

        for attr_el in bs.findall("./Attributes/Attribute"):
            name = (
                attr_el.attrib.get("attribute_name")
                or attr_el.attrib.get("harmonized_name")
                or attr_el.attrib.get("display_name")
                or ""
            ).strip()
            val = (attr_el.text or "").strip()
            if name:
                attrs[name] = val

        # Extract region/primer hints from all BioSample attribute values
        attr_text = " ".join(str(v) for v in attrs.values() if v)
        attrs["_region_hints"] = extract_region_hints(attr_text)

        for sample_id in ids:
            samples[sample_id] = dict(attrs)

    return samples


def parse_ena_sample_xml(xml_text: str) -> Dict[str, Dict[str, Any]]:
    """
    Parse ENA Browser Sample XML (``/ena/browser/api/xml/<acc>``) into a mapping
    of sample accession -> raw attributes (matching ``parse_biosample_xml``).
    """
    samples: Dict[str, Dict[str, Any]] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return samples

    for sample_el in root.findall(".//SAMPLE"):
        primary_acc = (sample_el.attrib.get("accession") or "").strip()
        ids: List[str] = [primary_acc] if primary_acc else []
        for id_el in sample_el.findall("./IDENTIFIERS/PRIMARY_ID") + sample_el.findall("./IDENTIFIERS/EXTERNAL_ID"):
            val = (id_el.text or "").strip()
            if val and val not in ids:
                ids.append(val)

        attrs: Dict[str, Any] = {}
        if primary_acc:
            attrs["biosample_accession"] = primary_acc

        title = (sample_el.findtext("./TITLE") or "").strip()
        if title:
            attrs["sample_title"] = title

        sci_name = (sample_el.findtext("./SAMPLE_NAME/SCIENTIFIC_NAME") or "").strip()
        if sci_name:
            attrs["organism"] = sci_name

        for attr_el in sample_el.findall("./SAMPLE_ATTRIBUTES/SAMPLE_ATTRIBUTE"):
            tag = (attr_el.findtext("./TAG") or "").strip()
            val = (attr_el.findtext("./VALUE") or "").strip()
            if tag:
                attrs[tag] = val

        attr_text = " ".join(str(v) for v in attrs.values() if v)
        attrs["_region_hints"] = extract_region_hints(attr_text)

        for sample_id in ids:
            samples[sample_id] = dict(attrs)

    return samples
