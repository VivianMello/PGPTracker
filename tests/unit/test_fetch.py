"""
Fully mocked unit tests for pgptracker.fetch and Greengenes2 classifier presets.

No live network requests are performed.
Run with: pytest tests/unit/test_fetch.py -v
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from pgptracker.cli.cli import create_parser
from pgptracker.cli.interactive import run_interactive_mode
from pgptracker.fetch import run_fetch
from pgptracker.fetch.auditor import (
    ASSAY_16S,
    ASSAY_ITS,
    ASSAY_WGS,
    audit_bioproject,
)
from pgptracker.fetch.ena_client import (
    ENA_FIELDS,
    fetch_ena_runs,
    ftp_to_https,
    parse_ena_filereport_tsv,
    validate_bioproject_accession,
)
from pgptracker.fetch.formatter import (
    build_local_dir_manifest,
    download_fastq_file,
    filter_runs,
    write_manifests_and_samplesheets,
    write_provenance,
    write_sra_fallback_script,
)
from pgptracker.fetch.ncbi_client import (
    NCBIClient,
    extract_region_hints,
    parse_biosample_xml,
    parse_sra_xml,
)
from pgptracker.utils.validator import compute_file_md5
from pgptracker.wrappers.qiime import classify


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_mock_response(text: str = "", status_code: int = 200, content: bytes = b"") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = {"content-length": str(len(content))}
    resp.iter_content.return_value = [content[i : i + 16] for i in range(0, len(content), 16)] if content else []
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    if status_code >= 400:
        import requests
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


MIXED_ENA_TSV = "\n".join(
    [
        "\t".join(ENA_FIELDS),
        # 16S PAIRED normal
        "\t".join(
            [
                "SRR100001", "SAMN100001", "SRX100001",
                "AMPLICON", "METAGENOMIC", "PCR", "PAIRED",
                "50000", "15000000",
                "ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/001/SRR100001/SRR100001_1.fastq.gz;ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/001/SRR100001/SRR100001_2.fastq.gz",
                "aaa111;bbb222",
                "1048576;1048576",
                "Illumina MiSeq", "soil metagenome",
            ]
        ),
        # ITS SINGLE
        "\t".join(
            [
                "SRR100002", "SAMN100002", "SRX100002",
                "AMPLICON", "METAGENOMIC", "PCR", "SINGLE",
                "30000", "9000000",
                "ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/002/SRR100002/SRR100002.fastq.gz",
                "ccc333",
                "524288",
                "Illumina MiSeq", "fungal ITS rhizosphere metagenome",
            ]
        ),
        # WGS PAIRED anomalous 3-file ENA entry
        "\t".join(
            [
                "SRR100003", "SAMN100003", "SRX100003",
                "WGS", "METAGENOMIC", "RANDOM", "PAIRED",
                "200000", "60000000",
                "ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/003/SRR100003/SRR100003_1.fastq.gz;ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/003/SRR100003/SRR100003_2.fastq.gz;ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/003/SRR100003/SRR100003.fastq.gz",
                "ddd444;eee555;fff666",
                "2097152;2097152;1024",
                "Illumina NovaSeq 6000", "soil metagenome",
            ]
        ),
        # 16S PAIRED missing ENA fastq_ftp -> needs_sra_tools_fallback
        "\t".join(
            [
                "SRR100004", "SAMN100004", "SRX100004",
                "AMPLICON", "METAGENOMIC", "PCR", "PAIRED",
                "40000", "12000000",
                "", "", "",
                "Illumina MiSeq", "rhizosphere metagenome",
            ]
        ),
    ]
)

BIOSAMPLE_XML_BRAZIL = """<?xml version="1.0" encoding="UTF-8"?>
<BioSampleSet>
  <BioSample accession="SAMN100001">
    <Ids><Id db="BioSample">SAMN100001</Id></Ids>
    <Description><Title>Rhizosphere 16S V3-V4 sample 1</Title><Organism organism_name="soil metagenome"/></Description>
    <Attributes>
      <Attribute attribute_name="pH">6.2</Attribute>
      <Attribute attribute_name="treatment">inoculated</Attribute>
      <Attribute attribute_name="timepoint">T1</Attribute>
      <Attribute attribute_name="host">Zea mays</Attribute>
      <Attribute attribute_name="env_biome">agricultural soil</Attribute>
      <Attribute attribute_name="env_feature">rhizosphere</Attribute>
      <Attribute attribute_name="geo_loc_name">Brazil: Parana</Attribute>
      <Attribute attribute_name="isolation_source">maize root</Attribute>
      <Attribute attribute_name="collection_date">2024-03-10</Attribute>
      <Attribute attribute_name="empty_col"></Attribute>
    </Attributes>
  </BioSample>
  <BioSample accession="SAMN100002">
    <Ids><Id db="BioSample">SAMN100002</Id></Ids>
    <Description><Title>Fungal ITS2 sample 2</Title><Organism organism_name="soil metagenome"/></Description>
    <Attributes>
      <Attribute attribute_name="pH">5.8</Attribute>
      <Attribute attribute_name="treatment">control</Attribute>
      <Attribute attribute_name="host">Zea mays</Attribute>
      <Attribute attribute_name="geo_loc_name">Brasil: Sao Paulo</Attribute>
      <Attribute attribute_name="empty_col"></Attribute>
    </Attributes>
  </BioSample>
  <BioSample accession="SAMN100003">
    <Ids><Id db="BioSample">SAMN100003</Id></Ids>
    <Description><Title>Shotgun metagenome sample 3</Title></Description>
    <Attributes>
      <Attribute attribute_name="pH">6.5</Attribute>
      <Attribute attribute_name="treatment">inoculated</Attribute>
      <Attribute attribute_name="host">Zea mays</Attribute>
      <Attribute attribute_name="geo_loc_name">Brazil: Parana</Attribute>
      <Attribute attribute_name="empty_col"></Attribute>
    </Attributes>
  </BioSample>
  <BioSample accession="SAMN100004">
    <Ids><Id db="BioSample">SAMN100004</Id></Ids>
    <Description><Title>Rhizosphere 16S V3-V4 sample 4</Title></Description>
    <Attributes>
      <Attribute attribute_name="pH">6.1</Attribute>
      <Attribute attribute_name="treatment">control</Attribute>
      <Attribute attribute_name="host">Zea mays</Attribute>
      <Attribute attribute_name="geo_loc_name">Brazil: Parana</Attribute>
      <Attribute attribute_name="empty_col"></Attribute>
    </Attributes>
  </BioSample>
</BioSampleSet>
"""

SRA_XML_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<EXPERIMENT_PACKAGE_SET>
  <EXPERIMENT_PACKAGE>
    <EXPERIMENT><TITLE>16S rRNA V3-V4 amplicon 341F-805R</TITLE></EXPERIMENT>
    <DESIGN><DESIGN_DESCRIPTION>V3-V4 region</DESIGN_DESCRIPTION></DESIGN>
    <RUN_SET><RUN accession="SRR100001"/></RUN_SET>
  </EXPERIMENT_PACKAGE>
  <EXPERIMENT_PACKAGE>
    <EXPERIMENT><TITLE>ITS2 fungal amplicon</TITLE></EXPERIMENT>
    <RUN_SET><RUN accession="SRR100002"/></RUN_SET>
  </EXPERIMENT_PACKAGE>
  <EXPERIMENT_PACKAGE>
    <EXPERIMENT><TITLE>16S rRNA V3-V4 amplicon</TITLE></EXPERIMENT>
    <RUN_SET><RUN accession="SRR100004"/></RUN_SET>
  </EXPERIMENT_PACKAGE>
</EXPERIMENT_PACKAGE_SET>
"""


# ---------------------------------------------------------------------------
# 1. ENA Parsing: Semicolon Split, Paired, 3-File Anomaly, Accession Validation
# ---------------------------------------------------------------------------

def test_ena_accession_validation_and_https_conversion():
    for acc in ("PRJNA123456", "PRJDB9876", "PRJEB5555", "ERP001234", "SRP099999", "prjna42"):
        assert validate_bioproject_accession(acc) == acc.upper()
    with pytest.raises(ValueError, match="Unsupported accession"):
        validate_bioproject_accession("INVALID123")

    assert ftp_to_https("ftp.sra.ebi.ac.uk/vol1/a.fastq.gz") == "https://ftp.sra.ebi.ac.uk/vol1/a.fastq.gz"
    assert ftp_to_https("ftp://ftp.sra.ebi.ac.uk/vol1/a.fastq.gz") == "https://ftp.sra.ebi.ac.uk/vol1/a.fastq.gz"
    assert ftp_to_https("https://ftp.sra.ebi.ac.uk/vol1/a.fastq.gz") == "https://ftp.sra.ebi.ac.uk/vol1/a.fastq.gz"


def test_ena_semicolon_split_paired_and_3file_anomaly():
    runs = parse_ena_filereport_tsv(MIXED_ENA_TSV)
    assert len(runs) == 4

    # Normal paired
    r1_run = runs[0]
    assert r1_run["fastq_count"] == 2
    assert r1_run["has_anomalous_fastq_count"] is False
    assert r1_run["r1"]["url"].startswith("https://")
    assert r1_run["r1"]["md5"] == "aaa111"
    assert r1_run["r2"]["md5"] == "bbb222"
    assert r1_run["total_fastq_bytes"] == 2097152

    # Anomalous 3-file PAIRED run
    r3_run = runs[2]
    assert r3_run["fastq_count"] == 3
    assert r3_run["has_anomalous_fastq_count"] is True
    assert r3_run["r1"]["filename"] == "SRR100003_1.fastq.gz"
    assert r3_run["r2"]["filename"] == "SRR100003_2.fastq.gz"
    assert len(r3_run["extra_fastq_files"]) == 1
    assert r3_run["extra_fastq_files"][0]["filename"] == "SRR100003.fastq.gz"
    assert r3_run["extra_fastq_files"][0]["md5"] == "fff666"

    # Missing fastq_ftp -> needs_sra_tools_fallback
    assert runs[3]["needs_sra_tools_fallback"] is True
    assert runs[3]["fastq_files"] == []


# ---------------------------------------------------------------------------
# 2. Auditor: Mixed 16S/ITS/WGS, Mixed Layout, Brazil SisGen, Metadata Reports
# ---------------------------------------------------------------------------

def test_audit_mixed_bioproject_layout_brazil_and_outputs(tmp_path):
    ena_runs = parse_ena_filereport_tsv(MIXED_ENA_TSV)
    ncbi_meta = {
        "bioproject": {"accession": "PRJNA999999", "title": "Maize microbiome 16S V3-V4", "description": ""},
        "project_region_hints": extract_region_hints("Maize microbiome 16S V3-V4"),
        "sra_runs": parse_sra_xml(SRA_XML_SAMPLE),
        "biosamples": parse_biosample_xml(BIOSAMPLE_XML_BRAZIL),
    }

    res = audit_bioproject("PRJNA999999", ena_runs, ncbi_meta, tmp_path)
    report = res["report"]

    assert report["assay_counts"][ASSAY_16S] == 2
    assert report["assay_counts"][ASSAY_ITS] == 1
    assert report["assay_counts"][ASSAY_WGS] == 1
    assert report["is_mixed_bioproject"] is True
    assert report["has_layout_mismatch"] is True
    assert "SRR100003" in report["anomalous_paired_runs"]
    assert report["needs_sra_tools_fallback"] is True
    assert report["sra_fallback_runs"] == ["SRR100004"]
    assert report["sisgen_review_required"] is True
    assert "V3-V4" in report["detected_regions"]
    assert "empty_col" in report["missing_metadata_cols"]
    assert "host" in report["constant_metadata_cols"]
    assert report["estimated_gb"] > 0

    # Verify all 5 files were created
    for fname in (
        "fetch_plan.tsv",
        "metadata_raw.tsv",
        "metadata_clean.tsv",
        "dataset_audit_report.json",
        "dataset_audit_report.md",
    ):
        assert (tmp_path / fname).exists(), f"Missing {fname}"

    # Verify metadata_raw preserves raw attributes (including pH, treatment, geo_loc_name, etc.)
    raw_header = (tmp_path / "metadata_raw.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
    for expected_col in ("pH", "treatment", "timepoint", "host", "env_biome", "env_feature", "geo_loc_name", "isolation_source", "collection_date"):
        assert expected_col in raw_header

    # Verify metadata_clean has #SampleID and drops all-empty column
    clean_header = (tmp_path / "metadata_clean.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
    assert clean_header[0] == "#SampleID"
    assert "empty_col" not in clean_header


def test_audit_non_brazil_sisgen_false(tmp_path):
    ena_runs = parse_ena_filereport_tsv(MIXED_ENA_TSV)[:1]
    ncbi_meta = {
        "bioproject": {"accession": "PRJNA111111", "title": "Iowa corn 16S V4", "description": ""},
        "project_region_hints": ["16S", "V4"],
        "sra_runs": {},
        "biosamples": {"SAMN100001": {"geo_loc_name": "USA: Iowa"}},
    }
    res = audit_bioproject("PRJNA111111", ena_runs, ncbi_meta, tmp_path)
    assert res["report"]["sisgen_review_required"] is False


# ---------------------------------------------------------------------------
# 3. Filters, Manifests, nf-core Samplesheets, and sra_fallback_commands.sh
# ---------------------------------------------------------------------------

def test_filters_manifests_nfcore_and_sra_fallback(tmp_path):
    ena_runs = parse_ena_filereport_tsv(MIXED_ENA_TSV)
    ncbi_meta = {
        "bioproject": {"accession": "PRJNA999999", "title": "Mixed", "description": ""},
        "project_region_hints": ["16S", "V3-V4"],
        "sra_runs": parse_sra_xml(SRA_XML_SAMPLE),
        "biosamples": parse_biosample_xml(BIOSAMPLE_XML_BRAZIL),
    }
    enriched = audit_bioproject("PRJNA999999", ena_runs, ncbi_meta, tmp_path)["enriched_runs"]

    # Assay filter
    only_16s = filter_runs(enriched, assay="16S")
    assert [r["run_accession"] for r in only_16s] == ["SRR100001", "SRR100004"]

    only_wgs = filter_runs(enriched, assay="WGS")
    assert [r["run_accession"] for r in only_wgs] == ["SRR100003"]

    # Layout filter
    only_single = filter_runs(enriched, layout="SINGLE")
    assert [r["run_accession"] for r in only_single] == ["SRR100002"]

    # Regex include/exclude + max_samples
    inc = filter_runs(enriched, include_regex="inoculated")
    assert [r["run_accession"] for r in inc] == ["SRR100001", "SRR100003"]

    exc = filter_runs(enriched, assay="16S", exclude_regex="SRR100004")
    assert [r["run_accession"] for r in exc] == ["SRR100001"]

    capped = filter_runs(enriched, max_samples=2)
    assert len(capped) == 2

    # Emit manifests & nf-core samplesheets
    sheets = write_manifests_and_samplesheets(only_16s, tmp_path, tmp_path / "fastq")
    manifest_rows = list(csv.reader(sheets["manifest"].read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    assert manifest_rows[0] == ["sample-id", "forward-absolute-filepath", "reverse-absolute-filepath"]
    assert manifest_rows[1][0] == "SRR100001"
    assert manifest_rows[1][1].endswith("SRR100001_1.fastq.gz")
    assert manifest_rows[1][2].endswith("SRR100001_2.fastq.gz")

    ampliseq_rows = list(csv.reader(sheets["nf_ampliseq"].read_text(encoding="utf-8").splitlines()))
    assert ampliseq_rows[0] == ["sampleID", "forwardReads", "reverseReads", "run"]
    assert ampliseq_rows[1][0] == "SRR100001"
    assert ampliseq_rows[1][3] == "SRX100001"

    mag_rows = list(csv.reader(sheets["nf_mag"].read_text(encoding="utf-8").splitlines()))
    assert mag_rows[0] == ["sample", "group", "short_reads_1", "short_reads_2", "long_reads"]
    assert mag_rows[1][0] == "SRR100001"

    # sra_fallback_commands.sh created ONLY when fallback runs exist
    assert write_sra_fallback_script([], tmp_path / "no_fb") is None
    assert not (tmp_path / "no_fb" / "sra_fallback_commands.sh").exists()

    fb_path = write_sra_fallback_script(["SRR100004"], tmp_path)
    assert fb_path is not None and fb_path.exists()
    fb_text = fb_path.read_text(encoding="utf-8")
    assert "prefetch SRR100004" in fb_text
    assert "fasterq-dump" in fb_text


# ---------------------------------------------------------------------------
# 4. Download: MD5 Verification (reusing compute_file_md5), Mismatch, Resume/Skip
# ---------------------------------------------------------------------------

def test_download_md5_verified_skip_and_mismatch(tmp_path):
    payload = b"@read1\nACGTACGT\n+\nIIIIIIII\n"
    expected_md5 = hashlib.md5(payload).hexdigest().lower()
    expected_sha256 = hashlib.sha256(payload).hexdigest().lower()

    session = MagicMock()
    session.get.return_value = _make_mock_response(content=payload)

    dest = tmp_path / "fastq" / "SRR1_1.fastq.gz"

    # First download verifies MD5 via compute_file_md5 and records SHA-256
    with patch("pgptracker.fetch.formatter.compute_file_md5", wraps=compute_file_md5) as spy_md5:
        rec1 = download_fastq_file(
            url="https://ftp.sra.ebi.ac.uk/vol1/SRR1_1.fastq.gz",
            dest_path=dest,
            expected_md5=expected_md5,
            session=session,
        )
        assert spy_md5.call_count == 1
    assert rec1["status"] == "downloaded"
    assert rec1["md5"] == expected_md5
    assert rec1["md5_verified"] is True
    assert rec1["sha256"] == expected_sha256
    assert session.get.call_count == 1

    # Second call skips verified file without hitting network again
    rec2 = download_fastq_file(
        url="https://ftp.sra.ebi.ac.uk/vol1/SRR1_1.fastq.gz",
        dest_path=dest,
        expected_md5=expected_md5,
        session=session,
    )
    assert rec2["status"] == "skipped_verified"
    assert session.get.call_count == 1  # no new HTTP request

    # MD5 mismatch raises ValueError and cleans up bad file
    bad_dest = tmp_path / "fastq" / "SRR_BAD_1.fastq.gz"
    session.get.return_value = _make_mock_response(content=payload)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        download_fastq_file(
            url="https://ftp.sra.ebi.ac.uk/vol1/SRR_BAD_1.fastq.gz",
            dest_path=bad_dest,
            expected_md5="0" * 32,
            session=session,
        )
    assert not bad_dest.exists()


# ---------------------------------------------------------------------------
# 5. Local FASTQ Directory Helper (--local-dir)
# ---------------------------------------------------------------------------

def test_local_dir_helper_emits_manifest_and_metadata_template(tmp_path):
    fq_dir = tmp_path / "raw_fastqs"
    fq_dir.mkdir()
    for name in ("SampleA_R1_001.fastq.gz", "SampleA_R2_001.fastq.gz", "SampleB_1.fastq.gz", "SampleB_2.fastq.gz"):
        (fq_dir / name).write_bytes(b"dummy")

    out_dir = tmp_path / "local_out"
    res = build_local_dir_manifest(fq_dir, out_dir)
    assert res["sample_count"] == 2
    assert res["is_paired"] is True

    manifest_lines = res["manifest"].read_text(encoding="utf-8").splitlines()
    assert manifest_lines[0] == "sample-id\tforward-absolute-filepath\treverse-absolute-filepath"
    assert len(manifest_lines) == 3

    meta_lines = res["metadata_template"].read_text(encoding="utf-8").splitlines()
    assert meta_lines[0] == "#SampleID\tGroup\tNotes"
    assert "SampleA\tTODO\t" in meta_lines[1]
    assert "SampleB\tTODO\t" in meta_lines[2]


# ---------------------------------------------------------------------------
# 6. Cache (--no-cache), Retry Backoff, and API Key Redaction
# ---------------------------------------------------------------------------

def test_cache_and_no_cache_behavior(tmp_path):
    session = MagicMock()
    session.get.return_value = _make_mock_response(text=MIXED_ENA_TSV)
    cache_dir = tmp_path / ".fetch_cache"

    # First call populates cache
    runs1 = fetch_ena_runs("PRJNA123456", cache_dir=cache_dir, no_cache=False, session=session, sleep_fn=lambda _: None)
    assert len(runs1) == 4
    assert session.get.call_count == 1
    assert (cache_dir / "ena_PRJNA123456.json").exists()

    # Second call uses cache (no new HTTP call)
    runs2 = fetch_ena_runs("PRJNA123456", cache_dir=cache_dir, no_cache=False, session=session, sleep_fn=lambda _: None)
    assert len(runs2) == 4
    assert session.get.call_count == 1

    # Third call with no_cache=True bypasses cache
    runs3 = fetch_ena_runs("PRJNA123456", cache_dir=cache_dir, no_cache=True, session=session, sleep_fn=lambda _: None)
    assert len(runs3) == 4
    assert session.get.call_count == 2


def test_ncbi_client_backoff_and_api_key_redaction(tmp_path, capsys):
    secret_key = "SUPER_SECRET_NCBI_KEY_987654321"
    session = MagicMock()
    # First call returns 429, second succeeds
    session.get.side_effect = [
        _make_mock_response(status_code=429),
        _make_mock_response(text=json.dumps({"esearchresult": {"idlist": ["101"]}})),
    ]
    sleeps: List[float] = []
    client = NCBIClient(
        api_key=secret_key,
        cache_dir=tmp_path / ".fetch_cache",
        session=session,
        sleep_fn=sleeps.append,
        clock_fn=lambda: 100.0,
    )
    assert client.has_api_key is True
    assert client.min_interval == pytest.approx(0.11)

    ids = client.esearch("bioproject", "PRJNA123456[Accession]")
    assert ids == ["101"]
    assert session.get.call_count == 2
    assert any(s >= 1.0 for s in sleeps)  # backoff happened

    # Provenance redacts api_key everywhere
    prov_path = write_provenance(
        tmp_path,
        mode="dry_run",
        source="PRJNA123456",
        cli_options={"api_key": secret_key, "extra": f"url?api_key={secret_key}"},
        api_key_provided=True,
        secret_values=[secret_key],
    )
    prov_text = prov_path.read_text(encoding="utf-8")
    assert secret_key not in prov_text
    prov_data = json.loads(prov_text)
    assert prov_data["api_key_provided"] is True
    assert prov_data["options"]["api_key"] == "[REDACTED]"
    assert secret_key not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 7. End-to-End Mocked run_fetch + CLI + Interactive Option 13
# ---------------------------------------------------------------------------

def test_cli_fetch_dry_run_default_and_no_secret_leak(tmp_path, capsys):
    secret_key = "TOP_SECRET_KEY_XYZ"
    parser = create_parser()
    args = parser.parse_args([
        "fetch",
        "--bioproject", "PRJNA555555",
        "-o", str(tmp_path),
        "--assay", "16S",
        "--api-key", secret_key,
    ])
    assert args.dry_run is True
    assert args.download is False

    fake_ncbi_meta = {
        "bioproject": {"accession": "PRJNA555555", "title": "16S V3-V4 Brazil study", "description": ""},
        "project_region_hints": ["16S", "V3-V4"],
        "sra_runs": parse_sra_xml(SRA_XML_SAMPLE),
        "biosamples": parse_biosample_xml(BIOSAMPLE_XML_BRAZIL),
    }

    with patch("pgptracker.fetch.fetch_ena_runs", return_value=parse_ena_filereport_tsv(MIXED_ENA_TSV)), \
         patch("pgptracker.fetch.NCBIClient.fetch_project_metadata", return_value=fake_ncbi_meta):
        rc = args.func(args)

    assert rc == 0
    captured = capsys.readouterr()
    assert secret_key not in captured.out
    assert secret_key not in captured.err
    assert secret_key not in (tmp_path / "provenance.json").read_text(encoding="utf-8")
    assert not (tmp_path / "fastq").exists()  # dry-run did not download


@patch("pgptracker.cli.interactive.fetch_command", return_value=0)
def test_interactive_option_13_dispatches_fetch(mock_fetch, tmp_path):
    inputs = [
        "14",              # select fetch
        "1",               # bioproject mode
        "PRJNA123456",     # accession
        "n",               # download=False (dry-run)
        "2",               # assay=16S
        "2",               # layout=PAIRED
        "10",              # max_samples
        "",                # include_regex
        "",                # exclude_regex
        "n",               # no_cache
        str(tmp_path),     # output dir
    ]
    with patch("builtins.input", side_effect=inputs):
        rc = run_interactive_mode()

    assert rc == 0
    mock_fetch.assert_called_once()
    dispatched = mock_fetch.call_args[0][0]
    assert dispatched.bioproject == "PRJNA123456"
    assert dispatched.download is False
    assert dispatched.dry_run is True
    assert dispatched.assay == "16S"
    assert dispatched.layout == "PAIRED"
    assert dispatched.max_samples == 10


# ---------------------------------------------------------------------------
# 8. Greengenes2 Classifier Presets, Region Mismatch Warning & --classifier-qza Override
# ---------------------------------------------------------------------------

def test_classifier_presets_verified_and_unverified_fail_loudly(tmp_path):
    assert classify.CLASSIFIER_PRESETS["v4"]["url"].endswith("2024.09.backbone.v4.nb.qza")
    assert classify.CLASSIFIER_PRESETS["full-length"]["url"].endswith("2024.09.backbone.full-length.nb.qza")
    assert classify.CLASSIFIER_PRESETS["v3-v4"]["url"] is None
    assert classify.CLASSIFIER_PRESETS["v1-v3"]["url"] is None

    for unverified in ("v3-v4", "v1-v3"):
        with pytest.raises(ValueError, match="--classifier-qza"):
            classify._resolve_preset_classifier(unverified)


def test_classifier_region_mismatch_warning_and_qza_override(tmp_path, capsys):
    # Mismatch: preset v4 with V3-V4 dataset hints emits UserWarning + stderr warning
    with pytest.warns(UserWarning, match="V3-V4"):
        msg = classify.warn_if_classifier_region_mismatch("v4", ["16S", "V3-V4"])
    assert msg is not None and "V3-V4" in msg
    assert "V3-V4" in capsys.readouterr().err

    # Compatible: full-length with V3-V4 emits no warning
    assert classify.warn_if_classifier_region_mismatch("full-length", ["16S", "V3-V4"]) is None

    # Local --classifier-qza overrides unverified preset v3-v4 without raising
    custom_qza = tmp_path / "custom_v3_v4.qza"
    custom_qza.write_text("dummy", encoding="utf-8")
    rep_seqs = tmp_path / "rep_seqs.qza"
    rep_seqs.write_text("dummy", encoding="utf-8")
    out_dir = tmp_path / "out"

    def _side_effect(env, cmd, check, **kwargs):
        if "classify-sklearn" in cmd:
            (out_dir / "taxonomy").mkdir(parents=True, exist_ok=True)
            (out_dir / "taxonomy" / "taxonomy.qza").touch()
        elif "tools" in cmd and "export" in cmd:
            exp = out_dir / "taxonomy" / "exported_taxonomy"
            exp.mkdir(parents=True, exist_ok=True)
            (exp / "taxonomy.tsv").write_text("Feature-ID\ttaxonomy\tconfidence\nASV1\td__Bacteria\t0.99\n", encoding="utf-8")
        return MagicMock(returncode=0)

    with patch("pgptracker.wrappers.qiime.classify.run_command", side_effect=_side_effect) as mock_run:
        res = classify.classify_taxonomy(
            rep_seqs_path=rep_seqs,
            seq_format="qza",
            classifier_qza_path=custom_qza,
            output_dir=out_dir,
            threads=2,
            classifier_preset="v3-v4",
            region_hints=["16S", "V3-V4"],
            classifier_backend="qiime2",
        )
    assert res.exists()
    classify_cmd = mock_run.call_args_list[0][0][1]
    assert str(custom_qza) in classify_cmd


def test_cli_classifier_preset_flags_for_process_and_classify():
    parser = create_parser()
    p_args = parser.parse_args(["process", "--rep-seqs", "a.qza", "--feature-table", "b.qza", "--classifier-preset", "full-length"])
    assert p_args.classifier_preset == "full-length"

    c_args = parser.parse_args(["classify", "--rep-seqs", "a.qza", "--classifier-preset", "v3-v4"])
    assert c_args.classifier_preset == "v3-v4"


# ---------------------------------------------------------------------------
# 9. Targeted ncbi_client.py Bug Fixes (Pagination, 341F/806R, XML Truthiness)
# ---------------------------------------------------------------------------

def test_ncbi_esearch_pagination_and_max_total_cap(tmp_path):
    from pgptracker.fetch.ncbi_client import parse_bioproject_xml

    session = MagicMock()
    # Page 1: 3 IDs out of count=5; Page 2: remaining 2 IDs
    session.get.side_effect = [
        _make_mock_response(text=json.dumps({"esearchresult": {"count": "5", "idlist": ["1", "2", "3"]}})),
        _make_mock_response(text=json.dumps({"esearchresult": {"count": "5", "idlist": ["4", "5"]}})),
    ]
    client = NCBIClient(
        cache_dir=tmp_path / ".fetch_cache",
        session=session,
        sleep_fn=lambda _: None,
        clock_fn=lambda: 0.0,
    )
    ids = client.esearch("biosample", "PRJNA435634[BioProject]", retmax=3, max_total=10)
    assert ids == ["1", "2", "3", "4", "5"]
    assert session.get.call_count == 2
    assert session.get.call_args_list[0].kwargs["params"]["retstart"] == 0
    assert session.get.call_args_list[1].kwargs["params"]["retstart"] == 3

    # Test max_total cap emits warning when NCBI count exceeds max_total
    session_cap = MagicMock()
    session_cap.get.side_effect = [
        _make_mock_response(text=json.dumps({"esearchresult": {"count": "12", "idlist": ["1", "2", "3"]}})),
        _make_mock_response(text=json.dumps({"esearchresult": {"count": "12", "idlist": ["4", "5"]}})),
    ]
    client_cap = NCBIClient(
        cache_dir=tmp_path / ".fetch_cache",
        session=session_cap,
        sleep_fn=lambda _: None,
        clock_fn=lambda: 0.0,
    )
    with pytest.warns(UserWarning, match="max_total=5"):
        capped = client_cap.esearch("sra", "PRJNA369551[BioProject]", retmax=3, max_total=5)
    assert capped == ["1", "2", "3", "4", "5"]
    assert parse_bioproject_xml is not None


def test_extract_region_hints_341f_806r_does_not_keep_spurious_v4():
    # 341F/806R is a V3-V4 primer pair -> should NOT emit V4
    assert extract_region_hints("16S rRNA V3-V4 amplicon using 341F and 806R primers") == ["16S", "V3-V4"]
    assert extract_region_hints("Bacterial 16S 341F/806R") == ["16S", "V3-V4"]
    # Pure V4 (515F/806R) still detects V4
    assert extract_region_hints("16S rRNA 515F/806R") == ["16S", "V4"]
    # Explicit dual V3-V4 + V4 (515F) keeps both
    assert extract_region_hints("16S V3-V4 (341F/806R) and V4 (515F/806R)") == ["16S", "V3-V4", "V4"]


def test_parse_bioproject_xml_uses_explicit_is_not_none():
    from pgptracker.fetch.ncbi_client import parse_bioproject_xml

    # ProjectDescr/Title and ProjectDescr/Description are childless (falsy in ElementTree!)
    # while an earlier unrelated <Title> / <Description> exists in the document.
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <RecordSet>
      <DocumentSummary>
        <Title>WRONG_FALLBACK_TITLE</Title>
        <Description>WRONG_FALLBACK_DESC</Description>
        <Project>
          <ProjectDescr>
            <Title>Real BioProject Title</Title>
            <Description>Real BioProject Description</Description>
          </ProjectDescr>
        </Project>
      </DocumentSummary>
    </RecordSet>
    """
    parsed = parse_bioproject_xml(xml)
    assert parsed["title"] == "Real BioProject Title"
    assert parsed["description"] == "Real BioProject Description"


# ---------------------------------------------------------------------------
# 10. HTTPS -> HTTP Fallback, Transient Truncation Retries & Provenance
# ---------------------------------------------------------------------------

def _make_stream_response(chunks, status_code=200, headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.raise_for_status.return_value = None
    resp.iter_content.return_value = iter(chunks)
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_download_https_refused_falls_back_to_http_and_records_protocol(tmp_path, caplog):
    import hashlib
    import logging
    import requests
    from pgptracker.fetch.formatter import download_fastq_file

    payload = b"@r1\nACGT\n+\nIIII\n"
    expected_md5 = hashlib.md5(payload).hexdigest()
    https_url = "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR133/055/SRR13312255/SRR13312255_2.fastq.gz"
    http_url = "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR133/055/SRR13312255/SRR13312255_2.fastq.gz"

    session = MagicMock()
    session.get.side_effect = [
        requests.exceptions.ConnectionError("port 443 refused"),
        _make_stream_response([payload], status_code=200, headers={"content-length": str(len(payload))}),
    ]

    dest = tmp_path / "SRR13312255_2.fastq.gz"
    with caplog.at_level(logging.WARNING, logger="pgptracker.fetch.formatter"):
        rec = download_fastq_file(
            url=https_url,
            dest_path=dest,
            expected_md5=expected_md5,
            session=session,
            sleep_fn=lambda _: None,
        )

    assert dest.read_bytes() == payload
    assert rec["md5_verified"] is True
    assert rec["protocol"] == "http"
    assert rec["url"] == http_url
    assert rec["requested_url"] == https_url
    assert rec["fallback_used"] is True
    assert "443 refused" in (rec["fallback_reason"] or "")
    assert session.get.call_args_list[0].args[0] == https_url
    assert session.get.call_args_list[1].args[0] == http_url
    assert any("falling back explicitly to HTTP" in m for m in caplog.messages)


def test_download_http_error_does_not_fallback_to_http(tmp_path):
    import requests
    from pgptracker.fetch.formatter import download_fastq_file

    https_url = "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR000_1.fastq.gz"
    resp = MagicMock()
    resp.status_code = 404
    resp.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False

    session = MagicMock()
    session.get.return_value = resp

    with pytest.raises(requests.exceptions.HTTPError):
        download_fastq_file(
            url=https_url,
            dest_path=tmp_path / "SRR000_1.fastq.gz",
            expected_md5="deadbeef",
            session=session,
            max_retries=2,
            sleep_fn=lambda _: None,
        )
    # Every attempt stays on HTTPS (never switches to HTTP on 404)
    assert all(call.args[0] == https_url for call in session.get.call_args_list)


def test_download_transient_truncation_resumes_part_and_verifies_md5(tmp_path):
    import hashlib
    import http.client
    from pgptracker.fetch.formatter import download_fastq_file

    part1 = b"@r1\nACGTACGT\n"
    part2 = b"+\nIIIIIIII\n"
    full = part1 + part2
    expected_md5 = hashlib.md5(full).hexdigest()
    url = "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR001/SRR001_1.fastq.gz"

    def truncated_chunks():
        yield part1
        raise http.client.IncompleteRead(partial=part1, expected=len(full))

    resp1 = MagicMock()
    resp1.status_code = 200
    resp1.headers = {"content-length": str(len(full))}
    resp1.raise_for_status.return_value = None
    resp1.iter_content.return_value = truncated_chunks()
    resp1.__enter__.return_value = resp1
    resp1.__exit__.return_value = False

    resp2 = _make_stream_response(
        [part2],
        status_code=206,
        headers={"content-length": str(len(part2))},
    )

    session = MagicMock()
    session.get.side_effect = [resp1, resp2]

    sleeps = []
    dest = tmp_path / "SRR001_1.fastq.gz"
    rec = download_fastq_file(
        url=url,
        dest_path=dest,
        expected_md5=expected_md5,
        session=session,
        max_retries=3,
        base_backoff=0.5,
        sleep_fn=sleeps.append,
    )

    assert dest.read_bytes() == full
    assert rec["md5_verified"] is True
    assert rec["protocol"] == "https"
    assert rec["fallback_used"] is False
    assert rec["attempts"] == 2
    assert sleeps == [0.5]
    # Second request must send Range header for .part resume
    assert session.get.call_args_list[1].kwargs["headers"] == {"Range": f"bytes={len(part1)}-"}


def test_download_md5_mismatch_restarts_clean_and_succeeds(tmp_path):
    import hashlib
    from pgptracker.fetch.formatter import download_fastq_file

    bad = b"corrupted-bytes"
    good = b"@r1\nTTTT\n+\nIIII\n"
    expected_md5 = hashlib.md5(good).hexdigest()
    url = "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR002/SRR002_1.fastq.gz"

    session = MagicMock()
    session.get.side_effect = [
        _make_stream_response([bad], status_code=200, headers={"content-length": str(len(bad))}),
        _make_stream_response([good], status_code=200, headers={"content-length": str(len(good))}),
    ]

    dest = tmp_path / "SRR002_1.fastq.gz"
    rec = download_fastq_file(
        url=url,
        dest_path=dest,
        expected_md5=expected_md5,
        session=session,
        max_retries=3,
        sleep_fn=lambda _: None,
    )
    assert dest.read_bytes() == good
    assert rec["md5_verified"] is True
    assert rec["attempts"] == 2
    # Restart after MD5 mismatch must NOT send a Range header
    assert session.get.call_args_list[1].kwargs["headers"] == {}


def test_run_fetch_provenance_records_actual_http_fallback_protocol(tmp_path):
    import hashlib
    import requests
    from pgptracker.fetch import run_fetch

    payload = b"@r1\nAAAA\n+\nIIII\n"
    md5 = hashlib.md5(payload).hexdigest()
    ena_tsv = (
        "run_accession\tsample_accession\texperiment_accession\tlibrary_strategy\tlibrary_source\t"
        "library_selection\tlibrary_layout\tread_count\tbase_count\tfastq_ftp\tfastq_md5\tfastq_bytes\t"
        "instrument_model\tscientific_name\n"
        f"SRR999001\tSAMN1\tSRX1\tAMPLICON\tMETAGENOMIC\tPCR\tSINGLE\t1\t4\t"
        f"ftp.sra.ebi.ac.uk/vol1/fastq/SRR999/001/SRR999001/SRR999001.fastq.gz\t{md5}\t{len(payload)}\t"
        "Illumina MiSeq\tsoil metagenome\n"
    )

    session = MagicMock()
    session.get.side_effect = [
        _make_mock_response(text=ena_tsv),
        requests.exceptions.ConnectionError("port 443 blocked"),
        _make_stream_response([payload], status_code=200, headers={"content-length": str(len(payload))}),
    ]

    with patch("pgptracker.fetch.NCBIClient.fetch_project_metadata", return_value={"bioproject": {}, "biosamples": {}, "experiments": {}}):
        res = run_fetch(
            bioproject="PRJNA999001",
            output_dir=tmp_path / "out",
            download=True,
            session=session,
        )

    prov = json.loads(Path(res["provenance"]).read_text(encoding="utf-8"))
    assert len(prov["downloaded_files"]) == 1
    entry = prov["downloaded_files"][0]
    assert entry["protocol"] == "http"
    assert entry["url"].startswith("http://ftp.sra.ebi.ac.uk/")
    assert entry["requested_url"].startswith("https://ftp.sra.ebi.ac.uk/")
    assert entry["fallback_used"] is True
    assert entry["md5_verified"] is True


def test_download_warns_when_expected_md5_missing(tmp_path, caplog):
    import logging
    from pgptracker.fetch.formatter import download_fastq_file

    payload = b"@r1\nACGT\n+\nIIII\n"
    session = MagicMock()
    session.get.return_value = _make_stream_response([payload], status_code=200)

    with caplog.at_level(logging.WARNING, logger="pgptracker.fetch.formatter"):
        rec = download_fastq_file(
            url="https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR003/SRR003_1.fastq.gz",
            dest_path=tmp_path / "SRR003_1.fastq.gz",
            expected_md5="",
            session=session,
            sleep_fn=lambda _: None,
        )
    assert rec["md5_verified"] is False
    assert any("Missing expected_md5" in m for m in caplog.messages)


def test_auditor_regex_matches_underscore_delimited_tokens():
    """Regression test for BUG-GEN-001: underscore-adjacent tokens match 16S/ITS/other/Brazil."""
    from pgptracker.fetch.auditor import (
        ASSAY_16S,
        ASSAY_ITS,
        ASSAY_OTHER_AMPLICON,
        _16S_RE,
        _BRAZIL_RE,
        _FUNGI_RE,
        _OTHER_MARKER_RE,
        classify_run,
    )

    assert _16S_RE.search("16S_rRNA_Ctrl_4") is not None
    assert _FUNGI_RE.search("ITS1_amplicon_sample") is not None
    assert _OTHER_MARKER_RE.search("18S_rRNA_eukaryote") is not None
    assert _BRAZIL_RE.search("Brazil_SP_Brachiaria") is not None

    assay_16s, _ = classify_run(
        {"library_strategy": "AMPLICON", "scientific_name": "soil metagenome"},
        biosample_meta={"sample_title": "16S_rRNA_Ctrl_4"},
        project_hints=["ITS"],
    )
    assert assay_16s == ASSAY_16S

    assay_its, _ = classify_run(
        {"library_strategy": "AMPLICON", "scientific_name": "soil metagenome"},
        biosample_meta={"sample_title": "ITS1_amplicon_Ctrl_1"},
    )
    assert assay_its == ASSAY_ITS

    assay_18s, _ = classify_run(
        {"library_strategy": "AMPLICON", "scientific_name": "soil metagenome"},
        biosample_meta={"sample_title": "18S_rRNA_sample"},
    )
    assert assay_18s == ASSAY_OTHER_AMPLICON


def test_formatter_manifests_use_unix_lf_line_endings(tmp_path):
    """Regression test for BUG-GEN-006: manifests and samplesheets must use LF, never CRLF."""
    from pgptracker.fetch.formatter import build_local_dir_manifest

    runs = [
        {
            "run_accession": "SRR900001",
            "experiment_accession": "SRX900001",
            "library_layout": "PAIRED",
            "fastq_ftp": "ftp.sra.ebi.ac.uk/vol1/fastq/SRR900001_1.fastq.gz;ftp.sra.ebi.ac.uk/vol1/fastq/SRR900001_2.fastq.gz",
        }
    ]
    sheets = write_manifests_and_samplesheets(runs, tmp_path / "remote", tmp_path / "fastq")
    for p in sheets.values():
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p}"
        assert b"\n" in raw

    fq_dir = tmp_path / "local_fq"
    fq_dir.mkdir()
    (fq_dir / "S1_R1.fastq.gz").write_bytes(b"")
    (fq_dir / "S1_R2.fastq.gz").write_bytes(b"")
    local_res = build_local_dir_manifest(fq_dir, tmp_path / "local_out")
    for key in ("manifest", "metadata_template"):
        raw = Path(local_res[key]).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {local_res[key]}"
        assert b"\n" in raw


def test_ncbi_region_hint_patterns_match_underscore_tokens():
    """Regression test for BUG-GEN-008: underscore-delimited marker tokens match region hints."""
    from pgptracker.fetch.ncbi_client import extract_region_hints

    hints_16s = extract_region_hints("16S_rRNA_V4_soil_515F_806R")
    assert "16S" in hints_16s
    assert "V4" in hints_16s

    hints_its = extract_region_hints("ITS1_amplicon_sample")
    assert "ITS" in hints_its

    hints_18s = extract_region_hints("18S_rRNA_eukaryote")
    assert "18S" in hints_18s

    hints_v3v4 = extract_region_hints("amplicon_V3_V4_341F_806R")
    assert "V3-V4" in hints_v3v4
    assert "V4" not in hints_v3v4


def test_classify_run_prjna369551_conflict_and_prjna720816_primers():
    """Regression test for BUG-GEN-009: PRJNA369551 ITS/16S conflict and PRJNA720816 799F/1175R primers."""
    from pgptracker.fetch.auditor import classify_run

    run_its = {
        "run_accession": "SRR5459327",
        "library_strategy": "AMPLICON",
        "library_source": "METAGENOMIC",
        "library_selection": "PCR",
        "scientific_name": "plant metagenome",
    }
    sra_its = {
        "library_name": "6_9_D_TaGH_RZ_ITS2",
        "experiment_title": "ITS rRNA Amplicon Sequencing of Plant Associated microbiomes",
        "design_description": "PE 300 16s rRNA libraries created through PCR with dual-indexed v4-v5 specific primers",
    }
    cls_its, _ = classify_run(run_its, sra_meta=sra_its)
    assert cls_its == ASSAY_ITS

    run_799 = {
        "run_accession": "SRR14308110",
        "library_strategy": "AMPLICON",
        "library_source": "METAGENOMIC",
        "library_selection": "PCR",
        "scientific_name": "root metagenome",
    }
    sra_799 = {
        "library_name": "combinedstress_root_Cara_5_bacteria",
        "experiment_title": "High throughput amplicon sequencing of potato associated microbial metagenomes",
        "design_description": "799f-illumina 5-AACMGGATTAGATACCCKG-3; 1175r-illumina 5-ACGTCATCCCCACCTTCC-3",
    }
    cls_799, hints_799 = classify_run(run_799, sra_meta=sra_799)
    assert cls_799 == ASSAY_16S
    assert "16S" in hints_799


def test_auditor_tsvs_use_unix_lf_line_endings(tmp_path):
    """Regression test for BUG-GEN-011: auditor TSV outputs contain zero CRLF bytes."""
    runs = [{
        "run_accession": "SRR000001",
        "sample_accession": "SAMN000001",
        "experiment_accession": "SRX000001",
        "library_strategy": "AMPLICON",
        "library_source": "METAGENOMIC",
        "library_selection": "PCR",
        "library_layout": "PAIRED",
        "scientific_name": "soil metagenome",
        "fastq_count": 2,
        "total_fastq_bytes": 1024,
        "fastq_files": [
            {"url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR000001/SRR000001_1.fastq.gz", "md5": "abc", "bytes": 512},
            {"url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR000/SRR000001/SRR000001_2.fastq.gz", "md5": "def", "bytes": 512},
        ],
        "needs_sra_tools_fallback": False,
        "has_anomalous_fastq_count": False,
    }]
    audit_bioproject("PRJNA000001", runs, {"bioproject": {"title": "Test"}, "biosamples": {}}, tmp_path)
    for name in ("fetch_plan.tsv", "metadata_raw.tsv", "metadata_clean.tsv"):
        raw = (tmp_path / name).read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {name}"
        assert b"\n" in raw


def test_run_fetch_sticky_http_fallback_and_parallel_order(tmp_path):
    """Regression test for BUG-GEN-010: sticky ENA HTTP fallback and deterministic parallel worker order."""
    import requests as req_lib

    payload1 = b"file-one-data"
    payload2 = b"file-two-data"
    md5_1 = hashlib.md5(payload1).hexdigest()
    md5_2 = hashlib.md5(payload2).hexdigest()

    fake_ena = [
        {
            "run_accession": "SRR100001",
            "sample_accession": "SAMN100001",
            "experiment_accession": "SRX100001",
            "library_strategy": "AMPLICON",
            "library_source": "METAGENOMIC",
            "library_selection": "PCR",
            "library_layout": "PAIRED",
            "scientific_name": "soil metagenome",
            "fastq_count": 2,
            "total_fastq_bytes": len(payload1) + len(payload2),
            "fastq_files": [
                {
                    "url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/SRR100001/SRR100001_1.fastq.gz",
                    "filename": "SRR100001_1.fastq.gz",
                    "md5": md5_1,
                    "bytes": len(payload1),
                    "role": "R1",
                },
                {
                    "url": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/SRR100001/SRR100001_2.fastq.gz",
                    "filename": "SRR100001_2.fastq.gz",
                    "md5": md5_2,
                    "bytes": len(payload2),
                    "role": "R2",
                },
            ],
            "r1": {"filename": "SRR100001_1.fastq.gz"},
            "r2": {"filename": "SRR100001_2.fastq.gz"},
            "needs_sra_tools_fallback": False,
            "has_anomalous_fastq_count": False,
        }
    ]
    fake_ncbi = {
        "bioproject": {"title": "16S test"},
        "project_region_hints": ["16S"],
        "sra_runs": {},
        "biosamples": {},
    }

    requested_urls: List[str] = []

    class _FakeResp:
        def __init__(self, body: bytes):
            self.status_code = 200
            self.headers = {"content-length": str(len(body))}
            self._body = body

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=65536):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_session = MagicMock()

    def _fake_get(url, stream=True, headers=None, timeout=60.0):
        requested_urls.append(url)
        if url.startswith("https://"):
            raise req_lib.exceptions.ConnectionError("port 443 refused")
        if url.endswith("_1.fastq.gz"):
            return _FakeResp(payload1)
        return _FakeResp(payload2)

    fake_session.get.side_effect = _fake_get

    with patch("pgptracker.fetch.fetch_ena_runs", return_value=fake_ena), \
         patch("pgptracker.fetch.NCBIClient") as mock_ncbi:
        mock_ncbi.return_value.fetch_project_metadata.return_value = fake_ncbi
        res = run_fetch(
            bioproject="PRJNA100001",
            output_dir=tmp_path / "sticky",
            download=True,
            session=fake_session,
            workers=1,
        )

    assert len(res["downloaded_files"]) == 2
    assert [r["protocol"] for r in res["downloaded_files"]] == ["http", "http"]
    # File 1 tries HTTPS then falls back to HTTP; file 2 goes straight to HTTP (only 3 total requests)
    assert requested_urls == [
        "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/SRR100001/SRR100001_1.fastq.gz",
        "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/SRR100001/SRR100001_1.fastq.gz",
        "http://ftp.sra.ebi.ac.uk/vol1/fastq/SRR100/SRR100001/SRR100001_2.fastq.gz",
    ]

    # Parallel workers=4 preserves deterministic (run_idx, fq_idx) order
    class _ParallelSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, stream=True, headers=None, timeout=60.0):
            return _FakeResp(payload1 if url.endswith("_1.fastq.gz") else payload2)

    with patch("pgptracker.fetch.fetch_ena_runs", return_value=fake_ena), \
         patch("pgptracker.fetch.NCBIClient") as mock_ncbi, \
         patch("pgptracker.fetch.requests.Session", side_effect=lambda: _ParallelSession()):
        mock_ncbi.return_value.fetch_project_metadata.return_value = fake_ncbi
        res_par = run_fetch(
            bioproject="PRJNA100001",
            output_dir=tmp_path / "parallel",
            download=True,
            session=None,
            workers=4,
        )

    assert [Path(r["path"]).name for r in res_par["downloaded_files"]] == [
        "SRR100001_1.fastq.gz",
        "SRR100001_2.fastq.gz",
    ]



