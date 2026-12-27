"""Unit tests for pgptracker denoise wrapper and CLI integration."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pgptracker.cli.cli import create_parser
from pgptracker.wrappers.qiime import denoise as denoise_mod


def _make_dummy_fastqs(tmp_path: Path, samples=("S1", "S2"), paired=True):
    fq_dir = tmp_path / "fastqs"
    fq_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for s in samples:
        if paired:
            r1 = fq_dir / f"{s}_R1.fastq.gz"
            r2 = fq_dir / f"{s}_R2.fastq.gz"
            r1.write_bytes(b"@r1\nACGT\n+\nIIII\n")
            r2.write_bytes(b"@r2\nTGCA\n+\nIIII\n")
            paths[s] = (r1, r2)
        else:
            r1 = fq_dir / f"{s}.fastq.gz"
            r1.write_bytes(b"@r1\nACGT\n+\nIIII\n")
            paths[s] = (r1,)
    return fq_dir, paths


def _write_manifest(tmp_path: Path, paths, paired=True, crlf=False) -> Path:
    manifest = tmp_path / "pgptracker_manifest.tsv"
    if paired:
        lines = ["sample-id\tforward-absolute-filepath\treverse-absolute-filepath"]
        for s, (r1, r2) in paths.items():
            lines.append(f"{s}\t{r1}\t{r2}")
    else:
        lines = ["sample-id\tabsolute-filepath"]
        for s, (r1,) in paths.items():
            lines.append(f"{s}\t{r1}")
    sep = "\r\n" if crlf else "\n"
    manifest.write_bytes((sep.join(lines) + sep).encode("utf-8"))
    return manifest


def _mock_qiime_runner(
    *,
    has_base_transition: bool = True,
    denoiser: str = "dada2",
    layout: str = "paired",
    fail_on_subcmd: str | None = None,
):
    """Build a mock run_tool_command that records calls and writes exported stats."""
    recorded = []

    def _fake_run(cmd, *, cwd=None, capture_output=False, check=True, conda_env=None, tmp_dir=None, extra_env=None):
        recorded.append({"cmd": list(cmd), "conda_env": conda_env, "tmp_dir": tmp_dir})
        if fail_on_subcmd and fail_on_subcmd in cmd:
            raise subprocess.CalledProcessError(1, cmd, "", "simulated failure")

        if cmd[:2] == ["qiime", "--version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="q2cli version 2025.10.0\n", stderr="")

        if "--help" in cmd:
            out = "Outputs:\n  --o-table\n  --o-representative-sequences\n  --o-denoising-stats\n"
            if has_base_transition:
                out += "  --o-base-transition-stats ARTIFACT\n"
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        # Create dummy output artifacts when --o-* flags are present
        for i, tok in enumerate(cmd):
            if tok.startswith("--o-") and i + 1 < len(cmd):
                Path(cmd[i + 1]).parent.mkdir(parents=True, exist_ok=True)
                Path(cmd[i + 1]).write_bytes(b"mock-qza")

        # Simulate qiime tools export for denoising stats
        if cmd[:3] == ["qiime", "tools", "export"]:
            out_idx = cmd.index("--output-path") + 1
            out_dir = Path(cmd[out_idx])
            out_dir.mkdir(parents=True, exist_ok=True)
            if denoiser == "dada2":
                if layout == "paired":
                    content = (
                        "sample-id\tinput\tfiltered\tpercentage of input passed filter\t"
                        "denoised\tmerged\tpercentage of input merged\tnon-chimeric\t"
                        "percentage of input non-chimeric\n"
                        "#q2:types\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\n"
                        "S1\t1000\t900\t90.0\t880\t850\t85.0\t800\t80.0\n"
                        "S2\t500\t450\t90.0\t440\t420\t84.0\t400\t80.0\n"
                    )
                else:
                    content = (
                        "sample-id\tinput\tfiltered\tpercentage of input passed filter\t"
                        "denoised\tnon-chimeric\tpercentage of input non-chimeric\n"
                        "#q2:types\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\tnumeric\n"
                        "S1\t1000\t900\t90.0\t880\t820\t82.0\n"
                        "S2\t500\t450\t90.0\t440\t410\t82.0\n"
                    )
                (out_dir / "stats.tsv").write_text(content, encoding="utf-8")
            else:
                content = (
                    "sample-id,reads-raw,reads-derep,reads-deblur,reads-chimeric,reads-hit-reference\n"
                    "S1,1000,900,850,10,800\n"
                    "S2,500,450,420,5,400\n"
                )
                (out_dir / "stats.csv").write_text(content, encoding="utf-8")

        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _fake_run, recorded


class TestManifestValidation:
    def test_rejects_crlf_line_endings(self, tmp_path):
        _, paths = _make_dummy_fastqs(tmp_path, paired=True)
        manifest = _write_manifest(tmp_path, paths, paired=True, crlf=True)
        with pytest.raises(ValueError, match="CR/CRLF"):
            denoise_mod.validate_manifest(manifest)

    def test_rejects_missing_fastq_file(self, tmp_path):
        manifest = tmp_path / "bad_missing.tsv"
        manifest.write_text(
            "sample-id\tabsolute-filepath\n"
            f"S1\t{tmp_path / 'does_not_exist.fastq.gz'}\n",
            encoding="utf-8",
        )
        with pytest.raises(FileNotFoundError, match="not found"):
            denoise_mod.validate_manifest(manifest)

    def test_rejects_mixed_layout_rows(self, tmp_path):
        _, paths = _make_dummy_fastqs(tmp_path, paired=True)
        manifest = tmp_path / "mixed.tsv"
        r1, r2 = paths["S1"]
        r1_s2, _ = paths["S2"]
        manifest.write_text(
            "sample-id\tforward-absolute-filepath\treverse-absolute-filepath\n"
            f"S1\t{r1}\t{r2}\n"
            f"S2\t{r1_s2}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Mixed or malformed layout"):
            denoise_mod.validate_manifest(manifest)

    def test_rejects_layout_mismatch(self, tmp_path):
        _, paths = _make_dummy_fastqs(tmp_path, paired=False)
        manifest = _write_manifest(tmp_path, paths, paired=False)
        with pytest.raises(ValueError, match="layout mismatch"):
            denoise_mod.validate_manifest(manifest, expected_layout="paired")

    def test_build_manifest_from_dir_paired_and_single(self, tmp_path):
        fq_dir, _ = _make_dummy_fastqs(tmp_path / "paired_case", paired=True)
        out_m = tmp_path / "auto_paired.tsv"
        m_path, layout, count = denoise_mod.build_manifest_from_dir(fq_dir, layout="paired", out_manifest=out_m)
        assert m_path.is_file()
        assert layout == "paired"
        assert count == 2

        fq_dir_s, _ = _make_dummy_fastqs(tmp_path / "single_case", paired=False)
        out_ms = tmp_path / "auto_single.tsv"
        m_path_s, layout_s, count_s = denoise_mod.build_manifest_from_dir(fq_dir_s, layout="single", out_manifest=out_ms)
        assert m_path_s.is_file()
        assert layout_s == "single"
        assert count_s == 2


class TestDenoiseCommands:
    def setup_method(self):
        denoise_mod.clear_help_cache()

    def test_dada2_paired_with_cutadapt_and_base_transition_detection(self, tmp_path, monkeypatch):
        _, paths = _make_dummy_fastqs(tmp_path, paired=True)
        manifest = _write_manifest(tmp_path, paths, paired=True)
        fake_run, recorded = _mock_qiime_runner(has_base_transition=True, denoiser="dada2", layout="paired")
        monkeypatch.setattr(denoise_mod, "run_tool_command", fake_run)
        monkeypatch.setattr(denoise_mod.shutil, "which", lambda b: "/usr/bin/qiime")

        out_dir = tmp_path / "out_dada2_paired"
        work_tmp = tmp_path / "custom_tmp"
        res = denoise_mod.denoise_reads(
            denoiser="dada2",
            output_dir=out_dir,
            manifest=manifest,
            primer_f="CCTACGGGNGGCWGCAG",
            primer_r="GACTACHVGGGTATCTAATCC",
            discard_untrimmed=True,
            trunc_len_f=240,
            trunc_len_r=200,
            max_ee_f=2.0,
            max_ee_r=3.0,
            n_reads_learn=500000,
            threads=4,
            tmp_dir=work_tmp,
        )

        assert res.base_transition_stats_qza == out_dir.resolve() / "base-transition-stats.qza"
        assert res.stats_tsv.is_file()
        assert res.retention_summary_tsv.is_file()
        assert res.provenance_json.is_file()

        cmds = [r["cmd"] for r in recorded]
        # Verify TMPDIR propagation uses a unique per-run subdirectory under work_tmp and cleans it up
        run_tmps = {r["tmp_dir"] for r in recorded}
        assert len(run_tmps) == 1
        run_tmp = next(iter(run_tmps))
        assert run_tmp.parent == work_tmp.resolve()
        assert run_tmp.name.startswith("pgptracker_denoise_")
        assert not run_tmp.exists()

        # Verify cutadapt command
        cut_cmds = [c for c in cmds if c[:3] == ["qiime", "cutadapt", "trim-paired"]]
        assert len(cut_cmds) == 1
        assert "--p-front-f" in cut_cmds[0] and "CCTACGGGNGGCWGCAG" in cut_cmds[0]
        assert "--p-front-r" in cut_cmds[0] and "GACTACHVGGGTATCTAATCC" in cut_cmds[0]
        assert "--p-discard-untrimmed" in cut_cmds[0]

        # Verify dada2 command includes --o-base-transition-stats and explicit trunc lengths
        d2_cmds = [c for c in cmds if c[:3] == ["qiime", "dada2", "denoise-paired"] and "--help" not in c]
        assert len(d2_cmds) == 1
        assert "--p-trunc-len-f" in d2_cmds[0] and "240" in d2_cmds[0]
        assert "--p-trunc-len-r" in d2_cmds[0] and "200" in d2_cmds[0]
        assert "--p-n-reads-learn" in d2_cmds[0] and "500000" in d2_cmds[0]
        assert "--o-base-transition-stats" in d2_cmds[0]

        # Verify retention summary TOTAL row (1000+500=1500 input, 800+400=1200 non-chimeric = 80.00%)
        tsv_text = res.stats_tsv.read_text(encoding="utf-8")
        assert "TOTAL\t1500\t1350\t90.00\t1320\t1270\t84.67\t1200\t80.00" in tsv_text

        # Verify provenance JSON
        prov = json.loads(res.provenance_json.read_text(encoding="utf-8"))
        assert prov["denoiser"] == "dada2"
        assert prov["layout"] == "paired"
        assert prov["cutadapt_used"] is True
        assert prov["base_transition_stats_detected"] is True
        assert prov["tool_versions"]["qiime"] == "q2cli version 2025.10.0"

        # Running a second time uses cached --help detection (no second --help call)
        help_count_before = sum(1 for c in cmds if "--help" in c)
        assert help_count_before == 1
        denoise_mod.detect_dada2_base_transition_stats("denoise-paired", tmp_dir=work_tmp)
        help_count_after = sum(1 for r in recorded if "--help" in r["cmd"])
        assert help_count_after == 1

    def test_dada2_single_without_base_transition_flag(self, tmp_path, monkeypatch):
        _, paths = _make_dummy_fastqs(tmp_path, paired=False)
        manifest = _write_manifest(tmp_path, paths, paired=False)
        fake_run, recorded = _mock_qiime_runner(has_base_transition=False, denoiser="dada2", layout="single")
        monkeypatch.setattr(denoise_mod, "run_tool_command", fake_run)
        monkeypatch.setattr(denoise_mod.shutil, "which", lambda b: "/usr/bin/qiime")

        res = denoise_mod.denoise_reads(
            denoiser="dada2",
            output_dir=tmp_path / "out_single",
            manifest=manifest,
            trunc_len_f=150,
            threads=2,
            tmp_dir=tmp_path / "tmp",
        )
        assert res.base_transition_stats_qza is None
        d2_cmds = [r["cmd"] for r in recorded if r["cmd"][:3] == ["qiime", "dada2", "denoise-single"] and "--help" not in r["cmd"]]
        assert len(d2_cmds) == 1
        assert "--p-trunc-len" in d2_cmds[0] and "150" in d2_cmds[0]
        assert "--o-base-transition-stats" not in d2_cmds[0]
        tsv_text = res.stats_tsv.read_text(encoding="utf-8")
        assert "TOTAL\t1500\t1350\t90.00\t1320\tNA\tNA\t1230\t82.00" in tsv_text

    def test_dada2_rejects_missing_explicit_trunc_lengths(self, tmp_path):
        _, paths = _make_dummy_fastqs(tmp_path, paired=True)
        manifest = _write_manifest(tmp_path, paths, paired=True)
        with pytest.raises(ValueError, match="trunc-len-f"):
            denoise_mod.denoise_reads(denoiser="dada2", output_dir=tmp_path / "o1", manifest=manifest)
        with pytest.raises(ValueError, match="trunc-len-r"):
            denoise_mod.denoise_reads(denoiser="dada2", output_dir=tmp_path / "o2", manifest=manifest, trunc_len_f=240)

    def test_deblur_paired_runs_vsearch_merge_pairs_and_requires_trim_length(self, tmp_path, monkeypatch):
        _, paths = _make_dummy_fastqs(tmp_path, paired=True)
        manifest = _write_manifest(tmp_path, paths, paired=True)

        with pytest.raises(ValueError, match="trim-length"):
            denoise_mod.denoise_reads(denoiser="deblur", output_dir=tmp_path / "bad", manifest=manifest)
        with pytest.raises(ValueError, match="trim-length"):
            denoise_mod.denoise_reads(denoiser="deblur", output_dir=tmp_path / "bad2", manifest=manifest, trim_length=0)

        fake_run, recorded = _mock_qiime_runner(denoiser="deblur", layout="paired")
        monkeypatch.setattr(denoise_mod, "run_tool_command", fake_run)
        monkeypatch.setattr(denoise_mod.shutil, "which", lambda b: "/usr/bin/qiime")

        res = denoise_mod.denoise_reads(
            denoiser="deblur",
            output_dir=tmp_path / "out_deblur_paired",
            manifest=manifest,
            trim_length=250,
            threads=4,
            tmp_dir=tmp_path / "tmp",
        )

        cmds = [r["cmd"] for r in recorded]
        merge_idx = next(i for i, c in enumerate(cmds) if c[:3] == ["qiime", "vsearch", "merge-pairs"])
        deblur_idx = next(i for i, c in enumerate(cmds) if c[:3] == ["qiime", "deblur", "denoise-16S"])
        assert merge_idx < deblur_idx
        assert "--p-trim-length" in cmds[deblur_idx] and "250" in cmds[deblur_idx]
        assert "--p-sample-stats" in cmds[deblur_idx]

        tsv_text = res.stats_tsv.read_text(encoding="utf-8")
        assert "TOTAL\t1500\t1350\t1270\t15\t1200\t80.00" in tsv_text

    def test_deblur_single_skips_vsearch_merge(self, tmp_path, monkeypatch):
        _, paths = _make_dummy_fastqs(tmp_path, paired=False)
        manifest = _write_manifest(tmp_path, paths, paired=False)
        fake_run, recorded = _mock_qiime_runner(denoiser="deblur", layout="single")
        monkeypatch.setattr(denoise_mod, "run_tool_command", fake_run)
        monkeypatch.setattr(denoise_mod.shutil, "which", lambda b: "/usr/bin/qiime")

        denoise_mod.denoise_reads(
            denoiser="deblur",
            output_dir=tmp_path / "out_deblur_single",
            manifest=manifest,
            trim_length=150,
            tmp_dir=tmp_path / "tmp",
        )
        cmds = [r["cmd"] for r in recorded]
        assert not any(c[:3] == ["qiime", "vsearch", "merge-pairs"] for c in cmds)
        assert any(c[:3] == ["qiime", "deblur", "denoise-16S"] for c in cmds)

    def test_propagates_nonzero_subprocess_failure(self, tmp_path, monkeypatch):
        _, paths = _make_dummy_fastqs(tmp_path, paired=False)
        manifest = _write_manifest(tmp_path, paths, paired=False)
        fake_run, _ = _mock_qiime_runner(denoiser="deblur", layout="single", fail_on_subcmd="denoise-16S")
        monkeypatch.setattr(denoise_mod, "run_tool_command", fake_run)
        monkeypatch.setattr(denoise_mod.shutil, "which", lambda b: "/usr/bin/qiime")

        with pytest.raises(subprocess.CalledProcessError):
            denoise_mod.denoise_reads(
                denoiser="deblur",
                output_dir=tmp_path / "out_fail",
                manifest=manifest,
                trim_length=150,
                tmp_dir=tmp_path / "tmp",
            )
        # Per-run temp subdirectory must be cleaned up even when subprocess fails
        assert list((tmp_path / "tmp").glob("pgptracker_denoise_*")) == []

    def test_cli_parser_accepts_denoiser_and_method_alias(self, tmp_path, monkeypatch):
        parser = create_parser()
        args = parser.parse_args([
            "denoise",
            "--denoiser", "dada2",
            "--layout", "paired",
            "--manifest", str(tmp_path / "m.tsv"),
            "--trunc-len-f", "240",
            "--trunc-len-r", "200",
            "--primer-f", "ACGT",
            "--discard-untrimmed",
            "-o", str(tmp_path / "out"),
        ])
        assert args.denoiser == "dada2"
        assert args.layout == "paired"
        assert args.trunc_len_f == 240
        assert args.trunc_len_r == 200
        assert args.discard_untrimmed is True

        args_alias = parser.parse_args([
            "denoise",
            "--method", "deblur",
            "--input-dir", str(tmp_path),
            "--trim-length", "150",
        ])
        assert args_alias.denoiser == "deblur"
        assert args_alias.trim_length == 150
