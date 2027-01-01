"""
Upload/Data Loading view with smart auto-discovery.

Supports:
1. One-click built-in public v1.6.0 example datasets (zero manual upload).
2. Auto-discovery from local Stage 2 directories (single run or parent folder)
   and from ``stage2_final.tar.gz`` archives without manual extraction.
3. Manual upload of custom metadata + CLR/feature TSV/CSV files.
"""

from pathlib import Path
from typing import List, Optional

import polars as pl
import streamlit as st

from pgptracker.gui import discovery, utils


_CLEAR_STATE_KEYS = (
    "data_loaded",
    "df_merged",
    "metadata_cols",
    "feature_cols",
    "format_type",
    "is_clr",
    "n_samples",
    "n_features",
    "n_metadata_cols",
    "auto_load_attempted",
    "auto_load_status",
    "pending_metadata",
    "pending_clr",
    "pending_clr_filename",
    "pending_metadata_filename",
    "pending_dataset_label",
    "pending_recommended_group",
    "loaded_dataset_label",
    "loaded_recommended_group",
    "discovered_datasets",
    "discovered_archive_bytes",
    "active_dataset_index",
)


def _discover_clr_file(results_dir: Path) -> Path | None:
    """
    Locate CLR wide table in a Stage 2 results directory.

    Search order:
      1. ``normalization/clr_wide_N_D_data.tsv``
      2. ``clr_wide_N_D.tsv``
      3. ``normalization/clr_wide_N_D_*.tsv`` (sorted, first match)
    """
    candidates = [
        results_dir / "normalization" / "clr_wide_N_D_data.tsv",
        results_dir / "clr_wide_N_D.tsv",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand

    norm_dir = results_dir / "normalization"
    if norm_dir.is_dir():
        glob_matches = sorted(norm_dir.glob("clr_wide_N_D_*.tsv"))
        if glob_matches:
            return glob_matches[0]
    return None


def _discover_metadata_file(results_dir: Path) -> Path | None:
    """
    Locate metadata TSV in a Stage 2 results directory.

    Search order:
      1. ``exports/r_phyloseq/sample_data.tsv``
      2. ``metadata.tsv``
    """
    candidates = [
        results_dir / "exports" / "r_phyloseq" / "sample_data.tsv",
        results_dir / "metadata.tsv",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _count_samples(df_merged: pl.DataFrame, format_type: str) -> int:
    """Count unique samples accurately for both wide and long formats."""
    if format_type == "long" and "Sample" in df_merged.columns:
        return int(df_merged["Sample"].n_unique())
    return int(df_merged.shape[0])


def _store_loaded_data(
    df_merged: pl.DataFrame,
    metadata_cols: List[str],
    feature_cols: List[str],
    format_type: str,
    is_clr: bool,
    dataset_label: Optional[str] = None,
    recommended_group: Optional[str] = None,
) -> None:
    """Store a merged dataset and summary metrics in Streamlit session state."""
    st.session_state.df_merged = df_merged
    st.session_state.metadata_cols = metadata_cols
    st.session_state.feature_cols = feature_cols
    st.session_state.format_type = format_type
    st.session_state.is_clr = is_clr
    st.session_state.n_samples = _count_samples(df_merged, format_type)
    st.session_state.n_features = len(feature_cols)
    st.session_state.n_metadata_cols = len(metadata_cols)
    st.session_state.data_loaded = True
    st.session_state.loaded_dataset_label = dataset_label
    st.session_state.loaded_recommended_group = recommended_group


def _load_discovered_into_session(
    dataset: discovery.DiscoveredDataset,
    all_datasets: Optional[List[discovery.DiscoveredDataset]] = None,
    active_index: int = 0,
    archive_bytes: Optional[bytes] = None,
) -> str:
    """
    Load a ``DiscoveredDataset`` into session state.

    Returns:
        ``"success"`` or ``"needs_manual_selection"``
    """
    df_clr, df_metadata, clr_name, meta_name = discovery.load_discovered_dataset(
        dataset, archive_bytes=archive_bytes
    )

    if all_datasets is not None:
        st.session_state.discovered_datasets = all_datasets
        st.session_state.active_dataset_index = active_index
        st.session_state.discovered_archive_bytes = archive_bytes

    metadata_sample_col = utils.auto_detect_sample_column(df_metadata.columns)
    if not metadata_sample_col:
        st.session_state.pending_metadata = df_metadata
        st.session_state.pending_clr = df_clr
        st.session_state.pending_clr_filename = clr_name
        st.session_state.pending_metadata_filename = meta_name
        st.session_state.pending_dataset_label = dataset.label
        st.session_state.pending_recommended_group = dataset.recommended_group_col
        st.session_state.data_loaded = False
        st.session_state.auto_load_status = "needs_manual_selection"
        return "needs_manual_selection"

    df_merged, metadata_cols, feature_cols, format_type, is_clr = utils.merge_data(
        df_clr, df_metadata, metadata_sample_col, clr_filename=clr_name
    )
    _store_loaded_data(
        df_merged,
        metadata_cols,
        feature_cols,
        format_type,
        is_clr,
        dataset_label=dataset.label,
        recommended_group=dataset.recommended_group_col,
    )
    for k in (
        "pending_metadata",
        "pending_clr",
        "pending_clr_filename",
        "pending_metadata_filename",
        "pending_dataset_label",
        "pending_recommended_group",
    ):
        if k in st.session_state:
            del st.session_state[k]
    st.session_state.auto_load_status = "success"
    return "success"


def auto_load_from_path(results_path: Path):
    """
    Automatically load CLR data and metadata from a Stage 2 directory (single run
    or parent folder) or a ``stage2_final.tar.gz`` archive.
    Stores data in session state without displaying messages.
    """
    # Respect explicit Clear Data and only auto-load once
    if st.session_state.get("auto_load_cleared", False) or st.session_state.get("auto_load_attempted", False):
        return

    st.session_state.auto_load_attempted = True
    results_path = Path(results_path)

    try:
        if results_path.is_file() and discovery.is_supported_archive(results_path):
            datasets = discovery.discover_archive_datasets(results_path, source_path=results_path)
            if not datasets:
                st.session_state.auto_load_status = "files_not_found"
                return
            _load_discovered_into_session(datasets[0], all_datasets=datasets, active_index=0)
            return

        if results_path.is_dir():
            # Preserve exact single-directory priority first, then scan subdirectories
            clr_file = _discover_clr_file(results_path)
            metadata_file = _discover_metadata_file(results_path)
            datasets = discovery.discover_directory_datasets(results_path, max_depth=3)

            if clr_file is not None and metadata_file is not None:
                direct_ds = discovery.DiscoveredDataset(
                    label=f"{results_path.name} (CLR, wide)",
                    source_kind="directory",
                    clr_ref=str(clr_file),
                    metadata_ref=str(metadata_file),
                    table_kind="clr",
                    source_path=results_path,
                )
                # Ensure direct match is first if discovery also found sibling/long tables
                ordered = [direct_ds] + [
                    d for d in datasets
                    if not (
                        Path(d.clr_ref).resolve() == clr_file.resolve()
                        and Path(d.metadata_ref).resolve() == metadata_file.resolve()
                    )
                ]
                _load_discovered_into_session(ordered[0], all_datasets=ordered, active_index=0)
                return

            if datasets:
                _load_discovered_into_session(datasets[0], all_datasets=datasets, active_index=0)
                return

        st.session_state.auto_load_status = "files_not_found"
    except Exception as e:
        st.session_state.auto_load_status = f"error: {e}"


def auto_load_from_directory(results_dir: Path):
    """Backward-compatible entry point for CLI directory auto-loading."""
    auto_load_from_path(results_dir)


def _render_dataset_switcher() -> None:
    """Allow 1-click switching when a folder or archive contains multiple Stage 2 runs."""
    datasets: List[discovery.DiscoveredDataset] = st.session_state.get("discovered_datasets") or []
    if len(datasets) <= 1:
        return

    st.markdown("### Switch Dataset from Current Folder / Archive")
    labels = [ds.label for ds in datasets]
    current_idx = int(st.session_state.get("active_dataset_index", 0))
    if current_idx < 0 or current_idx >= len(datasets):
        current_idx = 0

    col_sel, col_btn = st.columns([3, 1])
    with col_sel:
        chosen_label = st.selectbox(
            "Available Stage 2 tables in this source:",
            options=labels,
            index=current_idx,
            key="switch_discovered_dataset_select",
        )
    with col_btn:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        switch_clicked = st.button("Switch Dataset", key="switch_discovered_dataset_btn")

    if switch_clicked:
        new_idx = labels.index(chosen_label)
        try:
            _load_discovered_into_session(
                datasets[new_idx],
                all_datasets=datasets,
                active_index=new_idx,
                archive_bytes=st.session_state.get("discovered_archive_bytes"),
            )
            st.rerun()
        except Exception as e:
            st.error(f"Error switching dataset: {e}")


def _render_quick_examples_tab() -> None:
    """Render 1-click loading for bundled public v1.6.0 example datasets."""
    examples = discovery.list_builtin_examples()
    if not examples:
        st.info("No built-in example datasets are bundled in this installation.")
        return

    st.markdown(
        "Explore real PGPTracker v1.6.0 outputs immediately without downloading or uploading files."
    )
    labels = [ex.label for ex in examples]
    selected_label = st.selectbox(
        "Choose a built-in example dataset:",
        options=labels,
        key="builtin_example_select",
    )
    chosen = examples[labels.index(selected_label)]

    if chosen.description:
        st.caption(chosen.description)
    if chosen.recommended_group_col:
        st.caption(f"Recommended grouping column in Data Exploration: `{chosen.recommended_group_col}`")

    if st.button("Load Example Dataset", type="primary", key="load_builtin_example_btn"):
        with st.spinner("Loading built-in example dataset..."):
            try:
                _load_discovered_into_session(chosen, all_datasets=examples, active_index=labels.index(selected_label))
                st.rerun()
            except Exception as e:
                st.error(f"Error loading example dataset: {e}")


def _render_auto_load_tab() -> None:
    """Render automatic loading from a Stage 2 .tar.gz archive or local folder."""
    st.markdown("#### Option A: Upload `stage2_final.tar.gz` Archive (No Extraction Needed)")
    st.caption(
        "Drag and drop a Stage 2 archive from Google Drive (for example `stage2_final.tar.gz`). "
        "The GUI reads the CLR/raw tables and metadata directly inside the archive."
    )
    archive_file = st.file_uploader(
        "Stage 2 archive (.tar.gz, .tgz, .tar)",
        type=["gz", "tgz", "tar"],
        key="stage2_archive_upload",
        help="Upload stage2_final.tar.gz directly; no manual extraction required.",
    )
    if archive_file is not None:
        if not discovery.is_supported_archive(archive_file.name):
            st.warning(
                "Please upload a `.tar.gz`, `.tgz`, or `.tar` Stage 2 archive here "
                "(use the 'Manual TSV Upload' tab for individual `.tsv.gz` files)."
            )
        else:
            try:
                raw_bytes = archive_file.getvalue()
                archive_datasets = discovery.discover_archive_datasets(
                    raw_bytes, source_path=Path(archive_file.name)
                )
                if not archive_datasets:
                    st.warning(
                        "No Stage 2 tables (`normalization/clr_wide_N_D_data.tsv` + "
                        "`exports/r_phyloseq/sample_data.tsv`) were found inside this archive."
                    )
                else:
                    labels = [ds.label for ds in archive_datasets]
                    chosen_label = st.selectbox(
                        f"Discovered {len(archive_datasets)} dataset(s) inside `{archive_file.name}`:",
                        options=labels,
                        key="archive_dataset_select",
                    )
                    if st.button("Load Selected Dataset from Archive", type="primary", key="load_archive_btn"):
                        idx = labels.index(chosen_label)
                        with st.spinner("Loading dataset from archive..."):
                            _load_discovered_into_session(
                                archive_datasets[idx],
                                all_datasets=archive_datasets,
                                active_index=idx,
                                archive_bytes=raw_bytes,
                            )
                            st.rerun()
            except Exception as e:
                st.error(f"Could not read archive `{archive_file.name}`: {e}")

    st.markdown("---")
    st.markdown("#### Option B: Auto-Discover from a Local Stage 2 Folder")
    st.caption(
        "Point to a single Stage 2 run folder (e.g. `results_s2/unstratified`), a parent folder "
        "(e.g. `results_s2/` or extracted `stage2/`), or a `00_GUI_Ready_Examples/<dataset>` folder."
    )

    local_candidates = discovery.detect_local_stage2_candidates()
    default_folder = str(local_candidates[0]) if local_candidates else ""
    if local_candidates:
        found_str = ", ".join(f"`{p}`" for p in local_candidates)
        st.caption(f"Detected local Stage 2 folder(s): {found_str}")

    folder_input = st.text_input(
        "Local Stage 2 folder path:",
        value=default_folder,
        placeholder="/path/to/results_s2",
        key="local_stage2_folder_input",
    )

    if folder_input.strip():
        folder_path = Path(folder_input.strip()).expanduser()
        if not folder_path.exists():
            st.warning(f"Path not found: `{folder_path}`")
        elif folder_path.is_file() and discovery.is_supported_archive(folder_path):
            try:
                disk_archive_datasets = discovery.discover_archive_datasets(
                    folder_path, source_path=folder_path
                )
                if not disk_archive_datasets:
                    st.warning("No Stage 2 tables found inside this archive.")
                else:
                    labels = [ds.label for ds in disk_archive_datasets]
                    chosen_label = st.selectbox(
                        f"Discovered {len(disk_archive_datasets)} dataset(s) in archive:",
                        options=labels,
                        key="disk_archive_dataset_select",
                    )
                    if st.button("Load Dataset from Local Archive", type="primary", key="load_disk_archive_btn"):
                        idx = labels.index(chosen_label)
                        with st.spinner("Loading dataset from archive..."):
                            _load_discovered_into_session(
                                disk_archive_datasets[idx],
                                all_datasets=disk_archive_datasets,
                                active_index=idx,
                            )
                            st.rerun()
            except Exception as e:
                st.error(f"Could not read local archive: {e}")
        elif folder_path.is_dir():
            dir_datasets = discovery.discover_directory_datasets(folder_path, max_depth=3)
            if not dir_datasets:
                st.warning(
                    "No Stage 2 tables found in this folder (expected `normalization/clr_wide_N_D_data.tsv` "
                    "and `exports/r_phyloseq/sample_data.tsv` or `metadata.tsv`)."
                )
            else:
                labels = [ds.label for ds in dir_datasets]
                chosen_label = st.selectbox(
                    f"Discovered {len(dir_datasets)} dataset(s) under `{folder_path}`:",
                    options=labels,
                    key="local_folder_dataset_select",
                )
                if st.button("Load Selected Dataset from Folder", type="primary", key="load_local_folder_btn"):
                    idx = labels.index(chosen_label)
                    with st.spinner("Loading dataset from folder..."):
                        _load_discovered_into_session(
                            dir_datasets[idx],
                            all_datasets=dir_datasets,
                            active_index=idx,
                        )
                        st.rerun()
        else:
            st.warning("Provide a Stage 2 directory path or a `.tar.gz` archive path.")


def _render_manual_upload_tab() -> None:
    """Render the two-file manual upload interface."""
    st.markdown("### Manual Upload")
    st.caption(
        "From a Stage 2 output folder, use `exports/r_phyloseq/sample_data.tsv` as Metadata "
        "and `normalization/clr_wide_N_D_data.tsv` (or `raw_long_data.tsv`) as CLR/Feature Data."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1. Upload Metadata")
        metadata_file = st.file_uploader(
            "metadata file",
            type=["tsv", "csv", "txt", "gz"],
            key="metadata_upload",
            help="Upload your metadata file (e.g. exports/r_phyloseq/sample_data.tsv or metadata.tsv)",
        )

    with col2:
        st.markdown("#### 2. Upload CLR/Feature Data")
        clr_file = st.file_uploader(
            "CLR or feature data",
            type=["tsv", "csv", "txt", "gz"],
            key="clr_upload",
            help=(
                "Upload your CLR-transformed or raw feature data "
                "(e.g. normalization/clr_wide_N_D_data.tsv or raw_long_data.tsv). "
                "Supports WIDE (N x D), WIDE-STRATIFIED, and LONG formats."
            ),
        )

    if metadata_file and clr_file:
        with st.spinner("Loading data..."):
            try:
                df_metadata = utils.load_uploaded_file(metadata_file)
                df_clr = utils.load_uploaded_file(clr_file)

                format_type = utils.detect_table_format(df_clr, filename=clr_file.name)
                st.caption(f"Detected format: {format_type.upper()} ({clr_file.name})")

                st.markdown("#### 3. Select Sample ID Column")
                detected_col = utils.auto_detect_sample_column(df_metadata.columns)
                default_index = df_metadata.columns.index(detected_col) if detected_col else 0

                metadata_sample_col = st.selectbox(
                    "Which column contains the sample IDs in metadata?",
                    options=df_metadata.columns,
                    index=default_index,
                )

                if st.button("Load Data", type="primary"):
                    df_merged, metadata_cols, feature_cols, format_type, is_clr = utils.merge_data(
                        df_clr, df_metadata, metadata_sample_col, clr_filename=clr_file.name
                    )
                    _store_loaded_data(
                        df_merged,
                        metadata_cols,
                        feature_cols,
                        format_type,
                        is_clr,
                        dataset_label=f"Manual upload ({clr_file.name})",
                    )
                    st.session_state.discovered_datasets = []
                    st.session_state.discovered_archive_bytes = None
                    data_type = "CLR-transformed" if is_clr else "Raw counts"
                    st.success(f"Data loaded. Scale detected: {data_type}.")
                    st.rerun()

            except Exception as e:
                st.error(f"Error loading data: {e}")
                import traceback
                with st.expander("Show error details"):
                    st.code(traceback.format_exc())


def render():
    """Render the upload/data loading view."""

    st.markdown("## Data Loading")

    # Show auto-load status
    if st.session_state.get("results_dir"):
        st.info(f"Results source: `{st.session_state.results_dir}`")

        auto_status = st.session_state.get("auto_load_status")
        if auto_status == "success":
            st.success("Auto-loaded data from results source.")
        elif auto_status == "files_not_found":
            st.warning(
                "Expected files (normalization/clr_wide_N_D_data.tsv or clr_wide_N_D.tsv, "
                "and exports/r_phyloseq/sample_data.tsv or metadata.tsv) not found in results source."
            )
        elif auto_status and auto_status.startswith("error:"):
            st.error(auto_status)
        elif auto_status == "needs_manual_selection":
            st.info("Sample ID column could not be auto-detected. Select it manually below.")

    # Check if data already loaded
    if st.session_state.get("data_loaded", False):
        loaded_label = st.session_state.get("loaded_dataset_label")
        if loaded_label:
            st.success(f"Data loaded: **{loaded_label}**")
        else:
            st.success("Data loaded.")

        rec_group = st.session_state.get("loaded_recommended_group")
        if rec_group:
            st.caption(
                f"Tip: Switch to **Data Exploration** in the sidebar and try grouping by `{rec_group}`."
            )

        format_type = st.session_state.get("format_type", "wide")
        scale_label = "CLR-transformed" if st.session_state.get("is_clr", False) else "Raw counts"
        st.caption(f"Detected table format: {format_type.upper()} | Scale: {scale_label}")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Samples", st.session_state.n_samples)
        with col2:
            st.metric("Features", st.session_state.n_features)
        with col3:
            st.metric("Metadata Columns", st.session_state.n_metadata_cols)
        with col4:
            st.metric("Format", format_type.upper())

        _render_dataset_switcher()

        st.markdown("### Data Preview")
        st.dataframe(
            st.session_state.df_merged.head(10),
            width="stretch",
            height=300,
        )

        if st.button("Clear Data and Load Different Files", type="secondary"):
            for key in _CLEAR_STATE_KEYS:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.auto_load_cleared = True
            st.rerun()

    else:
        # Handle pending auto-load requiring manual Sample ID selection (UX-08)
        pending_meta = st.session_state.get("pending_metadata")
        pending_clr = st.session_state.get("pending_clr")
        if pending_meta is not None and pending_clr is not None:
            st.markdown("### Complete Auto-Load: Select Sample ID Column")
            pending_clr_name = st.session_state.get("pending_clr_filename")
            selected_col = st.selectbox(
                "Which column contains the sample IDs in metadata?",
                options=list(pending_meta.columns),
                key="pending_sample_id_col",
            )
            if st.button("Load Auto-Discovered Data", type="primary", key="load_pending_btn"):
                try:
                    df_merged, metadata_cols, feature_cols, format_type, is_clr = utils.merge_data(
                        pending_clr, pending_meta, selected_col, clr_filename=pending_clr_name
                    )
                    _store_loaded_data(
                        df_merged,
                        metadata_cols,
                        feature_cols,
                        format_type,
                        is_clr,
                        dataset_label=st.session_state.get("pending_dataset_label"),
                        recommended_group=st.session_state.get("pending_recommended_group"),
                    )
                    st.session_state.auto_load_status = "success"
                    for k in (
                        "pending_metadata",
                        "pending_clr",
                        "pending_clr_filename",
                        "pending_metadata_filename",
                        "pending_dataset_label",
                        "pending_recommended_group",
                    ):
                        if k in st.session_state:
                            del st.session_state[k]
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading auto-discovered data: {e}")
            st.markdown("---")

        tab_examples, tab_auto, tab_manual = st.tabs(
            ["Quick Load Example", "Auto-Load Folder or .tar.gz", "Manual TSV Upload"]
        )
        with tab_examples:
            _render_quick_examples_tab()
        with tab_auto:
            _render_auto_load_tab()
        with tab_manual:
            _render_manual_upload_tab()
