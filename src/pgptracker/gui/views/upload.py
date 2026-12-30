"""
Upload/Data Loading view with smart auto-discovery.
"""

import streamlit as st
import polars as pl
from pathlib import Path
from pgptracker.gui import utils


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

    glob_matches = sorted((results_dir / "normalization").glob("clr_wide_N_D_*.tsv"))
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


def auto_load_from_directory(results_dir: Path):
    """
    Automatically load CLR data and metadata from results directory.
    Stores data in session state without displaying messages.

    Args:
        results_dir: Path to pipeline results directory
    """
    # Respect explicit Clear Data and only auto-load once
    if st.session_state.get('auto_load_cleared', False) or st.session_state.get('auto_load_attempted', False):
        return

    st.session_state.auto_load_attempted = True

    # Look for expected files
    clr_file = _discover_clr_file(results_dir)
    metadata_file = _discover_metadata_file(results_dir)

    if clr_file is not None and metadata_file is not None:
        try:
            # Load files with caching
            df_clr = utils.load_tsv_file(clr_file)
            df_metadata = utils.load_tsv_file(metadata_file)

            # Auto-detect sample column
            metadata_sample_col = utils.auto_detect_sample_column(df_metadata.columns)
            if not metadata_sample_col:
                # Store for manual selection
                st.session_state.pending_metadata = df_metadata
                st.session_state.pending_clr = df_clr
                st.session_state.pending_clr_filename = clr_file.name
                st.session_state.pending_metadata_filename = metadata_file.name
                st.session_state.auto_load_status = "needs_manual_selection"
                return

            # Merge data
            df_merged, metadata_cols, feature_cols, format_type, is_clr = utils.merge_data(
                df_clr, df_metadata, metadata_sample_col, clr_filename=clr_file.name
            )

            # Store in session state
            st.session_state.df_merged = df_merged
            st.session_state.metadata_cols = metadata_cols
            st.session_state.feature_cols = feature_cols
            st.session_state.format_type = format_type
            st.session_state.is_clr = is_clr
            st.session_state.n_samples = _count_samples(df_merged, format_type)
            st.session_state.n_features = len(feature_cols)
            st.session_state.n_metadata_cols = len(metadata_cols)
            st.session_state.data_loaded = True
            st.session_state.auto_load_status = "success"

        except Exception as e:
            st.session_state.auto_load_status = f"error: {e}"
    else:
        st.session_state.auto_load_status = "files_not_found"


def render():
    """Render the upload/data loading view."""

    st.markdown("## Data Loading")

    # Show auto-load status
    if st.session_state.get('results_dir'):
        st.info(f"Results directory: `{st.session_state.results_dir}`")

        # Display auto-load status messages
        auto_status = st.session_state.get('auto_load_status')
        if auto_status == "success":
            st.success("Auto-loaded data from results directory.")
        elif auto_status == "files_not_found":
            st.warning(
                "Expected files (normalization/clr_wide_N_D_data.tsv or clr_wide_N_D.tsv, "
                "and exports/r_phyloseq/sample_data.tsv or metadata.tsv) not found in results directory."
            )
        elif auto_status and auto_status.startswith("error:"):
            st.error(auto_status)
        elif auto_status == "needs_manual_selection":
            st.info("Sample ID column could not be auto-detected. Select it manually below.")

    # Check if data already loaded
    if st.session_state.get('data_loaded', False):
        st.success("Data loaded.")

        # Show format type
        format_type = st.session_state.get('format_type', 'wide')
        st.caption(f"Detected table format: {format_type.upper()}")

        # Show summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Samples", st.session_state.n_samples)
        with col2:
            st.metric("Features", st.session_state.n_features)
        with col3:
            st.metric("Metadata Columns", st.session_state.n_metadata_cols)
        with col4:
            st.metric("Format", format_type.upper())

        # Show preview (Streamlit supports Polars DataFrames directly)
        st.markdown("### Data Preview")
        st.dataframe(
            st.session_state.df_merged.head(10),
            width='stretch',
            height=300
        )

        # Option to reset
        if st.button("Clear Data and Load Different Files", type="secondary"):
            # Clear all data from session state and suppress immediate sys.argv re-auto-load
            for key in ['data_loaded', 'df_merged', 'metadata_cols', 'feature_cols',
                       'format_type', 'is_clr', 'n_samples', 'n_features', 'n_metadata_cols',
                       'auto_load_attempted', 'auto_load_status',
                       'pending_metadata', 'pending_clr',
                       'pending_clr_filename', 'pending_metadata_filename']:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.auto_load_cleared = True
            st.rerun()

    else:
        # Handle pending auto-load requiring manual Sample ID selection (UX-08)
        pending_meta = st.session_state.get('pending_metadata')
        pending_clr = st.session_state.get('pending_clr')
        if pending_meta is not None and pending_clr is not None:
            st.markdown("### Complete Auto-Load: Select Sample ID Column")
            pending_clr_name = st.session_state.get('pending_clr_filename')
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
                    st.session_state.df_merged = df_merged
                    st.session_state.metadata_cols = metadata_cols
                    st.session_state.feature_cols = feature_cols
                    st.session_state.format_type = format_type
                    st.session_state.is_clr = is_clr
                    st.session_state.n_samples = _count_samples(df_merged, format_type)
                    st.session_state.n_features = len(feature_cols)
                    st.session_state.n_metadata_cols = len(metadata_cols)
                    st.session_state.data_loaded = True
                    st.session_state.auto_load_status = "success"
                    for k in ('pending_metadata', 'pending_clr', 'pending_clr_filename', 'pending_metadata_filename'):
                        if k in st.session_state:
                            del st.session_state[k]
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading auto-discovered data: {e}")
            st.markdown("---")
        # Manual upload interface
        st.markdown("### Manual Upload")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 1. Upload Metadata")
            metadata_file = st.file_uploader(
                "metadata file",
                type=["tsv", "csv", "txt", "gz"],
                key="metadata_upload",
                help="Upload your metadata file (TSV, CSV, or compressed .gz)"
            )

        with col2:
            st.markdown("#### 2. Upload CLR/Feature Data")
            clr_file = st.file_uploader(
                "CLR or feature data",
                type=["tsv", "csv", "txt", "gz"],
                key="clr_upload",
                help="Upload your CLR-transformed data (TSV, CSV, or compressed .gz)\n"
                     "Supports both WIDE (N×D) and LONG/STRATIFIED formats"
            )

        # Process uploads
        if metadata_file and clr_file:
            with st.spinner("Loading data..."):
                try:
                    # Load files
                    df_metadata = utils.load_uploaded_file(metadata_file)
                    df_clr = utils.load_uploaded_file(clr_file)

                    # Detect format (using filename for better accuracy)
                    format_type = utils.detect_table_format(df_clr, filename=clr_file.name)
                    st.caption(f"Detected format: {format_type.upper()} ({clr_file.name})")

                    # Let user select sample column
                    st.markdown("#### 3. Select Sample ID Column")
                    detected_col = utils.auto_detect_sample_column(df_metadata.columns)
                    default_index = df_metadata.columns.index(detected_col) if detected_col else 0

                    metadata_sample_col = st.selectbox(
                        "Which column contains the sample IDs in metadata?",
                        options=df_metadata.columns,
                        index=default_index
                    )

                    if st.button("Load Data", type="primary"):
                        # Merge data
                        df_merged, metadata_cols, feature_cols, format_type, is_clr = utils.merge_data(
                            df_clr, df_metadata, metadata_sample_col, clr_filename=clr_file.name
                        )

                        # Store in session state
                        st.session_state.df_merged = df_merged
                        st.session_state.metadata_cols = metadata_cols
                        st.session_state.feature_cols = feature_cols
                        st.session_state.format_type = format_type
                        st.session_state.is_clr = is_clr
                        st.session_state.n_samples = _count_samples(df_merged, format_type)
                        st.session_state.n_features = len(feature_cols)
                        st.session_state.n_metadata_cols = len(metadata_cols)
                        st.session_state.data_loaded = True

                        # Show data type detection result
                        data_type = "CLR-transformed" if is_clr else "Raw counts"
                        st.success(f"Data loaded. Scale detected: {data_type}.")
                        st.rerun()

                except Exception as e:
                    st.error(f"Error loading data: {e}")
                    import traceback
                    with st.expander("Show error details"):
                        st.code(traceback.format_exc())
