"""
PGPTracker Stage 2 Data Explorer (Streamlit).

Interactive viewer for CLR-transformed and raw microbiome feature tables.
"""

import streamlit as st
import sys
from pathlib import Path

# Configure page
st.set_page_config(
    page_title="PGPTracker Stage 2 Explorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import views
from pgptracker.gui.views import upload, exploration
from pgptracker.gui import state


def main():
    """Main application entry point."""

    state.init_session_state()

    st.markdown(
        """
        <div style="padding: 0.75rem 1.25rem; border-left: 4px solid #0072B2; margin-bottom: 1.5rem;">
            <h1 style="margin: 0; font-size: 1.85rem; color: #1A202C;">PGPTracker Stage 2 Data Explorer</h1>
            <p style="margin: 0.25rem 0 0 0; font-size: 0.95rem; color: #4A5568;">
                Interactive exploration of CLR-transformed and raw feature tables
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check for auto-load directory or Stage 2 .tar.gz archive from command line
    if len(sys.argv) > 1 and not st.session_state.get("auto_load_cleared", False):
        results_dir_str = sys.argv[1]
        results_path = Path(results_dir_str)
        if results_path.exists() and (
            results_path.is_dir() or upload.discovery.is_supported_archive(results_path)
        ):
            st.session_state.results_dir = results_path
            upload.auto_load_from_path(results_path)
        else:
            st.warning(
                f"Provided path does not exist or is not a directory or Stage 2 archive: {results_dir_str}"
            )

    # Sidebar navigation
    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio(
            "Select View:",
            ["Upload Data", "Data Exploration"],
            label_visibility="collapsed",
        )

        if st.session_state.get("data_loaded", False):
            st.markdown("---")
            st.markdown("### Data Summary")
            st.metric("Samples", st.session_state.n_samples)
            st.metric("Features", st.session_state.n_features)
            st.metric("Metadata Columns", st.session_state.n_metadata_cols)

    # Route to active view
    if page == "Upload Data":
        upload.render()
    elif page == "Data Exploration":
        exploration.render()


if __name__ == "__main__":
    main()
