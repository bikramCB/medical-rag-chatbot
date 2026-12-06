#!/bin/sh
set -eu
# Four vCPUs on the app VM. Extra OpenMP threads oversubscribe Docling and slow a short paper.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
python src/app.py &
exec python -m streamlit run src/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
