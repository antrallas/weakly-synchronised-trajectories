# Author: Anthony S. Miller, University of Essex
# Date: 17/10/2025
# =============================================================================
# Site-specific SGE settings, read by submit_all.sh. Edit for your cluster.
# =============================================================================
# The conda environment with Python, NumPy, SciPy, pandas, matplotlib, TensorFlow and h5py
# (see environment.yml).
CONDA_ENV=Research2024

# Extra qsub options, e.g. e-mail on abort/end and nodes to avoid:
#   QSUB_OPTS="-M you@example.ac.uk -m ae -l hostname=!node-a,hostname=!node-b"
QSUB_OPTS=""
