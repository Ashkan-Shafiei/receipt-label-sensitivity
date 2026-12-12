"""LabelLens web app.

Each run gets its own private working folder. The system temp folder is shared on multi-user servers, where a fixed
name such as /tmp/gradio may already belong to someone else. This must run before gradio is imported.
"""

import atexit
import os
from pathlib import Path
import shutil
import tempfile

WORKDIR = Path(tempfile.mkdtemp(prefix="labellens-"))
atexit.register(shutil.rmtree, WORKDIR, ignore_errors=True)  # uploads and exports do not outlive the app
os.environ.setdefault("GRADIO_TEMP_DIR", str(WORKDIR / "gradio"))
