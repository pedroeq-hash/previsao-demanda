import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
RAIZ = Path(__file__).resolve().parent.parent

# Roda em outro processo: os outros testes já importaram scikit-learn e matplotlib.
CODIGO = """
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app/streamlit_app.py", default_timeout=60).run()
assert not at.exception, at.exception
assert at.metric[0].value == "50,2%", at.metric[0].value
pesadas = {"sklearn", "matplotlib"} & set(sys.modules)
assert not pesadas, f"o app importou {pesadas}, que não estão na imagem"
"""


def test_app_roda_sem_scikit_learn_nem_matplotlib():
    subprocess.run([sys.executable, "-c", CODIGO], cwd=RAIZ, check=True)
