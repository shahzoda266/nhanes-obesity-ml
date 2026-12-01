"""Smoke tests: every page of the Streamlit app renders without an exception."""
import pytest

from obesity_ml import config as C

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = ["views/overview.py", "views/explorer.py", "views/preprocessing.py", "views/train.py",
         "views/evaluate.py", "views/predict.py"]
READY = (C.MODELS_DIR / "final_model_no_ethnicity.joblib").exists()


@pytest.mark.skipif(not READY, reason="run the notebook first to create the app artefacts")
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    if page != PAGES[0]:
        at.switch_page(page)
        at.run()
    assert not at.exception, at.exception


@pytest.mark.skipif(not READY, reason="run the notebook first to create the app artefacts")
def test_train_page_trains_a_model():
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=180)
    at.run()
    at.switch_page("views/train.py")
    at.run()
    at.button[0].click()
    at.run()
    assert not at.exception, at.exception
    assert "train_result" in at.session_state
    assert 0.55 < at.session_state["train_result"]["cv_mean"] < 0.75
