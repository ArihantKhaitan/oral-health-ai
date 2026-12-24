import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from oral_ai.content import DISEASE_DATABASE, TRANSLATIONS, get_disease_info, translate
from oral_ai.model import NOT_A_MOUTH, OralModel, load_photo, overlay_heatmap, photo_issues
from oral_ai.report import build_report

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)


@pytest.fixture(scope='module')
def model():
    return OralModel()


def noise(w=300, h=200):
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_languages_have_the_same_text():
    assert TRANSLATIONS['en'].keys() == TRANSLATIONS['hi'].keys()
    for entry in DISEASE_DATABASE.values():
        assert entry['en'].keys() == entry['hi'].keys()
        assert entry['en']['risk_level'] == entry['hi']['risk_level']
        for part in ('symptoms', 'causes', 'treatments'):
            assert len(entry['en'][part]) == len(entry['hi'][part])


def test_every_class_has_text(model):
    for name in model.classes:
        assert f'disease_{name}' in TRANSLATIONS['en']
        assert name == NOT_A_MOUTH or get_disease_info(name, 'hi')


def test_translate_falls_back():
    assert translate('no_such_key', 'hi') == 'no_such_key'
    assert translate('results_title', 'fr') == TRANSLATIONS['en']['results_title']


def test_prediction_is_valid(model):
    result = model.predict(noise())
    probs, cam = model.run(noise())
    assert probs.sum() == pytest.approx(1, abs=1e-4)
    assert cam.shape == (len(model.classes), 7, 7)
    assert NOT_A_MOUTH not in result.scores
    assert list(result.scores.values()) == sorted(result.scores.values(), reverse=True)


def test_model_reacts_to_the_photo(model):
    """The v3 app gave 'Gingivitis, 100%' for every photo because the weights loaded wrongly."""
    photos = [noise(), Image.new('RGB', (300, 300), (200, 90, 90)), Image.new('RGB', (300, 300), 'white')]
    outputs = [model.run(p)[0] for p in photos]
    assert np.abs(outputs[0] - outputs[1]).max() > 0.01
    assert np.abs(outputs[1] - outputs[2]).max() > 0.01


def test_never_healthy_with_a_raised_suspicious_score(model, monkeypatch):
    probs = np.full(len(model.classes), 1e-4)
    probs[model.classes.index('Normal_Mouth')], probs[model.classes.index('Oral_Cancer')] = 0.62, 0.37
    monkeypatch.setattr(model, 'run', lambda image: (probs / probs.sum(), np.zeros((len(probs), 7, 7))))
    assert model.predict(noise()).status == 'unsure'


def test_mirror_image_gives_the_same_answer(model):
    photo = noise(224, 224)
    mirrored = photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    np.testing.assert_allclose(model.run(photo)[0], model.run(mirrored)[0], atol=1e-3)


def test_phone_rotation_is_applied():
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    Image.new('RGB', (400, 200)).save(buf, 'JPEG', exif=exif)
    buf.seek(0)
    assert load_photo(buf).size == (200, 400)


def test_photo_issues():
    assert 'dark' in photo_issues(Image.new('RGB', (400, 400), (10, 10, 10)))
    assert 'bright' in photo_issues(Image.new('RGB', (400, 400), 'white'))
    assert 'small' in photo_issues(noise(100, 100))
    assert photo_issues(noise(600, 400)) == []


def test_heatmap_keeps_proportions():
    assert overlay_heatmap(noise(300, 150), rng.normal(size=(7, 7))).shape == (320, 640, 3)
    assert overlay_heatmap(noise(300, 150), -np.ones((7, 7))).shape == (320, 640, 3)


@pytest.mark.parametrize('lang', ['en', 'hi'])
def test_report(model, lang):
    result = model.predict(noise())
    report = build_report(result, noise(), lang, ['risk_paan'], ['warn_sore'], model.info['alert_level'])
    assert translate('warn_sore', lang) in report
    assert translate('risk_paan', lang) in report


def test_app_runs_and_switches_language():
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
    assert not app.exception
    app.checkbox(key='warn_sore').check().run()
    assert any(TRANSLATIONS['en']['warn_msg'] in m.value for m in app.markdown)
    app.session_state['language'] = 'hi'
    app.run()
    assert not app.exception
    assert any(TRANSLATIONS['hi']['warn_msg'] in m.value for m in app.markdown)


def test_model_info_is_complete():
    info = json.loads((ROOT / 'model' / 'model_info.json').read_text(encoding='utf-8'))
    assert 0 < info['alert_level'] < 1 and 0 < info['unsure_below'] < 1
    assert (ROOT / 'model' / info['file']).stat().st_size > 1_000_000
