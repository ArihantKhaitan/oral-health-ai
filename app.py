"""Oral Health AI: Streamlit interface. Run with `streamlit run app.py`.

Author: Arihant Khaitan. License: MIT.
"""
import hashlib
import logging

import streamlit as st

from oral_ai import __version__
from oral_ai.content import get_disease_info, translate
from oral_ai.model import OralModel, load_photo, photo_issues
from oral_ai.report import build_report
from oral_ai.styles import CUSTOM_CSS

REPO = 'https://github.com/ArihantKhaitan/oral-health-ai'
SPACE = 'https://huggingface.co/spaces/Arihant2409/oral-health-ai'
LANGUAGES = {'en': 'English', 'hi': 'हिंदी'}
RISKS = {'risk_tobacco': '🚬', 'risk_paan': '🌿', 'risk_smoke': '🔥', 'risk_alcohol': '🍺'}
WARNINGS = ('warn_sore', 'warn_patch', 'warn_lump', 'warn_bleed', 'warn_open', 'warn_swallow')
CONDITIONS = ('Oral_Cancer', 'Leukoplakia', 'Submucous_Fibrosis', 'Lichen_Planus', 'Ulcers', 'Gingivitis',
              'Caries', 'Calculus', 'Tooth Discoloration', 'Hypodontia', 'Normal_Mouth')
DOTS = {'high': '🔴', 'medium': '🟠', 'low': '🟢'}
log = logging.getLogger('oral_health_ai')

st.set_page_config(
    page_title='Oral Health AI - मौखिक स्वास्थ्य AI', page_icon='🦷', layout='wide',
    menu_items={'Get Help': REPO, 'Report a bug': f'{REPO}/issues',
                'About': f'**Oral Health AI v{__version__}**\n\nPhoto screening for mouth conditions. Not a diagnosis.\n\n© Arihant Khaitan'})


def t(key):
    return translate(key, st.session_state.get('language', 'en'))


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def card(icon, title, subtitle=''):
    sub = f'<p class="card-subtitle">{subtitle}</p>' if subtitle else ''
    html(f'<div class="card-header" style="margin:18px 0 8px"><div class="card-icon">{icon}</div>'
         f'<div><h3 class="card-title">{title}</h3>{sub}</div></div>')


def notice(level, text):
    html(f'<div class="notice notice-{level}">{text}</div>')


@st.cache_resource(show_spinner=False)
def get_model():
    return OralModel()


# ── Photo state ──────────────────────────────────────────────────────────────
# The photo lives in session state, separate from the upload and camera widgets, so changing a
# checkbox or the language keeps the result, and "Clear" really does start over.

def take_photo(widget_key):
    """Called only when the upload or camera widget changes."""
    file = st.session_state.get(widget_key)
    st.session_state.result = None
    st.session_state.photo_error = False
    st.session_state.photo = None
    if file is None:
        return
    try:
        st.session_state.photo = load_photo(file)
        st.session_state.photo_id = hashlib.sha256(file.getvalue()).hexdigest()[:12]
    except Exception:
        log.exception('Could not open the uploaded file')
        st.session_state.photo_error = True


def clear_photo():
    st.session_state.photo = st.session_state.result = None
    st.session_state.photo_error = False
    st.session_state.widget_round += 1      # new widget keys, so the old file is forgotten


def init_state():
    for key, value in {'language': 'en', 'photo': None, 'photo_id': '', 'photo_error': False,
                       'result': None, 'camera_on': False, 'widget_round': 0}.items():
        st.session_state.setdefault(key, value)


# ── Page sections ────────────────────────────────────────────────────────────

def render_header():
    html(f'<div class="logo-container"><span class="logo-icon">🦷</span>'
         f'<span class="logo-text">{t("app_title").replace("🦷 ", "")}</span></div>'
         f'<p class="app-subtitle">{t("intro")}</p>')
    middle = st.columns([1, 1, 1])[1]
    with middle:
        st.segmented_control(t('choose_language'), options=list(LANGUAGES), format_func=LANGUAGES.get, key='language_pick',
                             default=st.session_state.language, label_visibility='collapsed', width='stretch',
                             on_change=lambda: st.session_state.update(language=st.session_state.language_pick or st.session_state.language))


def render_sidebar(info):
    metrics = (info or {}).get('metrics')
    metric = lambda value, label: html(f'<div class="sidebar-metric"><div class="sidebar-metric-value">{value}</div>'
                                       f'<div class="sidebar-metric-label">{label}</div></div>')
    with st.sidebar:
        if metrics:
            st.markdown(f'### 📊 {t("model_performance")}')
            left, right = st.columns(2)
            with left:
                metric(f'{metrics["accuracy"]:.0%}', t('accuracy'))
                metric(f'{metrics["suspicious_sensitivity"]:.0%}', t('cancer_sens'))
            with right:
                metric(f'{metrics["balanced_accuracy"]:.0%}', t('balanced_accuracy'))
                metric(f'{metrics["suspicious_specificity"]:.0%}', t('healthy_spec'))
            st.caption(f'{t("metrics_note")} {t("tested_on")}: {metrics["test_photos"]:,}')
        st.markdown(f'### 🎯 {t("conditions")}')
        for name in CONDITIONS:
            level = get_disease_info(name)['risk_level']
            st.markdown(f'{DOTS[level]} {t("disease_" + name)}')
        st.markdown(f'### 🔗 {t("links")}')
        st.markdown(f'[GitHub]({REPO})  \n[Hugging Face]({SPACE})')


def render_questions():
    """Risk factors and warning signs. Returns the keys that were ticked."""
    card('📋', t('risk_title'), t('risk_subtitle'))
    columns = st.columns(2)
    risks = [k for i, (k, icon) in enumerate(RISKS.items()) if columns[i % 2].checkbox(f'{icon} {t(k)}', key=k)]
    level = 'high' if len(risks) >= 3 else 'medium' if risks else 'low'
    icon = {'high': '🚨', 'medium': '⚠️', 'low': '✅'}[level]
    count = f' ({len(risks)}/{len(RISKS)})' if risks else ''
    notice(level, f'{icon} {t("risk_" + level)}{count}: {t("risk_" + level + "_msg")}')

    card('🩺', t('warn_title'), t('warn_subtitle'))
    columns = st.columns(2)
    warnings = [k for i, k in enumerate(WARNINGS) if columns[i % 2].checkbox(t(k), key=k)]
    if warnings:
        notice('high', f'🚨 {t("warn_msg")}')
    return risks, warnings


def render_photo_input(model):
    card('📸', t('upload_title'), t('privacy'))
    with st.expander(f'💡 {t("photo_tips_title")}'):
        st.markdown('\n'.join(f'- {tip}' for tip in t('photo_tips')))
    upload_tab, camera_tab = st.tabs([t('upload_tab'), t('camera_tab')])
    n = st.session_state.widget_round
    with upload_tab:
        st.file_uploader(t('upload_prompt'), type=['jpg', 'jpeg', 'png', 'webp'], key=f'upload_{n}',
                         on_change=take_photo, args=(f'upload_{n}',))
    with camera_tab:
        if st.button(t('camera_disable') if st.session_state.camera_on else t('camera_enable'), key='camera_toggle', width='stretch'):
            st.session_state.camera_on = not st.session_state.camera_on
            st.rerun()
        if st.session_state.camera_on:
            st.camera_input(t('camera_prompt'), key=f'camera_{n}', on_change=take_photo, args=(f'camera_{n}',))
        else:
            st.info(t('enable_camera_hint'))

    if st.session_state.photo_error:
        st.error(t('bad_image'))
    photo = st.session_state.photo
    if photo is None:
        return
    if st.session_state.result is None:
        st.columns([1, 2, 1])[1].image(photo, caption=t('selected_image'), width='stretch')
    issues = photo_issues(photo)
    if issues:
        st.warning(f'**{t("quality_title")}:** ' + ' '.join(t('quality_' + i) for i in issues) + ' ' + t('quality_retake'))
    left, right = st.columns(2)
    right.button(t('clear_btn'), key='clear', width='stretch', on_click=clear_photo)
    if left.button(t('analyze_btn'), key='analyze', type='primary', width='stretch', disabled=model is None):
        with st.spinner(t('analyzing')):
            try:
                st.session_state.result = model.predict(photo)
            except Exception:
                log.exception('Prediction failed')
                st.error(t('analysis_failed'))
                return
        st.rerun()


def render_suspicious(result, alert_level):
    colour = '#ef4444' if result.flagged else '#22c55e'
    html(f'<div class="gauge-row" style="margin-top:22px"><b>{t("suspicious_title")}</b><b>{result.suspicious:.0f}%</b></div>'
         f'<div class="gauge"><div class="gauge-fill" style="width:{result.suspicious:.1f}%;background:{colour}"></div>'
         f'<div class="gauge-mark" style="left:{alert_level * 100:.1f}%"></div></div>'
         f'<div class="gauge-row"><span>{t("suspicious_desc")}</span><span style="white-space:nowrap;padding-left:16px">{t("alert_level")}: {alert_level:.0%}</span></div>')
    notice('high' if result.flagged else 'low', t('suspicious_flag') if result.flagged else t('suspicious_ok'))


def render_results(result, photo, risks, warnings, alert_level):
    lang = st.session_state.language
    card('📊', t('results_title'))
    if result.status == 'not_mouth':
        st.columns([1, 2, 1])[1].image(photo, width='stretch')
        notice('medium', f'{t("not_mouth_title")}. {t("not_mouth_msg")}')
        return

    left, right = st.columns(2)
    left.image(photo, caption=t('original_image'), width='stretch')
    if result.heatmap is not None:
        right.image(result.heatmap, caption=t('heatmap_image'), width='stretch')
        html(f'<div class="heatmap-legend">'
             f'<div class="heatmap-legend-item"><div class="legend-color legend-red"></div>{t("legend_high")}</div>'
             f'<div class="heatmap-legend-item"><div class="legend-color legend-yellow"></div>{t("legend_mid")}</div>'
             f'<div class="heatmap-legend-item"><div class="legend-color legend-blue"></div>{t("legend_low")}</div></div>'
             f'<p class="heatmap-description" style="text-align:center;margin:10px 0 0">{t("heatmap_desc")}</p>')

    if result.status == 'unsure':
        names = ', '.join(f'{t("disease_" + c)} ({s:.0f}%)' for c, s in list(result.scores.items())[:3])
        html(f'<div class="result-card result-card-medium"><div class="result-disease-name result-disease-name-medium">🤔 {t("unsure_title")}</div>'
             f'<p>{t("unsure_msg")}</p><p><b>{t("unsure_candidates")}:</b> {names}</p></div>')
    else:
        info = get_disease_info(result.top, lang)
        level = info['risk_level']
        html(f'<div class="result-card result-card-{level}"><div class="match-label">{t("closest_match")}</div>'
             f'<div class="result-disease-name result-disease-name-{level}">{info["emoji"]} {info["name"]}</div>'
             f'<p>{info["description"]}</p><p>{t("confidence")}: <b>{result.confidence:.0f}%</b></p>'
             f'<div class="urgency-badge urgency-badge-{level}">⏰ {info["urgency"]}</div></div>')

    render_suspicious(result, alert_level)

    if result.status == 'ok':
        sections = [('🔍', 'signs_shown', info['symptoms']), ('⚡', 'causes_title', info['causes']), ('💊', 'treatment_title', info['treatments'])]
        sections = [s for s in sections if s[2]]
        st.write('')
        for column, (icon, title, items) in zip(st.columns(len(sections)), sections):
            points = ''.join(f'<li>{item}</li>' for item in items[:6])
            with column:
                html(f'<div class="info-card"><div class="info-card-header"><span>{icon}</span>'
                     f'<span class="info-card-title">{t(title)}</span></div><ul class="info-list">{points}</ul></div>')

    with st.expander(f'📊 {t("all_scores")}'):
        html(''.join(f'<div class="prediction-bar-container"><div class="prediction-bar-label"><span class="prediction-bar-name">{t("disease_" + c)}</span>'
                     f'<span class="prediction-bar-value">{s:.1f}%</span></div><div class="prediction-bar-bg">'
                     f'<div class="prediction-bar-fill" style="width:{s:.1f}%"></div></div></div>' for c, s in result.scores.items()))

    st.download_button(f'📄 {t("download_report")}', build_report(result, photo, lang, risks, warnings, alert_level),
                       file_name=f'oral-screening-{st.session_state.photo_id}.html', mime='text/html', width='stretch', on_click='ignore')


def render_footer():
    html(f'<a href="https://www.google.com/maps/search/dentist+near+me" target="_blank" rel="noopener" class="dentist-btn">📍 {t("find_dentist")}</a>'
         f'<div class="disclaimer-box"><div class="disclaimer-title">⚠️ {t("disclaimer_title")}</div>'
         f'<div class="disclaimer-text">{t("disclaimer_text")}</div></div>')


def main():
    init_state()
    html(CUSTOM_CSS)
    try:
        model = get_model()
    except Exception:
        log.exception('Could not load the model')
        model = None
    render_sidebar(model and model.info)
    render_header()
    if model is None:
        st.error(t('model_missing'))
    risks, warnings = render_questions()
    render_photo_input(model)
    if st.session_state.result is not None and st.session_state.photo is not None:
        render_results(st.session_state.result, st.session_state.photo, risks, warnings, model.info['alert_level'])
    render_footer()


main()
