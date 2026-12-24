"""One-page HTML report the user can save or print and take to a dentist."""
import base64
import io
from datetime import datetime
from html import escape

from PIL import Image

from .content import get_disease_info, translate


def _data_uri(image, width=520):
    image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    image = image.convert('RGB')
    image.thumbnail((width, width))
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def build_report(result, image, lang, risks, warnings, alert_level, when=None):
    """Return the report as an HTML string. `risks` and `warnings` are lists of text keys."""
    t = lambda key: escape(translate(key, lang))
    when = when or datetime.now()
    rows = ''.join(f'<tr><td>{t("disease_" + c)}</td><td>{s:.1f}%</td></tr>' for c, s in list(result.scores.items())[:5])
    bullets = lambda keys: '<ul>' + ''.join(f'<li>{t(k)}</li>' for k in keys) + '</ul>' if keys else f'<p>{t("report_none")}</p>'
    if result.status == 'ok':
        info = get_disease_info(result.top, lang)
        finding = f'<h2>{t("closest_match")}: {escape(info["name"])} ({result.confidence:.0f}%)</h2><p>{escape(info["description"])}</p><p><b>{escape(info["urgency"])}</b></p>'
    else:
        finding = f'<h2>{t("unsure_title")}</h2><p>{t("unsure_msg")}</p>'
    alert = t('suspicious_flag') if result.flagged else t('suspicious_ok')
    warn = f'<p class="alert">{t("warn_msg")}</p>' if warnings else ''
    heat = f'<figure><img src="{_data_uri(result.heatmap)}" alt=""><figcaption>{t("heatmap_image")}</figcaption></figure>' if result.heatmap is not None else ''
    return f'''<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t("report_title")}</title>
<style>
body {{ font: 16px/1.55 system-ui, "Noto Sans Devanagari", "Nirmala UI", sans-serif; color: #1e293b; max-width: 760px; margin: 32px auto; padding: 0 20px; }}
h1 {{ font-size: 26px; margin: 0; }} h2 {{ font-size: 20px; margin: 24px 0 6px; }} h3 {{ font-size: 16px; margin: 20px 0 4px; }}
.meta {{ color: #475569; }} .photos {{ display: flex; gap: 16px; margin: 20px 0; }} figure {{ flex: 1; margin: 0; }} img {{ width: 100%; }}
figcaption {{ color: #475569; font-size: 14px; }} table {{ width: 100%; border-collapse: collapse; }} td {{ border-bottom: 1px solid #cbd5e1; padding: 6px 0; }}
td:last-child {{ text-align: right; }} .alert {{ background: #fee2e2; padding: 12px 14px; font-weight: 600; }} .small {{ font-size: 14px; color: #475569; }}
@media print {{ body {{ margin: 0 auto; }} }}
</style></head><body>
<h1>{t("report_title")}</h1><p class="meta">Oral Health AI · {t("report_date")}: {when:%d-%m-%Y %H:%M}</p>
{warn}{finding}
<div class="photos"><figure><img src="{_data_uri(image)}" alt=""><figcaption>{t("original_image")}</figcaption></figure>{heat}</div>
<h3>{t("suspicious_title")}: {result.suspicious:.0f}% ({t("alert_level")}: {alert_level * 100:.0f}%)</h3><p>{alert}</p>
<h3>{t("report_scores")}</h3><table>{rows}</table>
<h3>{t("report_warn")}</h3>{bullets(warnings)}
<h3>{t("report_risk")}</h3>{bullets(risks)}
<p class="small">{t("disclaimer_text")}</p><p class="small">{t("report_note")}</p>
</body></html>'''
