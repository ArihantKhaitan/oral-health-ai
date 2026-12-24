"""One-page HTML report the user can save or print and take to a dentist."""
import base64
import io
from html import escape

from PIL import Image

from .content import get_disease_info, translate


def _data_uri(image, width=520):
    image = (image if isinstance(image, Image.Image) else Image.fromarray(image)).convert('RGB')
    image.thumbnail((width, width))
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


def build_report(result, image, lang, risks, warnings, alert_level, when=''):
    """Return the report as an HTML string. `risks` and `warnings` are lists of text keys."""
    def t(key):
        return escape(translate(key, lang))

    def bullets(keys):
        return '<ul>' + ''.join(f'<li>{t(k)}</li>' for k in keys) + '</ul>' if keys else f'<p>{t("report_none")}</p>'

    if result.status == 'not_mouth':
        finding = f'<h2>{t("not_mouth_title")}</h2><p>{t("not_mouth_msg")}</p>'
    elif result.status == 'ok':
        info = get_disease_info(result.top, lang)
        finding = f'<p>{t("closest_match")}</p><h2>{t("disease_" + result.top)}</h2><p>{escape(info["description"])}</p><p><b>{escape(info["urgency"])}</b></p>'
    else:
        finding = f'<h2>{t("unsure_title")}</h2><p>{t("unsure_msg")}</p>'
    rows = ''.join(f'<tr><td>{t("disease_" + c)}</td><td>{s:.0f}%</td></tr>' for c, s in list(result.scores.items())[:5])
    heat = f'<figure><img src="{_data_uri(result.heatmap)}" alt=""><figcaption>{t("heatmap_image")}</figcaption></figure>' if result.heatmap is not None else ''
    warn = f'<p class="alert">{t("warn_msg")}</p>' if warnings else ''
    return f'''<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t("report_title")}</title>
<style>
body {{ font: 16px/1.55 system-ui, "Noto Sans Devanagari", "Nirmala UI", sans-serif; color: #18205a; max-width: 760px; margin: 32px auto; padding: 0 20px; }}
header {{ border-bottom: 2px solid #2238c9; padding-bottom: 10px; }} h1 {{ font-size: 24px; margin: 0; }} h2 {{ font-size: 28px; margin: 0 0 6px; line-height: 1.25; }}
h3 {{ font-size: 16px; margin: 22px 0 4px; }} p {{ margin: 8px 0; }} ul {{ margin: 4px 0; padding-left: 20px; }}
.photos {{ display: flex; gap: 16px; margin: 20px 0; }} figure {{ flex: 1; margin: 0; }} img {{ width: 100%; }}
figcaption, .small {{ color: #4d5588; font-size: 14px; }} table {{ width: 100%; border-collapse: collapse; }} td {{ border-bottom: 1px solid #c5cdf0; padding: 6px 0; }}
td:last-child {{ text-align: right; }} .alert {{ background: #fdeeea; color: #b9200b; padding: 12px 14px; font-weight: 600; }}
@media print {{ body {{ margin: 0 auto; }} .alert {{ border: 1px solid #b9200b; }} }}
</style></head><body>
<header><h1>{t("report_title")}</h1><p>Oral Health AI<br>{t("report_date")}: {escape(when)}</p></header>
{warn}{finding}
<div class="photos"><figure><img src="{_data_uri(image)}" alt=""><figcaption>{t("your_photo")}</figcaption></figure>{heat}</div>
<h3>{t("suspicious_title")}: {result.suspicious:.0f}%</h3><p>{t("alert_level")}: {alert_level * 100:.0f}%. {t("suspicious_flag" if result.flagged else "suspicious_ok")}</p>
<h3>{t("report_scores")}</h3><table>{rows}</table>
<h3>{t("report_warn")}</h3>{bullets(warnings)}
<h3>{t("report_risk")}</h3>{bullets(risks)}
<p class="small">{t("disclaimer_text")}</p>
</body></html>'''
