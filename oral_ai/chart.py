"""Draws the dental chart used as the photo frame: both arches, seen from the biting side, as SVG paths.

Tooth widths are average crown widths in millimetres, so the drawing has real proportions.
"""
import math

UPPER = (8.5, 6.5, 7.5, 7.0, 7.0, 10.0, 9.5)      # central incisor to second molar
LOWER = (5.3, 5.7, 6.8, 7.0, 7.1, 11.0, 10.5)
DEPTH = (5.0, 5.0, 7.0, 8.8, 8.8, 10.6, 10.4)


def _arch(widths, half_width, height, down):
    """Teeth placed one after another along half an ellipse, then mirrored."""
    steps = 4000
    points = [(half_width * math.sin(a), height * (1 - math.cos(a))) for a in (math.pi / 2 * 1.12 * i / steps for i in range(steps + 1))]
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    scale, teeth, position, i = lengths[-1] / sum(widths), [], 0.0, 0
    for width, depth in zip(widths, DEPTH):
        middle = position + width * scale / 2
        position += width * scale
        while lengths[i] < middle:
            i += 1
        (x0, y0), (x1, y1) = points[max(i - 20, 0)], points[min(i + 20, steps)]
        angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
        teeth.append((points[i][0], points[i][1], angle, width * scale * 0.93, depth * scale))
    out = []
    for side in (-1, 1):
        for x, y, angle, w, d in (reversed(teeth) if side < 0 else teeth):
            y, angle = (y, angle * side) if down else (-y, -angle * side)
            r = min(w, d) * 0.36
            out.append(f'<rect x="{-w / 2:.1f}" y="{-d / 2:.1f}" width="{w:.1f}" height="{d:.1f}" rx="{r:.1f}" '
                       f'transform="translate({x * side:.1f} {y:.1f}) rotate({angle:.1f})"/>')
    return out


def dental_chart():
    """28 teeth, upper arch first, each arch from the viewer's left to right."""
    upper = ''.join(_arch(UPPER, 76, 78, True))
    lower = ''.join(_arch(LOWER, 69, 74, False))
    return ('<svg viewBox="-112 -8 224 224" aria-hidden="true" focusable="false">'
            f'<g transform="translate(0 4)">{upper}</g><g transform="translate(0 204)">{lower}</g></svg>')
