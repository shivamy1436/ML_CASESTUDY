"""
ui.py
=====
Look & feel of the Streamlit app:

* GLOBAL_CSS          - page styling (sunny background, animated cards, buttons, tabs)
* background_css()    - animated scene used as the FULL-PAGE BACKGROUND (behind all content):
                        sun with rotating rays, light beams falling on solar panels, drifting
                        clouds, a house with a roof array.  The panel angle, the shadow and
                        the brightness follow the user's inputs!
* status_chips_html() - small chips that show the current tilt / shading / irradiance
* energy_flow_html()  - animated "sun -> panels -> inverter -> home" energy flow with
                        count-up numbers.

Everything is drawn with inline SVG + CSS (no image files, no internet needed).
The background is an SVG turned into a CSS background image; the energy-flow card is shown
with streamlit.components.v1.html (inside an iframe).
"""

import base64
import math
from html import escape

# ----------------------------------------------------------------------
# Sky "moods" (time of day) for the hero scene
# ----------------------------------------------------------------------
MOODS = {
    "Noon": dict(sky=("#3B82F6", "#93C5FD", "#FEF3C7"), sun_y=80, glow="#FDE68A",
                 hill_back="#A3E635", hill_mid="#84CC16", hill_front="#65A30D", cloud=0.95),
    "Sunrise": dict(sky=("#6366F1", "#F9A8D4", "#FED7AA"), sun_y=150, glow="#FDBA74",
                    hill_back="#BEF264", hill_mid="#A3E635", hill_front="#84CC16", cloud=0.8),
    "Sunset": dict(sky=("#4C1D95", "#EA580C", "#FCD34D"), sun_y=160, glow="#FB923C",
                   hill_back="#84CC16", hill_mid="#65A30D", hill_front="#4D7C0F", cloud=0.65),
}

SUN_X = 600
HOUSE_X = 800          # left end of the house roof
ROOF_Y = 262           # height where the roof starts
ROOF_HALF = 130        # half of the house width
ARRAY_X = 575          # ground-mounted array
ARRAY_Y = 255


def _clamp(value, low, high):
    return max(low, min(high, value))


# ----------------------------------------------------------------------
# Global CSS for the Streamlit page
# ----------------------------------------------------------------------
GLOBAL_CSS = """
<style>
@keyframes fadeUp   {from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: translateY(0);}}
@keyframes sunPulse {0%,100% {box-shadow: 0 0 0 6px rgba(245,158,11,.25), 0 0 26px 10px rgba(245,158,11,.40);}
                     50%     {box-shadow: 0 0 0 10px rgba(245,158,11,.18), 0 0 44px 18px rgba(245,158,11,.60);}}
@keyframes btnGlow  {0%,100% {box-shadow: 0 4px 14px rgba(234,88,12,.35);}
                     50%     {box-shadow: 0 4px 26px rgba(234,88,12,.70);}}

/* ---------- the animated scene is painted on .stApp (see background_css) ---------- */
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stBottom"] {background: transparent !important;}
/* frosted-glass panel keeps the text readable while the scene shows through */
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1250px; margin: 1.2rem auto; padding: 1.6rem 2.2rem 2rem 2.2rem !important;
    background: rgba(255, 252, 242, .38); -webkit-backdrop-filter: blur(1.5px); backdrop-filter: blur(1.5px);
    border: 1px solid rgba(255, 255, 255, .7); border-radius: 28px;
    box-shadow: 0 12px 40px rgba(120, 53, 15, .18);
}
.block-container p, .block-container label, .block-container li {text-shadow: 0 1px 3px rgba(255,255,255,.9);}
.card p, .card li, .card h4 {text-shadow: none;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: .2rem 0 .6rem 0;}
.chip {background: rgba(255,255,255,.85); color: #78350F; font-weight: 700; font-size: .85rem;
       padding: 5px 12px; border-radius: 999px; box-shadow: 0 2px 8px rgba(0,0,0,.12);
       animation: fadeUp .7s ease both; transition: transform .2s ease;}
.chip:hover {transform: translateY(-2px) scale(1.04);}

/* ---------- title: dark amber with a soft white glow (readable on every sky) ---------- */
h1 {font-weight: 800 !important; color: #7C2D12 !important;
    text-shadow: 0 0 14px rgba(255,255,255,.95), 0 2px 4px rgba(255,255,255,.8);}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFF1CC 0%, #FFE29A 100%);
    border-right: 1px solid #F8D77A;
}
[data-testid="stSidebar"] h2 {color: #92400E; font-size: 1.15rem;}
.sun-logo {width: 54px; height: 54px; border-radius: 50%; margin: .3rem auto 1rem auto;
           background: radial-gradient(circle at 35% 35%, #FFFBD0, #FBBF24 60%, #F59E0B);
           animation: sunPulse 3.2s ease-in-out infinite;}
.sidebar-title {text-align:center; font-weight:800; color:#92400E; margin-bottom:.4rem;}

/* ---------- button ---------- */
.stButton button {
    background: linear-gradient(135deg, #F59E0B, #EA580C); color: #fff; border: none;
    border-radius: 14px; font-weight: 700; padding: .65rem 1.2rem; width: 100%;
    transition: transform .25s ease, filter .25s ease;
    animation: btnGlow 2.6s ease-in-out infinite;
}
.stButton button:hover {transform: translateY(-3px) scale(1.02); filter: brightness(1.08); color: #fff;}
.stButton button:active {transform: scale(.98);}

/* ---------- cards & metrics ---------- */
.card {background: #ffffff; border: 1px solid #FDE68A; border-radius: 16px; padding: 1.1rem 1.4rem;
       margin: .8rem 0; color: #1F2937; box-shadow: 0 4px 14px rgba(180,83,9,.10);
       animation: fadeUp .7s ease both; transition: transform .25s ease, box-shadow .25s ease;}
.card:hover {transform: translateY(-3px); box-shadow: 0 10px 26px rgba(180,83,9,.18);}
.card h4 {margin-top: 0; color: #B45309;}
[data-testid="stMetric"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #FFF8E1 100%);
    border: 1px solid #FDE68A; border-left: 6px solid #F59E0B; border-radius: 14px;
    padding: .9rem 1.1rem; box-shadow: 0 4px 14px rgba(180,83,9,.10);
    animation: fadeUp .8s ease both;
    transition: transform .25s ease, box-shadow .25s ease, border-left-color .25s ease;
}
[data-testid="stMetric"]:hover {transform: translateY(-5px); border-left-color: #EA580C;
                                box-shadow: 0 12px 28px rgba(234,88,12,.22);}
[data-testid="stMetricValue"] {color: #B45309;}
[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {animation-delay: .12s;}
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {animation-delay: .24s;}
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {animation-delay: .36s;}

/* ---------- tabs ---------- */
button[data-baseweb="tab"] {transition: background .25s ease, color .25s ease, transform .2s ease;
                            border-radius: 10px 10px 0 0;}
button[data-baseweb="tab"]:hover {background: #FFF1CC; transform: translateY(-2px);}
button[data-baseweb="tab"][aria-selected="true"] {color: #B45309; font-weight: 700;}

/* ---------- alerts, charts, tables ---------- */
[data-testid="stAlert"] {border-radius: 14px; animation: fadeUp .6s ease both;}
[data-testid="stImage"] img, [data-testid="stPyplot"] img {border-radius: 14px;}
iframe {border: none; border-radius: 22px;}
.small-note {font-size: .85rem; color: #6B7280;}

@media (prefers-reduced-motion: reduce) {
    * {animation: none !important; transition: none !important;}
}
</style>
"""

SIDEBAR_LOGO = """
<div class="sun-logo"></div>
<div class="sidebar-title">Solar Control Panel</div>
"""


# ----------------------------------------------------------------------
# Animated hero scene
# ----------------------------------------------------------------------
def _roof_panels_svg(tilt_deg, shading_pct):
    """Panel strip lying on the left roof slope (rotated by the roof tilt)."""
    t = math.radians(tilt_deg)
    slope_len = ROOF_HALF / math.cos(t)
    n = 5
    gap = 4
    pw = (slope_len - 14 - gap * (n - 1)) / n
    panels = []
    for i in range(n):
        x = 7 + i * (pw + gap)
        panels.append(
            f'<rect x="{x:.1f}" y="-21" width="{pw:.1f}" height="19" rx="2" fill="url(#panelGrad)" '
            f'stroke="#BFDBFE" stroke-width="1"/>'
            f'<line x1="{x + pw / 2:.1f}" y1="-21" x2="{x + pw / 2:.1f}" y2="-2" stroke="#93C5FD" stroke-width=".7" opacity=".8"/>'
            f'<line x1="{x:.1f}" y1="-11.5" x2="{x + pw:.1f}" y2="-11.5" stroke="#93C5FD" stroke-width=".7" opacity=".8"/>'
        )
    shade_w = slope_len * shading_pct / 100.0
    return f"""
    <g transform="translate({HOUSE_X},{ROOF_Y}) rotate({-tilt_deg:.2f})">
      <clipPath id="roofClip"><rect x="0" y="-22" width="{slope_len:.1f}" height="22"/></clipPath>
      <rect x="0" y="-3" width="{slope_len:.1f}" height="5" fill="#475569"/>
      {''.join(panels)}
      <g clip-path="url(#roofClip)"><rect class="glint" x="-60" y="-22" width="34" height="22" fill="url(#glintGrad)"/></g>
      <rect x="0" y="-22" width="{shade_w:.1f}" height="22" fill="#0F172A" opacity=".5"/>
    </g>""", slope_len


def _scene_svg(tilt, shading, irradiance, mood, background=False):
    m = MOODS.get(mood, MOODS["Noon"])
    draw_tilt = _clamp(float(tilt), 8.0, 50.0)          # keep the drawing readable
    shading = _clamp(float(shading), 0.0, 100.0)
    strength = 0.35 + 0.65 * _clamp((float(irradiance) - 3.0) / 4.0, 0.0, 1.0)
    if background:      # tall full-page version: sun high up, houses bigger and at the bottom right
        vb_h, hills_dy, cloud_dy, k, dx, fy = 900, 560, 70, 1.4, 0, 900
        sx = (500 - dx) / k
        sun_y = 338 + (190 + (m["sun_y"] - 80) * 1.6 - fy) / k
        sun_k = 0.95
    else:               # wide banner version
        vb_h, hills_dy, cloud_dy, k, dx, fy = 340, 0, 0, 1.0, 0, 338
        sx = SUN_X
        sun_y = m["sun_y"]
        sun_k = 1.0
    fg = f"translate({dx},{fy}) scale({k}) translate(0,-338)"      # foreground group transform
    t = math.radians(draw_tilt)

    roof_panels, slope_len = _roof_panels_svg(draw_tilt, shading)
    peak_y = ROOF_Y - ROOF_HALF * math.tan(t)

    # points where the beams touch the panels
    ground_pts = [(ARRAY_X + 22 + i * 50, ARRAY_Y) for i in range(4)]
    roof_pts = []
    for frac in (0.15, 0.35, 0.55, 0.75, 0.92):
        d = slope_len * frac
        x = HOUSE_X + d * math.cos(t) - 10 * math.sin(t)
        y = ROOF_Y - d * math.sin(t) - 10 * math.cos(t)
        roof_pts.append((x, y))
    beams = "".join(
        f'<line class="beam" x1="{sx}" y1="{sun_y}" x2="{x:.1f}" y2="{y:.1f}" '
        f'style="animation-delay:-{i * 0.35:.2f}s"/>'
        for i, (x, y) in enumerate(ground_pts + roof_pts)
    )
    # soft light cones
    cone_ground = (f'{sx - 10},{sun_y} {ARRAY_X - 8},{ARRAY_Y + 2} '
                   f'{ARRAY_X + 208},{ARRAY_Y + 2} {sx + 10},{sun_y}')
    r0 = roof_pts[0]
    r1 = roof_pts[-1]
    cone_roof = f'{sx + 6},{sun_y - 8} {r0[0] - 6:.1f},{r0[1] - 4:.1f} {r1[0] + 6:.1f},{r1[1] - 4:.1f} {sx + 12},{sun_y + 8}'

    rays = "".join(
        f'<line x1="{(58 if i % 2 else 56):d}" y1="0" x2="{(104 if i % 2 else 88):d}" y2="0" '
        f'transform="rotate({i * 18})" stroke="#FBBF24" stroke-width="{5 if i % 2 else 4}" stroke-linecap="round"/>'
        for i in range(20)
    )

    # ground array: 4 x 2 panels with a perspective skew
    cells = []
    for r in range(2):
        for c in range(4):
            x, y = c * 50, r * 34
            cells.append(
                f'<rect x="{x}" y="{y}" width="46" height="30" rx="2" fill="url(#panelGrad)" stroke="#BFDBFE" stroke-width="1"/>'
                f'<line x1="{x + 23}" y1="{y}" x2="{x + 23}" y2="{y + 30}" stroke="#93C5FD" stroke-width=".7" opacity=".8"/>'
                f'<line x1="{x}" y1="{y + 15}" x2="{x + 46}" y2="{y + 15}" stroke="#93C5FD" stroke-width=".7" opacity=".8"/>')
    shade_w2 = 196 * shading / 100.0

    tree_shadow_op = 0.10 + 0.25 * shading / 100.0
    window_glow = 0.55 if mood != "Noon" else 0.18

    return f"""
<svg viewBox="0 0 1600 {vb_h}" preserveAspectRatio="xMidYMax slice" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Animated illustration of sunlight falling on rooftop solar panels">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{m['sky'][0]}"/><stop offset=".62" stop-color="{m['sky'][1]}"/><stop offset="1" stop-color="{m['sky'][2]}"/>
    </linearGradient>
    <radialGradient id="sunBody" cx=".4" cy=".4" r=".7">
      <stop offset="0" stop-color="#FFFBD0"/><stop offset=".55" stop-color="#FBBF24"/><stop offset="1" stop-color="#F59E0B"/>
    </radialGradient>
    <radialGradient id="sunGlow" r=".5">
      <stop offset="0" stop-color="{m['glow']}" stop-opacity=".95"/><stop offset="1" stop-color="{m['glow']}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="panelGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1E40AF"/><stop offset=".5" stop-color="#2563EB"/><stop offset="1" stop-color="#1E3A8A"/>
    </linearGradient>
    <linearGradient id="glintGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".85"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="cone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#FFF3A0" stop-opacity=".55"/><stop offset="1" stop-color="#FFF3A0" stop-opacity=".06"/>
    </linearGradient>
    <linearGradient id="shadeFade" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#0F172A" stop-opacity=".62"/><stop offset=".9" stop-color="#0F172A" stop-opacity=".5"/><stop offset="1" stop-color="#0F172A" stop-opacity=".1"/>
    </linearGradient>
    <clipPath id="groundClip"><rect x="0" y="0" width="196" height="64"/></clipPath>
  </defs>
  <style>
    .rays   {{ animation: spin 60s linear infinite; transform-origin: 0 0; }}
    .glow   {{ animation: breathe 4s ease-in-out infinite; transform-origin: 0 0; }}
    .beam   {{ stroke: #FFF176; stroke-width: 2.4; stroke-linecap: round; stroke-dasharray: 9 15;
               opacity: {0.30 + 0.55 * strength:.2f}; animation: flow 1.4s linear infinite; }}
    .cone   {{ fill: url(#cone); opacity: {0.35 + 0.5 * strength:.2f}; animation: coneFade 4.5s ease-in-out infinite; }}
    .glint  {{ animation: glintMove 4.5s ease-in-out infinite; }}
    .cloud  {{ animation: drift linear infinite; }}
    .win    {{ animation: twinkle 3.5s ease-in-out infinite; }}
    @keyframes spin     {{ to {{ transform: rotate(360deg); }} }}
    @keyframes breathe  {{ 0%,100% {{ transform: scale(.92); opacity: .75; }} 50% {{ transform: scale(1.12); opacity: 1; }} }}
    @keyframes flow     {{ to {{ stroke-dashoffset: -48; }} }}
    @keyframes coneFade {{ 0%,100% {{ opacity: {0.25 + 0.4 * strength:.2f}; }} 50% {{ opacity: {0.45 + 0.5 * strength:.2f}; }} }}
    @keyframes glintMove {{ 0% {{ transform: translateX(0); }} 55%,100% {{ transform: translateX({slope_len + 100:.0f}px); }} }}
    @keyframes drift    {{ from {{ transform: translateX(-320px); }} to {{ transform: translateX(1900px); }} }}
    @keyframes twinkle  {{ 0%,100% {{ opacity: {window_glow}; }} 50% {{ opacity: {min(1.0, window_glow + .35):.2f}; }} }}
    @keyframes sway     {{ 0%,100% {{ transform: rotate(-1.5deg); }} 50% {{ transform: rotate(1.5deg); }} }}
    .tree   {{ animation: sway 5s ease-in-out infinite; transform-origin: 545px 335px; }}
    .gglint {{ animation: glintMove2 4.5s ease-in-out infinite; animation-delay: -1.8s; }}
    @keyframes glintMove2 {{ 0% {{ transform: translateX(0); }} 55%,100% {{ transform: translateX(290px); }} }}
  </style>

  <rect width="1600" height="{vb_h}" fill="url(#sky)"/>

  <g transform="translate(0,{hills_dy})">
  <!-- distant hills -->
  <path d="M0 300 C 150 250, 300 270, 470 255 S 800 240, 1000 262 S 1400 245, 1600 270 L1600 340 L0 340Z" fill="{m['hill_back']}" opacity=".85"/>
  <path d="M0 318 C 200 285, 400 305, 640 292 S 1050 300, 1250 288 S 1500 300, 1600 296 L1600 340 L0 340Z" fill="{m['hill_mid']}"/>
  <path d="M0 335 C 250 318, 500 332, 800 322 S 1300 330, 1600 320 L1600 340 L0 340Z" fill="{m['hill_front']}"/>

  </g>
  <g transform="{fg}">
  <!-- light falling on panels -->
  <polygon class="cone" points="{cone_ground}"/>
  <polygon class="cone" points="{cone_roof}" style="animation-delay:-1.5s"/>
  {beams}

  <!-- sun -->
  <g transform="translate({sx},{sun_y}) scale({sun_k})">
    <circle class="glow" r="125" fill="url(#sunGlow)" opacity="{0.55 + 0.45 * strength:.2f}"/>
    <g class="rays" opacity="{0.6 + 0.4 * strength:.2f}">{rays}</g>
    <circle r="46" fill="url(#sunBody)"/>
  </g>

  </g>
  <g transform="translate(0,{cloud_dy})">
  <!-- clouds -->
  <g class="cloud" style="animation-duration:95s; animation-delay:-20s" opacity="{m['cloud']}">
    <ellipse cx="0" cy="52" rx="62" ry="17" fill="#fff"/><ellipse cx="-30" cy="60" rx="40" ry="13" fill="#fff"/><ellipse cx="34" cy="58" rx="44" ry="14" fill="#fff"/><ellipse cx="6" cy="40" rx="34" ry="15" fill="#fff"/>
  </g>
  <g class="cloud" style="animation-duration:140s; animation-delay:-90s" opacity="{m['cloud'] - 0.1:.2f}">
    <ellipse cx="0" cy="120" rx="80" ry="20" fill="#fff"/><ellipse cx="-42" cy="128" rx="48" ry="15" fill="#fff"/><ellipse cx="46" cy="127" rx="52" ry="16" fill="#fff"/><ellipse cx="10" cy="106" rx="40" ry="17" fill="#fff"/>
  </g>
  <g class="cloud" style="animation-duration:115s; animation-delay:-55s" opacity="{m['cloud'] - 0.15:.2f}">
    <ellipse cx="0" cy="28" rx="50" ry="13" fill="#fff"/><ellipse cx="-24" cy="34" rx="32" ry="10" fill="#fff"/><ellipse cx="28" cy="33" rx="34" ry="11" fill="#fff"/>
  </g>

  </g>
  <g transform="{fg}">
  <!-- tree (casts shade on the ground array) -->
  <ellipse cx="610" cy="337" rx="70" ry="6" fill="#000" opacity="{tree_shadow_op:.2f}"/>
  <g class="tree">
    <rect x="541" y="286" width="9" height="52" fill="#78350F"/>
    <circle cx="545" cy="268" r="27" fill="#16A34A"/><circle cx="527" cy="284" r="21" fill="#22C55E"/><circle cx="564" cy="283" r="22" fill="#15803D"/>
  </g>

  <!-- ground-mounted array -->
  <line x1="610" y1="316" x2="610" y2="338" stroke="#64748B" stroke-width="4"/>
  <line x1="715" y1="316" x2="715" y2="338" stroke="#64748B" stroke-width="4"/>
  <g transform="translate({ARRAY_X},{ARRAY_Y}) skewX(-20)">
    {''.join(cells)}
    <g clip-path="url(#groundClip)">
      <rect class="gglint" x="-70" y="0" width="38" height="64" fill="url(#glintGrad)"/>
      <rect x="0" y="0" width="{shade_w2:.1f}" height="64" fill="url(#shadeFade)"/>
    </g>
  </g>

  <!-- house -->
  <rect x="{HOUSE_X + 8}" y="{ROOF_Y}" width="{2 * ROOF_HALF - 16}" height="76" fill="#FFF1CC" stroke="#E5C07B"/>
  <polygon points="{HOUSE_X},{ROOF_Y + 1} {HOUSE_X + ROOF_HALF},{peak_y:.1f} {HOUSE_X + 2 * ROOF_HALF},{ROOF_Y + 1}" fill="#9A3412"/>
  <polygon points="{HOUSE_X + ROOF_HALF},{peak_y:.1f} {HOUSE_X + 2 * ROOF_HALF},{ROOF_Y + 1} {HOUSE_X + ROOF_HALF},{ROOF_Y + 1}" fill="#7C2D12"/>
  <rect class="win" x="{HOUSE_X + 40}" y="{ROOF_Y + 22}" width="38" height="30" rx="3" fill="#FDE047" stroke="#B45309" stroke-width="2"/>
  <rect class="win" x="{HOUSE_X + 170}" y="{ROOF_Y + 22}" width="38" height="30" rx="3" fill="#FDE047" stroke="#B45309" stroke-width="2" style="animation-delay:-1.6s"/>
  <rect x="{HOUSE_X + ROOF_HALF - 16}" y="{ROOF_Y + 36}" width="32" height="40" rx="3" fill="#92400E"/>
  {roof_panels}
  </g>
</svg>"""


def scene_svg_document(tilt=20, shading=10, irradiance=5.5, mood="Noon", background=True):
    """The scene as a stand-alone SVG text."""
    return _scene_svg(tilt, shading, irradiance, mood, background=background).strip()


def background_css(tilt=20, shading=10, irradiance=5.5, mood="Noon"):
    """
    <style> block that paints the animated scene BEHIND the whole Streamlit page.
    The SVG is embedded as a base64 'data:' image, so no file or internet is needed.
    It is rebuilt on every run, so the picture follows the sidebar inputs.
    """
    svg = scene_svg_document(tilt, shading, irradiance, mood, background=True)
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    sky_bottom = MOODS.get(mood, MOODS["Noon"])["sky"][0]
    return (
        "<style>"
        f'.stApp {{ background: url("data:image/svg+xml;base64,{b64}") center bottom / cover no-repeat, '
        f"{sky_bottom} !important; }}"
        "@media (max-width: 800px) { .stApp { background-position: 72% bottom !important; } }"
        "</style>"
    )


def status_chips_html(tilt, shading, irradiance, mood="Noon"):
    """Small pills that show the values currently used by the background scene."""
    return (
        '<div class="chips">'
        f'<span class="chip">📐 Tilt {float(tilt):g}°</span>'
        f'<span class="chip">🌳 Shading {float(shading):g}%</span>'
        f'<span class="chip">☀️ {float(irradiance):g} kWh/m²/day</span>'
        f'<span class="chip">🌤️ {escape(str(mood))}</span>'
        "</div>"
    )


# ----------------------------------------------------------------------
# Animated energy-flow card with count-up numbers
# ----------------------------------------------------------------------
def energy_flow_html(annual_kwh, daily_kwh, annual_savings, payback_text):
    """Sun -> panels -> inverter -> home -> savings, with moving energy dots."""
    annual = float(annual_kwh)
    daily = float(daily_kwh)
    savings = float(annual_savings)
    payback_text = escape(str(payback_text))
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  html, body {{ margin: 0; background: transparent; font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; color: #1F2937; }}
  .wrap {{ background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%); border: 1px solid #FDE68A; border-radius: 22px;
           padding: 14px 18px 16px 18px; box-shadow: 0 6px 20px rgba(180,83,9,.14); animation: appear .8s ease both; }}
  h3 {{ margin: 2px 0 0 4px; color: #B45309; font-size: 17px; }}
  svg {{ width: 100%; height: 170px; display: block; }}
  .stats {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .stat {{ flex: 1 1 150px; background: #fff; border-radius: 14px; padding: 10px 14px; border-left: 5px solid #F59E0B;
           box-shadow: 0 2px 8px rgba(180,83,9,.10); transition: transform .25s ease; }}
  .stat:hover {{ transform: translateY(-4px); }}
  .num {{ font-size: 24px; font-weight: 800; color: #B45309; }}
  .lbl {{ font-size: 12px; color: #6B7280; }}
  .lbl2 {{ font-size: 11px; fill: #78350F; font-weight: 700; text-anchor: middle; }}
  @keyframes appear {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: none; }} }}
  @keyframes spin   {{ to {{ transform: rotate(360deg); }} }}
  @keyframes bob    {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-4px); }} }}
  .sun-r {{ animation: spin 18s linear infinite; transform-origin: 0 0; }}
  .bob   {{ animation: bob 2.4s ease-in-out infinite; }}
  @media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; }} }}
</style></head>
<body>
<div class="wrap">
  <h3>⚡ Where your solar energy goes</h3>
  <svg viewBox="0 0 1000 170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Energy flow from sun to panels, inverter, home and savings">
    <defs>
      <linearGradient id="pg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1E40AF"/><stop offset="1" stop-color="#3B82F6"/></linearGradient>
      <linearGradient id="line" x1="0" x2="1"><stop offset="0" stop-color="#F59E0B"/><stop offset="1" stop-color="#EA580C"/></linearGradient>
    </defs>
    <path id="flow" d="M150 80 L400 80 L620 80 L850 80" stroke="#FCD34D" stroke-width="6" stroke-linecap="round" fill="none" opacity=".55"/>
    <path d="M150 80 L400 80 L620 80 L850 80" stroke="url(#line)" stroke-width="3" stroke-dasharray="3 12" stroke-linecap="round" fill="none"/>
    <g fill="#F59E0B">
      <circle r="6"><animateMotion dur="3.2s" repeatCount="indefinite" begin="0s"><mpath href="#flow"/></animateMotion></circle>
      <circle r="6"><animateMotion dur="3.2s" repeatCount="indefinite" begin="-0.8s"><mpath href="#flow"/></animateMotion></circle>
      <circle r="6"><animateMotion dur="3.2s" repeatCount="indefinite" begin="-1.6s"><mpath href="#flow"/></animateMotion></circle>
      <circle r="6"><animateMotion dur="3.2s" repeatCount="indefinite" begin="-2.4s"><mpath href="#flow"/></animateMotion></circle>
    </g>

    <!-- sun + panels -->
    <g transform="translate(150,80)">
      <g class="bob">
        <g transform="translate(-52,-42)"><g class="sun-r"><g stroke="#FBBF24" stroke-width="3" stroke-linecap="round">
          <line x1="16" y1="0" x2="25" y2="0"/><line x1="-16" y1="0" x2="-25" y2="0"/><line x1="0" y1="16" x2="0" y2="25"/><line x1="0" y1="-16" x2="0" y2="-25"/>
          <line x1="11" y1="11" x2="18" y2="18"/><line x1="-11" y1="-11" x2="-18" y2="-18"/><line x1="11" y1="-11" x2="18" y2="-18"/><line x1="-11" y1="11" x2="-18" y2="18"/>
        </g></g><circle r="12" fill="#FBBF24"/></g>
        <rect x="-44" y="-30" width="88" height="56" rx="6" fill="url(#pg)" stroke="#BFDBFE" stroke-width="2"/>
        <g stroke="#93C5FD" stroke-width="1" opacity=".8"><line x1="-15" y1="-30" x2="-15" y2="26"/><line x1="15" y1="-30" x2="15" y2="26"/><line x1="-44" y1="-2" x2="44" y2="-2"/></g>
      </g>
      <text class="lbl2" y="58">Solar panels</text>
    </g>
    <!-- inverter -->
    <g transform="translate(400,80)"><rect x="-38" y="-28" width="76" height="52" rx="8" fill="#FFF" stroke="#F59E0B" stroke-width="3"/>
      <text x="0" y="-2" text-anchor="middle" font-size="15" font-weight="800" fill="#B45309">DC→AC</text>
      <circle cx="-22" cy="14" r="4" fill="#22C55E"><animate attributeName="opacity" values="1;.25;1" dur="1.4s" repeatCount="indefinite"/></circle>
      <text class="lbl2" y="58">Inverter</text></g>
    <!-- home -->
    <g transform="translate(620,80)"><polygon points="-46,-8 0,-44 46,-8" fill="#9A3412"/><rect x="-36" y="-8" width="72" height="42" fill="#FFF1CC" stroke="#E5C07B"/>
      <rect x="-9" y="8" width="18" height="26" fill="#92400E"/><rect x="-30" y="2" width="14" height="12" fill="#FDE047"/><rect x="16" y="2" width="14" height="12" fill="#FDE047"/>
      <text class="lbl2" y="58">Your home</text></g>
    <!-- savings -->
    <g transform="translate(850,80)"><circle r="34" fill="#FDE68A" stroke="#F59E0B" stroke-width="3"/>
      <text x="0" y="12" text-anchor="middle" font-size="34" font-weight="800" fill="#B45309">₹</text>
      <text class="lbl2" y="58">Savings</text></g>
  </svg>
  <div class="stats">
    <div class="stat"><div class="num"><span data-target="{annual:.2f}" data-fmt="int">0</span> kWh</div><div class="lbl">units generated per year</div></div>
    <div class="stat"><div class="num"><span data-target="{daily:.2f}" data-fmt="one">0</span> kWh</div><div class="lbl">units generated per day</div></div>
    <div class="stat"><div class="num">₹<span data-target="{savings:.2f}" data-fmt="inr">0</span></div><div class="lbl">saved per year</div></div>
    <div class="stat"><div class="num" style="font-size:20px">{payback_text}</div><div class="lbl">estimated payback</div></div>
  </div>
</div>
<script>
  (function () {{
    var els = document.querySelectorAll('[data-target]');
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    function fmt(v, f) {{
      if (f === 'one') return v.toLocaleString('en-IN', {{minimumFractionDigits: 1, maximumFractionDigits: 1}});
      return Math.round(v).toLocaleString('en-IN');
    }}
    els.forEach(function (el) {{
      var target = parseFloat(el.getAttribute('data-target')), f = el.getAttribute('data-fmt');
      if (reduce) {{ el.textContent = fmt(target, f); return; }}
      var start = null, dur = 1400;
      function step(ts) {{
        if (start === null) start = ts;
        var p = Math.min((ts - start) / dur, 1), e = 1 - Math.pow(1 - p, 3);
        el.textContent = fmt(target * e, f);
        if (p < 1) requestAnimationFrame(step); else el.textContent = fmt(target, f);
      }}
      requestAnimationFrame(step);
    }});
  }})();
</script>
</body></html>"""
