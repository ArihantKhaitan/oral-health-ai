"""Custom CSS for the Streamlit interface."""

CUSTOM_CSS = """
<style>
    /* ═══════════════════════════════════════════════════════════════════════
       GLOBAL STYLES AND FONTS
       ═══════════════════════════════════════════════════════════════════════ */
    
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    html, body, .stApp, .stApp p, .stApp div, .stApp label, .stApp li, .stApp button, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
        min-height: 100vh;
    }
    
    /* Hide Streamlit defaults */
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    /* The header stays: it holds the only button that reopens the sidebar on phones */
    header[data-testid="stHeader"] {background: transparent !important;}
    .stDeployButton {display: none !important;}
    div[data-testid="stDecoration"] {visibility: hidden !important;}
    
    /* ═══════════════════════════════════════════════════════════════════════
       HEADER AND LOGO SECTION
       ═══════════════════════════════════════════════════════════════════════ */
    
    .logo-container {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 15px;
        padding: 20px 0;
        margin-bottom: 10px;
    }
    
    .logo-icon {
        font-size: 4rem;
        filter: drop-shadow(0 0 20px rgba(102, 126, 234, 0.5));
    }
    
    .logo-text {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
    }
    
    .app-subtitle {
        text-align: center;
        font-size: 1rem;
        color: #94a3b8;
        margin-bottom: 25px;
        font-weight: 400;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       NAVIGATION TABS
       ═══════════════════════════════════════════════════════════════════════ */
    
    .nav-container {
        display: flex;
        justify-content: center;
        gap: 10px;
        margin-bottom: 30px;
        flex-wrap: wrap;
    }
    
    .nav-btn {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #94a3b8;
        padding: 12px 25px;
        border-radius: 12px;
        font-weight: 500;
        font-size: 0.95rem;
        cursor: pointer;
        transition: all 0.3s ease;
        text-decoration: none;
    }
    
    .nav-btn:hover {
        background: rgba(102, 126, 234, 0.2);
        border-color: rgba(102, 126, 234, 0.4);
        color: #e2e8f0;
        transform: translateY(-2px);
    }
    
    .nav-btn-active {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-color: transparent;
        color: white;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       CARD COMPONENTS
       ═══════════════════════════════════════════════════════════════════════ */
    
    .card {
        background: linear-gradient(145deg, rgba(30, 30, 47, 0.9) 0%, rgba(37, 37, 64, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 25px;
        margin: 15px 0;
        backdrop-filter: blur(10px);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    }
    
    .card-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 20px;
    }
    
    .card-icon {
        width: 45px;
        height: 45px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
    }
    
    .card-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 0;
    }
    
    .card-subtitle {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 0;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       RESULT CARDS - COLOR CODED BY RISK
       ═══════════════════════════════════════════════════════════════════════ */
    
    .result-card {
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        position: relative;
        overflow: hidden;
    }
    
    .result-card-high {
        background: linear-gradient(145deg, rgba(127, 29, 29, 0.8) 0%, rgba(153, 27, 27, 0.6) 100%);
        border: 2px solid #ef4444;
        box-shadow: 0 10px 40px rgba(239, 68, 68, 0.3);
    }
    
    .result-card-medium {
        background: linear-gradient(145deg, rgba(120, 53, 15, 0.8) 0%, rgba(146, 64, 14, 0.6) 100%);
        border: 2px solid #f59e0b;
        box-shadow: 0 10px 40px rgba(245, 158, 11, 0.3);
    }
    
    .result-card-low {
        background: linear-gradient(145deg, rgba(20, 83, 45, 0.8) 0%, rgba(22, 101, 52, 0.6) 100%);
        border: 2px solid #22c55e;
        box-shadow: 0 10px 40px rgba(34, 197, 94, 0.3);
    }
    
    .result-disease-name {
        font-size: 2rem;
        font-weight: 800;
        margin-bottom: 15px;
    }
    
    .result-disease-name-high { color: #fca5a5; }
    .result-disease-name-medium { color: #fcd34d; }
    .result-disease-name-low { color: #86efac; }
    
    /* ═══════════════════════════════════════════════════════════════════════
       CONFIDENCE SCORE DISPLAY
       ═══════════════════════════════════════════════════════════════════════ */
    
    .confidence-container {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        margin: 15px 0;
    }
    
    .confidence-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }
    
    .confidence-value {
        font-size: 3.5rem;
        font-weight: 900;
        line-height: 1;
    }
    
    .confidence-high { color: #f8fafc; }
    .confidence-medium { color: #f8fafc; }
    .confidence-low { color: #f8fafc; }
    
    /* ═══════════════════════════════════════════════════════════════════════
       INFO CARDS (SYMPTOMS, CAUSES, TREATMENTS)
       ═══════════════════════════════════════════════════════════════════════ */
    
    .info-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 15px;
        padding: 20px;
        height: 100%;
        transition: all 0.3s ease;
    }
    
    .info-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(102, 126, 234, 0.3);
        transform: translateY(-3px);
    }
    
    .info-card-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 15px;
        padding-bottom: 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .info-card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 0;
    }
    
    .info-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .info-list li {
        color: #cbd5e1;
        padding: 8px 0;
        font-size: 0.9rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        display: flex;
        align-items: flex-start;
        gap: 8px;
    }
    
    .info-list li:last-child {
        border-bottom: none;
    }
    
    .info-list li::before {
        content: "•";
        color: #667eea;
        font-weight: bold;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       PREDICTION SCORES BAR
       ═══════════════════════════════════════════════════════════════════════ */
    
    .prediction-bar-container {
        margin: 10px 0;
    }
    
    .prediction-bar-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 5px;
        font-size: 0.9rem;
    }
    
    .prediction-bar-name {
        color: #e2e8f0;
        font-weight: 500;
    }
    
    .prediction-bar-value {
        color: #94a3b8;
        font-weight: 600;
    }
    
    .prediction-bar-bg {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        height: 12px;
        overflow: hidden;
    }
    
    .prediction-bar-fill {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        transition: width 0.5s ease;
    }
    
    .prediction-bar-fill-high {
        background: linear-gradient(90deg, #ef4444 0%, #dc2626 100%);
    }
    
    .prediction-bar-fill-top {
        background: linear-gradient(90deg, #22c55e 0%, #16a34a 100%);
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       HEATMAP SECTION
       ═══════════════════════════════════════════════════════════════════════ */
    
    .heatmap-container {
        background: linear-gradient(145deg, rgba(30, 30, 47, 0.9) 0%, rgba(37, 37, 64, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 25px;
        margin: 25px 0;
    }
    
    .heatmap-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .heatmap-description {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-bottom: 20px;
        line-height: 1.6;
    }
    
    .heatmap-legend {
        display: flex;
        justify-content: center;
        gap: 30px;
        margin-top: 15px;
        flex-wrap: wrap;
    }
    
    .heatmap-legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.85rem;
        color: #94a3b8;
    }
    
    .legend-color {
        width: 20px;
        height: 20px;
        border-radius: 4px;
    }
    
    .legend-red { background: linear-gradient(135deg, #ef4444, #dc2626); }
    .legend-yellow { background: linear-gradient(135deg, #fbbf24, #f59e0b); }
    .legend-blue { background: linear-gradient(135deg, #3b82f6, #2563eb); }
    
    /* ═══════════════════════════════════════════════════════════════════════
       RISK ASSESSMENT BADGES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 12px 24px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .risk-badge-high {
        background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(220, 38, 38, 0.4);
    }
    
    .risk-badge-medium {
        background: linear-gradient(135deg, #d97706 0%, #b45309 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(217, 119, 6, 0.4);
    }
    
    .risk-badge-low {
        background: linear-gradient(135deg, #16a34a 0%, #15803d 100%);
        color: white;
        box-shadow: 0 4px 15px rgba(22, 163, 74, 0.4);
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       URGENCY BADGE
       ═══════════════════════════════════════════════════════════════════════ */
    
    .urgency-badge {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: #fca5a5;
        padding: 12px 20px;
        border-radius: 12px;
        font-size: 0.9rem;
        font-weight: 500;
        margin-top: 15px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .urgency-badge-medium {
        background: rgba(245, 158, 11, 0.15);
        border-color: rgba(245, 158, 11, 0.5);
        color: #fcd34d;
    }
    
    .urgency-badge-low {
        background: rgba(34, 197, 94, 0.15);
        border-color: rgba(34, 197, 94, 0.5);
        color: #86efac;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       DISCLAIMER BOX
       ═══════════════════════════════════════════════════════════════════════ */
    
    .disclaimer-box {
        background: linear-gradient(145deg, rgba(120, 53, 15, 0.6) 0%, rgba(146, 64, 14, 0.4) 100%);
        border: 2px solid #f59e0b;
        border-radius: 15px;
        padding: 25px;
        margin: 30px 0;
    }
    
    .disclaimer-title {
        color: #fbbf24;
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .disclaimer-text {
        color: #fef3c7;
        font-size: 0.95rem;
        line-height: 1.7;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       FIND DENTIST BUTTON
       ═══════════════════════════════════════════════════════════════════════ */
    
    .dentist-btn {
        display: block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
        text-decoration: none;
        padding: 18px 40px;
        border-radius: 15px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        transition: all 0.3s ease;
        margin: 20px auto;
        max-width: 400px;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
    }
    
    .dentist-btn:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.5);
        color: white !important;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       SIDEBAR STYLES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .sidebar-section {
        margin-bottom: 25px;
    }
    
    .sidebar-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 15px;
    }
    
    .sidebar-metric {
        background: linear-gradient(145deg, rgba(30, 30, 47, 0.9) 0%, rgba(37, 37, 64, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 15px;
        margin: 8px 0;
        text-align: center;
    }
    
    .sidebar-metric-value {
        font-size: 1.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        word-break: break-word;
    }
    
    .sidebar-metric-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 5px;
    }
    
    .condition-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .condition-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 0;
        color: #e2e8f0;
        font-size: 0.9rem;
    }
    
    .condition-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
    }
    
    .dot-red { background: #ef4444; }
    .dot-orange { background: #f59e0b; }
    .dot-green { background: #22c55e; }
    
    /* ═══════════════════════════════════════════════════════════════════════
       BUTTON STYLES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 12px 30px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }
    
    /* Camera toggle button */
    .camera-toggle-btn {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
    }
    
    .camera-toggle-btn:hover {
        background: rgba(255, 255, 255, 0.1) !important;
    }
    
    /* Clear button */
    .clear-btn > button {
        background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       IMAGE DISPLAY
       ═══════════════════════════════════════════════════════════════════════ */
    
    .image-frame {
        background: rgba(0, 0, 0, 0.2);
        border: 2px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 10px;
        overflow: hidden;
    }
    
    .image-caption {
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
        margin-top: 10px;
        font-weight: 500;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       CHECKBOX AND INPUT STYLES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .risk-checkbox-container {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 12px 15px;
        margin: 8px 0;
        transition: all 0.2s ease;
    }
    
    .risk-checkbox-container:hover {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(102, 126, 234, 0.3);
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       TAB STYLES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background: transparent;
        padding: 0;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 12px 25px !important;
        color: #94a3b8 !important;
        font-weight: 500 !important;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border-color: transparent !important;
        color: white !important;
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 20px;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       EXPANDER STYLES
       ═══════════════════════════════════════════════════════════════════════ */
    
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }
    
    .streamlit-expanderContent {
        background: rgba(0, 0, 0, 0.2) !important;
        border-radius: 0 0 10px 10px !important;
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       SCROLLBAR
       ═══════════════════════════════════════════════════════════════════════ */
    
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.2);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea, #764ba2);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #764ba2, #667eea);
    }
    
    /* ═══════════════════════════════════════════════════════════════════════
       RESPONSIVE DESIGN
       ═══════════════════════════════════════════════════════════════════════ */
    
    @media (max-width: 768px) {
        .logo-text {
            font-size: 2rem;
        }
        
        .logo-icon {
            font-size: 3rem;
        }
        
        .result-disease-name {
            font-size: 1.5rem;
        }
        
        .confidence-value {
            font-size: 2.5rem;
        }
        
        .card {
            padding: 15px;
        }
        
        .nav-container {
            gap: 5px;
        }
        
        .nav-btn {
            padding: 8px 15px;
            font-size: 0.85rem;
        }
    }
    /* Remove red indicator bar from tabs */
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }
    
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    
    /* Better tab panel spacing */
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 15px;
        border-top: none !important;
    }

    /* Streamlit draws its icons with a font, so they must keep it */
    [data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }

    .stApp, .stApp label p, .stApp [data-testid="stMarkdownContainer"] p { color: #e2e8f0; }
    [data-testid="stSidebar"] { background: #12121f; }

    .info-card { height: auto; margin-bottom: 12px; }
    .info-list li { display: list-item; list-style: none; padding-left: 16px; text-indent: -14px; }
    .info-list li::before { margin-right: 8px; }

    .notice { border-radius: 12px; padding: 15px; margin-top: 15px; font-weight: 600; line-height: 1.5; border: 1px solid; }
    .notice-high { background: rgba(220, 38, 38, 0.18); border-color: #ef4444; color: #fecaca; }
    .notice-medium { background: rgba(217, 119, 6, 0.18); border-color: #f59e0b; color: #fde68a; }
    .notice-low { background: rgba(22, 163, 74, 0.18); border-color: #22c55e; color: #bbf7d0; }

    .notice { margin-bottom: 14px; }
    .card-icon { flex: 0 0 45px; }
    .card-header h3 { padding: 0 0 2px; }
    [data-testid="stAppDeployButton"] { display: none; }
    .stTabs [data-baseweb="tab"], .stTabs [role="tab"] { padding: 10px 18px !important; border-radius: 10px !important; }

    .sidebar-metric { padding: 12px 8px; }
    .stApp .sidebar-metric-label { text-transform: none; letter-spacing: 0; font-size: 0.8rem; line-height: 1.35; }

    .match-label { font-size: 0.85rem; color: #cbd5e1; margin-bottom: 4px; }
    .gauge { position: relative; height: 14px; border-radius: 10px; background: rgba(255, 255, 255, 0.12); margin: 14px 0 6px; }
    .gauge-fill { height: 100%; border-radius: 10px; }
    .gauge-mark { position: absolute; top: -5px; width: 3px; height: 24px; background: #ffffff; border-radius: 2px; }
    .gauge-row { display: flex; justify-content: space-between; color: #cbd5e1; font-size: 0.9rem; }
</style>
"""
