import streamlit as st
import joblib
from preprocess import preprocess


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="MailGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

model = joblib.load(
    "models/spam_svm_model.pkl"
)

vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)


# =========================================================
# SESSION STATE
# =========================================================

if "email_input" not in st.session_state:
    st.session_state.email_input = ""


def clear_email():
    st.session_state.email_input = ""


# =========================================================
# CUSTOM CSS
# =========================================================

st.html("""
<style>

/* =====================================================
   GLOBAL
===================================================== */

html {
    scroll-behavior: smooth;
}

.stApp {

    background:
        radial-gradient(
            circle at 5% 5%,
            rgba(99, 102, 241, 0.16),
            transparent 25%
        ),

        radial-gradient(
            circle at 95% 10%,
            rgba(6, 182, 212, 0.10),
            transparent 25%
        ),

        linear-gradient(
            135deg,
            #050816 0%,
            #0b1120 50%,
            #0f172a 100%
        );

    color: #f8fafc;
}


.block-container {

    max-width: 1250px;

    padding-top: 2rem;
    padding-bottom: 4rem;
}


/* =====================================================
   SIDEBAR
===================================================== */

[data-testid="stSidebar"] {

    background:
        linear-gradient(
            180deg,
            #080d18 0%,
            #0b1120 100%
        );

    border-right:
        1px solid rgba(148, 163, 184, 0.12);
}


[data-testid="stSidebar"] .block-container {

    padding-top: 1.5rem;
}


.sidebar-logo {

    text-align: center;

    padding:
        10px 5px 20px 5px;
}


.sidebar-icon {

    font-size: 45px;
}


.sidebar-title {

    color: #a5b4fc;

    font-size: 22px;

    font-weight: 900;
}


.sidebar-subtitle {

    color: #64748b;

    font-size: 11px;

    margin-top: 4px;
}


.sidebar-heading {

    color: #64748b;

    font-size: 10px;

    font-weight: 800;

    letter-spacing: 1.5px;

    margin-top: 18px;

    margin-bottom: 8px;
}


.sidebar-card {

    background: #0f172a;

    border:
        1px solid #263455;

    border-radius: 14px;

    padding: 15px;

    margin-top: 12px;
}


.sidebar-online {

    color: #6ee7b7;

    font-size: 12px;

    font-weight: 800;
}


.sidebar-small {

    color: #64748b;

    font-size: 11px;

    margin-top: 7px;

    line-height: 1.5;
}


.sidebar-nav-item {

    transition:
        all 0.2s ease;
}


.sidebar-nav-item:hover {

    background:
        rgba(99, 102, 241, 0.13);

    color:
        #a5b4fc !important;

    transform:
        translateX(3px);
}


/* =====================================================
   HERO
===================================================== */

.hero {

    position: relative;

    overflow: hidden;

    padding: 65px 35px;

    margin-bottom: 35px;

    border-radius: 30px;

    background:
        linear-gradient(
            135deg,
            rgba(30, 41, 59, 0.95),
            rgba(15, 23, 42, 0.96)
        );

    border:
        1px solid rgba(148, 163, 184, 0.14);

    box-shadow:
        0 30px 90px rgba(0, 0, 0, 0.38);
}


.hero::before {

    content: "";

    position: absolute;

    width: 330px;
    height: 330px;

    right: -110px;
    top: -150px;

    border-radius: 50%;

    background:
        rgba(99, 102, 241, 0.18);

    filter:
        blur(35px);
}


.hero::after {

    content: "";

    position: absolute;

    width: 250px;
    height: 250px;

    left: -130px;
    bottom: -150px;

    border-radius: 50%;

    background:
        rgba(6, 182, 212, 0.10);

    filter:
        blur(35px);
}


.hero-content {

    position: relative;

    z-index: 2;

    text-align: center;
}


.hero-badge {

    display: inline-block;

    padding:
        9px 18px;

    border-radius:
        999px;

    background:
        rgba(99, 102, 241, 0.12);

    border:
        1px solid rgba(129, 140, 248, 0.35);

    color:
        #a5b4fc;

    font-size:
        11px;

    font-weight:
        800;

    letter-spacing:
        1.5px;
}


.hero-title {

    margin-top: 18px;

    font-size: 62px;

    font-weight: 950;

    letter-spacing: -3px;

    background:
        linear-gradient(
            90deg,
            #ffffff,
            #a5b4fc,
            #67e8f9
        );

    -webkit-background-clip: text;

    -webkit-text-fill-color: transparent;
}


.hero-subtitle {

    max-width: 750px;

    margin:
        14px auto 0;

    color:
        #94a3b8;

    font-size:
        17px;

    line-height:
        1.7;
}


.status-bar {

    display: flex;

    justify-content: center;

    gap: 9px;

    margin-top: 25px;

    flex-wrap: wrap;
}


.status {

    padding:
        7px 13px;

    border-radius:
        999px;

    background:
        rgba(16, 185, 129, 0.10);

    border:
        1px solid rgba(16, 185, 129, 0.25);

    color:
        #6ee7b7;

    font-size:
        11px;

    font-weight:
        750;
}


/* =====================================================
   SECTION HEADERS
===================================================== */

.section {

    margin-top: 45px;

    margin-bottom: 20px;
}


.section-title {

    color:
        #f8fafc;

    font-size:
        28px;

    font-weight:
        900;

    letter-spacing:
        -0.6px;
}


.section-description {

    color:
        #64748b;

    font-size:
        14px;

    margin-top:
        5px;

    line-height:
        1.6;
}


/* =====================================================
   FEATURE CARDS
===================================================== */

.feature-card {

    min-height:
        175px;

    padding:
        25px;

    border-radius:
        20px;

    background:
        linear-gradient(
            145deg,
            rgba(17, 24, 39, 0.93),
            rgba(15, 23, 42, 0.85)
        );

    border:
        1px solid rgba(148, 163, 184, 0.13);

    box-shadow:
        0 15px 45px rgba(0, 0, 0, 0.18);

    transition:
        transform 0.2s ease,
        border 0.2s ease;
}


.feature-card:hover {

    transform:
        translateY(-4px);

    border:
        1px solid rgba(129, 140, 248, 0.35);
}


.feature-icon {

    font-size:
        31px;
}


.feature-title {

    color:
        #f8fafc;

    font-size:
        17px;

    font-weight:
        850;

    margin-top:
        12px;
}


.feature-text {

    color:
        #94a3b8;

    font-size:
        13px;

    line-height:
        1.65;

    margin-top:
        7px;
}


/* =====================================================
   ANALYZER
===================================================== */

.analyzer {

    padding:
        28px;

    border-radius:
        25px;

    background:
        linear-gradient(
            145deg,
            rgba(17, 24, 39, 0.97),
            rgba(15, 23, 42, 0.94)
        );

    border:
        1px solid rgba(99, 102, 241, 0.20);

    box-shadow:
        0 25px 70px rgba(0, 0, 0, 0.25);
}


.analyzer-label {

    color:
        #c7d2fe;

    font-size:
        13px;

    font-weight:
        800;

    margin-bottom:
        10px;
}


/* =====================================================
   TEXT AREA
===================================================== */

textarea {

    background:
        #080d18 !important;

    color:
        #f8fafc !important;

    border:
        1px solid #263455 !important;

    border-radius:
        15px !important;

    font-size:
        15px !important;

    line-height:
        1.6 !important;
}


textarea:focus {

    border:
        1px solid #6366f1 !important;

    box-shadow:
        0 0 0 1px #6366f1 !important;
}


/* =====================================================
   BUTTONS
===================================================== */

.stButton > button {

    width:
        100%;

    min-height:
        50px;

    border:
        none;

    border-radius:
        13px;

    background:
        linear-gradient(
            90deg,
            #4f46e5,
            #6366f1,
            #06b6d4
        );

    color:
        white;

    font-size:
        15px;

    font-weight:
        850;

    box-shadow:
        0 10px 30px rgba(79, 70, 229, 0.28);

    transition:
        transform 0.2s ease,
        box-shadow 0.2s ease;
}


.stButton > button:hover {

    transform:
        translateY(-2px);

    box-shadow:
        0 15px 40px rgba(79, 70, 229, 0.43);
}


/* =====================================================
   RESULT CARDS
===================================================== */

.spam-result {

    margin-top:
        24px;

    padding:
        38px;

    text-align:
        center;

    border-radius:
        24px;

    background:
        linear-gradient(
            135deg,
            rgba(69, 10, 10, 0.96),
            rgba(127, 29, 29, 0.84)
        );

    border:
        1px solid rgba(248, 113, 113, 0.38);

    box-shadow:
        0 20px 55px rgba(127, 29, 29, 0.20);
}


.ham-result {

    margin-top:
        24px;

    padding:
        38px;

    text-align:
        center;

    border-radius:
        24px;

    background:
        linear-gradient(
            135deg,
            rgba(2, 44, 34, 0.96),
            rgba(6, 95, 70, 0.84)
        );

    border:
        1px solid rgba(52, 211, 153, 0.38);

    box-shadow:
        0 20px 55px rgba(6, 95, 70, 0.20);
}


.result-icon {

    font-size:
        55px;
}


.result-title {

    color:
        white;

    font-size:
        31px;

    font-weight:
        950;

    margin-top:
        10px;
}


.result-description {

    color:
        #cbd5e1;

    font-size:
        14px;

    margin-top:
        8px;
}


/* =====================================================
   METRIC CARDS
===================================================== */

.metric-card {

    padding:
        24px;

    text-align:
        center;

    border-radius:
        18px;

    background:
        rgba(15, 23, 42, 0.84);

    border:
        1px solid rgba(148, 163, 184, 0.13);

    transition:
        transform 0.2s ease;
}


.metric-card:hover {

    transform:
        translateY(-3px);
}


.metric-number {

    color:
        #a5b4fc;

    font-size:
        28px;

    font-weight:
        950;
}


.metric-label {

    color:
        #64748b;

    font-size:
        11px;

    margin-top:
        6px;

    text-transform:
        uppercase;

    letter-spacing:
        0.9px;
}


/* =====================================================
   MODEL TABLE
===================================================== */

.model-table {

    width:
        100%;

    border-collapse:
        separate;

    border-spacing:
        0 7px;

    margin-top:
        15px;
}


.model-table th {

    color:
        #64748b;

    font-size:
        11px;

    text-transform:
        uppercase;

    letter-spacing:
        0.7px;

    padding:
        12px;

    text-align:
        center;
}


.model-table td {

    color:
        #cbd5e1;

    background:
        #111827;

    padding:
        15px;

    text-align:
        center;

    border-top:
        1px solid #263455;

    border-bottom:
        1px solid #263455;

    font-size:
        13px;
}


.model-table td:first-child {

    border-left:
        1px solid #263455;

    border-radius:
        10px 0 0 10px;

    text-align:
        left;

    font-weight:
        750;
}


.model-table td:last-child {

    border-right:
        1px solid #263455;

    border-radius:
        0 10px 10px 0;
}


.best-model {

    color:
        #6ee7b7 !important;

    font-weight:
        900;
}


/* =====================================================
   TABS
===================================================== */

.stTabs [data-baseweb="tab-list"] {

    gap:
        8px;

    background:
        transparent;
}


.stTabs [data-baseweb="tab"] {

    background:
        #111827;

    border:
        1px solid #263455;

    border-radius:
        10px;

    padding:
        10px 18px;

    color:
        #94a3b8;
}


.stTabs [aria-selected="true"] {

    background:
        #1e1b4b;

    color:
        #a5b4fc;

    border-color:
        #6366f1;
}


/* =====================================================
   HOW IT WORKS
===================================================== */

.step-card {

    min-height:
        190px;

    padding:
        24px;

    border-radius:
        19px;

    background:
        #111827;

    border:
        1px solid rgba(148, 163, 184, 0.12);
}


.step-number {

    display:
        inline-flex;

    width:
        37px;

    height:
        37px;

    align-items:
        center;

    justify-content:
        center;

    border-radius:
        10px;

    background:
        rgba(99, 102, 241, 0.15);

    color:
        #a5b4fc;

    font-weight:
        900;

    font-size:
        12px;
}


/* =====================================================
   TECHNOLOGY PILLS
===================================================== */

.tech {

    display:
        inline-block;

    margin:
        5px;

    padding:
        10px 15px;

    border-radius:
        10px;

    background:
        rgba(30, 41, 59, 0.75);

    border:
        1px solid rgba(148, 163, 184, 0.13);

    color:
        #cbd5e1;

    font-size:
        13px;

    transition:
        transform 0.2s ease;
}


.tech:hover {

    transform:
        translateY(-2px);
}


/* =====================================================
   ABOUT
===================================================== */

.about-card {

    padding:
        30px;

    border-radius:
        22px;

    background:
        linear-gradient(
            145deg,
            #111827,
            #0f172a
        );

    border:
        1px solid rgba(148, 163, 184, 0.13);

    line-height:
        1.8;
}


.about-heading {

    color:
        #a5b4fc;

    font-size:
        18px;

    font-weight:
        850;

    margin-bottom:
        10px;
}


.about-text {

    color:
        #94a3b8;

    font-size:
        14px;
}


/* =====================================================
   SECURITY NOTICE
===================================================== */

.security-card {

    margin-top:
        40px;

    padding:
        20px;

    border-radius:
        16px;

    background:
        rgba(30, 41, 59, 0.55);

    border:
        1px solid rgba(148, 163, 184, 0.10);

    text-align:
        center;
}


.security-title {

    color:
        #a5b4fc;

    font-weight:
        800;

    font-size:
        13px;
}


.security-text {

    color:
        #64748b;

    font-size:
        11px;

    margin-top:
        6px;

    line-height:
        1.6;
}


/* =====================================================
   FOOTER
===================================================== */

.footer {

    margin-top:
        60px;

    padding-top:
        27px;

    border-top:
        1px solid rgba(148, 163, 184, 0.10);

    text-align:
        center;

    color:
        #64748b;

    font-size:
        12px;

    line-height:
        1.8;
}


.footer-brand {

    color:
        #a5b4fc;

    font-weight:
        900;

    font-size:
        15px;
}


/* =====================================================
   HIDE DEFAULT STREAMLIT ELEMENTS
===================================================== */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}


/* =====================================================
   RESPONSIVE DESIGN
===================================================== */

@media (max-width: 768px) {

    .hero {

        padding:
            45px 20px;

        border-radius:
            20px;
    }

    .hero-title {

        font-size:
            42px;

        letter-spacing:
            -2px;
    }

    .hero-subtitle {

        font-size:
            14px;
    }

    .section-title {

        font-size:
            23px;
    }

    .analyzer {

        padding:
            18px;
    }

    .feature-card {

        margin-bottom:
            12px;
    }

    .metric-card {

        margin-bottom:
            10px;
    }

    .model-table {

        font-size:
            11px;
    }

}

</style>
""")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.html("""
    <div class="sidebar-logo">

        <div class="sidebar-icon">
            🛡️
        </div>

        <div class="sidebar-title">
            MailGuard AI
        </div>

        <div class="sidebar-subtitle">
            AI EMAIL SECURITY
        </div>

    </div>
    """)

    st.divider()

    st.html("""
    <div class="sidebar-heading">
        NAVIGATION
    </div>
    """)

    # IMPORTANT:
    # st.html() is used here instead of st.page_link()
    # because these links scroll to sections on this page.

    st.html("""
    <div style="
        display:flex;
        flex-direction:column;
        gap:6px;
    ">

        <a href="#mailguard-ai"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           🏠 &nbsp; Home
        </a>

        <a href="#analyze-an-email"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           📩 &nbsp; Email Analyzer
        </a>

        <a href="#model-performance"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           📊 &nbsp; Model Insights
        </a>

        <a href="#how-mailguard-ai-works"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           ⚙️ &nbsp; How It Works
        </a>

        <a href="#technology-stack"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           🧰 &nbsp; Technology
        </a>

        <a href="#about-project"
           class="sidebar-nav-item"
           style="
           text-decoration:none;
           color:#cbd5e1;
           padding:11px 12px;
           border-radius:10px;
           display:block;
           font-size:13px;
           font-weight:600;
           ">
           ℹ️ &nbsp; About Project
        </a>

    </div>
    """)

    st.divider()

    st.html("""
    <div class="sidebar-heading">
        MODEL STATUS
    </div>

    <div class="sidebar-card">

        <div class="sidebar-online">
            ● SVM MODEL ONLINE
        </div>

        <div class="sidebar-small">
            Support Vector Machine
        </div>

        <div class="sidebar-small">
            TF-IDF Vectorization
        </div>

        <div class="sidebar-small">
            Real-time classification
        </div>

    </div>
    """)

    st.divider()

    st.html("""
    <div style="
        text-align:center;
        color:#64748b;
        font-size:10px;
        line-height:1.7;
    ">

        MailGuard AI

        <br>

        NLP • TF-IDF • SVM

    </div>
    """)


# =========================================================
# HERO
# =========================================================

st.html("""
<div id="mailguard-ai" class="hero">

    <div class="hero-content">

        <div class="hero-badge">
            🛡️ AI-POWERED EMAIL SECURITY
        </div>

        <div class="hero-title">
            MailGuard AI
        </div>

        <div class="hero-subtitle">
            Intelligent email spam detection powered by
            Natural Language Processing, TF-IDF and
            Support Vector Machine learning.
        </div>

        <div class="status-bar">

            <div class="status">
                ● MODEL ONLINE
            </div>

            <div class="status">
                ⚡ REAL-TIME ANALYSIS
            </div>

            <div class="status">
                🔒 SECURE PROCESSING
            </div>

        </div>

    </div>

</div>
""")


# =========================================================
# FEATURES
# =========================================================

st.html("""
<div class="section">

    <div class="section-title">
        Powerful Email Protection
    </div>

    <div class="section-description">
        Machine learning and natural language processing
        combined into a simple real-time spam detection system.
    </div>

</div>
""")


c1, c2, c3 = st.columns(3)


with c1:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🧠
        </div>

        <div class="feature-title">
            AI Classification
        </div>

        <div class="feature-text">
            A trained Support Vector Machine analyzes
            language patterns contained in email messages.
        </div>

    </div>
    """)


with c2:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🔍
        </div>

        <div class="feature-title">
            NLP Intelligence
        </div>

        <div class="feature-text">
            Email text is cleaned, tokenized and transformed
            into meaningful numerical features.
        </div>

    </div>
    """)


with c3:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            ⚡
        </div>

        <div class="feature-title">
            Instant Detection
        </div>

        <div class="feature-text">
            Analyze email content instantly through the
            interactive MailGuard AI interface.
        </div>

    </div>
    """)


# =========================================================
# EMAIL ANALYZER
# =========================================================

st.html("""
<div id="analyze-an-email" class="section">

    <div class="section-title">
        📩 Analyze an Email
    </div>

    <div class="section-description">
        Paste an email below and let MailGuard AI determine
        whether it is Spam or legitimate.
    </div>

</div>
""")


st.html("""
<div class="analyzer">

    <div class="analyzer-label">
        EMAIL MESSAGE
    </div>

</div>
""")


# =========================================================
# EMAIL INPUT
# =========================================================

email_text = st.text_area(
    "Email message",
    height=240,
    placeholder=(
        "Paste your email message here...\n\n"
        "Example:\n"
        "Congratulations! You have won a free prize. "
        "Click here to claim your reward."
    ),
    label_visibility="collapsed",
    key="email_input"
)


# =========================================================
# EMAIL STATISTICS
# =========================================================

if email_text:

    character_count = len(email_text)

    word_count = len(
        email_text.split()
    )

    stat1, stat2, stat3 = st.columns(3)

    with stat1:

        st.caption(
            f"📝 Characters: **{character_count}**"
        )

    with stat2:

        st.caption(
            f"🔤 Words: **{word_count}**"
        )

    with stat3:

        st.caption(
            "🟢 Ready for analysis"
        )


# =========================================================
# ANALYZE / CLEAR BUTTONS
# =========================================================

analyze_col, clear_col = st.columns(
    [4, 1]
)


with analyze_col:

    analyze = st.button(
        "🔍  ANALYZE EMAIL",
        use_container_width=True
    )


with clear_col:

    clear = st.button(
        "CLEAR",
        use_container_width=True,
        on_click=clear_email
    )


# =========================================================
# EMAIL PREDICTION
# =========================================================

if analyze:

    if not email_text.strip():

        st.warning(
            "⚠️ Please enter an email message before analyzing."
        )

    else:

        with st.spinner(
            "Analyzing email with MailGuard AI..."
        ):

            # NLP preprocessing

            processed = preprocess(
                email_text
            )


            # TF-IDF transformation

            features = vectorizer.transform(
                [processed]
            )


            # SVM prediction

            prediction = model.predict(
                features
            )[0]


        # =================================================
        # NLP PROCESSING PREVIEW
        # =================================================

        with st.expander(
            "🧠 View NLP Processing"
        ):

            st.markdown(
                "**Original message:**"
            )

            st.code(
                email_text,
                language="text"
            )

            st.markdown(
                "**Processed message:**"
            )

            st.code(
                processed,
                language="text"
            )

            st.caption(
                "The text above is the processed representation "
                "passed to the TF-IDF vectorizer."
            )


        # =================================================
        # SPAM
        # =================================================

        if prediction == 1:

            st.html("""
            <div class="spam-result">

                <div class="result-icon">
                    🚨
                </div>

                <div class="result-title">
                    SPAM DETECTED
                </div>

                <div class="result-description">
                    This message contains patterns associated
                    with spam or unwanted email content.
                </div>

                <div style="
                    margin-top:18px;
                    color:#fecaca;
                    font-size:12px;
                ">
                    🔎 Classification: SPAM
                </div>

            </div>
            """)

            st.error(
                "⚠️ Recommendation: Treat this email with caution."
            )


        # =================================================
        # HAM / LEGITIMATE
        # =================================================

        else:

            st.html("""
            <div class="ham-result">

                <div class="result-icon">
                    🛡️
                </div>

                <div class="result-title">
                    LEGITIMATE EMAIL
                </div>

                <div class="result-description">
                    This message appears to be a legitimate
                    email rather than spam.
                </div>

                <div style="
                    margin-top:18px;
                    color:#a7f3d0;
                    font-size:12px;
                ">
                    🔎 Classification: HAM
                </div>

            </div>
            """)

            st.success(
                "✅ No strong spam pattern was detected."
            )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

st.html("""
<div id="model-performance" class="section">

    <div class="section-title">
        📊 Model Performance
    </div>

    <div class="section-description">
        Performance of the selected Support Vector Machine
        on the held-out test dataset.
    </div>

</div>
""")


m1, m2, m3, m4 = st.columns(4)


with m1:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            98.74%
        </div>

        <div class="metric-label">
            Accuracy
        </div>

    </div>
    """)


with m2:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            99.27%
        </div>

        <div class="metric-label">
            Precision
        </div>

    </div>
    """)


with m3:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            91.28%
        </div>

        <div class="metric-label">
            Recall
        </div>

    </div>
    """)


with m4:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            95.10%
        </div>

        <div class="metric-label">
            F1 Score
        </div>

    </div>
    """)


# =========================================================
# DATASET STATISTICS
# =========================================================

st.write("")


d1, d2, d3 = st.columns(3)


with d1:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            5,572
        </div>

        <div class="metric-label">
            Total Messages
        </div>

    </div>
    """)


with d2:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            4,825
        </div>

        <div class="metric-label">
            Ham Messages
        </div>

    </div>
    """)


with d3:

    st.html("""
    <div class="metric-card">

        <div class="metric-number">
            747
        </div>

        <div class="metric-label">
            Spam Messages
        </div>

    </div>
    """)


# =========================================================
# MODEL COMPARISON
# =========================================================

st.html("""
<div class="section">

    <div class="section-title">
        🏆 Model Comparison
    </div>

    <div class="section-description">
        Comparison of the three machine learning algorithms
        trained during the project.
    </div>

</div>
""")


st.html("""
<table class="model-table">

    <thead>

        <tr>

            <th>Model</th>

            <th>Accuracy</th>

            <th>Precision</th>

            <th>Recall</th>

            <th>F1 Score</th>

        </tr>

    </thead>

    <tbody>

        <tr>

            <td>
                Naive Bayes
            </td>

            <td>
                96.05%
            </td>

            <td>
                99.07%
            </td>

            <td>
                71.14%
            </td>

            <td>
                82.81%
            </td>

        </tr>


        <tr>

            <td>
                Logistic Regression
            </td>

            <td>
                96.14%
            </td>

            <td>
                99.07%
            </td>

            <td>
                71.81%
            </td>

            <td>
                83.27%
            </td>

        </tr>


        <tr>

            <td class="best-model">
                🏆 Support Vector Machine
            </td>

            <td class="best-model">
                98.74%
            </td>

            <td class="best-model">
                99.27%
            </td>

            <td class="best-model">
                91.28%
            </td>

            <td class="best-model">
                95.10%
            </td>

        </tr>

    </tbody>

</table>
""")


# =========================================================
# MODEL INSIGHTS
# =========================================================

st.html("""
<div class="section">

    <div class="section-title">
        🔬 Model Insights
    </div>

    <div class="section-description">
        Visual analysis generated from the trained models
        and evaluation results.
    </div>

</div>
""")


tab1, tab2, tab3 = st.tabs(
    [
        "📈 Performance",
        "🔲 Confusion Matrix",
        "🔤 Spam Keywords"
    ]
)


with tab1:

    try:

        st.image(
            "results/model_performance.png",
            use_container_width=True
        )

        st.caption(
            "Performance comparison of the trained classifiers."
        )

    except Exception:

        st.warning(
            "model_performance.png was not found in results/."
        )


with tab2:

    try:

        st.image(
            "results/svm_confusion_matrix.png",
            use_container_width=True
        )

        st.caption(
            "Confusion matrix for the final SVM classifier."
        )

    except Exception:

        st.warning(
            "svm_confusion_matrix.png was not found in results/."
        )


with tab3:

    try:

        st.image(
            "results/spam_keywords.png",
            use_container_width=True
        )

        st.caption(
            "Important words and patterns associated with spam."
        )

    except Exception:

        st.warning(
            "spam_keywords.png was not found in results/."
        )


# =========================================================
# HOW IT WORKS
# =========================================================

st.html("""
<div id="how-mailguard-ai-works" class="section">

    <div class="section-title">
        ⚙️ How MailGuard AI Works
    </div>

    <div class="section-description">
        Four main stages transform raw email text into a prediction.
    </div>

</div>
""")


s1, s2, s3, s4 = st.columns(4)


steps = [

    (
        "01",
        "Email Input",
        "The user enters or pastes an email message into the application."
    ),

    (
        "02",
        "NLP Processing",
        "The message is cleaned, tokenized, normalized and stemmed."
    ),

    (
        "03",
        "TF-IDF",
        "Text is converted into numerical features based on word importance."
    ),

    (
        "04",
        "SVM",
        "The trained Support Vector Machine predicts Spam or Ham."
    )

]


for column, step in zip(
    [s1, s2, s3, s4],
    steps
):

    with column:

        st.html(
            f"""
            <div class="step-card">

                <div class="step-number">
                    {step[0]}
                </div>

                <div class="feature-title">
                    {step[1]}
                </div>

                <div class="feature-text">
                    {step[2]}
                </div>

            </div>
            """
        )


# =========================================================
# TECHNOLOGY STACK
# =========================================================

st.html("""
<div id="technology-stack" class="section">

    <div class="section-title">
        🧰 Technology Stack
    </div>

    <div class="section-description">
        Technologies and libraries used to build MailGuard AI.
    </div>

</div>
""")


st.html("""
<div style="text-align:center;">

    <span class="tech">🐍 Python</span>

    <span class="tech">🐼 Pandas</span>

    <span class="tech">🔢 NumPy</span>

    <span class="tech">🧠 NLTK</span>

    <span class="tech">📊 Scikit-learn</span>

    <span class="tech">📐 TF-IDF</span>

    <span class="tech">🎯 SVM</span>

    <span class="tech">📈 Matplotlib</span>

    <span class="tech">🎨 Seaborn</span>

    <span class="tech">🌐 Streamlit</span>

    <span class="tech">💾 Joblib</span>

</div>
""")


# =========================================================
# ABOUT PROJECT
# =========================================================

st.html("""
<div id="about-project" class="section">

    <div class="section-title">
        ℹ️ About MailGuard AI
    </div>

    <div class="section-description">
        Project overview and system capabilities.
    </div>

</div>
""")


st.html("""
<div class="about-card">

    <div class="about-heading">
        📧 What is MailGuard AI?
    </div>

    <div class="about-text">

        MailGuard AI is a machine-learning-based email spam
        classification system designed to distinguish between
        legitimate email messages and spam.

        <br><br>

        The system applies Natural Language Processing to
        clean email text, uses TF-IDF to extract numerical
        text features, and applies supervised machine learning
        algorithms for classification.

        <br><br>

        Three models were trained and compared:
        Naive Bayes, Logistic Regression and Support Vector
        Machine. The SVM model achieved the best performance
        and was selected as the final classifier.

        <br><br>

        The final model is integrated into this Streamlit
        application to provide real-time email classification.

    </div>

</div>
""")


# =========================================================
# PROJECT HIGHLIGHTS
# =========================================================

st.html("""
<div class="section">

    <div class="section-title">
        ✨ Project Highlights
    </div>

</div>
""")


h1, h2, h3 = st.columns(3)


with h1:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🎯
        </div>

        <div class="feature-title">
            High Accuracy
        </div>

        <div class="feature-text">
            The final SVM classifier achieved 98.74% accuracy
            on the held-out test dataset.
        </div>

    </div>
    """)


with h2:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🔒
        </div>

        <div class="feature-title">
            Local Processing
        </div>

        <div class="feature-text">
            The trained model and vectorizer are loaded locally
            for real-time classification.
        </div>

    </div>
    """)


with h3:

    st.html("""
    <div class="feature-card">

        <div class="feature-icon">
            🚀
        </div>

        <div class="feature-title">
            Real-Time Prototype
        </div>

        <div class="feature-text">
            Streamlit provides an interactive interface for
            immediate Spam/Ham predictions.
        </div>

    </div>
    """)


# =========================================================
# SECURITY NOTICE
# =========================================================

st.html("""
<div class="security-card">

    <div class="security-title">
        🔒 Privacy & Security
    </div>

    <div class="security-text">
        MailGuard AI is a machine-learning project prototype.
        Do not submit confidential, personal or sensitive email content.
    </div>

</div>
""")


# =========================================================
# FOOTER
# =========================================================

st.html("""
<div class="footer">

    <div class="footer-brand">
        🛡️ MailGuard AI
    </div>

    AI-Powered Email Spam Classification

    <br>

    NLP • TF-IDF • Support Vector Machine • Streamlit

    <br><br>

    Machine Learning Project

</div>
""")