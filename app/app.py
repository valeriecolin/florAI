
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
import cv2

# =====================================
# 1. CONFIGURATION
# =====================================




st.set_page_config(
    page_title="FlorAI",
    page_icon="🌿",
    layout="wide"
)

APP_DIR = Path(__file__).parent
CSS_PATH = APP_DIR / "style.css"

# Load CSS
if CSS_PATH.exists():
    with open(CSS_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# GANTI dengan kelas sesuai urutan training!
CLASS_NAMES = [
    "Anthracnosa",
    "Cercospora",
    "Leaf Curl",
    "Healthy"
]


TREATMENTS = {
    "Anthracnosa": {
        "summary": "Caused by Colletotrichum fungi. Shows as dark, sunken spots on leaves and fruit, often with concentric rings. It spreads fast in wet and humid weather.",
        "actions": [
            "Remove and destroy infected leaves and fruit. Do not compost them.",
            "Avoid overhead watering and do not work among plants while they are wet.",
            "Apply a suitable fungicide following the product label.",
            "Improve air circulation by pruning dense foliage.",
        ],
        "prevention": [
            "Use certified disease-free seeds.",
            "Rotate crops and avoid planting chili repeatedly in the same soil.",
            "Clear plant debris after harvest.",
        ],
    },
    "Cercospora": {
        "summary": "Caused by Cercospora fungi (frogeye leaf spot). Shows as round spots with a light gray center and a dark border, sometimes with a yellow halo, which can cause leaf drop.",
        "actions": [
            "Remove heavily infected leaves and dispose of them away from the field.",
            "Water in the morning, at the base of the plant, to keep leaves dry.",
            "Apply a suitable fungicide following the product label.",
            "Keep plants well spaced and pruned for good air flow.",
        ],
        "prevention": [
            "Rotate crops and keep the field free of weeds and fallen leaves.",
            "Use well-drained soil or raised beds.",
            "Give balanced fertilizer so plants stay strong.",
        ],
    },
    "Leaf Curl": {
        "summary": "Often linked to a virus transmitted by whiteflies, thrips, or aphids, or to mite attacks. Leaves curl, shrink, and growth slows.",
        "actions": [
            "Remove and destroy severely infected plants so the problem does not spread.",
            "Control insect pests with yellow sticky traps or neem oil spray.",
            "Use an insecticide or miticide only if needed, following the label.",
            "Keep the plants well fed and watered so they stay strong.",
        ],
        "prevention": [
            "Use insect nets on seedlings.",
            "Use reflective (silver) mulch to repel whiteflies.",
            "Control weeds that host pests.",
        ],
    },
    "Healthy": {
        "summary": "The leaf looks healthy. No disease detected.",
        "actions": [
            "Keep watering regularly, at the base of the plant and not on the leaves.",
            "Give balanced fertilizer (N, P, K) according to the growth stage.",
            "Check your plants once a week for early symptoms.",
        ],
        "prevention": [
            "Keep spacing between plants for good air circulation.",
            "Keep the area clean of weeds and fallen leaves.",
        ],
    },
}

# Sesuaikan dengan preprocessing training
NORMALIZE = False

# =====================================
# 2. LOAD CSS
# =====================================

with open(CSS_PATH, "r") as file:
    st.markdown(
        f"<style>{file.read()}</style>",
        unsafe_allow_html=True
    )

# =====================================
# 3. LOAD MODEL
# =====================================

MODEL_PATH = "/content/drive/MyDrive/florai/cnn_cabai_2.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

input_shape = model.input_shape
IMG_HEIGHT = input_shape[1]
IMG_WIDTH = input_shape[2]

# =====================================
# 4. PREPROCESS IMAGE
# =====================================

# DEFINE FUNCTION pas_daun

import numpy as np
import cv2
from PIL import Image, ImageOps

S = 384

def pas_daun(im, size=S, margin=0.12, info=False):
    """Crop persegi berisi daun, atau None kalau tidak ada daun yang meyakinkan."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    W, H = im.size
    skala = 600 / max(W, H)
    kecil = np.array(im.resize((max(1, int(W * skala)), max(1, int(H * skala))), Image.LANCZOS))
    h, w = kecil.shape[:2]
    luas = h * w

    def tolak(alasan):
        return (None, {"alasan": alasan}) if info else None

    lab = cv2.cvtColor(kecil, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = cv2.GaussianBlur(lab[..., 0], (5, 5), 0)
    chroma = cv2.GaussianBlur(np.sqrt((lab[..., 1] - 128) ** 2 + (lab[..., 2] - 128) ** 2), (5, 5), 0)

    # 1. KERTAS = piksel terang berwarna netral (abu/putih), ambil yang terbesar
    netral = chroma < 10
    if netral.sum() < 0.05 * luas:
        return tolak("kertas tidak terdeteksi")
    Lp = np.percentile(L[netral], 80)
    kertas = (netral & (L > Lp - 60)).astype(np.uint8)
    kertas = cv2.morphologyEx(kertas, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n0, cc0, st0, _ = cv2.connectedComponentsWithStats(kertas)
    if n0 <= 1:
        return tolak("kertas tidak terdeteksi")
    besar = 1 + int(np.argmax(st0[1:, cv2.CC_STAT_AREA]))
    kertas = (cc0 == besar)
    if kertas.mean() < 0.20:
        return tolak(f"kertas terlalu sedikit ({kertas.mean():.0%})")

    # 2. KANDIDAT DAUN = piksel hijau bukan kertas, harus dikelilingi kertas
    hsv = cv2.cvtColor(kecil, cv2.COLOR_RGB2HSV)
    hijau = (hsv[..., 0] >= 25) & (hsv[..., 0] <= 95) & (hsv[..., 1] > 12) & (hsv[..., 2] > 15)
    gm = (hijau & ~kertas).astype(np.uint8)
    gm = cv2.morphologyEx(gm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    gabung = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, cc = cv2.connectedComponents(gabung)
    cincin_k = np.ones((41, 41), np.uint8)
    netral_luas = chroma < 14

    terbaik, skor_t, info_t = None, 0, None
    for i in range(1, n):
        komp = (cc == i)
        a = komp.sum()
        if a < 0.012 * luas:
            continue
        ring = cv2.dilate(komp.astype(np.uint8), cincin_k).astype(bool) & ~komp
        if ring.sum() == 0:
            continue
        kertas_ring = netral_luas[ring].mean()
        if kertas_ring < 0.55:           # dikelilingi kayu/tanaman = bukan daun target
            continue
        skor = (komp & (gm > 0)).sum() * kertas_ring
        if skor > skor_t:
            terbaik, skor_t = i, skor
            info_t = {"alasan": "ok", "kertas_ring": float(kertas_ring),
                      "area": float(a / luas), "kertas": float(kertas.mean())}
    if terbaik is None:
        return tolak("tidak ada daun di atas kertas")

    ys, xs = np.where(cc == terbaik)
    x0, x1 = xs.min() / skala, (xs.max() + 1) / skala
    y0, y1 = ys.min() / skala, (ys.max() + 1) / skala
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pendek = min(W, H)
    side = max(bw, bh) * (1 + 2 * margin)
    if side > pendek:
        side = max(bw, bh) * 1.06
    side = max(side, 32)

    if side <= pendek:                    # kasus normal: crop di dalam foto
        left = min(max(cx - side / 2, 0), W - side)
        top = min(max(cy - side / 2, 0), H - side)
        out = im.crop((int(left), int(top), int(left + side), int(top + side))).resize((size, size), Image.LANCZOS)
    else:                                 # daun lebih panjang dari sisi pendek foto
        bg = tuple(int(v) for v in np.median(kecil[kertas], axis=0))
        side = int(np.ceil(side))
        left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
        kanvas = Image.new("RGB", (side, side), bg)
        sl, stp = max(0, left), max(0, top)
        sr, sb = min(W, left + side), min(H, top + side)
        kanvas.paste(im.crop((sl, stp, sr, sb)), (sl - left, stp - top))
        out = kanvas.resize((size, size), Image.LANCZOS)
    return (out, info_t) if info else out

def preprocess_image(image):
    img = pas_daun(image, size=IMG_WIDTH)

    if img is None:          # tidak ada daun di kertas putih
        return None, None

    x = np.array(img, dtype="float32")

    if NORMALIZE:
        x = x / 255.0

    return np.expand_dims(x, axis=0), img




# cek bg putih
def check_white_background(image, border_frac=0.08, min_ratio=0.80):
    arr = np.array(image.resize((224, 224))).astype("float32") / 255.0
    b = int(224 * border_frac)

    mask = np.zeros((224, 224), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True

    border = arr[mask]
    mx = border.max(axis=1)
    mn = border.min(axis=1)
    saturation = (mx - mn) / (mx + 1e-6)

    is_bright = mx > 0.60        # terang
    is_plain = saturation < 0.25  # tidak berwarna

    ratio = float(np.mean(is_bright & is_plain))
    return ratio >= min_ratio, ratio


# maskot
import base64

def img_to_base64(path):
    path = Path(path)
    if not path.exists():
        return ""
    ext = path.suffix.replace(".", "")
    data = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/{ext};base64,{data}"

MASCOT = img_to_base64(APP_DIR / "maskot.png")
#LOGO = img_to_base64(APP_DIR / "logo.png")  # opsional


# =====================================
# 5. HEADER
# =====================================
st.markdown(f"""<div class="hero">
<img class="hero-mascot" src="{MASCOT}">
<div class="hero-text">
<h1>FlorAI</h1>
<p>Smart Detection for Healthier Chili Plants.<br>Identify chili leaf diseases with Artificial Intelligence.</p>
</div>
</div>""", unsafe_allow_html=True)


# =====================================
# 6. INTRODUCTION
# =====================================

st.markdown(
    '<div class="section-title">Welcome to FlorAI</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section-desc">
    A simple AI-powered tool to help identify diseases
    in chili plants through leaf image analysis.
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>Easy Detection</h3>
        <p>Upload a leaf image and let our AI analyze it.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>AI Analysis</h3>
        <p>Image classification powered by a trained CNN model.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>Instant Results</h3>
        <p>View the predicted class and its confidence score.</p>
    </div>
    """, unsafe_allow_html=True)

# =====================================
# 7. IMAGE UPLOAD
# =====================================


st.markdown(
    '<div class="section-title">Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section-desc">
    Upload a clear photo of a chili leaf to start the detection process.
</div>
""", unsafe_allow_html=True)

st.markdown("""<div class="tips-card">
<h4>Photo Guidelines</h4>
<ul>
<li>Take photos against a white or plain background.</li>
<li>Make sure the leaf is clearly visible and in focus.</li>
<li>Ensure the entire leaf is visible and not overlapping with other leaves.</li>
</ul>
</div>""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose a chili leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")

    left, right = st.columns([1, 1])

    with left:
        st.image(image, caption="Uploaded chili leaf", use_container_width=True)

    with right:
        st.markdown("### Image ready!")
        st.write("Your image has been uploaded successfully.")
        st.write(f"Original image size: {image.width} × {image.height}")


        ok_bg, bg_ratio = check_white_background(image)
        if not ok_bg:
            st.warning(
                "The photo background is not white or plain."
                "Place the leaf on a white sheet of paper and take another photo."
            )

        detect = st.button("Analyze Leaf", type="primary", use_container_width=True, disabled=not ok_bg)

        status_box = st.empty()

    # ===== HASIL: di luar kolom, jadi full width =====
    if detect:

        with st.spinner("Analyzing leaf image..."):
            processed, cropped = preprocess_image(image)

            if processed is None:
                status_box.error(
                    "No leaf detected on a plain white sheet of paper. "
                    "Place one leaf on white paper and take another photo."
                )
                st.stop()

            prediction = model.predict(processed, verbose=0)
            scores = prediction[0]
            predicted_index = int(np.argmax(scores))
            confidence = float(scores[predicted_index]) * 100

        if len(scores) != len(CLASS_NAMES):
            st.error("Jumlah kelas tidak sesuai dengan output model. Periksa CLASS_NAMES.")
        else:
            predicted_name = CLASS_NAMES[predicted_index]

            status_box.success(
                f"Analysis complete! Result: **{predicted_name}** "
                f"({confidence:.1f}%). Scroll down for details."

            )


            st.markdown("---")

            st.markdown("""<div class="result-card">
            <h2>Analysis Complete ✓</h2>
            <p>Here is the prediction from FlorAI.</p>
            </div>""", unsafe_allow_html=True)

            r1, r2 = st.columns(2)
            with r1:
                st.markdown("### Detection Result")
                st.success(f"Predicted Class:  **{predicted_name}**")
            with r2:
                st.markdown("### Confidence")
                st.metric("Model Confidence", f"{confidence:.2f}%")


            st.markdown("### Class Probability")
            cols = st.columns(len(CLASS_NAMES))
            for i, name in enumerate(CLASS_NAMES):
                with cols[i]:
                  with st.container(border=True):
                    st.write(f"**{name}** — {scores[i]*100:.2f}%")
                    st.progress(float(np.clip(scores[i], 0, 1)))

            st.caption(
                "AI prediction is an initial screening result, "
                "not a definitive plant disease diagnosis."
            )

            # ===== Low confidence warning =====
            if confidence < 60:
                st.warning(
                    "The model confidence is low. Try uploading a clearer, "
                    "well-lit photo of a single leaf for a more reliable result."
                )

            # ===== Treatment recommendations =====
            st.markdown("### Recommended Actions")

            info = TREATMENTS.get(predicted_name)

            if info:
                st.info(info["summary"])

                t1, t2 = st.columns(2)

                with t1:
                  with st.container(border=True):
                    st.markdown("**What to do now**")
                    st.markdown("\n".join(f"- {x}" for x in info["actions"]))

                with t2:
                  with st.container(border=True):
                    st.markdown("**Prevention**")
                    st.markdown("\n".join(f"- {x}" for x in info["prevention"]))


# =====================================
# 8. FOOTER
# =====================================

st.markdown("""
<div class="footer">
    <p>FlorAI © 2026</p>
    <p>Smart Technology for Healthier Chili Plants</p>
</div>
""", unsafe_allow_html=True)
