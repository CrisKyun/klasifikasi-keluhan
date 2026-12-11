import json
from pathlib import Path

import pandas as pd
import streamlit as st

from klasifikator import Klasifikator

st.set_page_config(page_title="Klasifikasi Keluhan Pasien", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model():
    return Klasifikator("model.json")


@st.cache_data
def load_metrics():
    p = Path("metrics.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


model = load_model()
metrics = load_metrics()

CONTOH = [
    "Batuk pilek sudah 3 hari, tenggorokan sakit dan hidung tersumbat",
    "Perut mual dan mules setelah makan pedas, sempat diare tadi pagi",
    "Muncul bintik merah gatal di lengan dan leher sejak kemarin",
    "Nyeri pinggang menjalar ke kaki setelah mengangkat beban berat",
    "Sakit kepala berdenyut disertai pusing berputar saat berdiri",
    "Badan panas tinggi dan lemas sejak 2 hari lalu",
    "Telat haid 2 minggu dan tes kehamilan positif",
]


def isi_contoh(teks):
    st.session_state["keluhan"] = teks


st.title("🩺 Klasifikasi Keluhan Pasien")
st.caption("Studi kasus: sistem rekam medis RedisWangi (praktik dokter mandiri) · Proyek PBL")

tab_klas, tab_eval, tab_tentang = st.tabs(["Klasifikasi", "Evaluasi Model", "Tentang"])

# ------------------------------------------------------------------ Klasifikasi
with tab_klas:
    st.write("Tulis keluhan pasien dengan bahasa sehari-hari, lalu sistem mengelompokkannya ke salah satu "
             f"dari {len(model.classes)} kategori untuk membantu pengurutan awal.")
    st.text_area("Keluhan pasien", key="keluhan", max_chars=500, height=120,
                 placeholder="Contoh: batuk pilek sudah 3 hari dan tenggorokan sakit")

    st.caption("Atau coba salah satu contoh:")
    kolom = st.columns(2)
    for i, teks in enumerate(CONTOH):
        kolom[i % 2].button(teks[:48] + ("…" if len(teks) > 48 else ""), key=f"contoh{i}",
                            on_click=isi_contoh, args=(teks,))

    if st.button("Klasifikasikan", type="primary"):
        teks = st.session_state.get("keluhan", "").strip()
        if len(teks) < 5:
            st.warning("Tulis keluhan minimal beberapa kata.")
        else:
            hasil = model.predict(teks)
            if hasil["label"] is None:
                st.warning("Tidak ada kata yang dikenali model. **Perlu ditinjau dokter.**")
            else:
                if hasil["label"] == "Di luar cakupan":
                    st.error("**Di luar cakupan.** Keluhan ini berada di luar cakupan sistem "
                             "(mis. haid/kehamilan, mata, gigi, atau kondisi non-umum). "
                             f"Model mengelompokkan ini sebagai **Di luar cakupan** (keyakinan {hasil['confidence']:.0%}). "
                             "Arahkan ke tenaga kesehatan yang sesuai.")
                elif hasil["needs_review"]:
                    st.warning(f"**Perlu ditinjau dokter.** Keyakinan model rendah "
                               f"({hasil['confidence']:.0%}). Kategori terdekat: **{hasil['label']}**")
                else:
                    st.success(f"Kategori: **{hasil['label']}** (keyakinan model {hasil['confidence']:.0%})")

                probs = pd.DataFrame({"Probabilitas": hasil["probs"]}).sort_values("Probabilitas", ascending=False)
                st.bar_chart(probs)
                if hasil["top_terms"]:
                    st.caption("Kata yang paling mendorong kategori ini: "
                               + ", ".join(t for t, _ in hasil["top_terms"]))

    st.info("Hasil ini hanya alat bantu pengelompokan, **bukan diagnosis**. "
            "Keputusan klinis tetap ada pada dokter.")

# ------------------------------------------------------------------ Evaluasi
with tab_eval:
    if not metrics:
        st.warning("metrics.json tidak ditemukan.")
    else:
        st.subheader("Perbandingan algoritma")
        st.dataframe(pd.DataFrame(metrics["models"]).rename(columns={
            "nama": "Algoritma", "cv_f1": "Macro-F1 (CV, data latih)", "test_f1": "Macro-F1 (data uji)"}),
            hide_index=True)
        st.caption("Model yang dipakai: Logistic Regression (menghasilkan probabilitas untuk ambang tinjauan dokter).")

        st.subheader("Hasil per kategori (Logistic Regression, data uji)")
        rep = pd.DataFrame(metrics["report"]).T
        rep.columns = ["Precision", "Recall", "F1", "Jumlah data uji"]
        st.dataframe(rep.round(3))

        st.subheader("Ambang 'perlu ditinjau dokter'")
        st.write(f"Ambang keyakinan: **{metrics['threshold']}**. Pada data uji, "
                 f"**{metrics['coverage_test']:.1%}** keluhan diproses otomatis dengan akurasi "
                 f"**{metrics['acc_test_kept']:.1%}**; sisanya ditandai untuk ditinjau dokter.")

        if Path("confusion_matrix.png").exists():
            st.subheader("Confusion matrix")
            st.image("confusion_matrix.png")

        d = metrics["dataset"]
        st.subheader("Data")
        st.write(f"Total {d['total']:,} keluhan ({d['per_kelas']:,} per kategori), "
                 f"{d['train']:,} data latih dan {d['test']:,} data uji.")
        st.caption("Skor diukur terhadap label hasil aturan tag, bukan label dokter. "
                   "Lihat tab Tentang untuk keterbatasan.")

# ------------------------------------------------------------------ Tentang
with tab_tentang:
    st.subheader("Studi kasus")
    st.write("Pada praktik dokter mandiri, pasien mengisi keluhan awal saat pendaftaran di RedisWangi. "
             "Sistem ini mengelompokkan keluhan tersebut secara otomatis agar dokter dapat memperoleh "
             "gambaran awal sebelum pemeriksaan.")
    st.subheader("Kategori")
    st.write("Pernapasan & THT • Pencernaan • Kulit • Muskuloskeletal • Neurologis • Demam & gejala umum • Di luar cakupan")
    st.write("**Definisi (sesuai pelatihan model):**")
    st.write(
        "- **Pernapasan & THT**: keluhan saluran napas dan THT, termasuk batuk, pilek, tenggorokan, sesak/asma, serta keluhan telinga.\n"
        "- **Pencernaan**: mual, muntah, diare, nyeri/perih perut, maag/asam lambung, dan keluhan saluran cerna.\n"
        "- **Kulit**: gatal, ruam, bintik, jerawat, bisul, dan keluhan kulit lainnya.\n"
        "- **Muskuloskeletal**: nyeri otot, sendi, pinggang, leher, cedera/pegal, dan keluhan gerak.\n"
        "- **Neurologis**: sakit kepala/pusing/migrain, kesemutan, lemas saraf, dan keluhan saraf.\n"
        "- **Demam & gejala umum**: demam/panas dan lemas **tanpa gejala dominan sistem organ lain**. "
        "Jika disertai gejala spesifik (mis. batuk, mual, ruam), keluhan diprioritaskan ke kategori gejala tersebut.\n"
        "- **Di luar cakupan**: keluhan di luar cakupan klinik umum ini, mis. haid/kehamilan, mata, gigi, atau kondisi non-umum."
    )
    st.subheader("Metode")
    st.write("Preprocessing teks (huruf kecil, normalisasi kata tidak baku, stopword), TF-IDF unigram+bigram, "
             "dan Logistic Regression. Model dilatih dengan scikit-learn lalu diekspor ke `model.json`.")
    st.subheader("Data")
    st.write("Pertanyaan pasien dari dataset publik Alodokter QnA (Hugging Face, `agufsamudra/alodokter-qna`, "
             "Apache-2.0). Tidak ada data pasien RedisWangi yang dipakai.")
    st.subheader("Keterbatasan")
    st.write("- Label dibuat semi-otomatis dari tag topik, bukan anotasi dokter, sehingga ada label yang keliru.\n"
             "- Gaya bahasa data (konsultasi online) berbeda dari keluhan di klinik.\n"
             "- Kategori 'Di luar cakupan' hanya menangkap sebagian kasus; keluhan di luar cakupan tetap perlu diarahkan manual.\n"
             "- Bukan alat diagnosis dan belum divalidasi secara klinis.")
