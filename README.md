# Klasifikasi Keluhan Pasien (RedisWangi)

Aplikasi Streamlit untuk mengelompokkan keluhan pasien ke 7 kategori
(Pernapasan & THT, Pencernaan, Kulit, Muskuloskeletal, Neurologis, Demam & gejala umum, Di luar cakupan).

- Model: TF-IDF (unigram+bigram) + Logistic Regression, dilatih dengan scikit-learn dan diekspor ke `model.json`
- Data: Alodokter QnA (Hugging Face `agufsamudra/alodokter-qna`), label semi-otomatis dari tag topik
- Jalankan lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`
- Bukan alat diagnosis.

## Definisi kategori

- **Pernapasan & THT**: saluran napas dan THT (batuk, pilek, tenggorokan, sesak/asma), termasuk keluhan telinga.
- **Pencernaan**: mual, muntah, diare, nyeri/perih perut, maag/asam lambung, dan keluhan saluran cerna.
- **Kulit**: gatal, ruam, bintik, jerawat, bisul, dan keluhan kulit.
- **Muskuloskeletal**: nyeri otot, sendi, pinggang, leher, cedera/pegal, dan keluhan gerak.
- **Neurologis**: sakit kepala/pusing/migrain, kesemutan, dan keluhan saraf.
- **Demam & gejala umum**: demam/panas dan lemas **tanpa gejala dominan sistem organ lain**. Keluhan campuran (misalnya demam + batuk/mual/ruam) diprioritaskan ke kategori gejala spesifiknya.
- **Di luar cakupan**: di luar cakupan klinik umum ini (misalnya haid/kehamilan, mata, gigi, kondisi non-umum). Aplikasi menampilkan peringatan khusus untuk kategori ini.
