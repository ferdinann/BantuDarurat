# 🤖 BantuDarurat: AI-Powered Emergency & Disaster Assistant

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Ferdinann/Chatbot_PertolonganPertama)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://tensorflow.org/)

**BantuDarurat** adalah chatbot interaktif berbasis *Deep Learning* yang dirancang untuk memberikan informasi edukasi mengenai kesiapsiagaan bencana, pertolongan pertama (First Aid), serta pemantauan data cuaca dan gempa secara *real-time* di Indonesia.

---

## 📌 Problem Statement
Indonesia memiliki risiko bencana alam yang tinggi, namun tingkat pengetahuan dasar masyarakat mengenai pertolongan pertama dan kesiapsiagaan bencana masih rendah. Informasi yang ada seringkali tersebar dan sulit diakses secara cepat saat situasi darurat. Hal ini menyebabkan kebingungan dan kesalahan penanganan awal yang dapat memperparah dampak bencana.

## 💡 Solusi
BantuDarurat hadir sebagai asisten digital yang menyediakan informasi kebencanaan secara cepat, akurat, dan interaktif. Dengan memanfaatkan teknologi NLP, aplikasi ini mampu memahami pertanyaan pengguna dan memberikan panduan tindakan sebelum, saat, dan setelah bencana terjadi.

---

## ✨ Fitur Utama
* **Chatbot Edukatif AI:** Memberikan panduan pertolongan pertama dan evakuasi melalui percakapan alami.
* **Info Gempa Real-time:** Terintegrasi dengan **API BMKG** untuk menampilkan magnitudo, kedalaman, dan lokasi gempa terkini.
* **Prediksi Cuaca:** Informasi cuaca berdasarkan wilayah di seluruh Indonesia secara *real-time*.
* **Natural Language Processing (NLP):** Memahami maksud pertanyaan dalam Bahasa Indonesia dengan akurasi tinggi.
* **Confidence Score:** Menampilkan tingkat kepercayaan model terhadap jawaban yang diberikan.
* **Panduan Komprehensif:** Instruksi langkah-demi-langkah untuk penanganan medis darurat dan mitigasi bencana.

---

## 🛠️ Teknologi & Tools
| Komponen | Teknologi |
|---|---|
| **Deep Learning Model** | Bidirectional LSTM (Long Short-Term Memory) |
| **Framework AI** | TensorFlow & Keras |
| **NLP Library** | NLTK (Natural Language Toolkit) |
| **Data Source** | API BMKG & Dataset Kesiapsiagaan Resmi |
| **Language** | Python |
| **Interface** | Gradio |
| **Deployment** | Hugging Face Spaces |



---

## 🚀 Cara Penggunaan
1.  **Akses Aplikasi:** Buka [BantuDarurat di Hugging Face](https://huggingface.co/spaces/Ferdinann/Chatbot_PertolonganPertama).
2.  **Tanya Chatbot:** Ketik pertanyaan (contoh: *"Cara mengobati luka bakar"*) atau klik tombol saran yang tersedia.
3.  **Cek Info Gempa:** Lihat panel sisi kanan untuk data gempa terbaru. Klik **"Refresh Info Gempa"** untuk data terkini.
4.  **Pantau Cuaca:** Pilih provinsi/kota pada menu *dropdown* dan klik **"Cek Cuaca"**.

---

## 📈 Rencana Pengembangan
* **GeoAI Integration:** Visualisasi titik koordinat gempa dan rute evakuasi terdekat pada peta.
* **Offline Mode (PWA):** Akses informasi pertolongan pertama tanpa koneksi internet.
* **Local Language Support:** Dukungan bahasa daerah untuk menjangkau pelosok Indonesia.
* **Early Warning System:** Notifikasi otomatis berdasarkan lokasi GPS pengguna.

---

*Proyek ini dikembangkan sebagai bagian dari solusi teknologi untuk meningkatkan resiliensi masyarakat Indonesia terhadap bencana.*
