"""
SentiShop AI - Sistem Cerdas Analisis Sentimen Review E-Commerce
Dataset: Google Play Store User Reviews (Kaggle) + dataset bawaan (fallback)
Algoritma: Naive Bayes + TF-IDF

Cara pakai dataset Kaggle:
  1. Download: https://www.kaggle.com/datasets/lava18/google-play-store-apps
  2. Taruh file 'googleplaystore_user_reviews.csv' di folder  data/
  3. Restart server — otomatis terbaca!
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re, os, json, io, base64
import joblib
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

app = Flask(__name__, template_folder='templates', static_folder='templates/static')

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
IMG_DIR   = os.path.join(BASE_DIR, 'templates', 'static', 'img')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMG_DIR,   exist_ok=True)

state = {'model': None, 'tfidf': None, 'metrics': None, 'ready': False, 'dataset_source': 'bawaan'}

# ══════════════════════════════════════════════════════════════
#  PATH DATASET CSV KAGGLE
#  Taruh file CSV di salah satu path berikut:
#    c:\uassc\data\googleplaystore_user_reviews.csv
#    c:\uassc\data\dataset.csv
#  Kolom yang dikenali:
#    - Translated_Review + Sentiment  (Google Play Store Reviews)
#    - review + sentiment             (format umum)
#    - text + label                   (format umum)
#    - content + score                (App Store style)
# ══════════════════════════════════════════════════════════════

CSV_PATHS = [
    os.path.join(BASE_DIR, 'data', 'googleplaystore_user_reviews.csv'),
    os.path.join(BASE_DIR, 'data', 'dataset.csv'),
    os.path.join(BASE_DIR, 'uploads', 'dataset.csv'),
]

def load_csv_dataset():
    """Coba baca dataset dari file CSV Kaggle. Return list of (text, label) atau None."""
    for csv_path in CSV_PATHS:
        if not os.path.exists(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path, encoding='utf-8', on_bad_lines='skip')
            print(f"  📂 CSV ditemukan: {csv_path} ({len(df)} baris)")
            df.columns = [c.strip() for c in df.columns]

            # Deteksi kolom teks dan label secara otomatis
            text_col, label_col = None, None

            # Google Play Store Reviews (Kaggle)
            if 'Translated_Review' in df.columns and 'Sentiment' in df.columns:
                text_col, label_col = 'Translated_Review', 'Sentiment'
                df = df.dropna(subset=[text_col, label_col])
                # Positive=1, Negative=0, Neutral dibuang
                df = df[df[label_col].str.lower().isin(['positive','negative'])]
                df['_label'] = df[label_col].str.lower().map({'positive':1,'negative':0})

            # Format umum: review/text + sentiment/label
            elif any(c in df.columns for c in ['review','text','ulasan','komentar']) and \
                 any(c in df.columns for c in ['sentiment','label','sentimen','kelas']):
                text_col  = next(c for c in ['review','text','ulasan','komentar'] if c in df.columns)
                label_col = next(c for c in ['sentiment','label','sentimen','kelas'] if c in df.columns)
                df = df.dropna(subset=[text_col, label_col])
                uniq = df[label_col].astype(str).str.lower().unique()
                # Coba map ke 0/1
                pos_kw = ['positive','positif','pos','1','baik','bagus']
                neg_kw = ['negative','negatif','neg','0','buruk','jelek']
                def map_label(v):
                    v = str(v).lower().strip()
                    if v in pos_kw: return 1
                    if v in neg_kw: return 0
                    try:
                        n = float(v)
                        if n >= 4: return 1
                        if n <= 2: return 0
                    except: pass
                    return None
                df['_label'] = df[label_col].map(map_label)
                df = df.dropna(subset=['_label'])
                df['_label'] = df['_label'].astype(int)

            # App Store: content + score
            elif 'content' in df.columns and 'score' in df.columns:
                text_col = 'content'
                df = df.dropna(subset=[text_col, 'score'])
                df['score'] = pd.to_numeric(df['score'], errors='coerce')
                df = df.dropna(subset=['score'])
                df = df[df['score'] != 3]  # buang neutral
                df['_label'] = (df['score'] >= 4).astype(int)

            else:
                print(f"  ⚠️  Kolom tidak dikenali: {list(df.columns)}")
                continue

            if text_col is None or '_label' not in df.columns:
                continue

            df = df[[text_col, '_label']].rename(columns={text_col: 'review', '_label': 'sentiment'})
            df = df.dropna()
            df = df[df['review'].astype(str).str.len() > 5]

            # Batasi maks 5000 per kelas agar training tidak terlalu lama
            pos = df[df['sentiment'] == 1].sample(min(5000, len(df[df['sentiment']==1])), random_state=42)
            neg = df[df['sentiment'] == 0].sample(min(5000, len(df[df['sentiment']==0])), random_state=42)
            df_balanced = pd.concat([pos, neg]).sample(frac=1, random_state=42).reset_index(drop=True)

            result = list(zip(df_balanced['review'].astype(str), df_balanced['sentiment'].astype(int)))
            print(f"  ✅ Dataset CSV dimuat: {len(result)} data (Positif: {len(pos)}, Negatif: {len(neg)})")
            return result, os.path.basename(csv_path)

        except Exception as e:
            print(f"  ⚠️  Gagal baca {csv_path}: {e}")
            continue

    return None, None


# ══════════════════════════════════════════════════════════════
#  DATASET BAWAAN (ditanam langsung — Google Play Store style)
#  Digunakan sebagai fallback jika tidak ada file CSV
# ══════════════════════════════════════════════════════════════

DATASET_BUILTIN = [
    # ── POSITIF ───────────────────────────────────────────────
    ("Aplikasi sangat bagus dan mudah digunakan fitur lengkap", 1),
    ("Keren banget tampilan menarik dan responsif sekali", 1),
    ("Sangat puas dengan aplikasi ini tidak ada bug sama sekali", 1),
    ("Aplikasi terbaik yang pernah saya pakai recommended", 1),
    ("Fitur lengkap mudah dipahami loading cepat banget", 1),
    ("Bagus sekali update terbaru makin canggih dan stabil", 1),
    ("Sangat membantu pekerjaan sehari hari terima kasih developer", 1),
    ("Mantap tidak pernah crash stabil banget di semua perangkat", 1),
    ("Suka banget sama aplikasinya simple tapi powerful", 1),
    ("Pelayanan customer service cepat dan ramah aplikasi oke", 1),
    ("Produk bagus pengiriman cepat sesuai deskripsi puas", 1),
    ("Kualitas sangat memuaskan harga terjangkau beli lagi", 1),
    ("Barang original packing aman seller terpercaya recommended", 1),
    ("Fast respon produk sesuai foto puas belanja disini", 1),
    ("Puas belanja disini akan order lagi top seller", 1),
    ("Mantap sesuai ekspektasi pengiriman kilat sampai hari ini", 1),
    ("Produk premium worth it banget kualitas terjamin", 1),
    ("Seller ramah barang bagus pengiriman on time selalu", 1),
    ("Sangat puas produk asli tidak mengecewakan sama sekali", 1),
    ("Bagus banget kualitasnya cocok untuk dipakai sehari hari", 1),
    ("Aplikasi ini sangat memudahkan transaksi online saya", 1),
    ("Interface clean dan user friendly suka banget tampilannya", 1),
    ("Notifikasi real time transaksi aman recommended banget", 1),
    ("Promo banyak cashback sering hemat banget belanja disini", 1),
    ("Pengiriman super cepat sampai di hari yang sama luar biasa", 1),
    ("Produk sesuai gambar kualitas premium puas sekali", 1),
    ("Toko terpercaya barang original bintang 5 untuk seller", 1),
    ("Sangat bagus tidak ada masalah sama sekali selama pemakaian", 1),
    ("Top deh cepat murah berkualitas tinggi tidak ada duanya", 1),
    ("Puas banget sesuai ekspektasi bahkan lebih baik dari foto", 1),
    ("Great app works perfectly without any issues at all", 1),
    ("Amazing product quality fast delivery very satisfied", 1),
    ("Best purchase ever exactly as described love it so much", 1),
    ("Excellent service quick response highly recommend this shop", 1),
    ("Perfect condition well packed arrived on time thank you", 1),
    ("Outstanding quality worth every penny will buy again", 1),
    ("Super fast delivery great quality 5 stars no doubt", 1),
    ("Very good app smooth and easy to navigate love it", 1),
    ("Love this app best features no bugs at all perfect", 1),
    ("Fantastic experience will definitely buy again next time", 1),
    ("Aplikasi stabil jarang error performa bagus sekali", 1),
    ("Beli berkali kali selalu memuaskan seller amanah terpercaya", 1),
    ("Kualitas gambar sesuai aslinya tidak mengecewakan sama sekali", 1),
    ("Update rutin developer aktif aplikasi makin bagus tiap versi", 1),
    ("Fitur pembayaran mudah aman dan terpercaya sangat recommended", 1),
    ("Barang sampai kondisi sempurna packing double bubble wrap aman", 1),
    ("Respon penjual cepat solusi masalah langsung ditangani baik", 1),
    ("Produk tahan lama sudah pakai 6 bulan masih bagus banget", 1),
    ("Harga kompetitif kualitas tidak kalah dari brand mahal luar negeri", 1),
    ("Sangat direkomendasikan untuk semua kalangan bintang lima", 1),
    ("Pengiriman kilat barang aman sampai dengan selamat puas", 1),
    ("Aplikasi ringan tidak boros baterai sangat recommended", 1),
    ("Produk asli bersegel puas sekali dengan pembelian ini", 1),
    ("Seller profesional komunikatif masalah cepat diselesaikan", 1),
    ("Kualitas jahitan rapi bahan tebal sesuai foto puas", 1),
    ("Aplikasi mudah dioperasikan bahkan untuk orang tua sekalipun", 1),
    ("Sangat worth it harga murah kualitas premium terbaik", 1),
    ("Barang sesuai ekspektasi tidak ada cacat sama sekali", 1),
    ("Love the quality amazing packaging fast shipping recommended", 1),
    ("Best seller trusted shop original product satisfied", 1),
    ("Works great no lag no crash excellent performance", 1),
    ("Good quality product arrived fast well packaged happy", 1),
    ("Highly recommend fast delivery good communication seller", 1),
    ("Perfect app easy to use great design no issues", 1),
    ("Excellent product exactly what I ordered very happy", 1),
    ("Great value for money quality exceeded expectations amazing", 1),
    ("Smooth transaction fast response satisfied with purchase", 1),
    ("Product as described good quality happy with service", 1),
    ("Top quality seller five stars highly recommended shop", 1),
    ("App is fast reliable and feature rich love it", 1),
    ("Very satisfied with the product packaging and delivery speed", 1),
    ("Belanja nyaman aman terpercaya produk sesuai ekspektasi", 1),
    ("Aplikasi canggih fitur baru terus bertambah suka banget", 1),
    ("Respon admin cepat ramah profesional sangat membantu", 1),
    ("Produk berkualitas tinggi tahan lama nilai uang sepadan", 1),
    ("Pengalaman belanja menyenangkan akan kembali lagi pasti", 1),
    ("Kualitas produk melebihi ekspektasi sangat puas senang", 1),
    ("Aplikasi tidak pernah bermasalah sejak pertama diinstall bagus", 1),
    ("Seller jujur produk asli tidak mengecewakan recommended", 1),
    ("Harga sesuai kualitas bahkan lebih bagus dari yang diharapkan", 1),
    ("Pengiriman tepat waktu barang sampai mulus tidak rusak", 1),
    ("Aplikasi sangat berguna membantu aktivitas sehari hari banget", 1),
    # ── NEGATIF ───────────────────────────────────────────────
    ("Aplikasi sering crash tidak bisa dibuka sama sekali parah", 0),
    ("Sangat mengecewakan banyak bug dan error terus tidak berguna", 0),
    ("Barang tidak sesuai foto kualitas sangat buruk mengecewakan", 0),
    ("Kecewa banget produk palsu tidak original rugi beli", 0),
    ("Pengiriman sangat lambat barang rusak sampai tidak aman", 0),
    ("Seller tidak responsif barang tidak sampai sampai lapor", 0),
    ("Rugi beli disini produk tidak sesuai deskripsi bohong", 0),
    ("Buruk sekali tidak rekomen jangan beli disini tipu", 0),
    ("Aplikasi lambat loading lama sering force close menjengkelkan", 0),
    ("Update malah bikin error fitur hilang mengecewakan banget", 0),
    ("Produk cacat kondisi rusak saat diterima tidak bisa dipakai", 0),
    ("Penjual tidak jujur foto produk sangat menipu pembeli", 0),
    ("Kualitas sangat jelek mudah rusak dalam seminggu pemakaian", 0),
    ("Sangat tidak puas tidak sesuai ekspektasi sama sekali kecewa", 0),
    ("Minta refund susah banget customer service tidak membantu", 0),
    ("Barang palsu tidak original penipuan terang terangan lapor", 0),
    ("Sangat mengecewakan tidak akan beli lagi disini kapok", 0),
    ("Packing tidak aman barang pecah penjual cuek tidak tanggung", 0),
    ("Aplikasi tidak bisa login akun hilang data raib parah", 0),
    ("Worst app ever crashes every time uninstalled immediately", 0),
    ("Terrible quality broke after one day waste of money awful", 0),
    ("Very disappointed not as described want refund scam seller", 0),
    ("Awful experience seller not responding avoid this shop", 0),
    ("Poor quality product completely different from picture fake", 0),
    ("App is buggy and slow keeps crashing every time terrible", 0),
    ("Horrible service package never arrived no response ignore", 0),
    ("Fake product not original total scam do not buy here", 0),
    ("Very bad broken on arrival packaging was damaged terrible", 0),
    ("Worst purchase ever complete waste of money disappointed", 0),
    ("Disgusting quality seller is dishonest avoid at all costs", 0),
    ("Aplikasi tidak bisa dipakai error terus menerus parah banget", 0),
    ("Kecewa total produk tidak berfungsi dari awal tidak berguna", 0),
    ("Seller tipu kirim barang beda dari pesanan tidak amanah", 0),
    ("Sangat buruk tidak ada respon dari penjual sama sekali", 0),
    ("Barang tidak datang padahal sudah bayar lunas tidak jelas", 0),
    ("Kualitas sangat rendah tidak sepadan dengan harga mahal", 0),
    ("Aplikasi makan baterai banget HP jadi panas tidak efisien", 0),
    ("Fitur utama tidak berjalan sama sekali tidak berguna hapus", 0),
    ("Produk tidak sesuai ukuran tidak bisa ditukar kecewa", 0),
    ("Sangat kecewa tidak original tidak rekomendasi sama sekali", 0),
    ("Paket rusak parah isi hilang tidak ditanggung penjual", 0),
    ("Developer tidak peduli laporan bug dari pengguna setia", 0),
    ("Transaksi gagal tapi uang tetap terpotong tidak aman berbahaya", 0),
    ("Barang murah kualitas sangat jauh di bawah ekspektasi kecewa", 0),
    ("Seller tidak profesional masalah tidak pernah diselesaikan", 0),
    ("Aplikasi penuh iklan sangat mengganggu penggunaan tidak nyaman", 0),
    ("Tidak bisa checkout error terus sangat menyebalkan parah", 0),
    ("Produk palsu dijual dengan harga produk asli penipuan nyata", 0),
    ("Sangat mengecewakan akan melaporkan ke pihak berwajib", 0),
    ("Horrible app data breach reported uninstalled immediately", 0),
    ("App crashes on startup useless completely broken garbage", 0),
    ("Received wrong item seller unresponsive very frustrated", 0),
    ("Quality is terrible not worth the price disappointed", 0),
    ("Shipping took forever item damaged on arrival terrible", 0),
    ("Customer service is the worst never resolved my issue", 0),
    ("Product stopped working after 3 days cheap quality", 0),
    ("Fake reviews this product is garbage do not buy", 0),
    ("App full of ads can not even use it properly uninstall", 0),
    ("Seller lied about product condition total waste of money", 0),
    ("Very unhappy with purchase will never shop here again", 0),
    ("Broken product received no help from seller awful", 0),
    ("App is extremely slow and crashes constantly unusable", 0),
    ("Disappointed with quality does not match description", 0),
    ("Order never arrived and seller stopped responding bad", 0),
    ("Worst shopping experience ever avoid this store at all", 0),
    ("Product is completely different from photos misleading", 0),
    ("App drains battery kills phone performance terrible", 0),
    ("Received counterfeit product seller is a scammer report", 0),
    ("Packaging was awful product arrived broken no refund", 0),
    ("Interface confusing app freezes constantly unusable app", 0),
    ("Produk rusak dari dalam tidak ada respon penjual sama sekali", 0),
    ("Aplikasi boros data tidak efisien sangat mengecewakan", 0),
    ("Barang tidak sesuai ukuran penjual tidak mau tanggung jawab", 0),
    ("Kualitas jelek mudah pudar warna berbeda dari foto asli", 0),
    ("Sangat lambat respon seller tidak profesional kecewa total", 0),
    ("Produk tidak berfungsi sejak dibuka pertama kali parah banget", 0),
    ("Tidak rekomen sama sekali kualitas sangat mengecewakan semua", 0),
    ("Uang sudah keluar barang tidak sampai lapor tidak ada respon", 0),
    ("Aplikasi sering timeout tidak bisa digunakan untuk transaksi", 0),
    ("Seller kirim barang salah tidak mau ganti rugi sangat buruk", 0),
    ("Produk palsu kualitas rendah harga tidak sesuai nilai barang", 0),
]

# ══════════════════════════════════════════════════════════════
#  PREPROCESSING & TRAINING
# ══════════════════════════════════════════════════════════════

STOPWORDS = {
    'yang','dan','di','ke','dari','ini','itu','dengan','untuk','pada',
    'adalah','dalam','juga','saya','kami','kita','anda','nya',
    'ada','sudah','akan','bisa','lebih','saat','oleh','tetapi','jika',
    'karena','seperti','setelah','saja','masih','belum','agar','atau',
    'jadi','bagi','sedang','pun','me','se','kan','lah','ku','mu',
    'deh','sih','nih','dong','lho','ya','aja','tapi','juga','namun'
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return ' '.join(words)

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64

def train_model():
    print("Training model...")

    # Coba baca dari CSV Kaggle dulu, fallback ke dataset bawaan
    csv_data, csv_filename = load_csv_dataset()
    if csv_data:
        raw_data = csv_data
        dataset_source = f'CSV: {csv_filename} ({len(csv_data)} data)'
        state['dataset_source'] = dataset_source
        print(f"  📊 Pakai dataset CSV: {dataset_source}")
    else:
        raw_data = DATASET_BUILTIN
        state['dataset_source'] = f'Dataset bawaan ({len(DATASET_BUILTIN)} data)'
        print(f"  📊 Pakai dataset bawaan ({len(DATASET_BUILTIN)} data)")

    df = pd.DataFrame(raw_data, columns=['review', 'sentiment'])
    df['clean'] = df['review'].apply(clean_text)
    df = df[df['clean'].str.len() > 0]

    X_train, X_test, y_train, y_test = train_test_split(
        df['clean'], df['sentiment'], test_size=0.2, random_state=42, stratify=df['sentiment']
    )

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=1, sublinear_tf=True)
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    model = MultinomialNB(alpha=0.3)
    model.fit(Xtr, y_train)

    y_pred = model.predict(Xte)
    metrics = {
        'accuracy':  round(accuracy_score(y_test, y_pred)*100, 2),
        'precision': round(precision_score(y_test, y_pred, average='weighted', zero_division=0)*100, 2),
        'recall':    round(recall_score(y_test, y_pred, average='weighted', zero_division=0)*100, 2),
        'f1':        round(f1_score(y_test, y_pred, average='weighted', zero_division=0)*100, 2),
        'total_data': len(df),
        'train_data': len(X_train),
        'test_data':  len(X_test),
        'features':   int(Xtr.shape[1]),
        'pos_count':  int(df['sentiment'].sum()),
        'neg_count':  int((df['sentiment']==0).sum()),
        'cm': confusion_matrix(y_test, y_pred).tolist(),
        'dataset_source': state.get('dataset_source', '-')
    }

    # Grafik evaluasi
    cm = np.array(metrics['cm'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor('#f7f8fc')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negatif','Positif'], yticklabels=['Negatif','Positif'],
                ax=axes[0], linewidths=0.5, annot_kws={'size':14,'weight':'bold'})
    axes[0].set_title('Confusion Matrix', fontweight='bold', fontsize=13)
    axes[0].set_ylabel('Aktual'); axes[0].set_xlabel('Prediksi')

    vals = [metrics['accuracy'], metrics['precision'], metrics['recall'], metrics['f1']]
    bars = axes[1].bar(['Accuracy','Precision','Recall','F1-Score'],
                       [v/100 for v in vals],
                       color=['#667eea','#764ba2','#56CCF2','#2F80ED'],
                       width=0.5, edgecolor='white', linewidth=1.5)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_title('Metrik Evaluasi', fontweight='bold', fontsize=13)
    axes[1].axhline(0.9, color='red', linestyle='--', alpha=0.4, label='Target 90%')
    axes[1].legend(fontsize=9)
    for bar, val in zip(bars, vals):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
                     f'{val}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'evaluation.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)

    # Grafik distribusi
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    fig2.patch.set_facecolor('#f7f8fc')
    ax2.pie([metrics['pos_count'], metrics['neg_count']],
            labels=['Positif','Negatif'], autopct='%1.1f%%',
            colors=['#56CCF2','#FC8181'], startangle=90,
            wedgeprops=dict(edgecolor='white', linewidth=2))
    ax2.set_title(f"Distribusi Dataset\n({metrics['total_data']} data)",
                  fontweight='bold', fontsize=12)
    fig2.savefig(os.path.join(IMG_DIR, 'distribution.png'), dpi=130, bbox_inches='tight')
    plt.close(fig2)

    joblib.dump(model, os.path.join(MODEL_DIR, 'model.pkl'))
    joblib.dump(tfidf, os.path.join(MODEL_DIR, 'tfidf.pkl'))
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f)

    state.update({'model': model, 'tfidf': tfidf, 'metrics': metrics, 'ready': True})
    print(f"  ✅ Accuracy: {metrics['accuracy']}% | Features: {metrics['features']}")
    return metrics

# ══════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html', metrics=state['metrics'])

@app.route('/predict', methods=['POST'])
def predict():
    if not state['ready']:
        return jsonify({'error': 'Model belum siap, refresh halaman.'}), 400

    data   = request.get_json()
    review = data.get('review', '').strip()
    if len(review) < 3:
        return jsonify({'error': 'Review terlalu pendek!'}), 400

    cleaned = clean_text(review)
    if not cleaned:
        return jsonify({'error': 'Teks tidak valid.'}), 400

    vec      = state['tfidf'].transform([cleaned])
    pred     = state['model'].predict(vec)[0]
    prob     = state['model'].predict_proba(vec)[0]
    prob_pos = round(float(prob[1])*100, 1)
    prob_neg = round(float(prob[0])*100, 1)

    if pred == 1:
        label, emoji, color = 'Positif', '😊', 'success'
        conf = prob_pos
        msg  = 'Review ini mengandung sentimen POSITIF — pelanggan puas dengan produk.'
    else:
        label, emoji, color = 'Negatif', '😞', 'danger'
        conf = prob_neg
        msg  = 'Review ini mengandung sentimen NEGATIF — pelanggan tidak puas dengan produk.'

    feat  = state['tfidf'].get_feature_names_out()
    dense = vec.toarray()[0]
    top   = [(feat[i], round(float(dense[i]),4))
             for i in np.argsort(dense)[::-1][:5] if dense[i]>0]

    return jsonify({
        'success': True, 'label': label, 'emoji': emoji,
        'color': color, 'confidence': conf,
        'prob_positif': prob_pos, 'prob_negatif': prob_neg,
        'message': msg, 'original_text': review, 'cleaned_text': cleaned,
        'top_words': top
    })

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    if not state['ready']:
        return jsonify({'error': 'Model belum siap!'}), 400

    reviews = [r.strip() for r in request.get_json().get('reviews',[]) if r.strip()][:10]
    if not reviews:
        return jsonify({'error': 'Tidak ada review valid'}), 400

    results = []
    for rev in reviews:
        cl = clean_text(rev)
        if not cl: continue
        vec  = state['tfidf'].transform([cl])
        pred = state['model'].predict(vec)[0]
        prob = state['model'].predict_proba(vec)[0]
        results.append({
            'review': rev,
            'label': 'Positif' if pred==1 else 'Negatif',
            'prob_positif': round(float(prob[1])*100,1),
            'prob_negatif': round(float(prob[0])*100,1),
        })

    pos = sum(1 for r in results if r['label']=='Positif')
    return jsonify({
        'success': True, 'results': results,
        'summary': {'total': len(results), 'positif': pos,
                    'negatif': len(results)-pos,
                    'pct_positif': round(pos/len(results)*100,1) if results else 0}
    })

# ══════════════════════════════════════════════════════════════
#  STARTUP
# ══════════════════════════════════════════════════════════════

def init():
    # Cek apakah ada file CSV baru — kalau ada, paksa retrain
    csv_data, csv_filename = load_csv_dataset()
    if csv_data:
        print(f"ℹ️  Dataset CSV ditemukan ({csv_filename}), training ulang...")
        train_model()
        return
    try:
        state['model']   = joblib.load(os.path.join(MODEL_DIR,'model.pkl'))
        state['tfidf']   = joblib.load(os.path.join(MODEL_DIR,'tfidf.pkl'))
        with open(os.path.join(MODEL_DIR,'metrics.json')) as f:
            state['metrics'] = json.load(f)
        state['dataset_source'] = state['metrics'].get('dataset_source', 'Dataset bawaan')
        state['ready'] = True
        print(f"✅ Model dimuat. Accuracy: {state['metrics']['accuracy']}%")
    except Exception:
        print("ℹ️  Model belum ada, training sekarang...")
        train_model()

init()

if __name__ == '__main__':
    print('='*50)
    print('  🛒 SentiShop AI')
    print('  🌐 http://127.0.0.1:5000')
    print('='*50)
    app.run(debug=True, host='0.0.0.0', port=5000)
