"""
=============================================================
  GAUSSIAN NAIVE BAYES - PREDIKSI TINGKAT PEMAHAMAN SISWA
  SMP SWASTA TENERA KEBUN SAL
  Dibuat sebagai alat bantu perhitungan penelitian
=============================================================
Cara menjalankan:
  python naive_bayes_tenera.py

Fitur:
  1. Lihat statistik data (mean & std dev per fitur)
  2. Lihat prior probability
  3. Prediksi manual 1 siswa (step by step)
  4. Prediksi semua siswa & tampilkan hasil
  5. Tampilkan confusion matrix & evaluasi model
  6. Keluar
=============================================================
"""

import math

# ============================================================
# DATA SISWA SMP SWASTA TENERA (Nama, Kelas, Kehadiran, Nilai[10 mapel], Avg, Status)
# Mapel: PPKN, BI, MTK, IPA, IPS, AGAMA, TIK, B.ING, PRAKARYA, PJOK
# ============================================================
MAPEL = ["PPKN", "BI", "MTK", "IPA", "IPS", "AGAMA", "TIK", "B.ING", "PRAKARYA", "PJOK"]

DATA = [
    ("Abdillah Iqbal Sinurat",       "VII",  80, [63,80,63,80,80,80,80,70,77,80], 73.2,  "tidak paham"),
    ("Ade Mulya Akbar",              "VII",  80, [68,80,68,80,77,77,80,80,63,80], 74.6,  "tidak paham"),
    ("Adinda Ardilabina Br.Munthe",  "VII",  85, [78,85,78,85,78,79,85,80,68,85], 80.8,  "paham"),
    ("Aisyah Ramadhani",             "VII",  79, [55,79,55,79,76,76,79,85,78,79], 68.8,  "tidak paham"),
    ("Aldo Saputra Habeahan",        "VII",  80, [62,80,62,80,79,70,80,79,55,80], 72.6,  "tidak paham"),
    ("Alycia Anggraini",             "VII",  80, [74,80,84,80,77,77,80,80,62,80], 79.0,  "paham"),
    ("Amira Grecia",                 "VII",  79, [80,79,60,79,79,79,79,80,64,79], 75.4,  "paham"),
    ("Anastasia Hutabarat",          "VII",  76, [57,76,57,76,76,78,76,79,60,76], 68.4,  "tidak paham"),
    ("Anggun Ayu Lestari",           "VII",  75, [56,75,56,75,70,75,75,76,57,75], 66.4,  "tidak paham"),
    ("Arfan Simanjuntak",            "VII",  79, [78,79,80,79,77,78,79,75,56,79], 78.6,  "paham"),
    ("Arief Ripa'i",                 "VII",  80, [69,80,69,80,79,70,80,79,58,80], 75.4,  "paham"),
    ("Azam Danu Atmadja",            "VII",  78, [65,78,65,78,78,78,78,80,69,78], 72.8,  "tidak paham"),
    ("Bayu Sahputra",                "VII",  75, [59,75,59,75,75,80,66,78,65,77], 68.6,  "tidak paham"),
    ("Bosta Tridja Saputra KS",      "VII",  75, [66,75,66,75,78,79,80,75,79,79], 72.0,  "tidak paham"),
    ("Chelsea Uli Br.Simatupang",    "VII",  76, [70,76,70,76,70,76,82,75,66,76], 72.4,  "tidak paham"),
    ("Chika Dwi Amanda",             "VII",  81, [81,81,81,81,78,75,77,76,70,70], 80.4,  "paham"),
    ("Christin Paulina Br.Damanik",  "VII",  77, [67,77,67,77,80,80,92,81,81,77], 73.6,  "tidak paham"),
    ("Citra Dwi Nanta Sari Br.Bako", "VII",  79, [65,79,65,79,79,80,76,77,67,79], 73.4,  "tidak paham"),
    ("David Aditia Ginting",         "VII",  82, [85,82,85,82,76,77,60,79,65,78], 82.0,  "paham"),
    ("Davin Septriansyah PA",        "VII",  29, [0, 29,0, 29,75,82,75,70,66,75], 26.6,  "tidak paham"),
    ("Desta Lenta Br.Nainggolan",    "VII",  76, [80,76,78,76,79,73,78,77,80,78], 77.8,  "paham"),
    ("Dimas Maulana",                "VII",  74, [79,74,59,74,80,84,79,79,82,70], 73.2,  "tidak paham"),
    ("Dito Herman S.Bintang",        "VII",  67, [58,67,58,67,78,76,85,78,77,78], 65.6,  "tidak paham"),
    ("Erwin Martua Nainggolan",      "VII",  80, [76,80,76,80,75,77,69,75,92,80], 77.4,  "paham"),
    ("Fahri Cristian Bako",          "VII",  79, [79,79,79,79,75,82,77,78,76,79], 78.2,  "paham"),
    ("Fajar Ilhman Cibro",           "VII",  80, [79,80,79,80,76,76,63,70,60,76], 78.8,  "paham"),
    ("Farel Wau",                    "VII",  78, [67,78,67,78,81,77,65,78,75,75], 74.2,  "tidak paham"),
    ("Farid Hafidzi",                "VII",  77, [77,77,77,77,77,70,80,80,78,70], 77.0,  "paham"),
    ("Fikri Hafiz Azhar",            "VIII", 82, [79,82,79,82,79,77,78,79,79,77], 80.2,  "paham"),
    ("Florensyah Rohmalani Br.Damanik","VIII",81,[90,81,90,81,82,90,77,86,85,79],84.8,  "paham"),
    ("Gabriel Cornelius Pasaribu",   "VIII", 75, [68,75,68,75,29,80,69,75,69,78], 63.0,  "tidak paham"),
    ("Gabryel Elfredo Butar Butar",  "VIII", 20, [0, 20,0, 20,66,78,76,79,77,75], 21.2,  "tidak paham"),
    ("Goklas Edy Sayhputra",         "VIII", 73, [66,73,66,73,80,79,75,80,63,78], 71.6,  "tidak paham"),
    ("Grasscyta Br.Silalahi",        "VIII", 83, [80,83,80,83,82,77,90,78,65,70], 81.6,  "paham"),
    ("Hardiana Br.Sembiring",        "VIII", 80, [82,80,82,80,77,80,77,75,80,78], 80.2,  "paham"),
    ("Henni Margareth Br.Simbolon",  "VIII", 78, [77,78,77,78,92,81,78,75,78,80], 80.4,  "paham"),
    ("Ikhsan Chalik",                "VIII", 86, [92,86,92,86,86,78,90,86,77,89], 88.4,  "paham"),
    ("Jhonson Tongam Sirait",        "VIII", 77, [76,77,76,77,60,76,89,81,69,76], 73.2,  "tidak paham"),
    ("Joel Natalius Sihombing",      "VIII", 69, [60,69,60,69,75,77,80,77,76,75], 66.6,  "tidak paham"),
    ("Kelara Cintia Bela",           "VIII", 80, [75,80,75,80,78,78,69,77,75,79], 77.6,  "paham"),
    ("Kelvin Sitompul",              "VIII", 80, [78,80,78,80,79,75,66,82,90,80], 79.0,  "paham"),
    ("Kevin Aditya Pratama",         "VIII", 77, [79,77,79,77,85,86,64,76,77,78], 79.4,  "paham"),
    ("Keysia Enjelita Br.Padang",    "VIII", 82, [85,82,85,82,69,82,78,77,78,75], 80.6,  "paham"),
    ("Kurnia Pratama Ginting",       "VIII", 73, [69,73,69,73,77,20,68,70,77,75], 72.2,  "tidak paham"),
    ("Lasria Meliana Sihombing",     "VIII", 84, [77,84,77,84,63,77,86,77,89,76], 77.0,  "paham"),
    ("Lutffi Ardiansyah",            "VIII", 76, [63,76,63,76,65,78,83,70,80,81], 68.6,  "tidak paham"),
    ("Marsya Tessalonika Br.Sirait", "VIII", 77, [65,77,65,77,80,76,60,80,69,77], 72.8,  "tidak paham"),
    ("Masrah Arliza",                "VIII", 82, [80,82,80,82,78,60,75,78,66,80], 80.4,  "paham"),
    ("Mhd.Zidan Permana Putra",      "VIII", 76, [78,76,78,76,77,77,77,79,64,80], 77.0,  "paham"),
    ("M.Fajariansyah",               "VIII", 77, [77,77,77,77,69,78,72,77,78,77], 75.4,  "paham"),
    ("M.Al Fathir",                  "VIII", 70, [69,70,69,70,76,79,59,80,68,82], 70.8,  "tidak paham"),
    ("M.Ferdiansyah",                "IX",   77, [76,77,76,77,75,80,60,81,86,73], 76.2,  "paham"),
    ("M.hafizz Hardiansyah",         "IX",   70, [75,70,75,70,90,77,76,78,83,84], 76.0,  "paham"),
    ("M.Haikal Tazani",              "IX",   80, [90,80,90,80,83,78,76,76,90,76], 84.6,  "paham"),
    ("M.Qori",                       "IX",   78, [77,78,77,78,66,76,79,77,75,77], 75.2,  "paham"),
    ("M.Rizki Prasetia",             "IX",   79, [78,79,78,79,80,79,69,78,77,82], 78.8,  "paham"),
    ("Nikita Amelia Putri",          "IX",   77, [77,77,77,77,82,77,77,75,72,76], 78.0,  "paham"),
    ("Ninta Sri Malam Br.Brutu",     "IX",   80, [89,80,89,80,77,79,75,86,59,77], 83.0,  "paham"),
    ("Nora Febryanti Br.Harahap",    "IX",   81, [80,81,80,81,92,76,77,82,80,70], 82.8,  "paham"),
    ("Novi Silfani Sembiring",       "IX",   78, [69,78,69,78,76,70,75,20,76,77], 74.0,  "tidak paham"),
    ("Nuggi Raka Pamungkas",         "IX",   76, [66,76,66,76,60,77,75,77,76,70], 68.8,  "tidak paham"),
    ("Nugi Pranta Sembiring",        "IX",   77, [64,77,64,77,75,79,72,78,79,80], 71.4,  "tidak paham"),
    ("Rafael Abihud Wau",            "IX",   78, [78,78,78,78,78,78,89,76,69,78], 78.0,  "paham"),
    ("Rahmat Widodo Syahputra",      "IX",   75, [68,75,68,75,79,75,80,60,77,79], 73.0,  "tidak paham"),
    ("Rahmadhania Indra Kasih",      "IX",   86, [86,86,86,86,85,78,69,77,75,77], 85.8,  "paham"),
    ("Realitas Nainggolan",          "IX",   82, [83,82,83,82,69,70,66,78,77,80], 79.8,  "paham"),
    ("Rejeki Sipahutar",             "IX",   20, [64,20,50,20,77,60,64,79,75,81], 46.2,  "tidak paham"),
    ("Rendi Reynanda",               "IX",   77, [75,77,75,77,63,78,78,80,75,78], 73.4,  "tidak paham"),
    ("Reski Alfian Imanuel Manalu",  "IX",   78, [77,78,77,78,65,79,68,77,72,76], 75.0,  "paham"),
    ("Reva Rahayu Br.Duha",         "IX",   76, [72,76,72,76,80,77,86,78,77,77], 75.2,  "paham"),
    ("Risky Oktafia Br.Butar Butar", "IX",   60, [59,60,59,60,78,80,83,76,82,78], 63.2,  "tidak paham"),
    ("Riski Kurniawan",              "IX",   77, [60,77,60,77,77,81,90,79,76,75], 70.2,  "tidak paham"),
    ("Rizky Aldo Manalu",            "IX",   78, [76,78,76,78,69,78,60,77,77,86], 75.4,  "paham"),
    ("Romeo Gilang Ramadhan Sitepu", "IX",   79, [76,79,76,79,76,76,76,79,70,82], 77.2,  "paham"),
    ("Romi Alfaro P.Tumanggor",      "IX",   80, [79,80,79,80,75,77,76,76,77,20], 78.6,  "paham"),
    ("Sabda Efrades Br.Simbolon",    "IX",   77, [69,77,69,77,90,78,79,70,70,77], 76.4,  "paham"),
    ("Sabila Kayla Putri",           "IX",   78, [77,78,77,78,77,75,69,77,80,78], 77.4,  "paham"),
    ("Samuel Joe Bastiar Aritonang", "IX",   76, [75,76,75,76,78,86,77,79,78,76], 76.0,  "paham"),
    ("Silvya Anggraini",             "IX",   79, [77,79,77,79,79,82,75,78,79,80], 78.2,  "paham"),
    ("Susi Susanti",                 "IX",   77, [75,77,75,77,80,20,77,75,77,77], 76.8,  "paham"),
    ("Syahputra Prayuga",            "IX",   79, [75,79,75,79,77,77,75,78,80,78], 77.0,  "paham"),
    ("Syobri'ul Maliek Syafi'i",     "IX",   76, [72,76,72,76,78,78,75,70,81,79], 74.8,  "tidak paham"),
    ("T alfa Raihan Azzaki",         "IX",   70, [65,70,65,70,76,76,72,89,78,80], 69.2,  "tidak paham"),
    ("Tia Hasianna Situmorang",      "IX",   77, [67,77,67,77,79,60,65,80,76,77], 73.4,  "tidak paham"),
    ("Ulan Aprilia Sihombing",       "IX",   79, [76,79,76,79,77,77,67,69,77,78], 77.4,  "paham"),
    ("Vicky Rafka Fadillah",         "IX",   78, [72,78,72,78,79,78,76,66,78,76], 75.8,  "paham"),
    ("Wardilo Arko Tumanggor",       "IX",   75, [73,75,73,75,76,79,72,64,75,79], 74.4,  "tidak paham"),
    ("Winata Husni Ranja",           "IX",   78, [70,78,70,78,70,70,73,78,86,77], 73.2,  "tidak paham"),
    ("Zeyden Alvaro Tarigan",        "IX",   70, [76,70,76,70,77,76,70,68,82,79], 73.8,  "tidak paham"),
    ("Zhaira Anggraini",             "IX",   78, [73,78,73,78,79,77,76,86,70,76], 76.2,  "paham"),
]

# ============================================================
# FUNGSI MATEMATIKA
# ============================================================

def hitung_mean(values):
    return sum(values) / len(values)

def hitung_std(values):
    m = hitung_mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))

def gaussian_pdf(x, mean, std):
    """Hitung P(x | kelas) menggunakan distribusi Gaussian"""
    std = max(std, 0.0001)  # hindari pembagian dengan nol
    koefisien = 1 / (std * math.sqrt(2 * math.pi))
    eksponen  = math.exp(-((x - mean) ** 2) / (2 * std ** 2))
    return koefisien * eksponen

# ============================================================
# FUNGSI PERSIAPAN MODEL
# ============================================================

def siapkan_model():
    paham = [s for s in DATA if s[5] == "paham"]
    tidak = [s for s in DATA if s[5] == "tidak paham"]

    total = len(DATA)
    P_paham = len(paham) / total
    P_tidak = len(tidak) / total

    # Mean & std per fitur per kelas (10 mapel + kehadiran)
    stats_paham = []
    stats_tidak = []

    for i in range(10):  # 10 mapel
        vals_p = [s[3][i] for s in paham]
        vals_t = [s[3][i] for s in tidak]
        stats_paham.append((hitung_mean(vals_p), hitung_std(vals_p)))
        stats_tidak.append((hitung_mean(vals_t), hitung_std(vals_t)))

    # Kehadiran (indeks ke-10)
    keh_p = [s[2] for s in paham]
    keh_t = [s[2] for s in tidak]
    stats_paham.append((hitung_mean(keh_p), hitung_std(keh_p)))
    stats_tidak.append((hitung_mean(keh_t), hitung_std(keh_t)))

    return P_paham, P_tidak, stats_paham, stats_tidak, paham, tidak

def prediksi_satu(nilai_10, kehadiran, P_paham, P_tidak, stats_paham, stats_tidak):
    """Kembalikan (prediksi, log_post_paham, log_post_tidak)"""
    log_p = math.log(P_paham)
    log_t = math.log(P_tidak)

    fitur = nilai_10 + [kehadiran]
    for i, x in enumerate(fitur):
        mu_p, sig_p = stats_paham[i]
        mu_t, sig_t = stats_tidak[i]
        g_p = gaussian_pdf(x, mu_p, sig_p)
        g_t = gaussian_pdf(x, mu_t, sig_t)
        log_p += math.log(max(g_p, 1e-300))
        log_t += math.log(max(g_t, 1e-300))

    prediksi = "paham" if log_p > log_t else "tidak paham"
    return prediksi, log_p, log_t

# ============================================================
# MENU 1: STATISTIK DATA
# ============================================================

def tampilkan_statistik(P_paham, P_tidak, stats_paham, stats_tidak, paham, tidak):
    print("\n" + "="*65)
    print("  STATISTIK DATA & PARAMETER GAUSSIAN NAIVE BAYES")
    print("="*65)
    print(f"  Total siswa   : {len(DATA)}")
    print(f"  Paham         : {len(paham)} siswa ({len(paham)/len(DATA)*100:.1f}%)")
    print(f"  Tidak Paham   : {len(tidak)} siswa ({len(tidak)/len(DATA)*100:.1f}%)")
    print(f"\n  P(Paham)      = {len(paham)}/{len(DATA)} = {P_paham:.4f}")
    print(f"  P(Tidak Paham)= {len(tidak)}/{len(DATA)} = {P_tidak:.4f}")

    nama_fitur = MAPEL + ["Kehadiran"]
    print(f"\n  {'Fitur':<12} {'μ Paham':>10} {'σ Paham':>10} {'μ Tdk Phm':>12} {'σ Tdk Phm':>12}")
    print("  " + "-"*60)
    for i, nama in enumerate(nama_fitur):
        mu_p, sig_p = stats_paham[i]
        mu_t, sig_t = stats_tidak[i]
        print(f"  {nama:<12} {mu_p:>10.4f} {sig_p:>10.4f} {mu_t:>12.4f} {sig_t:>12.4f}")
    print()

# ============================================================
# MENU 2: PREDIKSI MANUAL STEP BY STEP
# ============================================================

def prediksi_manual(P_paham, P_tidak, stats_paham, stats_tidak):
    print("\n" + "="*65)
    print("  PREDIKSI MANUAL STEP BY STEP")
    print("="*65)
    print("  Masukkan data siswa yang ingin diprediksi:\n")

    nama = input("  Nama siswa       : ")
    kehadiran = float(input("  Kehadiran (%)    : "))
    nilai = []
    for m in MAPEL:
        v = float(input(f"  Nilai {m:<10}: "))
        nilai.append(v)

    print("\n" + "-"*65)
    print(f"  PERHITUNGAN GAUSSIAN NAIVE BAYES UNTUK: {nama.upper()}")
    print("-"*65)

    # STEP 1
    print("\n  STEP 1 - Prior Probability")
    print(f"    log P(Paham)       = log({P_paham:.4f}) = {math.log(P_paham):.6f}")
    print(f"    log P(Tidak Paham) = log({P_tidak:.4f}) = {math.log(P_tidak):.6f}")

    # STEP 2
    print("\n  STEP 2 - Gaussian Likelihood per Fitur")
    nama_fitur = MAPEL + ["Kehadiran"]
    fitur_vals = nilai + [kehadiran]

    log_p = math.log(P_paham)
    log_t = math.log(P_tidak)

    print(f"\n  {'No':<4} {'Fitur':<12} {'xi':>6} {'μ Phm':>8} {'σ Phm':>8} {'P(xi|Phm)':>12} {'μ TdkPhm':>10} {'σ TdkPhm':>10} {'P(xi|TdkPhm)':>14}")
    print("  " + "-"*100)

    for i, (nama_f, x) in enumerate(zip(nama_fitur, fitur_vals)):
        mu_p, sig_p = stats_paham[i]
        mu_t, sig_t = stats_tidak[i]
        g_p = gaussian_pdf(x, mu_p, sig_p)
        g_t = gaussian_pdf(x, mu_t, sig_t)
        log_p += math.log(max(g_p, 1e-300))
        log_t += math.log(max(g_t, 1e-300))
        print(f"  {i+1:<4} {nama_f:<12} {x:>6.1f} {mu_p:>8.4f} {sig_p:>8.4f} {g_p:>12.6f} {mu_t:>10.4f} {sig_t:>10.4f} {g_t:>14.6f}")

    # STEP 3
    print(f"\n  STEP 3 - Log Posterior Total")
    print(f"    log P(Paham       | data) = {log_p:.6f}")
    print(f"    log P(Tidak Paham | data) = {log_t:.6f}")

    # STEP 4
    print(f"\n  STEP 4 - Keputusan Klasifikasi")
    if log_p > log_t:
        print(f"    {log_p:.6f} > {log_t:.6f}")
        print(f"    => PREDIKSI: PAHAM")
    else:
        print(f"    {log_t:.6f} > {log_p:.6f}")
        print(f"    => PREDIKSI: TIDAK PAHAM")
    print()

# ============================================================
# MENU 3: PREDIKSI SEMUA SISWA
# ============================================================

def prediksi_semua(P_paham, P_tidak, stats_paham, stats_tidak):
    print("\n" + "="*65)
    print("  HASIL PREDIKSI SELURUH 90 SISWA")
    print("="*65)
    print(f"  {'No':<4} {'Nama':<35} {'Kls':<5} {'Avg':>6} {'Aktual':<13} {'Prediksi':<13} {'Ket'}")
    print("  " + "-"*88)

    benar = 0
    hasil_list = []

    for i, s in enumerate(DATA):
        nama, kelas, kehadiran, nilai, avg, aktual = s
        pred, lp, lt = prediksi_satu(nilai, kehadiran, P_paham, P_tidak, stats_paham, stats_tidak)
        ok = pred == aktual
        if ok:
            benar += 1
        ket = "OK" if ok else "SALAH"
        hasil_list.append((nama, kelas, avg, aktual, pred, ok))
        print(f"  {i+1:<4} {nama:<35} {kelas:<5} {avg:>6.1f} {aktual:<13} {pred:<13} {ket}")

    print()
    print(f"  Total prediksi benar : {benar} dari {len(DATA)} siswa")
    print(f"  Akurasi              : {benar/len(DATA)*100:.2f}%")
    return hasil_list

# ============================================================
# MENU 4: CONFUSION MATRIX & EVALUASI
# ============================================================

def confusion_matrix_evaluasi(hasil_list):
    print("\n" + "="*65)
    print("  CONFUSION MATRIX & EVALUASI MODEL")
    print("="*65)

    TP = sum(1 for h in hasil_list if h[3]=="paham"       and h[4]=="paham")
    TN = sum(1 for h in hasil_list if h[3]=="tidak paham" and h[4]=="tidak paham")
    FP = sum(1 for h in hasil_list if h[3]=="tidak paham" and h[4]=="paham")
    FN = sum(1 for h in hasil_list if h[3]=="paham"       and h[4]=="tidak paham")

    print(f"""
  +---------------------------+------------------+---------------------+
  |                           | Prediksi PAHAM   | Prediksi TDK PAHAM  |
  +---------------------------+------------------+---------------------+
  | Aktual PAHAM              |   TP = {TP:<9}  |   FN = {FN:<12}  |
  | Aktual TIDAK PAHAM        |   FP = {FP:<9}  |   TN = {TN:<12}  |
  +---------------------------+------------------+---------------------+
    """)

    akurasi = (TP + TN) / len(DATA) * 100
    presisi = TP / (TP + FP) * 100 if (TP + FP) > 0 else 0
    recall  = TP / (TP + FN) * 100 if (TP + FN) > 0 else 0
    f1      = 2 * presisi * recall / (presisi + recall) if (presisi + recall) > 0 else 0

    print(f"  Rumus Akurasi  = (TP+TN)/(TP+TN+FP+FN) = ({TP}+{TN})/90")
    print(f"  Akurasi        = {akurasi:.2f}%")
    print(f"\n  Rumus Presisi  = TP/(TP+FP) = {TP}/({TP}+{FP})")
    print(f"  Presisi        = {presisi:.2f}%")
    print(f"\n  Rumus Recall   = TP/(TP+FN) = {TP}/({TP}+{FN})")
    print(f"  Recall         = {recall:.2f}%")
    print(f"\n  Rumus F1-Score = 2 x (Presisi x Recall)/(Presisi+Recall)")
    print(f"  F1-Score       = {f1:.2f}%")
    print()

# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("""
=============================================================
  GAUSSIAN NAIVE BAYES
  Prediksi Tingkat Pemahaman Siswa SMP Swasta Tenera
=============================================================
    """)

    P_paham, P_tidak, stats_paham, stats_tidak, paham, tidak = siapkan_model()
    hasil_list = []

    while True:
        print("  MENU:")
        print("  [1] Lihat statistik data & parameter Gaussian")
        print("  [2] Prediksi manual 1 siswa (step by step)")
        print("  [3] Prediksi semua 90 siswa")
        print("  [4] Tampilkan confusion matrix & evaluasi model")
        print("  [5] Keluar")
        print()
        pilihan = input("  Pilih menu (1-5): ").strip()

        if pilihan == "1":
            tampilkan_statistik(P_paham, P_tidak, stats_paham, stats_tidak, paham, tidak)
        elif pilihan == "2":
            prediksi_manual(P_paham, P_tidak, stats_paham, stats_tidak)
        elif pilihan == "3":
            hasil_list = prediksi_semua(P_paham, P_tidak, stats_paham, stats_tidak)
        elif pilihan == "4":
            if not hasil_list:
                print("\n  [!] Jalankan menu 3 terlebih dahulu untuk menghasilkan prediksi.\n")
            else:
                confusion_matrix_evaluasi(hasil_list)
        elif pilihan == "5":
            print("\n  Program selesai. Terima kasih!\n")
            break
        else:
            print("\n  [!] Pilihan tidak valid, coba lagi.\n")

if __name__ == "__main__":
    main()
