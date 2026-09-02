# Synthetic HR Policy Dataset

Dataset ini berisi dokumen kebijakan HRD sintetis berbahasa Indonesia untuk
pengembangan dan evaluasi **HR Policy RAG Assistant**.

## Daftar Dokumen

| Document ID | Dokumen | Topik Utama |
|---|---|---|
| HR-POL-001 | Kebijakan Cuti dan Izin Karyawan | Cuti tahunan, sakit, izin penting, izin darurat |
| HR-POL-002 | Kebijakan Jam Kerja dan Kehadiran | Jam kerja, keterlambatan, remote work, lembur |
| HR-POL-003 | Kebijakan Kode Etik dan Disiplin | Etika, kerahasiaan, pelaporan, tindakan disiplin |

## Karakteristik

- Bahasa: Indonesia.
- Format sumber: Markdown.
- Jumlah dokumen: 3.
- Data dibuat khusus untuk demonstrasi dan pengujian sistem RAG.
- Setiap dokumen memiliki metadata, heading, tabel, dan aturan bernomor.
- Informasi di dalam dataset tidak mewakili perusahaan atau kebijakan nyata.

## Penggunaan

Dataset dapat digunakan untuk:

1. Pengujian document loading dan text preprocessing.
2. Eksperimen strategi chunking.
3. Semantic search dan retrieval.
4. Evaluasi jawaban berbasis konteks.
5. Pengujian kutipan dokumen dan bagian sumber.

## Batasan

Dataset ini tidak boleh digunakan sebagai sumber kebijakan ketenagakerjaan
nyata atau nasihat hukum. Seluruh nama, alamat email, angka, dan aturan di
dalam dokumen bersifat fiktif.

## Keamanan Data

Dokumen internal atau rahasia perusahaan harus ditempatkan di `data/raw/`.
Folder tersebut diabaikan oleh Git dan tidak boleh diunggah ke repository
publik.