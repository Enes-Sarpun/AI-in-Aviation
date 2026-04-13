# 🦅 Şahin Gözü (Falcon Eye) - Teknofest 2026 Havacılıkta Yapay Zeka

**Takım:** from Duzce import University (Takım ID: 799055)
**Kategori:** Havacılıkta Yapay Zeka (AI in Aviation)

Bu depo, Teknofest 2026 yarışması için geliştirilen "Şahin Gözü" projesinin kaynak kodlarını, model mimarilerini ve dokümantasyonunu içermektedir. Projemiz, otonom hava araçları için zorlu hava ve zemin koşullarında yüksek hassasiyetli nesne tespiti, pozisyon kestirimi ve hedef sınıflandırması yapmayı amaçlamaktadır.

## 🧠 Kullanılan Teknolojiler ve Görevler

* **Görev 1 (Nesne Tespiti & Takip):** YOLO entegrasyonu ile desteklenen BotSORT + RAFT optik akış algoritması ve IoU + PatchCore tabanlı iki katmanlı yaklaşım.
* **Görev 2 (Konum/Pozisyon Kestirimi):** Takımımız tarafından geliştirilen **Özellik Artırıcı (Feature Enhancement)** katmanı ile güçlendirilmiş ORB-SLAM algoritması. (Deniz ve homojen yüzeylerdeki veri kaybını önlemek üzere optimize edilmiştir).
* **Görev 3 (Sınıflandırma):** Hedef tespiti ve yapısal analiz için özelleştirilmiş CNN mimarisi.

## 📂 Depo Yapısı

| Klasör | Açıklama |
|---|---|
| `/src` | Projenin ana kaynak kodları (YOLO, SLAM, ve entegrasyon betikleri). |
| `/models` | Yapay zeka model mimarileri ve konfigürasyon dosyaları (Ağırlıklar dış bağlantıdadır). |
| `/data` | Veri işleme betikleri ve etiketleme (annotation) şablonları. |
| `/docs` | Ön Tasarım Raporu (ÖTR) ve sistem mimarisi dokümantasyonları. |

---
*Düzce Üniversitesi Bilgisayar ve Elektrik-Elektronik Mühendisliği öğrencileri tarafından geliştirilmiştir.*
