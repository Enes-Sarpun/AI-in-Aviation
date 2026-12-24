// Deniz yüzeyi segmentasyonu (ÖTR 6.2)
// Dalga ve parıltılar kareden kareye yer değiştirdiği için ORB'ye geçersiz nokta verir.
// Su bölgesi bulunup düzleştirilir; FAST köşe bulamaz ve SLAM yalnızca kara/kıyı
// dokusundaki noktaları kullanır. ORB-SLAM3 kaynağında değişiklik gerekmez.
//
// Sınır: karar renge dayanır. Gri/termal karede maske üretilmez (boş döner).
#pragma once

#include <opencv2/imgproc.hpp>

namespace sahin_gozu {

struct SeaParams {
    int    workWidth     = 320;      // segmentasyon bu genişlikte yapılır
    int    hueMin        = 80;       // OpenCV H (0-180): camgöbeği
    int    hueMax        = 130;      // lacivert
    int    satMin        = 50;
    double maxTexture    = 12.0;     // yerel standart sapma üst sınırı (düşük doku)
    double minAreaRatio  = 0.05;     // karenin bu oranından küçük bölgeler su sayılmaz
};

// Dönüş: girdi boyutunda CV_8UC1 maske (255 = su). Su yoksa boş Mat.
inline cv::Mat segmentSea(const cv::Mat& bgr, const SeaParams& p = SeaParams()) {
    if (bgr.channels() != 3) return cv::Mat();

    cv::Mat img;
    const double s = std::min(1.0, static_cast<double>(p.workWidth) / bgr.cols);
    cv::resize(bgr, img, cv::Size(), s, s, cv::INTER_AREA);
    cv::GaussianBlur(img, img, cv::Size(5, 5), 0);

    cv::Mat hsv, color;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(p.hueMin, p.satMin, 20), cv::Scalar(p.hueMax, 255, 255), color);

    // Yerel standart sapma: sqrt(E[x^2] - E[x]^2)
    cv::Mat gray, mean, sqMean;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_32F);
    cv::blur(gray, mean, cv::Size(9, 9));
    cv::blur(gray.mul(gray), sqMean, cv::Size(9, 9));
    cv::Mat smooth = (sqMean - mean.mul(mean)) < p.maxTexture * p.maxTexture;

    cv::Mat mask = color & smooth;
    const cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, k);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, k);

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
    cv::Mat sea = cv::Mat::zeros(mask.size(), CV_8U);
    for (int i = 1; i < n; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= p.minAreaRatio * mask.total())
            sea.setTo(255, labels == i);
    if (cv::countNonZero(sea) == 0) return cv::Mat();

    cv::resize(sea, sea, bgr.size(), 0, 0, cv::INTER_LINEAR);
    return sea > 127;
}

// Su bölgesini kendi ortalama tonuna düzleştirir. Geçiş suyun içinde yumuşatılır:
// kıyı çizgisi ve kara pikselleri değişmez, maske kenarı sahte köşe üretmez.
inline cv::Mat flattenSea(const cv::Mat& gray, const cv::Mat& seaMask) {
    CV_Assert(gray.type() == CV_8UC1);
    if (seaMask.empty()) return gray;

    cv::Mat padded, dist;
    cv::copyMakeBorder(seaMask, padded, 1, 1, 1, 1, cv::BORDER_REPLICATE);
    cv::distanceTransform(padded, dist, cv::DIST_L2, 3);
    dist = dist(cv::Rect(1, 1, gray.cols, gray.rows));
    cv::Mat alpha = cv::min(dist / 12.0, 1.0);        // kıyıdan 12 px içeride tam düz

    cv::Mat g, out;
    gray.convertTo(g, CV_32F);
    const double tone = cv::mean(gray, seaMask)[0];
    cv::Mat(g + alpha.mul(tone - g)).convertTo(out, CV_8U);
    return out;
}

}  // namespace sahin_gozu
