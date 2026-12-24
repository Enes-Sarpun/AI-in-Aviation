// Dinamik Çerçeve Kalite Analizi (ÖTR 4.2)
// Her kare SLAM'e verilmeden önce üç metrikle değerlendirilir:
//   ortalama yoğunluk (pozlama), standart sapma (kontrast), Laplacian varyansı (netlik)
#pragma once

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace sahin_gozu {

struct QualityParams {
    int    analysisWidth   = 640;    // metrikler bu genişlikte hesaplanır (çözünürlükten bağımsızlık)
    double lowContrastStd  = 35.0;   // standart sapma bunun altındaysa kare düşük kontrastlıdır
    double goodStd         = 55.0;   // skor için tam puan kontrastı
    double goodSharpness   = 300.0;  // skor için tam puan Laplacian varyansı
};

struct FrameQuality {
    double mean = 0, stddev = 0, laplacianVar = 0;
    double score = 0;                // 0 (kötü) - 1 (iyi)
    bool   lowContrast = false;
};

inline FrameQuality analyzeFrame(const cv::Mat& gray, const QualityParams& p = QualityParams()) {
    CV_Assert(gray.type() == CV_8UC1);
    cv::Mat img = gray;
    if (gray.cols > p.analysisWidth) {
        const double s = static_cast<double>(p.analysisWidth) / gray.cols;
        cv::resize(gray, img, cv::Size(), s, s, cv::INTER_AREA);
    }

    FrameQuality q;
    cv::Scalar mean, stddev;
    cv::meanStdDev(img, mean, stddev);
    q.mean = mean[0];
    q.stddev = stddev[0];

    cv::Mat lap;
    cv::Laplacian(img, lap, CV_16S);
    cv::meanStdDev(lap, mean, stddev);
    q.laplacianVar = stddev[0] * stddev[0];

    const double exposure  = 1.0 - std::abs(q.mean - 127.5) / 127.5;
    const double contrast  = std::min(1.0, q.stddev / p.goodStd);
    const double sharpness = std::min(1.0, q.laplacianVar / p.goodSharpness);
    q.score = 0.25 * exposure + 0.50 * contrast + 0.25 * sharpness;
    q.lowContrast = q.stddev < p.lowContrastStd;
    return q;
}

}  // namespace sahin_gozu
