// Ön işleme katmanı testleri - ORB-SLAM3 gerektirmez, yalnızca OpenCV.
#include <cstdlib>
#include <iostream>
#include <opencv2/features2d.hpp>
#include "preprocessing.hpp"

using namespace sahin_gozu;

static int failures = 0;
#define CHECK(cond) \
    do { if (!(cond)) { std::cerr << "BASARISIZ (" << __LINE__ << "): " #cond "\n"; ++failures; } } while (0)

// Köşesi bol, yüksek kontrastlı gri doku (kara yüzeyi)
static cv::Mat landTexture(int rows, int cols) {
    cv::Mat small(rows / 12, cols / 12, CV_8U), img;
    cv::randu(small, 10, 246);
    cv::resize(small, img, cv::Size(cols, rows), 0, 0, cv::INTER_NEAREST);
    return img;
}

// Mavi zemin üzerinde parlaklık gürültüsü (dalgalı deniz)
static cv::Mat seaTexture(int rows, int cols) {
    cv::Mat noise(rows, cols, CV_16S), base(rows, cols, CV_16SC3, cv::Scalar(130, 85, 30)), out;
    cv::randn(noise, 0, 18);
    cv::Mat n3;
    cv::merge(std::vector<cv::Mat>(3, noise), n3);
    cv::Mat(base + n3).convertTo(out, CV_8U);
    return out;
}

static int orbCount(const cv::Mat& gray, const cv::Mat& mask) {
    std::vector<cv::KeyPoint> kp;
    cv::ORB::create(5000)->detect(gray, kp);
    int n = 0;
    for (const auto& k : kp) n += mask.at<uchar>(k.pt) > 0;
    return n;
}

int main() {
    cv::theRNG().state = 42;
    AdaptivePreprocessor pre;

    // Kontrastı iyi kare: ham haliyle geçmeli
    const cv::Mat landGray = landTexture(720, 1280);
    auto r = pre.process(landGray);
    CHECK(!r.quality.lowContrast && !r.claheApplied);
    CHECK(cv::norm(r.gray, landGray, cv::NORM_INF) == 0);

    // Düşük kontrastlı kare: CLAHE devreye girmeli, kontrast artmalı, skor düşük olmalı
    cv::Mat dull;
    landGray.convertTo(dull, CV_8U, 0.15, 70);
    auto d = pre.process(dull);
    CHECK(d.claheApplied);
    CHECK(d.quality.score < r.quality.score);
    CHECK(analyzeFrame(d.gray).stddev > d.quality.stddev);

    // Bulanık kare: Laplacian varyansı ve skor düşmeli
    cv::Mat blurred;
    cv::GaussianBlur(landGray, blurred, cv::Size(31, 31), 0);
    CHECK(analyzeFrame(blurred).laplacianVar < analyzeFrame(landGray).laplacianVar);

    // Yarısı deniz: maske suyu bulmalı, karaya taşmamalı, suda ORB noktası kalmamalı
    cv::Mat coast;
    cv::cvtColor(landGray, coast, cv::COLOR_GRAY2BGR);
    seaTexture(720, 640).copyTo(coast(cv::Rect(640, 0, 640, 720)));
    auto c = pre.process(coast);
    CHECK(!c.seaMask.empty());
    CHECK(c.seaRatio > 0.42 && c.seaRatio < 0.53);
    cv::Mat raw, inner = cv::Mat::zeros(c.gray.size(), CV_8U);
    cv::cvtColor(coast, raw, cv::COLOR_BGR2GRAY);
    inner(cv::Rect(700, 0, 580, 720)).setTo(255);
    const int before = orbCount(raw, inner), after = orbCount(c.gray, inner);
    std::cout << "Denizdeki ORB noktasi: " << before << " -> " << after << "\n";
    CHECK(before > 100 && after == 0);
    // Kara pikselleri maskelemeden etkilenmemeli
    cv::Mat diff;
    cv::absdiff(c.gray, raw, diff);
    CHECK(!c.claheApplied);
    CHECK(cv::countNonZero(diff & ~c.seaMask) == 0);

    // Gri/termal kare: deniz maskesi üretilmemeli
    CHECK(pre.process(raw).seaMask.empty());

    std::cout << (failures ? "BASARISIZ\n" : "Tum testler gecti\n");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
