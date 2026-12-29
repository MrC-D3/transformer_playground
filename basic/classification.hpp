#pragma once

#include "transformer.hpp"

inline std::vector<double> meanRows(const Matrix& matrix) {
    std::vector<double> result(matrix[0].size(), 0.0);
    for (const std::vector<double>& row : matrix) {
        for (std::size_t column = 0; column < row.size(); ++column) {
            result[column] += row[column];
        }
    }
    for (double& value : result) {
        value /= static_cast<double>(matrix.size());
    }
    return result;
}

inline std::vector<double> softmax(const std::vector<double>& logits) {
    std::vector<double> probabilities = logits;
    double maximum = *std::max_element(probabilities.begin(), probabilities.end());
    double sum = 0.0;
    for (double& value : probabilities) {
        value = std::exp(value - maximum);
        sum += value;
    }
    for (double& value : probabilities) {
        value /= sum;
    }
    return probabilities;
}

class LinearClassifier {
public:
    LinearClassifier(std::size_t inputSize, std::size_t numberOfClasses)
        : generator_(43),
          weights_(makeWeights(inputSize, numberOfClasses, generator_)),
          biases_(numberOfClasses, 0.0) {}

    Matrix train(const Matrix& encoded,
                 std::size_t target,
                 double learningRate,
                 double& loss) {
        std::vector<double> features = meanRows(encoded);
        std::vector<double> logits = predictLogits(features);
        std::vector<double> probabilities = softmax(logits);
        loss = -std::log(std::max(probabilities[target], 1e-12));
        std::vector<double> gradientFeatures(features.size(), 0.0);

        for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
            double gradient = probabilities[classIndex];
            if (classIndex == target) {
                gradient -= 1.0;
            }
            for (std::size_t feature = 0; feature < features.size(); ++feature) {
                gradientFeatures[feature] += weights_[feature][classIndex] * gradient;
                weights_[feature][classIndex] -= learningRate * features[feature] * gradient;
            }
            biases_[classIndex] -= learningRate * gradient;
        }

        Matrix gradientEncoded(encoded.size(), std::vector<double>(features.size(), 0.0));
        for (std::vector<double>& row : gradientEncoded) {
            for (std::size_t feature = 0; feature < features.size(); ++feature) {
                row[feature] = gradientFeatures[feature] /
                               static_cast<double>(encoded.size());
            }
        }
        return gradientEncoded;
    }

    double crossEntropyLoss(const Matrix& encoded, std::size_t target) const {
        std::vector<double> probabilities = softmax(predictLogits(meanRows(encoded)));
        return -std::log(std::max(probabilities[target], 1e-12));
    }

    std::size_t predict(const Matrix& encoded) const {
        std::vector<double> logits = predictLogits(meanRows(encoded));
        return static_cast<std::size_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    bool save(std::ostream& output) const {
        output << "CLASSIFIER\n";
        writeMatrix(output, weights_);
        writeVector(output, biases_);
        return output.good();
    }

    bool load(std::istream& input) {
        std::string section;
        Matrix loadedWeights;
        std::vector<double> loadedBiases;
        if (!(input >> section) || section != "CLASSIFIER" ||
            !readMatrix(input, loadedWeights) || !readVector(input, loadedBiases)) {
            return false;
        }
        if (!hasShape(loadedWeights, weights_.size(), biases_.size()) ||
            loadedBiases.size() != biases_.size()) {
            return false;
        }

        weights_ = loadedWeights;
        biases_ = loadedBiases;
        return true;
    }

private:
    std::vector<double> predictLogits(const std::vector<double>& features) const {
        std::vector<double> logits(biases_.size(), 0.0);
        for (std::size_t feature = 0; feature < features.size(); ++feature) {
            for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
                logits[classIndex] += features[feature] * weights_[feature][classIndex];
            }
        }
        for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
            logits[classIndex] += biases_[classIndex];
        }
        return logits;
    }

    std::mt19937 generator_;
    Matrix weights_;
    std::vector<double> biases_;
};
