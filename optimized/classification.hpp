#pragma once

#include "transformer.hpp"

struct ClassifierCache {
    std::vector<Scalar> features, logits, probabilities, gradientFeatures;
};

class LinearClassifier {
public:
    LinearClassifier(std::size_t inputSize, std::size_t numberOfClasses)
        : biases_(numberOfClasses, Scalar(0)) {
        std::mt19937 generator(43);
        weights_ = makeWeights(inputSize, numberOfClasses, generator);
        velocityWeights_.resize(inputSize, numberOfClasses);
        velocityBiases_.assign(numberOfClasses, Scalar(0));
    }

    void train(const Matrix& encoded, std::size_t target, Scalar learningRate,
               double& loss, ClassifierCache& cache, Matrix& gradientEncoded,
               Scalar momentumCoefficient = Scalar(0)) {
        loss = crossEntropyLoss(encoded, target, cache);
        cache.gradientFeatures.assign(weights_.rows(), Scalar(0));
        for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
            const Scalar gradient = cache.probabilities[classIndex] - Scalar(classIndex == target);
            for (std::size_t feature = 0; feature < weights_.rows(); ++feature) {
                cache.gradientFeatures[feature] += weights_[feature][classIndex] * gradient;
                const Scalar gradientWeight = cache.features[feature] * gradient;
                velocityWeights_[feature][classIndex] = momentumCoefficient
                    * velocityWeights_[feature][classIndex]
                    + (Scalar(1) - momentumCoefficient) * gradientWeight;
                weights_[feature][classIndex] -= learningRate * velocityWeights_[feature][classIndex];
            }
            velocityBiases_[classIndex] = momentumCoefficient * velocityBiases_[classIndex]
                + (Scalar(1) - momentumCoefficient) * gradient;
            biases_[classIndex] -= learningRate * velocityBiases_[classIndex];
        }
        gradientEncoded.resize(encoded.rows(), encoded.cols());
        const Scalar inverseLength = Scalar(1) / static_cast<Scalar>(encoded.rows());
        for (std::size_t row = 0; row < encoded.rows(); ++row) {
            for (std::size_t feature = 0; feature < encoded.cols(); ++feature) {
                gradientEncoded[row][feature] = cache.gradientFeatures[feature] * inverseLength;
            }
        }
    }

    void trainUsingClassificationToken(const Matrix& encoded, std::size_t target,
                                       Scalar learningRate, double& loss,
                                       ClassifierCache& cache, Matrix& gradientEncoded,
                                       Scalar momentumCoefficient = Scalar(0)) {
        loss = crossEntropyLossUsingClassificationToken(encoded, target, cache);
        cache.gradientFeatures.assign(weights_.rows(), Scalar(0));
        for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
            const Scalar gradient = cache.probabilities[classIndex] - Scalar(classIndex == target);
            for (std::size_t feature = 0; feature < weights_.rows(); ++feature) {
                cache.gradientFeatures[feature] += weights_[feature][classIndex] * gradient;
                const Scalar gradientWeight = cache.features[feature] * gradient;
                velocityWeights_[feature][classIndex] = momentumCoefficient
                    * velocityWeights_[feature][classIndex]
                    + (Scalar(1) - momentumCoefficient) * gradientWeight;
                weights_[feature][classIndex] -= learningRate * velocityWeights_[feature][classIndex];
            }
            velocityBiases_[classIndex] = momentumCoefficient * velocityBiases_[classIndex]
                + (Scalar(1) - momentumCoefficient) * gradient;
            biases_[classIndex] -= learningRate * velocityBiases_[classIndex];
        }
        gradientEncoded.resize(encoded.rows(), encoded.cols());
        gradientEncoded.zero();
        for (std::size_t feature = 0; feature < encoded.cols(); ++feature) {
            gradientEncoded[0][feature] = cache.gradientFeatures[feature];
        }
    }

    double crossEntropyLoss(const Matrix& encoded, std::size_t target, ClassifierCache& cache) const {
        predictLogits(encoded, cache);
        cache.probabilities = cache.logits;
        softmaxInPlace(cache.probabilities.data(), cache.probabilities.size());
        return -std::log(std::max(cache.probabilities[target], Scalar(1e-12)));
    }
    double crossEntropyLossUsingClassificationToken(const Matrix& encoded,
                                                    std::size_t target,
                                                    ClassifierCache& cache) const {
        predictLogitsUsingClassificationToken(encoded, cache);
        cache.probabilities = cache.logits;
        softmaxInPlace(cache.probabilities.data(), cache.probabilities.size());
        return -std::log(std::max(cache.probabilities[target], Scalar(1e-12)));
    }
    std::size_t predict(const Matrix& encoded, ClassifierCache& cache) const {
        predictLogits(encoded, cache);
        return static_cast<std::size_t>(std::distance(cache.logits.begin(),
            std::max_element(cache.logits.begin(), cache.logits.end())));
    }
    std::size_t predictUsingClassificationToken(const Matrix& encoded,
                                                ClassifierCache& cache) const {
        predictLogitsUsingClassificationToken(encoded, cache);
        return static_cast<std::size_t>(std::distance(cache.logits.begin(),
            std::max_element(cache.logits.begin(), cache.logits.end())));
    }
    bool save(std::ostream& output) const {
        output << "CLASSIFIER\n";
        writeMatrix(output, weights_);
        writeVector(output, biases_);
        return output.good();
    }
    bool load(std::istream& input) {
        std::string section;
        Matrix weights(weights_.rows(), weights_.cols());
        std::vector<Scalar> biases(biases_.size());
        if (!(input >> section) || section != "CLASSIFIER" ||
            !readMatrix(input, weights) || !readVector(input, biases)) return false;
        weights_ = std::move(weights);
        biases_ = std::move(biases);
        return true;
    }
    bool saveMomentum(std::ostream& output) const {
        output << "MOMENTUM_CLASSIFIER\n";
        writeMatrix(output, velocityWeights_);
        writeVector(output, velocityBiases_);
        return output.good();
    }
    bool loadMomentum(std::istream& input) {
        std::string section;
        Matrix velocityWeights(velocityWeights_.rows(), velocityWeights_.cols());
        std::vector<Scalar> velocityBiases(velocityBiases_.size());
        if (!(input >> section) || section != "MOMENTUM_CLASSIFIER" ||
            !readMatrix(input, velocityWeights) || !readVector(input, velocityBiases)) return false;
        velocityWeights_ = std::move(velocityWeights);
        velocityBiases_ = std::move(velocityBiases);
        return true;
    }
    void resetMomentum() {
        velocityWeights_.zero();
        std::fill(velocityBiases_.begin(), velocityBiases_.end(), Scalar(0));
    }

private:
    void predictLogits(const Matrix& encoded, ClassifierCache& cache) const {
        cache.features.assign(encoded.cols(), Scalar(0));
        for (std::size_t row = 0; row < encoded.rows(); ++row) {
            for (std::size_t column = 0; column < encoded.cols(); ++column) {
                cache.features[column] += encoded[row][column];
            }
        }
        const Scalar inverseLength = Scalar(1) / static_cast<Scalar>(encoded.rows());
        for (Scalar& value : cache.features) value *= inverseLength;
        predictLogitsFromFeatures(cache.features, cache);
    }

    void predictLogitsUsingClassificationToken(const Matrix& encoded,
                                               ClassifierCache& cache) const {
        cache.features.assign(encoded[0], encoded[0] + encoded.cols());
        predictLogitsFromFeatures(cache.features, cache);
    }

    void predictLogitsFromFeatures(const std::vector<Scalar>& features,
                                   ClassifierCache& cache) const {
        cache.logits.assign(biases_.size(), Scalar(0));
        for (std::size_t feature = 0; feature < weights_.rows(); ++feature) {
            for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
                cache.logits[classIndex] += features[feature] * weights_[feature][classIndex];
            }
        }
        for (std::size_t classIndex = 0; classIndex < biases_.size(); ++classIndex) {
            cache.logits[classIndex] += biases_[classIndex];
        }
    }

    Matrix weights_;
    std::vector<Scalar> biases_;
    Matrix velocityWeights_;
    std::vector<Scalar> velocityBiases_;
};
