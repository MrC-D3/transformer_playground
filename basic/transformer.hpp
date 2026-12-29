#pragma once

#include "../common/token_sequence.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

inline void writeMatrix(std::ostream& output, const Matrix& matrix) {
    std::size_t rows = matrix.size();
    std::size_t columns = rows == 0 ? 0 : matrix[0].size();
    output << rows << ' ' << columns << '\n';
    for (const std::vector<double>& row : matrix) {
        for (double value : row) {
            output << std::setprecision(17) << value << ' ';
        }
        output << '\n';
    }
}

inline bool readMatrix(std::istream& input, Matrix& matrix) {
    std::size_t rows = 0;
    std::size_t columns = 0;
    if (!(input >> rows >> columns)) {
        return false;
    }

    matrix.assign(rows, std::vector<double>(columns));
    for (std::vector<double>& row : matrix) {
        for (double& value : row) {
            if (!(input >> value)) {
                return false;
            }
        }
    }
    return true;
}

inline void writeVector(std::ostream& output, const std::vector<double>& values) {
    output << values.size() << '\n';
    for (double value : values) {
        output << std::setprecision(17) << value << ' ';
    }
    output << '\n';
}

inline bool readVector(std::istream& input, std::vector<double>& values) {
    std::size_t size = 0;
    if (!(input >> size)) {
        return false;
    }

    values.resize(size);
    for (double& value : values) {
        if (!(input >> value)) {
            return false;
        }
    }
    return true;
}

inline bool hasShape(const Matrix& matrix, std::size_t rows, std::size_t columns) {
    return matrix.size() == rows &&
           (rows == 0 || matrix[0].size() == columns);
}

inline Matrix transpose(const Matrix& matrix) {
    Matrix result(matrix[0].size(), std::vector<double>(matrix.size()));
    for (std::size_t row = 0; row < matrix.size(); ++row) {
        for (std::size_t column = 0; column < matrix[0].size(); ++column) {
            result[column][row] = matrix[row][column];
        }
    }
    return result;
}

inline Matrix matmul(const Matrix& left, const Matrix& right) {
    Matrix result(left.size(), std::vector<double>(right[0].size(), 0.0));
    for (std::size_t row = 0; row < left.size(); ++row) {
        for (std::size_t shared = 0; shared < right.size(); ++shared) {
            for (std::size_t column = 0; column < right[0].size(); ++column) {
                result[row][column] += left[row][shared] * right[shared][column];
            }
        }
    }
    return result;
}

inline Matrix add(const Matrix& left, const Matrix& right) {
    Matrix result = left;
    for (std::size_t row = 0; row < result.size(); ++row) {
        for (std::size_t column = 0; column < result[0].size(); ++column) {
            result[row][column] += right[row][column];
        }
    }
    return result;
}

inline void addInPlace(Matrix& destination, const Matrix& source) {
    for (std::size_t row = 0; row < destination.size(); ++row) {
        for (std::size_t column = 0; column < destination[0].size(); ++column) {
            destination[row][column] += source[row][column];
        }
    }
}

inline Matrix multiplyByScalar(const Matrix& matrix, double scalar) {
    Matrix result = matrix;
    for (std::vector<double>& row : result) {
        for (double& value : row) {
            value *= scalar;
        }
    }
    return result;
}

inline Matrix softmaxRows(const Matrix& scores) {
    Matrix result = scores;
    for (std::vector<double>& row : result) {
        double maximum = *std::max_element(row.begin(), row.end());
        double sum = 0.0;
        for (double& value : row) {
            value = std::exp(value - maximum);
            sum += value;
        }
        for (double& value : row) {
            value /= sum;
        }
    }
    return result;
}

inline Matrix layerNorm(const Matrix& input, std::vector<double>& inverseStdDeviations) {
    Matrix result = input;
    inverseStdDeviations.resize(input.size());
    for (std::size_t rowIndex = 0; rowIndex < result.size(); ++rowIndex) {
        std::vector<double>& row = result[rowIndex];
        double mean = 0.0;
        for (double value : row) {
            mean += value;
        }
        mean /= row.size();

        double variance = 0.0;
        for (double value : row) {
            variance += (value - mean) * (value - mean);
        }
        variance /= row.size();
        inverseStdDeviations[rowIndex] = 1.0 / std::sqrt(variance + 1e-6);

        for (double& value : row) {
            value = (value - mean) * inverseStdDeviations[rowIndex];
        }
    }
    return result;
}

inline Matrix applyLayerNormAffine(const Matrix& normalized,
                            const std::vector<double>& gamma,
                            const std::vector<double>& beta) {
    Matrix result = normalized;
    for (std::size_t row = 0; row < result.size(); ++row) {
        for (std::size_t column = 0; column < result[0].size(); ++column) {
            result[row][column] = gamma[column] * normalized[row][column] + beta[column];
        }
    }
    return result;
}

inline Matrix scaleColumns(const Matrix& input, const std::vector<double>& scales) {
    Matrix result = input;
    for (std::vector<double>& row : result) {
        for (std::size_t column = 0; column < row.size(); ++column) {
            row[column] *= scales[column];
        }
    }
    return result;
}

inline Matrix relu(const Matrix& input) {
    Matrix result = input;
    for (std::vector<double>& row : result) {
        for (double& value : row) {
            value = std::max(0.0, value);
        }
    }
    return result;
}

inline Matrix makeWeights(std::size_t inputSize, std::size_t outputSize, std::mt19937& generator) {
    double limit = std::sqrt(6.0 / static_cast<double>(inputSize + outputSize));
    std::uniform_real_distribution<double> distribution(-limit, limit);
    Matrix result(inputSize, std::vector<double>(outputSize));
    for (std::size_t row = 0; row < inputSize; ++row) {
        for (std::size_t column = 0; column < outputSize; ++column) {
            result[row][column] = distribution(generator);
        }
    }
    return result;
}

inline Matrix positionalEncoding(Matrix input) {
    for (std::size_t position = 0; position < input.size(); ++position) {
        for (std::size_t dimension = 0; dimension < input[0].size(); ++dimension) {
            const double frequencyExponent = 2.0 * static_cast<double>(dimension / 2) /
                                             static_cast<double>(input[0].size());
            const double angle = static_cast<double>(position) / std::pow(10000.0, frequencyExponent);
            input[position][dimension] += dimension % 2 == 0 ? std::sin(angle) : std::cos(angle);
        }
    }
    return input;
}

inline Matrix layerNormBackward(const Matrix& normalized, const Matrix& gradient,
                         const std::vector<double>& inverseStdDeviations) {
    Matrix result = gradient;
    const double size = static_cast<double>(normalized[0].size());
    for (std::size_t row = 0; row < normalized.size(); ++row) {
        double gradientSum = 0.0;
        double normalizedGradientSum = 0.0;
        for (std::size_t column = 0; column < normalized[0].size(); ++column) {
            gradientSum += gradient[row][column];
            normalizedGradientSum += gradient[row][column] * normalized[row][column];
        }
        for (std::size_t column = 0; column < normalized[0].size(); ++column) {
            result[row][column] = (size * gradient[row][column] - gradientSum -
                                   normalized[row][column] * normalizedGradientSum) *
                                  inverseStdDeviations[row] / size;
        }
    }
    return result;
}

inline Matrix reluBackward(const Matrix& input, const Matrix& gradient) {
    Matrix result = gradient;
    for (std::size_t row = 0; row < input.size(); ++row) {
        for (std::size_t column = 0; column < input[0].size(); ++column) {
            if (input[row][column] <= 0.0) {
                result[row][column] = 0.0;
            }
        }
    }
    return result;
}

inline Matrix softmaxBackwardRows(const Matrix& probabilities, const Matrix& gradient) {
    Matrix result = gradient;
    for (std::size_t row = 0; row < probabilities.size(); ++row) {
        double dotProduct = 0.0;
        for (std::size_t column = 0; column < probabilities[0].size(); ++column) {
            dotProduct += gradient[row][column] * probabilities[row][column];
        }
        for (std::size_t column = 0; column < probabilities[0].size(); ++column) {
            result[row][column] = probabilities[row][column] *
                                  (gradient[row][column] - dotProduct);
        }
    }
    return result;
}

class TokenEmbedding {
public:
    TokenEmbedding(std::size_t vocabularySize, std::size_t embeddingSize)
        : vocabularySize_(vocabularySize),
          embeddingSize_(embeddingSize),
          generator_(44) {
        if (vocabularySize == 0 || embeddingSize == 0) {
            throw std::invalid_argument("Embedding dimensions must be positive");
        }
        weights_ = makeWeights(vocabularySize, embeddingSize, generator_);
    }

    Matrix forward(const TokenSequence& tokens) const {
        Matrix result;
        result.reserve(tokens.size());
        for (TokenId token : tokens) {
            result.push_back(weights_.at(token));
        }
        return result;
    }

    void backward(const TokenSequence& tokens,
                  const Matrix& gradient,
                  double learningRate) {
        if (gradient.size() != tokens.size()) {
            throw std::invalid_argument("Embedding gradient has the wrong number of rows");
        }
        Matrix gradients(vocabularySize_, std::vector<double>(embeddingSize_, 0.0));
        for (std::size_t position = 0; position < tokens.size(); ++position) {
            if (gradient[position].size() != embeddingSize_) {
                throw std::invalid_argument("Embedding gradient has the wrong number of columns");
            }
            auto& tokenGradient = gradients.at(tokens[position]);
            for (std::size_t dimension = 0; dimension < embeddingSize_; ++dimension) {
                tokenGradient[dimension] += gradient[position][dimension];
            }
        }

        for (TokenId token = 0; token < vocabularySize_; ++token) {
            for (std::size_t dimension = 0; dimension < embeddingSize_; ++dimension) {
                weights_[token][dimension] -= learningRate * gradients[token][dimension];
            }
        }
    }

    bool save(std::ostream& output) const {
        output << "EMBEDDING\n";
        writeMatrix(output, weights_);
        return output.good();
    }

    bool load(std::istream& input) {
        std::string section;
        Matrix loadedWeights;
        if (!(input >> section) || section != "EMBEDDING" ||
            !readMatrix(input, loadedWeights) ||
            !hasShape(loadedWeights, vocabularySize_, embeddingSize_)) {
            return false;
        }
        weights_ = loadedWeights;
        return true;
    }

private:
    std::size_t vocabularySize_;
    std::size_t embeddingSize_;
    std::mt19937 generator_;
    Matrix weights_;
};

struct EncoderCache {
    Matrix input;
    Matrix query;
    Matrix key;
    Matrix value;
    Matrix attentionScores;
    Matrix attentionProbabilities;
    Matrix context;
    Matrix attentionResidual;
    Matrix attentionNormalized;
    std::vector<double> attentionInverseStdDeviations;
    Matrix normalizedAttention;
    Matrix feedForwardInput;
    Matrix feedForward;
    Matrix feedForwardOutput;
    Matrix outputResidual;
    Matrix outputNormalized;
    std::vector<double> outputInverseStdDeviations;
    Matrix output;
};

class Encoder {
public:
    Encoder(std::size_t modelSize, std::size_t feedForwardSize)
        : generator_(42),
          modelSize_(modelSize),
          Wq(makeWeights(modelSize, modelSize, generator_)),
          Wk(makeWeights(modelSize, modelSize, generator_)),
          Wv(makeWeights(modelSize, modelSize, generator_)),
          W1(makeWeights(modelSize, feedForwardSize, generator_)),
          W2(makeWeights(feedForwardSize, modelSize, generator_)),
          gammaAttention_(modelSize, 1.0),
          betaAttention_(modelSize, 0.0),
          gammaOutput_(modelSize, 1.0),
          betaOutput_(modelSize, 0.0) {}

    Matrix forward(const Matrix& input, EncoderCache& cache) const {
        cache.input = input;
        cache.query = matmul(input, Wq);
        cache.key = matmul(input, Wk);
        cache.value = matmul(input, Wv);

        cache.attentionScores = matmul(cache.query, transpose(cache.key));
        double scale = std::sqrt(static_cast<double>(modelSize_));
        for (std::vector<double>& row : cache.attentionScores) {
            for (double& score : row) {
                score /= scale;
            }
        }
        cache.attentionProbabilities = softmaxRows(cache.attentionScores);
        cache.context = matmul(cache.attentionProbabilities, cache.value);
        cache.attentionResidual = add(input, cache.context);
        cache.attentionNormalized = layerNorm(cache.attentionResidual,
                                              cache.attentionInverseStdDeviations);
        cache.normalizedAttention = applyLayerNormAffine(
            cache.attentionNormalized, gammaAttention_, betaAttention_);

        cache.feedForwardInput = matmul(cache.normalizedAttention, W1);
        cache.feedForward = relu(cache.feedForwardInput);
        cache.feedForwardOutput = matmul(cache.feedForward, W2);
        cache.outputResidual = add(cache.normalizedAttention, cache.feedForwardOutput);
        cache.outputNormalized = layerNorm(cache.outputResidual,
                                           cache.outputInverseStdDeviations);
        cache.output = applyLayerNormAffine(cache.outputNormalized, gammaOutput_, betaOutput_);
        return cache.output;
    }

    Matrix backward(const EncoderCache& cache, const Matrix& gradient, double learningRate) {
        std::vector<double> gradientGammaOutput(modelSize_, 0.0);
        std::vector<double> gradientBetaOutput(modelSize_, 0.0);
        accumulateLayerNormGradients(cache.outputNormalized, gradient,
                                      gradientGammaOutput, gradientBetaOutput);
        Matrix gradientOutputResidual = layerNormBackward(
            cache.outputNormalized, scaleColumns(gradient, gammaOutput_),
            cache.outputInverseStdDeviations);
        Matrix gradientNormalizedAttention = gradientOutputResidual;
        Matrix gradientFeedForwardOutput = gradientOutputResidual;

        Matrix gradientFeedForward = matmul(gradientFeedForwardOutput, transpose(W2));
        Matrix gradientW2 = matmul(transpose(cache.feedForward), gradientFeedForwardOutput);
        Matrix gradientFeedForwardInput = reluBackward(cache.feedForwardInput, gradientFeedForward);
        Matrix gradientW1 = matmul(transpose(cache.normalizedAttention), gradientFeedForwardInput);
        addInPlace(gradientNormalizedAttention,
                   matmul(gradientFeedForwardInput, transpose(W1)));

        std::vector<double> gradientGammaAttention(modelSize_, 0.0);
        std::vector<double> gradientBetaAttention(modelSize_, 0.0);
        accumulateLayerNormGradients(cache.attentionNormalized, gradientNormalizedAttention,
                                      gradientGammaAttention, gradientBetaAttention);
        Matrix gradientAttentionResidual = layerNormBackward(
            cache.attentionNormalized,
            scaleColumns(gradientNormalizedAttention, gammaAttention_),
            cache.attentionInverseStdDeviations);
        Matrix gradientInput = gradientAttentionResidual;
        Matrix gradientContext = gradientAttentionResidual;

        Matrix gradientAttentionProbabilities = matmul(
            gradientContext, transpose(cache.value));
        Matrix gradientV = matmul(transpose(cache.attentionProbabilities), gradientContext);
        Matrix gradientScores = softmaxBackwardRows(
            cache.attentionProbabilities, gradientAttentionProbabilities);
        double scale = std::sqrt(static_cast<double>(modelSize_));
        gradientScores = multiplyByScalar(gradientScores, 1.0 / scale);
        Matrix gradientQ = matmul(gradientScores, cache.key);
        Matrix gradientK = matmul(transpose(gradientScores), cache.query);
        Matrix gradientWq = matmul(transpose(cache.input), gradientQ);
        Matrix gradientWk = matmul(transpose(cache.input), gradientK);
        Matrix gradientWv = matmul(transpose(cache.input), gradientV);

        addInPlace(gradientInput, matmul(gradientQ, transpose(Wq)));
        addInPlace(gradientInput, matmul(gradientK, transpose(Wk)));
        addInPlace(gradientInput, matmul(gradientV, transpose(Wv)));

        subtractScaled(W2, gradientW2, learningRate);
        subtractScaled(W1, gradientW1, learningRate);
        subtractScaled(Wq, gradientWq, learningRate);
        subtractScaled(Wk, gradientWk, learningRate);
        subtractScaled(Wv, gradientWv, learningRate);
        subtractScaled(gammaOutput_, gradientGammaOutput, learningRate);
        subtractScaled(betaOutput_, gradientBetaOutput, learningRate);
        subtractScaled(gammaAttention_, gradientGammaAttention, learningRate);
        subtractScaled(betaAttention_, gradientBetaAttention, learningRate);

        return gradientInput;
    }

    bool save(std::ostream& output) const {
        output << "ENCODER\n";
        writeMatrix(output, Wq);
        writeMatrix(output, Wk);
        writeMatrix(output, Wv);
        writeMatrix(output, W1);
        writeMatrix(output, W2);
        writeVector(output, gammaAttention_);
        writeVector(output, betaAttention_);
        writeVector(output, gammaOutput_);
        writeVector(output, betaOutput_);
        return output.good();
    }

    bool load(std::istream& input) {
        std::string section;
        Matrix loadedWq;
        Matrix loadedWk;
        Matrix loadedWv;
        Matrix loadedW1;
        Matrix loadedW2;
        std::vector<double> loadedGammaAttention;
        std::vector<double> loadedBetaAttention;
        std::vector<double> loadedGammaOutput;
        std::vector<double> loadedBetaOutput;

        if (!(input >> section) || section != "ENCODER" ||
            !readMatrix(input, loadedWq) || !readMatrix(input, loadedWk) ||
            !readMatrix(input, loadedWv) || !readMatrix(input, loadedW1) ||
            !readMatrix(input, loadedW2) || !readVector(input, loadedGammaAttention) ||
            !readVector(input, loadedBetaAttention) || !readVector(input, loadedGammaOutput) ||
            !readVector(input, loadedBetaOutput)) {
            return false;
        }

        if (!hasShape(loadedWq, modelSize_, modelSize_) ||
            !hasShape(loadedWk, modelSize_, modelSize_) ||
            !hasShape(loadedWv, modelSize_, modelSize_) ||
            !hasShape(loadedW1, modelSize_, W1[0].size()) ||
            !hasShape(loadedW2, W2.size(), modelSize_) ||
            loadedGammaAttention.size() != modelSize_ ||
            loadedBetaAttention.size() != modelSize_ ||
            loadedGammaOutput.size() != modelSize_ ||
            loadedBetaOutput.size() != modelSize_) {
            return false;
        }

        Wq = loadedWq;
        Wk = loadedWk;
        Wv = loadedWv;
        W1 = loadedW1;
        W2 = loadedW2;
        gammaAttention_ = loadedGammaAttention;
        betaAttention_ = loadedBetaAttention;
        gammaOutput_ = loadedGammaOutput;
        betaOutput_ = loadedBetaOutput;
        return true;
    }

private:
    static void subtractScaled(Matrix& weights, const Matrix& gradient, double learningRate) {
        for (std::size_t row = 0; row < weights.size(); ++row) {
            for (std::size_t column = 0; column < weights[0].size(); ++column) {
                weights[row][column] -= learningRate * gradient[row][column];
            }
        }
    }

    static void accumulateLayerNormGradients(
        const Matrix& normalized,
        const Matrix& gradient,
        std::vector<double>& gradientGamma,
        std::vector<double>& gradientBeta) {
        for (std::size_t row = 0; row < normalized.size(); ++row) {
            for (std::size_t column = 0; column < normalized[0].size(); ++column) {
                gradientGamma[column] += gradient[row][column] * normalized[row][column];
                gradientBeta[column] += gradient[row][column];
            }
        }
    }

    static void subtractScaled(std::vector<double>& weights,
                               const std::vector<double>& gradient,
                               double learningRate) {
        for (std::size_t index = 0; index < weights.size(); ++index) {
            weights[index] -= learningRate * gradient[index];
        }
    }

    std::mt19937 generator_;
    std::size_t modelSize_;

public:
    Matrix Wq;
    Matrix Wk;
    Matrix Wv;
    Matrix W1;
    Matrix W2;

private:
    std::vector<double> gammaAttention_;
    std::vector<double> betaAttention_;
    std::vector<double> gammaOutput_;
    std::vector<double> betaOutput_;
};
