#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Float32 is the default. Float64 is useful for numerical gradient checks.
#ifdef TRANSFORMER_USE_DOUBLE
using Scalar = double;
#else
using Scalar = float;
#endif

// Row-major storage: one allocation per matrix, retained when the shape changes.
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t columns) { resize(rows, columns); }

    void resize(std::size_t rows, std::size_t columns) {
        rows_ = rows;
        columns_ = columns;
        values.resize(rows * columns);
    }
    void zero() { std::fill(values.begin(), values.end(), Scalar(0)); }
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return columns_; }
    Scalar* operator[](std::size_t row) { return values.data() + row * columns_; }
    const Scalar* operator[](std::size_t row) const {
        return values.data() + row * columns_;
    }
    std::vector<Scalar> values;

private:
    std::size_t rows_ = 0;
    std::size_t columns_ = 0;
};

inline void copyMatrix(const Matrix& source, Matrix& destination) {
    destination.resize(source.rows(), source.cols());
    std::copy(source.values.begin(), source.values.end(), destination.values.begin());
}

inline void writeMatrix(std::ostream& output, const Matrix& matrix) {
    output << matrix.rows() << ' ' << matrix.cols() << '\n'
           << std::setprecision(std::numeric_limits<Scalar>::max_digits10);
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (std::size_t column = 0; column < matrix.cols(); ++column) {
            if (column != 0) output << ' ';
            output << matrix[row][column];
        }
        output << '\n';
    }
}

// Check dimensions before reading, including when loading a legacy checkpoint.
inline bool readMatrix(std::istream& input, Matrix& matrix) {
    std::size_t rows = 0, columns = 0;
    if (!(input >> rows >> columns) || rows != matrix.rows() || columns != matrix.cols()) {
        return false;
    }
    for (Scalar& value : matrix.values) {
        double parsed = 0.0;
        if (!(input >> parsed) || !std::isfinite(parsed)) return false;
        value = static_cast<Scalar>(parsed);
    }
    return true;
}

inline void writeVector(std::ostream& output, const std::vector<Scalar>& values) {
    output << values.size() << '\n'
           << std::setprecision(std::numeric_limits<Scalar>::max_digits10);
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) output << ' ';
        output << values[index];
    }
    output << '\n';
}

inline bool readVector(std::istream& input, std::vector<Scalar>& values) {
    std::size_t size = 0;
    if (!(input >> size) || size != values.size()) return false;
    for (Scalar& value : values) {
        double parsed = 0.0;
        if (!(input >> parsed) || !std::isfinite(parsed)) return false;
        value = static_cast<Scalar>(parsed);
    }
    return true;
}

inline bool skipVector(std::istream& input) {
    std::size_t size = 0;
    if (!(input >> size)) return false;
    for (std::size_t index = 0; index < size; ++index) {
        double parsed = 0.0;
        if (!(input >> parsed) || !std::isfinite(parsed)) return false;
    }
    return true;
}

inline Matrix makeWeights(std::size_t inputs, std::size_t outputs, std::mt19937& generator) {
    // Keep the original seeds and double-precision initializer, then round once.
    const double limit = std::sqrt(6.0 / static_cast<double>(inputs + outputs));
    std::uniform_real_distribution<double> distribution(-limit, limit);
    Matrix result(inputs, outputs);
    for (Scalar& value : result.values) value = static_cast<Scalar>(distribution(generator));
    return result;
}

// A * B. The inner loop scans contiguous rows and can be vectorized by the compiler.
// Output must not alias an input; workspaces provide separate buffers.
inline void matmul(const Matrix& left, const Matrix& right, Matrix& result) {
    assert(left.cols() == right.rows() && &result != &left && &result != &right);
    result.resize(left.rows(), right.cols());
    result.zero();
    for (std::size_t row = 0; row < left.rows(); ++row) {
        Scalar* destination = result[row];
        for (std::size_t shared = 0; shared < left.cols(); ++shared) {
            const Scalar value = left[row][shared];
            const Scalar* source = right[shared];
            for (std::size_t column = 0; column < right.cols(); ++column) {
                destination[column] += value * source[column];
            }
        }
    }
}

// A * B^T, without allocating or copying a transposed matrix.
inline void matmulRightTranspose(const Matrix& left, const Matrix& right,
                                 Matrix& result, bool accumulate = false) {
    assert(left.cols() == right.cols() && &result != &left && &result != &right);
    assert(!accumulate || (result.rows() == left.rows() && result.cols() == right.rows()));
    result.resize(left.rows(), right.rows());
    for (std::size_t row = 0; row < left.rows(); ++row) {
        for (std::size_t column = 0; column < right.rows(); ++column) {
            Scalar sum = 0;
            for (std::size_t shared = 0; shared < left.cols(); ++shared) {
                sum += left[row][shared] * right[column][shared];
            }
            if (accumulate) result[row][column] += sum;
            else result[row][column] = sum;
        }
    }
}

// A^T * B, accumulating outer products without a materialized transpose.
inline void matmulLeftTranspose(const Matrix& left, const Matrix& right, Matrix& result) {
    assert(left.rows() == right.rows() && &result != &left && &result != &right);
    result.resize(left.cols(), right.cols());
    result.zero();
    for (std::size_t shared = 0; shared < left.rows(); ++shared) {
        for (std::size_t row = 0; row < left.cols(); ++row) {
            Scalar* destination = result[row];
            const Scalar value = left[shared][row];
            for (std::size_t column = 0; column < right.cols(); ++column) {
                destination[column] += value * right[shared][column];
            }
        }
    }
}

inline void addInPlace(Matrix& destination, const Matrix& source) {
    assert(destination.rows() == source.rows() && destination.cols() == source.cols());
    for (std::size_t i = 0; i < destination.values.size(); ++i) {
        destination.values[i] += source.values[i];
    }
}

inline void subtractScaled(std::vector<Scalar>& weights,
                           const std::vector<Scalar>& gradient, Scalar learningRate) {
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] -= learningRate * gradient[i];
}

// Exponential-moving-average momentum. With beta = 0 this is plain SGD;
// the (1 - beta) factor keeps the average gradient on the same scale.
inline void subtractWithMomentum(std::vector<Scalar>& weights,
                                 std::vector<Scalar>& velocity,
                                 const std::vector<Scalar>& gradient,
                                 Scalar learningRate, Scalar beta) {
    assert(weights.size() == velocity.size() && weights.size() == gradient.size());
    const Scalar retain = beta;
    const Scalar incorporate = Scalar(1) - beta;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        velocity[i] = retain * velocity[i] + incorporate * gradient[i];
        weights[i] -= learningRate * velocity[i];
    }
}

inline void subtractWithMomentum(Matrix& weights, Matrix& velocity,
                                 const Matrix& gradient,
                                 Scalar learningRate, Scalar beta) {
    assert(weights.rows() == velocity.rows() && weights.cols() == velocity.cols());
    assert(weights.rows() == gradient.rows() && weights.cols() == gradient.cols());
    const Scalar retain = beta;
    const Scalar incorporate = Scalar(1) - beta;
    for (std::size_t i = 0; i < weights.values.size(); ++i) {
        velocity.values[i] = retain * velocity.values[i] + incorporate * gradient.values[i];
        weights.values[i] -= learningRate * velocity.values[i];
    }
}

inline void softmaxInPlace(Scalar* values, std::size_t size) {
    const Scalar maximum = *std::max_element(values, values + size);
    Scalar sum = 0;
    for (std::size_t i = 0; i < size; ++i) {
        values[i] = std::exp(values[i] - maximum);
        sum += values[i];
    }
    const Scalar inverseSum = Scalar(1) / sum;
    for (std::size_t i = 0; i < size; ++i) values[i] *= inverseSum;
}

class PositionalEncoding {
public:
    explicit PositionalEncoding(std::size_t dimensions) : table_(0, dimensions) {}

    void add(Matrix& input) {
        assert(input.cols() == table_.cols());
        if (input.rows() > table_.rows()) {
            const std::size_t oldRows = table_.rows();
            table_.resize(input.rows(), input.cols());
            const double pi = std::acos(-1.0);
            for (std::size_t position = oldRows; position < table_.rows(); ++position) {
                for (std::size_t dimension = 0; dimension < table_.cols(); ++dimension) {
                    const double angle = static_cast<double>(position) /
                        std::pow(10000.0, static_cast<double>(dimension) / table_.cols());
                    // Preserve the original positional formula for existing models.
                    table_[position][dimension] = static_cast<Scalar>(dimension % 2 == 0
                        ? std::sin(angle) : std::cos(angle + pi / 2.0));
                }
            }
        }
        for (std::size_t i = 0; i < input.values.size(); ++i) input.values[i] += table_.values[i];
    }

private:
    Matrix table_;
};

inline void layerNorm(const Matrix& input, const std::vector<Scalar>& gamma,
                      const std::vector<Scalar>& beta, Matrix& normalized,
                      std::vector<Scalar>& inverseStd, Matrix& output) {
    normalized.resize(input.rows(), input.cols());
    output.resize(input.rows(), input.cols());
    inverseStd.resize(input.rows());
    const Scalar inverseSize = Scalar(1) / static_cast<Scalar>(input.cols());
    for (std::size_t row = 0; row < input.rows(); ++row) {
        Scalar mean = 0, variance = 0;
        for (std::size_t column = 0; column < input.cols(); ++column) mean += input[row][column];
        mean *= inverseSize;
        for (std::size_t column = 0; column < input.cols(); ++column) {
            const Scalar centered = input[row][column] - mean;
            variance += centered * centered;
        }
        const Scalar scale = Scalar(1) / std::sqrt(variance * inverseSize + Scalar(1e-6));
        inverseStd[row] = scale;
        for (std::size_t column = 0; column < input.cols(); ++column) {
            normalized[row][column] = (input[row][column] - mean) * scale;
            output[row][column] = gamma[column] * normalized[row][column] + beta[column];
        }
    }
}

inline void layerNormBackward(const Matrix& normalized, const std::vector<Scalar>& inverseStd,
                              const Matrix& gradient, const std::vector<Scalar>& gamma,
                              Matrix& result, std::vector<Scalar>& gradientGamma,
                              std::vector<Scalar>& gradientBeta) {
    result.resize(normalized.rows(), normalized.cols());
    gradientGamma.assign(normalized.cols(), Scalar(0));
    gradientBeta.assign(normalized.cols(), Scalar(0));
    const Scalar inverseSize = Scalar(1) / static_cast<Scalar>(normalized.cols());
    for (std::size_t row = 0; row < normalized.rows(); ++row) {
        Scalar sum = 0, normalizedSum = 0;
        for (std::size_t column = 0; column < normalized.cols(); ++column) {
            const Scalar g = gradient[row][column];
            gradientGamma[column] += g * normalized[row][column];
            gradientBeta[column] += g;
            const Scalar scaled = g * gamma[column];
            sum += scaled;
            normalizedSum += scaled * normalized[row][column];
        }
        for (std::size_t column = 0; column < normalized.cols(); ++column) {
            result[row][column] = inverseStd[row] * (gradient[row][column] * gamma[column]
                - sum * inverseSize - normalized[row][column] * normalizedSum * inverseSize);
        }
    }
}

class CharacterEmbedding {
public:
    CharacterEmbedding(std::size_t vocabularySize, std::size_t embeddingSize) {
        std::mt19937 generator(44);
        weights_ = makeWeights(vocabularySize, embeddingSize, generator);
        const Matrix classificationToken = makeWeights(1, embeddingSize, generator);
        classificationToken_.assign(classificationToken[0],
                                    classificationToken[0] + embeddingSize);
        velocity_.resize(vocabularySize, embeddingSize);
        velocity_.zero();
        classificationTokenVelocity_.assign(embeddingSize, Scalar(0));
        assert(vocabularySize == 128);
    }
    void forward(const std::string& word, Matrix& result) const {
        result.resize(word.size(), weights_.cols());
        for (std::size_t position = 0; position < word.size(); ++position) {
            const auto character = static_cast<unsigned char>(word[position]);
            std::copy_n(weights_[character], weights_.cols(), result[position]);
        }
    }
    void forwardWithClassificationToken(const std::string& word, Matrix& result) const {
        result.resize(word.size() + 1, weights_.cols());
        std::copy(classificationToken_.begin(), classificationToken_.end(), result[0]);
        for (std::size_t position = 0; position < word.size(); ++position) {
            const auto character = static_cast<unsigned char>(word[position]);
            std::copy_n(weights_[character], weights_.cols(), result[position + 1]);
        }
    }
    void backward(const std::string& word, const Matrix& gradient,
                  Scalar learningRate, Matrix& scratch,
                  Scalar momentumCoefficient = Scalar(0)) {
        backwardWord(word, gradient, 0, learningRate, scratch, momentumCoefficient);
    }
    void backwardWithClassificationToken(const std::string& word, const Matrix& gradient,
                                         Scalar learningRate, Matrix& scratch,
                                         Scalar momentumCoefficient = Scalar(0)) {
        for (std::size_t dimension = 0; dimension < weights_.cols(); ++dimension) {
            classificationTokenVelocity_[dimension] = momentumCoefficient
                * classificationTokenVelocity_[dimension]
                + (Scalar(1) - momentumCoefficient) * gradient[0][dimension];
            classificationToken_[dimension] -= learningRate * classificationTokenVelocity_[dimension];
        }
        backwardWord(word, gradient, 1, learningRate, scratch, momentumCoefficient);
    }
    bool save(std::ostream& output) const {
        output << "EMBEDDING\n";
        writeMatrix(output, weights_);
        output << "CLASSIFICATION_TOKEN\n";
        writeVector(output, classificationToken_);
        return output.good();
    }
    bool load(std::istream& input) {
        std::string section;
        Matrix weights(weights_.rows(), weights_.cols());
        std::vector<Scalar> classificationToken(classificationToken_.size());
        if (!(input >> section) || section != "EMBEDDING" || !readMatrix(input, weights) ||
            !(input >> section) || section != "CLASSIFICATION_TOKEN" ||
            !readVector(input, classificationToken)) return false;
        weights_ = std::move(weights);
        classificationToken_ = std::move(classificationToken);
        return true;
    }
    bool saveMomentum(std::ostream& output) const {
        output << "MOMENTUM_EMBEDDING\n";
        writeMatrix(output, velocity_);
        output << "MOMENTUM_CLASSIFICATION_TOKEN\n";
        writeVector(output, classificationTokenVelocity_);
        return output.good();
    }
    bool loadMomentum(std::istream& input) {
        std::string section;
        Matrix velocity(velocity_.rows(), velocity_.cols());
        std::vector<Scalar> classificationTokenVelocity(classificationTokenVelocity_.size());
        if (!(input >> section) || section != "MOMENTUM_EMBEDDING" ||
            !readMatrix(input, velocity) || !(input >> section) ||
            section != "MOMENTUM_CLASSIFICATION_TOKEN" ||
            !readVector(input, classificationTokenVelocity)) return false;
        velocity_ = std::move(velocity);
        classificationTokenVelocity_ = std::move(classificationTokenVelocity);
        return true;
    }
    void resetMomentum() {
        velocity_.zero();
        std::fill(classificationTokenVelocity_.begin(), classificationTokenVelocity_.end(), Scalar(0));
    }

private:
    void backwardWord(const std::string& word, const Matrix& gradient,
                      std::size_t gradientOffset, Scalar learningRate, Matrix& scratch,
                      Scalar momentumCoefficient) {
        scratch.resize(weights_.rows(), weights_.cols());
        std::array<bool, 128> seen{};
        std::array<unsigned char, 128> touched{};
        std::size_t count = 0;
        for (std::size_t position = 0; position < word.size(); ++position) {
            const auto character = static_cast<unsigned char>(word[position]);
            if (!seen[character]) {
                seen[character] = true;
                touched[count++] = character;
                std::fill_n(scratch[character], weights_.cols(), Scalar(0));
            }
            for (std::size_t dimension = 0; dimension < weights_.cols(); ++dimension) {
                scratch[character][dimension] += gradient[position + gradientOffset][dimension];
            }
        }
        // Update only the distinct characters seen in this word.
        for (std::size_t i = 0; i < count; ++i) {
            const auto character = touched[i];
            for (std::size_t dimension = 0; dimension < weights_.cols(); ++dimension) {
                velocity_[character][dimension] = momentumCoefficient * velocity_[character][dimension]
                    + (Scalar(1) - momentumCoefficient) * scratch[character][dimension];
                weights_[character][dimension] -= learningRate * velocity_[character][dimension];
            }
        }
    }
    Matrix weights_;
    std::vector<Scalar> classificationToken_;
    Matrix velocity_;
    std::vector<Scalar> classificationTokenVelocity_;
};

struct EncoderCache {
    Matrix input, query, key, value, attentionProbabilities;
    Matrix attentionConcatenated;
    Matrix attentionNormalized, normalizedAttention, feedForward;
    Matrix outputNormalized, output, residual;
    std::vector<Scalar> attentionInverseStd, outputInverseStd;
};

struct EncoderGradients {
    Matrix outputResidual, normalizedAttention, feedForward, input;
    Matrix scores, query, key, value;
    Matrix Wq, Wk, Wv, W1, W2, Wo, attentionConcatenated;
    std::vector<Scalar> gammaAttention, betaAttention, gammaOutput, betaOutput;
};

class Encoder {
public:
    Encoder(std::size_t modelSize, std::size_t feedForwardSize, std::size_t heads = 1)
        : gammaAttention_(modelSize, Scalar(1)), betaAttention_(modelSize, Scalar(0)),
          gammaOutput_(modelSize, Scalar(1)), betaOutput_(modelSize, Scalar(0)),
          attentionScale_(Scalar(1) / std::sqrt(static_cast<Scalar>(modelSize))),
          heads_(heads) {
        if (heads == 0 || modelSize == 0 || modelSize % heads != 0) {
            throw std::invalid_argument("d_model deve essere divisibile per il numero di head");
        }
        attentionScale_ = Scalar(1) / std::sqrt(static_cast<Scalar>(modelSize / heads));
        std::mt19937 generator(42);
        Wq = makeWeights(modelSize, modelSize, generator);
        Wk = makeWeights(modelSize, modelSize, generator);
        Wv = makeWeights(modelSize, modelSize, generator);
        W1 = makeWeights(modelSize, feedForwardSize, generator);
        W2 = makeWeights(feedForwardSize, modelSize, generator);
        if (heads_ > 1) {
            // Identity starts with the concatenation unchanged. Q/K/V and
            // FFN initial weights remain identical to the single-head baseline.
            Wo.resize(modelSize, modelSize);
            Wo.zero();
            for (std::size_t i = 0; i < modelSize; ++i) Wo[i][i] = Scalar(1);
            velocityWo_.resize(modelSize, modelSize);
        }
        velocityWq_.resize(modelSize, modelSize);
        velocityWk_.resize(modelSize, modelSize);
        velocityWv_.resize(modelSize, modelSize);
        velocityW1_.resize(modelSize, feedForwardSize);
        velocityW2_.resize(feedForwardSize, modelSize);
        velocityGammaAttention_.assign(modelSize, Scalar(0));
        velocityBetaAttention_.assign(modelSize, Scalar(0));
        velocityGammaOutput_.assign(modelSize, Scalar(0));
        velocityBetaOutput_.assign(modelSize, Scalar(0));
    }

    // cache.input is filled by the embedding and positional encoding.
    const Matrix& forward(EncoderCache& cache) const {
        matmul(cache.input, Wq, cache.query);
        matmul(cache.input, Wk, cache.key);
        matmul(cache.input, Wv, cache.value);
        if (heads_ == 1) {
            // Preserve the original arithmetic order for legacy single-head runs.
            matmulRightTranspose(cache.query, cache.key, cache.attentionProbabilities);
            for (Scalar& score : cache.attentionProbabilities.values) score *= attentionScale_;
            for (std::size_t row = 0; row < cache.input.rows(); ++row) {
                softmaxInPlace(cache.attentionProbabilities[row], cache.input.rows());
            }
            matmul(cache.attentionProbabilities, cache.value, cache.residual);
        } else {
            const std::size_t n = cache.input.rows(), d = cache.input.cols();
            const std::size_t width = d / heads_;
            cache.attentionProbabilities.resize(heads_ * n, n);
            cache.attentionConcatenated.resize(n, d);
            cache.attentionConcatenated.zero();
            for (std::size_t h = 0; h < heads_; ++h) {
                const std::size_t offset = h * width;
                for (std::size_t i = 0; i < n; ++i) {
                    Scalar* probabilities = cache.attentionProbabilities[h * n + i];
                    for (std::size_t j = 0; j < n; ++j) {
                        Scalar dot = 0;
                        for (std::size_t k = 0; k < width; ++k)
                            dot += cache.query[i][offset + k] * cache.key[j][offset + k];
                        probabilities[j] = dot * attentionScale_;
                    }
                    softmaxInPlace(probabilities, n);
                    for (std::size_t j = 0; j < n; ++j)
                        for (std::size_t k = 0; k < width; ++k)
                            cache.attentionConcatenated[i][offset + k] +=
                                probabilities[j] * cache.value[j][offset + k];
                }
            }
            matmul(cache.attentionConcatenated, Wo, cache.residual);
        }
        addInPlace(cache.residual, cache.input);
        layerNorm(cache.residual, gammaAttention_, betaAttention_, cache.attentionNormalized,
                  cache.attentionInverseStd, cache.normalizedAttention);

        matmul(cache.normalizedAttention, W1, cache.feedForward);
        for (Scalar& value : cache.feedForward.values) value = std::max(Scalar(0), value);
        matmul(cache.feedForward, W2, cache.residual);
        addInPlace(cache.residual, cache.normalizedAttention);
        layerNorm(cache.residual, gammaOutput_, betaOutput_, cache.outputNormalized,
                  cache.outputInverseStd, cache.output);
        return cache.output;
    }

    const Matrix& backward(const EncoderCache& cache, const Matrix& gradient,
                           Scalar learningRate, EncoderGradients& g,
                           Scalar momentumCoefficient = Scalar(0)) {
        layerNormBackward(cache.outputNormalized, cache.outputInverseStd, gradient,
                          gammaOutput_, g.outputResidual, g.gammaOutput, g.betaOutput);
        g.normalizedAttention = g.outputResidual;
        matmulRightTranspose(g.outputResidual, W2, g.feedForward);
        matmulLeftTranspose(cache.feedForward, g.outputResidual, g.W2);
        for (std::size_t i = 0; i < g.feedForward.values.size(); ++i) {
            if (cache.feedForward.values[i] <= Scalar(0)) g.feedForward.values[i] = Scalar(0);
        }
        matmulLeftTranspose(cache.normalizedAttention, g.feedForward, g.W1);
        matmulRightTranspose(g.feedForward, W1, g.normalizedAttention, true);
        layerNormBackward(cache.attentionNormalized, cache.attentionInverseStd,
                          g.normalizedAttention, gammaAttention_, g.input,
                          g.gammaAttention, g.betaAttention);

        if (heads_ == 1) {
            matmulRightTranspose(g.input, cache.value, g.scores);
            matmulLeftTranspose(cache.attentionProbabilities, g.input, g.value);
            for (std::size_t row = 0; row < g.scores.rows(); ++row) {
                Scalar dot = 0;
                for (std::size_t column = 0; column < g.scores.cols(); ++column) {
                    dot += g.scores[row][column] * cache.attentionProbabilities[row][column];
                }
                for (std::size_t column = 0; column < g.scores.cols(); ++column) {
                    g.scores[row][column] = attentionScale_
                        * cache.attentionProbabilities[row][column]
                        * (g.scores[row][column] - dot);
                }
            }
            matmul(g.scores, cache.key, g.query);
            matmulLeftTranspose(g.scores, cache.query, g.key);
        } else {
            const std::size_t n = cache.input.rows(), d = cache.input.cols();
            const std::size_t width = d / heads_;
            matmulLeftTranspose(cache.attentionConcatenated, g.input, g.Wo);
            matmulRightTranspose(g.input, Wo, g.attentionConcatenated);
            g.scores.resize(heads_ * n, n);
            g.query.resize(n, d); g.query.zero();
            g.key.resize(n, d); g.key.zero();
            g.value.resize(n, d); g.value.zero();
            for (std::size_t h = 0; h < heads_; ++h) {
                const std::size_t offset = h * width;
                for (std::size_t i = 0; i < n; ++i) {
                    const Scalar* probabilities = cache.attentionProbabilities[h * n + i];
                    Scalar* scores = g.scores[h * n + i];
                    Scalar dot = 0;
                    for (std::size_t j = 0; j < n; ++j) {
                        scores[j] = 0;
                        for (std::size_t k = 0; k < width; ++k) {
                            scores[j] += g.attentionConcatenated[i][offset + k]
                                       * cache.value[j][offset + k];
                            g.value[j][offset + k] += probabilities[j]
                                       * g.attentionConcatenated[i][offset + k];
                        }
                        dot += scores[j] * probabilities[j];
                    }
                    for (std::size_t j = 0; j < n; ++j) {
                        scores[j] = attentionScale_ * probabilities[j] * (scores[j] - dot);
                        for (std::size_t k = 0; k < width; ++k) {
                            g.query[i][offset + k] += scores[j] * cache.key[j][offset + k];
                            g.key[j][offset + k] += scores[j] * cache.query[i][offset + k];
                        }
                    }
                }
            }
        }
        matmulLeftTranspose(cache.input, g.query, g.Wq);
        matmulLeftTranspose(cache.input, g.key, g.Wk);
        matmulLeftTranspose(cache.input, g.value, g.Wv);
        matmulRightTranspose(g.query, Wq, g.input, true);
        matmulRightTranspose(g.key, Wk, g.input, true);
        matmulRightTranspose(g.value, Wv, g.input, true);

        // All input gradients use the old weights, before any weight update.
        subtractWithMomentum(Wq, velocityWq_, g.Wq, learningRate, momentumCoefficient);
        subtractWithMomentum(Wk, velocityWk_, g.Wk, learningRate, momentumCoefficient);
        subtractWithMomentum(Wv, velocityWv_, g.Wv, learningRate, momentumCoefficient);
        if (heads_ > 1) subtractWithMomentum(Wo, velocityWo_, g.Wo, learningRate, momentumCoefficient);
        subtractWithMomentum(W1, velocityW1_, g.W1, learningRate, momentumCoefficient);
        subtractWithMomentum(W2, velocityW2_, g.W2, learningRate, momentumCoefficient);
        subtractWithMomentum(gammaAttention_, velocityGammaAttention_,
                             g.gammaAttention, learningRate, momentumCoefficient);
        subtractWithMomentum(betaAttention_, velocityBetaAttention_,
                             g.betaAttention, learningRate, momentumCoefficient);
        subtractWithMomentum(gammaOutput_, velocityGammaOutput_,
                             g.gammaOutput, learningRate, momentumCoefficient);
        subtractWithMomentum(betaOutput_, velocityBetaOutput_,
                             g.betaOutput, learningRate, momentumCoefficient);
        return g.input;
    }

    bool save(std::ostream& output) const {
        output << "ENCODER\n";
        writeMatrix(output, Wq); writeMatrix(output, Wk); writeMatrix(output, Wv);
        writeMatrix(output, W1); writeMatrix(output, W2);
        if (heads_ > 1) {
            output << "ATTENTION_OUTPUT\n";
            writeMatrix(output, Wo);
        }
        writeVector(output, gammaAttention_); writeVector(output, betaAttention_);
        writeVector(output, gammaOutput_); writeVector(output, betaOutput_);
        return output.good();
    }
    bool load(std::istream& input, bool hasRelativePositionBias = false) {
        std::string section;
        Encoder loaded = *this;
        if (!(input >> section) || section != "ENCODER" ||
            !readMatrix(input, loaded.Wq) || !readMatrix(input, loaded.Wk) ||
            !readMatrix(input, loaded.Wv) || !readMatrix(input, loaded.W1) ||
            !readMatrix(input, loaded.W2)) return false;
        if (heads_ > 1 && (!(input >> section) || section != "ATTENTION_OUTPUT" ||
                           !readMatrix(input, loaded.Wo))) return false;
        if (!readVector(input, loaded.gammaAttention_) ||
            !readVector(input, loaded.betaAttention_) || !readVector(input, loaded.gammaOutput_) ||
            !readVector(input, loaded.betaOutput_)) return false;
        if (hasRelativePositionBias) {
            if (!(input >> section) || section != "RELATIVE_POSITION_BIAS" ||
                !skipVector(input)) return false;
        }
        *this = std::move(loaded);
        return true;
    }
    bool saveMomentum(std::ostream& output) const {
        output << "MOMENTUM_ENCODER\n";
        writeMatrix(output, velocityWq_); writeMatrix(output, velocityWk_);
        writeMatrix(output, velocityWv_); writeMatrix(output, velocityW1_);
        writeMatrix(output, velocityW2_);
        if (heads_ > 1) {
            output << "ATTENTION_OUTPUT_MOMENTUM\n";
            writeMatrix(output, velocityWo_);
        }
        writeVector(output, velocityGammaAttention_);
        writeVector(output, velocityBetaAttention_);
        writeVector(output, velocityGammaOutput_);
        writeVector(output, velocityBetaOutput_);
        return output.good();
    }
    bool loadMomentum(std::istream& input, bool hasRelativePositionBias = false) {
        std::string section;
        Encoder loaded = *this;
        if (!(input >> section) || section != "MOMENTUM_ENCODER" ||
            !readMatrix(input, loaded.velocityWq_) || !readMatrix(input, loaded.velocityWk_) ||
            !readMatrix(input, loaded.velocityWv_) || !readMatrix(input, loaded.velocityW1_) ||
            !readMatrix(input, loaded.velocityW2_)) return false;
        if (heads_ > 1 && (!(input >> section) || section != "ATTENTION_OUTPUT_MOMENTUM" ||
                           !readMatrix(input, loaded.velocityWo_))) return false;
        if (!readVector(input, loaded.velocityGammaAttention_) ||
            !readVector(input, loaded.velocityBetaAttention_) ||
            !readVector(input, loaded.velocityGammaOutput_) ||
            !readVector(input, loaded.velocityBetaOutput_)) return false;
        if (hasRelativePositionBias) {
            if (!(input >> section) || section != "RELATIVE_POSITION_MOMENTUM" ||
                !skipVector(input)) return false;
        }
        *this = std::move(loaded);
        return true;
    }
    void resetMomentum() {
        velocityWq_.zero(); velocityWk_.zero(); velocityWv_.zero();
        velocityWo_.zero();
        velocityW1_.zero(); velocityW2_.zero();
        std::fill(velocityGammaAttention_.begin(), velocityGammaAttention_.end(), Scalar(0));
        std::fill(velocityBetaAttention_.begin(), velocityBetaAttention_.end(), Scalar(0));
        std::fill(velocityGammaOutput_.begin(), velocityGammaOutput_.end(), Scalar(0));
        std::fill(velocityBetaOutput_.begin(), velocityBetaOutput_.end(), Scalar(0));
    }

    std::size_t heads() const { return heads_; }
    Matrix Wq, Wk, Wv, W1, W2, Wo;

private:
    std::vector<Scalar> gammaAttention_, betaAttention_, gammaOutput_, betaOutput_;
    Matrix velocityWq_, velocityWk_, velocityWv_, velocityW1_, velocityW2_, velocityWo_;
    std::vector<Scalar> velocityGammaAttention_, velocityBetaAttention_;
    std::vector<Scalar> velocityGammaOutput_, velocityBetaOutput_;
    Scalar attentionScale_;
    std::size_t heads_;
};

struct EncoderStackCache {
    EncoderCache first;
    EncoderCache second;
};

struct EncoderStackGradients {
    EncoderGradients first;
    EncoderGradients second;
};

class EncoderStack {
public:
    EncoderStack(std::size_t modelSize, std::size_t feedForwardSize, std::size_t heads = 1)
        : first_(modelSize, feedForwardSize, heads),
          second_(modelSize, feedForwardSize, heads) {}

    const Matrix& forward(EncoderStackCache& cache) const {
        first_.forward(cache.first);
        copyMatrix(cache.first.output, cache.second.input);
        return second_.forward(cache.second);
    }

    const Matrix& backward(EncoderStackCache& cache, const Matrix& gradient,
                           Scalar learningRate, EncoderStackGradients& gradients,
                           Scalar momentumCoefficient = Scalar(0)) {
        second_.backward(cache.second, gradient, learningRate, gradients.second,
                         momentumCoefficient);
        return first_.backward(cache.first, gradients.second.input, learningRate,
                               gradients.first, momentumCoefficient);
    }

    std::size_t modelSize() const { return first_.Wq.rows(); }
    std::size_t feedForwardSize() const { return first_.W1.cols(); }
    std::size_t heads() const { return first_.heads(); }

    bool save(std::ostream& output) const {
        output << "ENCODER_STACK\n";
        return first_.save(output) && second_.save(output);
    }

    bool load(std::istream& input, bool hasRelativePositionBias = false) {
        std::string section;
        if (!(input >> section) || section != "ENCODER_STACK") return false;
        return first_.load(input, hasRelativePositionBias) &&
               second_.load(input, hasRelativePositionBias);
    }

    bool saveMomentum(std::ostream& output) const {
        output << "MOMENTUM_ENCODER_STACK\n";
        return first_.saveMomentum(output) && second_.saveMomentum(output);
    }

    bool loadMomentum(std::istream& input, bool hasRelativePositionBias = false) {
        std::string section;
        if (!(input >> section) || section != "MOMENTUM_ENCODER_STACK") return false;
        return first_.loadMomentum(input, hasRelativePositionBias) &&
               second_.loadMomentum(input, hasRelativePositionBias);
    }

    void resetMomentum() {
        first_.resetMomentum();
        second_.resetMomentum();
    }

private:
    Encoder first_;
    Encoder second_;
};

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
