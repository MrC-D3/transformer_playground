#pragma once

// Each matrix row is a separate vector. Operations use explicit mathematical
// loops and temporary matrices, so they are easy to follow step by step.
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t columns) { resize(rows, columns); }

    void resize(std::size_t rows, std::size_t columns) {
        values_.resize(rows);
        for (auto& row : values_) row.resize(columns);
        columns_ = columns;
    }
    void zero() {
        for (auto& row : values_) std::fill(row.begin(), row.end(), Scalar(0));
    }
    std::size_t rows() const { return values_.size(); }
    std::size_t cols() const { return columns_; }
    Scalar* operator[](std::size_t row) { return values_[row].data(); }
    const Scalar* operator[](std::size_t row) const { return values_[row].data(); }

private:
    std::vector<std::vector<Scalar>> values_;
    std::size_t columns_ = 0;
};

inline void copyMatrix(const Matrix& source, Matrix& destination) {
    destination = source;
}

inline Matrix transpose(const Matrix& input) {
    Matrix result(input.cols(), input.rows());
    for (std::size_t row = 0; row < input.rows(); ++row)
        for (std::size_t column = 0; column < input.cols(); ++column)
            result[column][row] = input[row][column];
    return result;
}

inline void matmul(const Matrix& left, const Matrix& right, Matrix& result) {
    assert(left.cols() == right.rows() && &result != &left && &result != &right);
    Matrix product(left.rows(), right.cols());
    for (std::size_t row = 0; row < left.rows(); ++row) {
        for (std::size_t column = 0; column < right.cols(); ++column) {
            Scalar sum = 0;
            for (std::size_t shared = 0; shared < left.cols(); ++shared)
                sum += left[row][shared] * right[shared][column];
            product[row][column] = sum;
        }
    }
    result = std::move(product);
}

inline void addPrefixRowsInPlace(Matrix& destination, const Matrix& source) {
    assert(destination.rows() <= source.rows() && destination.cols() == source.cols());
    for (std::size_t row = 0; row < destination.rows(); ++row)
        for (std::size_t column = 0; column < destination.cols(); ++column)
            destination[row][column] += source[row][column];
}

inline void addInPlace(Matrix& destination, const Matrix& source) {
    assert(destination.rows() == source.rows());
    addPrefixRowsInPlace(destination, source);
}

inline void matmulRightTranspose(const Matrix& left, const Matrix& right,
                                 Matrix& result, bool accumulate = false) {
    assert(left.cols() == right.cols() && &result != &left && &result != &right);
    Matrix transposed = transpose(right);
    if (accumulate) {
        Matrix product;
        matmul(left, transposed, product);
        addInPlace(result, product);
    } else {
        matmul(left, transposed, result);
    }
}

inline void matmulLeftTranspose(const Matrix& left, const Matrix& right, Matrix& result) {
    assert(left.rows() == right.rows() && &result != &left && &result != &right);
    Matrix transposed = transpose(left);
    matmul(transposed, right, result);
}

inline void scaleInPlace(Matrix& matrix, Scalar factor) {
    for (std::size_t row = 0; row < matrix.rows(); ++row)
        for (std::size_t column = 0; column < matrix.cols(); ++column)
            matrix[row][column] *= factor;
}

inline void reluInPlace(Matrix& matrix) {
    for (std::size_t row = 0; row < matrix.rows(); ++row)
        for (std::size_t column = 0; column < matrix.cols(); ++column)
            matrix[row][column] = std::max(Scalar(0), matrix[row][column]);
}

inline void reluBackwardInPlace(Matrix& gradient, const Matrix& activated) {
    assert(gradient.rows() == activated.rows() && gradient.cols() == activated.cols());
    for (std::size_t row = 0; row < gradient.rows(); ++row)
        for (std::size_t column = 0; column < gradient.cols(); ++column)
            if (activated[row][column] <= Scalar(0)) gradient[row][column] = Scalar(0);
}

inline void subtractWithMomentum(Matrix& weights, Matrix& velocity,
                                 const Matrix& gradient, Scalar learningRate, Scalar beta) {
    assert(weights.rows() == velocity.rows() && weights.cols() == velocity.cols());
    assert(weights.rows() == gradient.rows() && weights.cols() == gradient.cols());
    for (std::size_t row = 0; row < weights.rows(); ++row) {
        for (std::size_t column = 0; column < weights.cols(); ++column) {
            velocity[row][column] = beta * velocity[row][column] +
                                    (Scalar(1) - beta) * gradient[row][column];
            weights[row][column] -= learningRate * velocity[row][column];
        }
    }
}
