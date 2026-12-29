#pragma once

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

inline void addPrefixRowsInPlace(Matrix& destination, const Matrix& source) {
    assert(destination.rows() <= source.rows() && destination.cols() == source.cols());
    for (std::size_t i = 0; i < destination.values.size(); ++i) {
        destination.values[i] += source.values[i];
    }
}

inline void addInPlace(Matrix& destination, const Matrix& source) {
    assert(destination.rows() == source.rows());
    addPrefixRowsInPlace(destination, source);
}

inline void scaleInPlace(Matrix& matrix, Scalar factor) {
    for (Scalar& value : matrix.values) value *= factor;
}

inline void reluInPlace(Matrix& matrix) {
    for (Scalar& value : matrix.values) value = std::max(Scalar(0), value);
}

inline void reluBackwardInPlace(Matrix& gradient, const Matrix& activated) {
    assert(gradient.rows() == activated.rows() && gradient.cols() == activated.cols());
    for (std::size_t i = 0; i < gradient.values.size(); ++i)
        if (activated.values[i] <= Scalar(0)) gradient.values[i] = Scalar(0);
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
