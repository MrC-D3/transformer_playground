#include "../transformer.hpp"

#include <iostream>

void close(double actual, double expected, double tolerance = 1e-8) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error("Numerical mismatch");
    }
}

void testPositionalEncoding() {
    const Matrix positions = positionalEncoding(Matrix(2, std::vector<double>(4, 0.0)));
    close(positions[0][0], 0.0);
    close(positions[0][1], 1.0);
    close(positions[0][2], 0.0);
    close(positions[0][3], 1.0);
    close(positions[1][0], std::sin(1.0));
    close(positions[1][1], std::cos(1.0));
    close(positions[1][2], std::sin(0.01));
    close(positions[1][3], std::cos(0.01));
}

void testEmbeddingGradients() {
    TokenEmbedding embedding(300, 3);
    const TokenSequence tokens = {257, 3, 257};
    const Matrix before = embedding.forward(tokens);
    const Matrix gradient = {{1, 1, 1}, {2, 2, 2}, {3, 3, 3}};
    embedding.backward(tokens, gradient, 0.1);
    const Matrix after = embedding.forward(tokens);

    for (std::size_t column = 0; column < 3; ++column) {
        close(after[0][column], before[0][column] - 0.4);
        close(after[1][column], before[1][column] - 0.2);
        close(after[2][column], after[0][column]);
    }
}

void testLayerNormGradients() {
    const Matrix input = {{0.5, -1.2, 0.3}, {1.0, 1.1, 3.8}};
    const Matrix upstream = {{0.7, -0.2, 2.0}, {-0.3, 0.9, 0.8}};
    std::vector<double> inverseStd;
    const Matrix normalized = layerNorm(input, inverseStd);
    const Matrix analytical = layerNormBackward(normalized, upstream, inverseStd);

    const auto objective = [&upstream](const Matrix& values) {
        std::vector<double> inverseStd;
        const Matrix output = layerNorm(values, inverseStd);
        double result = 0.0;
        for (std::size_t row = 0; row < output.size(); ++row)
            for (std::size_t column = 0; column < output[row].size(); ++column)
                result += output[row][column] * upstream[row][column];
        return result;
    };

    constexpr double epsilon = 1e-5;
    for (std::size_t row = 0; row < input.size(); ++row) {
        for (std::size_t column = 0; column < input[row].size(); ++column) {
            Matrix plus = input;
            Matrix minus = input;
            plus[row][column] += epsilon;
            minus[row][column] -= epsilon;
            const double numerical = (objective(plus) - objective(minus)) / (2 * epsilon);
            close(analytical[row][column], numerical);
        }
    }
}

int main() {
    try {
        testPositionalEncoding();
        testEmbeddingGradients();
        testLayerNormGradients();
        std::cout << "Basic positional encoding, embedding gradients and LayerNorm gradients OK\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
