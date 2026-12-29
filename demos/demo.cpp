#include "transformer.hpp"

#include <iostream>

int main() {
    std::cout << "Numerical backend: " << (optimizedBackend ? "optimized" : "basic") << '\n';
    const TokenSequence tokens = {257, 3, 257, 42};
    constexpr std::size_t embeddingSize = 4;
    TokenEmbedding embedding(300, embeddingSize);
    PositionalEncoding positions(embeddingSize);
    EncoderStack encoder(embeddingSize, 8, 2);
    EncoderStackCache cache;
    EncoderStackGradients gradients;
    Matrix embeddingGradient;

    embedding.forward(tokens, cache.first.input);
    positions.add(cache.first.input);
    const Matrix& output = encoder.forward(cache);

    std::cout << "Token IDs:";
    for (TokenId token : tokens) std::cout << ' ' << token;
    std::cout << "\nEncoder output (one row per token):\n";
    for (std::size_t row = 0; row < output.rows(); ++row) {
        for (std::size_t column = 0; column < output.cols(); ++column)
            std::cout << output[row][column] << ' ';
        std::cout << '\n';
    }

    // Propagate the gradient of one output coordinate through both encoder blocks.
    const Scalar before = output[0][0];
    Matrix gradient(tokens.size(), embeddingSize);
    gradient.zero();
    gradient[0][0] = Scalar(1);
    constexpr Scalar learningRate = Scalar(0.01);
    const Matrix& inputGradient = encoder.backward(cache, gradient, learningRate, gradients);
    embedding.backward(tokens, inputGradient, learningRate, embeddingGradient);

    embedding.forward(tokens, cache.first.input);
    positions.add(cache.first.input);
    const Matrix& updated = encoder.forward(cache);
    std::cout << "Output[0][0] before/after gradient step: "
              << before << " -> " << updated[0][0] << '\n';
}
