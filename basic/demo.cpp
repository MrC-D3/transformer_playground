#include "transformer.hpp"

#include <iostream>

int main() {
    const TokenSequence tokens = {257, 3, 257, 42};
    constexpr std::size_t embeddingSize = 4;
    TokenEmbedding embedding(300, embeddingSize);
    Encoder encoder(embeddingSize, 8);
    EncoderCache cache;

    const Matrix embedded = embedding.forward(tokens);
    const Matrix output = encoder.forward(positionalEncoding(embedded), cache);

    std::cout << "Token IDs:";
    for (TokenId token : tokens) std::cout << ' ' << token;
    std::cout << "\nEncoder output (one row per token):\n";
    for (const auto& row : output) {
        for (double value : row) std::cout << value << ' ';
        std::cout << '\n';
    }

    // Use one output coordinate as an arbitrary scalar objective.
    // Its upstream gradient is 1 at that coordinate and 0 elsewhere.
    Matrix gradient(tokens.size(), std::vector<double>(embeddingSize, 0.0));
    gradient[0][0] = 1.0;
    constexpr double learningRate = 0.01;
    const Matrix inputGradient = encoder.backward(cache, gradient, learningRate);
    embedding.backward(tokens, inputGradient, learningRate);

    const Matrix updated = encoder.forward(positionalEncoding(embedding.forward(tokens)), cache);
    std::cout << "Output[0][0] before/after gradient step: "
              << output[0][0] << " -> " << updated[0][0] << '\n';
}
