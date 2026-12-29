#include "classification.hpp"

#include <iostream>

int main() {
    const TokenSequence tokens = {257, 3, 257, 42};
    constexpr std::size_t embeddingSize = 4;
    constexpr std::size_t target = 1;
    constexpr double learningRate = 0.01;
    TokenEmbedding embedding(300, embeddingSize);
    Encoder encoder(embeddingSize, 8);
    LinearClassifier classifier(embeddingSize, 2);
    EncoderCache cache;

    // Repeat one synthetic example to observe the loss and the gradient flow.
    for (std::size_t step = 0; step < 10; ++step) {
        const Matrix encoded = encoder.forward(positionalEncoding(embedding.forward(tokens)), cache);
        double loss = 0.0;
        const Matrix outputGradient = classifier.train(encoded, target, learningRate, loss);
        const Matrix inputGradient = encoder.backward(cache, outputGradient, learningRate);
        embedding.backward(tokens, inputGradient, learningRate);

        std::cout << "Step " << step + 1 << ": loss = " << loss << '\n';
    }

    const Matrix encoded = encoder.forward(positionalEncoding(embedding.forward(tokens)), cache);
    std::cout << "Final loss: " << classifier.crossEntropyLoss(encoded, target) << '\n';
}
