#include "classification.hpp"

#include <iostream>

int main() {
    const TokenSequence tokens = {257, 3, 257, 42};
    constexpr std::size_t embeddingSize = 4;
    constexpr std::size_t target = 1;
    constexpr Scalar learningRate = Scalar(0.01);
    TokenEmbedding embedding(300, embeddingSize);
    PositionalEncoding positions(embeddingSize);
    Encoder encoder(embeddingSize, 8);
    LinearClassifier classifier(embeddingSize, 2);
    EncoderCache cache;
    EncoderGradients gradients;
    ClassifierCache classifierCache;
    Matrix outputGradient, embeddingGradient;

    std::cout << "Numerical backend: " << (optimizedBackend ? "optimized" : "basic") << '\n';
    // Repeat one synthetic example to observe the loss and the gradient flow.
    for (std::size_t step = 0; step < 10; ++step) {
        embedding.forward(tokens, cache.input);
        positions.add(cache.input);
        const Matrix& encoded = encoder.forward(cache);

        double loss = 0.0;
        classifier.train(encoded, target, learningRate, loss, classifierCache, outputGradient);
        const Matrix& inputGradient = encoder.backward(cache, outputGradient, learningRate, gradients);
        embedding.backward(tokens, inputGradient, learningRate, embeddingGradient);

        std::cout << "Step " << step + 1 << ": loss = " << loss << '\n';
    }

    embedding.forward(tokens, cache.input);
    positions.add(cache.input);
    const Matrix& encoded = encoder.forward(cache);
    std::cout << "Final loss: " << classifier.crossEntropyLoss(encoded, target, classifierCache) << '\n';
}
