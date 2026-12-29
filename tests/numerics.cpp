#include "classification.hpp"

#include <cstdlib>
#include <iostream>
#include <new>
#include <sstream>
#include <stdexcept>

static bool countAllocations = false;
static std::size_t allocations = 0;
void* operator new(std::size_t size) {
    if (countAllocations) ++allocations;
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected, double tolerance = 1e-8) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * (1 + std::abs(expected))) {
        std::cerr << "actual=" << actual << ", expected=" << expected << '\n';
        throw std::runtime_error("numerical mismatch");
    }
}

void testProducts() {
    std::mt19937 generator(1);
    for (std::size_t n : {1, 3, 10, 20, 31}) {
        Matrix a = makeWeights(n, 10, generator);
        Matrix b = makeWeights(10, 20, generator);
        Matrix c, d;
        matmul(a, b, c);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < 20; ++j) {
                double expected = 0;
                for (std::size_t k = 0; k < 10; ++k) expected += a[i][k] * b[k][j];
                close(c[i][j], expected);
            }
        }
        matmulRightTranspose(a, a, d);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                double expected = 0;
                for (std::size_t k = 0; k < 10; ++k) expected += a[i][k] * a[j][k];
                close(d[i][j], expected);
            }
        }
        const Matrix once = d;
        matmulRightTranspose(a, a, d, true);
        for (std::size_t row = 0; row < d.rows(); ++row)
            for (std::size_t column = 0; column < d.cols(); ++column)
                close(d[row][column], 2 * once[row][column]);
        matmulLeftTranspose(a, c, d);
        for (std::size_t i = 0; i < 10; ++i) {
            for (std::size_t j = 0; j < 20; ++j) {
                double expected = 0;
                for (std::size_t k = 0; k < n; ++k) expected += a[k][i] * c[k][j];
                close(d[i][j], expected);
            }
        }
    }
}

void testPositionalEncoding() {
    PositionalEncoding encoding(4);
    Matrix input(2, 4);
    input.zero();
    encoding.add(input);
    close(input[0][0], 0.0);
    close(input[0][1], 1.0);
    close(input[0][2], 0.0);
    close(input[0][3], 1.0);
    close(input[1][0], std::sin(1.0));
    close(input[1][1], std::cos(1.0));
    close(input[1][2], std::sin(0.01));
    close(input[1][3], std::cos(0.01));

    const Matrix before = input;
    input.resize(5, 4);
    input.zero();
    encoding.add(input);
    for (std::size_t row = 0; row < before.rows(); ++row)
        for (std::size_t column = 0; column < before.cols(); ++column)
            close(input[row][column], before[row][column]);
    close(input[4][0], std::sin(4.0));
    close(input[4][1], std::cos(4.0));
    close(input[4][2], std::sin(0.04));
    close(input[4][3], std::cos(0.04));
}

void testLayerNormGradients() {
    Matrix input(2, 3), upstream(2, 3);
    const double inputValues[2][3] = {{0.5, -1.2, 0.3}, {1.0, 1.1, 3.8}};
    const double upstreamValues[2][3] = {{0.7, -0.2, 2.0}, {-0.3, 0.9, 0.8}};
    for (std::size_t row = 0; row < input.rows(); ++row) {
        for (std::size_t column = 0; column < input.cols(); ++column) {
            input[row][column] = inputValues[row][column];
            upstream[row][column] = upstreamValues[row][column];
        }
    }
    const std::vector<Scalar> gamma(3, Scalar(1)), beta(3, Scalar(0));
    Matrix normalized, output, analytical;
    std::vector<Scalar> inverseStd, gradientGamma, gradientBeta;
    layerNorm(input, gamma, beta, normalized, inverseStd, output);
    layerNormBackward(normalized, inverseStd, upstream, gamma,
                      analytical, gradientGamma, gradientBeta);

    const auto objective = [&](const Matrix& values) {
        Matrix norm, result;
        std::vector<Scalar> scale;
        layerNorm(values, gamma, beta, norm, scale, result);
        double total = 0.0;
        for (std::size_t row = 0; row < result.rows(); ++row)
            for (std::size_t column = 0; column < result.cols(); ++column)
                total += result[row][column] * upstream[row][column];
        return total;
    };

    constexpr double epsilon = 1e-5;
    for (std::size_t row = 0; row < input.rows(); ++row) {
        for (std::size_t column = 0; column < input.cols(); ++column) {
            Matrix plus = input, minus = input;
            plus[row][column] += epsilon;
            minus[row][column] -= epsilon;
            close(analytical[row][column], (objective(plus) - objective(minus)) / (2 * epsilon));
        }
    }
}

struct Workspace {
    EncoderStackCache encoder;
    EncoderStackGradients gradients;
    ClassifierCache classifier;
    PositionalEncoding positions{16};
    Matrix gradient, embeddingGradient;
};

struct Model {
    TokenEmbedding embedding{128, 16};
    EncoderStack encoder;
    LinearClassifier classifier{16, 2};
    explicit Model(std::size_t heads = 1) : encoder(16, 20, heads) {}

    double loss(const TokenSequence& tokens, std::size_t target, Workspace& work) const {
        embedding.forwardWithPrefixToken(tokens, work.encoder.first.input);
        work.positions.add(work.encoder.first.input);
        return classifier.crossEntropyLossUsingClassificationToken(
            encoder.forward(work.encoder), target, work.classifier);
    }
    double train(const TokenSequence& tokens, std::size_t target, Scalar rate, Workspace& work) {
        embedding.forwardWithPrefixToken(tokens, work.encoder.first.input);
        work.positions.add(work.encoder.first.input);
        const Matrix& encoded = encoder.forward(work.encoder);
        double result = 0;
        classifier.trainUsingClassificationToken(
            encoded, target, rate, result, work.classifier, work.gradient);
        const Matrix& gradient = encoder.backward(work.encoder, work.gradient, rate, work.gradients);
        embedding.backwardWithPrefixToken(tokens, gradient, rate, work.embeddingGradient);
        return result;
    }
    std::string save() const {
        std::ostringstream stream;
        embedding.save(stream); encoder.save(stream); classifier.save(stream);
        return stream.str();
    }
    void load(const std::string& contents) {
        std::istringstream stream(contents);
        require(embedding.load(stream) && encoder.load(stream) && classifier.load(stream), "load failed");
    }
};

// Extract parameter positions from the serialized component state, including
// embeddings, LayerNorm affine parameters and classifier biases.
struct Snapshot {
    std::vector<std::string> tokens;
    std::vector<std::size_t> slots;
    explicit Snapshot(const std::string& text) {
        std::istringstream stream(text);
        for (std::string token; stream >> token;) tokens.push_back(token);
        std::size_t cursor = 0;
        auto block = [&](bool matrix) {
            std::size_t count = std::stoul(tokens.at(cursor++));
            if (matrix) count *= std::stoul(tokens.at(cursor++));
            while (count--) slots.push_back(cursor++);
        };
        require(tokens.at(cursor++) == "EMBEDDING", "embedding section");
        block(true);
        require(tokens.at(cursor++) == "CLASSIFICATION_TOKEN", "classification token section");
        block(false);
        require(tokens.at(cursor++) == "ENCODER_STACK", "encoder stack section");
        for (int layer = 0; layer < 2; ++layer) {
            require(tokens.at(cursor++) == "ENCODER", "encoder section");
            for (int i = 0; i < 5; ++i) block(true);
            if (tokens.at(cursor) == "ATTENTION_OUTPUT") {
                ++cursor;
                block(true);
            }
            for (int i = 0; i < 4; ++i) block(false);
        }
        require(tokens.at(cursor++) == "CLASSIFIER", "classifier section");
        block(true); block(false);
    require(cursor == tokens.size(), "unexpected serialized data");
    }
    double value(std::size_t index) const { return std::stod(tokens[slots[index]]); }
    std::string perturbed(std::size_t index, double delta) const {
        std::ostringstream stream;
        stream << std::setprecision(17);
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (i == slots[index]) stream << value(index) + delta;
            else stream << tokens[i];
            stream << ' ';
        }
        return stream.str();
    }
};

void testGradients(std::size_t heads) {
    Model model(heads);
    Workspace work;
    const Snapshot before(model.save());
    const TokenSequence tokens = {109, 97, 109, 109, 97}; // Repeated IDs accumulate gradients.
    constexpr double rate = 0.001, epsilon = 1e-5;
    model.train(tokens, 1, rate, work);
    const Snapshot after(model.save());
    require(before.slots.size() == after.slots.size(), "parameter count changed");
    for (std::size_t parameter = 0; parameter < before.slots.size(); ++parameter) {
        Model plus(heads), minus(heads);
        plus.load(before.perturbed(parameter, epsilon));
        minus.load(before.perturbed(parameter, -epsilon));
        const double numerical = (plus.loss(tokens, 1, work) - minus.loss(tokens, 1, work)) / (2 * epsilon);
        const double analytical = (before.value(parameter) - after.value(parameter)) / rate;
        close(analytical, numerical, 2e-5);
    }
    std::cout << "Gradient check (heads=" << heads << "): " << before.slots.size() << " parameters OK\n";
}

void testBufferReuse(std::size_t heads) {
    Model model(heads);
    Workspace work;
    const std::vector<TokenSequence> sequences = {
        {1}, {109, 97, 109, 109, 97}, {2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}
    };
    model.train(sequences.back(), 1, Scalar(0.001), work);
    const std::size_t previous = allocations;
    countAllocations = true;
    for (int step = 0; step < 20; ++step) {
        for (const auto& tokens : sequences) model.train(tokens, 1, Scalar(0.001), work);
    }
    countAllocations = false;
    const std::size_t newAllocations = allocations - previous;
    if constexpr (optimizedBackend) {
        require(newAllocations == 0, "optimized training allocated after warmup");
    }
    const auto saved = model.save();
    Model loaded(heads);
    loaded.load(saved);
    close(loaded.loss(sequences[1], 1, work), model.loss(sequences[1], 1, work));
    std::cout << "Buffer reuse (heads=" << heads << "): " << newAllocations
              << " allocations after warmup; parameter round-trip OK\n";
}

void testGenericTokenEmbedding() {
    TokenEmbedding embedding(300, 3);
    const TokenSequence tokens = {257, 3, 257};
    Matrix before, after, scratch, gradient(tokens.size(), 3);
    embedding.forward(tokens, before);
    for (std::size_t column = 0; column < 3; ++column) {
        close(before[0][column], before[2][column]);
        gradient[0][column] = Scalar(1);
        gradient[1][column] = Scalar(2);
        gradient[2][column] = Scalar(3);
    }
    embedding.backward(tokens, gradient, Scalar(0.1), scratch);
    embedding.forward(tokens, after);
    for (std::size_t column = 0; column < 3; ++column) {
        close(after[0][column], before[0][column] - Scalar(0.4));
        close(after[1][column], before[1][column] - Scalar(0.2));
        close(after[2][column], after[0][column]);
    }
    embedding.forwardWithPrefixToken(tokens, before);
    gradient.resize(tokens.size() + 1, 3);
    gradient.zero();
    gradient[0][0] = Scalar(2);
    embedding.backwardWithPrefixToken(tokens, gradient, Scalar(0.1), scratch);
    embedding.forwardWithPrefixToken(tokens, after);
    close(after[0][0], before[0][0] - Scalar(0.2));
    for (std::size_t row = 1; row < before.rows(); ++row)
        for (std::size_t column = 0; column < before.cols(); ++column)
            close(after[row][column], before[row][column]);

    bool rejected = false;
    try { embedding.forward({300}, after); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "out-of-vocabulary token accepted");
    rejected = false;
    try { embedding.backwardWithPrefixToken(tokens, Matrix(1, 3), Scalar(0.1), scratch); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid embedding gradient shape accepted");
    std::cout << "Generic token embedding: vocabulary >128, repeated IDs and prefix update OK\n";
}

int main() {
    try {
        std::cout << "Numerical backend: " << (optimizedBackend ? "optimized" : "basic") << '\n';
        testProducts();
        testPositionalEncoding();
        testLayerNormGradients();
        testGenericTokenEmbedding();
        for (std::size_t heads : {1, 2}) {
            testGradients(heads);
            testBufferReuse(heads);
        }
        bool rejected = false;
        try { Encoder invalid(16, 20, 3); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "non-divisible heads accepted");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
