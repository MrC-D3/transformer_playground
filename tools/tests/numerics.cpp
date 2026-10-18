#include "../../transformer.hpp"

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
        for (std::size_t i = 0; i < d.values.size(); ++i) close(d.values[i], 2 * once.values[i]);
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

struct Workspace {
    EncoderStackCache encoder;
    EncoderStackGradients gradients;
    ClassifierCache classifier;
    PositionalEncoding positions{16};
    Matrix gradient, embeddingGradient;
};

struct Model {
    CharacterEmbedding embedding{128, 16};
    EncoderStack encoder;
    LinearClassifier classifier{16, 2};
    explicit Model(std::size_t heads = 1) : encoder(16, 20, heads) {}

    double loss(const std::string& word, std::size_t target, Workspace& work) const {
        embedding.forwardWithClassificationToken(word, work.encoder.first.input);
        work.positions.add(work.encoder.first.input);
        return classifier.crossEntropyLossUsingClassificationToken(
            encoder.forward(work.encoder), target, work.classifier);
    }
    double train(const std::string& word, std::size_t target, Scalar rate, Workspace& work) {
        embedding.forwardWithClassificationToken(word, work.encoder.first.input);
        work.positions.add(work.encoder.first.input);
        const Matrix& encoded = encoder.forward(work.encoder);
        double result = 0;
        classifier.trainUsingClassificationToken(
            encoded, target, rate, result, work.classifier, work.gradient);
        const Matrix& gradient = encoder.backward(work.encoder, work.gradient, rate, work.gradients);
        embedding.backwardWithClassificationToken(word, gradient, rate, work.embeddingGradient);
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

// Extract parameter positions from the public checkpoint format, including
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
        require(cursor == tokens.size(), "unexpected checkpoint data");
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
    const std::string word = "mamma"; // Repeated characters must accumulate gradients.
    constexpr double rate = 0.001, epsilon = 1e-5;
    model.train(word, 1, rate, work);
    const Snapshot after(model.save());
    require(before.slots.size() == after.slots.size(), "parameter count changed");
    for (std::size_t parameter = 0; parameter < before.slots.size(); ++parameter) {
        Model plus(heads), minus(heads);
        plus.load(before.perturbed(parameter, epsilon));
        minus.load(before.perturbed(parameter, -epsilon));
        const double numerical = (plus.loss(word, 1, work) - minus.loss(word, 1, work)) / (2 * epsilon);
        const double analytical = (before.value(parameter) - after.value(parameter)) / rate;
        close(analytical, numerical, 2e-5);
    }
    std::cout << "Gradient check (heads=" << heads << "): " << before.slots.size() << " parameters OK\n";
}

void testBufferReuse(std::size_t heads) {
    Model model(heads);
    Workspace work;
    const std::vector<std::string> words = {"a", "mamma", "zz", "lunghezzavariabile"};
    model.train(words.back(), 1, Scalar(0.001), work);
    const std::size_t previous = allocations;
    countAllocations = true;
    for (int step = 0; step < 20; ++step) {
        for (const auto& word : words) model.train(word, 1, Scalar(0.001), work);
    }
    countAllocations = false;
    require(allocations == previous, "training allocated after warmup");
    const auto saved = model.save();
    Model loaded(heads);
    loaded.load(saved);
    close(loaded.loss("mamma", 1, work), model.loss("mamma", 1, work));
    std::cout << "Buffer reuse (heads=" << heads << "): zero allocations after warmup; checkpoint round-trip OK\n";
}

int main() {
    try {
        testProducts();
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
