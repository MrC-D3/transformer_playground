/*
    ./build/m1-float/transformer_encoder train \
        datasets/parentheses_training_set.txt \
        --validation datasets/parentheses_validation_set.txt \
        --epochs 100 \
        --patience 10 \
        --learning-rate 0.003 \
        --momentum 0.9

    ./build/m1-float/transformer_encoder predict \
        datasets/parentheses_test_set.txt \
        --quiet
*/

#include "transformer.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

struct Sample {
    std::string word;
    std::size_t label;
};

struct ModelMetadata {
    std::size_t completedEpochs = 0;
    std::size_t bestEpoch = 0;
    double trainingLoss = 0.0;
    double validationLoss = 0.0;
    bool hasValidationLoss = false;
};

bool loadDatasetFile(const std::string& path,
                     std::vector<Sample>& dataset,
                     std::size_t maximumSamples = 0) {
    std::ifstream input(path);
    if (!input) {
        return false;
    }

    std::size_t sampleCount = 0;
    if (!(input >> sampleCount) || sampleCount == 0) {
        return false;
    }

    const std::size_t samplesToRead = maximumSamples == 0
        ? sampleCount
        : std::min(sampleCount, maximumSamples);
    dataset.reserve(dataset.size() + samplesToRead);
    for (std::size_t sampleIndex = 0; sampleIndex < samplesToRead; ++sampleIndex) {
        std::size_t label = 0;
        std::string word;
        if (!(input >> label >> word) || word.empty() || label > 1) {
            return false;
        }

        for (unsigned char character : word) {
            if (character >= 128) {
                return false;
            }
        }
        dataset.push_back({std::move(word), label});
    }
    return true;
}

void evaluate(CharacterEmbedding& embedding,
              EncoderStack& encoder,
              const LinearClassifier& classifier,
              const std::vector<Sample>& dataset,
              bool quiet) {
    std::size_t correct = 0;
    EncoderStackCache cache;
    ClassifierCache classifierCache;
    PositionalEncoding positions(encoder.modelSize());
    for (const Sample& sample : dataset) {
        embedding.forwardWithClassificationToken(sample.word, cache.first.input);
        positions.add(cache.first.input);
        const Matrix& encoded = encoder.forward(cache);
        std::size_t prediction = classifier.predictUsingClassificationToken(
            encoded, classifierCache);
        correct += prediction == sample.label ? 1 : 0;
        if (!quiet) {
            std::cout << "Parola: " << sample.word
                      << ", target: " << sample.label
                      << ", predizione: " << prediction << '\n';
        }
    }
    std::cout << "Accuratezza: " << correct << "/" << dataset.size() << '\n';
}

double evaluateLoss(const CharacterEmbedding& embedding,
                    const EncoderStack& encoder,
                    const LinearClassifier& classifier,
                    const std::vector<Sample>& dataset) {
    double totalLoss = 0.0;
    EncoderStackCache cache;
    ClassifierCache classifierCache;
    PositionalEncoding positions(encoder.modelSize());
    for (const Sample& sample : dataset) {
        embedding.forwardWithClassificationToken(sample.word, cache.first.input);
        positions.add(cache.first.input);
        const Matrix& encoded = encoder.forward(cache);
        totalLoss += classifier.crossEntropyLossUsingClassificationToken(
            encoded, sample.label, classifierCache);
    }
    return totalLoss / static_cast<double>(dataset.size());
}

void writeMetadata(std::ostream& output, const ModelMetadata& metadata) {
    output << "METADATA\n"
           << metadata.completedEpochs << ' '
           << metadata.bestEpoch << ' '
           << std::setprecision(17) << metadata.trainingLoss << ' '
           << metadata.validationLoss << ' '
           << (metadata.hasValidationLoss ? 1 : 0) << '\n';
}

bool readMetadata(std::istream& input, ModelMetadata& metadata) {
    std::string section;
    int hasValidationLoss = 0;
    if (!(input >> section) || section != "METADATA" ||
        !(input >> metadata.completedEpochs >> metadata.bestEpoch >>
          metadata.trainingLoss >> metadata.validationLoss >> hasValidationLoss) ||
        (hasValidationLoss != 0 && hasValidationLoss != 1)) {
        return false;
    }
    metadata.hasValidationLoss = hasValidationLoss == 1;
    return true;
}

bool saveModel(const std::string& path,
               const CharacterEmbedding& embedding,
               const EncoderStack& encoder,
               const LinearClassifier& classifier,
               const ModelMetadata& metadata) {
    const std::string temporaryPath = path + ".tmp";
    std::ofstream output(temporaryPath);
    if (!output) {
        return false;
    }
    output << (encoder.heads() == 1 ? "MINI_TRANSFORMER_CHAR_ENCODER_V13\n"
                                  : "MINI_TRANSFORMER_CHAR_ENCODER_V15\n");
    writeMetadata(output, metadata);
    if (encoder.heads() != 1) output << "ATTENTION_HEADS " << encoder.heads() << '\n';
    if (!embedding.save(output) || !encoder.save(output) || !classifier.save(output) ||
        !embedding.saveMomentum(output) || !encoder.saveMomentum(output) ||
        !classifier.saveMomentum(output)) return false;
    output.close();
    if (!output) return false;
    std::error_code error;
    std::filesystem::rename(temporaryPath, path, error);
    return !error;
}

bool loadModel(const std::string& path,
               CharacterEmbedding& embedding,
               EncoderStack& encoder,
               LinearClassifier& classifier,
               ModelMetadata& metadata) {
    std::ifstream input(path);
    if (!input) {
        return false;
    }

    std::string signature;
    if (!(input >> signature) ||
        (signature != "MINI_TRANSFORMER_CHAR_ENCODER_V15" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V14" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V13" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V12" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V11" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V10" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V9" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V8" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V7" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V6" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V5" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V4" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V3" &&
         signature != "MINI_TRANSFORMER_CHAR_ENCODER_V2")) {
        return false;
    }
    metadata = ModelMetadata{};
    if ((signature == "MINI_TRANSFORMER_CHAR_ENCODER_V15" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V14" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V13" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V12" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V11" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V10" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V9" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V8" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V7" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V6" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V5" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V4" ||
         signature == "MINI_TRANSFORMER_CHAR_ENCODER_V3") &&
        !readMetadata(input, metadata)) {
        return false;
    }
    const bool hasRelativePositionBias =
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V14";
    std::size_t storedHeads = 1;
    if (signature == "MINI_TRANSFORMER_CHAR_ENCODER_V15") {
        std::string section;
        if (!(input >> section >> storedHeads) || section != "ATTENTION_HEADS" ||
            storedHeads < 2 || storedHeads > encoder.modelSize() ||
            encoder.modelSize() % storedHeads != 0) return false;
    }
    if (encoder.heads() != storedHeads)
        encoder = EncoderStack(encoder.modelSize(), encoder.feedForwardSize(), storedHeads);
    if (!embedding.load(input) || !encoder.load(input, hasRelativePositionBias) ||
        !classifier.load(input)) {
        return false;
    }
    if (signature == "MINI_TRANSFORMER_CHAR_ENCODER_V15" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V14" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V13" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V12" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V11" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V10" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V9" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V8" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V7" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V6" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V5" ||
        signature == "MINI_TRANSFORMER_CHAR_ENCODER_V4") {
        return embedding.loadMomentum(input) &&
               encoder.loadMomentum(input, hasRelativePositionBias) &&
               classifier.loadMomentum(input);
    }
    embedding.resetMomentum();
    encoder.resetMomentum();
    classifier.resetMomentum();
    return true;
}

void printUsage(const char* programName) {
    std::cout << "Uso:\n"
              << "  " << programName
              << " train [dataset1 dataset2 ...] [--validation file]\n"
              << "        [--epochs N] [--patience N] [--learning-rate X] [--momentum X]\n"
              << "        [--loss-threshold X] [--limit N] [--resume | --curriculum-resume]\n"
              << "        [--heads N] [--model-dir directory]\n"
              << "        [--shuffle-seed N] [--oversample file --oversample-factor N]\n"
              << "                                                    Addestra e salva il modello\n"
              << "  " << programName
              << " predict [dataset] [--limit N] [--quiet] [--model-dir directory]\n";
}

bool parsePositiveSize(const std::string& text, std::size_t& value) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) return false;
    try {
        std::size_t charactersRead = 0;
        unsigned long long parsed = std::stoull(text, &charactersRead);
        if (charactersRead != text.size() || parsed == 0 ||
            parsed > std::numeric_limits<std::size_t>::max()) {
            return false;
        }
        value = static_cast<std::size_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parseNonNegativeDouble(const std::string& text, double& value) {
    try {
        std::size_t charactersRead = 0;
        double parsed = std::stod(text, &charactersRead);
        if (charactersRead != text.size() || !std::isfinite(parsed) || parsed < 0.0) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parsePositiveDouble(const std::string& text, double& value) {
    try {
        std::size_t charactersRead = 0;
        double parsed = std::stod(text, &charactersRead);
        if (charactersRead != text.size() || !std::isfinite(parsed) || parsed <= 0.0) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parseMomentumCoefficient(const std::string& text, double& value) {
    double parsed = 0.0;
    if (!parseNonNegativeDouble(text, parsed) || parsed >= 1.0) return false;
    value = parsed;
    return true;
}

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc < 2 || (std::string(argv[1]) != "train" &&
                     std::string(argv[1]) != "predict")) {
        printUsage(argv[0]);
        return 1;
    }

    const std::string mode = argv[1];
    std::string modelDirectory = "models";
    std::size_t attentionHeads = 1;
    bool headsSpecified = false;
    const std::size_t defaultEpochs = 1000;
    std::size_t epochs = defaultEpochs;
    const std::size_t defaultPatience = 5;
    std::size_t patience = defaultPatience;
    constexpr double defaultLearningRate = 0.003;
    double learningRateValue = defaultLearningRate;
    constexpr double defaultMomentumCoefficient = 0.9;
    double momentumCoefficientValue = defaultMomentumCoefficient;
    double lossThreshold = 0.0;
    bool hasLossThreshold = false;
    bool resume = false;
    bool curriculumResume = false;
    bool quiet = false;
    std::size_t datasetLimit = 0;
    std::string oversamplePath;
    std::size_t oversampleFactor = 2;
    bool factorSpecified = false;
    bool shuffle = false;
    std::size_t shuffleSeed = 20261018;
    std::vector<std::string> datasetPaths;
    std::vector<std::string> validationPaths;

    if (mode == "train") {
        for (int argument = 2; argument < argc; ++argument) {
            const std::string currentArgument = argv[argument];
            if (currentArgument == "--oversample") {
                if (!oversamplePath.empty() || argument + 1 >= argc ||
                    std::string(argv[argument + 1]).empty() ||
                    std::string(argv[argument + 1]).rfind("--", 0) == 0) {
                    std::cerr << "Errore: --oversample richiede un solo file.\n";
                    return 1;
                }
                oversamplePath = argv[++argument];
                shuffle = true;
            } else if (currentArgument == "--oversample-factor") {
                if (argument + 1 >= argc || !parsePositiveSize(argv[argument + 1], oversampleFactor) ||
                    oversampleFactor > 100) {
                    std::cerr << "Errore: --oversample-factor richiede un intero da 1 a 100.\n";
                    return 1;
                }
                factorSpecified = true;
                ++argument;
            } else if (currentArgument == "--shuffle-seed") {
                if (argument + 1 >= argc || !parsePositiveSize(argv[argument + 1], shuffleSeed)) {
                    std::cerr << "Errore: --shuffle-seed richiede un intero positivo.\n";
                    return 1;
                }
                shuffle = true;
                ++argument;
            } else if (currentArgument == "--model-dir") {
                if (argument + 1 >= argc || std::string(argv[argument + 1]).empty() ||
                    std::string(argv[argument + 1]).rfind("--", 0) == 0) {
                    std::cerr << "Errore: --model-dir richiede una directory.\n";
                    return 1;
                }
                modelDirectory = argv[++argument];
            } else if (currentArgument == "--heads") {
                if (argument + 1 >= argc || !parsePositiveSize(argv[argument + 1], attentionHeads)) {
                    std::cerr << "Errore: --heads richiede un intero positivo.\n";
                    return 1;
                }
                headsSpecified = true;
                ++argument;
            } else if (currentArgument == "--epochs") {
                if (argument + 1 >= argc ||
                    !parsePositiveSize(argv[argument + 1], epochs)) {
                    std::cerr << "Errore: --epochs richiede un intero positivo.\n";
                    return 1;
                }
                ++argument;
            } else if (currentArgument == "--loss-threshold") {
                if (argument + 1 >= argc ||
                    !parseNonNegativeDouble(argv[argument + 1], lossThreshold)) {
                    std::cerr << "Errore: --loss-threshold richiede un numero maggiore o uguale a zero.\n";
                    return 1;
                }
                hasLossThreshold = true;
                ++argument;
            } else if (currentArgument == "--patience") {
                if (argument + 1 >= argc ||
                    !parsePositiveSize(argv[argument + 1], patience)) {
                    std::cerr << "Errore: --patience richiede un intero positivo.\n";
                    return 1;
                }
                ++argument;
            } else if (currentArgument == "--learning-rate") {
                if (argument + 1 >= argc ||
                    !parsePositiveDouble(argv[argument + 1], learningRateValue)) {
                    std::cerr << "Errore: --learning-rate richiede un numero positivo.\n";
                    return 1;
                }
                ++argument;
            } else if (currentArgument == "--momentum") {
                if (argument + 1 >= argc ||
                    !parseMomentumCoefficient(argv[argument + 1], momentumCoefficientValue)) {
                    std::cerr << "Errore: --momentum richiede un numero nell'intervallo [0, 1).\n";
                    return 1;
                }
                ++argument;
            } else if (currentArgument == "--validation") {
                if (argument + 1 >= argc ||
                    std::string(argv[argument + 1]).rfind("--", 0) == 0) {
                    std::cerr << "Errore: --validation richiede il percorso di un dataset.\n";
                    return 1;
                }
                validationPaths.push_back(argv[argument + 1]);
                ++argument;
            } else if (currentArgument == "--resume") {
                resume = true;
            } else if (currentArgument == "--curriculum-resume") {
                curriculumResume = true;
            } else if (currentArgument == "--limit") {
                if (argument + 1 >= argc ||
                    !parsePositiveSize(argv[argument + 1], datasetLimit)) {
                    std::cerr << "Errore: --limit richiede un intero positivo.\n";
                    return 1;
                }
                ++argument;
            } else {
                if (currentArgument.rfind("--", 0) == 0) {
                    std::cerr << "Errore: opzione non riconosciuta: "
                              << currentArgument << '\n';
                    return 1;
                }
                datasetPaths.push_back(currentArgument);
            }
        }
        if (datasetPaths.empty()) {
            datasetPaths.push_back("datasets/parentheses_training_set.txt");
        }
        if (resume && curriculumResume) {
            std::cerr << "Errore: --resume e --curriculum-resume sono alternativi.\n";
            return 1;
        }
        if (factorSpecified && oversamplePath.empty()) {
            std::cerr << "Errore: --oversample-factor richiede --oversample.\n";
            return 1;
        }
    } else {
        for (int argument = 2; argument < argc; ++argument) {
            const std::string currentArgument = argv[argument];
            if (currentArgument == "--model-dir") {
                if (argument + 1 >= argc || std::string(argv[argument + 1]).empty() ||
                    std::string(argv[argument + 1]).rfind("--", 0) == 0) {
                    std::cerr << "Errore: --model-dir richiede una directory.\n";
                    return 1;
                }
                modelDirectory = argv[++argument];
            } else if (currentArgument == "--limit") {
                if (argument + 1 >= argc ||
                    !parsePositiveSize(argv[argument + 1], datasetLimit)) {
                    std::cerr << "Errore: --limit richiede un intero positivo.\n";
                    return 1;
                }
                ++argument;
            } else if (currentArgument == "--quiet") {
                quiet = true;
            } else if (currentArgument.rfind("--", 0) == 0 || !datasetPaths.empty()) {
                printUsage(argv[0]);
                return 1;
            } else {
                datasetPaths.push_back(currentArgument);
            }
        }
        if (datasetPaths.empty()) {
            datasetPaths.push_back("datasets/parentheses_test_set.txt");
        }
    }

    const std::string bestModelPath = (std::filesystem::path(modelDirectory) / "transformer_model.txt").string();
    const std::string latestModelPath = (std::filesystem::path(modelDirectory) / "transformer_model_latest.txt").string();
    if (mode == "train") {
        std::error_code error;
        std::filesystem::create_directories(modelDirectory, error);
        if (error) {
            std::cerr << "Errore: impossibile creare " << modelDirectory << ": " << error.message() << '\n';
            return 1;
        }
    }

    std::vector<Sample> dataset;
    for (const std::string& datasetPath : datasetPaths) {
        if (!loadDatasetFile(datasetPath, dataset, datasetLimit)) {
            std::cerr << "Errore: impossibile leggere " << datasetPath
                      << ". Controllare il formato del dataset.\n";
            return 1;
        }
    }

    std::vector<Sample> validationDataset;
    for (const std::string& validationPath : validationPaths) {
        if (!loadDatasetFile(validationPath, validationDataset, datasetLimit)) {
            std::cerr << "Errore: impossibile leggere il dataset di validation "
                      << validationPath << ". Controllare il formato del dataset.\n";
            return 1;
        }
    }

    std::vector<std::size_t> epochIndices(dataset.size());
    std::iota(epochIndices.begin(), epochIndices.end(), 0);
    std::size_t selectedCount = 0;
    if (!oversamplePath.empty()) {
        std::vector<Sample> selected;
        if (!loadDatasetFile(oversamplePath, selected)) {
            std::cerr << "Errore: impossibile leggere il file --oversample.\n";
            return 1;
        }
        std::unordered_map<std::string, std::vector<std::size_t>> positions;
        for (std::size_t i = 0; i < dataset.size(); ++i) positions[dataset[i].word].push_back(i);
        std::unordered_set<std::string> seen, validationWords;
        for (const Sample& sample : validationDataset) validationWords.insert(sample.word);
        for (const Sample& sample : selected) {
            const auto found = positions.find(sample.word);
            if (!seen.insert(sample.word).second || found == positions.end() ||
                found->second.size() != 1 || dataset[found->second.front()].label != sample.label ||
                validationWords.count(sample.word)) {
                std::cerr << "Errore: ogni esempio --oversample deve essere unico, presente una sola "
                             "volta nel training con la stessa label e assente dalla validation.\n";
                return 1;
            }
            for (std::size_t repeat = 1; repeat < oversampleFactor; ++repeat)
                epochIndices.push_back(found->second.front());
        }
        selectedCount = selected.size();
    }

    constexpr std::size_t asciiVocabularySize = 128;
    constexpr std::size_t embeddingSize = 16;
    constexpr std::size_t feedForwardSize = 20;
    if (attentionHeads > embeddingSize || embeddingSize % attentionHeads != 0) {
        std::cerr << "Errore: --heads deve dividere d_model = " << embeddingSize << ".\n";
        return 1;
    }

    CharacterEmbedding embedding(asciiVocabularySize, embeddingSize);
    EncoderStack encoder(embeddingSize, feedForwardSize, attentionHeads);
    LinearClassifier classifier(embeddingSize, 2);
    ModelMetadata latestMetadata;

    std::cout << "Esempi di " << (mode == "train" ? "training" : "test")
              << " caricati: " << dataset.size() << '\n';
    if (!validationDataset.empty()) {
        std::cout << "Esempi di validation caricati: " << validationDataset.size() << '\n';
    }

    const bool continueFromLatest = resume || curriculumResume;
    if (continueFromLatest && !loadModel(
            latestModelPath, embedding, encoder, classifier, latestMetadata)) {
        std::cerr << "Errore: impossibile caricare " << latestModelPath
                  << " per continuare il training. Eseguire prima una run senza resume.\n";
        return 1;
    }
    if (curriculumResume) {
        const std::size_t latestHeads = encoder.heads();
        ModelMetadata previousBestMetadata;
        if (!loadModel(
                bestModelPath, embedding, encoder, classifier, previousBestMetadata)) {
            std::cerr << "Errore: impossibile caricare " << bestModelPath
                      << " per iniziare il curriculum. Eseguire prima una run con validation.\n";
            return 1;
        }
        if (encoder.heads() != latestHeads) {
            std::cerr << "Errore: modello migliore e ultimo hanno numeri di head diversi.\n";
            return 1;
        }
        embedding.resetMomentum();
        encoder.resetMomentum();
        classifier.resetMomentum();
        std::cout << "Curriculum resume: caricati i pesi del modello migliore precedente "
                  << "(epoca " << previousBestMetadata.bestEpoch << "); il conteggio "
                  << "riprende dall'ultima epoca completata ("
                  << latestMetadata.completedEpochs << "). Storico validation, "
                     "patience e Momentum azzerati.\n";
    }
    if (continueFromLatest && headsSpecified && encoder.heads() != attentionHeads) {
        std::cerr << "Errore: --heads non coincide con il checkpoint; iniziare una nuova run.\n";
        return 1;
    }

    if (mode == "train") {
        if (shuffle) {
            std::cout << "Shuffle per epoca: seed " << shuffleSeed << ". "
                      << "Esempi selezionati: " << selectedCount << ", fattore: "
                      << (selectedCount ? oversampleFactor : 1) << ".\n"
                      << "Aggiornamenti per epoca: " << epochIndices.size() << '\n';
        }
        std::cout << "Architettura: d_model=" << embeddingSize << ", head=" << encoder.heads()
                  << ", dimensione head=" << embeddingSize / encoder.heads() << '\n';
        const Scalar learningRate = static_cast<Scalar>(learningRateValue);
        const Scalar momentumCoefficient = static_cast<Scalar>(momentumCoefficientValue);
        const bool hasValidation = !validationDataset.empty();
        double bestValidationLoss = std::numeric_limits<double>::infinity();
        std::size_t epochsWithoutImprovement = 0;
        std::size_t bestEpoch = 0;
        bool bestModelIsFromPreviousRun = false;
        const std::size_t startingEpoch = continueFromLatest ? latestMetadata.completedEpochs : 0;
        CharacterEmbedding bestEmbedding = embedding;
        EncoderStack bestEncoder = encoder;
        LinearClassifier bestClassifier = classifier;
        ModelMetadata bestMetadata;

        if (hasValidation && resume && !curriculumResume) {
            ModelMetadata loadedBestMetadata;
            if (loadModel(bestModelPath, bestEmbedding, bestEncoder,
                          bestClassifier, loadedBestMetadata)) {
                if (bestEncoder.heads() != encoder.heads()) {
                    std::cerr << "Errore: modello migliore e ultimo hanno numeri di head diversi.\n";
                    return 1;
                }
                bestMetadata = loadedBestMetadata;
                if (loadedBestMetadata.hasValidationLoss) {
                    bestValidationLoss = loadedBestMetadata.validationLoss;
                } else {
                    bestValidationLoss = evaluateLoss(
                        bestEmbedding, bestEncoder, bestClassifier, validationDataset);
                    bestMetadata.validationLoss = bestValidationLoss;
                    bestMetadata.hasValidationLoss = true;
                }
                bestEpoch = loadedBestMetadata.bestEpoch;
                bestModelIsFromPreviousRun = true;
            }
        }

        EncoderStackCache cache;
        EncoderStackGradients gradients;
        ClassifierCache classifierCache;
        PositionalEncoding positions(embeddingSize);
        Matrix gradientEncoded, embeddingGradient;
        std::vector<std::size_t> order;
        for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
            const std::size_t globalEpoch = startingEpoch + epoch + 1;
            const auto epochStart = std::chrono::steady_clock::now();
            std::cout << "Inizio Epoca #" << globalEpoch << "." << std::endl;
            order = epochIndices;
            if (shuffle) {
                // Derive each permutation from global epoch, so resume does
                // not depend on an in-memory RNG left over from the last run.
                const auto seed = static_cast<std::uint64_t>(shuffleSeed);
                const auto number = static_cast<std::uint64_t>(globalEpoch);
                std::seed_seq seeds{static_cast<std::uint32_t>(seed),
                                    static_cast<std::uint32_t>(seed >> 32),
                                    static_cast<std::uint32_t>(number),
                                    static_cast<std::uint32_t>(number >> 32)};
                std::mt19937 generator(seeds);
                std::shuffle(order.begin(), order.end(), generator);
            }
            double totalLoss = 0.0;
            for (std::size_t sampleIndex : order) {
                const Sample& sample = dataset[sampleIndex];
                embedding.forwardWithClassificationToken(sample.word, cache.first.input);
                positions.add(cache.first.input);
                const Matrix& encoded = encoder.forward(cache);

                double loss = 0.0;
                classifier.trainUsingClassificationToken(
                    encoded, sample.label, learningRate, loss, classifierCache,
                    gradientEncoded, momentumCoefficient);
                const Matrix& gradientInput = encoder.backward(
                    cache, gradientEncoded, learningRate, gradients, momentumCoefficient);
                embedding.backwardWithClassificationToken(
                    sample.word, gradientInput, learningRate, embeddingGradient,
                    momentumCoefficient);
                totalLoss += loss;
            }
            const double averageLoss = totalLoss / order.size();
            if (!std::isfinite(averageLoss)) {
                std::cerr << "Errore: training loss non finita; checkpoint non aggiornati.\n";
                return 1;
            }
            double validationLoss = 0.0;
            if (hasValidation) {
                validationLoss = evaluateLoss(
                    embedding, encoder, classifier, validationDataset);
                if (!std::isfinite(validationLoss)) {
                    std::cerr << "Errore: validation loss non finita; checkpoint non aggiornati.\n";
                    return 1;
                }
                if (validationLoss < bestValidationLoss) {
                    bestValidationLoss = validationLoss;
                    epochsWithoutImprovement = 0;
                    bestEpoch = globalEpoch;
                    bestModelIsFromPreviousRun = false;
                    bestEmbedding = embedding;
                    bestEncoder = encoder;
                    bestClassifier = classifier;
                    bestMetadata.completedEpochs = globalEpoch;
                    bestMetadata.bestEpoch = globalEpoch;
                    bestMetadata.trainingLoss = averageLoss;
                    bestMetadata.validationLoss = validationLoss;
                    bestMetadata.hasValidationLoss = true;
                    if (!saveModel(bestModelPath, embedding, encoder,
                                   classifier, bestMetadata)) {
                        std::cerr << "Errore: impossibile salvare il modello migliore in "
                                  << bestModelPath << '\n';
                        return 1;
                    }
                } else {
                    ++epochsWithoutImprovement;
                }
            }
            const auto epochEnd = std::chrono::steady_clock::now();
            const auto elapsedSeconds = std::chrono::duration_cast<std::chrono::seconds>(
                epochEnd - epochStart).count();
            const auto minutes = elapsedSeconds / 60;
            const auto seconds = elapsedSeconds % 60;
            std::cout << "Fine Epoca #" << globalEpoch
                      << ". Tempo impiegato "
                      << std::setfill('0') << std::setw(2) << minutes << ':'
                      << std::setw(2) << seconds << std::setfill(' ')
                      << ". Training loss: " << averageLoss;
            if (hasValidation) {
                std::cout << ", Validation loss: " << validationLoss;
            }
            std::cout << '\n';
            if (shuffle)
                std::cout << "Aggiornamenti in questa run: " << (epoch + 1) * order.size() << '\n';
            if (!hasValidation) {
                bestMetadata.completedEpochs = globalEpoch;
                bestMetadata.bestEpoch = globalEpoch;
                bestMetadata.trainingLoss = averageLoss;
                bestMetadata.validationLoss = 0.0;
                bestMetadata.hasValidationLoss = false;
            }
            ModelMetadata currentMetadata;
            currentMetadata.completedEpochs = globalEpoch;
            currentMetadata.bestEpoch = bestMetadata.bestEpoch;
            currentMetadata.trainingLoss = averageLoss;
            currentMetadata.validationLoss = validationLoss;
            currentMetadata.hasValidationLoss = hasValidation;
            if (!saveModel(latestModelPath, embedding, encoder, classifier,
                           currentMetadata)) {
                std::cerr << "Errore: impossibile salvare l'ultimo modello in "
                          << latestModelPath << '\n';
                return 1;
            }
            if (!hasValidation &&
                !saveModel(bestModelPath, embedding, encoder, classifier,
                           bestMetadata)) {
                std::cerr << "Errore: impossibile salvare il modello in "
                          << bestModelPath << '\n';
                return 1;
            }
            if (hasLossThreshold && averageLoss < lossThreshold) {
                std::cout << "Arresto anticipato: training loss " << averageLoss
                          << " inferiore alla soglia " << lossThreshold << ".\n";
                break;
            }
            if (hasValidation && epochsWithoutImprovement >= patience) {
                std::cout << "Arresto anticipato: la validation loss non migliora da "
                          << patience << " epoche.\n";
                break;
            }
        }

        if (hasValidation) {
            embedding = bestEmbedding;
            encoder = bestEncoder;
            classifier = bestClassifier;
            if (!saveModel(bestModelPath, embedding, encoder, classifier,
                           bestMetadata)) {
                std::cerr << "Errore: impossibile salvare il modello migliore in "
                          << bestModelPath << '\n';
                return 1;
            }
            if (bestModelIsFromPreviousRun) {
                std::cout << "Ripristinati i pesi del modello migliore precedente"
                          << ", validation loss: " << bestValidationLoss << ".\n";
            } else {
                std::cout << "Ripristinati i pesi dell'epoca migliore: " << bestEpoch
                          << ", validation loss: " << bestValidationLoss << ".\n";
            }
        }

        if (!hasValidation &&
            !saveModel(bestModelPath, embedding, encoder, classifier,
                       bestMetadata)) {
            std::cerr << "Errore: impossibile salvare il modello in " << bestModelPath << '\n';
            return 1;
        }
        std::cout << "Modello migliore salvato in " << bestModelPath << '\n';
        std::cout << "Ultimo modello salvato in " << latestModelPath << '\n';
        return 0;
    }

    ModelMetadata modelMetadata;
    if (!loadModel(bestModelPath, embedding, encoder, classifier, modelMetadata)) {
        std::cerr << "Errore: impossibile caricare " << bestModelPath
                  << ". Eseguire prima: " << argv[0] << " train\n";
        return 1;
    }
    evaluate(embedding, encoder, classifier, dataset, quiet);
}
