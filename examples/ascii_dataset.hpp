#pragma once

#include "../common/token_sequence.hpp"

#include <algorithm>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

inline constexpr std::size_t asciiVocabularySize = 128;

struct Sample {
    std::string text;
    TokenSequence tokens;
    std::size_t label;
};

// Interpret the original example format: sample count, then binary label and ASCII text.
inline bool loadAsciiDataset(const std::string& path, std::vector<Sample>& dataset,
                             std::size_t maximumSamples = 0) {
    std::ifstream input(path);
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
        std::string text;
        if (!(input >> label >> text) || text.empty() || label > 1) {
            return false;
        }

        TokenSequence tokens;
        tokens.reserve(text.size());
        for (unsigned char character : text) {
            if (character >= asciiVocabularySize) {
                return false;
            }
            tokens.push_back(character);
        }
        dataset.push_back({std::move(text), std::move(tokens), label});
    }
    return true;
}
