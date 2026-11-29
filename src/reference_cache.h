#pragma once

#include <cstdint>
#include <string>
#include <cstddef>

namespace qwen3_tts {

// An empty path disables a disk-cache operation.
std::string reference_pcm_digest(const float *samples, int32_t count);
std::string reference_model_identity(const std::string &path);
std::string reference_entry_path(const std::string &pcm_digest, const std::string &model_identity,
                                 bool speaker);
bool read_reference_entry(const std::string &path, void *data, size_t bytes);
void write_reference_entry(const std::string &path, const void *data, size_t bytes);
size_t reference_entry_bytes(const std::string &path);

} // namespace qwen3_tts
