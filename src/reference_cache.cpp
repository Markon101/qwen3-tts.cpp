#include "reference_cache.h"

#include <cstdlib>
#include <cstdio>
#ifdef QWEN_REFERENCE_CACHE
#include <openssl/sha.h>
#include <sys/stat.h>
#include <unistd.h>
#include <filesystem>
#include <cstring>
#endif

namespace qwen3_tts {

#ifdef QWEN_REFERENCE_CACHE
static std::string digest(const void *data, size_t bytes) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    if (!SHA256(static_cast<const unsigned char *>(data), bytes, hash)) return {};
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (auto byte : hash) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

std::string reference_pcm_digest(const float *samples, int32_t count) {
    const char *dir = getenv("QWEN3_TTS_REFERENCE_CACHE_DIR");
    return dir && *dir && samples && count > 0 ? digest(samples, size_t(count) * sizeof(float)) : "";
}

// Snapshot local file identity at model load. Replacing or rewriting a GGUF
// invalidates its entries without scanning gigabytes of weights per launch.
std::string reference_model_identity(const std::string &path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return {};
#ifdef __APPLE__
    auto changed = st.st_ctimespec;
#else
    auto changed = st.st_ctim;
#endif
    return std::to_string(st.st_dev) + "/" + std::to_string(st.st_ino) + "/" +
           std::to_string(st.st_size) + "/" + std::to_string(changed.tv_sec) + "/" +
           std::to_string(changed.tv_nsec);
}

std::string reference_entry_path(const std::string &pcm_digest, const std::string &model_identity,
                                 bool speaker) {
    const char *dir = getenv("QWEN3_TTS_REFERENCE_CACHE_DIR");
    if (!dir || !*dir || pcm_digest.empty() || model_identity.empty()) return {};
    // Bump this version for incompatible encoder arithmetic or record layout changes.
    std::string key = "v1/" + pcm_digest + "/" + model_identity;
    if (speaker) {
        for (auto name : {"QWEN3_TTS_ENCODER_BACKEND", "QWEN3_TTS_FORCE_CPU",
                          "QWEN3_TTS_ENCODER_FFT", "QWEN3_TTS_ENCODER_LOWERING"}) {
            const char *value = getenv(name);
            key += std::string("/") + name + "=" + (value ? value : "");
        }
    }
    const auto id = digest(key.data(), key.size());
    return id.empty() ? std::string() : std::string(dir) + "/" + id + (speaker ? ".speaker" : ".mimi");
}

// Header binds the payload to its filename and SHA-256 checksum.
static constexpr size_t HEADER_BYTES = 128;
static constexpr size_t MAX_BYTES = 16 * 1024 * 1024;
size_t reference_entry_bytes(const std::string &path) {
    struct stat st;
    if (path.empty() || stat(path.c_str(), &st) || !S_ISREG(st.st_mode) ||
        st.st_size <= static_cast<off_t>(HEADER_BYTES) || st.st_size > static_cast<off_t>(HEADER_BYTES + MAX_BYTES)) return 0;
    return size_t(st.st_size) - HEADER_BYTES;
}

static std::string header(const std::string &path, const void *data, size_t bytes) {
    const auto name = std::filesystem::path(path).filename().string();
    return digest(name.data(), name.size()) + digest(data, bytes);
}

bool read_reference_entry(const std::string &path, void *data, size_t bytes) {
    if (!bytes || reference_entry_bytes(path) != bytes) return false;
    FILE *file = fopen(path.c_str(), "rb");
    if (!file) return false;
    char stored[HEADER_BYTES];
    bool ok = fread(stored, 1, sizeof(stored), file) == sizeof(stored) &&
              fread(data, 1, bytes, file) == bytes && fgetc(file) == EOF && !ferror(file) &&
              header(path, data, bytes) == std::string(stored, sizeof(stored));
    fclose(file);
    return ok;
}

void write_reference_entry(const std::string &path, const void *data, size_t bytes) {
    if (path.empty() || !bytes || bytes > MAX_BYTES) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::string temp = path + ".XXXXXX";
    int fd = ec ? -1 : mkstemp(temp.data());
    if (fd >= 0) {
        FILE *file = fdopen(fd, "wb");
        if (file) {
            const std::string meta = header(path, data, bytes);
            bool ok = meta.size() == HEADER_BYTES && fwrite(meta.data(), 1, meta.size(), file) == meta.size() &&
                      fwrite(data, 1, bytes, file) == bytes;
            if (fclose(file) == 0 && ok && rename(temp.c_str(), path.c_str()) == 0) return;
        } else {
            close(fd);
        }
        unlink(temp.c_str());
    }
    fprintf(stderr, "  Could not save reference cache entry: %s\n", path.c_str());
}
#else
std::string reference_pcm_digest(const float *, int32_t) { return {}; }
std::string reference_model_identity(const std::string &) { return {}; }
std::string reference_entry_path(const std::string &, const std::string &, bool) { return {}; }
size_t reference_entry_bytes(const std::string &) { return 0; }
bool read_reference_entry(const std::string &, void *, size_t) { return false; }
void write_reference_entry(const std::string &, const void *, size_t) {}
#endif

} // namespace qwen3_tts
