#include "GpuLinAlign.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace GpuLinAlign {

#define GPU_CHECK(call)                                                                                   \
    do {                                                                                                  \
        cudaError_t gpuError = (call);                                                                    \
        if (gpuError != cudaSuccess) {                                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(gpuError), __FILE__, __LINE__); \
            exit(EXIT_FAILURE);                                                                           \
        }                                                                                                 \
    } while (0)

// as BlockAligner.cpp
static const int DIAG_GROUP = 48;
static const int DIAG_MAX_STEP = 8;
static const int DIAG_MIN_SCORE = -2;

struct DeviceScoring {
    unsigned char aa2num[256];
    int8_t diagSub[32 * 32];
    int16_t subMatrix[32 * 32];
    int8_t extendRows[32 * 32];
};

struct DeviceBuffer {
    void *ptr;
    size_t bytes;
    DeviceBuffer() : ptr(NULL), bytes(0) {}
    void *reserve(size_t need) {
        if (need > bytes) {
            if (ptr != NULL) {
                GPU_CHECK(cudaFree(ptr));
            }
            bytes = std::max(need, bytes + bytes / 2);
            GPU_CHECK(cudaMalloc(&ptr, bytes));
        }
        return ptr;
    }
    void release() {
        if (ptr != NULL) {
            cudaFree(ptr);
        }
        ptr = NULL;
        bytes = 0;
    }
};

struct ProfileQuery;
struct DiagonalItem;
struct ExtendJob;

struct Context {
    int device;
    cudaStream_t stream;
    Scoring scoring;
    DeviceScoring *deviceScoring;
    DeviceBuffer letters, biases, pairs, results, diagonals, queryCodes, queryBiases, queryLetters, targetCodes, targetLetters, order, scratch;
    DeviceBuffer pairProfiles, queries, profiles, items, selected, buckets;
    DeviceBuffer memberCodes, memberBiases, memberPairs, memberOrder, memberBoundary, memberBoundaryOffsets, memberResults;
    std::vector<uint32_t> hostMemberOrder;
    std::vector<uint64_t> hostMemberBoundaryOffsets;
    std::vector<struct ProfileQuery> hostQueries;
    std::vector<uint64_t> hostPairProfiles;
    std::vector<struct DiagonalItem> hostItems;
    std::vector<struct ExtendJob> hostJobs;
    std::vector<uint32_t> hostBuckets;
    std::vector<unsigned char> hostQueue;
    // results of a submitted extension, page locked
    ExtendResult *pinnedResults = NULL;
    size_t pinnedCount = 0;
    size_t submittedCount = 0;
};



int deviceCount() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count;
}

size_t deviceMemory(int device) {
    cudaDeviceProp properties;
    GPU_CHECK(cudaGetDeviceProperties(&properties, device));
    return properties.totalGlobalMem;
}

Context *create(int device, const Scoring &scoring) {
    Context *context = new Context();
    context->device = device;
    context->scoring = scoring;
    GPU_CHECK(cudaSetDevice(device));
    // CPU threads sleep while they wait for the GPU, an active context keeps its flags
    cudaError_t flagsError = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (flagsError != cudaSuccess && flagsError != cudaErrorSetOnActiveProcess) {
        GPU_CHECK(flagsError);
    }
    cudaGetLastError();
    GPU_CHECK(cudaStreamCreateWithFlags(&context->stream, cudaStreamNonBlocking));
    DeviceScoring host;
    std::copy(scoring.aa2num, scoring.aa2num + 256, host.aa2num);
    for (int a = 0; a < 32; a++) {
        for (int b = 0; b < 32; b++) {
            bool inside = a < scoring.alphabetSize && b < scoring.alphabetSize;
            int16_t score = inside ? scoring.subMatrix[a * 32 + b] : 0;
            host.subMatrix[a * 32 + b] = score;
            // computeBestDiagonal: target letter row, query letter column, 0 outside the alphabet
            host.diagSub[a * 32 + b] = inside ? static_cast<int8_t>(std::max<int>(score, DIAG_MIN_SCORE)) : 0;
            host.extendRows[a * 32 + b] = scoring.extendRows[a * 32 + b];
        }
    }
    GPU_CHECK(cudaMalloc(&context->deviceScoring, sizeof(DeviceScoring)));
    GPU_CHECK(cudaMemcpy(context->deviceScoring, &host, sizeof(DeviceScoring), cudaMemcpyHostToDevice));
    return context;
}

void destroy(Context *context) {
    if (context == NULL) {
        return;
    }
    cudaSetDevice(context->device);
    DeviceBuffer *buffers[] = {&context->letters, &context->biases, &context->pairs, &context->results, &context->diagonals, &context->queryCodes,
                               &context->queryBiases, &context->queryLetters, &context->targetCodes, &context->targetLetters, &context->order,
                               &context->scratch, &context->pairProfiles, &context->queries, &context->profiles, &context->items, &context->selected, &context->buckets,
                               &context->memberCodes, &context->memberBiases, &context->memberPairs, &context->memberOrder, &context->memberBoundary,
                               &context->memberBoundaryOffsets, &context->memberResults};
    for (DeviceBuffer *buffer : buffers) {
        buffer->release();
    }
    if (context->pinnedResults != NULL) {
        cudaFreeHost(context->pinnedResults);
    }
    cudaFree(context->deviceScoring);
    cudaStreamDestroy(context->stream);
    delete context;
}

// computeBestDiagonal with a query profile: row a holds diagSub[a][query[x]] at PROFILE_PAD + x and DIAG_MIN_SCORE
// outside the query. Row alphabetSize is the 0 row of the codes outside the alphabet.
static const int PROFILE_PAD = DIAG_GROUP;
// diagonals per lane, a multiple of 4 that divides DIAG_GROUP
static const int LANE_DIAGONALS = 8;
static const int WARP_DIAGONALS = 32 * LANE_DIAGONALS;
static const int DIAG_WARPS = 4;
// a 16 bit lane that saturated reaches this sampled score, as BlockAligner DIAG_WORD_SATURATED
static const int DIAG_SATURATED = 32767 + DIAG_MIN_SCORE * DIAG_MAX_STEP;
// pairs per round, their profiles stay in device memory
static const size_t UNGAPPED_ROUND_PAIRS = 1 << 20;

struct DiagonalItem {
    uint32_t pair;
    int32_t firstDiagonal;
};

__host__ __device__ static inline int profileStride(int queryLength) {
    return (queryLength + 2 * PROFILE_PAD + 8 + 3) / 4 * 4;
}

__device__ __forceinline__ uint32_t permute(uint32_t a, uint32_t b, uint32_t selector) {
    uint32_t result;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
    return result;
}

__global__ void lettersToCodesKernel(char *letters, size_t count, const DeviceScoring *scoring) {
    __shared__ unsigned char aa2num[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        aa2num[i] = scoring->aa2num[i];
    }
    __syncthreads();
    size_t words = count / 4;
    uint32_t *letterWords = reinterpret_cast<uint32_t *>(letters);
    for (size_t w = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; w < words; w += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t v = letterWords[w];
        v = aa2num[v & 0xff] | (aa2num[(v >> 8) & 0xff] << 8) | (aa2num[(v >> 16) & 0xff] << 16) | (static_cast<uint32_t>(aa2num[v >> 24]) << 24);
        letterWords[w] = v;
    }
    size_t tail = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (tail < count - words * 4) {
        letters[words * 4 + tail] = static_cast<char>(aa2num[static_cast<unsigned char>(letters[words * 4 + tail])]);
    }
}

struct ProfileQuery {
    uint64_t codeOffset;
    uint64_t profileOffset;
    int32_t length;
    int32_t pad;
};

__global__ void profileKernel(const unsigned char *codes, const ProfileQuery *queries, const DeviceScoring *scoring, int alphabetSize, uint32_t *profiles) {
    __shared__ int8_t diagSub[32 * 32];
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        diagSub[i] = scoring->diagSub[i];
    }
    __syncthreads();
    const ProfileQuery query = queries[blockIdx.x];
    const unsigned char *queryCodes = codes + query.codeOffset;
    const int strideWords = profileStride(query.length) / 4;
    uint32_t *profile = profiles + query.profileOffset / 4;
    const int words = strideWords * (alphabetSize + 1);
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        int row = w / strideWords;
        int first = (w - row * strideWords) * 4 - PROFILE_PAD;
        uint32_t packed = 0;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            int x = first + b;
            int score = (x < 0 || x >= query.length) ? DIAG_MIN_SCORE : diagSub[row * 32 + queryCodes[x]];
            packed |= (static_cast<uint32_t>(score) & 0xff) << (8 * b);
        }
        profile[w] = packed;
    }
}

__device__ __forceinline__ void diagonalExact(const unsigned char *queryCodes, const unsigned char *targetCodes, int queryLength, int d0, int d, int dbStart,
                                              int dbEnd, const int8_t *diagSub, int &score) {
    int tailBegin = dbStart + max(0, dbEnd - dbStart) / DIAG_MAX_STEP * DIAG_MAX_STEP;
    long long running = 0;
    long long best = 0;
    for (int j = dbStart; j < dbEnd; j++) {
        int queryPos = d + j;
        int cell = (queryPos < 0 || queryPos >= queryLength) ? DIAG_MIN_SCORE : diagSub[targetCodes[j] * 32 + queryCodes[queryPos]];
        running = max(0LL, running + cell);
        if (((j - dbStart) & (DIAG_MAX_STEP - 1)) == DIAG_MAX_STEP - 1 || j >= tailBegin) {
            best = max(best, running);
        }
    }
    score = static_cast<int>(min(best, static_cast<long long>(INT_MAX - 1)));
    (void)d0;
}

// one warp per item of WARP_DIAGONALS diagonals of a pair, LANE_DIAGONALS per lane in 16 bit pairs
__global__ void __launch_bounds__(32 * DIAG_WARPS) bestDiagonalItemKernel(const unsigned char *codes, const UngappedPair *pairs, const uint64_t *pairProfiles,
                                                                       const uint32_t *profiles, const DiagonalItem *items, size_t itemCount,
                                                                       const DeviceScoring *scoring, int alphabetSize, unsigned long long *keys) {
    __shared__ int8_t diagSub[32 * 32];
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        diagSub[i] = scoring->diagSub[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const size_t warps = static_cast<size_t>(gridDim.x) * DIAG_WARPS;
    for (size_t itemIndex = blockIdx.x * static_cast<size_t>(DIAG_WARPS) + threadIdx.x / 32; itemIndex < itemCount; itemIndex += warps) {
        const DiagonalItem item = items[itemIndex];
        const UngappedPair pair = pairs[item.pair];
        const unsigned char *queryCodes = codes + pair.queryOffset;
        const unsigned char *targetCodes = codes + pair.targetOffset;
        const int queryLength = pair.queryLength;
        const int targetLength = pair.targetLength;
        const int start = max(pair.minDiag, -(targetLength - 1));
        const int endDiag = min(pair.maxDiag + 1, queryLength);
        const uint32_t *profile = profiles + pairProfiles[item.pair] / 4;
        const int strideWords = profileStride(queryLength) / 4;
        const int d = item.firstDiagonal + lane * LANE_DIAGONALS;
        int bestScore = -1;
        int bestDiag = INT_MAX;
        if (d < endDiag) {
            const int d0 = start + (d - start) / DIAG_GROUP * DIAG_GROUP;
            const int dbStart = max(0, -(d0 + DIAG_GROUP - 1));
            const int dbEnd = min(targetLength, queryLength - d0);
            const int tailBegin = dbStart + max(0, dbEnd - dbStart) / DIAG_MAX_STEP * DIAG_MAX_STEP;
            uint32_t running[LANE_DIAGONALS / 2];
            uint32_t sampled[LANE_DIAGONALS / 2];
#pragma unroll
            for (int v = 0; v < LANE_DIAGONALS / 2; v++) {
                running[v] = 0;
                sampled[v] = 0;
            }
            int j = dbStart;
            for (; j < tailBegin; j += DIAG_MAX_STEP) {
#pragma unroll
                for (int u = 0; u < DIAG_MAX_STEP; u++) {
                    int target = min(static_cast<int>(targetCodes[j + u]), alphabetSize);
                    int byteIndex = PROFILE_PAD + d + j + u;
                    const uint32_t *word = profile + target * strideWords + (byteIndex >> 2);
                    uint32_t shift = (byteIndex & 3) * 8;
                    uint32_t w[LANE_DIAGONALS / 4 + 1];
#pragma unroll
                    for (int k = 0; k <= LANE_DIAGONALS / 4; k++) {
                        w[k] = word[k];
                    }
#pragma unroll
                    for (int k = 0; k < LANE_DIAGONALS / 4; k++) {
                        uint32_t bytes = __funnelshift_r(w[k], w[k + 1], shift);
                        running[2 * k] = __vmaxs2(__vaddss2(running[2 * k], permute(bytes, 0, 0x9180)), 0);
                        running[2 * k + 1] = __vmaxs2(__vaddss2(running[2 * k + 1], permute(bytes, 0, 0xb3a2)), 0);
                    }
                }
#pragma unroll
                for (int v = 0; v < LANE_DIAGONALS / 2; v++) {
                    sampled[v] = __vmaxs2(sampled[v], running[v]);
                }
            }
            for (; j < dbEnd; j++) {
                int target = min(static_cast<int>(targetCodes[j]), alphabetSize);
                int byteIndex = PROFILE_PAD + d + j;
                const uint32_t *word = profile + target * strideWords + (byteIndex >> 2);
                uint32_t shift = (byteIndex & 3) * 8;
                uint32_t w[LANE_DIAGONALS / 4 + 1];
#pragma unroll
                for (int k = 0; k <= LANE_DIAGONALS / 4; k++) {
                    w[k] = word[k];
                }
#pragma unroll
                for (int k = 0; k < LANE_DIAGONALS / 4; k++) {
                    uint32_t bytes = __funnelshift_r(w[k], w[k + 1], shift);
                    running[2 * k] = __vmaxs2(__vaddss2(running[2 * k], permute(bytes, 0, 0x9180)), 0);
                    running[2 * k + 1] = __vmaxs2(__vaddss2(running[2 * k + 1], permute(bytes, 0, 0xb3a2)), 0);
                    sampled[2 * k] = __vmaxs2(sampled[2 * k], running[2 * k]);
                    sampled[2 * k + 1] = __vmaxs2(sampled[2 * k + 1], running[2 * k + 1]);
                }
            }
#pragma unroll
            for (int k = 0; k < LANE_DIAGONALS; k++) {
                int diagonal = d + k;
                if (diagonal < endDiag) {
                    int score = static_cast<int16_t>((sampled[k / 2] >> (16 * (k & 1))) & 0xffff);
                    if (score >= DIAG_SATURATED) {
                        diagonalExact(queryCodes, targetCodes, queryLength, d0, diagonal, dbStart, dbEnd, diagSub, score);
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestDiag = diagonal;
                    }
                }
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            int otherScore = __shfl_down_sync(0xffffffff, bestScore, offset);
            int otherDiag = __shfl_down_sync(0xffffffff, bestDiag, offset);
            if (otherScore > bestScore || (otherScore == bestScore && otherDiag < bestDiag)) {
                bestScore = otherScore;
                bestDiag = otherDiag;
            }
        }
        if (lane == 0 && bestScore >= 0) {
            // larger score first, then the smaller diagonal
            unsigned long long key = (static_cast<unsigned long long>(bestScore + 1) << 32) | (0xffffffffu - (static_cast<uint32_t>(bestDiag) ^ 0x80000000u));
            atomicMax(keys + item.pair, key);
        }
    }
}

// ungappedAlignLanes on the best diagonal, query composition bias added
__global__ void ungappedLaneKernel(const unsigned char *codes, const int16_t *biases, const UngappedPair *pairs, size_t pairCount, const DeviceScoring *scoring,
                                   const unsigned long long *keys, UngappedResult *results) {
    __shared__ int16_t subMatrix[32 * 32];
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        subMatrix[i] = scoring->subMatrix[i];
    }
    __syncthreads();
    size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (p >= pairCount) {
        return;
    }
    const UngappedPair pair = pairs[p];
    unsigned long long key = keys[p];
    int diagonal = (key == 0) ? 0 : static_cast<int>((0xffffffffu - static_cast<uint32_t>(key & 0xffffffffu)) ^ 0x80000000u);
    int queryStart = max(diagonal, 0);
    int targetStart = max(-diagonal, 0);
    int length = max(0, min(pair.queryLength - queryStart, pair.targetLength - targetStart));
    const unsigned char *query = codes + pair.queryOffset + queryStart;
    const unsigned char *target = codes + pair.targetOffset + targetStart;
    const int16_t *bias = biases + pair.biasOffset + queryStart;
    int score = 0;
    int start = 0;
    int maxScore = 0;
    int maxStart = 0;
    int maxEnd = 0;
    for (int j = 0; j < length; j++) {
        score += subMatrix[query[j] * 32 + target[j]] + bias[j];
        if (score >= SHRT_MAX) {
            maxScore = SHRT_MAX;
            break;
        }
        if (score <= 0) {
            score = 0;
            start = j + 1;
        }
        if (score > maxScore) {
            maxScore = score;
            maxStart = start;
            maxEnd = j;
        }
    }
    UngappedResult result;
    result.diagonal = diagonal;
    result.laneLength = length;
    result.maxScore = maxScore;
    result.start = maxStart;
    result.end = maxEnd;
    results[p] = result;
}

void setLetters(Context *context, const char *letters, size_t letterBytes) {
    GPU_CHECK(cudaSetDevice(context->device));
    cudaStream_t stream = context->stream;
    int smCount = 0;
    GPU_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, context->device));
    char *dLetters = static_cast<char *>(context->letters.reserve(std::max<size_t>(1, letterBytes)));
    if (letterBytes > 0) {
        GPU_CHECK(cudaMemcpyAsync(dLetters, letters, letterBytes, cudaMemcpyHostToDevice, stream));
        lettersToCodesKernel<<<smCount * 8, 256, 0, stream>>>(dLetters, letterBytes, context->deviceScoring);
        GPU_CHECK(cudaGetLastError());
    }
    GPU_CHECK(cudaStreamSynchronize(stream));
}

void ungapped(Context *context, const int16_t *biases, size_t biasCount, const UngappedPair *pairs, size_t pairCount, UngappedResult *results) {
    if (pairCount == 0) {
        return;
    }
    GPU_CHECK(cudaSetDevice(context->device));
    cudaStream_t stream = context->stream;
    const int alphabetSize = context->scoring.alphabetSize;
    int smCount = 0;
    GPU_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, context->device));
    int16_t *dBiases = static_cast<int16_t *>(context->biases.reserve(std::max<size_t>(1, biasCount) * sizeof(int16_t)));
    if (biasCount > 0) {
        GPU_CHECK(cudaMemcpyAsync(dBiases, biases, biasCount * sizeof(int16_t), cudaMemcpyHostToDevice, stream));
    }
    // setLetters left the codes of the letters
    const unsigned char *dCodes = static_cast<const unsigned char *>(context->letters.ptr);
    std::vector<ProfileQuery> &queries = context->hostQueries;
    std::vector<uint64_t> &pairProfiles = context->hostPairProfiles;
    std::vector<DiagonalItem> &items = context->hostItems;
    for (size_t first = 0; first < pairCount; first += UNGAPPED_ROUND_PAIRS) {
        size_t count = std::min(UNGAPPED_ROUND_PAIRS, pairCount - first);
        const UngappedPair *roundPairs = pairs + first;
        // a profile per run of pairs of a query
        queries.clear();
        pairProfiles.resize(count);
        items.clear();
        uint64_t profileBytes = 0;
        for (size_t p = 0; p < count; p++) {
            const UngappedPair &pair = roundPairs[p];
            if (queries.empty() || queries.back().codeOffset != pair.queryOffset) {
                ProfileQuery query;
                query.codeOffset = pair.queryOffset;
                query.profileOffset = profileBytes;
                query.length = pair.queryLength;
                query.pad = 0;
                queries.push_back(query);
                profileBytes += static_cast<uint64_t>(profileStride(pair.queryLength)) * (alphabetSize + 1);
            }
            pairProfiles[p] = queries.back().profileOffset;
            int start = std::max(pair.minDiag, -(pair.targetLength - 1));
            int endDiag = std::min(pair.maxDiag + 1, pair.queryLength);
            for (int d = start; d < endDiag; d += WARP_DIAGONALS) {
                DiagonalItem item = {static_cast<uint32_t>(p), d};
                items.push_back(item);
            }
        }
        UngappedPair *dPairs = static_cast<UngappedPair *>(context->pairs.reserve(count * sizeof(UngappedPair)));
        uint64_t *dPairProfiles = static_cast<uint64_t *>(context->pairProfiles.reserve(count * sizeof(uint64_t)));
        ProfileQuery *dQueries = static_cast<ProfileQuery *>(context->queries.reserve(queries.size() * sizeof(ProfileQuery)));
        uint32_t *dProfiles = static_cast<uint32_t *>(context->profiles.reserve(std::max<uint64_t>(4, profileBytes)));
        DiagonalItem *dItems = static_cast<DiagonalItem *>(context->items.reserve(std::max<size_t>(1, items.size()) * sizeof(DiagonalItem)));
        unsigned long long *dKeys = static_cast<unsigned long long *>(context->diagonals.reserve(count * sizeof(unsigned long long)));
        UngappedResult *dResults = static_cast<UngappedResult *>(context->results.reserve(count * sizeof(UngappedResult)));
        GPU_CHECK(cudaMemcpyAsync(dPairs, roundPairs, count * sizeof(UngappedPair), cudaMemcpyHostToDevice, stream));
        GPU_CHECK(cudaMemcpyAsync(dPairProfiles, pairProfiles.data(), count * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        GPU_CHECK(cudaMemcpyAsync(dQueries, queries.data(), queries.size() * sizeof(ProfileQuery), cudaMemcpyHostToDevice, stream));
        if (items.empty() == false) {
            GPU_CHECK(cudaMemcpyAsync(dItems, items.data(), items.size() * sizeof(DiagonalItem), cudaMemcpyHostToDevice, stream));
        }
        GPU_CHECK(cudaMemsetAsync(dKeys, 0, count * sizeof(unsigned long long), stream));
        profileKernel<<<queries.size(), 256, 0, stream>>>(dCodes, dQueries, context->deviceScoring, alphabetSize, dProfiles);
        GPU_CHECK(cudaGetLastError());
        if (items.empty() == false) {
            size_t blocks = std::min<size_t>((items.size() + DIAG_WARPS - 1) / DIAG_WARPS, static_cast<size_t>(smCount) * 32);
            bestDiagonalItemKernel<<<blocks, 32 * DIAG_WARPS, 0, stream>>>(dCodes, dPairs, dPairProfiles, dProfiles, dItems, items.size(), context->deviceScoring,
                                                                           alphabetSize, dKeys);
            GPU_CHECK(cudaGetLastError());
        }
        ungappedLaneKernel<<<(count + 127) / 128, 128, 0, stream>>>(dCodes, dBiases, dPairs, count, context->deviceScoring, dKeys, dResults);
        GPU_CHECK(cudaGetLastError());
        GPU_CHECK(cudaMemcpyAsync(results + first, dResults, count * sizeof(UngappedResult), cudaMemcpyDeviceToHost, stream));
        // the host vectors of the round are reused
        GPU_CHECK(cudaStreamSynchronize(stream));
    }
}

struct ExtendParams {
    int gapOpen;
    int gapExtend;
    int xDrop;
    int floorDistance;
};

struct ExtendJob {
    uint32_t pair;
    int32_t left;
    int32_t right;
};

// band classes: lanes per job (G) times cells per lane (C)
static const int EXTEND_CLASSES = 3;
static const int CLASS_WIDTH[EXTEND_CLASSES] = {16 * 9, 32 * 9, 32 * 17};
static const int MAX_GPU_WIDTH = 32 * 17;
// SwipeExtender doubles a band side up to this width, a wider band keeps the narrower result
static const int MAX_BAND_WIDTH = 4096;
static const int MAX_ROUNDS = 32;
static const int EXTEND_WARPS = 4;
static const unsigned int FULL_MASK = 0xffffffffu;
// trace: identities in the low 16 bits, length in the high 16 bits
static const uint32_t ONE_LENGTH = 1u << 16;
static const int MAX_TRACE_LENGTH = 65535;

struct ExtendQueue {
    int32_t count[MAX_ROUNDS + 1][EXTEND_CLASSES];
    int32_t fetched[MAX_ROUNDS + 1][EXTEND_CLASSES];
};

static int widthClass(int width) {
    for (int c = 0; c < EXTEND_CLASSES; c++) {
        if (width <= CLASS_WIDTH[c]) {
            return c;
        }
    }
    return -1;
}

__device__ __forceinline__ int deviceWidthClass(int width) {
    return (width <= 16 * 9) ? 0 : (width <= 32 * 9) ? 1 : (width <= 32 * 17) ? 2 : -1;
}

__device__ __forceinline__ uint32_t targetCell(const unsigned char *codes, const char *letters, int targetLength, bool backward, int column) {
    if (column < 0 || column >= targetLength) {
        return 0xff00u;
    }
    int pos = backward ? targetLength - 1 - column : column;
    return static_cast<uint32_t>(codes[pos]) | (static_cast<uint32_t>(static_cast<unsigned char>(letters[pos] & ~0x20)) << 8);
}

// pairs whose path traces could overflow 16 bits go to the CPU
__host__ __device__ inline bool isTraceSafe(const ExtendPair &pair, bool backward) {
    int rows = backward ? pair.seedQuery + 1 : pair.queryLength - pair.seedQuery;
    return rows + rows + MAX_BAND_WIDTH < MAX_TRACE_LENGTH;
}

__global__ void extendInitKernel(const ExtendPair *pairs, size_t pairCount, ExtendResult *results, bool backward) {
    size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (p >= pairCount || isTraceSafe(pairs[p], backward)) {
        return;
    }
    ExtendResult result = {};
    result.needsCpu = 1;
    results[p] = result;
}

// SwipeExtender::extendBand, G lanes per job and C band columns per lane, several jobs per warp.
// Scores are relative to a floor below the best. Per cell the trace (identities, length) of the path
// the CPU traceback takes is carried: H, F and E traces as the trace codes select them.
template <int G, int C, int MIN_BLOCKS>
__global__ void __launch_bounds__(32 * EXTEND_WARPS, MIN_BLOCKS) extendKernel(ExtendParams params, bool backward, const unsigned char *queryCodes, const int8_t *queryBiases,
                                                                  const char *queryLetters, const unsigned char *targetCodes, const char *targetLetters,
                                                                  const ExtendPair *pairs, const DeviceScoring *scoring, ExtendQueue *queue, int round, int jobClass,
                                                                  const ExtendJob *jobsIn, ExtendJob *jobsOut, size_t pairCount, ExtendResult *results) {
    __shared__ int8_t extendRows[32 * 32];
    __shared__ uint32_t otherTraces[EXTEND_WARPS][32 * C];
    __shared__ uint2 cellStates[EXTEND_WARPS][32 * C];
    for (int i = threadIdx.x; i < 32 * 32; i += blockDim.x) {
        extendRows[i] = scoring->extendRows[i];
    }
    __syncthreads();
    const int jobCount = queue->count[round][jobClass];
    int *fetchCounter = &queue->fetched[round][jobClass];
    const int lane = threadIdx.x & 31;
    const int segLane = lane % G;
    const int segBase = lane - segLane;
    const unsigned int segMask = (G == 32) ? FULL_MASK : (((1u << G) - 1) << segBase);
    uint32_t *xTraces = otherTraces[threadIdx.x / 32] + segBase * C;
    // per cell of the row: trace and score
    uint2 *states = cellStates[threadIdx.x / 32] + segBase * C;
    const int firstColumn = segLane * C;
    const int gapOpen = params.gapOpen;
    const int gapExtend = params.gapExtend;

    int H[C], F[C];
    uint32_t TH[C], TF[C], TC[C];
    ExtendJob job = {0, 0, 0};
    int width = 0, seedRow = 0, laneOffset = 0, columnBeginRows = 0, columnEndRows = 0, laneEnd = 0;
    int queryLength = 0, targetLength = 0;
    const unsigned char *qCodes = NULL;
    const int8_t *qBiases = NULL;
    const char *qLetters = NULL;
    const unsigned char *tCodes = NULL;
    const char *tLetters = NULL;
    int rise = 0, best = 0, floorScore = 0, bestRow = 0, bestColumn = 0, dropped = 0, i = 0;
    uint32_t bestTrace = 0;
    bool edgeLeft = false, edgeRight = false;
    bool active = false;
    bool exhausted = false;

    while (true) {
        bool needJob = (active == false) && (exhausted == false);
        while (__any_sync(FULL_MASK, needJob)) {
            int index = 0;
            if (needJob && segLane == 0) {
                index = atomicAdd(fetchCounter, 1);
            }
            index = __shfl_sync(FULL_MASK, index, segBase);
            if (needJob) {
                if (index >= jobCount) {
                    exhausted = true;
                    needJob = false;
                } else {
                    job = jobsIn[index];
                    const ExtendPair pair = pairs[job.pair];
                    width = job.left + job.right + 1;
                    queryLength = pair.queryLength;
                    targetLength = pair.targetLength;
                    seedRow = backward ? queryLength - 1 - pair.seedQuery : pair.seedQuery;
                    const int seedColumn = backward ? targetLength - 1 - pair.seedTarget : pair.seedTarget;
                    qCodes = queryCodes + pair.queryOffset;
                    qBiases = queryBiases + pair.queryOffset;
                    qLetters = queryLetters + pair.queryOffset;
                    tCodes = targetCodes + pair.targetOffset;
                    tLetters = targetLetters + pair.targetOffset;
                    laneOffset = seedColumn - seedRow - job.left;
                    columnBeginRows = seedRow + job.left;
                    columnEndRows = targetLength - laneOffset;
                    laneEnd = min(queryLength, columnEndRows);
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        H[c] = (firstColumn + c == job.left) ? params.floorDistance : 0;
                        F[c] = 0;
                        TH[c] = 0;
                        TF[c] = 0;
                        TC[c] = targetCell(tCodes, tLetters, targetLength, backward, seedRow + laneOffset + firstColumn + c);
                    }
                    rise = 0;
                    best = 0;
                    floorScore = -params.floorDistance;
                    bestRow = seedRow;
                    bestColumn = job.left;
                    bestTrace = 0;
                    dropped = 0;
                    edgeLeft = false;
                    edgeRight = false;
                    i = seedRow;
                    active = true;
                    needJob = false;
                    if (i >= laneEnd && segLane == 0) {
                        // no row: the seed cell result
                        ExtendResult result;
                        result.needsCpu = 0;
                        result.score = 0;
                        int column = bestRow + laneOffset + bestColumn;
                        result.queryPos = backward ? queryLength - 1 - bestRow : bestRow;
                        result.targetPos = backward ? targetLength - 1 - column : column;
                        result.identities = 0;
                        result.length = 0;
                        results[job.pair] = result;
                    }
                    if (i >= laneEnd) {
                        active = false;
                        needJob = true;
                    }
                }
            }
        }
        if (__any_sync(FULL_MASK, active) == false) {
            break;
        }
        const bool first = (i == seedRow);
        const int lo = first ? max(0, columnBeginRows - i) : 0;
        const int hi = min(width, columnEndRows - i);
        const int queryPos = backward ? queryLength - 1 - i : i;
        int bias = 0;
        int queryCode = 0;
        int queryLetter = 0;
        if (active) {
            bias = qBiases[queryPos];
            queryCode = qCodes[queryPos];
            queryLetter = static_cast<unsigned char>(qLetters[queryPos] & ~0x20);
        }
        const int8_t *row = extendRows + 32 * queryCode;
        const uint32_t queryMatch = static_cast<uint32_t>(queryLetter) << 8;
        // unmasked cells: lo <= k < hi
        const int maskBegin = lo - firstColumn;
        const unsigned int maskSpan = static_cast<unsigned int>(max(0, hi - lo));
        // the last row one column right
        int hfNext = __shfl_down_sync(FULL_MASK, H[0] | (F[0] << 16), 1, G);
        uint32_t thNext = __shfl_down_sync(FULL_MASK, TH[0], 1, G);
        uint32_t tfNext = __shfl_down_sync(FULL_MASK, TF[0], 1, G);
        if (segLane == G - 1) {
            hfNext = 0;
            thNext = 0;
            tfNext = 0;
        }
        int hp[C], f[C];
        uint32_t newTF[C], matchTrace[C];
        bool masked[C];
        // horizontal gap: E(k) = max(0, max over k' < k of hp(k') + k' gapExtend - gapOpen - (k - 1) gapExtend)
        int runA[C];
        int localA = INT_MIN / 2;
#pragma unroll
        for (int c = 0; c < C; c++) {
            const int k = firstColumn + c;
            int hAbove = (c + 1 < C) ? H[c + 1] : (hfNext & 0xffff);
            int fAbove = (c + 1 < C) ? F[c + 1] : (hfNext >> 16);
            uint32_t thAbove = (c + 1 < C) ? TH[c + 1] : thNext;
            uint32_t tfAbove = (c + 1 < C) ? TF[c + 1] : tfNext;
            const uint32_t cell = TC[c];
            int cellScore = row[cell & 0xff] + bias;
            int diag = (H[c] > rise) ? max(0, H[c] + cellScore - rise) : 0;
            int fo = max(0, hAbove - (gapOpen + rise));
            int fe = max(0, fAbove - (gapExtend + rise));
            f[c] = max(fo, fe);
            masked[c] = static_cast<unsigned int>(c - maskBegin) >= maskSpan;
            hp[c] = masked[c] ? 0 : max(diag, f[c]);
            newTF[c] = ((f[c] == fo) ? thAbove : tfAbove) + ONE_LENGTH;
            matchTrace[c] = TH[c] + ONE_LENGTH + (((cell & 0xff00u) == queryMatch) ? 1u : 0u);
            // a cell past the band is masked, hp is 0 there
            localA = max(localA, hp[c] + k * gapExtend);
            runA[c] = localA;
        }
        int scanA = localA;
#pragma unroll
        for (int offset = 1; offset < G; offset *= 2) {
            int other = __shfl_up_sync(FULL_MASK, scanA, offset, G);
            if (segLane >= offset) {
                scanA = max(scanA, other);
            }
        }
        int beforeA = __shfl_up_sync(FULL_MASK, scanA, 1, G);
        int hpLeft = __shfl_up_sync(FULL_MASK, hp[C - 1], 1, G);
        if (segLane == 0) {
            beforeA = INT_MIN / 2;
            hpLeft = 0;
        }
        int h[C];
        unsigned int fromEBits = 0, resetBits = 0;
        uint32_t X[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            const int k = firstColumn + c;
            int prefixA = (c == 0) ? beforeA : max(beforeA, runA[c - 1]);
            int E = max(0, prefixA - gapOpen - (k - 1) * gapExtend);
            int hpPrev = (c == 0) ? hpLeft : hp[c - 1];
            bool openE = (E == max(0, hpPrev - gapOpen));
            h[c] = masked[c] ? 0 : max(hp[c], E);
            fromEBits |= (h[c] == E) ? (1u << c) : 0u;
            X[c] = (h[c] == f[c]) ? newTF[c] : matchTrace[c];
            xTraces[k] = X[c];
            resetBits |= openE ? (1u << c) : 0u;
        }
        // E trace: X of the cell left of the last opening that does not continue an E path
        unsigned int fromELeft = __shfl_up_sync(FULL_MASK, fromEBits >> (C - 1), 1, G) & 1;
        if (segLane == 0) {
            fromELeft = 0;
        }
        resetBits &= ~((fromEBits << 1) | fromELeft);
        if (segLane == 0) {
            resetBits |= 1;
        }
        int localReset = (resetBits != 0) ? firstColumn + 31 - __clz(resetBits) : -1;
        unsigned int resetLanes = __ballot_sync(FULL_MASK, resetBits != 0) & segMask & ((1u << lane) - 1);
        int sourceLane = (resetLanes != 0) ? 31 - __clz(resetLanes) : lane;
        int beforeReset = __shfl_sync(FULL_MASK, localReset, sourceLane);
        if (resetLanes == 0) {
            beforeReset = -1;
        }
        __syncwarp();
        // best cell of the row: largest score, then the first column
        unsigned int rowKey = 0;
#pragma unroll
        for (int c = 0; c < C; c++) {
            const int k = firstColumn + c;
            unsigned int below = resetBits & ((2u << c) - 1);
            int r = (below != 0) ? firstColumn + 31 - __clz(below) : beforeReset;
            uint32_t base = (r >= 1) ? xTraces[r - 1] : 0;
            uint32_t trace = ((fromEBits >> c) & 1) ? base + static_cast<uint32_t>(k - r + 1) * ONE_LENGTH : X[c];
            H[c] = h[c];
            F[c] = masked[c] ? 0 : f[c];
            TH[c] = trace;
            TF[c] = newTF[c];
            states[k] = make_uint2(trace, static_cast<uint32_t>(h[c]));
            rowKey = max(rowKey, (static_cast<unsigned int>(h[c]) << 16) | static_cast<unsigned int>(0xffff - k));
        }
#pragma unroll
        for (int offset = G / 2; offset > 0; offset /= 2) {
            rowKey = max(rowKey, __shfl_xor_sync(FULL_MASK, rowKey, offset, G));
        }
        __syncwarp();
        int rowMax = static_cast<int>(rowKey >> 16);
        int rowPos = (rowMax != 0) ? 0xffff - static_cast<int>(rowKey & 0xffff) : 0;
        uint32_t rowTrace = (rowMax != 0) ? states[rowPos].x : 0;
        if (rowMax >= best) {
            bool better = rowMax > best || (i + rowPos < bestRow + bestColumn);
            if (better) {
                bestRow = i;
                bestColumn = rowPos;
                bestTrace = rowTrace;
            }
            best = rowMax;
        }
        const int edgeLeftValue = static_cast<int>(states[0].y);
        const int edgeRightValue = static_cast<int>(states[width - 1].y);
        int alive = max(max(0, best - params.xDrop), 1);
        edgeLeft = edgeLeft || edgeLeftValue >= alive;
        edgeRight = edgeRight || (hi == width && edgeRightValue >= alive);
        dropped = (alive > rowMax) ? dropped + 1 : 0;
        bool stop = dropped > 15 || rowMax == 0 || (edgeLeft && edgeRight) || i + 1 >= laneEnd;
        int nextRise = max(0, best - params.floorDistance);
        best -= nextRise;
        rise = nextRise;
        floorScore += nextRise;
        i++;
        // the band moves one column right per row
        uint32_t tcNext = __shfl_down_sync(FULL_MASK, TC[0], 1, G);
#pragma unroll
        for (int c = 0; c + 1 < C; c++) {
            TC[c] = TC[c + 1];
        }
        TC[C - 1] = tcNext;
        if (active && stop == false && segLane == G - 1) {
            TC[C - 1] = targetCell(tCodes, tLetters, targetLength, backward, i + laneOffset + G * C - 1);
        }
        if (active && stop) {
            active = false;
            if (segLane == 0) {
                ExtendResult result;
                result.needsCpu = 0;
                result.score = max(0, best + floorScore);
                int column = bestRow + laneOffset + bestColumn;
                result.queryPos = backward ? queryLength - 1 - bestRow : bestRow;
                result.targetPos = backward ? targetLength - 1 - column : column;
                result.identities = (result.score > 0) ? static_cast<int32_t>(bestTrace & 0xffff) : 0;
                result.length = (result.score > 0) ? static_cast<int32_t>(bestTrace >> 16) : 0;
                if (edgeLeft || edgeRight) {
                    ExtendJob wider = job;
                    wider.left *= edgeLeft ? 2 : 1;
                    wider.right *= edgeRight ? 2 : 1;
                    int widerWidth = wider.left + wider.right + 1;
                    if (widerWidth <= MAX_GPU_WIDTH) {
                        int widerClass = deviceWidthClass(widerWidth);
                        int slot = atomicAdd(&queue->count[round + 1][widerClass], 1);
                        jobsOut[widerClass * pairCount + slot] = wider;
                    } else if (widerWidth <= MAX_BAND_WIDTH) {
                        result.needsCpu = 1;
                    }
                }
                results[job.pair] = result;
            }
        }
    }
}

template <int G, int C, int MIN_BLOCKS>
static void launchExtend(int smCount, size_t maxJobs, const ExtendParams &params, bool backward, const unsigned char *queryCodes, const int8_t *queryBiases,
                         const char *queryLetters, const unsigned char *targetCodes, const char *targetLetters, const ExtendPair *pairs,
                         const DeviceScoring *scoring, ExtendQueue *queue, int round, int jobClass, const ExtendJob *jobsIn, ExtendJob *jobsOut, size_t pairCount,
                         ExtendResult *results, cudaStream_t stream) {
    const size_t jobsPerBlock = EXTEND_WARPS * (32 / G);
    size_t blocks = std::min<size_t>((maxJobs + jobsPerBlock - 1) / jobsPerBlock, static_cast<size_t>(smCount) * 8);
    extendKernel<G, C, MIN_BLOCKS><<<blocks, 32 * EXTEND_WARPS, 0, stream>>>(params, backward, queryCodes, queryBiases, queryLetters, targetCodes, targetLetters, pairs, scoring,
                                                                 queue, round, jobClass, jobsIn, jobsOut, pairCount, results);
    GPU_CHECK(cudaGetLastError());
}

// backward extensions of the forward ones that pass the filter, longest first
static const int ORDER_BUCKETS = 1024;

__device__ __forceinline__ bool passesForward(const ExtendResult &forward, const ExtendPair &pair, const ExtendFilter &filter) {
    if (forward.needsCpu || forward.score == 0) {
        return false;
    }
    // SmithWaterman::computeCov(0, end, length)
    float queryCoverage = static_cast<float>(min(static_cast<unsigned int>(pair.queryLength), static_cast<unsigned int>(forward.queryPos)) + 1)
                          / static_cast<float>(pair.queryLength);
    float targetCoverage = static_cast<float>(min(static_cast<unsigned int>(pair.targetLength), static_cast<unsigned int>(forward.targetPos)) + 1)
                           / static_cast<float>(pair.targetLength);
    return (filter.checkQuery == 0 || queryCoverage >= filter.coverage) && (filter.checkTarget == 0 || targetCoverage >= filter.coverage);
}

__device__ __forceinline__ int backwardBucket(const ExtendPair &pair) {
    return ORDER_BUCKETS - 1 - min((pair.seedQuery + 1) / 8, ORDER_BUCKETS - 1);
}

__global__ void selectBackwardKernel(const ExtendPair *pairs, size_t pairCount, const ExtendResult *forward, ExtendFilter filter, ExtendResult *backward,
                                     uint32_t *selected, int32_t *bucketCounts) {
    size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (p >= pairCount) {
        return;
    }
    const ExtendPair pair = pairs[p];
    ExtendResult result = {};
    uint32_t isSelected = 0;
    if (passesForward(forward[p], pair, filter)) {
        if (isTraceSafe(pair, true)) {
            isSelected = 1;
            atomicAdd(&bucketCounts[backwardBucket(pair)], 1);
        } else {
            result.needsCpu = 1;
        }
    }
    selected[p] = isSelected;
    backward[p] = result;
}

// one block: bucket starts, and the job count of round 0
__global__ void scanBucketsKernel(int32_t *bucketCounts, ExtendQueue *queue, int initialClass) {
    __shared__ int32_t sums[ORDER_BUCKETS];
    for (int b = threadIdx.x; b < ORDER_BUCKETS; b += blockDim.x) {
        sums[b] = bucketCounts[b];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t total = 0;
        for (int b = 0; b < ORDER_BUCKETS; b++) {
            int32_t count = sums[b];
            sums[b] = total;
            total += count;
        }
        queue->count[0][initialClass] = total;
    }
    __syncthreads();
    for (int b = threadIdx.x; b < ORDER_BUCKETS; b += blockDim.x) {
        bucketCounts[b] = sums[b];
    }
}

__global__ void scatterBackwardKernel(const ExtendPair *pairs, size_t pairCount, const uint32_t *selected, int side, int32_t *bucketStarts, ExtendJob *jobs) {
    size_t p = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (p >= pairCount || selected[p] == 0) {
        return;
    }
    int slot = atomicAdd(&bucketStarts[backwardBucket(pairs[p])], 1);
    ExtendJob job = {static_cast<uint32_t>(p), side, side};
    jobs[slot] = job;
}

struct ExtendBuffers {
    ExtendParams params;
    const unsigned char *queryCodes;
    const int8_t *queryBiases;
    const char *queryLetters;
    const unsigned char *targetCodes;
    const char *targetLetters;
    const ExtendPair *pairs;
    ExtendJob *jobs;
    ExtendQueue *queue;
    int smCount;
};

// the rounds of one direction: round 0 jobs are queued, a band with an edge within the X-drop doubles that side
static void runRounds(Context *context, const ExtendBuffers &buffers, bool backward, size_t pairCount, ExtendResult *dResults) {
    cudaStream_t stream = context->stream;
    const int side = context->scoring.bandSide;
    std::vector<std::pair<int, int>> sides(1, std::make_pair(side, side));
    for (int round = 0; round < MAX_ROUNDS && sides.empty() == false; round++) {
        bool hasClass[EXTEND_CLASSES] = {false, false, false};
        std::vector<std::pair<int, int>> next;
        for (size_t s = 0; s < sides.size(); s++) {
            int width = sides[s].first + sides[s].second + 1;
            hasClass[widthClass(width)] = true;
            std::pair<int, int> wider[3] = {std::make_pair(sides[s].first * 2, sides[s].second), std::make_pair(sides[s].first, sides[s].second * 2),
                                            std::make_pair(sides[s].first * 2, sides[s].second * 2)};
            for (int w = 0; w < 3; w++) {
                if (wider[w].first + wider[w].second + 1 <= MAX_GPU_WIDTH && std::find(next.begin(), next.end(), wider[w]) == next.end()) {
                    next.push_back(wider[w]);
                }
            }
        }
        ExtendJob *jobsIn = buffers.jobs + (round & 1) * EXTEND_CLASSES * pairCount;
        ExtendJob *jobsOut = buffers.jobs + ((round + 1) & 1) * EXTEND_CLASSES * pairCount;
        for (int c = 0; c < EXTEND_CLASSES; c++) {
            if (hasClass[c] == false) {
                continue;
            }
#define LAUNCH_CLASS(G, C, B)                                                                                                                       \
    launchExtend<G, C, B>(buffers.smCount, pairCount, buffers.params, backward, buffers.queryCodes, buffers.queryBiases, buffers.queryLetters,              \
                          buffers.targetCodes, buffers.targetLetters, buffers.pairs, context->deviceScoring, buffers.queue, round, c, jobsIn + c * pairCount, \
                          jobsOut, pairCount, dResults, stream)
            if (c == 0) {
                LAUNCH_CLASS(16, 9, 4);
            } else if (c == 1) {
                LAUNCH_CLASS(32, 9, 4);
            } else {
                LAUNCH_CLASS(32, 17, 2);
            }
#undef LAUNCH_CLASS
        }
        sides.swap(next);
    }
}

// uploads the sequences and pairs, queues round 0 of the forward extensions longest first
static ExtendBuffers prepareExtend(Context *context, bool backward, const unsigned char *queryCodes, const int8_t *queryBiases, const char *queryLetters,
                                   size_t queryBytes, const unsigned char *targetCodes, const char *targetLetters, size_t targetBytes, const ExtendPair *pairs,
                                   size_t pairCount, ExtendResult *dResults) {
    cudaStream_t stream = context->stream;
    const Scoring &scoring = context->scoring;
    ExtendBuffers buffers;
    buffers.params.gapOpen = scoring.gapOpen;
    buffers.params.gapExtend = scoring.gapExtend;
    buffers.params.xDrop = scoring.xDrop;
    buffers.params.floorDistance = scoring.floorDistance;
    GPU_CHECK(cudaDeviceGetAttribute(&buffers.smCount, cudaDevAttrMultiProcessorCount, context->device));
    unsigned char *dQueryCodes = static_cast<unsigned char *>(context->queryCodes.reserve(queryBytes));
    int8_t *dQueryBiases = static_cast<int8_t *>(context->queryBiases.reserve(queryBytes));
    char *dQueryLetters = static_cast<char *>(context->queryLetters.reserve(queryBytes));
    unsigned char *dTargetCodes = static_cast<unsigned char *>(context->targetCodes.reserve(targetBytes));
    char *dTargetLetters = static_cast<char *>(context->targetLetters.reserve(targetBytes));
    ExtendPair *dPairs = static_cast<ExtendPair *>(context->pairs.reserve(pairCount * sizeof(ExtendPair)));
    // jobs of a round and of the next one, per class
    ExtendJob *dJobs = static_cast<ExtendJob *>(context->order.reserve(2 * EXTEND_CLASSES * pairCount * sizeof(ExtendJob)));
    ExtendQueue *dQueue = static_cast<ExtendQueue *>(context->scratch.reserve(sizeof(ExtendQueue)));
    GPU_CHECK(cudaMemcpyAsync(dQueryCodes, queryCodes, queryBytes, cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dQueryBiases, queryBiases, queryBytes, cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dQueryLetters, queryLetters, queryBytes, cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dTargetCodes, targetCodes, targetBytes, cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dTargetLetters, targetLetters, targetBytes, cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dPairs, pairs, pairCount * sizeof(ExtendPair), cudaMemcpyHostToDevice, stream));
    buffers.queryCodes = dQueryCodes;
    buffers.queryBiases = dQueryBiases;
    buffers.queryLetters = dQueryLetters;
    buffers.targetCodes = dTargetCodes;
    buffers.targetLetters = dTargetLetters;
    buffers.pairs = dPairs;
    buffers.jobs = dJobs;
    buffers.queue = dQueue;
    const int side = scoring.bandSide;
    const int initialClass = widthClass(side + side + 1);
    std::vector<ExtendJob> &jobs = context->hostJobs;
    std::vector<uint32_t> &bucketStart = context->hostBuckets;
    bucketStart.assign(ORDER_BUCKETS + 1, 0);
    for (size_t p = 0; p < pairCount; p++) {
        int rows = backward ? pairs[p].seedQuery + 1 : pairs[p].queryLength - pairs[p].seedQuery;
        bucketStart[ORDER_BUCKETS - std::min(rows / 8, ORDER_BUCKETS - 1)]++;
    }
    for (int b = 0; b < ORDER_BUCKETS; b++) {
        bucketStart[b + 1] += bucketStart[b];
    }
    jobs.resize(pairCount);
    for (size_t p = 0; p < pairCount; p++) {
        int rows = backward ? pairs[p].seedQuery + 1 : pairs[p].queryLength - pairs[p].seedQuery;
        ExtendJob job = {static_cast<uint32_t>(p), side, side};
        jobs[bucketStart[ORDER_BUCKETS - 1 - std::min(rows / 8, ORDER_BUCKETS - 1)]++] = job;
    }
    size_t jobCount = 0;
    for (size_t j = 0; j < pairCount; j++) {
        if (isTraceSafe(pairs[jobs[j].pair], backward)) {
            jobs[jobCount++] = jobs[j];
        }
    }
    if (initialClass < 0) {
        jobCount = 0;
    }
    context->hostQueue.assign(sizeof(ExtendQueue), 0);
    ExtendQueue &hostQueue = *reinterpret_cast<ExtendQueue *>(context->hostQueue.data());
    if (initialClass >= 0) {
        hostQueue.count[0][initialClass] = static_cast<int32_t>(jobCount);
    }
    GPU_CHECK(cudaMemcpyAsync(dQueue, &hostQueue, sizeof(ExtendQueue), cudaMemcpyHostToDevice, stream));
    if (jobCount > 0) {
        GPU_CHECK(cudaMemcpyAsync(dJobs + std::max(0, initialClass) * pairCount, jobs.data(), jobCount * sizeof(ExtendJob), cudaMemcpyHostToDevice, stream));
    }
    extendInitKernel<<<(pairCount + 255) / 256, 256, 0, stream>>>(dPairs, pairCount, dResults, backward);
    GPU_CHECK(cudaGetLastError());
    return buffers;
}

void submitExtendPairs(Context *context, const unsigned char *queryCodes, const int8_t *queryBiases, const char *queryLetters, size_t queryBytes,
                       const unsigned char *targetCodes, const char *targetLetters, size_t targetBytes, const ExtendPair *pairs, size_t pairCount,
                       const ExtendFilter &filter) {
    context->submittedCount = pairCount;
    if (pairCount == 0) {
        return;
    }
    GPU_CHECK(cudaSetDevice(context->device));
    cudaStream_t stream = context->stream;
    ExtendResult *dForward = static_cast<ExtendResult *>(context->results.reserve(2 * pairCount * sizeof(ExtendResult)));
    ExtendResult *dBackward = dForward + pairCount;
    uint32_t *dSelected = static_cast<uint32_t *>(context->selected.reserve(pairCount * sizeof(uint32_t)));
    int32_t *dBuckets = static_cast<int32_t *>(context->buckets.reserve(ORDER_BUCKETS * sizeof(int32_t)));
    if (context->pinnedCount < 2 * pairCount) {
        if (context->pinnedResults != NULL) {
            GPU_CHECK(cudaFreeHost(context->pinnedResults));
        }
        context->pinnedCount = std::max(2 * pairCount, context->pinnedCount + context->pinnedCount / 2);
        GPU_CHECK(cudaMallocHost(&context->pinnedResults, context->pinnedCount * sizeof(ExtendResult)));
    }
    ExtendBuffers buffers = prepareExtend(context, false, queryCodes, queryBiases, queryLetters, queryBytes, targetCodes, targetLetters, targetBytes, pairs,
                                          pairCount, dForward);
    runRounds(context, buffers, false, pairCount, dForward);
    const int side = context->scoring.bandSide;
    const int initialClass = widthClass(side + side + 1);
    GPU_CHECK(cudaMemsetAsync(buffers.queue, 0, sizeof(ExtendQueue), stream));
    GPU_CHECK(cudaMemsetAsync(dBuckets, 0, ORDER_BUCKETS * sizeof(int32_t), stream));
    const unsigned int blocks = static_cast<unsigned int>((pairCount + 255) / 256);
    selectBackwardKernel<<<blocks, 256, 0, stream>>>(buffers.pairs, pairCount, dForward, filter, dBackward, dSelected, dBuckets);
    GPU_CHECK(cudaGetLastError());
    if (initialClass >= 0) {
        scanBucketsKernel<<<1, 256, 0, stream>>>(dBuckets, buffers.queue, initialClass);
        GPU_CHECK(cudaGetLastError());
        scatterBackwardKernel<<<blocks, 256, 0, stream>>>(buffers.pairs, pairCount, dSelected, side, dBuckets, buffers.jobs + initialClass * pairCount);
        GPU_CHECK(cudaGetLastError());
        runRounds(context, buffers, true, pairCount, dBackward);
    }
    GPU_CHECK(cudaMemcpyAsync(context->pinnedResults, dForward, 2 * pairCount * sizeof(ExtendResult), cudaMemcpyDeviceToHost, stream));
}

void waitExtendPairs(Context *context, ExtendResult *forward, ExtendResult *backward) {
    size_t pairCount = context->submittedCount;
    if (pairCount == 0) {
        return;
    }
    GPU_CHECK(cudaSetDevice(context->device));
    GPU_CHECK(cudaStreamSynchronize(context->stream));
    std::copy(context->pinnedResults, context->pinnedResults + pairCount, forward);
    std::copy(context->pinnedResults + pairCount, context->pinnedResults + 2 * pairCount, backward);
    context->submittedCount = 0;
}

// Member checks: the Smith-Waterman score and, over all alignments with that score, the ranges of their spans,
// identities and lengths. A range holds max << 16 | (65535 - min), so max merges both halves. A cell where H is 0
// also holds the empty alignment that starts at the next diagonal cell.
static const int MEMBER_ROWS = 4;
static const int MEMBER_PASS_ROWS = 32 * MEMBER_ROWS;
static const int MEMBER_WARPS = 8;
static const int MEMBER_NEG = -(1 << 28);
static const int MEMBER_RING = 128;

__device__ __forceinline__ uint32_t emptyRange(int position) {
    return (static_cast<uint32_t>(position) << 16) | static_cast<uint32_t>(65535 - position);
}

struct FullPolicy {
    static const int WORDS = 4;
    typedef MemberBounds Out;
    struct State {
        uint32_t query, target, identities, length;
    };
    typedef State Best;
    __device__ static State none() { return State{0u, 0u, 0u, 0u}; }
    __device__ static Best noneBest() { return none(); }
    __device__ static State select(bool take, const State &r) {
        return State{take ? r.query : 0u, take ? r.target : 0u, take ? r.identities : 0u, take ? r.length : 0u};
    }
    __device__ static State merge(const State &a, const State &b) {
        return State{__vmaxu2(a.query, b.query), __vmaxu2(a.target, b.target), __vmaxu2(a.identities, b.identities), __vmaxu2(a.length, b.length)};
    }
    __device__ static Best mergeBest(const Best &a, const Best &b) { return merge(a, b); }
    // 0 identities and length; adding 0xffff steps both halves by one
    __device__ static State empty(int row, int column) { return State{emptyRange(row), emptyRange(column), 0xffffu, 0xffffu}; }
    __device__ static void diagonal(State &r, bool identical) {
        r.identities += identical ? 0xffffu : 0u;
        r.length += 0xffffu;
    }
    __device__ static void gap(State &r) { r.length += 0xffffu; }
    // spans (end - start) of the alignments that end at the cell
    __device__ static Best cell(const State &r, int row, int column) {
        Best b;
        b.query = (static_cast<uint32_t>(static_cast<int>(r.query & 0xffffu) + row - 65535) << 16) | static_cast<uint32_t>(65535 - row + static_cast<int>(r.query >> 16));
        b.target = (static_cast<uint32_t>(static_cast<int>(r.target & 0xffffu) + column - 65535) << 16) | static_cast<uint32_t>(65535 - column + static_cast<int>(r.target >> 16));
        b.identities = r.identities;
        b.length = r.length;
        return b;
    }
    __device__ static State shuffleUp(const State &r) {
        return State{__shfl_up_sync(0xffffffffu, r.query, 1), __shfl_up_sync(0xffffffffu, r.target, 1), __shfl_up_sync(0xffffffffu, r.identities, 1),
                     __shfl_up_sync(0xffffffffu, r.length, 1)};
    }
    __device__ static Best shuffleXor(const Best &r, int offset) {
        return Best{__shfl_xor_sync(0xffffffffu, r.query, offset), __shfl_xor_sync(0xffffffffu, r.target, offset), __shfl_xor_sync(0xffffffffu, r.identities, offset),
                    __shfl_xor_sync(0xffffffffu, r.length, offset)};
    }
    __device__ static void store(const State &r, uint32_t *words, int stride) {
        words[0] = r.query;
        words[stride] = r.target;
        words[2 * stride] = r.identities;
        words[3 * stride] = r.length;
    }
    __device__ static State load(const uint32_t *words, int stride) { return State{words[0], words[stride], words[2 * stride], words[3 * stride]}; }
    __device__ static Out output(int score, const Best &r) {
        Out out;
        out.score = score;
        out.querySpanMax = static_cast<int32_t>(r.query >> 16);
        out.querySpanMin = 65535 - static_cast<int32_t>(r.query & 0xffffu);
        out.targetSpanMax = static_cast<int32_t>(r.target >> 16);
        out.targetSpanMin = 65535 - static_cast<int32_t>(r.target & 0xffffu);
        out.identitiesMax = static_cast<int32_t>(r.identities >> 16);
        out.identitiesMin = 65535 - static_cast<int32_t>(r.identities & 0xffffu);
        out.lengthMax = static_cast<int32_t>(r.length >> 16);
        out.lengthMin = 65535 - static_cast<int32_t>(r.length & 0xffffu);
        return out;
    }
};

// A warp aligns MEMBER_PASS_ROWS query rows per pass, lane l rows l * C to l * C + C - 1, and streams the target through
// its lanes. COOP: the warps of a block share a pair, warp w takes every MEMBER_WARPS-th pass and runs 64 columns behind
// warp w - 1, whose last row it reads from a shared ring. The last row of a round goes through global memory.
template <class P, int C, bool COOP>
__global__ void __launch_bounds__(32 * MEMBER_WARPS) memberKernel(const unsigned char *codes, const int8_t *biases, const MemberPair *pairs,
                                                                  const uint32_t *order, size_t pairCount, const DeviceScoring *scoring, int gapOpen,
                                                                  int gapExtend, uint32_t *boundary, const uint64_t *boundaryOffsets,
                                                                  typename P::Out *results) {
    typedef typename P::State State;
    typedef typename P::Best Best;
    // H, F and their states
    const int WORDS = 2 + 2 * P::WORDS;
    __shared__ int16_t matrix[32 * 32];
    // COOP: only the first warp reads the boundary and only the last one writes it
    __shared__ uint32_t inBuffer[COOP ? 1 : MEMBER_WARPS][WORDS][32];
    __shared__ uint32_t outBuffer[COOP ? 1 : MEMBER_WARPS][WORDS][32];
    __shared__ uint32_t ring[COOP ? MEMBER_WARPS - 1 : 1][WORDS][COOP ? MEMBER_RING : 1];
    __shared__ int warpScores[MEMBER_WARPS];
    __shared__ Best warpBests[MEMBER_WARPS];
    for (int k = threadIdx.x; k < 32 * 32; k += blockDim.x) {
        matrix[k] = scoring->subMatrix[k];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int buffer = COOP ? 0 : warp;
    const size_t job = COOP ? blockIdx.x : static_cast<size_t>(blockIdx.x) * MEMBER_WARPS + warp;
    if (COOP == false && job >= pairCount) {
        return;
    }
    const uint32_t pairId = order[job];
    const MemberPair pair = pairs[pairId];
    const int queryLength = pair.queryLength;
    const int targetLength = pair.targetLength;
    const unsigned char *query = codes + pair.queryOffset;
    const int8_t *queryBias = biases + pair.queryOffset;
    const unsigned char *target = codes + pair.targetOffset;
    uint32_t *columns = boundary + boundaryOffsets[pairId];
    const int group = COOP ? MEMBER_WARPS : 1;
    const int rank = COOP ? warp : 0;
    const int passes = (queryLength + MEMBER_PASS_ROWS - 1) / MEMBER_PASS_ROWS;
    const int rounds = (passes + group - 1) / group;
    const int chunks = (targetLength + 31 + 31) / 32;
    const int superSteps = chunks + 2 * (group - 1);

    int best = 0;
    Best bestState = P::noneBest();
    for (int round = 0; round < rounds; round++) {
        const int pass = round * group + rank;
        const bool hasPass = pass < passes;
        const int firstRow = pass * MEMBER_PASS_ROWS + lane * C;
        const bool readsBoundary = rank == 0 && round > 0;
        const bool readsRing = COOP && rank > 0;
        const bool writesBoundary = rank == group - 1 && round + 1 < rounds;
        const bool writesRing = COOP && rank < group - 1 && pass + 1 < passes;
        int rowCode[C];
        int rowBias[C];
        int h[C], e[C];
        State hs[C], es[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            int row = firstRow + c;
            bool inside = row < queryLength;
            rowCode[c] = inside ? query[row] : 0;
            rowBias[c] = inside ? queryBias[row] : 0;
            h[c] = 0;
            hs[c] = P::empty(row + 1, 0);
            e[c] = MEMBER_NEG;
            es[c] = P::none();
        }
        // the row above the lane's rows at the current column (up) and at the one before (diagonal)
        int upH = 0, upF = MEMBER_NEG;
        State upHs = P::none(), upFs = P::none();
        int diagH = 0;
        State diagHs = P::empty(firstRow, 0);
        int letter = 0;
        for (int superStep = 0; superStep < superSteps; superStep++) {
            const int chunk = superStep - 2 * rank;
            if (hasPass && chunk >= 0 && chunk < chunks) {
                const int base = chunk * 32;
                const int prefetchColumn = base + lane;
                const uint32_t letters = (prefetchColumn < targetLength) ? target[prefetchColumn] : 0u;
                if (readsBoundary) {
#pragma unroll
                    for (int w = 0; w < WORDS; w++) {
                        inBuffer[buffer][w][lane] = (prefetchColumn < targetLength) ? columns[static_cast<size_t>(w) * targetLength + prefetchColumn] : 0u;
                    }
                }
                __syncwarp();
                for (int t = 0; t < 32; t++) {
                    const int step = base + t;
                    const int fetched = __shfl_sync(FULL_MASK, letters, t);
                    if (lane == 0) {
                        letter = fetched;
                        if (readsBoundary) {
                            upH = static_cast<int>(inBuffer[buffer][0][t]);
                            upF = static_cast<int>(inBuffer[buffer][1][t]);
                            upHs = P::load(&inBuffer[buffer][2][t], 32);
                            upFs = P::load(&inBuffer[buffer][2 + P::WORDS][t], 32);
                        } else if (readsRing) {
                            const int slot = step & (MEMBER_RING - 1);
                            upH = static_cast<int>(ring[rank - 1][0][slot]);
                            upF = static_cast<int>(ring[rank - 1][1][slot]);
                            upHs = P::load(&ring[rank - 1][2][slot], MEMBER_RING);
                            upFs = P::load(&ring[rank - 1][2 + P::WORDS][slot], MEMBER_RING);
                        } else {
                            upH = 0;
                            upHs = P::empty(0, step + 1);
                            upF = MEMBER_NEG;
                            upFs = P::none();
                        }
                    }
                    const int column = step - lane;
                    const bool active = column >= 0 && column < targetLength;
                    int outH = upH, outF = upF;
                    State outHs = upHs, outFs = upFs;
                    if (active) {
                        int hUp = upH, fUp = upF;
                        State hUps = upHs, fUps = upFs;
                        int hDiag = diagH;
                        State hDiags = diagHs;
#pragma unroll
                        for (int c = 0; c < C; c++) {
                            const int row = firstRow + c;
                            // horizontal gap from the left cell
                            const int e1 = h[c] - gapOpen;
                            const int e2 = e[c] - gapExtend;
                            const int eNew = max(e1, e2);
                            State eNews = P::merge(P::select(e1 == eNew, hs[c]), P::select(e2 == eNew, es[c]));
                            P::gap(eNews);
                            // vertical gap from the cell above
                            const int f1 = hUp - gapOpen;
                            const int f2 = fUp - gapExtend;
                            const int fNew = max(f1, f2);
                            State fNews = P::merge(P::select(f1 == fNew, hUps), P::select(f2 == fNew, fUps));
                            P::gap(fNews);
                            const int d = hDiag + matrix[rowCode[c] * 32 + letter] + rowBias[c];
                            const int hNew = max(max(d, 0), max(eNew, fNew));
                            State ds = hDiags;
                            P::diagonal(ds, rowCode[c] == letter);
                            State hNews = P::merge(P::merge(P::select(d == hNew, ds), P::select(eNew == hNew, eNews)), P::select(fNew == hNew, fNews));
                            if (hNew == 0) {
                                hNews = P::merge(hNews, P::empty(row + 1, column + 1));
                            }
                            if (hNew >= best && hNew > 0 && row < queryLength) {
                                const Best b = P::cell(hNews, row, column);
                                bestState = (hNew > best) ? b : P::mergeBest(bestState, b);
                                best = hNew;
                            }
                            hDiag = h[c];
                            hDiags = hs[c];
                            h[c] = hNew;
                            hs[c] = hNews;
                            e[c] = eNew;
                            es[c] = eNews;
                            hUp = hNew;
                            hUps = hNews;
                            fUp = fNew;
                            fUps = fNews;
                        }
                        outH = hUp;
                        outF = fUp;
                        outHs = hUps;
                        outFs = fUps;
                        diagH = upH;
                        diagHs = upHs;
                    }
                    if (lane == 31 && active) {
                        if (writesRing) {
                            const int slot = column & (MEMBER_RING - 1);
                            ring[rank][0][slot] = static_cast<uint32_t>(outH);
                            ring[rank][1][slot] = static_cast<uint32_t>(outF);
                            P::store(outHs, &ring[rank][2][slot], MEMBER_RING);
                            P::store(outFs, &ring[rank][2 + P::WORDS][slot], MEMBER_RING);
                        }
                        if (writesBoundary) {
                            const int slot = column & 31;
                            outBuffer[buffer][0][slot] = static_cast<uint32_t>(outH);
                            outBuffer[buffer][1][slot] = static_cast<uint32_t>(outF);
                            P::store(outHs, &outBuffer[buffer][2][slot], 32);
                            P::store(outFs, &outBuffer[buffer][2 + P::WORDS][slot], 32);
                        }
                    }
                    const int lastColumn = step - 31;
                    if (writesBoundary && lastColumn >= 0 && lastColumn < targetLength && ((lastColumn & 31) == 31 || lastColumn == targetLength - 1)) {
                        __syncwarp();
                        const int flushColumn = (lastColumn & ~31) + lane;
                        if (flushColumn <= lastColumn) {
#pragma unroll
                            for (int w = 0; w < WORDS; w++) {
                                columns[static_cast<size_t>(w) * targetLength + flushColumn] = outBuffer[buffer][w][lane];
                            }
                        }
                        __syncwarp();
                    }
                    // next column: the row above comes from the previous lane
                    const int shiftedH = __shfl_up_sync(FULL_MASK, outH, 1);
                    const int shiftedF = __shfl_up_sync(FULL_MASK, outF, 1);
                    const State shiftedHs = P::shuffleUp(outHs);
                    const State shiftedFs = P::shuffleUp(outFs);
                    const int shiftedLetter = __shfl_up_sync(FULL_MASK, letter, 1);
                    if (lane > 0) {
                        upH = shiftedH;
                        upF = shiftedF;
                        upHs = shiftedHs;
                        upFs = shiftedFs;
                        letter = shiftedLetter;
                    }
                }
            }
            if (COOP) {
                __syncthreads();
            }
        }
        if (COOP) {
            __syncthreads();
        } else {
            __syncwarp();
        }
    }
    // best score over the lanes and the states of the lanes that reach it
    int warpBest = best;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        warpBest = max(warpBest, __shfl_xor_sync(FULL_MASK, warpBest, offset));
    }
    Best r = (best == warpBest && warpBest > 0) ? bestState : P::noneBest();
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        r = P::mergeBest(r, P::shuffleXor(r, offset));
    }
    if (COOP) {
        if (lane == 0) {
            warpScores[warp] = warpBest;
            warpBests[warp] = r;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int blockBest = 0;
            for (int w = 0; w < MEMBER_WARPS; w++) {
                blockBest = max(blockBest, warpScores[w]);
            }
            Best merged = P::noneBest();
            for (int w = 0; w < MEMBER_WARPS; w++) {
                if (warpScores[w] == blockBest && blockBest > 0) {
                    merged = P::mergeBest(merged, warpBests[w]);
                }
            }
            results[pairId] = P::output(blockBest, merged);
        }
    } else if (lane == 0) {
        results[pairId] = P::output(warpBest, r);
    }
}

void setMemberCodes(Context *context, const unsigned char *codes, size_t codeBytes, const int8_t *biases, size_t biasBytes) {
    GPU_CHECK(cudaSetDevice(context->device));
    unsigned char *dCodes = static_cast<unsigned char *>(context->memberCodes.reserve(std::max<size_t>(codeBytes, 1)));
    int8_t *dBiases = static_cast<int8_t *>(context->memberBiases.reserve(std::max<size_t>(biasBytes, 1)));
    GPU_CHECK(cudaMemcpyAsync(dCodes, codes, codeBytes, cudaMemcpyHostToDevice, context->stream));
    GPU_CHECK(cudaMemcpyAsync(dBiases, biases, biasBytes, cudaMemcpyHostToDevice, context->stream));
}

// one-pass pairs a warp each, the others a block each, longest first
template <class P>
static void runMembers(Context *context, const MemberPair *pairs, size_t pairCount, typename P::Out *results) {
    if (pairCount == 0) {
        return;
    }
    GPU_CHECK(cudaSetDevice(context->device));
    cudaStream_t stream = context->stream;
    std::vector<uint32_t> &order = context->hostMemberOrder;
    order.resize(pairCount);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [pairs](uint32_t a, uint32_t b) {
        bool singleA = pairs[a].queryLength <= MEMBER_PASS_ROWS;
        bool singleB = pairs[b].queryLength <= MEMBER_PASS_ROWS;
        if (singleA != singleB) {
            return singleB;
        }
        uint64_t cellsA = static_cast<uint64_t>(pairs[a].queryLength) * pairs[a].targetLength;
        uint64_t cellsB = static_cast<uint64_t>(pairs[b].queryLength) * pairs[b].targetLength;
        return cellsA != cellsB ? cellsA > cellsB : a < b;
    });
    size_t multiCount = 0;
    while (multiCount < pairCount && pairs[order[multiCount]].queryLength > MEMBER_PASS_ROWS) {
        multiCount++;
    }
    const int words = 2 + 2 * P::WORDS;
    std::vector<uint64_t> &offsets = context->hostMemberBoundaryOffsets;
    offsets.resize(pairCount);
    uint64_t boundaryWords = 0;
    for (size_t i = 0; i < pairCount; i++) {
        offsets[i] = boundaryWords;
        if (pairs[i].queryLength > MEMBER_PASS_ROWS) {
            boundaryWords += static_cast<uint64_t>(words) * pairs[i].targetLength;
        }
    }
    MemberPair *dPairs = static_cast<MemberPair *>(context->memberPairs.reserve(pairCount * sizeof(MemberPair)));
    uint32_t *dOrder = static_cast<uint32_t *>(context->memberOrder.reserve(pairCount * sizeof(uint32_t)));
    uint32_t *dBoundary = static_cast<uint32_t *>(context->memberBoundary.reserve(std::max<uint64_t>(boundaryWords, 1) * sizeof(uint32_t)));
    uint64_t *dOffsets = static_cast<uint64_t *>(context->memberBoundaryOffsets.reserve(pairCount * sizeof(uint64_t)));
    typename P::Out *dResults = static_cast<typename P::Out *>(context->memberResults.reserve(pairCount * sizeof(typename P::Out)));
    GPU_CHECK(cudaMemcpyAsync(dPairs, pairs, pairCount * sizeof(MemberPair), cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dOrder, order.data(), pairCount * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    GPU_CHECK(cudaMemcpyAsync(dOffsets, offsets.data(), pairCount * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
    const unsigned char *dCodes = static_cast<const unsigned char *>(context->memberCodes.ptr);
    const int8_t *dBiases = static_cast<const int8_t *>(context->memberBiases.ptr);
    int gapOpen = context->scoring.memberGapOpen;
    int gapExtend = context->scoring.memberGapExtend;
    if (multiCount > 0) {
        memberKernel<P, MEMBER_ROWS, true><<<multiCount, 32 * MEMBER_WARPS, 0, stream>>>(dCodes, dBiases, dPairs, dOrder, multiCount, context->deviceScoring,
                                                                                         gapOpen, gapExtend, dBoundary, dOffsets, dResults);
        GPU_CHECK(cudaGetLastError());
    }
    size_t singleCount = pairCount - multiCount;
    if (singleCount > 0) {
        size_t blocks = (singleCount + MEMBER_WARPS - 1) / MEMBER_WARPS;
        memberKernel<P, MEMBER_ROWS, false><<<blocks, 32 * MEMBER_WARPS, 0, stream>>>(dCodes, dBiases, dPairs, dOrder + multiCount, singleCount,
                                                                                      context->deviceScoring, gapOpen, gapExtend, dBoundary, dOffsets, dResults);
        GPU_CHECK(cudaGetLastError());
    }
    GPU_CHECK(cudaMemcpyAsync(results, dResults, pairCount * sizeof(typename P::Out), cudaMemcpyDeviceToHost, stream));
    GPU_CHECK(cudaStreamSynchronize(stream));
}

void memberBounds(Context *context, const MemberPair *pairs, size_t pairCount, MemberBounds *results) {
    runMembers<FullPolicy>(context, pairs, pairCount, results);
}

}
