#ifndef MMSEQS_GPULINALIGN_H
#define MMSEQS_GPULINALIGN_H

#include <cstddef>
#include <cstdint>

// GPU versions of the align2clust ungapped lanes, SWIPE seed extensions and member checks, with the CPU results
namespace GpuLinAlign {

struct Context;

struct Scoring {
    int alphabetSize;
    // letter to code
    unsigned char aa2num[256];
    // subMatrix[a][b], a * 32 + b
    int16_t subMatrix[32 * 32];
    // SwipeExtender score rows, query letter * 32 + target letter
    int8_t extendRows[32 * 32];
    int gapOpen;
    int gapExtend;
    int xDrop;
    int floorDistance;
    int bandSide;
    // Matcher gap costs of the member checks
    int memberGapOpen;
    int memberGapExtend;
};

Context *create(int device, const Scoring &scoring);
void destroy(Context *context);
int deviceCount();
// global memory of a device in bytes
size_t deviceMemory(int device);

// best diagonal (BlockAligner::computeBestDiagonal) and ungapped lane on it (ungappedAlignTargets)
struct UngappedPair {
    uint64_t queryOffset;
    uint64_t targetOffset;
    uint64_t biasOffset;
    int32_t queryLength;
    int32_t targetLength;
    int32_t minDiag;
    int32_t maxDiag;
};

struct UngappedResult {
    int32_t diagonal;
    int32_t laneLength;
    // SHRT_MAX if the 16 bit lane saturates
    int32_t maxScore;
    int32_t start;
    int32_t end;
};

// the fetched entries, the sequences of the ungapped calls that follow
void setLetters(Context *context, const char *letters, size_t letterBytes);
// pairs: offsets into the letters, biases: the query composition bias
void ungapped(Context *context, const int16_t *biases, size_t biasCount, const UngappedPair *pairs, size_t pairCount, UngappedResult *results);

// one direction of SwipeExtender::extendBanded
struct ExtendPair {
    uint64_t queryOffset;
    uint64_t targetOffset;
    int32_t queryLength;
    int32_t targetLength;
    // forward positions
    int32_t seedQuery;
    int32_t seedTarget;
};

struct ExtendResult {
    int32_t score;
    // forward: end positions, backward: start positions
    int32_t queryPos;
    int32_t targetPos;
    int32_t identities;
    int32_t length;
    // 1: the band has to grow, align on the CPU
    int32_t needsCpu;
};

// forward extensions, then the backward ones of the pairs whose forward score is positive and whose forward end
// covers coverage of the checked sequences; the other backward results are 0 (needsCpu if the forward one passes)
struct ExtendFilter {
    float coverage;
    int32_t checkQuery;
    int32_t checkTarget;
};

// submit returns while the GPU aligns, its inputs can change after it; wait returns the results
void submitExtendPairs(Context *context, const unsigned char *queryCodes, const int8_t *queryBiases, const char *queryLetters, size_t queryBytes,
                       const unsigned char *targetCodes, const char *targetLetters, size_t targetBytes, const ExtendPair *pairs, size_t pairCount,
                       const ExtendFilter &filter);
void waitExtendPairs(Context *context, ExtendResult *forward, ExtendResult *backward);

// member check: query and target codes at offsets into the codes of setMemberCodes, the query biases at the same
// offsets into its biases; both shorter than 65535
struct MemberPair {
    uint64_t queryOffset;
    uint64_t targetOffset;
    int32_t queryLength;
    int32_t targetLength;
};

// the Smith-Waterman score and, over all alignments with that score, the ranges of their spans (end - start),
// identities and lengths
struct MemberBounds {
    int32_t score;
    int32_t querySpanMin, querySpanMax;
    int32_t targetSpanMin, targetSpanMax;
    int32_t identitiesMin, identitiesMax;
    int32_t lengthMin, lengthMax;
};

void setMemberCodes(Context *context, const unsigned char *codes, size_t codeBytes, const int8_t *biases, size_t biasBytes);
void memberBounds(Context *context, const MemberPair *pairs, size_t pairCount, MemberBounds *results);

}

#endif
