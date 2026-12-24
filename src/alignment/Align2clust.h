#ifndef ALIGN2CLUST_H
#define ALIGN2CLUST_H

#include "GpuLinAlign.h"
#include "Parameters.h"
#include "Matcher.h"
#include "DBReader.h"
#include "SubstitutionMatrix.h"
#include "BlockAligner.h"
#include "SwipeAligner.h"
#include "MMseqsNode.h"
#include "Util.h"
#include <atomic>
#include <string>
#include <vector>

// 8 bit floor distance, protein SWIPE does not prune
static const int PROTEIN_FLOOR_DISTANCE = 222;

struct SetCoverCandidate {
    DBLocalId representativeId;
    size_t memberCount;
    size_t memberOffset;
};

struct SetCoverComparator {
    bool operator()(const SetCoverCandidate& a, const SetCoverCandidate& b) const {
        if (a.memberCount < b.memberCount) {
            return true;
        }
        if (b.memberCount < a.memberCount) {
            return false;
        }
        if (a.representativeId < b.representativeId) {
            return true;
        }
        if (b.representativeId < a.representativeId) {
            return false;
        }
        return false;
    }
};

typedef std::atomic<DBLocalId> ClusterAssignment;

struct AlignmentScoring {
    bool isNucleotide;
    int seqType;
    BaseMatrix *subMat;
    SubstitutionMatrix::FastMatrix fastMatrix;
    SwipeAligner::BiasTable biasTable;
    int gapOpen;
    int gapExtend;
    // cost of the first gap residue, includes gapExtend for nucleotides as in ksw2
    int alignerGapOpen;
    float scorePerColThreshold;
    EvalueComputation evaluer;
    // nucleotides: the final X-drop of blastn, 100 bits
    int xDrop;
    // X-drop floor, as blastn
    int floorDistance;
    // twice one past the longest gap within the X-drop
    int bandSide;
    size_t memoryLimit;
    int threads;

    AlignmentScoring(const Parameters &par, size_t dbResidues, int dbtype);

    ~AlignmentScoring() {
        delete[] fastMatrix.matrix;
        delete[] fastMatrix.matrixData;
        delete subMat;
    }
};

// SWIPE member alignments
struct SwipeBatch {
    SwipeAligner aligner;
    EvalueComputation &evaluer;
    bool isQueryInitialized;
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<int> laneLengths;
    std::vector<int> diagonals;
    std::vector<int> columnEnds;
    std::vector<int> minScores;
    std::vector<s_align> aligns;
    std::vector<std::string> backtraces;
    std::vector<size_t> entries;
    std::vector<size_t> gapped;

    SwipeBatch(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen)
        : aligner(scoring.subMat, &scoring.biasTable, maxSeqLen, par.compBiasCorrection && scoring.isNucleotide == false, scoring.alignerGapOpen, scoring.gapExtend),
          evaluer(scoring.evaluer), isQueryInitialized(false) {}

    void startRep() {
        isQueryInitialized = false;
    }

    void clear() {
        gapped.clear();
        sequences.clear();
        offsets.clear();
        lengths.clear();
    }

    void release() {
        std::vector<unsigned char>().swap(sequences);
        std::vector<size_t>().swap(offsets);
        std::vector<const unsigned char *>().swap(targets);
        std::vector<int>().swap(lengths);
        std::vector<int>().swap(laneLengths);
        std::vector<int>().swap(diagonals);
        std::vector<int>().swap(columnEnds);
        std::vector<int>().swap(minScores);
        std::vector<s_align>().swap(aligns);
        std::vector<std::string>().swap(backtraces);
        std::vector<size_t>().swap(entries);
        std::vector<size_t>().swap(gapped);
        aligner.release();
    }

    void add(const Sequence &sequence) {
        offsets.push_back(sequences.size());
        sequences.insert(sequences.end(), sequence.numSequence, sequence.numSequence + sequence.L);
        lengths.push_back(sequence.L);
    }

    // start in 16 bit, most members saturate 8 bit
    void select(size_t count) {
        targets.resize(count);
        diagonals.resize(count);
        aligns.resize(count);
        for (size_t i = 0; i < count; i++) {
            targets[i] = sequences.data() + offsets[entries[i]];
            aligns[i].word = 1;
        }
    }

    void setQuery(Sequence &query) {
        if (isQueryInitialized == false) {
            aligner.initQuery(&query);
            isQueryInitialized = true;
        }
    }
};

// SWIPE target extensions
struct SwipeTargets {
    SwipeExtender extender;
    EvalueComputation &evaluer;
    DBKeyType repKey;
    bool isQueryInitialized;
    size_t queryId;
    std::vector<DBKeyType> repKeys;
    std::vector<char> repSeqData;
    std::vector<size_t> repOffsets;
    std::vector<int> repLengths;
    std::vector<bool> repIsReverse;
    std::vector<size_t> queryIds;
    std::vector<unsigned char> sequences;
    std::vector<size_t> offsets;
    std::vector<const unsigned char *> targets;
    std::vector<int> lengths;
    std::vector<s_align> aligns;
    std::string backtraceData;
    std::vector<SwipeExtender::Backtrace> backtraces;
    std::vector<DBKeyType> targetKeys;
    std::vector<char> seqData;
    std::vector<const char *> targetSequences;
    std::vector<int> seedQueries;
    std::vector<int> seedTargets;
    std::vector<s_align> backAligns;
    std::vector<SwipeExtender::Backtrace> backBacktraces;
    std::string gappedBacktrace;
    bool isReverseQueryInitialized;
    size_t reverseQueryId;
    bool isReverse;
    int xDrop;
    int bandSide;
    GpuLinAlign::Context *gpu;
    // targets submitted to the GPU and not yet completed
    size_t gpuCount;
    std::vector<char> gpuQueryLetters;
    std::vector<GpuLinAlign::ExtendPair> gpuPairs;
    std::vector<GpuLinAlign::ExtendResult> gpuForward;
    std::vector<GpuLinAlign::ExtendResult> gpuBackward;
    std::vector<size_t> gpuBackwardIds;
    std::vector<size_t> gpuCpuIds;

    SwipeTargets(AlignmentScoring &scoring)
        : extender(scoring.subMat, scoring.alignerGapOpen, scoring.gapExtend, scoring.floorDistance, scoring.memoryLimit, scoring.threads),
          evaluer(scoring.evaluer), repKey(0), isQueryInitialized(false), queryId(0), isReverseQueryInitialized(false), reverseQueryId(0),
          isReverse(false), xDrop(scoring.xDrop), bandSide(scoring.bandSide), gpu(NULL), gpuCount(0) {}

    void addTarget(Sequence &query, const int16_t *queryBias, Sequence &target, DBKeyType targetKey, int seedQuery, int seedTarget) {
        if (isQueryInitialized == false) {
            queryId = extender.addQuery(&query, queryBias);
            repKeys.push_back(repKey);
            repOffsets.push_back(repSeqData.size());
            const char *queryData = BlockAligner::getIdentityData(&query);
            repSeqData.insert(repSeqData.end(), queryData, queryData + query.L);
            repLengths.push_back(query.L);
            repIsReverse.push_back(isReverse);
            isQueryInitialized = true;
        }
        queryIds.push_back(queryId);
        offsets.push_back(sequences.size());
        sequences.insert(sequences.end(), target.numSequence, target.numSequence + target.L);
        lengths.push_back(target.L);
        targetKeys.push_back(targetKey);
        const char *targetData = BlockAligner::getIdentityData(&target);
        seqData.insert(seqData.end(), targetData, targetData + target.L);
        seedQueries.push_back(seedQuery);
        seedTargets.push_back(seedTarget);
    }

    void clearTargets() {
        extender.clearQueries();
        isQueryInitialized = false;
        isReverseQueryInitialized = false;
        repKeys.clear();
        repSeqData.clear();
        repOffsets.clear();
        repLengths.clear();
        repIsReverse.clear();
        queryIds.clear();
        sequences.clear();
        offsets.clear();
        lengths.clear();
        targetKeys.clear();
        seqData.clear();
        seedQueries.clear();
        seedTargets.clear();
    }

    void release() {
        clearTargets();
        std::vector<DBKeyType>().swap(repKeys);
        std::vector<char>().swap(repSeqData);
        std::vector<size_t>().swap(repOffsets);
        std::vector<int>().swap(repLengths);
        std::vector<bool>().swap(repIsReverse);
        std::vector<size_t>().swap(queryIds);
        std::vector<unsigned char>().swap(sequences);
        std::vector<size_t>().swap(offsets);
        std::vector<const unsigned char *>().swap(targets);
        std::vector<int>().swap(lengths);
        std::vector<s_align>().swap(aligns);
        std::string().swap(backtraceData);
        std::vector<SwipeExtender::Backtrace>().swap(backtraces);
        std::vector<DBKeyType>().swap(targetKeys);
        std::vector<char>().swap(seqData);
        std::vector<const char *>().swap(targetSequences);
        std::vector<int>().swap(seedQueries);
        std::vector<int>().swap(seedTargets);
        std::vector<s_align>().swap(backAligns);
        std::vector<SwipeExtender::Backtrace>().swap(backBacktraces);
        std::string().swap(gappedBacktrace);
        extender.release();
    }

    void startRep(DBKeyType key) {
        repKey = key;
        isQueryInitialized = false;
        isReverseQueryInitialized = false;
    }

    // reverse complement as a second query
    void swapStrand() {
        std::swap(queryId, reverseQueryId);
        std::swap(isQueryInitialized, isReverseQueryInitialized);
        isReverse = !isReverse;
    }
};

struct SwipeSeed {
    DBLocalId targetId;
    int seedQuery;
    int seedTarget;
};

struct NucleotideAligners {
    Sequence reverseQuery;
    BlockAligner reverseBlockAligner;
    int strandCount;
    bool isReverseQueryMapped;
    bool reverseBlockAlignerInitialized;
    std::string reverseQuerySeqBuffer;

    NucleotideAligners(const Parameters &par, AlignmentScoring &scoring, size_t maxSeqLen, int strandCount)
        : reverseQuery(maxSeqLen, Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, 0, false, par.compBiasCorrection),
          reverseBlockAligner(Parameters::DBTYPE_NUCLEOTIDES, scoring.subMat, &scoring.fastMatrix, &scoring.biasTable,
                              &scoring.evaluer, par.compBiasCorrection, -scoring.alignerGapOpen, -scoring.gapExtend,
                              scoring.memoryLimit, scoring.threads),
          strandCount(strandCount), isReverseQueryMapped(false), reverseBlockAlignerInitialized(false) {}

    void startRep(bool isSameRep = false) {
        isReverseQueryMapped = isReverseQueryMapped && isSameRep;
        reverseBlockAlignerInitialized = false;
    }

    void mapReverseQuery(Sequence &query);
};

// CD-HIT short word filter, above --min-seq-id 2/3
struct ShortWordFilter {
    static const int WORD_LENGTH = 3;
    static const int SHARE_SCALE = 1 << 16;
    std::vector<uint64_t> queryWords;
    DBKeyType queryKey;
    // share of the words times SHARE_SCALE rounded down, 0 turns the filter off
    int minWordShare;
    double minTargetCoverage;
    double minQueryCoverage;

    ShortWordFilter(const Parameters &par, bool isNucleotide);
    bool canPass(Sequence &query, const char *data, size_t length);
};

// ungapped alignment of several targets in SIMD lanes
struct UngappedLanes {
    // longer pairs alias diagonals modulo 2^16
    static const size_t MAX_PAIR_LENGTH = 65536;
    const Parameters &par;
    const AlignmentScoring &scoring;
    BlockAligner &blockAligner;
    Sequence &query;
    Sequence *targets[BlockAligner::UNGAPPED_LANES];
    std::string sequences[BlockAligner::UNGAPPED_LANES];
    size_t targetIndices[BlockAligner::UNGAPPED_LANES];
    int diagonals[BlockAligner::UNGAPPED_LANES];
    BlockAligner::UngappedAln_res results[BlockAligner::UNGAPPED_LANES];
    ShortWordFilter shortWordFilter;
    size_t count;
    // target indices below end were added or skipped
    size_t end;

    UngappedLanes(const Parameters &par, const AlignmentScoring &scoring, BlockAligner &blockAligner, Sequence &query, size_t maxSeqLen);
    ~UngappedLanes();

    void clear(size_t index) {
        count = 0;
        end = index;
    }

    bool isFull() const {
        return count == BlockAligner::UNGAPPED_LANES;
    }

    void add(size_t index, size_t id, DBKeyType key, const char *data, size_t length, int diagonal);
    void align();
    // NULL if the target index has no lane
    Sequence *find(size_t index, int &diagonal, const BlockAligner::UngappedAln_res *&result);
    // for targets that add() skipped
    bool canPass(const char *data, size_t length);
};

struct KeyBits;

struct MemberCheck {
    size_t targetId;
    short startDiagonal;
    std::vector<DBKeyType> memberKeys;
    // filled by linfinity
    std::vector<const char *> memberData;
    std::vector<size_t> order;
    std::vector<size_t> memberIds;
    std::vector<int> lengths;
    std::vector<std::string> records;
    std::string targetRecord;
    std::vector<unsigned char> isLaneMember;
    size_t nextMember;
    bool isPassing;
};

struct MemberChecks {
    std::vector<MemberCheck> checks;
    size_t checkCount;
    std::vector<size_t> gappedMemberChecks;
    std::vector<size_t> gappedMemberBatchIndices;
    SwipeBatch *swipeMembers;
    bool isMemberCheckDeferred;
    SwipeTargets *swipeTargets;
    std::vector<size_t> extendedMemberChecks;
    std::vector<size_t> gappedMembers;
    std::vector<ClusterPair> extendedPairs;
    std::vector<Matcher::result_t> extendedResults;
    std::vector<size_t> openMembers;
    NucleotideAligners *nucleotideAligners;
    const AlignmentScoring &scoring;
    const KeyBits *memberKeyBits;
    bool blockAlignerInitialized;
    // member Smith-Waterman on the GPU: the codes and biases of the batch's reps, kept over its rounds, the codes of
    // the members of a round, and one entry per member
    GpuLinAlign::Context *gpu;
    std::vector<unsigned char> gpuRepCodes;
    std::vector<int8_t> gpuRepBiases;
    std::vector<size_t> gpuRepOffsets;
    std::vector<int> gpuRepLengths;
    std::vector<unsigned char> gpuCodes;
    std::vector<unsigned char> gpuUpload;
    std::vector<int8_t> gpuBiasScratch;
    std::vector<GpuLinAlign::MemberPair> gpuPairs;
    std::vector<GpuLinAlign::MemberBounds> gpuBounds;
    std::vector<size_t> gpuReps;
    std::vector<size_t> gpuChecks;
    std::vector<size_t> gpuMembers;
    // SIZE_MAX: too long for the GPU
    std::vector<size_t> gpuPairIds;
    // entries the bounds do not decide, in rep order
    std::vector<size_t> gpuUndecided;

    MemberChecks(const AlignmentScoring &scoring, SwipeBatch *swipeMembers, bool isMemberCheckDeferred, SwipeTargets *swipeTargets = NULL, NucleotideAligners *nucleotideAligners = NULL,
                 const KeyBits *memberKeyBits = NULL)
        : checkCount(0), swipeMembers(swipeMembers), isMemberCheckDeferred(isMemberCheckDeferred), swipeTargets(swipeTargets), nucleotideAligners(nucleotideAligners),
          scoring(scoring), memberKeyBits(memberKeyBits), blockAlignerInitialized(false), gpu(NULL) {}

    void resetGpuReps(size_t repCount) {
        gpuRepCodes.clear();
        gpuRepBiases.clear();
        gpuRepOffsets.assign(repCount, SIZE_MAX);
        gpuRepLengths.assign(repCount, 0);
    }

    void clearGpuMembers() {
        gpuCodes.clear();
        gpuPairs.clear();
        gpuReps.clear();
        gpuChecks.clear();
        gpuMembers.clear();
        gpuPairIds.clear();
        gpuUndecided.clear();
    }

    MemberCheck &addCheck(size_t targetId, short startDiagonal) {
        if (checkCount == checks.size()) {
            checks.emplace_back();
        }
        MemberCheck &check = checks[checkCount++];
        check.targetId = targetId;
        check.startDiagonal = startDiagonal;
        check.memberKeys.clear();
        check.memberData.clear();
        check.targetRecord.clear();
        check.isLaneMember.clear();
        return check;
    }

    void release() {
        std::vector<MemberCheck>().swap(checks);
        checkCount = 0;
        std::vector<size_t>().swap(gappedMemberChecks);
        std::vector<size_t>().swap(gappedMemberBatchIndices);
        std::vector<size_t>().swap(extendedMemberChecks);
        std::vector<size_t>().swap(gappedMembers);
        std::vector<ClusterPair>().swap(extendedPairs);
        std::vector<Matcher::result_t>().swap(extendedResults);
        std::vector<size_t>().swap(openMembers);
        std::vector<unsigned char>().swap(gpuRepCodes);
        std::vector<int8_t>().swap(gpuRepBiases);
        std::vector<size_t>().swap(gpuRepOffsets);
        std::vector<int>().swap(gpuRepLengths);
        std::vector<unsigned char>().swap(gpuCodes);
        std::vector<unsigned char>().swap(gpuUpload);
        std::vector<int8_t>().swap(gpuBiasScratch);
        std::vector<GpuLinAlign::MemberPair>().swap(gpuPairs);
        std::vector<GpuLinAlign::MemberBounds>().swap(gpuBounds);
        std::vector<size_t>().swap(gpuReps);
        std::vector<size_t>().swap(gpuChecks);
        std::vector<size_t>().swap(gpuMembers);
        std::vector<size_t>().swap(gpuPairIds);
        std::vector<size_t>().swap(gpuUndecided);
    }
};

// member SW on the GPU: the rep's codes and composition bias once per batch, then the members of a round; the members
// that the score and the ranges over all optimal alignments decide pass or fail the check, the others go to the CPU
void addGpuMemberRep(const Parameters &par, MemberChecks &memberChecks, const Sequence &query, size_t rep);
void addGpuMember(MemberChecks &memberChecks, const Sequence &element, size_t rep, size_t check, size_t member);
void alignGpuMembers(const Parameters &par, MemberChecks &memberChecks);

void appendAlignmentResult(std::string &alnResultBuffer, const Matcher::result_t &result, bool addBacktrace);
void alignMembersSwipe(const Parameters &par, Matcher &matcher, bool &matcherInitialized, MemberChecks &memberChecks, Sequence &query, Sequence &element,
                       DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords);
bool canCoverMember(const Parameters &par, int queryLength, int memberLength);
bool isSwipeLaneMember(size_t position, size_t memberCount);
void prepareMemberChecks(const Parameters &par, Sequence &query, DBReader<DBKeyType> *cluSeqDbr, bool withRecords, MemberChecks &memberChecks, size_t checkBegin, size_t checkEnd);
bool alignNextMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                      DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords, MemberChecks &memberChecks,
                      size_t checkBegin, size_t checkEnd, size_t batchSize);
void alignClusterMembers(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, bool &matcherInitialized, Sequence &query, Sequence &element,
                         DBReader<DBKeyType> *cluSeqDbr, unsigned int swMode, unsigned int threadIdx, bool withRecords,
                         MemberChecks &memberChecks);
bool alignTarget(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, Sequence &query, Sequence &target,
                 const AlignmentScoring &scoring, int &diagonal, const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result,
                 SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds = NULL, bool isExactDiagonal = false,
                 const BlockAligner::UngappedAln_res *ungappedResult = NULL);
bool alignReverseTarget(const Parameters &par, NucleotideAligners &nucleotideAligners, Sequence &query, Sequence &target, const AlignmentScoring &scoring, int &diagonal,
                        const ClusterAssignment *assignedCluster, size_t targetId, Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds,
                        bool isExactDiagonal = false);
bool alignTargetStrands(const Parameters &par, BlockAligner &blockAligner, bool &blockAlignerInitialized, NucleotideAligners *nucleotideAligners, Sequence &query, Sequence &target,
                        const AlignmentScoring &scoring, int &diagonal, bool alignForward, bool alignReverse, const ClusterAssignment *assignedCluster, size_t targetId,
                        Matcher::result_t *result, SwipeTargets *swipeTargets, std::vector<SwipeSeed> *swipeSeeds, bool isExactDiagonal = false,
                        const BlockAligner::UngappedAln_res *ungappedResult = NULL);
bool checkSwipeExtensions(const Parameters &par, SwipeTargets &swipeTargets, size_t i, Matcher::result_t &result);
// minDiag and maxDiag of the best diagonal scan
bool getCoverableDiagonals(const Parameters &par, int queryLength, int targetLength, int &minDiag, int &maxDiag);
GpuLinAlign::Scoring createGpuScoring(const AlignmentScoring &scoring, const SwipeExtender &extender);
// accepts the GPU extensions, moves the targets the CPU has to extend to the front and returns their count
size_t extendTargetsGpu(const Parameters &par, SwipeTargets &swipeTargets, size_t count, std::vector<ClusterPair> &pairs);
void submitTargetsGpu(const Parameters &par, SwipeTargets &swipeTargets, size_t count);
size_t completeTargetsGpu(const Parameters &par, SwipeTargets &swipeTargets, size_t count, std::vector<ClusterPair> &pairs);
int align2clustLinfinity(Parameters &par);

// keeps the targets whose rep and target are not assigned, returns their count
template <typename Assigned>
size_t compactSwipeTargets(SwipeTargets &swipeTargets, const Assigned &isAssigned) {
    size_t count = 0;
    for (size_t i = 0; i < swipeTargets.targetKeys.size(); i++) {
        if (isAssigned(swipeTargets.repKeys[swipeTargets.queryIds[i]]) || isAssigned(swipeTargets.targetKeys[i])) {
            continue;
        }
        swipeTargets.queryIds[count] = swipeTargets.queryIds[i];
        swipeTargets.offsets[count] = swipeTargets.offsets[i];
        swipeTargets.lengths[count] = swipeTargets.lengths[i];
        swipeTargets.seedQueries[count] = swipeTargets.seedQueries[i];
        swipeTargets.seedTargets[count] = swipeTargets.seedTargets[i];
        swipeTargets.targetKeys[count] = swipeTargets.targetKeys[i];
        count++;
    }
    if (count == 0) {
        return 0;
    }
    swipeTargets.targets.resize(count);
    swipeTargets.targetSequences.resize(count);
    swipeTargets.aligns.resize(count);
    swipeTargets.backtraceData.clear();
    swipeTargets.backtraces.resize(count);
    for (size_t i = 0; i < count; i++) {
        swipeTargets.targets[i] = swipeTargets.sequences.data() + swipeTargets.offsets[i];
        swipeTargets.targetSequences[i] = swipeTargets.seqData.data() + swipeTargets.offsets[i];
    }
    return count;
}

void extendSwipeTargets(const Parameters &par, SwipeTargets &swipeTargets, size_t count, std::vector<ClusterPair> &pairs, std::vector<Matcher::result_t> *results);

template <typename Assigned>
void alignTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, const Assigned &isAssigned, std::vector<ClusterPair> &pairs,
                       std::vector<Matcher::result_t> *results = NULL) {
    size_t count = compactSwipeTargets(swipeTargets, isAssigned);
    if (count == 0) {
        return;
    }
    if (swipeTargets.gpu != NULL && results == NULL && par.addBacktrace == false) {
        count = extendTargetsGpu(par, swipeTargets, count, pairs);
        if (count == 0) {
            return;
        }
    }
    extendSwipeTargets(par, swipeTargets, count, pairs, results);
}

// alignTargetsSwipe on the GPU in two steps, the thread works on between them
template <typename Assigned>
void submitTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, const Assigned &isAssigned) {
    swipeTargets.gpuCount = compactSwipeTargets(swipeTargets, isAssigned);
    if (swipeTargets.gpuCount > 0) {
        submitTargetsGpu(par, swipeTargets, swipeTargets.gpuCount);
    }
}

void completeTargetsSwipe(const Parameters &par, SwipeTargets &swipeTargets, std::vector<ClusterPair> &pairs);

template <typename MapRep>
void alignMemberChecksSwipe(const Parameters &par, BlockAligner &blockAligner, Matcher &matcher, Sequence &query, Sequence &element, DBReader<DBKeyType> *cluSeqDbr,
                            unsigned int swMode, unsigned int threadIdx, MemberChecks &memberChecks, const std::vector<size_t> &repMemberCheckOffsets,
                            const std::vector<DBKeyType> &repKeys, const MapRep &mapRep, bool withRecords = false) {
    SwipeTargets &swipeTargets = *memberChecks.swipeTargets;
    SwipeBatch &swipeMembers = *memberChecks.swipeMembers;
    bool matcherInitialized = false;
    if (memberChecks.gpu != NULL) {
        memberChecks.resetGpuReps(repKeys.size());
    }
    for (size_t batchSize = 1; ; batchSize *= 2) {
        bool hasOpenCheck = false;
        memberChecks.extendedMemberChecks.clear();
        memberChecks.gappedMembers.clear();
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            bool repHasOpenCheck = (batchSize == 1);
            for (size_t g = repMemberCheckOffsets[rep]; g < repMemberCheckOffsets[rep + 1]; g++) {
                repHasOpenCheck = repHasOpenCheck || (memberChecks.checks[g].isPassing && memberChecks.checks[g].nextMember < memberChecks.checks[g].memberKeys.size());
            }
            if (repHasOpenCheck == false) {
                continue;
            }
            mapRep(query, blockAligner, repKeys[rep]);
            if (memberChecks.nucleotideAligners != NULL) {
                memberChecks.nucleotideAligners->startRep();
            }
            if (batchSize == 1) {
                prepareMemberChecks(par, query, cluSeqDbr, withRecords, memberChecks, repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1]);
            }
            swipeTargets.startRep(repKeys[rep]);
            hasOpenCheck = alignNextMembers(par, blockAligner, matcher, matcherInitialized, query, element, cluSeqDbr, swMode, threadIdx, withRecords, memberChecks,
                                            repMemberCheckOffsets[rep], repMemberCheckOffsets[rep + 1], batchSize) || hasOpenCheck;
        }
        if (hasOpenCheck == false) {
            break;
        }
        memberChecks.extendedPairs.clear();
        memberChecks.extendedResults.clear();
        alignTargetsSwipe(par, swipeTargets, [](DBKeyType) { return false; }, memberChecks.extendedPairs, withRecords ? &memberChecks.extendedResults : NULL);
        swipeTargets.clearTargets();
        for (size_t i = 0; i < memberChecks.extendedPairs.size(); i++) {
            size_t gapped = memberChecks.extendedPairs[i].memberKey;
            // a nucleotide member can pass on both strands
            if (withRecords && memberChecks.gappedMembers[gapped] != SIZE_MAX) {
                MemberCheck &check = memberChecks.checks[memberChecks.extendedMemberChecks[gapped]];
                memberChecks.extendedResults[i].dbKey = check.memberKeys[memberChecks.gappedMembers[gapped]];
                appendAlignmentResult(check.records[memberChecks.gappedMembers[gapped]], memberChecks.extendedResults[i], par.addBacktrace);
            }
            memberChecks.gappedMembers[gapped] = SIZE_MAX;
        }
        bool isGpuMembers = memberChecks.gpu != NULL && memberChecks.nucleotideAligners == NULL && withRecords == false;
        if (isGpuMembers) {
            memberChecks.clearGpuMembers();
            size_t gapped = 0;
            for (size_t rep = 0; rep < repKeys.size(); rep++) {
                for (; gapped < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[gapped] < repMemberCheckOffsets[rep + 1]; gapped++) {
                    size_t i = memberChecks.gappedMembers[gapped];
                    size_t g = memberChecks.extendedMemberChecks[gapped];
                    const MemberCheck &check = memberChecks.checks[g];
                    if (i == SIZE_MAX || check.isPassing == false) {
                        continue;
                    }
                    if (memberChecks.gpuRepOffsets[rep] == SIZE_MAX) {
                        mapRep(query, blockAligner, repKeys[rep]);
                        addGpuMemberRep(par, memberChecks, query, rep);
                    }
                    element.mapSequence(check.memberIds[i], check.memberKeys[i], check.memberData.empty() ? cluSeqDbr->getData(check.memberIds[i], threadIdx) : check.memberData[i], check.lengths[i]);
                    addGpuMember(memberChecks, element, rep, g, i);
                }
            }
        }
        if (isGpuMembers && memberChecks.gpuReps.empty() == false) {
            alignGpuMembers(par, memberChecks);
        }
        size_t gapped = 0;
        size_t undecided = 0;
        for (size_t rep = 0; rep < repKeys.size(); rep++) {
            swipeMembers.clear();
            memberChecks.gappedMemberChecks.clear();
            // on the GPU only the undecided members are left, else all members that passed their seed extension
            for (; isGpuMembers ? (undecided < memberChecks.gpuUndecided.size() && memberChecks.gpuReps[memberChecks.gpuUndecided[undecided]] == rep)
                                : (gapped < memberChecks.extendedMemberChecks.size() && memberChecks.extendedMemberChecks[gapped] < repMemberCheckOffsets[rep + 1]);
                 isGpuMembers ? undecided++ : gapped++) {
                size_t i = isGpuMembers ? memberChecks.gpuMembers[memberChecks.gpuUndecided[undecided]] : memberChecks.gappedMembers[gapped];
                size_t g = isGpuMembers ? memberChecks.gpuChecks[memberChecks.gpuUndecided[undecided]] : memberChecks.extendedMemberChecks[gapped];
                const MemberCheck &check = memberChecks.checks[g];
                if (i == SIZE_MAX || check.isPassing == false) {
                    continue;
                }
                DBKeyType elementKey = check.memberKeys[i];
                size_t elementId = check.memberIds[i];
                element.mapSequence(elementId, elementKey, check.memberData.empty() ? cluSeqDbr->getData(elementId, threadIdx) : check.memberData[i], check.lengths[i]);
                swipeMembers.add(element);
                swipeMembers.gapped.push_back(i);
                memberChecks.gappedMemberChecks.push_back(g);
            }
            if (swipeMembers.gapped.empty()) {
                continue;
            }
            mapRep(query, blockAligner, repKeys[rep]);
            if (memberChecks.nucleotideAligners != NULL) {
                memberChecks.nucleotideAligners->startRep();
            }
            swipeMembers.startRep();
            matcherInitialized = false;
            alignMembersSwipe(par, matcher, matcherInitialized, memberChecks, query, element, cluSeqDbr, swMode, threadIdx, withRecords);
        }
    }
}

#endif
