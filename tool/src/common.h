// TesseraBin - shared declarations
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static const int TNF_DIM = 136;  // canonical tetranucleotide count
extern uint8_t g_ch4[256];      // 4-mer code -> canonical channel

struct Params {
    int threads = 8;
    // length gates
    double min_len_seed = 2500.0;   // contigs used to build the graph
    double min_len_bin = 1200.0;
    double mlb_adapt = 1100.0;
    double mlb_ramp = 0.12;     // short-base fraction that fully lowers the floor  // floor for well assembled inputs (0 disables adapting)    // contigs allowed in a final bin at all
    size_t min_bin_bp = 200000;     // clusters below this are dissolved/merged
    int min_bin_ctg = 3;
    // linkage (read pairs from the supplied BAMs)
    int nodep_seed = 1;       // 1: contigs without depth may be graph nodes
    int nodep_assign = 1;     // 1: place contigs without depth on composition alone
    int link_min_mapq = 20;
    double link_min_len = 800;
    double hub_frac = 0.25;      // partner-count penalty for repeat hubs
    double link_saturate = 8.0;  // links that saturate one pair's weight
    double link_rescue_min = 1.2;
    double link_rescue_minlen = 800;
    double link_rescue_tnf_slack = 9.0;
    int link_min_count = 2;
    double link_bonus = 1.0;     // strength of link support in edge weights
    double link_merge_min = 4;   // total link weight that earns merge credit
    double link_credit = 1.0;    // how much link evidence relaxes the merge BIC
    bool use_links = true;
    // feature weighting
    double w_tnf = 1.0;
    double w_cov = 1.0;
    double lev_cap = 0.30;   // ceiling on the abundance share of the depth block
    int lev_adapt = 1;       // 1: split the depth block by available information
    double w_level = 0.25;   // absolute coverage level inside the cov block
    double w_disp = 0.25;    // coverage dispersion inside the cov block
    int pca_dim = 0;         // fixed composition dims (0 = use the variance rule)
    double pca_var = 0.95;   // share of composition variance to keep
    int pca_min = 12;
    int pca_max = 80;
    double sig_exp = 0.5;      // sharpening of the neighbour-shared variance   // minimum retained fraction of a dimension
    int pcfilt = 2;            // 0 off, 1 plateau-only Wiener, 2 plateau + k-mer noise
    double noise_gain = 1.0;   // scale of the k-mer sampling noise used by the PC filter
    double shrink = 220.0;   // pseudo-counts (k-mer units) for TNF smoothing
    // graph
    int knn_k = 15;
    int snn_k = 12;
    double sigma = 1.0;      // gaussian width on rank-normalised distance
    double res = 1.0;         // louvain resolution (the ensemble and the size adaptation scale this)
    double res_adapt = 1.0;  // >0: scale the resolution with the graph size
    int ensemble = 3;        // number of Louvain resolutions combined by consensus
    double ens_floor = 0.25;
    double floor_t = 0.055;  // minimum local composition scale
    double floor_c = 0.075;  // minimum local coverage scale
    double cov_cap = 0.55;   // per-sample cap on the coverage distance (Huber)
    double edge_min = 0.03;  // edge weight cut
    double scale_q = 0.6;    // neighbour quantile used for the local scales
    double snn_floor = 0.30;  // weight of edges with no shared neighbours
    int max_seeds = 400000;
    // assignment / refinement
    double accept_slack = 0.05;  // absolute slack on the acceptance radius
    double accept_mult = 2.6;    // median member distance multiplier
    double margin = 0.02;        // required best-vs-second distance margin
    int trim_maha = 1;       // 1: variance-aware trim, 0: robust distance trim
    double trim_k = 3.0;         // purity trim: multiple of the global median distance
    double noise_k = 1.2;        // length allowance on the acceptance radius
    int refine_rounds = 3;
    int n_cells = 384;           // k-means cells used to prune centroid search
    int probe_cells = 8;         // cells searched per contig
    int merge_cells = 384;      // cells used for merge candidates
    int merge_probe = 6;        // cells searched per cluster when proposing merges       // cells used for merge candidates
    int var_prior = 6;           // pseudo-clusters for variance shrinkage
    double var_floor = 0.010;
    double var_floor_extra = 0.30;  // floor for level/dispersion dims    // min variance as a fraction of the pooled one
    double merge_max_wd = 0.0;   // whitened merge limit (0 = use the block rules below)   // whitened (scale-free) merge candidate limit
    double merge_max_gap = 0.6;
    double merge_max_tnf = 1.20;  // composition-block gap allowed when merging  // max centroid distance considered for merging
    double bic_lambda = 2.5;     // BIC penalty strength for merges
    double split_lambda = 4.0;   // BIC penalty strength for splits
    int min_split_ctg = 10;      // smallest cluster considered for splitting
    double split_gap = 0.0;     // separation / internal radius required to split
    double split_f = 8.0;        // multiple of d_shape required by the split T^2 test
};

struct Dataset {
    int n = 0;
    std::vector<std::string> name;
    std::vector<int64_t> len;
    std::vector<int32_t> gc;
    std::vector<int32_t> amb;
    std::vector<int32_t> bcnt;  // n x 4 counts of A,C,G,T
    std::vector<float> tnf;      // n x TNF_DIM raw canonical counts
    int nsamp = 0;
    std::string sample_dir;      // directory of the manifest (for BAMs)
    std::vector<std::string> bam_paths;
    std::unordered_map<std::string, int> nameIdx;
    std::vector<float> dmean;    // n x nsamp
    std::vector<float> dvar;     // n x nsamp
    std::vector<int8_t> hasdep;  // n
};

// tiny open-addressing hash map used for read-pair linkage
struct FlatMap {
    std::vector<uint64_t> k;
    std::vector<uint32_t> v;
    size_t sz = 0, cap = 0, mask = 0;
    void rehash(size_t c);
    void reserve(size_t n);
    void insert_add(uint64_t key, uint32_t add);
    uint32_t get(uint64_t key) const;
};
uint64_t pairkey(int a, int b);
void collect_links(Dataset &ds, const Params &P, FlatMap &out);

// ---- util ----
extern double g_t0;
double now_s();
void logmsg(const char *fmt, ...);
void init_isa();

// cosine-friendly dot product (runtime dispatched)
float dotp(const float *a, const float *b, int d);
// C[r][j] += scale * sum_k A[r][k] * Bt[k][j]
void score_tile(const float *A, const float *Bt, int nr, int nc, int d, float scale, float *C);

// symmetric eigendecomposition (Jacobi); evals ascending order
void jacobi_eigen(std::vector<float> &a, int n, std::vector<float> &w);

// ---- stages ----
void read_fasta(const std::string &path, Dataset &ds, const Params &P);
void read_depth(const std::string &path, Dataset &ds, const Params &P);
void read_bams(const std::string &path, Dataset &ds);

struct Model {
    int nb = 0, d = 0;
    std::vector<float> mu;
    std::vector<float> var;
    std::vector<double> lsv;
    std::vector<double> n2;
    std::vector<int32_t> cnt;
    std::vector<int64_t> bp;
    std::vector<double> mdist;
    std::vector<double> thr;
    std::vector<double> thrC;   // composition-only acceptance radius (no-depth contigs)
};

struct Feat {
    int n = 0, dt = 0, dc = 0, d = 0;
    int drel = 0;  // coverage dims that carry the differential profile
    float tscale = 1.f;
    std::vector<float> T;    // n x dt composition (PCA of standardized TNF)
    std::vector<float> Cv;   // n x dc coverage
    std::vector<float> X;    // n x d combined, weighted and scaled
    std::vector<float> level;   // n   mean log2 depth
    std::vector<float> gcfrac;  // n
    std::vector<char> seed;     // n   usable for graph building
    std::vector<char> nodep;    // n   no usable depth information at all
};

void build_features(const Dataset &ds, const Params &P, Feat &F);

struct LinkData {
    int n = 0;
    std::vector<int64_t> ptr;
    std::vector<int32_t> tgt;
    std::vector<int32_t> deg;
    std::vector<float> w;
    double total = 0;
    bool empty() const { return tgt.empty(); }
};
void build_links(Dataset &ds, const Params &P, const FlatMap &raw, LinkData &L);
void cluster_link_weights(const LinkData &L, const std::vector<int32_t> &lab, FlatMap &out);
void link_votes(const LinkData &L, const std::vector<int32_t> &lab, std::vector<int64_t> &row,
                std::vector<int32_t> &col, std::vector<float> &val);
int link_rescue(const LinkData &L, const Feat &F, const Dataset &ds, const Model &M,
                const Params &P, std::vector<int32_t> &lab, int nb);



// robust distance: composition Euclidean + trimmed coverage distance
double rdist(const Feat &F, const float *xi, const float *xj, const Params &P);

// k nearest neighbours (exact, blocked) over the given rows of F.X
void knn_search(const Feat &F, const std::vector<int32_t> &rows, int k,
                std::vector<int32_t> &nbr, std::vector<float> &dsq);
void knn_search_mat(const float *XM, int d, const std::vector<int32_t> &rows, int k,
                    std::vector<int32_t> &nbr, std::vector<float> &dsq);

void build_knn_graph(const Feat &F, const std::vector<int32_t> &seeds, const Params &P,
                     const FlatMap *lk, std::vector<int32_t> &row, std::vector<int32_t> &col,
                     std::vector<double> &w, std::vector<float> &ddist);

void fit_model(const Feat &F, const Dataset &ds, const std::vector<int32_t> &lab, int nb,
               const Params &P, Model &M);
int refine_trim(const Feat &F, const Dataset &ds, const Model &M, const Params &P,
                std::vector<int32_t> &lab);
int refine_assign(const Feat &F, const Dataset &ds, const Model &M, const Params &P,
                  std::vector<int32_t> &lab);
int refine_merge(const Feat &F, const Dataset &ds, Model &M, const Params &P,
                 const FlatMap *lkW, std::vector<int32_t> &lab, int &nb);
int refine_split(const Feat &F, const Dataset &ds, Model &M, const Params &P,
                 std::vector<int32_t> &lab, int &nb);
void louvain(int n, const std::vector<int32_t> &row, const std::vector<int32_t> &col,
             const std::vector<double> &w, double res, std::vector<int32_t> &com);
