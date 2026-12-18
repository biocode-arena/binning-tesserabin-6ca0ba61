// TesseraBin - main pipeline
#include "common.h"

#include <omp.h>

#include <random>

static double envd(const char *k, double def) {
    const char *v = getenv(k);
    return v ? atof(v) : def;
}
static int envi(const char *k, int def) {
    const char *v = getenv(k);
    return v ? atoi(v) : def;
}

static void usage() {
    fprintf(stderr, "usage: tessera contigs.fna depth.tsv bams|-. out.tsv threads\n");
    exit(2);
}

// relabel clusters densely, dropping empty ones
static int relabel(std::vector<int32_t> &lab, int nb) {
    std::vector<int32_t> cid(nb, -1);
    int nxt = 0;
    for (size_t i = 0; i < lab.size(); i++) {
        int l = lab[i];
        if (l < 0) continue;
        if (cid[l] < 0) cid[l] = nxt++;
        lab[i] = cid[l];
    }
    return nxt;
}

int main(int argc, char **argv) {
    g_t0 = now_s();
    if (argc == 2 && strcmp(argv[1], "--probe") == 0) {
        init_isa();
        return 0;
    }
    if (argc < 6) usage();
    Params P;
    P.threads = atoi(argv[5]);
    if (P.threads < 1) P.threads = 1;
    omp_set_num_threads(P.threads);
    init_isa();

    P.w_tnf = envd("TB_WTNF", P.w_tnf);
    P.w_cov = envd("TB_WCOV", P.w_cov);
    P.w_level = envd("TB_WLEVEL", P.w_level);
    P.w_disp = envd("TB_WDISP", P.w_disp);
    P.pca_dim = envi("TB_PCA", P.pca_dim);
    P.pca_var = envd("TB_PCAVAR", P.pca_var);
    P.pca_max = envi("TB_PCAMAX", P.pca_max);
    P.knn_k = envi("TB_K", P.knn_k);
    P.snn_k = envi("TB_SNNK", P.snn_k);
    P.res = envd("TB_RES", P.res);
    P.min_len_seed = envd("TB_MINLEN", P.min_len_seed);
    P.min_len_bin = envd("TB_MINLENBIN", P.min_len_bin);
    P.mlb_adapt = envd("TB_MLBADAPT", P.mlb_adapt);
    P.mlb_ramp = envd("TB_MLBRAMP", P.mlb_ramp);
    P.max_seeds = envi("TB_MAXSEEDS", P.max_seeds);
    P.sigma = envd("TB_SIGMA", P.sigma);
    P.shrink = envd("TB_SHRINK", P.shrink);
    P.noise_gain = envd("TB_NOISEG", P.noise_gain);
    P.pcfilt = envi("TB_PCFILT", P.pcfilt);
    P.margin = envd("TB_MARGIN", P.margin);
    P.min_bin_bp = (size_t)envd("TB_MINBP", (double)P.min_bin_bp);
    P.min_bin_ctg = envi("TB_MINCTG", P.min_bin_ctg);
    P.accept_slack = envd("TB_ACCEPTSLACK", P.accept_slack);
    P.accept_mult = envd("TB_ACCEPTMULT", P.accept_mult);
    P.noise_k = envd("TB_NOISEK", P.noise_k);
    P.bic_lambda = envd("TB_BICL", P.bic_lambda);
    P.split_lambda = envd("TB_SPLITL", P.split_lambda);
    P.split_f = envd("TB_SPLITF", P.split_f);
    P.split_gap = envd("TB_GAP", P.split_gap);
    P.trim_k = envd("TB_TRIMK", P.trim_k);
    P.res_adapt = envd("TB_RESADAPT", P.res_adapt);
    P.nodep_seed = envi("TB_NODEPSEED", P.nodep_seed);
    P.nodep_assign = envi("TB_NODEPASSIGN", P.nodep_assign);
    P.ensemble = envi("TB_ENS", P.ensemble);
    P.ens_floor = envd("TB_ENSFLOOR", P.ens_floor);
    P.merge_max_gap = envd("TB_MGAP", P.merge_max_gap);
    P.merge_probe = envi("TB_MGPROBE", P.merge_probe);
    P.min_split_ctg = envi("TB_MINSPLIT", P.min_split_ctg);
    P.cov_cap = envd("TB_CAP", P.cov_cap);
    P.w_disp = envd("TB_WDISP", P.w_disp);
    if (getenv("TB_NOMERGE")) P.bic_lambda = -1e18;
    if (getenv("TB_NOSPLIT")) P.split_lambda = -1e18;
    if (getenv("TB_NOREFINE")) P.refine_rounds = 0;
    P.var_prior = envi("TB_VARPRIOR", P.var_prior);
    P.var_floor = envd("TB_VARFLOOR", P.var_floor);
    P.var_floor_extra = envd("TB_VFE", P.var_floor_extra);
    P.probe_cells = envi("TB_PROBE", P.probe_cells);
    P.link_min_mapq = envi("TB_LMAPQ", P.link_min_mapq);
    P.link_min_count = envi("TB_LMINC", P.link_min_count);
    P.link_bonus = envd("TB_LBONUS", P.link_bonus);
    P.link_merge_min = envd("TB_LMERGE", P.link_merge_min);
    P.link_credit = envd("TB_LCREDIT", P.link_credit);
    P.link_rescue_min = envd("TB_LRESCUE", P.link_rescue_min);
    P.hub_frac = envd("TB_HUB", P.hub_frac);
    P.link_saturate = envd("TB_LSAT", P.link_saturate);
    if (getenv("TB_NOLINKS")) P.use_links = false;
    P.floor_t = envd("TB_FLOORT", P.floor_t);
    P.snn_floor = envd("TB_SNNFLOOR", P.snn_floor);
    P.scale_q = envd("TB_SCALEQ", P.scale_q);
    P.floor_c = envd("TB_FLOORC", P.floor_c);
    P.edge_min = envd("TB_EDGEMIN", P.edge_min);
    P.refine_rounds = envi("TB_ROUNDS", P.refine_rounds);

    Dataset ds;
    read_fasta(argv[1], ds, P);
    read_depth(argv[2], ds, P);
    if (strcmp(argv[3], "-") != 0) read_bams(argv[3], ds);

    // Short-contig floor adapts to the assembly: a fragmented co-assembly puts a
    // large share of the bases into contigs below 2 kb, and leaving those out
    // makes 90% completeness unreachable, so the floor comes down.  A good
    // assembly keeps the stricter floor and the cleaner bins.
    if (P.mlb_adapt > 0) {
        int64_t tot = 0, short_bp = 0;
        for (int i = 0; i < ds.n; i++) {
            tot += ds.len[i];
            if (ds.len[i] < 2000) short_bp += ds.len[i];
        }
        double sf = tot > 0 ? (double)short_bp / (double)tot : 0.0;
        double f = 1.0 - std::min(1.0, sf / P.mlb_ramp);
        P.min_len_bin = P.mlb_adapt * f + 400.0 * (1.0 - f);
        if (getenv("TB_DBG"))
            fprintf(stderr, "short fraction=%.3f -> min_len_bin=%.0f\n", sf, P.min_len_bin);
    }

    Feat F;
    build_features(ds, P, F);
    std::vector<float>().swap(ds.tnf);  // ~550 bytes/contig, no longer needed

    std::vector<int32_t> seeds;
    seeds.reserve(F.n);
    for (int i = 0; i < F.n; i++)
        if (F.seed[i]) seeds.push_back(i);
    if ((int)seeds.size() > P.max_seeds) {
        std::mt19937 rng(99);
        std::shuffle(seeds.begin(), seeds.end(), rng);
        seeds.resize(P.max_seeds);
    }
    logmsg("graph nodes: %zu of %d contigs", seeds.size(), F.n);

    // Resolution adaptation: in a small graph the modularity null model is coarse
    // and one community absorbs several genomes (the classic resolution limit), so
    // the resolution is lowered; in a large co-assembly the standard resolution is
    // better because over-merging unrelated genomes is the costly error.
    double res_eff = P.res;
    if (P.res_adapt) {
        double x = std::log10(std::max(10.0, (double)seeds.size()) / 1000.0) / 2.3;
        x = std::max(0.0, std::min(1.0, x));
        res_eff = P.res * (0.55 + 0.45 * x) * P.res_adapt;
        logmsg("resolution: %d graph nodes -> res=%.2f", (int)seeds.size(), res_eff);
    }

    std::vector<int32_t> erow, ecol;
    std::vector<double> ew;
    // ---- read-pair linkage from the supplied BAMs ----
    LinkData LD;
    FlatMap seedLk;
    if (P.use_links && (strcmp(argv[3], "-") != 0 || getenv("TB_LINKS"))) {
        FlatMap raw;
        collect_links(ds, P, raw);
        if (raw.sz) {
            build_links(ds, P, raw, LD);
            std::unordered_map<int, int> gl2sl;
            for (int si = 0; si < (int)seeds.size(); si++) gl2sl[seeds[si]] = si;
            for (int si = 0; si < (int)seeds.size(); si++) {
                int i = seeds[si];
                for (int64_t e = LD.ptr[i]; e < LD.ptr[i + 1]; e++) {
                    int j = LD.tgt[e];
                    if (j < i) continue;
                    auto it = gl2sl.find(j);
                    if (it == gl2sl.end()) continue;
                    int lw = (int)(1000.0 * LD.w[e] + 0.5);
                    seedLk.insert_add(pairkey(si, it->second), (uint32_t)lw);
                }
            }
        }
    }

    std::vector<float> edist;
    build_knn_graph(F, seeds, P, LD.empty() ? nullptr : &seedLk, erow, ecol, ew, edist);

    std::vector<int32_t> com;
    int m = (int)seeds.size();
    double tl = now_s();
    // ensemble: Louvain at several resolutions, then one clustering of the graph
    // weighted by how consistently pairs stayed together
    if (P.ensemble > 1) {
        std::vector<std::vector<int32_t>> labs(P.ensemble);
        std::vector<double> base = ew;
        for (int r = 0; r < P.ensemble; r++) {
            double res = res_eff * (0.55 + 1.1 * r / std::max(1.0, (double)(P.ensemble - 1)));
            louvain(m, erow, ecol, base, res, labs[r]);
        }
        std::vector<double> ew2(ew.size());
#pragma omp parallel for schedule(static, 4096)
        for (size_t e = 0; e < ew.size(); e++) {
            int a = erow[e], b = ecol[e];
            int same = 0;
            for (int r = 0; r < P.ensemble; r++) same += labs[r][a] == labs[r][b];
            ew2[e] = base[e] * (P.ens_floor + (1.0 - P.ens_floor) * (double)same / P.ensemble);
        }
        louvain(m, erow, ecol, ew2, res_eff, com);
        logmsg("ensemble louvain: %d resolutions", P.ensemble);
    } else {
        louvain(m, erow, ecol, ew, res_eff, com);
    }
    int mx = 0;
    for (int i = 0; i < m; i++) mx = std::max(mx, com[i]);
    std::vector<int32_t> cid(mx + 1, -1);
    int nb = 0;
    for (int i = 0; i < m; i++)
        if (cid[com[i]] < 0) cid[com[i]] = nb++;
    logmsg("louvain: %d clusters in %.1fs", nb, now_s() - tl);

    std::vector<int32_t> lab(F.n, -1);
    for (int i = 0; i < m; i++) lab[seeds[i]] = cid[com[i]];
    nb = relabel(lab, nb);

    Model M;
    for (int rnd = 0; rnd < P.refine_rounds; rnd++) {
        fit_model(F, ds, lab, nb, P, M);
        refine_assign(F, ds, M, P, lab);
        nb = relabel(lab, nb);
        fit_model(F, ds, lab, nb, P, M);
        FlatMap lkW;
        if (!LD.empty()) cluster_link_weights(LD, lab, lkW);
        int mg = refine_merge(F, ds, M, P, LD.empty() ? nullptr : &lkW, lab, nb);
        int sp = refine_split(F, ds, M, P, lab, nb);
        nb = relabel(lab, nb);
        logmsg("  round %d: %d clusters (%d merges, %d splits)", rnd, nb, mg, sp);
        if (!mg && !sp && rnd > 0) break;
    }
    fit_model(F, ds, lab, nb, P, M);
    refine_assign(F, ds, M, P, lab);
    nb = relabel(lab, nb);
    fit_model(F, ds, lab, nb, P, M);
    if (refine_trim(F, ds, M, P, lab)) {
        nb = relabel(lab, nb);
        fit_model(F, ds, lab, nb, P, M);
        refine_assign(F, ds, M, P, lab);
        nb = relabel(lab, nb);
    }
    if (!LD.empty()) {
        fit_model(F, ds, lab, nb, P, M);
        link_rescue(LD, F, ds, M, P, lab, nb);
        nb = relabel(lab, nb);
    }

    // dissolve clusters that are too small to be credible genomes
    fit_model(F, ds, lab, nb, P, M);
    {
        std::vector<int32_t> cid(nb, -1);
        int nxt = 0;
        for (int b = 0; b < nb; b++)
            if (M.cnt[b] >= P.min_bin_ctg && M.bp[b] >= (int64_t)P.min_bin_bp) cid[b] = nxt++;
        int kept = 0;
        for (int i = 0; i < F.n; i++) {
            int l = lab[i];
            if (l >= 0 && cid[l] >= 0) {
                lab[i] = cid[l];
                kept++;
            } else
                lab[i] = -1;
        }
        nb = nxt;
        logmsg("size filter: %d bins, %d contigs kept", nb, kept);
    }

    if (getenv("TB_DUMPCL")) {
        FILE *f = fopen(getenv("TB_DUMPCL"), "w");
        if (f) {
            fprintf(f, "#cluster\tcnt\tbp\tdt\tdc\td\tmu...\n");
            for (int b = 0; b < nb; b++) {
                fprintf(f, "%d\t%d\t%lld\t%d\t%d\t%d", b, M.cnt[b], (long long)M.bp[b], F.dt, F.dc, F.d);
                for (int q = 0; q < F.d; q++) fprintf(f, "\t%.5f", M.mu[(size_t)b * F.d + q]);
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
    if (getenv("TB_DUMP")) {
        FILE *f = fopen(getenv("TB_DUMP"), "w");
        if (f) {
            fprintf(f, "#name\tlen\tlabel\tseed\tX(composition then coverage)...\tdt=%d dc=%d\n", F.dt, F.dc);
            for (int i = 0; i < F.n; i++) {
                fprintf(f, "%s\t%lld\t%d\t%d", ds.name[i].c_str(), (long long)ds.len[i], lab[i],
                        (int)F.seed[i]);
                for (int q = 0; q < F.d; q++) fprintf(f, "\t%.5f", F.X[(size_t)i * F.d + q]);
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
    {
        FILE *f = fopen(argv[4], "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", argv[4]);
            return 2;
        }
        int written = 0;
        for (int i = 0; i < F.n; i++) {
            if (lab[i] < 0) continue;
            fprintf(f, "%s\tTB_%05d\n", ds.name[i].c_str(), lab[i] + 1);
            written++;
        }
        fclose(f);
        logmsg("wrote %d binned contigs to %s", written, argv[4]);
    }
    return 0;
}
