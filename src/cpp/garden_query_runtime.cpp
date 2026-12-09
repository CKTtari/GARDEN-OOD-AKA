#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <omp.h>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

struct Edge {
    int src;
    int dst;
    int rel;
};

struct Graph {
    std::string name;
    int n = 0;
    int m = 0;
    std::vector<float> node_emb;
    std::vector<Edge> edges;
    std::vector<std::vector<int>> runtime_adj;
    std::vector<int> csr_offsets;
    std::vector<int> csr_neighbors;
    int lsh_bits = 0;
    int lsh_tables = 0;
    std::vector<std::vector<int>> lsh_buckets;
    std::unordered_set<long long> edge_set;
    std::vector<float> nbr_emb;
};

struct Query {
    std::string id;
    int graph_index = 0;
    int label = -1;
    std::vector<float> emb;
};

struct Workload {
    int dim = 0;
    std::vector<Graph> graphs;
    std::vector<Query> queries;
};

struct Args {
    std::string input;
    std::string output;
    int anchor_k = 5;
    int cutoff = 6;
    int candidate_degree = 16;
    int ef_search = 96;
    int lsh_bits = 14;
    int lsh_tables = 4;
    int lsh_probe_radius = 1;
    float temperature = 0.07f;
    int threads = 16;
    int edge_policy = 0;
    int structure_mode = 0;
};

static uint32_t read_u32(std::ifstream& in) {
    uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) {
        throw std::runtime_error("Unexpected end of workload while reading uint32.");
    }
    return value;
}

static int32_t read_i32(std::ifstream& in) {
    int32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) {
        throw std::runtime_error("Unexpected end of workload while reading int32.");
    }
    return value;
}

static std::string read_string(std::ifstream& in) {
    const uint32_t len = read_u32(in);
    std::string value(len, '\0');
    if (len > 0) {
        in.read(value.data(), static_cast<std::streamsize>(len));
        if (!in) {
            throw std::runtime_error("Unexpected end of workload while reading string.");
        }
    }
    return value;
}

static bool relation_allowed(int rel, int policy) {
    if (policy == 0 || policy == 1) {
        return true;
    }
    const bool temporal = (rel == 1 || rel == 2 || rel == 3);
    const bool relation = (rel == 4 || rel == 5 || rel == 6 || rel == 7 || rel == 8);
    if (policy == 2) {
        return temporal;
    }
    if (policy == 3) {
        return relation;
    }
    return false;
}

static int parse_edge_policy(const std::string& value) {
    if (value == "typed") return 0;
    if (value == "untyped") return 1;
    if (value == "temporal_only") return 2;
    if (value == "relation_only") return 3;
    throw std::runtime_error("Unknown edge policy: " + value);
}

static int parse_structure_mode(const std::string& value) {
    if (value == "local_absence") return 0;
    if (value == "local_gap") return 1;
    if (value == "dispersion") return 2;
    if (value == "hybrid") return 3;
    throw std::runtime_error("Unknown structure score: " + value);
}

static Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for " + flag);
            }
            return argv[++i];
        };
        if (key == "--input") {
            args.input = need_value(key);
        } else if (key == "--output") {
            args.output = need_value(key);
        } else if (key == "--anchor-k") {
            args.anchor_k = std::stoi(need_value(key));
        } else if (key == "--cutoff") {
            args.cutoff = std::stoi(need_value(key));
        } else if (key == "--candidate-degree") {
            args.candidate_degree = std::stoi(need_value(key));
        } else if (key == "--ef-search") {
            args.ef_search = std::stoi(need_value(key));
        } else if (key == "--lsh-bits") {
            args.lsh_bits = std::stoi(need_value(key));
        } else if (key == "--lsh-tables") {
            args.lsh_tables = std::stoi(need_value(key));
        } else if (key == "--lsh-probe-radius") {
            args.lsh_probe_radius = std::stoi(need_value(key));
        } else if (key == "--temperature") {
            args.temperature = std::stof(need_value(key));
        } else if (key == "--threads") {
            args.threads = std::stoi(need_value(key));
        } else if (key == "--edge-policy") {
            args.edge_policy = parse_edge_policy(need_value(key));
        } else if (key == "--structure-score") {
            args.structure_mode = parse_structure_mode(need_value(key));
        } else {
            throw std::runtime_error("Unknown argument: " + key);
        }
    }
    if (args.input.empty() || args.output.empty()) {
        throw std::runtime_error("--input and --output are required.");
    }
    if (args.anchor_k <= 0 || args.cutoff < 0 || args.candidate_degree <= 0 || args.ef_search <= 0 || args.temperature <= 0.0f || args.threads <= 0) {
        throw std::runtime_error("Runtime parameters must be positive, with non-negative cutoff.");
    }
    if (args.lsh_bits <= 0 || args.lsh_bits > 20 || args.lsh_tables <= 0 || args.lsh_tables > 16 || args.lsh_probe_radius < 0 || args.lsh_probe_radius > 1) {
        throw std::runtime_error("LSH parameters must satisfy 1 <= bits <= 20, 1 <= tables <= 16, and probe radius 0 or 1.");
    }
    return args;
}

static Workload read_workload(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open workload: " + path);
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::string(magic, 8) != "GDRT0001") {
        throw std::runtime_error("Invalid workload magic; expected GDRT0001.");
    }
    Workload workload;
    workload.dim = static_cast<int>(read_u32(in));
    const uint32_t graph_count = read_u32(in);
    const uint32_t query_count = read_u32(in);
    if (workload.dim <= 0 || graph_count == 0 || query_count == 0) {
        throw std::runtime_error("Workload must contain a positive dimension, graph count, and query count.");
    }
    workload.graphs.reserve(graph_count);
    for (uint32_t gi = 0; gi < graph_count; ++gi) {
        Graph graph;
        graph.name = read_string(in);
        graph.n = static_cast<int>(read_u32(in));
        graph.m = static_cast<int>(read_u32(in));
        if (graph.n <= 0 || graph.m < 0) {
            throw std::runtime_error("Graph has invalid node/edge counts: " + graph.name);
        }
        graph.node_emb.resize(static_cast<size_t>(graph.n) * static_cast<size_t>(workload.dim));
        in.read(reinterpret_cast<char*>(graph.node_emb.data()), static_cast<std::streamsize>(graph.node_emb.size() * sizeof(float)));
        if (!in) {
            throw std::runtime_error("Unexpected end of workload while reading node embeddings.");
        }
        graph.edges.reserve(graph.m);
        for (int e = 0; e < graph.m; ++e) {
            Edge edge;
            edge.src = read_i32(in);
            edge.dst = read_i32(in);
            edge.rel = read_i32(in);
            if (edge.src < 0 || edge.dst < 0 || edge.src >= graph.n || edge.dst >= graph.n) {
                throw std::runtime_error("Graph edge endpoint out of range in " + graph.name);
            }
            graph.edges.push_back(edge);
        }
        workload.graphs.push_back(std::move(graph));
    }
    workload.queries.reserve(query_count);
    for (uint32_t qi = 0; qi < query_count; ++qi) {
        Query query;
        query.id = read_string(in);
        query.graph_index = static_cast<int>(read_u32(in));
        query.label = read_i32(in);
        if (query.graph_index < 0 || query.graph_index >= static_cast<int>(workload.graphs.size())) {
            throw std::runtime_error("Query references an invalid graph index: " + query.id);
        }
        query.emb.resize(workload.dim);
        in.read(reinterpret_cast<char*>(query.emb.data()), static_cast<std::streamsize>(query.emb.size() * sizeof(float)));
        if (!in) {
            throw std::runtime_error("Unexpected end of workload while reading query embedding.");
        }
        workload.queries.push_back(std::move(query));
    }
    return workload;
}

static inline float dot_product(const float* a, const float* b, int dim) {
    float acc = 0.0f;
#pragma omp simd reduction(+:acc)
    for (int i = 0; i < dim; ++i) acc += a[i] * b[i];
    return acc;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct LshProjectionTable {
    int dim = 0, bits = 0, tables = 0;
    std::vector<int8_t> signs;
};
static LshProjectionTable g_lsh;

static void initialize_lsh(int dim, int bits, int tables) {
    g_lsh = {dim, bits, tables, std::vector<int8_t>(size_t(dim) * bits * tables)};
    for (int table = 0; table < tables; ++table) {
        for (int bit = 0; bit < bits; ++bit) {
            const uint64_t seed = (static_cast<uint64_t>(table + 1) << 48) ^ (static_cast<uint64_t>(bit + 1) << 32);
            int8_t* row = g_lsh.signs.data() + (size_t(table) * bits + bit) * dim;
            for (int d = 0; d < dim; ++d) row[d] = (splitmix64(seed ^ static_cast<uint64_t>(d + 1)) & 1ULL) ? 1 : -1;
        }
    }
}

static uint32_t lsh_signature(const float* emb, int dim, int table, int bits) {
    if (g_lsh.dim != dim || g_lsh.bits != bits || table < 0 || table >= g_lsh.tables) throw std::runtime_error("LSH projection table is not initialized for this workload");
    uint32_t sig = 0;
    for (int bit = 0; bit < bits; ++bit) {
        double proj = 0.0;
        const int8_t* row = g_lsh.signs.data() + (size_t(table) * bits + bit) * dim;
#pragma omp simd reduction(+:proj)
        for (int d = 0; d < dim; ++d) proj += static_cast<double>(row[d]) * emb[d];
        if (proj >= 0.0) {
            sig |= (1u << bit);
        }
    }
    return sig;
}

static size_t lsh_bucket_offset(int table, uint32_t signature, int bits) {
    return static_cast<size_t>(table) * (static_cast<size_t>(1) << bits) + static_cast<size_t>(signature);
}

static float top_mean_from_values(std::vector<float> values, int k) {
    if (values.empty() || k <= 0) {
        throw std::runtime_error("Cannot compute top mean from an empty candidate set.");
    }
    k = std::min(k, static_cast<int>(values.size()));
    std::nth_element(values.begin(), values.end() - k, values.end());
    double sum = 0.0;
    for (auto it = values.end() - k; it != values.end(); ++it) {
        sum += *it;
    }
    return static_cast<float>(sum / static_cast<double>(k));
}

static float energy_from_scores(const std::vector<float>& scores, float temperature) {
    if (scores.empty()) {
        throw std::runtime_error("Cannot compute energy from an empty candidate set.");
    }
    float xmax = scores[0] / temperature;
    for (float score : scores) {
        xmax = std::max(xmax, score / temperature);
    }
    double sum = 0.0;
    for (float score : scores) {
        sum += std::exp(static_cast<double>(score / temperature - xmax));
    }
    return static_cast<float>(-(static_cast<double>(xmax) + std::log(sum)));
}

static std::vector<int> top_indices(const std::vector<float>& values, int k) {
    if (values.empty() || k <= 0) {
        throw std::runtime_error("Cannot select top indices from an empty candidate set.");
    }
    std::vector<int> idx(values.size());
    for (int i = 0; i < static_cast<int>(idx.size()); ++i) {
        idx[i] = i;
    }
    k = std::min(k, static_cast<int>(idx.size()));
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        if (values[a] == values[b]) {
            return a < b;
        }
        return values[a] > values[b];
    });
    idx.resize(k);
    return idx;
}

static void prepare_graph(Graph& graph, int dim, const Args& args) {
    graph.runtime_adj.assign(graph.n, {});
    graph.nbr_emb.assign(static_cast<size_t>(graph.n) * static_cast<size_t>(dim), 0.0f);
    std::vector<int> counts(graph.n, 1);
    for (int i = 0; i < graph.n; ++i) {
        const float* src = graph.node_emb.data() + static_cast<size_t>(i) * dim;
        float* dst = graph.nbr_emb.data() + static_cast<size_t>(i) * dim;
        for (int d = 0; d < dim; ++d) {
            dst[d] += src[d];
        }
    }
    for (const Edge& edge : graph.edges) {
        if (!relation_allowed(edge.rel, args.edge_policy) || edge.src == edge.dst) {
            continue;
        }
        graph.runtime_adj[edge.src].push_back(edge.dst);
        graph.runtime_adj[edge.dst].push_back(edge.src);
        const float* src_emb = graph.node_emb.data() + static_cast<size_t>(edge.src) * dim;
        const float* dst_emb = graph.node_emb.data() + static_cast<size_t>(edge.dst) * dim;
        float* src_nbr = graph.nbr_emb.data() + static_cast<size_t>(edge.src) * dim;
        float* dst_nbr = graph.nbr_emb.data() + static_cast<size_t>(edge.dst) * dim;
        for (int d = 0; d < dim; ++d) {
            src_nbr[d] += dst_emb[d];
            dst_nbr[d] += src_emb[d];
        }
        counts[edge.src] += 1;
        counts[edge.dst] += 1;
    }
    graph.csr_offsets.assign(graph.n + 1, 0);
    for (int i = 0; i < graph.n; ++i) {
        auto& neighbors = graph.runtime_adj[i];
        std::sort(neighbors.begin(), neighbors.end());
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
        graph.csr_offsets[i + 1] = graph.csr_offsets[i] + static_cast<int>(neighbors.size());
    }
    graph.csr_neighbors.resize(graph.csr_offsets.back());
    for (int i = 0; i < graph.n; ++i) {
        std::copy(graph.runtime_adj[i].begin(), graph.runtime_adj[i].end(), graph.csr_neighbors.begin() + graph.csr_offsets[i]);
    }
    std::vector<std::vector<int>>().swap(graph.runtime_adj);
    for (int i = 0; i < graph.n; ++i) {
        float* row = graph.nbr_emb.data() + static_cast<size_t>(i) * dim;
        const float denom = static_cast<float>(counts[i]);
        for (int d = 0; d < dim; ++d) {
            row[d] /= denom;
        }
    }

    graph.edge_set.clear();
    graph.edge_set.reserve(graph.edges.size() * 2 + 1);
    for (const Edge& edge : graph.edges) {
        if (!relation_allowed(edge.rel, args.edge_policy)) {
            continue;
        }
        const int a = std::min(edge.src, edge.dst);
        const int b = std::max(edge.src, edge.dst);
        graph.edge_set.insert((static_cast<long long>(a) << 32) | static_cast<unsigned int>(b));
    }

    graph.lsh_bits = args.lsh_bits;
    graph.lsh_tables = args.lsh_tables;
    const size_t bucket_count = static_cast<size_t>(1) << graph.lsh_bits;
    graph.lsh_buckets.assign(static_cast<size_t>(graph.lsh_tables) * bucket_count, {});
    for (int node = 0; node < graph.n; ++node) {
        const float* emb = graph.node_emb.data() + static_cast<size_t>(node) * dim;
        for (int table = 0; table < graph.lsh_tables; ++table) {
            const uint32_t sig = lsh_signature(emb, dim, table, graph.lsh_bits);
            graph.lsh_buckets[lsh_bucket_offset(table, sig, graph.lsh_bits)].push_back(node);
        }
    }
}

struct QueryScratch {
    std::vector<uint32_t> seen, marks;
    std::vector<float> neighbor_scores, local_top;
    std::vector<std::pair<float, int>> scored;
    std::vector<int> nodes, queue, queue_depth;
    std::vector<float> scores;
    uint32_t seen_stamp = 0, mark_stamp = 0;
    void ensure(int n) {
        if (static_cast<int>(seen.size()) < n) { seen.resize(n, 0); marks.resize(n, 0); }
    }
    uint32_t next(std::vector<uint32_t>& marks_vec, uint32_t& stamp, int n) {
        ensure(n); ++stamp;
        if (stamp == 0) { std::fill(marks_vec.begin(), marks_vec.end(), 0); stamp = 1; }
        return stamp;
    }
};

static long long candidate_search(const Graph& graph, const float* query, int dim, const Args& args, QueryScratch& scratch) {
    const uint32_t stamp = scratch.next(scratch.seen, scratch.seen_stamp, graph.n);
    scratch.scored.clear(); scratch.scored.reserve(static_cast<size_t>(args.ef_search) * 4);
    scratch.nodes.clear(); scratch.nodes.reserve(args.ef_search);
    scratch.scores.clear(); scratch.scores.reserve(args.ef_search);
    long long index_edges_visited = 0;
    const auto seen = [&](int node) { return scratch.seen[node] == stamp; };
    const auto mark = [&](int node) { scratch.seen[node] = stamp; };

    auto scan_bucket = [&](int table, uint32_t sig) {
        const auto& bucket = graph.lsh_buckets[lsh_bucket_offset(table, sig, graph.lsh_bits)];
        const int scan_limit = std::min(static_cast<int>(bucket.size()), args.candidate_degree);
        for (int i = 0; i < scan_limit; ++i) {
            const int node = bucket[static_cast<size_t>(i)];
            ++index_edges_visited;
            if (node < 0 || node >= graph.n || seen(node)) {
                continue;
            }
            mark(node);
            const float score = dot_product(query, graph.node_emb.data() + static_cast<size_t>(node) * dim, dim);
            scratch.scored.push_back({score, node});
        }
    };

    for (int table = 0; table < graph.lsh_tables; ++table) {
        const uint32_t sig = lsh_signature(query, dim, table, graph.lsh_bits);
        scan_bucket(table, sig);
        if (args.lsh_probe_radius >= 1) {
            for (int bit = 0; bit < graph.lsh_bits; ++bit) {
                scan_bucket(table, sig ^ (1u << bit));
            }
        }
    }

    auto push_probe = [&](int node) {
        if (node < 0 || node >= graph.n || seen(node)) {
            return;
        }
        mark(node);
        const float score = dot_product(query, graph.node_emb.data() + static_cast<size_t>(node) * dim, dim);
        scratch.scored.push_back({score, node});
    };
    push_probe(0);
    push_probe(graph.n / 2);
    push_probe(graph.n - 1);

    if (scratch.scored.empty()) {
        throw std::runtime_error("Candidate traversal produced no visited nodes.");
    }
    const int keep = std::min(args.ef_search, static_cast<int>(scratch.scored.size()));
    std::partial_sort(scratch.scored.begin(), scratch.scored.begin() + keep, scratch.scored.end(), [](const auto& a, const auto& b) {
        if (a.first == b.first) {
            return a.second < b.second;
        }
        return a.first > b.first;
    });
    for (int i = 0; i < keep; ++i) {
        scratch.nodes.push_back(scratch.scored[static_cast<size_t>(i)].second);
        scratch.scores.push_back(scratch.scored[static_cast<size_t>(i)].first);
    }
    return index_edges_visited;
}

static std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) {
        return value;
    }
    std::string out = "\"";
    for (char ch : value) {
        if (ch == '"') {
            out += "\"\"";
        } else {
            out += ch;
        }
    }
    out += "\"";
    return out;
}

static void score_queries(const Workload& workload, const Args& args) {
    fs::path output_path(args.output);
    if (output_path.has_parent_path()) {
        fs::create_directories(output_path.parent_path());
    }
    std::vector<std::string> query_rows(workload.queries.size());
 #pragma omp parallel
    {
        QueryScratch scratch;
#pragma omp for schedule(dynamic, 1)
    for (int query_index = 0; query_index < static_cast<int>(workload.queries.size()); ++query_index) {
        const Query& query = workload.queries[query_index];
        const Graph& graph = workload.graphs[query.graph_index];
        scratch.ensure(graph.n);

        const auto t0 = std::chrono::high_resolution_clock::now();
        const long long index_edges_visited = candidate_search(graph, query.emb.data(), workload.dim, args, scratch);
        const std::vector<int>& search_nodes = scratch.nodes;
        const std::vector<float>& candidate_scores = scratch.scores;
        std::vector<int> candidate_rank = top_indices(candidate_scores, std::min(args.anchor_k, static_cast<int>(candidate_scores.size())));
        std::vector<int> anchors;
        anchors.reserve(candidate_rank.size());
        std::vector<float> anchor_scores;
        anchor_scores.reserve(candidate_rank.size());
        for (int rank_idx : candidate_rank) {
            anchors.push_back(search_nodes[rank_idx]);
            anchor_scores.push_back(candidate_scores[rank_idx]);
        }
        if (anchors.empty()) {
            throw std::runtime_error("No anchor nodes selected for query " + query.id);
        }
        scratch.neighbor_scores.clear(); scratch.neighbor_scores.reserve(search_nodes.size());
        for (int node : search_nodes) {
            scratch.neighbor_scores.push_back(dot_product(query.emb.data(), graph.nbr_emb.data() + static_cast<size_t>(node) * workload.dim, workload.dim));
        }

        const float energy_sem = energy_from_scores(candidate_scores, args.temperature);
        const float energy_nbr = energy_from_scores(scratch.neighbor_scores, args.temperature);
        const float max_sim = *std::max_element(candidate_scores.begin(), candidate_scores.end());
        const float topk_mean = top_mean_from_values(anchor_scores, args.anchor_k);
        const float global_support = topk_mean * 0.5f + 0.5f;

        double best_local = 0.0;
        long long graph_edges_visited = 0;
        for (int anchor : anchors) {
            const uint32_t anchor_stamp = scratch.next(scratch.marks, scratch.mark_stamp, graph.n);
            scratch.local_top.assign(args.anchor_k, 0.0f);
            scratch.queue.clear(); scratch.queue_depth.clear(); scratch.queue.push_back(anchor); scratch.queue_depth.push_back(0);
            scratch.marks[anchor] = anchor_stamp;
            size_t queue_head = 0;
            while (queue_head < scratch.queue.size()) {
                const int node = scratch.queue[queue_head++];
                const int depth = scratch.queue_depth[queue_head - 1];
                const float sim01 = std::min(1.0f, std::max(0.0f, (dot_product(query.emb.data(), graph.node_emb.data() + static_cast<size_t>(node) * workload.dim, workload.dim) + 1.0f) * 0.5f));
                for (int pos = 0; pos < args.anchor_k; ++pos) {
                    if (sim01 <= scratch.local_top[pos]) continue;
                    for (int shift = args.anchor_k - 1; shift > pos; --shift) scratch.local_top[shift] = scratch.local_top[shift - 1];
                    scratch.local_top[pos] = sim01; break;
                }
                if (depth >= args.cutoff) continue;
                for (int edge_index = graph.csr_offsets[node]; edge_index < graph.csr_offsets[node + 1]; ++edge_index) {
                    const int nbr = graph.csr_neighbors[edge_index]; ++graph_edges_visited;
                    if (scratch.marks[nbr] == anchor_stamp) continue;
                    scratch.marks[nbr] = anchor_stamp; scratch.queue.push_back(nbr); scratch.queue_depth.push_back(depth + 1);
                }
            }
            double local_sum = 0.0; for (float value : scratch.local_top) local_sum += value;
            best_local = std::max(best_local, local_sum / args.anchor_k);
        }

        double top_span = 0.0;
        if (anchors.size() > 1) {
            const int min_node = *std::min_element(anchors.begin(), anchors.end());
            const int max_node = *std::max_element(anchors.begin(), anchors.end());
            top_span = static_cast<double>(max_node - min_node) / std::max(static_cast<double>(graph.n - 1), 1.0);
        }
        double weighted_center = 0.0;
        double weight_sum = 0.0;
        for (size_t i = 0; i < search_nodes.size(); ++i) {
            const double weight = std::exp(static_cast<double>(candidate_scores[i] - max_sim) / 0.05);
            weighted_center += weight * static_cast<double>(search_nodes[i]);
            weight_sum += weight;
        }
        weighted_center /= std::max(weight_sum, 1e-12);
        double variance = 0.0;
        for (size_t i = 0; i < search_nodes.size(); ++i) {
            const double weight = std::exp(static_cast<double>(candidate_scores[i] - max_sim) / 0.05) / std::max(weight_sum, 1e-12);
            const double diff = static_cast<double>(search_nodes[i]) - weighted_center;
            variance += weight * diff * diff;
        }
        const double max_variance = std::max((static_cast<double>(graph.n - 1) * static_cast<double>(graph.n - 1)) / 4.0, 1.0);
        const double dispersion_score = 0.5 * std::min(variance / max_variance, 1.0) + 0.5 * top_span;
        const double local_gap = std::max(0.0, static_cast<double>(global_support) - best_local);
        const double local_absence = 1.0 - best_local;
        double structure = local_absence;
        if (args.structure_mode == 1) {
            structure = local_gap;
        } else if (args.structure_mode == 2) {
            structure = dispersion_score;
        } else if (args.structure_mode == 3) {
            structure = 0.5 * dispersion_score + 0.5 * local_gap;
        }

        int top_edge_count = 0;
        for (size_t i = 0; i < anchors.size(); ++i) {
            for (size_t j = i + 1; j < anchors.size(); ++j) {
                const int a = std::min(anchors[i], anchors[j]);
                const int b = std::max(anchors[i], anchors[j]);
                const long long key = (static_cast<long long>(a) << 32) | static_cast<unsigned int>(b);
                if (graph.edge_set.find(key) != graph.edge_set.end()) {
                    ++top_edge_count;
                }
            }
        }
        const double possible_edges = std::max(static_cast<double>(anchors.size() * (anchors.size() - 1)) / 2.0, 1.0);
        const double top_edge_density = static_cast<double>(top_edge_count) / possible_edges;

        const auto t1 = std::chrono::high_resolution_clock::now();
        const double elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        std::ostringstream row;
        row << csv_escape(query.id) << ','
            << csv_escape(graph.name) << ','
            << query.label << ','
            << graph.n << ','
            << graph.m << ','
            << search_nodes.size() << ','
            << index_edges_visited << ','
            << graph_edges_visited << ','
            << elapsed_us << ','
            << energy_sem << ','
            << energy_nbr << ','
            << structure << ','
            << max_sim << ','
            << topk_mean << ','
            << top_edge_density << '\n';
        query_rows[query_index] = row.str();
    }
    }
    std::ofstream out(args.output);
    if (!out) {
        throw std::runtime_error("Cannot open output CSV: " + args.output);
    }
    out << "query_id,graph_id,label,nodes,edges,candidate_count,index_edges_visited,graph_edges_visited,"
        << "elapsed_us,energy_sem,energy_nbr,structure_score,max_sim,topk_mean,top_edge_density\n";
    for (const auto& row : query_rows) out << row;
}

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);
        omp_set_dynamic(0);
        omp_set_num_threads(args.threads);
        Workload workload = read_workload(args.input);
        initialize_lsh(workload.dim, args.lsh_bits, args.lsh_tables);
        for (Graph& graph : workload.graphs) {
            prepare_graph(graph, workload.dim, args);
        }
        score_queries(workload, args);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "garden_query_runtime failed: " << ex.what() << "\n";
        return 1;
    }
}
