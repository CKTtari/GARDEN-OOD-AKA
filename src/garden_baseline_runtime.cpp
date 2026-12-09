#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

template <typename T> static T read_value(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("Unexpected end of binary workload");
    return value;
}
static std::string read_string(std::ifstream& in) {
    const uint32_t n = read_value<uint32_t>(in);
    std::string value(n, '\0');
    if (n) in.read(value.data(), n);
    if (!in) throw std::runtime_error("Unexpected end of workload string");
    return value;
}
static std::string csv_escape(const std::string& value) {
    if (value.find_first_of(",\"\n\r") == std::string::npos) return value;
    std::string out = "\"";
    for (char c : value) out += (c == '"' ? "\"\"" : std::string(1, c));
    return out + "\"";
}

struct Graph { std::string name; int n = 0; std::vector<float> emb; };
struct Query { std::string id; int graph = 0; int label = -1; std::vector<float> emb; };
struct Workload { int dim = 0; std::vector<Graph> graphs; std::vector<Query> queries; };
struct Refs {
    int dim = 0, n = 0, pca_dim = 0;
    std::vector<float> raw, projected, pca_mean, components, mahal_loc, precision;
};

static Workload read_workload(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open workload: " + path);
    char magic[8]; in.read(magic, 8);
    if (std::string(magic, 8) != "GDRT0001") throw std::runtime_error("Expected GDRT0001 workload");
    Workload w; w.dim = int(read_value<uint32_t>(in));
    const uint32_t ng = read_value<uint32_t>(in), nq = read_value<uint32_t>(in);
    if (w.dim <= 0 || ng == 0 || nq == 0) throw std::runtime_error("Empty workload");
    w.graphs.reserve(ng);
    for (uint32_t gi = 0; gi < ng; ++gi) {
        Graph g; g.name = read_string(in); g.n = int(read_value<uint32_t>(in));
        const uint32_t edges = read_value<uint32_t>(in);
        if (g.n <= 0) throw std::runtime_error("Graph has no nodes: " + g.name);
        g.emb.resize(size_t(g.n) * w.dim);
        in.read(reinterpret_cast<char*>(g.emb.data()), sizeof(float) * g.emb.size());
        for (uint32_t e = 0; e < edges; ++e) { (void)read_value<int32_t>(in); (void)read_value<int32_t>(in); (void)read_value<int32_t>(in); }
        if (!in) throw std::runtime_error("Unexpected graph payload");
        w.graphs.push_back(std::move(g));
    }
    w.queries.reserve(nq);
    for (uint32_t qi = 0; qi < nq; ++qi) {
        Query q; q.id = read_string(in); q.graph = int(read_value<uint32_t>(in)); q.label = read_value<int32_t>(in);
        if (q.graph < 0 || q.graph >= int(w.graphs.size())) throw std::runtime_error("Invalid query graph index");
        q.emb.resize(w.dim); in.read(reinterpret_cast<char*>(q.emb.data()), sizeof(float) * q.emb.size());
        if (!in) throw std::runtime_error("Unexpected query payload");
        w.queries.push_back(std::move(q));
    }
    return w;
}

static Refs read_refs(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open reference payload: " + path);
    char magic[8]; in.read(magic, 8);
    if (std::string(magic, 8) != "GBRF0001") throw std::runtime_error("Expected GBRF0001 reference payload");
    Refs r; r.dim = int(read_value<uint32_t>(in)); r.n = int(read_value<uint32_t>(in)); r.pca_dim = int(read_value<uint32_t>(in));
    if (r.dim <= 0 || r.n < 3 || r.pca_dim <= 0 || r.pca_dim > r.dim) throw std::runtime_error("Invalid reference dimensions");
    auto read_vec = [&](std::vector<float>& v, size_t n) { v.resize(n); in.read(reinterpret_cast<char*>(v.data()), sizeof(float) * n); if (!in) throw std::runtime_error("Unexpected reference payload"); };
    read_vec(r.raw, size_t(r.n) * r.dim); read_vec(r.projected, size_t(r.n) * r.pca_dim);
    read_vec(r.pca_mean, r.dim); read_vec(r.components, size_t(r.pca_dim) * r.dim);
    read_vec(r.mahal_loc, r.dim); read_vec(r.precision, size_t(r.dim) * r.dim);
    return r;
}

static float dot(const float* a, const float* b, int dim) { double s = 0; for (int d = 0; d < dim; ++d) s += double(a[d]) * b[d]; return float(s); }
static float kth_similarity(const std::vector<float>& values, int k) {
    if (values.size() < size_t(k)) throw std::runtime_error("Reference set smaller than k");
    std::vector<float> copy = values;
    std::nth_element(copy.begin(), copy.end() - k, copy.end());
    return copy[copy.size() - k];
}
static float energy(const std::vector<float>& values, float temperature) {
    if (values.empty()) throw std::runtime_error("Empty memory score set");
    double xmax = -std::numeric_limits<double>::infinity();
    for (float v : values) xmax = std::max(xmax, double(v) / temperature);
    double sum = 0; for (float v : values) sum += std::exp(double(v) / temperature - xmax);
    return float(-(xmax + std::log(sum)));
}
static float mahalanobis(const float* q, const Refs& r) {
    std::vector<double> diff(r.dim); for (int i = 0; i < r.dim; ++i) diff[i] = double(q[i]) - r.mahal_loc[i];
    double total = 0;
    for (int i = 0; i < r.dim; ++i) { double row = 0; for (int j = 0; j < r.dim; ++j) row += r.precision[size_t(i) * r.dim + j] * diff[j]; total += diff[i] * row; }
    return float(total);
}
static void project(const float* q, const Refs& r, std::vector<float>& out) {
    out.assign(r.pca_dim, 0.0f);
    for (int c = 0; c < r.pca_dim; ++c) { double s = 0; for (int d = 0; d < r.dim; ++d) s += (double(q[d]) - r.pca_mean[d]) * r.components[size_t(c) * r.dim + d]; out[c] = float(s); }
}

int main(int argc, char** argv) {
    try {
        std::string input, refs_path, output; int threads = 16, k = 3; float temperature = 0.07f;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i]; auto need = [&]() { if (++i >= argc) throw std::runtime_error("Missing argument"); return std::string(argv[i]); };
            if (key == "--input") input = need(); else if (key == "--refs") refs_path = need(); else if (key == "--output") output = need(); else if (key == "--threads") threads = std::stoi(need()); else if (key == "--k") k = std::stoi(need()); else if (key == "--temperature") temperature = std::stof(need()); else throw std::runtime_error("Unknown argument: " + key);
        }
        if (input.empty() || refs_path.empty() || output.empty() || threads <= 0 || k <= 0 || temperature <= 0) throw std::runtime_error("--input, --refs, --output and positive parameters are required");
        Workload w = read_workload(input); Refs r = read_refs(refs_path); if (r.dim != w.dim) throw std::runtime_error("Reference/workload dimensions differ");
        omp_set_dynamic(0); omp_set_num_threads(threads);
        std::vector<std::string> rows(w.queries.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (int qi = 0; qi < int(w.queries.size()); ++qi) {
            const Query& q = w.queries[qi]; const Graph& g = w.graphs[q.graph]; const float* qv = q.emb.data();
            std::vector<float> memory_scores(g.n); for (int i = 0; i < g.n; ++i) memory_scores[i] = dot(qv, g.emb.data() + size_t(i) * w.dim, w.dim);
            std::ostringstream out;
            auto emit = [&](const char* method, float score, double elapsed) { out << csv_escape(q.id) << ',' << csv_escape(g.name) << ',' << q.label << ',' << method << ',' << g.n << ',' << r.n << ',' << score << ',' << elapsed << '\n'; };
            auto t0 = std::chrono::high_resolution_clock::now(); float maxsim = *std::max_element(memory_scores.begin(), memory_scores.end()); auto t1 = std::chrono::high_resolution_clock::now(); emit("MaxSim", maxsim, std::chrono::duration<double, std::micro>(t1 - t0).count());
            t0 = std::chrono::high_resolution_clock::now(); float e = energy(memory_scores, temperature); t1 = std::chrono::high_resolution_clock::now(); emit("Retrieval-Energy", e, std::chrono::duration<double, std::micro>(t1 - t0).count());
            t0 = std::chrono::high_resolution_clock::now(); std::vector<float> raw_scores(r.n); for (int i = 0; i < r.n; ++i) raw_scores[i] = dot(qv, r.raw.data() + size_t(i) * r.dim, r.dim); float knn = 1.0f - kth_similarity(raw_scores, k); t1 = std::chrono::high_resolution_clock::now(); emit("kNN-IDQuery", knn, std::chrono::duration<double, std::micro>(t1 - t0).count());
            t0 = std::chrono::high_resolution_clock::now(); std::vector<float> qproj; project(qv, r, qproj); std::vector<float> pca_scores(r.n); for (int i = 0; i < r.n; ++i) pca_scores[i] = dot(qproj.data(), r.projected.data() + size_t(i) * r.pca_dim, r.pca_dim); float pca_knn = 1.0f - kth_similarity(pca_scores, k); t1 = std::chrono::high_resolution_clock::now(); emit("PCA-kNN", pca_knn, std::chrono::duration<double, std::micro>(t1 - t0).count());
            t0 = std::chrono::high_resolution_clock::now(); float maha = mahalanobis(qv, r); t1 = std::chrono::high_resolution_clock::now(); emit("Mahalanobis-shrinkage", maha, std::chrono::duration<double, std::micro>(t1 - t0).count());
            rows[qi] = out.str();
        }
        fs::create_directories(fs::path(output).parent_path()); std::ofstream out(output); if (!out) throw std::runtime_error("Cannot open output");
        out << "query_id,graph_id,label,method,memory_nodes,reference_queries,score,elapsed_us\n"; for (const auto& row : rows) out << row;
        std::cout << "baseline runtime queries=" << w.queries.size() << " methods=5 threads=" << threads << std::endl;
        return 0;
    } catch (const std::exception& e) { std::cerr << "garden_baseline_runtime failed: " << e.what() << std::endl; return 1; }
}
