#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
constexpr int FAMILY_COUNT = 7;

template <typename T> T read_value(std::ifstream& in) {
    T value{}; in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("Unexpected end of workload");
    return value;
}
std::string read_string(std::ifstream& in) {
    uint32_t n = read_value<uint32_t>(in); std::string value(n, '\0');
    in.read(value.data(), n); if (!in) throw std::runtime_error("Unexpected end of workload string"); return value;
}

struct Node { std::vector<float> emb; double timestamp; uint32_t shard_mask; std::vector<uint32_t> tokens; };
struct Edge { uint32_t src, dst; uint8_t family, support, direction; int8_t temporal; float confidence; uint8_t conflict; };
struct Policy { uint32_t mask; uint8_t direction, temporal, max_hops; std::array<float, FAMILY_COUNT> probabilities; };
struct Graph {
    std::string name; std::vector<Node> nodes; std::vector<Edge> edges;
    std::vector<std::vector<int>> candidate_adj; std::vector<float> legacy_neighbor_emb;
    uint32_t available_mask = 0;
};
struct Query { std::string id; uint32_t graph; int32_t label; std::vector<float> emb; double timestamp; std::vector<uint32_t> tokens; Policy fixed, shared; };
struct Workload { int dim; std::vector<Graph> graphs; std::vector<Query> queries; };

float dot(const float* a, const float* b, int dim) { double s=0; for(int i=0;i<dim;++i) s += double(a[i])*b[i]; return float(s); }
long long edge_key(int a, int b) { if(a>b) std::swap(a,b); return (static_cast<long long>(a)<<32) | static_cast<uint32_t>(b); }

bool compatible(const Edge& edge, const Policy& policy) {
    if (!(policy.mask & (1u << edge.family))) return false;
    if (policy.direction == 0 && edge.direction != 0 && edge.direction != 2) return false;
    if (policy.direction == 1 && edge.direction != 1 && edge.direction != 2) return false;
    if (edge.family != 2 || policy.temporal == 0 || edge.temporal == 0) return true;
    if (policy.temporal == 1) return edge.temporal < 0 || edge.direction == 1;
    return edge.temporal > 0 || edge.direction == 0;
}

Workload read_workload(const std::string& path) {
    std::ifstream in(path, std::ios::binary); if(!in) throw std::runtime_error("Cannot open workload");
    char magic[8]; in.read(magic,8); if(std::string(magic,8)!="GDFE0002") throw std::runtime_error("Wrong workload magic; re-export the v2 workload");
    Workload w; w.dim=int(read_value<uint32_t>(in)); uint32_t ng=read_value<uint32_t>(in), nq=read_value<uint32_t>(in);
    w.graphs.reserve(ng);
    for(uint32_t gi=0;gi<ng;++gi){
        Graph g; g.name=read_string(in); uint32_t n=read_value<uint32_t>(in), m=read_value<uint32_t>(in); g.nodes.reserve(n);
        for(uint32_t i=0;i<n;++i){
            Node node; node.emb.resize(w.dim); in.read(reinterpret_cast<char*>(node.emb.data()), sizeof(float)*w.dim);
            node.timestamp=read_value<double>(in); node.shard_mask=read_value<uint32_t>(in); uint32_t nt=read_value<uint32_t>(in);
            node.tokens.resize(nt); if(nt) in.read(reinterpret_cast<char*>(node.tokens.data()), sizeof(uint32_t)*nt); g.nodes.push_back(std::move(node));
        }
        g.edges.reserve(m);
        for(uint32_t i=0;i<m;++i){ Edge e; e.src=read_value<uint32_t>(in); e.dst=read_value<uint32_t>(in); e.family=read_value<uint8_t>(in); e.support=read_value<uint8_t>(in); e.direction=read_value<uint8_t>(in); e.temporal=read_value<int8_t>(in); e.confidence=read_value<float>(in); e.conflict=read_value<uint8_t>(in); g.edges.push_back(e); }
        w.graphs.push_back(std::move(g));
    }
    auto read_policy=[&](std::ifstream& stream){ Policy p; p.mask=read_value<uint32_t>(stream); p.direction=read_value<uint8_t>(stream); p.temporal=read_value<uint8_t>(stream); p.max_hops=read_value<uint8_t>(stream); for(float& x:p.probabilities)x=read_value<float>(stream); return p; };
    w.queries.reserve(nq);
    for(uint32_t i=0;i<nq;++i){ Query q; q.id=read_string(in); q.graph=read_value<uint32_t>(in); q.label=read_value<int32_t>(in); q.emb.resize(w.dim); in.read(reinterpret_cast<char*>(q.emb.data()),sizeof(float)*w.dim); q.timestamp=read_value<double>(in); uint32_t nt=read_value<uint32_t>(in); q.tokens.resize(nt); if(nt)in.read(reinterpret_cast<char*>(q.tokens.data()),sizeof(uint32_t)*nt); q.fixed=read_policy(in); q.shared=read_policy(in); w.queries.push_back(std::move(q)); }
    return w;
}

void prepare_graph(Graph& g, int dim) {
    int n=int(g.nodes.size()); g.candidate_adj.assign(n,{});
    std::vector<uint32_t> family_mask(n,0);
    for(const Edge& e:g.edges){ g.candidate_adj[e.src].push_back(e.dst); g.candidate_adj[e.dst].push_back(e.src); family_mask[e.src]|=1u<<e.family; family_mask[e.dst]|=1u<<e.family; g.available_mask|=1u<<e.family; }
    for(auto& neighbors:g.candidate_adj){std::sort(neighbors.begin(),neighbors.end());neighbors.erase(std::unique(neighbors.begin(),neighbors.end()),neighbors.end());}
    for(int i=0;i<n;++i){
        g.nodes[i].shard_mask |= family_mask[i];
        g.available_mask |= g.nodes[i].shard_mask;
    }
    g.legacy_neighbor_emb.assign(size_t(n)*dim,0.0f);
    std::vector<float> sum(dim);
    for(int i=0;i<n;++i){ std::fill(sum.begin(),sum.end(),0.0f); auto add=[&](int j){for(int d=0;d<dim;++d)sum[d]+=g.nodes[j].emb[d];}; add(i); for(int j:g.candidate_adj[i])add(j); double norm=0; for(float x:sum)norm+=double(x)*x; norm=std::sqrt(norm); if(norm==0)norm=1; for(int d=0;d<dim;++d)g.legacy_neighbor_emb[size_t(i)*dim+d]=float(sum[d]/norm); }
}

std::vector<int> top_nodes(const std::vector<float>& scores, const std::vector<int>& candidates, int k) {
    std::vector<int> ids=candidates; k=std::min(k,int(ids.size()));
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];}); ids.resize(k); return ids;
}
double energy(const std::vector<float>& values, double temperature) { double xmax=-1e300; for(float v:values)xmax=std::max(xmax,double(v)/temperature); double sum=0; for(float v:values)sum+=std::exp(double(v)/temperature-xmax); return -(xmax+std::log(sum)); }
double padded_top_mean(std::vector<float> values,int k){ if(values.empty())return 0; int take=std::min(k,int(values.size())); std::nth_element(values.begin(),values.end()-take,values.end()); double sum=0; for(auto it=values.end()-take;it!=values.end();++it)sum+=*it; return sum/k; }

double normalized_top_entropy(std::vector<float> values, int limit, double temperature) {
    int take=std::min(limit,int(values.size())); if(take<2)return 0.0;
    std::partial_sort(values.begin(),values.begin()+take,values.end(),std::greater<float>()); values.resize(take);
    double xmax=*std::max_element(values.begin(),values.end())/temperature,sum=0;std::vector<double> weights;weights.reserve(take);
    for(float value:values){double weight=std::exp(double(value)/temperature-xmax);weights.push_back(weight);sum+=weight;}
    double entropy=0;for(double weight:weights){double p=weight/sum;entropy-=p*std::log(std::max(p,1e-15));}
    return entropy/std::log(double(take));
}

std::array<float,14> reliability_features(
    const Graph& g,const Query& /*q*/,const Policy& p,const std::vector<float>& full_scores,
    const std::vector<int>& candidates,const std::vector<int>& anchors,int radius,double temperature
) {
    std::vector<uint8_t> included(g.nodes.size(),0);for(int node:candidates)included[node]=1;
    std::vector<std::vector<std::pair<int,double>>> weighted(g.nodes.size());
    std::vector<std::vector<int>> support_adj(g.nodes.size());
    uint32_t covered_mask=0;double confidence_sum=0,heterophily_sum=0;int support_edges=0,conflicts=0,candidate_edges=0;
    for(const Edge& edge:g.edges){
        if(!included[edge.src]||!included[edge.dst]) continue;
        candidate_edges++;
        conflicts += edge.conflict ? 1 : 0;
        if(!edge.support||!compatible(edge,p))continue;
        bool forward=p.direction==0||p.direction==2||edge.direction==2;
        bool reverse=p.direction==1||p.direction==2||edge.direction==2;
        double semantic=std::clamp((double(dot(g.nodes[edge.src].emb.data(),g.nodes[edge.dst].emb.data(),g.nodes[edge.src].emb.size()))+1.0)/2.0,0.0,1.0);
        double hub=1.0/std::sqrt((1.0+std::log1p(g.candidate_adj[edge.src].size()))*(1.0+std::log1p(g.candidate_adj[edge.dst].size())));
        double probability=std::clamp(double(p.probabilities[edge.family]),0.0,1.0);
        double weight=std::clamp(double(edge.confidence),0.0,1.0)*probability*semantic*hub;
        if(forward){weighted[edge.src].push_back({int(edge.dst),weight});support_adj[edge.src].push_back(edge.dst);}
        if(reverse){weighted[edge.dst].push_back({int(edge.src),weight});support_adj[edge.dst].push_back(edge.src);}
        covered_mask|=1u<<edge.family;confidence_sum+=std::clamp(double(edge.confidence),0.0,1.0);heterophily_sum+=1.0-semantic;support_edges++;
    }
    int required=0,covered=0;for(int family=0;family<FAMILY_COUNT;++family)if(p.mask&(1u<<family)){required++;if(covered_mask&(1u<<family))covered++;}
    double family_coverage=required?double(covered)/required:0.0;
    int active_anchors=0;double bottleneck=1.0;for(int anchor:anchors){double best=0;for(const auto& item:weighted[anchor])best=std::max(best,item.second);active_anchors+=best>0;bottleneck=std::min(bottleneck,best);}
    if(anchors.empty())bottleneck=0;
    double anchor_fraction=anchors.empty()?0.0:double(active_anchors)/anchors.size();
    int deepest=0,reachable=0;std::vector<int> dist(g.nodes.size(),-1);std::queue<int> queue;
    for(int anchor:anchors){if(dist[anchor]<0){dist[anchor]=0;queue.push(anchor);}}
    while(!queue.empty()){int node=queue.front();queue.pop();reachable++;deepest=std::max(deepest,dist[node]);if(dist[node]>=radius)continue;for(int next:support_adj[node])if(dist[next]<0){dist[next]=dist[node]+1;queue.push(next);}}
    double missing_hops=p.max_hops?double(std::max(0,int(p.max_hops)-deepest))/p.max_hops:0.0;
    std::vector<double> propagated(g.nodes.size(),0.0),next(g.nodes.size(),0.0);for(int node:candidates)propagated[node]=std::clamp((double(full_scores[node])+1.0)/2.0,0.0,1.0);
    for(int step=0;step<2;++step){next=propagated;for(int node:candidates){double sum=0,total=0;for(const auto& item:weighted[node]){sum+=item.second*propagated[item.first];total+=item.second;}if(total>0)next[node]=0.5*propagated[node]+0.5*sum/total;}propagated.swap(next);}
    double propagated_support=0;for(int anchor:anchors)propagated_support=std::max(propagated_support,propagated[anchor]);
    std::vector<float> routed_sims,routed_neighbors;routed_sims.reserve(candidates.size());routed_neighbors.reserve(candidates.size());
    for(int node:candidates){routed_sims.push_back(full_scores[node]);double sum=0,total=0;for(const auto& item:weighted[node]){sum+=item.second*full_scores[item.first];total+=item.second;}routed_neighbors.push_back(total>0?float(sum/total):full_scores[node]);}
    double policy_sum=0;for(float value:p.probabilities)policy_sum+=std::max(0.0f,value);double policy_entropy=0;if(policy_sum>0)for(float value:p.probabilities){double probability=std::max(0.0f,value)/policy_sum;if(probability>0)policy_entropy-=probability*std::log(probability);}policy_entropy/=std::log(double(FAMILY_COUNT));
    return {
        float(energy(routed_sims,temperature)+std::log(std::max<size_t>(routed_sims.size(),1))),
        float(normalized_top_entropy(routed_neighbors,32,temperature)),float(family_coverage),float(anchor_fraction),
        float(bottleneck),float(missing_hops),float(candidate_edges?double(conflicts)/candidate_edges:0.0),
        float(1.0-propagated_support),float(policy_entropy),float(support_edges?confidence_sum/support_edges:0.0),
        float(support_edges?heterophily_sum/support_edges:0.0),float(std::log1p(candidates.size())),
        float(std::log1p(reachable)),float(std::log1p(support_edges))
    };
}

std::vector<std::vector<int>> routed_adjacency(const Graph& g, const Policy& p, bool support_only, const std::vector<uint8_t>* included, bool directed) {
    std::vector<std::vector<int>> adj(g.nodes.size());
    for(const Edge& e:g.edges){ if((support_only&&!e.support)||!compatible(e,p))continue; if(included&&(!(*included)[e.src]||!(*included)[e.dst]))continue;
        if(!directed){adj[e.src].push_back(e.dst);adj[e.dst].push_back(e.src);continue;}
        if(p.direction==0||p.direction==2||e.direction==2)adj[e.src].push_back(e.dst);
        if(p.direction==1||p.direction==2||e.direction==2)adj[e.dst].push_back(e.src);
    } for(auto& neighbors:adj){std::sort(neighbors.begin(),neighbors.end());neighbors.erase(std::unique(neighbors.begin(),neighbors.end()),neighbors.end());} return adj;
}

std::array<float,14> features(const Graph& g, const Query& q, const std::vector<float>& full_scores, const std::vector<int>& candidates, const std::vector<int>& anchors, const std::vector<std::vector<int>>& adj, const std::vector<float>* precomputed_neighbor, int dim, int top_k, int radius, double temperature) {
    std::vector<float> sims, nbr; sims.reserve(candidates.size()); nbr.reserve(candidates.size()); std::vector<float> sum(dim);
    std::unordered_set<long long> edges;
    for(int i:candidates)for(int j:adj[i])edges.insert(edge_key(i,j));
    for(int i:candidates){ sims.push_back(full_scores[i]); if(precomputed_neighbor){nbr.push_back(dot(q.emb.data(),precomputed_neighbor->data()+size_t(i)*dim,dim));}else{std::fill(sum.begin(),sum.end(),0);auto add=[&](int j){for(int d=0;d<dim;++d)sum[d]+=g.nodes[j].emb[d];};add(i);for(int j:adj[i])add(j);double norm=0;for(float x:sum)norm+=double(x)*x;norm=std::sqrt(norm);if(norm==0)norm=1;for(float&x:sum)x=float(x/norm);nbr.push_back(dot(q.emb.data(),sum.data(),dim));}}
    std::vector<float> sorted=sims; std::sort(sorted.begin(),sorted.end()); int take=std::min(top_k,int(sorted.size())); double mean=0; for(auto it=sorted.end()-take;it!=sorted.end();++it)mean+=*it; mean/=take; double var=0; for(auto it=sorted.end()-take;it!=sorted.end();++it)var+=(*it-mean)*(*it-mean); var/=take;
    double nmax=*std::max_element(nbr.begin(),nbr.end()); double emsp=*std::max_element(nbr.begin(),nbr.end()); double esum=0;for(float v:nbr)esum+=std::exp(v-emsp);double gnn=1.0-1.0/esum;
    double best=0; std::vector<int> dist(g.nodes.size(),-1); for(int anchor:anchors){std::fill(dist.begin(),dist.end(),-1);std::queue<int>qq;qq.push(anchor);dist[anchor]=0;std::vector<float> local;while(!qq.empty()){int u=qq.front();qq.pop();local.push_back(full_scores[u]*0.5f+0.5f);if(dist[u]==radius)continue;for(int v:adj[u])if(dist[v]<0){dist[v]=dist[u]+1;qq.push(v);}}best=std::max(best,padded_top_mean(std::move(local),top_k));} double absence=1.0-best;
    double max_cov=0; std::vector<double> covs; if(!q.tokens.empty()){std::unordered_set<uint32_t> qt(q.tokens.begin(),q.tokens.end());for(int i:candidates){int count=0;for(uint32_t t:g.nodes[i].tokens)if(qt.count(t))++count;if(count){double c=double(count)/qt.size();covs.push_back(c);max_cov=std::max(max_cov,c);}}}std::sort(covs.rbegin(),covs.rend());double top_cov=0;for(int i=0;i<std::min(top_k,int(covs.size()));++i)top_cov+=covs[i];top_cov/=top_k;
    double min_gap=1e300,mean_gap=0;int gaps=0;if(!std::isnan(q.timestamp))for(int i:anchors)if(!std::isnan(g.nodes[i].timestamp)){double gap=std::abs(q.timestamp-g.nodes[i].timestamp);min_gap=std::min(min_gap,gap);mean_gap+=gap;gaps++;}if(!gaps){min_gap=mean_gap=0;}else mean_gap/=gaps;
    int edge_count=0;for(size_t i=0;i<anchors.size();++i)for(size_t j=i+1;j<anchors.size();++j)if(edges.count(edge_key(anchors[i],anchors[j])))edge_count++;double possible=std::max(1.0,double(anchors.size()*(anchors.size()-1))/2);double density=edge_count/possible;
    double sim01=0;for(int i:anchors)sim01+=std::min(1.0,std::max(0.0,double(full_scores[i]+1)/2));sim01/=std::max<size_t>(anchors.size(),1);
    return {float(energy(sims,temperature)),float(energy(nbr,temperature)),float(gnn),float(absence),*std::max_element(sims.begin(),sims.end()),float(mean),float(std::sqrt(var)),float(nmax),float(max_cov),float(top_cov),float(std::log1p(min_gap)),float(std::log1p(mean_gap)),float(density),float(sim01)};
}

std::vector<int> af_candidates(const Graph& g,const std::vector<int>& anchors){std::unordered_set<int>s(anchors.begin(),anchors.end());for(int a:anchors)for(int v:g.candidate_adj[a])s.insert(v);return {s.begin(),s.end()};}
std::vector<int> pf_candidates(const Graph& g,const Policy& p,const std::vector<float>& scores,int top_k,std::vector<int>& anchors,Policy& effective){constexpr int expansion_width=32;uint32_t active=p.mask&g.available_mask;if(!active){int best=-1;float prob=-1;for(int f=0;f<FAMILY_COUNT;++f)if((g.available_mask&(1u<<f))&&p.probabilities[f]>prob){best=f;prob=p.probabilities[f];}if(best<0)throw std::runtime_error("PF graph has no relation shard");active=1u<<best;}std::vector<int>shard;for(int i=0;i<int(g.nodes.size());++i)if(g.nodes[i].shard_mask&active)shard.push_back(i);anchors=top_nodes(scores,shard,top_k);effective=p;effective.mask=active;auto adj=routed_adjacency(g,effective,true,nullptr,true);std::unordered_set<int>seen(anchors.begin(),anchors.end());std::vector<int>frontier=anchors;for(int h=0;h<std::max(1,int(p.max_hops));++h){std::vector<int>next;for(int u:frontier){auto neighbors=adj[u];int take=std::min(expansion_width,int(neighbors.size()));std::partial_sort(neighbors.begin(),neighbors.begin()+take,neighbors.end(),[&](int a,int b){return scores[a]==scores[b]?a<b:scores[a]>scores[b];});for(int i=0;i<take;++i)if(seen.insert(neighbors[i]).second)next.push_back(neighbors[i]);}frontier.swap(next);}return {seen.begin(),seen.end()};}

void emit(std::ostream& out,const Query&q,const std::string&arch,const std::string&policy,const std::array<float,14>&legacy,const std::array<float,14>&routed,const std::array<float,14>&reliability){out<<q.id<<','<<q.label<<','<<arch<<','<<policy;for(float v:legacy)out<<','<<v;for(int i:{1,2,3,7,12})out<<','<<routed[i];for(float v:reliability)out<<','<<v;out<<'\n';}

int main(int argc,char**argv){try{
    std::string input,output,diagnostic_query;int top_k=5,radius=6,threads=16;double temperature=.07;
    for(int i=1;i<argc;++i){std::string k=argv[i];auto v=[&](){if(++i>=argc)throw std::runtime_error("Missing argument");return std::string(argv[i]);};if(k=="--input")input=v();else if(k=="--output")output=v();else if(k=="--top-k")top_k=std::stoi(v());else if(k=="--radius")radius=std::stoi(v());else if(k=="--temperature")temperature=std::stod(v());else if(k=="--threads")threads=std::stoi(v());else if(k=="--diagnostic-query")diagnostic_query=v();else throw std::runtime_error("Unknown argument "+k);}
    if(threads<=0) throw std::runtime_error("--threads must be positive");
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    std::cout<<"OpenMP query threads="<<threads<<std::endl;
    Workload w=read_workload(input);for(Graph&g:w.graphs)prepare_graph(g,w.dim);fs::create_directories(fs::path(output).parent_path());
    std::vector<std::string> query_rows(w.queries.size());int done=0;
#pragma omp parallel for schedule(dynamic,1)
    for(int query_index=0;query_index<int(w.queries.size());++query_index){
        const Query&q=w.queries[query_index];const Graph&g=w.graphs[q.graph];std::vector<float>scores(g.nodes.size());
        for(int i=0;i<int(g.nodes.size());++i)scores[i]=dot(q.emb.data(),g.nodes[i].emb.data(),w.dim);
        std::vector<int>all(g.nodes.size());std::iota(all.begin(),all.end(),0);auto global=top_nodes(scores,all,top_k);
        auto legacy=features(g,q,scores,all,global,g.candidate_adj,&g.legacy_neighbor_emb,w.dim,top_k,radius,temperature);
        auto legacy_rel=reliability_features(g,q,q.fixed,scores,all,global,radius,temperature);std::ostringstream local;emit(local,q,"legacy","fixed",legacy,legacy,legacy_rel);
        for(int mode=0;mode<2;++mode){
            const Policy&p=mode?q.shared:q.fixed;std::string name=mode?"shared":"fixed";auto af=af_candidates(g,global);std::vector<uint8_t>included(g.nodes.size(),0);for(int i:af)included[i]=1;
            auto afadj=routed_adjacency(g,p,true,&included,false);auto aff=features(g,q,scores,af,global,afadj,nullptr,w.dim,top_k,radius,temperature);auto afrel=reliability_features(g,q,p,scores,af,global,radius,temperature);emit(local,q,"af-garden",name,legacy,aff,afrel);
            std::vector<int>pa;Policy effective;auto pf=pf_candidates(g,p,scores,top_k,pa,effective);std::fill(included.begin(),included.end(),0);for(int i:pf)included[i]=1;
            auto pfadj=routed_adjacency(g,effective,true,&included,false);auto pff=features(g,q,scores,pf,pa,pfadj,nullptr,w.dim,top_k,radius,temperature);auto pfrel=reliability_features(g,q,effective,scores,pf,pa,radius,temperature);emit(local,q,"pf-garden",name,legacy,pff,pfrel);
            if(q.id==diagnostic_query){size_t links=0;for(int i:pf)links+=pfadj[i].size();
#pragma omp critical(garden_console)
                {std::cout<<"diagnostic query="<<q.id<<" policy="<<name<<" mask="<<effective.mask<<" direction="<<int(effective.direction)<<" hops="<<int(effective.max_hops)<<" candidates="<<pf.size()<<" support_links="<<links<<" normalized_energy="<<pfrel[0]<<" path_bottleneck="<<pfrel[4]<<std::endl;}
            }
        }
        query_rows[query_index]=local.str();int current;
#pragma omp atomic capture
        current=++done;
        if(current%500==0||current==int(w.queries.size())){
#pragma omp critical(garden_console)
            {std::cout<<"queries "<<current<<'/'<<w.queries.size()<<std::endl;}
        }
    }
    std::ofstream out(output);out<<"query_id,label,architecture,policy";for(int i=0;i<33;++i)out<<",f"<<i;out<<'\n';for(const auto&rows:query_rows)out<<rows;
    return 0;
}catch(const std::exception&e){std::cerr<<"garden_feature_runtime failed: "<<e.what()<<'\n';return 1;}}
