// Routes everything the fast pairs and the copper areas leave open, on a 0.1 mm grid over four layers.
//   c++ -O3 -std=c++17 -o router router.cpp;  ./router board.txt SEED SECONDS > routes.txt      (board.txt: make_routes.py)
// Environment: SAVE=file, LOAD=file (go on from saved routes), ROUTES=file (go on from routes.json: make_routes.py start), TIGHT=net (joins areas only beside its vias), VERB, WAYLESS, STUCK (reports).
// Nets may cross at first; every round a crossing costs more, until each net has found its own way (PathFinder).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
const int NX = 1000, NY = 750, N = NX * NY;
const double G = 0.1, OFF = 0.05;                                             // the grid starts at 0.05: the switch's inner pads lie there
const int LAYER[4] = {0, 2, 3, 5};
const double HALF = 0.05, CLEAR = 0.1, VIA = 0.2;
struct Box { int net, on; double x1, y1, x2, y2; int kind; };                  // on: bits of the six layers; kind 1 = drilled, 2 = hole without copper
struct Route { vector<int> cells, vias; vector<vector<int>> lines; bool ok = false; };
vector<int> wall[4], wallv;                                                    // 0 free, n only for net n, -1 for nobody
vector<int> lab[6];                                                            // piece of copper a cell belongs to
vector<int> anchor; int tight = 0;                                              // cells near a fixed via of a net; TIGHT=net: this net may join an area only there
vector<int> netOf;                                                             // piece -> net
vector<float> price[4], history[4], historyv;
vector<unsigned short> use[4], usev;
vector<pair<int, int>> dT, dTV, dVV;
double press = 0.5;
vector<char> only;                                                             // while old routes are read: the cells they use, and their vias
struct Extent { long size = 0; double x1 = 1e9, x2 = -1e9, y1 = 1e9, y2 = -1e9; };
vector<Extent> spanOf;                                                         // of every piece

vector<pair<int, int>> disc(double r) { vector<pair<int, int>> v; int n = r / G + 1; for (int j = -n; j <= n; j++) for (int i = -n; i <= n; i++) if (hypot(i, j) * G < r - 1e-9) v.push_back({i, j}); return v; }
double rect(const Box &b, double x, double y) { return hypot(max({b.x1 - x, 0., x - b.x2}), max({b.y1 - y, 0., y - b.y2})); }
void close_(vector<int> &m, const Box &b, double r, bool all) {
    for (int j = max(0, (int)((b.y1 - OFF - r) / G)); j <= min(NY - 1, (int)((b.y2 - OFF + r) / G) + 1); j++)
        for (int i = max(0, (int)((b.x1 - OFF - r) / G)); i <= min(NX - 1, (int)((b.x2 - OFF + r) / G) + 1); i++)
            if (rect(b, i * G + OFF, j * G + OFF) < r - 1e-6) { int &c = m[j * NX + i]; if (all || !b.net) c = -1; else if (c == 0) c = b.net; else if (c != b.net) c = -1; }
}
void stamp(vector<unsigned short> &m, int c, const vector<pair<int, int>> &d, int s) { int i = c % NX, j = c / NX; for (auto &q : d) { int a = i + q.first, b = j + q.second; if (a >= 0 && b >= 0 && a < NX && b < NY) m[b * NX + a] += s; } }
vector<unordered_map<int, int>> cover;                                         // for nets of several jobs: cell -> how many of them pass
// a net covers a cell once, however often its own traces pass by
void book(const Route &r, int s, int net) {
    auto *own = cover[net].bucket_count() > 1 ? &cover[net] : nullptr;
    static vector<int> seen[4], seenv; static int tick = 0;
    if (seenv.empty()) { for (auto &q : seen) q.assign(N, 0); seenv.assign(N, 0); }
    tick++;
    auto put = [&](vector<unsigned short> &m, vector<int> &was, int c, const vector<pair<int, int>> &d) { int i = c % NX, j = c / NX; for (auto &q : d) { int a = i + q.first, b = j + q.second; if (a < 0 || b < 0 || a >= NX || b >= NY) continue; int k = b * NX + a; if (was[k] != tick) { was[k] = tick; if (own) { int &h = (*own)[(&m == &usev ? 4 : int(&m - use)) * N + k]; if (s > 0 ? h++ == 0 : --h == 0) m[k] += s; } else m[k] += s; } } };
    for (int u : r.cells) { put(use[u / N], seen[u / N], u % N, dT); put(usev, seenv, u % N, dTV); }
    for (int c : r.vias) { for (int l = 0; l < 4; l++) put(use[l], seen[l], c, dTV); put(usev, seenv, c, dVV); }
}
vector<float> best; vector<int> from; vector<int> touched;
float VIACOST = 14;

// connects all pieces of one net; pieces and the found traces grow together
Route connect(int net, const vector<int> &pieces, const vector<vector<int>> &cellsOf) {
    Route R; map<int, int> up; for (int p : pieces) up[p] = p;
    auto root = [&](int p) { while (up[p] != p) p = up[p]; return p; };
    vector<vector<int>> extra(netOf.size() ? 1 : 0); map<int, vector<int>> grown;                     // cells of the new traces per group (layer*N+cell, 0..3)
    map<int, int> grownAt;                                                                            // cell -> piece
    int groups = pieces.size();
    while (groups > 1) {
        map<int, long> size; for (int p : pieces) size[root(p)] += spanOf[p].size + grown[p].size();
        int s = -1; for (auto &q : size) if (s < 0 || q.second < size[s]) s = q.first;
        for (int u : touched) { best[u] = 1e9f; from[u] = -1; } touched.clear();
        typedef pair<float, int> P; priority_queue<P, vector<P>, greater<P>> q;
        // aim: only useful if the rest is one small piece
        double tx1 = 1e9, tx2 = -1e9, ty1 = 1e9, ty2 = -1e9; for (int p : pieces) if (root(p) != s) { auto &e = spanOf[p]; tx1 = min(tx1, e.x1); tx2 = max(tx2, e.x2); ty1 = min(ty1, e.y1); ty2 = max(ty2, e.y2); for (int u : grown[p]) { double x = (u % N) % NX, y = (u % N) / NX; tx1 = min(tx1, x); tx2 = max(tx2, x); ty1 = min(ty1, y); ty2 = max(ty2, y); } }
        auto aim = [&](int c) { double x = c % NX, y = c / NX; double a = max({tx1 - x, 0., x - tx2}), b = max({ty1 - y, 0., y - ty2}); return (float)(max(a, b) + 0.41 * min(a, b)); };
        auto open = [&](int l, int c) { int w = wall[l][c]; return (w == 0 || w == net) && (only.empty() || only[l * N + c]); };
        auto seed = [&](int u6) { int l6 = u6 / N, c = u6 % N; for (int l = 0; l < 4; l++) if (LAYER[l] == l6) { if (!open(l, c)) return; int u = l * N + c; if (best[u] > 0) { best[u] = 0; from[u] = -2; touched.push_back(u); q.push({aim(c), u}); } } };
        for (int p : pieces) if (root(p) == s) { for (int u : cellsOf[p]) seed(u); for (int u : grown[p]) { int v = u; if (best[v] > 0) { best[v] = 0; from[v] = -2; touched.push_back(v); q.push({aim(v % N), v}); } } }
        int end = -1, hit = -1;
        auto *own = cover[net].bucket_count() > 1 ? &cover[net] : nullptr;
        auto foreign = [&](int n, int l, int c) { if (n && own) { auto h = own->find(l * N + c); if (h != own->end() && h->second > 0) n--; } return n; };
        auto target = [&](int l6, int c) { int p = lab[l6][c]; if (p && netOf[p] == net && up.count(p) && root(p) != s && (net != tight || spanOf[p].size < 20000 || anchor[c] == net)) return p; return 0; };
        while (!q.empty()) {
            auto [f, u] = q.top(); q.pop(); 
            if (u >= 4 * N) { int d = u % N; end = u; for (int l6 : {1, 4, 2, 3}) { int p = target(l6, d); if (p) { bool all = true; for (int o : {3, -3, 3 * NX, -3 * NX}) if (d + o < 0 || d + o >= N || lab[l6][d + o] != p) all = false; if (all) { hit = p; break; } } } break; }      // an area, reached by a via
            int l = u / N, c = u % N, i = c % NX, j = c / NX; if (f > best[u] + aim(c) + 1e-3f) continue;
            if (u != end && from[u] != -2) { int p = target(LAYER[l], c); if (p && spanOf[p].size > 20000 && l) for (int o : {12, -12, 12 * NX, -12 * NX}) if (c + o < 0 || c + o >= N || lab[LAYER[l]][c + o] != p) { p = 0; break; }      // well inside a wide area
                auto g = grownAt.find(u); if (!p && g != grownAt.end() && root(g->second) != s) p = g->second; if (p) { end = u; hit = p; break; } }
            for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) if (x || y) {
                int a = i + x, b = j + y; if (a < 5 || b < 5 || a > NX - 6 || b > NY - 6) continue; int d = b * NX + a; if (!open(l, d)) continue;
                float step = (x && y ? 1.414f : 1.f) * (price[l][d] + history[l][d] + (float)press * foreign(use[l][d], l, d));
                int v = l * N + d; float g = best[u] + step; if (from[u] >= 0 && from[u] / N == l) { int o = u - from[u]; if (o != d - c) g += 0.3f; }
                if (g < best[v] - 1e-4f) { if (best[v] > 1e8f) touched.push_back(v); best[v] = g; from[v] = u; q.push({g + aim(d), v}); } }
            int w = wallv[c]; if ((w == 0 || w == net) && from[u] != -3 && (only.empty() || only[4 * N + c])) {
                float g = best[u] + VIACOST + (price[1][c] > 3.5f || price[2][c] > 3.5f ? 25 : 0) + historyv[c] + 3 * (float)press * foreign(usev[c], 4, c);
                // an area on a layer without traces (ground) or one that traces may not enter
                int p = 0; for (int l6 : {1, 4, 2, 3}) if (!p) { p = target(l6, c); if (p) for (int o : {3, -3, 3 * NX, -3 * NX}) if (c + o < 0 || c + o >= N || lab[l6][c + o] != p) { p = 0; break; } }
                if (p) { if (g < best[u] + 1e8f) { // the end of the way is this via; compare with others through the queue
                        int v = 4 * N + c; if (g < best[v] - 1e-4f) { if (best[v] > 1e8f) touched.push_back(v); best[v] = g; from[v] = u; q.push({g, v}); } } }
                for (int m = 0; m < 4; m++) if (m != l && open(m, c)) { int v = m * N + c; if (g < best[v] - 1e-4f) { if (best[v] > 1e8f) touched.push_back(v); best[v] = g; from[v] = u; q.push({g + aim(c), v}); } }
            }
        }
        if (end < 0 || hit < 0) return R;
        vector<int> way; int u = end; while (u >= 0) { way.push_back(u); u = from[u]; } reverse(way.begin(), way.end());
        // which piece did it start from? any of the group does
        for (size_t k = 0; k < way.size(); k++) { int v = way[k]; if (v >= 4 * N) { R.vias.push_back(v % N); for (int l = 0; l < 4; l++) { grown[s].push_back(l * N + v % N); grownAt[l * N + v % N] = s; } continue; }
            R.cells.push_back(v); grown[s].push_back(v); grownAt[v] = s; if (k && way[k - 1] / N != v / N) { R.vias.push_back(v % N); for (int l = 0; l < 4; l++) if (open(l, v % N)) { grown[s].push_back(l * N + v % N); grownAt[l * N + v % N] = s; } } }
        R.lines.push_back(way); up[s] = root(hit); groups--;
    }
    R.ok = true; return R;
}

int main(int, char **a) {
    ifstream f(a[1]); mt19937 g(atoi(a[2])); double seconds = atof(a[3]); int nets, n; f >> nets >> n; vector<Box> B(n);
    for (auto &b : B) f >> b.net >> b.on >> b.x1 >> b.y1 >> b.x2 >> b.y2 >> b.kind;
    for (int l = 0; l < 4; l++) { wall[l].assign(N, 0); price[l].assign(N, l == 1 || l == 2 ? 1.1f : 1.f); history[l].assign(N, 0); use[l].assign(N, 0); }
    wallv.assign(N, 0); historyv.assign(N, 0); usev.assign(N, 0); dT = disc(2 * HALF + 0.1); dTV = disc(HALF + 0.1 + VIA); dVV = disc(2 * VIA + 0.1);
    for (auto &b : B) { double r = b.kind == 2 ? 0.1 : b.kind == 1 || min(b.x2 - b.x1, b.y2 - b.y1) > 0.5 ? 0.013 : 0; for (int l = 0; l < 4; l++) if (b.on >> LAYER[l] & 1) close_(wall[l], b, HALF + CLEAR + r, false); close_(wallv, b, VIA + CLEAR + r, false); if (b.kind) close_(wallv, b, b.kind == 1 ? 0.24 : 0.35, true); }
    // areas closed for traces: layer bits, vias too?, box runs; areas of other supplies: dearer; fast pairs nearby: dearer
    f >> n; for (int k = 0; k < n; k++) { int on, v; Box b; b.net = 0; f >> on >> v >> b.x1 >> b.y1 >> b.x2 >> b.y2; for (int l = 0; l < 4; l++) if (on >> LAYER[l] & 1) close_(wall[l], b, 0.16, true); if (v) close_(wallv, b, 0.27, true); }
    // copper that is already there: runs of cells per net and layer
    for (auto &q : lab) q.assign(N, 0); vector<int> owner[6]; for (auto &q : owner) q.assign(N, 0);
    f >> n; for (int k = 0; k < n; k++) { int net, l, j, i1, i2; f >> net >> l >> j >> i1 >> i2; for (int i = max(0, i1); i <= min(NX - 1, i2); i++) owner[l][j * NX + i] = net; }
    vector<vector<int>> cellsOf(1); netOf.push_back(0); vector<vector<int>> joined;                  // vias: cell
    f >> n; anchor.assign(N, 0); if (getenv("TIGHT")) tight = atoi(getenv("TIGHT")); vector<vector<char>> J(1, vector<char>(N, 0)); for (int k = 0; k < n; k++) { int net, i, j; f >> net >> i >> j; J[0][j * NX + i] = 1; for (int y = -7; y <= 7; y++) for (int x = -7; x <= 7; x++) if (int d = (j + y) * NX + i + x; d >= 0 && d < N) anchor[d] = net; for (int l = 0; l < 6; l++) owner[l][j * NX + i] = net; }
    for (int l = 0; l < 6; l++) for (int c = 0; c < N; c++) if (owner[l][c] && !lab[l][c]) { int id = netOf.size(); netOf.push_back(owner[l][c]); cellsOf.push_back({}); vector<int> st{l * N + c}; lab[l][c] = id;
        while (!st.empty()) { int u = st.back(); st.pop_back(); cellsOf[id].push_back(u); int m = u / N, d = u % N; auto go = [&](int m2, int d2) { if (owner[m2][d2] == owner[m][d] && !lab[m2][d2]) { lab[m2][d2] = id; st.push_back(m2 * N + d2); } };
            if (d % NX) go(m, d - 1); if (d % NX < NX - 1) go(m, d + 1); if (d >= NX) go(m, d - NX); if (d < N - NX) go(m, d + NX); if (J[0][d]) for (int k = 0; k < 6; k++) go(k, d); } }
    f >> n; for (int k = 0; k < n; k++) { int l, j, i1, i2; float p; f >> l >> j >> i1 >> i2 >> p; for (int m = 0; m < 4; m++) if (LAYER[m] == l) for (int i = max(0, i1); i <= min(NX - 1, i2); i++) price[m][j * NX + i] = max(price[m][j * NX + i], p); }
    // only pieces with a pad have to be connected
    f >> n; map<int, vector<int>> want; map<int, char> has; for (int k = 0; k < n; k++) { int net, l, i, j; f >> net >> l >> i >> j; int p = lab[l][j * NX + i]; if (p && !has[p]) { has[p] = 1; want[net].push_back(p); } }
    if (getenv("STUCK")) { // pads that no trace can leave
        for (auto &q : want) if (q.second.size() > 1) for (int p : q.second) { long free = 0, all = 0, way = 0; for (int u : cellsOf[p]) for (int l = 0; l < 4; l++) if (LAYER[l] == u / N) { all++; int c = u % N; if (wall[l][c] == 0 || wall[l][c] == q.first) { free++; for (int o : {1, -1, NX, -NX}) if (c + o >= 0 && c + o < N && !lab[LAYER[l]][c + o] && (wall[l][c + o] == 0 || wall[l][c + o] == q.first)) way++; } if (wallv[c] == 0 || wallv[c] == q.first) way++; }
            if (!way) { int u = cellsOf[p][0]; printf("%d %d %.1f %.1f %ld %ld\n", q.first, u / N, u % N % NX * G, u % N / NX * G, all, free); } }
        return 0; }
    spanOf.resize(netOf.size()); for (size_t p = 1; p < netOf.size(); p++) { auto &e = spanOf[p]; e.size = cellsOf[p].size(); for (int u : cellsOf[p]) { double x = u % N % NX, y = u % N / NX; e.x1 = min(e.x1, x); e.x2 = max(e.x2, x); e.y1 = min(e.y1, y); e.y2 = max(e.y2, y); } }
    // one job per net; a net with a wide area gets one job per piece, each to the area: they do not depend on each other
    vector<int> todo, jobNet; vector<vector<int>> jobs;
    for (auto &q : want) if (q.second.size() > 1) { int big = q.second[0]; for (int p : q.second) if (spanOf[p].size > spanOf[big].size) big = p;
        if (spanOf[big].size < 20000) { jobs.push_back(q.second); jobNet.push_back(q.first); } else for (int p : q.second) if (p != big) { jobs.push_back({p, big}); jobNet.push_back(q.first); } }
    for (size_t k = 0; k < jobs.size(); k++) todo.push_back(k);
    cover.resize(nets + 1); { map<int, int> times; for (int n : jobNet) if (++times[n] == 2) cover[n].reserve(1 << 16); }
    best.assign(5L * N, 1e9f); from.assign(5L * N, -1);
    (void)nets; vector<Route> R(jobs.size()), keep; int bestBad = 1e9; auto t0 = chrono::steady_clock::now(); auto now = [&] { return chrono::duration<double>(chrono::steady_clock::now() - t0).count(); };
    uniform_real_distribution<double> U(0, 1); press = 0.4 + 0.4 * U(g); double grow = 1.2 + 0.3 * U(g), more = 0.5 + U(g);
    shuffle(todo.begin(), todo.end(), g); vector<char> bad(jobs.size(), 1); int round = 0, still = 0; long open = 0;
    auto rebook = [&] { for (auto &m : use) fill(m.begin(), m.end(), 0); fill(usev.begin(), usev.end(), 0); for (auto &c : cover) for (auto &q : c) q.second = 0; for (int k : todo) if (R[k].ok) book(R[k], 1, jobNet[k]); };
    auto key = [&](int k) { int c = 6 * N; for (int p : jobs[k]) if (jobs[k].size() != 2 || p == jobs[k][0]) c = min(c, cellsOf[p][0]); return make_pair(jobNet[k], c); };
    auto load = [&](const char *name) {                                          // go on from an earlier result of the same board
        ifstream f(name); size_t n; f >> n; map<pair<int, int>, int> find; for (size_t k = 0; k < jobs.size(); k++) { find[key(k)] = k; bad[k] = 1; } int lost = 0;
        for (size_t r = 0; r < n; r++) { int a, b; size_t m; if (getenv("OLD")) { auto id = key(r); a = id.first; b = id.second; } else f >> a >> b; f >> m; Route q; q.ok = m > 0; q.lines.resize(m); for (auto &w : q.lines) { size_t c; f >> c; w.resize(c); for (int &u : w) f >> u;
                for (size_t i = 0; i < c; i++) { if (w[i] >= 4 * N) { q.vias.push_back(w[i] % N); continue; } q.cells.push_back(w[i]); if (i && w[i - 1] / N != w[i] / N) q.vias.push_back(w[i] % N); } }
            auto it = find.find({a, b}); if (it == find.end()) { lost++; continue; } int k = it->second; R[k] = q; bad[k] = !q.ok; }
        fprintf(stderr, "%d of %zu belong to no connection of this board\n", lost, n);
        keep = R; rebook(); for (int k : todo) { for (int u : R[k].cells) if (use[u / N][u % N] > 1) bad[k] = 1; for (int c : R[k].vias) if (usev[c] > 1) bad[k] = 1; }
        bestBad = 0; for (int k : todo) bestBad += R[k].ok ? bad[k] : 3;
        press = 20; still = 20; };
    if (getenv("LOAD")) load(getenv("LOAD"));
    if (getenv("ROUTES")) {                                                      // every connection is searched again, but only on the old traces of its net
        ifstream f(getenv("ROUTES")); string kind; map<int, vector<int>> cells; double x1, y1, x2, y2; int net, l6; double p = press; press = 0;
        while (f >> kind >> net) { if (kind == "V") { f >> x1 >> y1; int c = (int)lround((y1 - OFF) / G) * NX + (int)lround((x1 - OFF) / G); for (int l = 0; l < 5; l++) cells[net].push_back(l * N + c); continue; }
            f >> l6 >> x1 >> y1 >> x2 >> y2; int l = find(LAYER, LAYER + 4, l6) - LAYER, m = max(1, (int)ceil(max(abs(x2 - x1), abs(y2 - y1)) / G - 1e-6));
            for (int i = 0; i <= m; i++) cells[net].push_back(l * N + (int)lround((y1 + (y2 - y1) * i / m - OFF) / G) * NX + (int)lround((x1 + (x2 - x1) * i / m - OFF) / G)); }
        only.assign(5L * N, 0); int found = 0;
        for (size_t k = 0; k < jobs.size(); k++) { auto &q = cells[jobNet[k]]; if (q.empty()) continue; for (int u : q) only[u] = 1; R[k] = connect(jobNet[k], jobs[k], cellsOf); for (int u : q) only[u] = 0; if (!R[k].ok) R[k] = Route(); else found++; }
        only.clear(); (void)p; press = 12; still = 0; keep = R; rebook(); bestBad = 0;
        for (int k : todo) { bad[k] = !R[k].ok; for (int u : R[k].cells) if (use[u / N][u % N] > 1) bad[k] = 1; for (int c : R[k].vias) if (usev[c] > 1) bad[k] = 1; bestBad += R[k].ok ? bad[k] : 3; }
        fprintf(stderr, "%d of %zu connections taken over, %d in conflict\n", found, jobs.size(), (int)count_if(todo.begin(), todo.end(), [&](int k) { return R[k].ok && bad[k]; }));
    }
    while (now() < seconds) {
        for (int k : todo) if (bad[k]) { if (R[k].ok || R[k].cells.size()) book(R[k], -1, jobNet[k]); R[k] = connect(jobNet[k], jobs[k], cellsOf); if (!R[k].ok) R[k] = Route(); if (R[k].ok) book(R[k], 1, jobNet[k]); if (now() > seconds * 1.15) break; }
        int clashes = 0, badn = 0; open = 0;
        for (int k : todo) { bad[k] = 0; if (!R[k].ok) { bad[k] = 1; open++; continue; } for (int u : R[k].cells) if (use[u / N][u % N] > 1) { bad[k] = 1; clashes++; history[u / N][u % N] += more; } for (int c : R[k].vias) if (usev[c] > 1) { bad[k] = 1; clashes++; historyv[c] += 4 * more; } badn += bad[k]; }
        if (getenv("WAYLESS") && !round) for (int k : todo) if (!R[k].ok) for (int p : jobs[k]) { int u = cellsOf[p][0]; fprintf(stderr, "W %d %d %.1f %.1f %ld\n", jobNet[k], u / N, u % N % NX * G, u % N / NX * G, spanOf[p].size); }
        round++; if (getenv("VERB")) fprintf(stderr, "round %d: %d nets in conflict, %ld without a way, %d cells, press %.1f, %.0f s\n", round, badn, open, clashes, press, now());
        int score = badn + 3 * open; if (score <= bestBad) { if (score < bestBad) still = 0; else still++; bestBad = score; keep = R; } else still++;      // an equally good one replaces it: other places get their chance
        if (!badn) break;
        if (still >= 18) {
            still = -30;                                                         // rounds to settle before the next try                                          // no progress: back to the best so far, loosen everything around its conflicts and let it settle again
            R = keep; rebook(); for (int k : todo) { bad[k] = !R[k].ok; for (int u : R[k].cells) if (use[u / N][u % N] > 1) bad[k] = 1; for (int c : R[k].vias) if (usev[c] > 1) bad[k] = 1; }
            vector<char> hot((NX / 10) * (NY / 10), 0); int reach = 1 + g() % 5; vector<int> spots; auto warm = [&](int c) { int i = c % NX / 10, j = c / NX / 10; for (int y = max(0, j - reach); y <= min(NY / 10 - 1, j + reach); y++) for (int x = max(0, i - reach); x <= min(NX / 10 - 1, i + reach); x++) hot[y * (NX / 10) + x] = 1; };
            for (int k : todo) if (R[k].ok) { for (int u : R[k].cells) if (use[u / N][u % N] > 1) spots.push_back(u % N); for (int c : R[k].vias) if (usev[c] > 1) spots.push_back(c); }
            if (spots.size()) warm(spots[g() % spots.size()]);                   // one place at a time
            for (int k : todo) if (!bad[k]) for (int u : R[k].cells) { int c = u % N; if (hot[c / NX / 10 * (NX / 10) + c % NX / 10]) { bad[k] = 1; break; } }
            for (auto &h : history) for (float &v : h) v *= 0.3f; for (float &v : historyv) v *= 0.3f; more = 0.3 + 2 * U(g); VIACOST = 8 + 14 * U(g); grow = 1.1 + 0.4 * U(g);
            press = 1.5 + 10 * U(g) * U(g); } press = min(press * grow, 200.); shuffle(todo.begin(), todo.end(), g);
    }
    // what still conflicts is left out, the net with the most conflicts first
    R = keep; rebook();
    if (getenv("VERB")) for (int k : todo) if (R[k].ok) { int last = -999; for (int u : R[k].cells) if (use[u / N][u % N] > 1 && abs(u - last) > 5) { fprintf(stderr, "C %d L%d %.1f %.1f\n", jobNet[k], LAYER[u / N] + 1, u % N % NX * G, u % N / NX * G); last = u; } for (int c : R[k].vias) if (usev[c] > 1) fprintf(stderr, "C %d via %.1f %.1f\n", jobNet[k], c % NX * G, c / NX * G); }
    if (getenv("SAVE")) { ofstream f(getenv("SAVE")); f << jobs.size() << "\n"; for (size_t k = 0; k < R.size(); k++) { auto &q = R[k]; auto id = key(k); f << id.first << " " << id.second << " " << (q.ok ? q.lines.size() : 0) << "\n"; if (q.ok) for (auto &w : q.lines) { f << w.size(); for (int u : w) f << " " << u; f << "\n"; } } }
    vector<int> out; for (;;) { int w = -1, wc = 0; for (int k : todo) if (R[k].ok) { int c = 0; for (int u : R[k].cells) c += use[u / N][u % N] > 1; for (int v : R[k].vias) c += usev[v] > 1; if (c > wc) { wc = c; w = k; } } if (w < 0) break; book(R[w], -1, jobNet[w]); R[w].ok = false; out.push_back(w); }
    double len = 0; long nv = 0; for (int k : todo) if (R[k].ok) { len += R[k].cells.size() * G; nv += R[k].vias.size(); }
    fprintf(stderr, "seed %s left %zu rounds %d length %.0f vias %ld of %zu nets:", a[2], count_if(todo.begin(), todo.end(), [&](int k) { return !R[k].ok; }), round, len, nv, todo.size()); for (int k : todo) if (!R[k].ok) fprintf(stderr, " %d", jobNet[k]); fprintf(stderr, "\n");
    auto x = [&](int u) { return u % N % NX * G + OFF; }; auto y = [&](int u) { return u % N / NX * G + OFF; };
    for (int k : todo) if (R[k].ok) {
        for (auto &w : R[k].lines) for (size_t s = 0; s + 1 < w.size();) {                             // straight pieces
            size_t e = s + 1; if (w[e] >= 4 * N || w[e] / N != w[s] / N) { s = e; continue; }
            while (e + 1 < w.size() && w[e + 1] < 4 * N && w[e + 1] / N == w[s] / N && w[e + 1] - w[e] == w[s + 1] - w[s]) e++;
            printf("T %d %d %.2f %.2f %.2f %.2f\n", jobNet[k], LAYER[w[s] / N], x(w[s]), y(w[s]), x(w[e]), y(w[e])); s = e; }
        for (int v : R[k].vias) printf("V %d %.2f %.2f\n", jobNet[k], x(v), y(v)); }
}
