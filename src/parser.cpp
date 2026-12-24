#include "placer3d/parser.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace placer3d {

namespace {

class FastTokenizer {
public:
    explicit FastTokenizer(std::string data) : data_(std::move(data)), pos_(0) {}

    bool next(std::string_view& out) {
        const size_t n = data_.size();
        while (pos_ < n && static_cast<unsigned char>(data_[pos_]) <= ' ') {
            ++pos_;
        }
        if (pos_ >= n) return false;
        const size_t start = pos_;
        while (pos_ < n && static_cast<unsigned char>(data_[pos_]) > ' ') {
            ++pos_;
        }
        out = std::string_view(data_.data() + start, pos_ - start);
        return true;
    }

    std::string_view nextReq(const char* ctx) {
        std::string_view tok;
        if (!next(tok)) {
            throw std::runtime_error(std::string("Unexpected EOF while reading ") + ctx);
        }
        return tok;
    }

    int32_t nextInt(const char* ctx) {
        std::string_view tok = nextReq(ctx);
        int32_t val = 0;
        auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), val);
        if (ec != std::errc() || ptr != tok.data() + tok.size()) {
            throw std::runtime_error(std::string("Invalid integer '") + std::string(tok) +
                                     "' for " + ctx);
        }
        return val;
    }

    int32_t nextNonNegInt(const char* ctx) {
        int32_t val = nextInt(ctx);
        if (val < 0) {
            throw std::runtime_error(std::string("Expected non-negative integer for ") + ctx +
                                     ", got " + std::to_string(val));
        }
        return val;
    }

    int32_t nextPosInt(const char* ctx) {
        int32_t val = nextInt(ctx);
        if (val <= 0) {
            throw std::runtime_error(std::string("Expected positive integer for ") + ctx +
                                     ", got " + std::to_string(val));
        }
        return val;
    }

    void expect(std::string_view expected) {
        std::string_view tok = nextReq(expected.data());
        if (tok != expected) {
            throw std::runtime_error("Expected keyword '" + std::string(expected) +
                                     "', got '" + std::string(tok) + "'");
        }
    }

private:
    std::string data_;
    size_t pos_;
};

std::string readFileToString(const std::string& filename) {
    std::ifstream ifs(filename, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(buf.data(), sz)) {
        throw std::runtime_error("Failed reading file: " + filename);
    }
    return buf;
}

struct RawLibCell {
    Coord w = 0;
    Coord h = 0;
    std::vector<std::pair<std::string, PinOffset>> pins;
};

struct RawTech {
    std::string name;
    std::unordered_map<std::string, RawLibCell> cells;
    std::vector<std::string> cell_order;
};

}  // namespace

void Design::buildConnectivity() {
    const int32_t n_insts = numInsts();
    const int32_t n_nets  = numNets();

    // Build inst -> pins CSR
    std::vector<int32_t> pin_deg(n_insts, 0);
    for (const auto& np : net_pins) {
        ++pin_deg[np.inst_id];
    }
    inst_pin_start.assign(n_insts + 1, 0);
    for (int32_t i = 0; i < n_insts; ++i) {
        inst_pin_start[i + 1] = inst_pin_start[i] + pin_deg[i];
    }
    inst_pins.resize(inst_pin_start[n_insts]);
    std::vector<int32_t> cursor = inst_pin_start;
    for (int32_t net = 0; net < n_nets; ++net) {
        for (int32_t p = net_pin_start[net]; p < net_pin_start[net + 1]; ++p) {
            const auto& np = net_pins[p];
            inst_pins[cursor[np.inst_id]++] = InstPinRef{net, np.pin_id};
        }
    }

    // Build deduplicated inst -> nets CSR
    inst_net_start.assign(n_insts + 1, 0);
    inst_nets.clear();
    inst_nets.reserve(inst_pins.size());
    for (int32_t i = 0; i < n_insts; ++i) {
        inst_net_start[i] = static_cast<int32_t>(inst_nets.size());
        int32_t last_net = -1;
        for (int32_t p = inst_pin_start[i]; p < inst_pin_start[i + 1]; ++p) {
            int32_t net = inst_pins[p].net_id;
            if (net != last_net) {
                inst_nets.push_back(net);
                last_net = net;
            }
        }
    }
    inst_net_start[n_insts] = static_cast<int32_t>(inst_nets.size());
}

Design parseDesign(const std::string& filename) {
    FastTokenizer tok(readFileToString(filename));
    Design d;

    tok.expect("NumTechnologies");
    const int32_t num_techs = tok.nextPosInt("NumTechnologies");
    std::unordered_map<std::string, RawTech> raw_techs;
    raw_techs.reserve(static_cast<size_t>(num_techs) * 2);

    for (int32_t t = 0; t < num_techs; ++t) {
        tok.expect("Tech");
        RawTech rt;
        rt.name = std::string(tok.nextReq("techName"));
        if (raw_techs.find(rt.name) != raw_techs.end()) {
            throw std::runtime_error("Duplicate technology name: '" + rt.name + "'");
        }
        const int32_t lib_cnt = tok.nextNonNegInt("libCellCount");
        rt.cells.reserve(static_cast<size_t>(lib_cnt) * 2 + 1);
        rt.cell_order.reserve(lib_cnt);

        for (int32_t c = 0; c < lib_cnt; ++c) {
            tok.expect("LibCell");
            std::string cname(tok.nextReq("libCellName"));
            if (rt.cells.find(cname) != rt.cells.end()) {
                throw std::runtime_error("Duplicate LibCell '" + cname + "' in tech '" + rt.name + "'");
            }
            RawLibCell lc;
            lc.w = tok.nextPosInt("libCellSizeX");
            lc.h = tok.nextPosInt("libCellSizeY");
            const int32_t pcnt = tok.nextNonNegInt("pinCount");
            lc.pins.reserve(pcnt);
            for (int32_t p = 0; p < pcnt; ++p) {
                tok.expect("Pin");
                std::string pname(tok.nextReq("pinName"));
                Coord px = tok.nextInt("pinLocationX");
                Coord py = tok.nextInt("pinLocationY");
                lc.pins.emplace_back(std::move(pname), PinOffset{px, py});
            }
            rt.cell_order.push_back(cname);
            rt.cells.emplace(std::move(cname), std::move(lc));
        }
        std::string tname = rt.name;
        raw_techs.emplace(std::move(tname), std::move(rt));
    }

    tok.expect("DieSize");
    d.die_lx = tok.nextInt("die_lx");
    d.die_ly = tok.nextInt("die_ly");
    d.die_ux = tok.nextInt("die_ux");
    d.die_uy = tok.nextInt("die_uy");
    if (d.die_lx >= d.die_ux || d.die_ly >= d.die_uy) {
        throw std::runtime_error("Invalid DieSize bounds: lower must be strictly less than upper");
    }

    tok.expect("TopDieMaxUtil");
    d.max_util[dieIdx(Die::Top)] = tok.nextInt("TopDieMaxUtil");
    if (d.max_util[dieIdx(Die::Top)] < 0 || d.max_util[dieIdx(Die::Top)] > 100) {
        throw std::runtime_error("TopDieMaxUtil must be in [0, 100], got " +
                                 std::to_string(d.max_util[dieIdx(Die::Top)]));
    }
    tok.expect("BottomDieMaxUtil");
    d.max_util[dieIdx(Die::Bottom)] = tok.nextInt("BottomDieMaxUtil");
    if (d.max_util[dieIdx(Die::Bottom)] < 0 || d.max_util[dieIdx(Die::Bottom)] > 100) {
        throw std::runtime_error("BottomDieMaxUtil must be in [0, 100], got " +
                                 std::to_string(d.max_util[dieIdx(Die::Bottom)]));
    }

    tok.expect("TopDieRows");
    {
        auto& r = d.rows[dieIdx(Die::Top)];
        r.start_x    = tok.nextInt("TopDieRows.startX");
        r.start_y    = tok.nextInt("TopDieRows.startY");
        r.row_length = tok.nextPosInt("TopDieRows.rowLength");
        r.row_height = tok.nextPosInt("TopDieRows.rowHeight");
        r.repeat_cnt = tok.nextPosInt("TopDieRows.repeatCount");
    }
    tok.expect("BottomDieRows");
    {
        auto& r = d.rows[dieIdx(Die::Bottom)];
        r.start_x    = tok.nextInt("BottomDieRows.startX");
        r.start_y    = tok.nextInt("BottomDieRows.startY");
        r.row_length = tok.nextPosInt("BottomDieRows.rowLength");
        r.row_height = tok.nextPosInt("BottomDieRows.rowHeight");
        r.repeat_cnt = tok.nextPosInt("BottomDieRows.repeatCount");
    }

    tok.expect("TopDieTech");
    d.tech_name[dieIdx(Die::Top)] = std::string(tok.nextReq("TopDieTech"));
    tok.expect("BottomDieTech");
    d.tech_name[dieIdx(Die::Bottom)] = std::string(tok.nextReq("BottomDieTech"));

    // Canonicalize library cells & pin IDs across both dies
    auto bot_it = raw_techs.find(d.tech_name[dieIdx(Die::Bottom)]);
    if (bot_it == raw_techs.end()) {
        throw std::runtime_error("Unknown BottomDieTech: '" + d.tech_name[dieIdx(Die::Bottom)] + "'");
    }
    auto top_it = raw_techs.find(d.tech_name[dieIdx(Die::Top)]);
    if (top_it == raw_techs.end()) {
        throw std::runtime_error("Unknown TopDieTech: '" + d.tech_name[dieIdx(Die::Top)] + "'");
    }
    const RawTech& bot_rt = bot_it->second;
    const RawTech& top_rt = top_it->second;

    const size_t num_libs = bot_rt.cell_order.size();
    d.lib_cell_names = bot_rt.cell_order;
    d.lib_cells[0].resize(num_libs);
    d.lib_cells[1].resize(num_libs);

    std::unordered_map<std::string, int32_t> lib_name_to_id;
    lib_name_to_id.reserve(num_libs * 2 + 1);
    std::vector<std::unordered_map<std::string, int32_t>> lib_pin_name_to_id(num_libs);

    for (size_t i = 0; i < num_libs; ++i) {
        const std::string& cname = d.lib_cell_names[i];
        lib_name_to_id[cname] = static_cast<int32_t>(i);

        auto blc_it = bot_rt.cells.find(cname);
        if (blc_it == bot_rt.cells.end()) {
            throw std::runtime_error("Missing LibCell '" + cname + "' in BottomDieTech '" +
                                     d.tech_name[dieIdx(Die::Bottom)] + "'");
        }
        auto tlc_it = top_rt.cells.find(cname);
        if (tlc_it == top_rt.cells.end()) {
            throw std::runtime_error("Missing LibCell '" + cname + "' in TopDieTech '" +
                                     d.tech_name[dieIdx(Die::Top)] + "'");
        }
        const RawLibCell& blc = blc_it->second;
        const RawLibCell& tlc = tlc_it->second;

        d.lib_cells[0][i].w = blc.w;
        d.lib_cells[0][i].h = blc.h;
        d.lib_cells[0][i].pins.resize(blc.pins.size());

        d.lib_cells[1][i].w = tlc.w;
        d.lib_cells[1][i].h = tlc.h;
        d.lib_cells[1][i].pins.resize(blc.pins.size());

        auto& pmap = lib_pin_name_to_id[i];
        pmap.reserve(blc.pins.size() * 2 + 1);
        for (size_t p = 0; p < blc.pins.size(); ++p) {
            pmap[blc.pins[p].first] = static_cast<int32_t>(p);
            d.lib_cells[0][i].pins[p] = blc.pins[p].second;
        }
        for (const auto& [pname, poff] : tlc.pins) {
            auto it = pmap.find(pname);
            if (it == pmap.end()) {
                throw std::runtime_error("Pin mismatch between techs for cell '" + cname + "': '" + pname + "'");
            }
            d.lib_cells[1][i].pins[it->second] = poff;
        }
    }

    tok.expect("TerminalSize");
    d.term_size_x = tok.nextNonNegInt("TerminalSize.X");
    d.term_size_y = tok.nextNonNegInt("TerminalSize.Y");
    tok.expect("TerminalSpacing");
    d.term_spacing = tok.nextNonNegInt("TerminalSpacing");

    tok.expect("NumInstances");
    const int32_t num_insts = tok.nextNonNegInt("NumInstances");
    d.inst_names.resize(num_insts);
    d.inst_lib_id.resize(num_insts);
    for (int k = 0; k < 2; ++k) {
        d.inst_w[k].resize(num_insts);
        d.inst_h[k].resize(num_insts);
        d.inst_area[k].resize(num_insts);
    }
    d.inst_name_to_id.reserve(static_cast<size_t>(num_insts) * 2 + 1);

    for (int32_t i = 0; i < num_insts; ++i) {
        tok.expect("Inst");
        std::string iname(tok.nextReq("instName"));
        std::string lname(tok.nextReq("libCellName"));
        if (d.inst_name_to_id.find(iname) != d.inst_name_to_id.end()) {
            throw std::runtime_error("Duplicate instance name: '" + iname + "'");
        }
        auto lit = lib_name_to_id.find(lname);
        if (lit == lib_name_to_id.end()) {
            throw std::runtime_error("Unknown LibCell '" + lname + "' for instance '" + iname + "'");
        }
        int32_t lid = lit->second;
        d.inst_names[i] = iname;
        d.inst_lib_id[i] = lid;
        for (int k = 0; k < 2; ++k) {
            d.inst_w[k][i] = d.lib_cells[k][lid].w;
            d.inst_h[k][i] = d.lib_cells[k][lid].h;
            d.inst_area[k][i] = static_cast<Area>(d.inst_w[k][i]) * static_cast<Area>(d.inst_h[k][i]);
        }
        d.inst_name_to_id.emplace(std::move(iname), i);
    }

    tok.expect("NumNets");
    const int32_t num_nets = tok.nextNonNegInt("NumNets");
    d.net_names.resize(num_nets);
    d.net_pin_start.resize(num_nets + 1);
    d.net_pins.reserve(static_cast<size_t>(num_nets) * 4);
    d.net_name_to_id.reserve(static_cast<size_t>(num_nets) * 2 + 1);

    for (int32_t n = 0; n < num_nets; ++n) {
        tok.expect("Net");
        std::string nname(tok.nextReq("netName"));
        if (d.net_name_to_id.find(nname) != d.net_name_to_id.end()) {
            throw std::runtime_error("Duplicate net name: '" + nname + "'");
        }
        const int32_t npins = tok.nextNonNegInt("numPins");
        d.net_names[n] = nname;
        d.net_name_to_id.emplace(nname, n);
        d.net_pin_start[n] = static_cast<int32_t>(d.net_pins.size());

        for (int32_t p = 0; p < npins; ++p) {
            tok.expect("Pin");
            std::string_view ref = tok.nextReq("inst/pin");
            size_t slash = ref.find('/');
            if (slash == std::string_view::npos) {
                throw std::runtime_error("Malformed Pin token in net '" + nname + "': '" + std::string(ref) + "'");
            }
            std::string iname(ref.substr(0, slash));
            std::string pname(ref.substr(slash + 1));
            auto iit = d.inst_name_to_id.find(iname);
            if (iit == d.inst_name_to_id.end()) {
                throw std::runtime_error("Unknown instance '" + iname + "' in net '" + nname + "'");
            }
            int32_t iid = iit->second;
            int32_t lid = d.inst_lib_id[iid];
            auto pit = lib_pin_name_to_id[lid].find(pname);
            if (pit == lib_pin_name_to_id[lid].end()) {
                throw std::runtime_error("Unknown pin '" + pname + "' on instance '" + iname +
                                         "' (LibCell '" + d.lib_cell_names[lid] + "') in net '" + nname + "'");
            }
            int32_t pid = pit->second;
            d.net_pins.push_back(NetPin{iid, pid});
        }
    }
    d.net_pin_start[num_nets] = static_cast<int32_t>(d.net_pins.size());

    d.buildConnectivity();
    return d;
}

void writePlacement(const Design& design, const Placement& pl, const std::string& filename) {
    std::vector<int32_t> top_insts, bot_insts;
    top_insts.reserve(design.numInsts());
    bot_insts.reserve(design.numInsts());

    for (int32_t i = 0; i < design.numInsts(); ++i) {
        if (pl.inst_die[i] == Die::Top) top_insts.push_back(i);
        else bot_insts.push_back(i);
    }

    std::vector<int32_t> term_nets;
    term_nets.reserve(design.numNets());
    for (int32_t n = 0; n < design.numNets(); ++n) {
        if (pl.net_has_term[n]) term_nets.push_back(n);
    }

    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Cannot open output file: " + filename);
    }

    // Large output buffer for fast I/O on 220K+ instances
    std::string out;
    out.reserve(static_cast<size_t>(design.numInsts() + term_nets.size()) * 28 + 128);

    auto appendInt = [&](int64_t v) {
        char buf[32];
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
        out.append(buf, ptr);
    };

    out.append("TopDiePlacement ");
    appendInt(static_cast<int64_t>(top_insts.size()));
    out.push_back('\n');
    for (int32_t i : top_insts) {
        out.append("Inst ");
        out.append(design.inst_names[i]);
        out.push_back(' ');
        appendInt(pl.inst_x[i]);
        out.push_back(' ');
        appendInt(pl.inst_y[i]);
        out.push_back('\n');
    }

    out.append("BottomDiePlacement ");
    appendInt(static_cast<int64_t>(bot_insts.size()));
    out.push_back('\n');
    for (int32_t i : bot_insts) {
        out.append("Inst ");
        out.append(design.inst_names[i]);
        out.push_back(' ');
        appendInt(pl.inst_x[i]);
        out.push_back(' ');
        appendInt(pl.inst_y[i]);
        out.push_back('\n');
    }

    out.append("NumTerminals ");
    appendInt(static_cast<int64_t>(term_nets.size()));
    out.push_back('\n');
    for (int32_t n : term_nets) {
        out.append("Terminal ");
        out.append(design.net_names[n]);
        out.push_back(' ');
        appendInt(pl.term_x[n]);
        out.push_back(' ');
        appendInt(pl.term_y[n]);
        out.push_back('\n');
    }

    ofs.write(out.data(), static_cast<std::streamsize>(out.size()));
    if (!ofs) {
        throw std::runtime_error("Failed writing output file: " + filename);
    }
}

Placement parsePlacement(const Design& design, const std::string& filename) {
    FastTokenizer tok(readFileToString(filename));
    Placement pl;
    pl.init(design);

    tok.expect("TopDiePlacement");
    int32_t top_cnt = tok.nextNonNegInt("TopDiePlacement");
    for (int32_t k = 0; k < top_cnt; ++k) {
        tok.expect("Inst");
        std::string iname(tok.nextReq("instName"));
        Coord x = tok.nextInt("x");
        Coord y = tok.nextInt("y");
        auto it = design.inst_name_to_id.find(iname);
        if (it == design.inst_name_to_id.end()) {
            throw std::runtime_error("Unknown instance '" + iname + "' in TopDiePlacement");
        }
        int32_t id = it->second;
        pl.inst_die[id] = Die::Top;
        pl.inst_x[id]   = x;
        pl.inst_y[id]   = y;
    }

    tok.expect("BottomDiePlacement");
    int32_t bot_cnt = tok.nextNonNegInt("BottomDiePlacement");
    for (int32_t k = 0; k < bot_cnt; ++k) {
        tok.expect("Inst");
        std::string iname(tok.nextReq("instName"));
        Coord x = tok.nextInt("x");
        Coord y = tok.nextInt("y");
        auto it = design.inst_name_to_id.find(iname);
        if (it == design.inst_name_to_id.end()) {
            throw std::runtime_error("Unknown instance '" + iname + "' in BottomDiePlacement");
        }
        int32_t id = it->second;
        pl.inst_die[id] = Die::Bottom;
        pl.inst_x[id]   = x;
        pl.inst_y[id]   = y;
    }

    tok.expect("NumTerminals");
    int32_t term_cnt = tok.nextNonNegInt("NumTerminals");
    for (int32_t k = 0; k < term_cnt; ++k) {
        tok.expect("Terminal");
        std::string nname(tok.nextReq("netName"));
        Coord tx = tok.nextInt("tx");
        Coord ty = tok.nextInt("ty");
        auto it = design.net_name_to_id.find(nname);
        if (it == design.net_name_to_id.end()) {
            throw std::runtime_error("Unknown net '" + nname + "' in NumTerminals");
        }
        int32_t nid = it->second;
        pl.net_has_term[nid] = 1;
        pl.term_x[nid]       = tx;
        pl.term_y[nid]       = ty;
    }

    return pl;
}

}  // namespace placer3d
