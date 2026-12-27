/**
 * KNP 2.0 native runner for the CPU heating-force classifier experiment.
 *
 * This helper is deliberately a thin adapter over KNP's public C++ API.  All
 * neuron updates, spike routing, synaptic resource updates and plasticity
 * bookkeeping are executed by the KNP CPU backend.  The helper only
 * constructs/loads a KNP network, sends host-encoded input and teacher spikes,
 * and reads KNP state back through synchronization::get_network_copy().
 */

#include <knp/framework/backend_loader.h>
#include <knp/framework/model.h>
#include <knp/framework/model_executor.h>
#include <knp/framework/network.h>
#include <knp/framework/synchronization.h>
#include <knp/core/population.h>
#include <knp/core/projection.h>
#include <knp/core/uid.h>
#include <knp/neuron-traits/all_traits.h>
#include <knp/synapse-traits/all_traits.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

using namespace knp;

namespace
{

using MemNeuron = neuron_traits::AltAILIF;
using HeadNeuron = neuron_traits::SynapticResourceSTDPAltAILIFNeuron;
using MemParams = neuron_traits::neuron_parameters<MemNeuron>;
using HeadParams = neuron_traits::neuron_parameters<HeadNeuron>;
using DeltaSynapse = synapse_traits::DeltaSynapse;
using PlasticSynapse = synapse_traits::SynapticResourceSTDPDeltaSynapse;
using DeltaParams = synapse_traits::synapse_parameters<DeltaSynapse>;
using PlasticParams = synapse_traits::synapse_parameters<PlasticSynapse>;

constexpr float kInfResourceThreshold = 1.0e30F;

std::map<std::string, std::string> read_config(const std::string &path)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open config: " + path);
    std::map<std::string, std::string> values;
    std::string line;
    while (std::getline(in, line))
    {
        const auto hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
        std::istringstream ss(line);
        std::string key;
        if (!(ss >> key)) continue;
        std::string rest;
        std::getline(ss, rest);
        const auto first = rest.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        values[key] = rest.substr(first);
    }
    return values;
}

std::string cfg_str(const std::map<std::string, std::string> &cfg, const std::string &key,
                    const std::string &default_value = "")
{
    const auto it = cfg.find(key);
    return it == cfg.end() ? default_value : it->second;
}

int cfg_int(const std::map<std::string, std::string> &cfg, const std::string &key, int default_value = 0)
{
    const auto it = cfg.find(key);
    return it == cfg.end() ? default_value : std::stoi(it->second);
}

double cfg_double(const std::map<std::string, std::string> &cfg, const std::string &key, double default_value = 0.0)
{
    const auto it = cfg.find(key);
    return it == cfg.end() ? default_value : std::stod(it->second);
}

template <typename T>
std::vector<T> read_binary(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open binary file: " + path);
    in.seekg(0, std::ios::end);
    const auto bytes = in.tellg();
    if (bytes < 0 || static_cast<size_t>(bytes) % sizeof(T) != 0)
        throw std::runtime_error("invalid binary file size: " + path);
    in.seekg(0, std::ios::beg);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    if (!data.empty()) in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(bytes));
    if (!in) throw std::runtime_error("failed to read binary file: " + path);
    return data;
}

template <typename T>
void write_binary(const std::string &path, const std::vector<T> &data)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output file: " + path);
    if (!data.empty())
        out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (!out) throw std::runtime_error("failed to write output file: " + path);
}

struct Events
{
    std::vector<std::vector<int>> input_spikes;
    std::vector<std::vector<uint8_t>> teacher_bits;
};

Events read_events(const std::string &path, int n_outputs)
{
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open events: " + path);
    Events result;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        const auto bar = line.find('|');
        if (bar == std::string::npos) throw std::runtime_error("events line misses '|': " + path);
        std::vector<int> spikes;
        {
            std::istringstream ss(line.substr(0, bar));
            int idx = 0;
            while (ss >> idx)
            {
                if (idx < 0) throw std::runtime_error("negative input spike index: " + path);
                spikes.push_back(idx);
            }
        }
        std::vector<uint8_t> bits;
        {
            std::istringstream ss(line.substr(bar + 1));
            int bit = 0;
            while (ss >> bit) bits.push_back(static_cast<uint8_t>(bit != 0));
        }
        if (static_cast<int>(bits.size()) != n_outputs)
            throw std::runtime_error("teacher bit count does not match n_outputs: " + path);
        result.input_spikes.push_back(std::move(spikes));
        result.teacher_bits.push_back(std::move(bits));
    }
    return result;
}

struct Config
{
    std::string backend_path;
    int n_inputs = 0;
    int n_memory = 0;
    int n_hidden = 0;
    int n_outputs = 0;
    int head_fanin = 0;
    int input_delay = 1;
    int hidden_delay = 1;
    int plastic_delay = 1;
    int teacher_dopamine_delay = 2;
    int teacher_excitatory_delay = 2;
    double teacher_dopamine_weight = 0.0;
    double teacher_excitatory_weight = 0.0;
    bool memory_do_not_save = false;
    bool memory_leak_rev = true;
    bool memory_saturate = true;
    bool hidden_do_not_save = true;
    bool hidden_leak_rev = false;
    bool hidden_saturate = true;
    bool hidden_trainable = false;
    int hidden_negative_activation_threshold = 32767;
    int hidden_teacher_dopamine_delay = 2;
    int hidden_teacher_excitatory_delay = 2;
    double hidden_teacher_force_weight = 0.0;
    double hidden_teacher_dopamine_weight = 0.0;
    int memory_negative_activation_threshold = 32767;
    int head_threshold = 1;
    int head_leak = 0;
    int presentation_ticks = 1;
    bool head_do_not_save = true;
    bool head_leak_rev = false;
    bool head_saturate = true;
    double d_h = -0.1;
    int dopamine_plasticity_period = 10;
    int dopamine_plasticity_time = 10;
    double d_u = 0.0;
    int direct_start = -1;
    double direct_gain = 1.0;
    double w_min = -4.0;
    double w_max = 4.0;
    double stability = 0.0;
    double stability_change_parameter = 0.0;
    int isi_max = 10;
    double synapse_sum_threshold_coefficient = 0.0;
    double synaptic_resource_threshold = kInfResourceThreshold;
    int resource_drain_coefficient = 0;
    int output_delay_ticks = 2;
    int skip_delay = 2;
    bool write_memory_spikes = false;
};

Config parse_config(const std::string &path)
{
    const auto cfg = read_config(path);
    Config c;
    c.backend_path = cfg_str(cfg, "backend_path");
    c.n_inputs = cfg_int(cfg, "n_inputs");
    c.n_memory = cfg_int(cfg, "n_memory");
    c.n_hidden = cfg_int(cfg, "n_hidden", 0);
    c.n_outputs = cfg_int(cfg, "n_outputs");
    c.head_fanin = cfg_int(cfg, "head_fanin", 0);
    c.input_delay = cfg_int(cfg, "input_delay", 1);
    c.hidden_delay = cfg_int(cfg, "hidden_delay", 1);
    c.plastic_delay = cfg_int(cfg, "plastic_delay", 1);
    c.teacher_dopamine_delay = cfg_int(cfg, "teacher_dopamine_delay", c.input_delay + c.plastic_delay);
    c.teacher_excitatory_delay = cfg_int(cfg, "teacher_excitatory_delay", c.teacher_dopamine_delay);
    c.teacher_dopamine_weight = cfg_double(cfg, "teacher_dopamine_weight", 0.0);
    c.teacher_excitatory_weight = cfg_double(cfg, "teacher_excitatory_weight", 0.0);
    c.memory_do_not_save = cfg_int(cfg, "memory_do_not_save", 0) != 0;
    c.memory_leak_rev = cfg_int(cfg, "memory_leak_rev", 1) != 0;
    c.memory_saturate = cfg_int(cfg, "memory_saturate", 1) != 0;
    c.hidden_do_not_save = cfg_int(cfg, "hidden_do_not_save", 1) != 0;
    c.hidden_leak_rev = cfg_int(cfg, "hidden_leak_rev", 0) != 0;
    c.hidden_saturate = cfg_int(cfg, "hidden_saturate", 1) != 0;
    c.hidden_trainable = cfg_int(cfg, "hidden_trainable", 0) != 0;
    c.hidden_negative_activation_threshold =
        cfg_int(cfg, "hidden_negative_activation_threshold", 32767);
    c.hidden_teacher_dopamine_delay = cfg_int(cfg, "hidden_teacher_dopamine_delay", 2);
    c.hidden_teacher_excitatory_delay = cfg_int(cfg, "hidden_teacher_excitatory_delay", 2);
    c.hidden_teacher_force_weight = cfg_double(cfg, "hidden_teacher_force_weight", 0.0);
    c.hidden_teacher_dopamine_weight = cfg_double(cfg, "hidden_teacher_dopamine_weight", 0.0);
    c.memory_negative_activation_threshold =
        cfg_int(cfg, "memory_negative_activation_threshold", 32767);
    c.head_threshold = cfg_int(cfg, "head_threshold", 1);
    c.head_leak = cfg_int(cfg, "head_leak", 0);
    c.presentation_ticks = cfg_int(cfg, "presentation_ticks", 1);
    if (c.presentation_ticks < 1) throw std::runtime_error("invalid presentation_ticks");
    c.head_do_not_save = cfg_int(cfg, "head_do_not_save", 1) != 0;
    c.head_leak_rev = cfg_int(cfg, "head_leak_rev", 0) != 0;
    c.head_saturate = cfg_int(cfg, "head_saturate", 1) != 0;
    c.d_h = cfg_double(cfg, "d_h", -0.1);
    c.dopamine_plasticity_period = cfg_int(cfg, "dopamine_plasticity_period", 10);
    c.dopamine_plasticity_time = cfg_int(cfg, "dopamine_plasticity_time", 10);
    c.d_u = cfg_double(cfg, "d_u", 0.0);
    c.direct_start = cfg_int(cfg, "direct_start", -1);
    c.direct_gain = cfg_double(cfg, "direct_gain", 1.0);
    if (!(c.direct_gain > 0 && c.direct_gain <= 1) ||
        (c.direct_gain != 1 && (c.direct_start < 0 || c.direct_start >= c.n_memory || c.n_hidden)))
        throw std::runtime_error("invalid direct input range or gain");
    c.w_min = cfg_double(cfg, "w_min", -4.0);
    c.w_max = cfg_double(cfg, "w_max", 4.0);
    c.stability = cfg_double(cfg, "stability", 0.0);
    c.stability_change_parameter = cfg_double(cfg, "stability_change_parameter", 0.0);
    c.isi_max = cfg_int(cfg, "isi_max", 10);
    c.synapse_sum_threshold_coefficient = cfg_double(cfg, "synapse_sum_threshold_coefficient", 0.0);
    c.synaptic_resource_threshold = cfg_double(cfg, "synaptic_resource_threshold", kInfResourceThreshold);
    c.resource_drain_coefficient = cfg_int(cfg, "resource_drain_coefficient", 0);
    c.output_delay_ticks = cfg_int(cfg, "output_delay_ticks", c.input_delay + c.plastic_delay);
    c.write_memory_spikes = cfg_int(cfg, "write_memory_spikes", 0) != 0;
    c.skip_delay = cfg_int(cfg, "skip_delay", 2);
    if (c.skip_delay < 1) throw std::runtime_error("skip_delay must be >= 1");
    if (c.n_inputs <= 0 || c.n_memory <= 0 || c.n_outputs <= 0 || c.n_hidden < 0)
        throw std::runtime_error("n_inputs, n_memory and n_outputs must be positive");
    if (c.input_delay < 1 || c.hidden_delay < 1 || c.plastic_delay < 1 ||
        c.teacher_dopamine_delay < 1 || c.teacher_excitatory_delay < 1 ||
        c.hidden_teacher_dopamine_delay < 1 || c.hidden_teacher_excitatory_delay < 1)
        throw std::runtime_error("all delays must be >= 1");
    if (!(c.w_min < c.w_max)) throw std::runtime_error("w_min must be less than w_max");
    return c;
}

struct Workdir
{
    Config cfg;
    std::vector<uint16_t> memory_threshold;
    std::vector<int16_t> memory_leak;
    std::vector<int> i2m_pre;
    std::vector<int> i2m_post;
    std::vector<float> i2m_weight;
    int i2m_delay = 1;
    std::vector<uint16_t> hidden_threshold;
    std::vector<int16_t> hidden_leak;
    std::vector<int> m2h_pre;
    std::vector<int> m2h_post;
    std::vector<float> m2h_weight;
    std::vector<float> hidden_d_h;
    std::vector<float> hidden_dopa_w;
    std::vector<float> head_d_h;         // optional per-output override
    std::vector<float> teacher_dopa_w;   // optional per-output override
    std::vector<int32_t> head_threshold; // optional per-output override
    std::vector<size_t> head_edges;
    std::vector<int> skip_pre;           // optional direct input -> head plastic edges
    std::vector<int> skip_post;
    std::vector<float> skip_w_init;      // dense n_inputs x n_outputs
};

Workdir load_workdir(const std::string &dir)
{
    Workdir wd;
    wd.cfg = parse_config(dir + "/config.txt");
    const auto &cfg = wd.cfg;

    std::vector<int32_t> thr(cfg.n_memory, 1);
    std::vector<int32_t> leak(cfg.n_memory, 0);
    if (std::ifstream(dir + "/memory_thr.i32").good()) thr = read_binary<int32_t>(dir + "/memory_thr.i32");
    if (std::ifstream(dir + "/memory_leak.i32").good()) leak = read_binary<int32_t>(dir + "/memory_leak.i32");
    if (static_cast<int>(thr.size()) != cfg.n_memory || static_cast<int>(leak.size()) != cfg.n_memory)
        throw std::runtime_error("memory_thr/memory_leak size mismatch");
    wd.memory_threshold.resize(cfg.n_memory);
    wd.memory_leak.resize(cfg.n_memory);
    for (int i = 0; i < cfg.n_memory; ++i)
    {
        wd.memory_threshold[i] = static_cast<uint16_t>(std::clamp<int32_t>(thr[i], 1, 65535));
        wd.memory_leak[i] = static_cast<int16_t>(std::clamp<int32_t>(leak[i], -32768, 32767));
    }

    std::vector<int32_t> pre32, post32;
    if (std::ifstream(dir + "/i2m_pre.i32").good()) pre32 = read_binary<int32_t>(dir + "/i2m_pre.i32");
    if (std::ifstream(dir + "/i2m_post.i32").good()) post32 = read_binary<int32_t>(dir + "/i2m_post.i32");
    if (std::ifstream(dir + "/i2m_weight.f32").good()) wd.i2m_weight = read_binary<float>(dir + "/i2m_weight.f32");
    if (pre32.size() != post32.size() || pre32.size() != wd.i2m_weight.size())
        throw std::runtime_error("input->memory projection arrays have different sizes");
    wd.i2m_pre.resize(pre32.size());
    wd.i2m_post.resize(post32.size());
    for (size_t i = 0; i < pre32.size(); ++i)
    {
        if (pre32[i] < 0 || pre32[i] >= cfg.n_inputs || post32[i] < 0 || post32[i] >= cfg.n_memory)
            throw std::runtime_error("input->memory edge index out of range");
        wd.i2m_pre[i] = pre32[i];
        wd.i2m_post[i] = post32[i];
    }
    wd.i2m_delay = cfg_int(read_config(dir + "/config.txt"), "input_to_memory_delay", cfg.input_delay);
    if (cfg.n_hidden > 0)
    {
        std::vector<int32_t> hthr(cfg.n_hidden, 1);
        std::vector<int32_t> hleak(cfg.n_hidden, 0);
        if (std::ifstream(dir + "/hidden_thr.i32").good()) hthr = read_binary<int32_t>(dir + "/hidden_thr.i32");
        if (std::ifstream(dir + "/hidden_leak.i32").good()) hleak = read_binary<int32_t>(dir + "/hidden_leak.i32");
        if (static_cast<int>(hthr.size()) != cfg.n_hidden || static_cast<int>(hleak.size()) != cfg.n_hidden)
            throw std::runtime_error("hidden_thr/hidden_leak size mismatch");
        wd.hidden_threshold.resize(cfg.n_hidden);
        wd.hidden_leak.resize(cfg.n_hidden);
        for (int i = 0; i < cfg.n_hidden; ++i)
        {
            wd.hidden_threshold[i] = static_cast<uint16_t>(std::clamp<int32_t>(hthr[i], 1, 65535));
            wd.hidden_leak[i] = static_cast<int16_t>(std::clamp<int32_t>(hleak[i], -32768, 32767));
        }
        std::vector<int32_t> hpre, hpost;
        if (std::ifstream(dir + "/m2h_pre.i32").good()) hpre = read_binary<int32_t>(dir + "/m2h_pre.i32");
        if (std::ifstream(dir + "/m2h_post.i32").good()) hpost = read_binary<int32_t>(dir + "/m2h_post.i32");
        if (std::ifstream(dir + "/m2h_weight.f32").good()) wd.m2h_weight = read_binary<float>(dir + "/m2h_weight.f32");
        if (hpre.size() != hpost.size() || hpre.size() != wd.m2h_weight.size())
            throw std::runtime_error("memory->hidden projection arrays have different sizes");
        wd.m2h_pre.resize(hpre.size());
        wd.m2h_post.resize(hpost.size());
        for (size_t i = 0; i < hpre.size(); ++i)
        {
            if (hpre[i] < 0 || hpre[i] >= cfg.n_memory || hpost[i] < 0 || hpost[i] >= cfg.n_hidden)
                throw std::runtime_error("memory->hidden edge index out of range");
            wd.m2h_pre[i] = hpre[i];
            wd.m2h_post[i] = hpost[i];
        }
    }
    if (std::ifstream(dir + "/hidden_d_h.f32").good() && cfg.n_hidden > 0)
        wd.hidden_d_h = read_binary<float>(dir + "/hidden_d_h.f32");
    if (std::ifstream(dir + "/hidden_dopa_w.f32").good() && cfg.n_hidden > 0)
        wd.hidden_dopa_w = read_binary<float>(dir + "/hidden_dopa_w.f32");
    if (!wd.hidden_d_h.empty() && static_cast<int>(wd.hidden_d_h.size()) != cfg.n_hidden)
        throw std::runtime_error("hidden_d_h.f32 size mismatch");
    if (!wd.hidden_dopa_w.empty() && static_cast<int>(wd.hidden_dopa_w.size()) != cfg.n_hidden)
        throw std::runtime_error("hidden_dopa_w.f32 size mismatch");
    if (std::ifstream(dir + "/head_d_h.f32").good()) wd.head_d_h = read_binary<float>(dir + "/head_d_h.f32");
    if (cfg.head_fanin < 0 || cfg.head_fanin > cfg.n_memory)
        throw std::runtime_error("invalid head fan-in");
    if (cfg.head_fanin > 0)
    {
        if (cfg.n_hidden) throw std::runtime_error("sparse head requires memory inputs");
        const auto mask = read_binary<uint8_t>(dir + "/head_mask.u8");
        if (mask.size() != static_cast<size_t>(cfg.n_memory) * cfg.n_outputs)
            throw std::runtime_error("head mask size mismatch");
        std::vector<int> counts(cfg.n_outputs, 0);
        for (size_t i = 0; i < mask.size(); ++i)
        {
            if (mask[i] > 1) throw std::runtime_error("invalid head mask value");
            if (!mask[i]) continue;
            wd.head_edges.push_back(i);
            ++counts[i % cfg.n_outputs];
        }
        for (int count : counts)
            if (count != cfg.head_fanin) throw std::runtime_error("head mask fan-in mismatch");
    }
    if (std::ifstream(dir + "/teacher_dopa_w.f32").good())
        wd.teacher_dopa_w = read_binary<float>(dir + "/teacher_dopa_w.f32");
    if (std::ifstream(dir + "/head_threshold.i32").good())
        wd.head_threshold = read_binary<int32_t>(dir + "/head_threshold.i32");
    if (!wd.head_d_h.empty() && static_cast<int>(wd.head_d_h.size()) != cfg.n_outputs)
        throw std::runtime_error("head_d_h.f32 size mismatch");
    if (!wd.teacher_dopa_w.empty() && static_cast<int>(wd.teacher_dopa_w.size()) != cfg.n_outputs)
        throw std::runtime_error("teacher_dopa_w.f32 size mismatch");
    if (!wd.head_threshold.empty() && static_cast<int>(wd.head_threshold.size()) != cfg.n_outputs)
        throw std::runtime_error("head_threshold.i32 size mismatch");
    if (std::ifstream(dir + "/skip_pre.i32").good() && std::ifstream(dir + "/skip_post.i32").good())
    {
        const auto pre32 = read_binary<int32_t>(dir + "/skip_pre.i32");
        const auto post32 = read_binary<int32_t>(dir + "/skip_post.i32");
        if (pre32.size() != post32.size()) throw std::runtime_error("skip_pre/skip_post size mismatch");
        wd.skip_pre.resize(pre32.size());
        wd.skip_post.resize(post32.size());
        for (size_t i = 0; i < pre32.size(); ++i)
        {
            if (pre32[i] < 0 || pre32[i] >= cfg.n_inputs || post32[i] < 0 || post32[i] >= cfg.n_outputs)
                throw std::runtime_error("skip edge index out of range");
            wd.skip_pre[i] = pre32[i];
            wd.skip_post[i] = post32[i];
        }
        if (std::ifstream(dir + "/skip_w_init.f32").good())
        {
            wd.skip_w_init = read_binary<float>(dir + "/skip_w_init.f32");
            if (static_cast<int>(wd.skip_w_init.size()) != cfg.n_inputs * cfg.n_outputs)
                throw std::runtime_error("skip_w_init.f32 size mismatch");
        }
        else
        {
            wd.skip_w_init.assign(static_cast<size_t>(cfg.n_inputs) * cfg.n_outputs, 0.0F);
        }
    }
    return wd;
}

float resource_from_weight(float weight, float w_min, float w_max)
{
    if (w_min > w_max) std::swap(w_min, w_max);
    const double diff = static_cast<double>(w_max) - w_min;
    double over = static_cast<double>(weight) - w_min;
    if (over <= 0.0) return 0.0F;
    if (over >= diff - 1e-6) over = diff - 1e-6;
    return static_cast<float>(over * diff / (diff - over));
}

struct PassResult
{
    std::vector<uint8_t> spikes;          // n_samples * n_outputs
    std::vector<uint8_t> memory_spikes;   // n_samples * n_memory
    std::vector<uint8_t> hidden_spikes;   // n_samples * n_hidden (if hidden layer enabled)
    std::vector<float> weights;           // plastic_pre_count * n_outputs
    std::vector<float> skip_weights;      // n_inputs * n_outputs (zero for absent edges)
    std::vector<float> hidden_weights;    // n_memory * n_hidden (trainable hidden only; zero otherwise)
};

std::vector<float> extract_dense_weights(const core::Backend &backend, const core::UID &projection_uid,
                                         int n_pre, int n_outputs)
{
    std::vector<float> weights(static_cast<size_t>(n_pre) * n_outputs, 0.0F);
    const auto net = framework::synchronization::get_network_copy(backend);
    const auto &projection = net.get_projection<PlasticSynapse>(projection_uid);
    for (size_t i = 0; i < projection.size(); ++i)
    {
        const auto &synapse = projection[i];
        const auto &data = std::get<core::synapse_data>(synapse);
        const int pre = static_cast<int>(std::get<core::source_neuron_id>(synapse));
        const int post = static_cast<int>(std::get<core::target_neuron_id>(synapse));
        if (pre < 0 || pre >= n_pre || post < 0 || post >= n_outputs)
            throw std::runtime_error("plastic projection index out of range");
        weights[static_cast<size_t>(pre) * n_outputs + post] = data.weight_;
    }
    return weights;
}

std::vector<float> read_skip_weights_for(const std::string &weights_path, const Workdir &wd)
{
    const size_t expected = static_cast<size_t>(wd.cfg.n_inputs) * wd.cfg.n_outputs;
    const std::string companion = weights_path + ".skip.f32";
    if (std::ifstream(companion).good())
    {
        auto weights = read_binary<float>(companion);
        if (weights.size() != expected)
            throw std::runtime_error("skip weights file size mismatch: " + companion);
        return weights;
    }
    if (wd.skip_pre.empty()) return std::vector<float>(expected, 0.0F);
    if (!wd.skip_w_init.empty()) return wd.skip_w_init;
    throw std::runtime_error("skip projection configured but skip weights are missing: " + companion);
}

std::vector<float> read_hidden_weights_for(const std::string &weights_path, const Workdir &wd)
{
    const size_t expected = static_cast<size_t>(wd.cfg.n_memory) * wd.cfg.n_hidden;
    if (!wd.cfg.hidden_trainable) return std::vector<float>(expected, 0.0F);
    const std::string companion = weights_path + ".hidden.f32";
    if (std::ifstream(companion).good())
    {
        auto weights = read_binary<float>(companion);
        if (weights.size() != expected)
            throw std::runtime_error("hidden weights file size mismatch: " + companion);
        return weights;
    }
    if (!wd.m2h_weight.empty() && wd.m2h_weight.size() == expected)
        return std::vector<float>(wd.m2h_weight.begin(), wd.m2h_weight.end());
    throw std::runtime_error("trainable hidden configured but hidden weights are missing: " + companion);
}

PassResult run_sequence(const Workdir &wd, const std::vector<float> &weights_in,
                        const std::vector<float> &skip_weights_in,
                        const std::vector<float> &hidden_weights_in,
                        const std::vector<std::vector<int>> &inputs,
                        const std::vector<std::vector<uint8_t>> &teacher,
                        bool teacher_enabled, bool learning_enabled, int teacher_phase)
{
    const auto &cfg = wd.cfg;
    const int n_samples = static_cast<int>(inputs.size());
    if (cfg.presentation_ticks > 1 && n_samples % cfg.presentation_ticks != 0)
        throw std::runtime_error("incomplete presentation window");
    if (static_cast<int>(teacher.size()) != n_samples)
        throw std::runtime_error("input/teacher sample count mismatch");
    const int plastic_pre_count = cfg.n_hidden > 0 ? cfg.n_hidden : cfg.n_memory;
    if (static_cast<int>(weights_in.size()) != plastic_pre_count * cfg.n_outputs)
        throw std::runtime_error("plastic weight matrix size mismatch");
    for (const auto &row : inputs)
        for (int idx : row)
            if (idx < 0 || idx >= cfg.n_inputs) throw std::runtime_error("input spike index out of range");
    for (const auto &row : teacher)
        if (static_cast<int>(row.size()) != cfg.n_outputs)
            throw std::runtime_error("teacher bit count mismatch");
    if (cfg.hidden_trainable && static_cast<int>(hidden_weights_in.size()) != cfg.n_memory * cfg.n_hidden)
        throw std::runtime_error("hidden weight matrix size mismatch");
    const int phase = teacher_phase;
    const bool head_teacher_enabled = teacher_enabled && (phase == 1 || phase == 3);
    const bool hidden_teacher_enabled =
        teacher_enabled && cfg.hidden_trainable && (phase == 2 || phase == 3);
    const bool head_learning = learning_enabled && (phase == 1 || phase == 3);
    const bool hidden_learning = learning_enabled && cfg.hidden_trainable && (phase == 2 || phase == 3);
    const bool any_learning = head_learning || hidden_learning;

    const core::UID mem_uid, hidden_uid, head_uid, i2m_uid, m2h_uid, plastic_uid, skip_uid;
    const core::UID teacher_dop_uid, teacher_exc_uid;
    const core::UID input_ch_uid, output_ch_uid;

    MemParams mem_default;
    mem_default.activation_threshold_ = 1;
    mem_default.potential_leak_ = 0;
    mem_default.potential_reset_value_ = 0;
    mem_default.negative_activation_threshold_ = static_cast<uint16_t>(
        std::clamp(cfg.memory_negative_activation_threshold, 1, 32767));
    mem_default.is_diff_ = false;
    mem_default.is_reset_ = true;
    mem_default.leak_rev_ = cfg.memory_leak_rev;
    mem_default.saturate_ = cfg.memory_saturate;
    mem_default.do_not_save_ = cfg.memory_do_not_save;
    mem_default.potential_ = 0.0F;
    mem_default.pre_impact_potential_ = 0.0F;

    core::Population<MemNeuron> memory(
        mem_uid,
        [&](size_t idx)
        {
            MemParams p = mem_default;
            p.activation_threshold_ = wd.memory_threshold[idx];
            p.potential_leak_ = wd.memory_leak[idx];
            return p;
        },
        static_cast<size_t>(cfg.n_memory));

    const bool has_hidden = cfg.n_hidden > 0;

    HeadParams head_default;
    head_default.activation_threshold_ = static_cast<uint16_t>(std::clamp(cfg.head_threshold, 1, 65535));
    head_default.potential_leak_ = static_cast<int16_t>(std::clamp(cfg.head_leak, -32768, 32767));
    head_default.potential_reset_value_ = 0;
    head_default.negative_activation_threshold_ = cfg.presentation_ticks > 1 ? 0 : 32767;
    head_default.is_diff_ = false;
    head_default.is_reset_ = true;
    head_default.leak_rev_ = cfg.head_leak_rev;
    head_default.saturate_ = cfg.head_saturate;
    head_default.do_not_save_ = cfg.head_do_not_save;
    head_default.potential_ = 0.0F;
    head_default.pre_impact_potential_ = 0.0F;
    head_default.synapse_sum_threshold_coefficient_ =
        static_cast<float>(cfg.synapse_sum_threshold_coefficient);
    head_default.dopamine_plasticity_time_ = static_cast<uint32_t>(cfg.dopamine_plasticity_time);
    head_default.free_synaptic_resource_ = 0.0F;
    head_default.synaptic_resource_threshold_ = static_cast<float>(cfg.synaptic_resource_threshold);
    head_default.resource_drain_coefficient_ = static_cast<uint32_t>(cfg.resource_drain_coefficient);
    head_default.stability_ = static_cast<float>(cfg.stability);
    head_default.stability_change_parameter_ = static_cast<float>(cfg.stability_change_parameter);
    head_default.stability_change_at_isi_ = 0.0F;
    head_default.isi_max_ = static_cast<uint32_t>(cfg.isi_max);
    head_default.d_h_ = static_cast<float>(cfg.d_h);
    head_default.isi_status_ = neuron_traits::ISIPeriodType::not_in_period;
    head_default.last_step_ = 0;
    head_default.last_spike_step_ = 0;
    head_default.first_isi_spike_ = 0;
    head_default.is_being_forced_ = false;
    head_default.dopamine_value_ = 0.0;
    head_default.additional_threshold_ = 0.0;

    core::Population<HeadNeuron> head(
        head_uid,
        [&](size_t idx)
        {
            HeadParams p = head_default;
            if (!wd.head_d_h.empty()) p.d_h_ = wd.head_d_h[idx];
            if (!wd.head_threshold.empty())
                p.activation_threshold_ =
                    static_cast<uint16_t>(std::clamp<int32_t>(wd.head_threshold[idx], 1, 65535));
            return p;
        },
        static_cast<size_t>(cfg.n_outputs));

    std::optional<core::Population<MemNeuron>> hidden_fixed_pop;
    std::optional<core::Population<HeadNeuron>> hidden_train_pop;
    if (has_hidden)
    {
        if (cfg.hidden_trainable)
        {
            HeadParams hidden_default = head_default;
            hidden_default.do_not_save_ = cfg.hidden_do_not_save;
            hidden_default.leak_rev_ = cfg.hidden_leak_rev;
            hidden_default.saturate_ = cfg.hidden_saturate;
            hidden_default.negative_activation_threshold_ = static_cast<uint16_t>(
                std::clamp(cfg.hidden_negative_activation_threshold, 1, 32767));
            hidden_train_pop.emplace(
                hidden_uid,
                [&](size_t idx)
                {
                    HeadParams p = hidden_default;
                    p.activation_threshold_ = wd.hidden_threshold[idx];
                    p.potential_leak_ = wd.hidden_leak[idx];
                    if (!wd.hidden_d_h.empty()) p.d_h_ = wd.hidden_d_h[idx];
                    return p;
                },
                static_cast<size_t>(cfg.n_hidden));
        }
        else
        {
            hidden_fixed_pop.emplace(
                hidden_uid,
                [&](size_t idx)
                {
                    MemParams p = mem_default;
                    p.activation_threshold_ = wd.hidden_threshold[idx];
                    p.potential_leak_ = wd.hidden_leak[idx];
                    p.do_not_save_ = cfg.hidden_do_not_save;
                    p.leak_rev_ = cfg.hidden_leak_rev;
                    p.saturate_ = cfg.hidden_saturate;
                    p.negative_activation_threshold_ = static_cast<uint16_t>(
                        std::clamp(cfg.hidden_negative_activation_threshold, 1, 32767));
                    return p;
                },
                static_cast<size_t>(cfg.n_hidden));
        }
    }

    DeltaParams i2m_params;
    i2m_params.output_type_ = synapse_traits::OutputType::EXCITATORY;
    i2m_params.delay_ = static_cast<uint32_t>(wd.i2m_delay);
    core::Projection<DeltaSynapse> i2m(
        i2m_uid, core::UID(false), mem_uid,
        [&](size_t idx) -> std::optional<core::Projection<DeltaSynapse>::Synapse>
        {
            DeltaParams p = i2m_params;
            p.weight_ = wd.i2m_weight[idx];
            return std::make_tuple(p, wd.i2m_pre[idx], wd.i2m_post[idx]);
        },
        wd.i2m_pre.size());

    PlasticParams plastic_params;
    plastic_params.output_type_ = synapse_traits::OutputType::EXCITATORY;
    plastic_params.delay_ = static_cast<uint32_t>(cfg.plastic_delay);
    plastic_params.rule_.w_min_ = static_cast<float>(cfg.w_min);
    plastic_params.rule_.w_max_ = static_cast<float>(cfg.w_max);
    plastic_params.rule_.d_u_ = static_cast<float>(cfg.d_u);
    plastic_params.rule_.dopamine_plasticity_period_ = static_cast<uint32_t>(cfg.dopamine_plasticity_period);
    plastic_params.rule_.last_spike_step_ = 0;
    plastic_params.rule_.had_hebbian_update_ = false;
    plastic_params.rule_.has_contributed_ = false;
    const size_t n_plastic = cfg.head_fanin ? wd.head_edges.size()
                                            : static_cast<size_t>(plastic_pre_count) * cfg.n_outputs;
    const core::UID plastic_pre_uid = has_hidden ? hidden_uid : mem_uid;
    core::Projection<PlasticSynapse> plastic(
        plastic_uid, plastic_pre_uid, head_uid,
        [&](size_t idx) -> std::optional<core::Projection<PlasticSynapse>::Synapse>
        {
            PlasticParams p = plastic_params;
            if (cfg.head_fanin) idx = wd.head_edges[idx];
            const int pre = static_cast<int>(idx / cfg.n_outputs);
            const int post = static_cast<int>(idx % cfg.n_outputs);
            p.weight_ = weights_in[static_cast<size_t>(pre) * cfg.n_outputs + post];
            // Input weights already include the gain. Restore resource from the
            // actual per-edge bounds without applying the gain again each epoch.
            if (cfg.direct_start >= 0 && pre >= cfg.direct_start)
            {
                p.rule_.w_min_ *= static_cast<float>(cfg.direct_gain);
                p.rule_.w_max_ *= static_cast<float>(cfg.direct_gain);
            }
            p.rule_.synaptic_resource_ =
                resource_from_weight(p.weight_, p.rule_.w_min_, p.rule_.w_max_);
            return std::make_tuple(p, pre, post);
        },
        n_plastic);
    if (head_learning) plastic.unlock_weights();
    else plastic.lock_weights();

    const bool has_skip = !wd.skip_pre.empty();
    if (has_skip && skip_weights_in.size() != static_cast<size_t>(cfg.n_inputs) * cfg.n_outputs)
        throw std::runtime_error("skip weight matrix size mismatch");
    PlasticParams skip_params = plastic_params;
    skip_params.delay_ = static_cast<uint32_t>(cfg.skip_delay);
    core::Projection<PlasticSynapse> skip_plastic(
        skip_uid, core::UID(false), head_uid,
        [&](size_t idx) -> std::optional<core::Projection<PlasticSynapse>::Synapse>
        {
            if (idx >= wd.skip_pre.size()) return std::nullopt;
            PlasticParams p = skip_params;
            const int pre = wd.skip_pre[idx];
            const int post = wd.skip_post[idx];
            p.weight_ = skip_weights_in[static_cast<size_t>(pre) * cfg.n_outputs + post];
            p.rule_.synaptic_resource_ =
                resource_from_weight(p.weight_, static_cast<float>(cfg.w_min), static_cast<float>(cfg.w_max));
            return std::make_tuple(p, pre, post);
        },
        has_skip ? wd.skip_pre.size() : 0);
    if (!has_skip) skip_plastic.lock_weights();
    else if (head_learning) skip_plastic.unlock_weights();
    else skip_plastic.lock_weights();

    std::optional<core::Projection<DeltaSynapse>> m2h_fixed;
    std::optional<core::Projection<PlasticSynapse>> m2h_plastic;
    if (has_hidden)
    {
        if (cfg.hidden_trainable)
        {
            PlasticParams m2h_params = plastic_params;
            m2h_params.delay_ = static_cast<uint32_t>(cfg.hidden_delay);
            m2h_plastic.emplace(
                m2h_uid, mem_uid, hidden_uid,
                [&](size_t idx) -> std::optional<core::Projection<PlasticSynapse>::Synapse>
                {
                    if (idx >= wd.m2h_pre.size()) return std::nullopt;
                    PlasticParams p = m2h_params;
                    const int pre = wd.m2h_pre[idx];
                    const int post = wd.m2h_post[idx];
                    p.weight_ = hidden_weights_in[static_cast<size_t>(pre) * cfg.n_hidden + post];
                    p.rule_.synaptic_resource_ = resource_from_weight(
                        p.weight_, static_cast<float>(cfg.w_min), static_cast<float>(cfg.w_max));
                    return std::make_tuple(p, pre, post);
                },
                wd.m2h_pre.size());
            if (hidden_learning) m2h_plastic->unlock_weights();
            else m2h_plastic->lock_weights();
        }
        else
        {
            DeltaParams m2h_params;
            m2h_params.output_type_ = synapse_traits::OutputType::EXCITATORY;
            m2h_params.delay_ = static_cast<uint32_t>(cfg.hidden_delay);
            m2h_fixed.emplace(
                m2h_uid, mem_uid, hidden_uid,
                [&](size_t idx) -> std::optional<core::Projection<DeltaSynapse>::Synapse>
                {
                    DeltaParams p = m2h_params;
                    p.weight_ = wd.m2h_weight[idx];
                    return std::make_tuple(p, wd.m2h_pre[idx], wd.m2h_post[idx]);
                },
                wd.m2h_pre.size());
        }
    }

    DeltaParams teacher_dop_params;
    teacher_dop_params.output_type_ = synapse_traits::OutputType::DOPAMINE;
    teacher_dop_params.weight_ = static_cast<float>(cfg.teacher_dopamine_weight);
    teacher_dop_params.delay_ = static_cast<uint32_t>(cfg.teacher_dopamine_delay);
    // KNP 2.0 ModelLoader::init_channels groups input channels by unordered
    // bucket (issue #146), so two distinct channel UIDs can collide and the
    // second generator is silently dropped.  All presynaptic sources therefore
    // share one input channel; teacher lines use offsets after input lines.
    const int teacher_dop_base = cfg.n_inputs;
    const int teacher_force_base = cfg.n_inputs + cfg.n_outputs;
    core::Projection<DeltaSynapse> teacher_dop(
        teacher_dop_uid, core::UID(false), head_uid,
        [&](size_t idx) -> std::optional<core::Projection<DeltaSynapse>::Synapse>
        {
            if (idx >= static_cast<size_t>(cfg.n_outputs)) return std::nullopt;
            DeltaParams p = teacher_dop_params;
            if (!wd.teacher_dopa_w.empty()) p.weight_ = wd.teacher_dopa_w[idx];
            return std::make_tuple(p, teacher_dop_base + static_cast<int>(idx), static_cast<int>(idx));
        },
        static_cast<size_t>(cfg.n_outputs));

    // The teacher forcing projection deliberately uses the resource-STDP
    // synapse type: KNP sets `is_forcing_` for ordinary DeltaSynapse
    // projections, which would suppress the Hebbian part of the local rule.
    // Keeping w_min/w_max in a tiny band around the forcing weight fixes its
    // weight while still letting the head neuron see a non-forcing excitation.
    const float force_w = static_cast<float>(cfg.teacher_excitatory_weight);
    const float force_half_range = std::max(0.1F, std::fabs(force_w) * 0.002F);
    PlasticParams teacher_exc_params;
    teacher_exc_params.output_type_ = synapse_traits::OutputType::EXCITATORY;
    teacher_exc_params.delay_ = static_cast<uint32_t>(cfg.teacher_excitatory_delay);
    teacher_exc_params.weight_ = force_w;
    teacher_exc_params.rule_.w_min_ = force_w - force_half_range;
    teacher_exc_params.rule_.w_max_ = force_w + force_half_range;
    teacher_exc_params.rule_.d_u_ = 0.0F;
    teacher_exc_params.rule_.dopamine_plasticity_period_ = static_cast<uint32_t>(cfg.dopamine_plasticity_period);
    teacher_exc_params.rule_.last_spike_step_ = 0;
    teacher_exc_params.rule_.had_hebbian_update_ = false;
    teacher_exc_params.rule_.has_contributed_ = false;
    teacher_exc_params.rule_.synaptic_resource_ =
        resource_from_weight(force_w, teacher_exc_params.rule_.w_min_, teacher_exc_params.rule_.w_max_);
    core::Projection<PlasticSynapse> teacher_exc(
        teacher_exc_uid, core::UID(false), head_uid,
        [&](size_t idx) -> std::optional<core::Projection<PlasticSynapse>::Synapse>
        {
            if (idx >= static_cast<size_t>(cfg.n_outputs)) return std::nullopt;
            return std::make_tuple(
                teacher_exc_params, teacher_force_base + static_cast<int>(idx), static_cast<int>(idx));
        },
        static_cast<size_t>(cfg.n_outputs));

    const int teacher_force_hidden_base = cfg.n_inputs + 2 * cfg.n_outputs;
    const core::UID hidden_dop_uid, hidden_force_uid;
    std::optional<core::Projection<DeltaSynapse>> hidden_teacher_dop;
    std::optional<core::Projection<PlasticSynapse>> hidden_teacher_force;
    if (has_hidden && cfg.hidden_trainable)
    {
        DeltaParams hdop_params;
        hdop_params.output_type_ = synapse_traits::OutputType::DOPAMINE;
        hdop_params.delay_ = static_cast<uint32_t>(cfg.hidden_teacher_dopamine_delay);
        hdop_params.weight_ = static_cast<float>(cfg.hidden_teacher_dopamine_weight);
        hidden_teacher_dop.emplace(
            hidden_dop_uid, core::UID(false), hidden_uid,
            [&](size_t idx) -> std::optional<core::Projection<DeltaSynapse>::Synapse>
            {
                if (idx >= static_cast<size_t>(cfg.n_hidden)) return std::nullopt;
                const int group = std::min(
                    cfg.n_outputs - 1, static_cast<int>(idx * cfg.n_outputs / cfg.n_hidden));
                DeltaParams p = hdop_params;
                if (!wd.hidden_dopa_w.empty()) p.weight_ = wd.hidden_dopa_w[idx];
                return std::make_tuple(p, teacher_dop_base + group, static_cast<int>(idx));
            },
            static_cast<size_t>(cfg.n_hidden));
        const float hforce_w = static_cast<float>(cfg.hidden_teacher_force_weight);
        if (hforce_w != 0.0F)
        {
            const float hforce_range = std::max(0.1F, std::fabs(hforce_w) * 0.002F);
            PlasticParams hforce_params;
            hforce_params.output_type_ = synapse_traits::OutputType::EXCITATORY;
            hforce_params.delay_ = static_cast<uint32_t>(cfg.hidden_teacher_excitatory_delay);
            hforce_params.weight_ = hforce_w;
            hforce_params.rule_.w_min_ = hforce_w - hforce_range;
            hforce_params.rule_.w_max_ = hforce_w + hforce_range;
            hforce_params.rule_.d_u_ = 0.0F;
            hforce_params.rule_.dopamine_plasticity_period_ =
                static_cast<uint32_t>(cfg.dopamine_plasticity_period);
            hforce_params.rule_.last_spike_step_ = 0;
            hforce_params.rule_.had_hebbian_update_ = false;
            hforce_params.rule_.has_contributed_ = false;
            hforce_params.rule_.synaptic_resource_ = resource_from_weight(
                hforce_w, hforce_params.rule_.w_min_, hforce_params.rule_.w_max_);
            hidden_teacher_force.emplace(
                hidden_force_uid, core::UID(false), hidden_uid,
                [&](size_t idx) -> std::optional<core::Projection<PlasticSynapse>::Synapse>
                {
                    if (idx >= static_cast<size_t>(cfg.n_hidden)) return std::nullopt;
                    return std::make_tuple(
                        hforce_params, teacher_force_hidden_base + static_cast<int>(idx),
                        static_cast<int>(idx));
                },
                static_cast<size_t>(cfg.n_hidden));
            hidden_teacher_force->lock_weights();
        }
    }

    framework::Network net;
    net.add_population(std::move(memory));
    if (has_hidden)
    {
        if (cfg.hidden_trainable) net.add_population(std::move(*hidden_train_pop));
        else net.add_population(std::move(*hidden_fixed_pop));
        if (cfg.hidden_trainable) net.add_projection(std::move(*m2h_plastic));
        else net.add_projection(std::move(*m2h_fixed));
    }
    net.add_population(std::move(head));
    net.add_projection(std::move(i2m));
    net.add_projection(std::move(plastic));
    if (has_skip) net.add_projection(std::move(skip_plastic));
    net.add_projection(std::move(teacher_dop));
    net.add_projection(std::move(teacher_exc));
    if (hidden_teacher_dop) net.add_projection(std::move(*hidden_teacher_dop));
    if (hidden_teacher_force) net.add_projection(std::move(*hidden_teacher_force));

    framework::Model model(std::move(net));
    model.add_input_channel(input_ch_uid, i2m_uid);
    if (has_skip) model.add_input_channel(input_ch_uid, skip_uid);
    model.add_input_channel(input_ch_uid, teacher_dop_uid);
    if (cfg.teacher_excitatory_weight != 0.0)
        model.add_input_channel(input_ch_uid, teacher_exc_uid);
    if (has_hidden && cfg.hidden_trainable)
    {
        model.add_input_channel(input_ch_uid, hidden_dop_uid);
        if (cfg.hidden_teacher_force_weight != 0.0)
            model.add_input_channel(input_ch_uid, hidden_force_uid);
    }
    // One output channel for both populations: KNP 2.0 has the same
    // unordered-bucket collision bug for output channels as for input channels.
    model.add_output_channel(output_ch_uid, head_uid);
    model.add_output_channel(output_ch_uid, mem_uid);
    if (has_hidden) model.add_output_channel(output_ch_uid, hidden_uid);

    framework::ModelLoader::InputChannelMap channel_map;
    channel_map.emplace(
        input_ch_uid,
        [&inputs, &teacher, teacher_enabled, teacher_dop_base, teacher_force_base,
         teacher_force_hidden_base, head_teacher_enabled, hidden_teacher_enabled, &cfg](
            core::Step step) -> core::messaging::SpikeData
        {
            core::messaging::SpikeData data;
            if (step < inputs.size())
                data.insert(data.end(), inputs[step].begin(), inputs[step].end());
            if (teacher_enabled && step < teacher.size() &&
                (step + 1) % cfg.presentation_ticks == 0)
            {
                for (size_t i = 0; i < teacher[step].size(); ++i)
                {
                    if (teacher[step][i] && (head_teacher_enabled || hidden_teacher_enabled))
                        data.push_back(teacher_dop_base + static_cast<int>(i));
                    if (head_teacher_enabled && cfg.teacher_excitatory_weight != 0.0)
                        data.push_back(teacher_force_base + static_cast<int>(i));
                }
                if (hidden_teacher_enabled && cfg.hidden_teacher_force_weight != 0.0)
                    for (int h = 0; h < cfg.n_hidden; ++h)
                        data.push_back(teacher_force_hidden_base + h);
            }
            return data;
        });

    framework::BackendLoader loader;
    auto backend = loader.load(cfg.backend_path);
    framework::ModelExecutor executor(model, backend, std::move(channel_map));
    if (!any_learning) executor.stop_learning();
    auto &output = executor.get_loader().get_output_channel(output_ch_uid);

    const int total_steps = n_samples + cfg.output_delay_ticks;
    // OutputChannel::update copies the entire unread buffer on each KNP
    // step. Drain bounded batches without restarting the executor or STDP.
    std::vector<core::messaging::SpikeMessage> messages;
    core::Step first = 0;
    auto drain = [&](core::Step end)
    {
        auto batch = output.read_some_from_buffer(first, end);
        for (auto &msg : batch) messages.push_back(std::move(msg));
        first = end + 1;
    };
    executor.start([&](core::Step step)
    {
        if (step > 128 && step % 128 == 0) drain(step - 129);
        return step < static_cast<core::Step>(total_steps);
    });
    output.update();
    drain(static_cast<core::Step>(total_steps + 100));
    PassResult result;
    result.spikes.assign(static_cast<size_t>(n_samples) * cfg.n_outputs, 0);
    result.memory_spikes.assign(static_cast<size_t>(n_samples) * cfg.n_memory, 0);
    result.hidden_spikes.assign(static_cast<size_t>(n_samples) * cfg.n_hidden, 0);
    for (const auto &message : messages)
    {
        if (has_hidden && message.header_.sender_uid_ == hidden_uid)
        {
            const long sample = static_cast<long>(message.header_.send_time_) - (wd.i2m_delay + cfg.hidden_delay);
            if (sample < 0 || sample >= n_samples) continue;
            for (const auto neuron : message.neuron_indexes_)
            {
                if (neuron >= static_cast<size_t>(cfg.n_hidden)) continue;
                result.hidden_spikes[static_cast<size_t>(sample) * cfg.n_hidden + neuron] = 1;
            }
            continue;
        }
        if (message.header_.sender_uid_ == mem_uid)
        {
            const long sample = static_cast<long>(message.header_.send_time_) - wd.i2m_delay;
            if (sample < 0 || sample >= n_samples) continue;
            for (const auto neuron : message.neuron_indexes_)
            {
                if (neuron >= static_cast<size_t>(cfg.n_memory)) continue;
                result.memory_spikes[static_cast<size_t>(sample) * cfg.n_memory + neuron] = 1;
            }
            continue;
        }
        if (message.header_.sender_uid_ != head_uid) continue;
        const long sample = static_cast<long>(message.header_.send_time_) - cfg.output_delay_ticks;
        if (sample < 0 || sample >= n_samples) continue;
        for (const auto neuron : message.neuron_indexes_)
        {
            if (neuron >= static_cast<size_t>(cfg.n_outputs)) continue;
            result.spikes[static_cast<size_t>(sample) * cfg.n_outputs + neuron] = 1;
        }
    }
    result.weights = extract_dense_weights(*backend, plastic_uid, plastic_pre_count, cfg.n_outputs);
    result.skip_weights.assign(static_cast<size_t>(cfg.n_inputs) * cfg.n_outputs, 0.0F);
    if (has_skip)
        result.skip_weights = extract_dense_weights(*backend, skip_uid, cfg.n_inputs, cfg.n_outputs);
    result.hidden_weights.assign(static_cast<size_t>(cfg.n_memory) * cfg.n_hidden, 0.0F);
    if (cfg.hidden_trainable)
        result.hidden_weights = extract_dense_weights(*backend, m2h_uid, cfg.n_memory, cfg.n_hidden);
    return result;
}

std::vector<float> read_weights(const std::string &path, int n_memory, int n_outputs)
{
    auto weights = read_binary<float>(path);
    if (static_cast<int>(weights.size()) != n_memory * n_outputs)
        throw std::runtime_error("weights file size mismatch: " + path);
    return weights;
}

std::string json_escape(const std::string &s)
{
    std::string out;
    for (char c : s)
    {
        if (c == '\\' || c == '"') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string json_numbers(const std::vector<float> &values)
{
    std::ostringstream ss;
    ss << std::setprecision(9);
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i)
    {
        if (i) ss << ", ";
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

int run_probe(const std::string &report_path, const std::string &backend_path)
{
    Workdir wd;
    wd.cfg.backend_path = backend_path;
    wd.cfg.n_inputs = 2;
    wd.cfg.n_memory = 2;
    wd.cfg.n_outputs = 2;
    wd.cfg.input_delay = 1;
    wd.cfg.plastic_delay = 1;
    wd.cfg.teacher_dopamine_delay = 2;
    wd.cfg.teacher_excitatory_delay = 2;
    wd.cfg.teacher_dopamine_weight = 1.0;
    wd.cfg.teacher_excitatory_weight = 0.0;
    wd.cfg.memory_do_not_save = true;
    wd.cfg.memory_leak_rev = false;
    wd.cfg.memory_saturate = true;
    wd.cfg.head_threshold = 1;
    wd.cfg.head_leak = 0;
    wd.cfg.head_do_not_save = true;
    wd.cfg.head_leak_rev = false;
    wd.cfg.head_saturate = true;
    wd.cfg.d_h = -0.1;
    // KNP 2.0 computes `step - dopamine_plasticity_period_` in uint64_t, so the
    // first `period` steps have no eligibility window.  The probe is only three
    // steps long, hence a short period; full runs use the plan's period 10.
    wd.cfg.dopamine_plasticity_period = 2;
    wd.cfg.dopamine_plasticity_time = 10;
    wd.cfg.d_u = 0.0;
    wd.cfg.w_min = -4.0;
    wd.cfg.w_max = 4.0;
    wd.cfg.stability = 0.0;
    wd.cfg.stability_change_parameter = 0.0;
    wd.cfg.isi_max = 10;
    wd.cfg.synapse_sum_threshold_coefficient = 0.0;
    wd.cfg.synaptic_resource_threshold = kInfResourceThreshold;
    wd.cfg.resource_drain_coefficient = 0;
    wd.cfg.output_delay_ticks = 2;
    wd.memory_threshold = {1, 1};
    wd.memory_leak = {0, 0};
    wd.i2m_pre = {0, 1};
    wd.i2m_post = {0, 1};
    wd.i2m_weight = {1.0F, 1.0F};
    wd.i2m_delay = 1;

    const std::vector<std::vector<int>> inputs = {{0, 1}};
    const std::vector<std::vector<uint8_t>> teacher_on = {{1, 0}};
    const std::vector<std::vector<uint8_t>> teacher_off = {{0, 0}};
    const std::vector<float> initial_weights = {0.5F, 0.5F, 0.5F, 0.5F};

    bool backend_loaded = false;
    bool plasticity_supported = false;
    std::string backend_error;
    try
    {
        framework::BackendLoader loader;
        auto backend = loader.load(backend_path);
        backend_loaded = static_cast<bool>(backend);
        if (backend) plasticity_supported = backend->plasticity_supported();
    }
    catch (const std::exception &e)
    {
        backend_error = e.what();
    }

    const auto trained = run_sequence(wd, initial_weights, {}, {}, inputs, teacher_on, true, true, 1);
    const auto unrewarded = run_sequence(wd, initial_weights, {}, {}, inputs, teacher_off, false, true, 1);
    const auto frozen = run_sequence(wd, trained.weights, {}, {}, inputs, teacher_on, true, false, 1);

    const std::string weights_path = report_path + ".weights.bin";
    write_binary(weights_path, trained.weights);
    const auto loaded_weights = read_weights(weights_path, 2, 2);
    const auto reloaded = run_sequence(wd, loaded_weights, {}, {}, inputs, teacher_off, false, false, 0);

    auto max_abs_diff = [](const std::vector<float> &a, const std::vector<float> &b)
    {
        float result = 0.0F;
        for (size_t i = 0; i < a.size(); ++i) result = std::max(result, std::fabs(a[i] - b[i]));
        return result;
    };
    const float changed = max_abs_diff(initial_weights, trained.weights);
    const bool weight_changed = changed > 1e-6F;
    const bool rewarded_increased = trained.weights[0] > initial_weights[0] + 1e-6F;
    const bool unrewarded_decreased = trained.weights[1] < initial_weights[1] - 1e-6F;
    const bool teacher_effect = trained.weights[0] > unrewarded.weights[0] + 1e-5F;
    const bool debug_hebbian_decreased = unrewarded.weights[0] < initial_weights[0] - 1e-6F;
    const bool frozen_ok = max_abs_diff(trained.weights, frozen.weights) < 1e-7F;
    const bool save_load_ok = max_abs_diff(trained.weights, loaded_weights) < 1e-9F &&
                              max_abs_diff(trained.weights, reloaded.weights) < 1e-7F;
    const bool teacher_spike_ok = trained.spikes.size() == 2 && trained.spikes[0] == 1 && trained.spikes[1] == 1;
    // After one rewarded/suppressed example the reloaded (teacher-off) head
    // reproduces the target ordinal bits [1, 0] rather than the initial [1, 1].
    const bool reloaded_spike_ok = reloaded.spikes.size() == 2 && reloaded.spikes[0] == teacher_on[0][0] &&
                                   reloaded.spikes[1] == teacher_on[0][1];
    const bool ok = backend_loaded && plasticity_supported && weight_changed && rewarded_increased &&
                    unrewarded_decreased && teacher_effect && debug_hebbian_decreased && frozen_ok && save_load_ok &&
                    teacher_spike_ok && reloaded_spike_ok;

    std::ofstream report(report_path);
    if (!report) throw std::runtime_error("cannot open probe report: " + report_path);
    report << std::setprecision(9);
    report << "{\n"
           << "  \"backend_path\": \"" << json_escape(backend_path) << "\",\n"
           << "  \"backend_loaded\": " << (backend_loaded ? "true" : "false") << ",\n"
           << "  \"plasticity_supported\": " << (plasticity_supported ? "true" : "false") << ",\n"
           << "  \"backend_error\": \"" << json_escape(backend_error) << "\",\n"
           << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
           << "  \"weights_initial\": " << json_numbers(initial_weights) << ",\n"
           << "  \"weights_teacher_on\": " << json_numbers(trained.weights) << ",\n"
           << "  \"weights_teacher_off\": " << json_numbers(unrewarded.weights) << ",\n"
           << "  \"weights_frozen\": " << json_numbers(frozen.weights) << ",\n"
           << "  \"weights_reloaded\": " << json_numbers(reloaded.weights) << ",\n"
           << "  \"output_spikes_teacher_on\": " << json_numbers(std::vector<float>(trained.spikes.begin(), trained.spikes.end())) << ",\n"
           << "  \"output_spikes_reloaded\": " << json_numbers(std::vector<float>(reloaded.spikes.begin(), reloaded.spikes.end())) << ",\n"
           << "  \"checks\": {\n"
           << "    \"weight_changed\": " << (weight_changed ? "true" : "false") << ",\n"
           << "    \"rewarded_weight_increased\": " << (rewarded_increased ? "true" : "false") << ",\n"
           << "    \"unrewarded_weight_decreased\": " << (unrewarded_decreased ? "true" : "false") << ",\n"
           << "    \"teacher_channel_effect\": " << (teacher_effect ? "true" : "false") << ",\n"
           << "    \"hebbian_depression_without_teacher\": " << (debug_hebbian_decreased ? "true" : "false") << ",\n"
           << "    \"plasticity_frozen\": " << (frozen_ok ? "true" : "false") << ",\n"
           << "    \"save_load_weights\": " << (save_load_ok ? "true" : "false") << ",\n"
           << "    \"teacher_spike_output\": " << (teacher_spike_ok ? "true" : "false") << ",\n"
           << "    \"reloaded_output_spikes\": " << (reloaded_spike_ok ? "true" : "false") << "\n"
           << "  },\n"
           << "  \"max_abs_weight_change\": " << changed << "\n"
           << "}\n";
    std::cout << "probe ok=" << (ok ? "true" : "false") << " changed=" << changed
              << " trained=[";
    for (size_t i = 0; i < trained.weights.size(); ++i)
        std::cout << (i ? ", " : "") << trained.weights[i];
    std::cout << "]\n";
    return ok ? 0 : 1;
}

void write_spikes(const std::string &path, const std::vector<uint8_t> &spikes)
{
    write_binary<uint8_t>(path, spikes);
}

}  // namespace

int main(int argc, char **argv)
{
    try
    {
        if (argc < 2)
        {
            std::cerr << "usage: knp_native_runner probe <report.json> <backend.so>\n"
                      << "       knp_native_runner train-epoch <workdir> <weights_in.f32> <events.txt> <weights_out.f32> <spikes_out.u8> [teacher_enabled=1] [learning_enabled=1]\n"
                      << "       knp_native_runner eval <workdir> <weights_in.f32> <events.txt> <spikes_out.u8> [prefix_events.txt <prefix_spikes_out.u8> <reset_between=1>]\n";
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "probe")
        {
            if (argc < 4) throw std::runtime_error("probe needs <report.json> <backend.so>");
            return run_probe(argv[2], argv[3]);
        }
        if (mode == "train-epoch" || mode == "train-epoch-direct")
        {
            if (argc < 7) throw std::runtime_error("train-epoch needs workdir, weights_in, events, weights_out, spikes_out");
            const Workdir wd = load_workdir(argv[2]);
            if (mode == "train-epoch-direct" && wd.cfg.direct_start < 0) throw std::runtime_error("missing direct_start");
            const int plastic_pre = wd.cfg.n_hidden > 0 ? wd.cfg.n_hidden : wd.cfg.n_memory;
            const auto weights = read_weights(argv[3], plastic_pre, wd.cfg.n_outputs);
            const auto skip_weights = read_skip_weights_for(argv[3], wd);
            const auto hidden_weights = read_hidden_weights_for(argv[3], wd);
            const auto events = read_events(argv[4], wd.cfg.n_outputs);
            const bool teacher_enabled = argc > 7 ? std::stoi(argv[7]) != 0 : true;
            const bool learning_enabled = argc > 8 ? std::stoi(argv[8]) != 0 : true;
            const std::string phase_name = argc > 9 ? argv[9] : "head";
            int teacher_phase = 1;
            if (phase_name == "off") teacher_phase = 0;
            else if (phase_name == "head") teacher_phase = 1;
            else if (phase_name == "hidden") teacher_phase = 2;
            else if (phase_name == "both") teacher_phase = 3;
            else throw std::runtime_error("unknown phase: " + phase_name);
            const auto result = run_sequence(
                wd, weights, skip_weights, hidden_weights, events.input_spikes, events.teacher_bits,
                teacher_enabled, learning_enabled, teacher_phase);
            write_binary(argv[5], result.weights);
            write_binary(std::string(argv[5]) + ".skip.f32", result.skip_weights);
            if (wd.cfg.hidden_trainable)
                write_binary(std::string(argv[5]) + ".hidden.f32", result.hidden_weights);
            write_spikes(argv[6], result.spikes);
            if (wd.cfg.write_memory_spikes) write_spikes(std::string(argv[6]) + ".mem.u8", result.memory_spikes);
            if (wd.cfg.n_hidden > 0) write_spikes(std::string(argv[6]) + ".hidden.u8", result.hidden_spikes);
            return 0;
        }
        if (mode == "eval")
        {
            if (argc < 6) throw std::runtime_error("eval needs workdir, weights_in, events, spikes_out");
            const Workdir wd = load_workdir(argv[2]);
            const int plastic_pre = wd.cfg.n_hidden > 0 ? wd.cfg.n_hidden : wd.cfg.n_memory;
            const auto weights = read_weights(argv[3], plastic_pre, wd.cfg.n_outputs);
            const auto skip_weights = read_skip_weights_for(argv[3], wd);
            const auto hidden_weights = read_hidden_weights_for(argv[3], wd);
            const auto events = read_events(argv[4], wd.cfg.n_outputs);
            const auto empty_teacher = std::vector<std::vector<uint8_t>>(events.input_spikes.size(),
                                                                         std::vector<uint8_t>(wd.cfg.n_outputs, 0));
            if (argc >= 9)
            {
                const auto prefix = read_events(argv[6], wd.cfg.n_outputs);
                const auto empty_prefix_teacher =
                    std::vector<std::vector<uint8_t>>(prefix.input_spikes.size(),
                                                      std::vector<uint8_t>(wd.cfg.n_outputs, 0));
                const bool reset_between = std::stoi(argv[8]) != 0;
                if (!reset_between)
                {
                    std::vector<std::vector<int>> joined_inputs = prefix.input_spikes;
                    joined_inputs.insert(joined_inputs.end(), events.input_spikes.begin(), events.input_spikes.end());
                    std::vector<std::vector<uint8_t>> joined_teacher = empty_prefix_teacher;
                    joined_teacher.insert(joined_teacher.end(), empty_teacher.begin(), empty_teacher.end());
                    const auto result = run_sequence(
                        wd, weights, skip_weights, hidden_weights, joined_inputs, joined_teacher, false, false, 0);
                    const size_t offset = prefix.input_spikes.size() * wd.cfg.n_outputs;
                    std::vector<uint8_t> target(result.spikes.begin() + offset, result.spikes.end());
                    std::vector<uint8_t> prefix_spikes(result.spikes.begin(), result.spikes.begin() + offset);
                    write_spikes(argv[7], prefix_spikes);
                    write_spikes(argv[5], target);
                }
                else
                {
                    const auto prefix_result = run_sequence(
                        wd, weights, skip_weights, hidden_weights, prefix.input_spikes,
                        empty_prefix_teacher, false, false, 0);
                    const auto target_result = run_sequence(
                        wd, weights, skip_weights, hidden_weights, events.input_spikes,
                        empty_teacher, false, false, 0);
                    write_spikes(argv[7], prefix_result.spikes);
                    write_spikes(argv[5], target_result.spikes);
                    if (wd.cfg.write_memory_spikes)
                    {
                        write_spikes(std::string(argv[7]) + ".mem.u8", prefix_result.memory_spikes);
                        write_spikes(std::string(argv[5]) + ".mem.u8", target_result.memory_spikes);
                    }
                    if (wd.cfg.n_hidden > 0)
                    {
                        write_spikes(std::string(argv[7]) + ".hidden.u8", prefix_result.hidden_spikes);
                        write_spikes(std::string(argv[5]) + ".hidden.u8", target_result.hidden_spikes);
                    }
                }
            }
            else
            {
                const auto result = run_sequence(
                    wd, weights, skip_weights, hidden_weights, events.input_spikes,
                    empty_teacher, false, false, 0);
                write_spikes(argv[5], result.spikes);
                if (wd.cfg.write_memory_spikes)
                    write_spikes(std::string(argv[5]) + ".mem.u8", result.memory_spikes);
                if (wd.cfg.n_hidden > 0)
                    write_spikes(std::string(argv[5]) + ".hidden.u8", result.hidden_spikes);
            }
            return 0;
        }
        std::cerr << "unknown mode: " << mode << "\n";
        return 2;
    }
    catch (const std::exception &e)
    {
        std::cerr << "knp_native_runner error: " << e.what() << "\n";
        return 1;
    }
}
