#include "guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#include "config.hpp"

namespace vbw {

namespace {

void append(std::string& list, const std::string& item) {
  if (!list.empty()) list += ", ";
  list += item;
}

// ", ".join(l0.reasons). The C++ L0 carries flags only, so the reasons lack Python's numeric details.
std::string link_reasons(const L0& l0) {
  std::string out;
  if (!l0.sync_ok) append(out, "bad sync");
  if (!l0.crc_ok) append(out, "CRC mismatch");
  if (!l0.seq_ok) append(out, "seq jump");
  if (!l0.time_ok) append(out, "time not monotonic");
  return out;
}

AlertConfig alert_config(const GuardConfig& g) {
  AlertConfig a;
  a.tau = 0.5;
  a.k = g.k;
  a.n = g.n;
  a.clear_frames = g.clear_frames;
  a.clear_ratio = 0.8;
  a.warmup = 0;
  return a;
}

}  // namespace

GuardConfig GuardConfig::from(const Config& cfg) {
  GuardConfig g;
  g.max_gap_s = cfg.num_or("guard.max_gap_s", g.max_gap_s);
  g.resync_s = cfg.num_or("guard.resync_s", g.resync_s);
  g.resync_frames = static_cast<int>(cfg.num_or("guard.resync_frames", g.resync_frames));
  g.k = static_cast<int>(cfg.num_or("guard.k", g.k));
  g.n = static_cast<int>(cfg.num_or("guard.n", g.n));
  g.clear_frames = static_cast<int>(cfg.num_or("guard.clear_frames", g.clear_frames));
  return g;
}

StreamGuard::StreamGuard(std::vector<std::string> channels, GuardConfig cfg)
    : channels_(std::move(channels)), cfg_(cfg), alert_(alert_config(cfg)) {}

void StreamGuard::reset() {
  alert_.reset();
  has_last_ = resynced_ = has_resync_ = false;
  last_t_ = resync_t_ = cand_t_ = cand_start_ = 0;
  cand_n_ = 0;
  reason_.clear();
}

std::string StreamGuard::admit(double t, const std::vector<double>& values, const L0& l0) {
  resynced_ = false;
  std::string reason = check(t, values, l0);
  if (!reason.empty()) reason_ = reason;
  alert_.update(reason.empty() ? 0.0 : 1.0);
  return reason;
}

std::string StreamGuard::check(double t, const std::vector<double>& values, const L0& l0) {
  if (!l0.usable()) return "link integrity failure: " + link_reasons(l0);
  std::string bad;
  for (size_t i = 0; i < std::min(channels_.size(), values.size()); ++i)
    if (!std::isfinite(values[i])) append(bad, channels_[i]);
  if (!bad.empty()) return "non-finite value in " + bad;
  if (!std::isfinite(t)) return "non-finite timestamp";
  if (has_last_) {
    const char* reason = nullptr;
    if (t <= last_t_)
      reason = "out-of-order timestamp";
    else if (t - last_t_ > cfg_.max_gap_s)
      reason = "implausible timestamp jump";
    if (reason && !resync(t)) return reason;
  }
  has_last_ = true;
  last_t_ = t;
  cand_n_ = 0;
  return "";
}

bool StreamGuard::resync(double t) {
  if (cand_n_ > 0 && t - cand_t_ > 0.0 && t - cand_t_ <= cfg_.max_gap_s) {
    ++cand_n_;
  } else {
    cand_n_ = 1;
    cand_start_ = t;
  }
  cand_t_ = t;
  if (cand_n_ < cfg_.resync_frames || t - cand_start_ < cfg_.resync_s) return false;
  resynced_ = has_resync_ = true;
  resync_t_ = t;
  return true;
}

std::string StreamGuard::explanation() const {
  if (alert_.active()) return "Telemetry cannot be verified: most recent frames could not be scored (" + reason_ + ")";
  if (!has_resync_) return "";
  char num[400];   // %.1f of a double can be 309 digits long
  std::snprintf(num, sizeof num, "%.1f", resync_t_);
  return std::string("Telemetry clock moved to a different timeline (followed since t=") + num +
         " s): the picture can't be checked against the earlier track";
}

}  // namespace vbw
