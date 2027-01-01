// StreamGuard: which frames can be scored, and an alert when too many can't. Port of vbw/detector/guard.py; the
// reasoning (and why a resync latches the alert) is documented there.
#pragma once

#include <string>
#include <vector>

#include "alerting.hpp"
#include "frame.hpp"

namespace vbw {

struct Config;

struct GuardConfig {
  double max_gap_s = 5.0;     // a timestamp further ahead than this is not believed
  double resync_s = 10.0;     // follow another timeline only after it was consistent for this long ...
  int resync_frames = 20;     // ... and this many frames
  int k = 10, n = 20, clear_frames = 20;   // unscorable-stream alert: k of the last n, cleared by consecutive good ones
  static GuardConfig from(const Config& cfg);
};

class StreamGuard {
 public:
  StreamGuard(std::vector<std::string> channels, GuardConfig cfg);
  void reset();
  // "" if the frame can be scored, else why not. Updates the clock and the unscorable-stream alert.
  std::string admit(double t, const std::vector<double>& values, const L0& l0);
  bool alerting() const { return alert_.active() || has_resync_; }
  bool resynced() const { return resynced_; }   // true only for the frame that completed a resync
  std::string explanation() const;

 private:
  std::string check(double t, const std::vector<double>& values, const L0& l0);
  bool resync(double t);

  std::vector<std::string> channels_;
  GuardConfig cfg_;
  AlertState alert_;
  bool has_last_ = false, resynced_ = false, has_resync_ = false;
  double last_t_ = 0, resync_t_ = 0, cand_t_ = 0, cand_start_ = 0;
  int cand_n_ = 0;
  std::string reason_;
};

}  // namespace vbw
