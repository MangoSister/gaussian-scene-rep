// The public release has no extra tasks or asset types; see tasks.h.
#include "tasks.h"

void register_extra_assets(ks::ConfigService &) {}

std::span<const TaskEntry> extra_tasks() { return {}; }
