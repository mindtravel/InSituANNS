#pragma once

#include "dataset/ownership_helper.h"

namespace insituann {
namespace dataset_release {

using Owner = insituann::ownership::BufferOwner;

inline void free_host_buffer(void* ptr, Owner owner) {
    insituann::ownership::free_raw(ptr, owner);
}

}  // namespace dataset_release
}  // namespace insituann
