#include <gtest/gtest.h>

#include <set>
#include <tuple>

#include <small_gicp/ann/gaussian_voxelmap.hpp>

using namespace small_gicp;

namespace {

size_t count_unique_offsets(const GaussianVoxelMap& voxelmap) {
  std::set<std::tuple<int, int, int>> unique;
  for (const auto& offset : voxelmap.search_offsets) {
    unique.emplace(offset.x(), offset.y(), offset.z());
  }
  return unique.size();
}

}  // namespace

// set_search_offsets() must replace the previous pattern instead of appending to it.
TEST(VoxelMapTest, SetSearchOffsetsReplacesPreviousPattern) {
  GaussianVoxelMap voxelmap(1.0);
  EXPECT_EQ(voxelmap.search_offsets.size(), 1u);

  voxelmap.set_search_offsets(7);
  EXPECT_EQ(voxelmap.search_offsets.size(), 7u);
  EXPECT_EQ(count_unique_offsets(voxelmap), 7u);

  voxelmap.set_search_offsets(27);
  EXPECT_EQ(voxelmap.search_offsets.size(), 27u);
  EXPECT_EQ(count_unique_offsets(voxelmap), 27u);

  // Calling it again with the same pattern must not append duplicates.
  voxelmap.set_search_offsets(27);
  EXPECT_EQ(voxelmap.search_offsets.size(), 27u);
  EXPECT_EQ(count_unique_offsets(voxelmap), 27u);

  voxelmap.set_search_offsets(7);
  EXPECT_EQ(voxelmap.search_offsets.size(), 7u);
  EXPECT_EQ(count_unique_offsets(voxelmap), 7u);

  // Unsupported patterns fall back to the default (center only).
  voxelmap.set_search_offsets(5);
  EXPECT_EQ(voxelmap.search_offsets.size(), 1u);
}
